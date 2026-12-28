"""Thread-safe disk-persisted session store with SSE subscriber notifications."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import SCHEMA_VERSION, SESSIONS_DIR
from app.schemas import SESSION_ID_RE, validate_reconstruction_result


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_session_id() -> str:
    return f"ses_{uuid.uuid4().hex[:10]}"


class SessionStore:
    """Persists ReconstructionResult JSON records under backend/data/sessions/<id>/."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = (root or SESSIONS_DIR).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}
        self._load_existing()

    @property
    def root(self) -> Path:
        return self._root

    def _load_existing(self) -> None:
        with self._lock:
            for d in self._root.iterdir():
                if not d.is_dir() or not SESSION_ID_RE.match(d.name):
                    continue
                rec_path = d / "session.json"
                if rec_path.is_file():
                    try:
                        data = json.loads(rec_path.read_text(encoding="utf-8"))
                        self._cache[d.name] = data
                    except Exception:
                        continue

    def session_dir(self, session_id: str) -> Path:
        if not SESSION_ID_RE.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        p = (self._root / session_id).resolve()
        if not p.is_relative_to(self._root):
            raise ValueError("Unsafe session path.")
        return p

    def input_dir(self, session_id: str) -> Path:
        p = self.session_dir(session_id) / "input"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def artifacts_dir(self, session_id: str) -> Path:
        p = self.session_dir(session_id) / "artifacts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def create(
        self,
        *,
        name: str,
        sensor_mode: str,
        frame_count: int,
        dataset_id: str | None = None,
        scale_calibrated: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or generate_session_id()
        now = utc_now_iso()
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "session_id": sid,
            "name": name[:120],
            "dataset_id": dataset_id,
            "sensor_mode": sensor_mode,
            "status": "queued",
            "current_stage": "queued",
            "progress_pct": 0.0,
            "revision": 1,
            "scale_calibrated": scale_calibrated,
            "scale_factor": 1.0,
            "frame_count": frame_count,
            "stage_timings_ms": {},
            "total_duration_ms": None,
            "warnings": [],
            "error": None,
            "artifacts": None,
            "quality_metrics": None,
            "measurements": None,
            "created_at": now,
            "updated_at": now,
        }
        validate_reconstruction_result(record)
        with self._lock:
            self.session_dir(sid).mkdir(parents=True, exist_ok=True)
            self._cache[sid] = record
            self._persist(sid, record)
        return json.loads(json.dumps(record))

    def _persist(self, session_id: str, record: dict[str, Any]) -> None:
        p = self.session_dir(session_id) / "session.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        tmp.replace(p)

    def get(self, session_id: str) -> dict[str, Any] | None:
        if not SESSION_ID_RE.match(session_id):
            return None
        with self._lock:
            rec = self._cache.get(session_id)
            if rec is None:
                return None
            return json.loads(json.dumps(rec))

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        with self._lock:
            items = list(self._cache.values())
        items.sort(key=lambda r: (r.get("created_at", ""), r.get("session_id", "")), reverse=True)
        return [
            {
                "session_id": r["session_id"],
                "name": r["name"],
                "dataset_id": r.get("dataset_id"),
                "sensor_mode": r["sensor_mode"],
                "status": r["status"],
                "current_stage": r["current_stage"],
                "progress_pct": r["progress_pct"],
                "scale_calibrated": r["scale_calibrated"],
                "frame_count": r["frame_count"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in items[:limit]
        ]

    def update(self, session_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            if session_id not in self._cache:
                raise KeyError(f"Unknown session: {session_id}")
            rec = self._cache[session_id]
            rec.update(fields)
            rec["updated_at"] = utc_now_iso()
            validate_reconstruction_result(rec)
            self._persist(session_id, rec)
            snapshot = json.loads(json.dumps(rec))
            subs = list(self._subscribers.get(session_id, ()))

        # Fan out non-blockingly to SSE listeners
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(self._enqueue_safe, queue, snapshot)
            except RuntimeError:
                continue
        return snapshot

    @staticmethod
    def _enqueue_safe(queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def subscribe(self, session_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.setdefault(session_id, []).append((loop, q))
        return q

    def unsubscribe(self, session_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(session_id)
            if not subs:
                return
            self._subscribers[session_id] = [(lp, q) for lp, q in subs if q is not queue]
            if not self._subscribers[session_id]:
                del self._subscribers[session_id]

    def delete(self, session_id: str) -> None:
        """Remove a session record from memory and delete its on-disk directory."""
        import shutil

        if not SESSION_ID_RE.match(session_id):
            return
        with self._lock:
            self._cache.pop(session_id, None)
            self._subscribers.pop(session_id, None)
            try:
                p = self.session_dir(session_id)
            except ValueError:
                return
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

