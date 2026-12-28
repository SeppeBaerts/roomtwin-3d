"""Central runtime configuration and filesystem paths for RoomTwin 3D."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

SERVICE_NAME: Final[str] = "roomtwin-3d-backend"
SERVICE_VERSION: Final[str] = "1.0.0"
SCHEMA_VERSION: Final[str] = "1.0.0"
COORDINATE_SYSTEM: Final[str] = "right_handed_y_up_meters"

BACKEND_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
REPO_ROOT: Final[Path] = BACKEND_ROOT.parent
CONTRACTS_DIR: Final[Path] = Path(
    os.environ.get("ROOMTWIN_CONTRACTS_DIR", str(REPO_ROOT / "contracts"))
).resolve()

DATA_DIR: Final[Path] = Path(
    os.environ.get("ROOMTWIN_DATA_DIR", str(BACKEND_ROOT / "data"))
).resolve()
SESSIONS_DIR: Final[Path] = DATA_DIR / "sessions"
DATASETS_DIR: Final[Path] = Path(
    os.environ.get("ROOMTWIN_DATASETS_DIR", str(BACKEND_ROOT / "datasets"))
).resolve()

STATIC_DIR_ENV: Final[str | None] = os.environ.get("ROOMTWIN_STATIC_DIR")

DEFAULT_CORS_ORIGINS: Final[list[str]] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

SUPPORTED_MODES: Final[tuple[str, ...]] = (
    "lidar_rgbd",
    "arcore_depth",
    "rgb_only",
)

LOCKED_DATASET_IDS: Final[tuple[str, ...]] = (
    "modern_living_room",
    "l_shaped_kitchen",
    "master_bedroom",
    "corner_sunlit_studio",
)

MIN_FRAMES: Final[int] = 3
MAX_FRAMES: Final[int] = 60
MAX_UPLOAD_BYTES_PER_FILE: Final[int] = 20 * 1024 * 1024  # 20 MB

ALLOWED_IMAGE_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp"}
)
ALLOWED_DEPTH_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {"image/png", "application/octet-stream"}
)


def get_cors_origins() -> list[str]:
    """Return allowed CORS origins including ROOMTWIN_CORS_ORIGINS overrides."""
    origins = list(DEFAULT_CORS_ORIGINS)
    extra = os.environ.get("ROOMTWIN_CORS_ORIGINS", "")
    if extra:
        for item in extra.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


def ensure_directories() -> None:
    """Ensure writable data and dataset cache directories exist."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
