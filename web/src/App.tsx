import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ApiError,
  apiClient,
  resolveApiUrl,
  resolveArtifactUrl,
  subscribeToSession,
} from './api/client';
import { FloorplanPanel } from './components/FloorplanPanel';
import { FpvTouchControls } from './components/FpvTouchControls';
import { LeftCaptureDrawer } from './components/LeftCaptureDrawer';
import { PhotoOverlayBar } from './components/PhotoOverlayBar';
import { RightInspectorDrawer } from './components/RightInspectorDrawer';
import { ScaleCalibrationDialog } from './components/ScaleCalibrationDialog';
import { TopStudioBar } from './components/TopStudioBar';
import { ViewportOverlays } from './components/ViewportOverlays';
import type {
  CalibrateScaleRequest,
  CameraMode,
  DatasetId,
  DatasetInfo,
  LightingAtmosphere,
  MeasurementAnnotation,
  PhotoOverlayStyle,
  ProjectedLabel,
  ReconstructionResult,
  RenderMode,
  SensorMode,
  SessionSummaryItem,
  UnitSystem,
  Vec2,
  Vec3,
} from './types/contracts';
import {
  computeLocalMeasurement,
  extractSnapCandidates,
  polygonBoundsXZ,
} from './utils/geometry';
import { formatArea, formatLength, formatStageLabel } from './utils/units';
import { RoomSceneManager } from './viewer/RoomSceneManager';

export function App() {
  const canvasHostRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<RoomSceneManager | null>(null);
  const subscriptionRef = useRef<(() => void) | null>(null);
  const lastFailedActionRef = useRef<(() => void) | null>(null);

  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionSummaryItem[]>([]);
  const [activeSession, setActiveSession] = useState<ReconstructionResult | null>(null);
  const [reconstructing, setReconstructing] = useState(false);

  const [leftOpen, setLeftOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1024 : true,
  );
  const [rightOpen, setRightOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1180 : true,
  );

  const [cameraMode, setCameraMode] = useState<CameraMode>('dollhouse');
  const [renderMode, setRenderMode] = useState<RenderMode>('pbr');
  const [lighting, setLighting] = useState<LightingAtmosphere>('daylight');
  const [exposure, setExposure] = useState(1.1);
  const [ceilingCutaway, setCeilingCutaway] = useState(true);
  const [showWallLabels, setShowWallLabels] = useState(true);
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('metric');

  const [measureActive, setMeasureActive] = useState(false);
  const [snapToCorners, setSnapToCorners] = useState(true);
  const [pendingPointA, setPendingPointA] = useState<Vec3 | null>(null);
  const [annotations, setAnnotations] = useState<MeasurementAnnotation[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<string | null>(null);

  const [activePhotoFrameId, setActivePhotoFrameId] = useState<string | null>(null);
  const [photoOverlayStyle, setPhotoOverlayStyle] = useState<PhotoOverlayStyle>('crossfade');
  const [photoOpacity, setPhotoOpacity] = useState(0.45);
  const [photoWipePct, setPhotoWipePct] = useState(50);

  const [projectedLabels, setProjectedLabels] = useState<ProjectedLabel[]>([]);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [appError, setAppError] = useState<string | null>(null);
  const [calibrateOpen, setCalibrateOpen] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrateError, setCalibrateError] = useState<string | null>(null);

  const [cameraXZ, setCameraXZ] = useState<Vec2>([0, 0]);

  const photoFrames = useMemo(
    () => activeSession?.artifacts?.preview_frames ?? [],
    [activeSession],
  );
  const activePhotoFrame = useMemo(
    () => photoFrames.find((f) => f.frame_id === activePhotoFrameId) ?? photoFrames[0] ?? null,
    [photoFrames, activePhotoFrameId],
  );

  const measurements = activeSession?.measurements ?? null;

  const stopSubscription = useCallback(() => {
    if (subscriptionRef.current) {
      subscriptionRef.current();
      subscriptionRef.current = null;
    }
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const res = await apiClient.listSessions(50);
      setSessions(res.sessions);
    } catch {
      // Non-fatal; datasets banner surfaces connectivity issues
    }
  }, []);

  const loadDatasets = useCallback(async () => {
    setDatasetsLoading(true);
    setDatasetsError(null);
    try {
      const res = await apiClient.getDatasets();
      setDatasets(res.datasets);
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : 'Unable to reach reconstruction backend. Verify FastAPI is running on port 8000.';
      setDatasetsError(msg);
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const handleMeasurePick = useCallback(
    async (pointA: Vec3, pointB: Vec3) => {
      const currentSession = activeSession;
      if (!currentSession) return;
      const nextIndex = annotations.length + 1;
      const label = `Span ${nextIndex}`;
      try {
        const created = await apiClient.measurePoints(currentSession.session_id, {
          point_a: pointA,
          point_b: pointB,
          snap_to_corners: snapToCorners,
          snap_radius_m: 0.16,
          label,
          persist: true,
        });
        setAnnotations((prev) => {
          const next = [...prev, created];
          viewerRef.current?.setAnnotations(next);
          return next;
        });
      } catch {
        // Graceful offline local 3D vector measurement fallback
        const candidates = extractSnapCandidates(currentSession.measurements ?? null);
        const accuracyCm =
          currentSession.measurements?.accuracy_estimate.wall_error_bound_cm ?? 2.5;
        const localAnn = computeLocalMeasurement(
          pointA,
          pointB,
          candidates,
          snapToCorners,
          0.16,
          currentSession.scale_calibrated,
          accuracyCm,
          `${label} (Local)`,
        );
        setAnnotations((prev) => {
          const next = [...prev, localAnn];
          viewerRef.current?.setAnnotations(next);
          return next;
        });
      }
    },
    [activeSession, annotations.length, snapToCorners],
  );

  // Keep latest callbacks in refs so Three.js manager never restarts
  const measurePickRef = useRef(handleMeasurePick);
  measurePickRef.current = handleMeasurePick;

  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;
    const manager = new RoomSceneManager(host, {
      onEntitySelect: (nodeName) => setSelectedEntity(nodeName),
      onMeasurePick: (a, b) => {
        void measurePickRef.current(a, b);
      },
      onPendingPointChange: (pt) => setPendingPointA(pt),
      onProjectedLabelsChange: (labels) => setProjectedLabels(labels),
      onLoadStateChange: (state) => {
        setViewerError(state.error);
      },
    });
    viewerRef.current = manager;

    return () => {
      stopSubscription();
      manager.dispose();
      viewerRef.current = null;
    };
  }, [stopSubscription]);

  useEffect(() => {
    void loadDatasets();
    void refreshSessions();
  }, [loadDatasets, refreshSessions]);

  useEffect(() => {
    viewerRef.current?.setCameraMode(cameraMode);
    if (cameraMode === 'topdown' && window.__ROOMTWIN_VIEWER__) {
      const state = window.__ROOMTWIN_VIEWER__.getState();
      setCameraXZ([state.cameraPosition[0], state.cameraPosition[2]]);
    }
  }, [cameraMode]);

  useEffect(() => {
    viewerRef.current?.setRenderMode(renderMode);
  }, [renderMode]);

  useEffect(() => {
    viewerRef.current?.setLighting(lighting);
  }, [lighting]);

  useEffect(() => {
    viewerRef.current?.setExposure(exposure);
  }, [exposure]);

  useEffect(() => {
    viewerRef.current?.setCeilingCutaway(ceilingCutaway);
  }, [ceilingCutaway]);

  useEffect(() => {
    viewerRef.current?.setShowWallLabels(showWallLabels);
  }, [showWallLabels]);

  useEffect(() => {
    viewerRef.current?.setUnitSystem(unitSystem);
  }, [unitSystem]);

  useEffect(() => {
    viewerRef.current?.setMeasureActive(measureActive);
  }, [measureActive]);

  useEffect(() => {
    viewerRef.current?.setSnapToCorners(snapToCorners);
  }, [snapToCorners]);

  const applyCompletedSession = useCallback((result: ReconstructionResult) => {
    setActiveSession(result);
    setReconstructing(false);
    setAnnotations(result.measurements?.annotations ?? []);
    const frames = result.artifacts?.preview_frames ?? [];
    setActivePhotoFrameId(frames[0]?.frame_id ?? null);
    if (result.measurements) {
      const b = polygonBoundsXZ(result.measurements.floor_polygon_xz);
      setCameraXZ([b.centerX, b.centerZ]);
    }
    if (result.artifacts?.glb_url && viewerRef.current) {
      void viewerRef.current.loadSession({
        sessionId: result.session_id,
        glbUrl: resolveArtifactUrl(result.artifacts.glb_url, result.revision),
        plyUrl: result.artifacts.ply_url
          ? resolveArtifactUrl(result.artifacts.ply_url, result.revision)
          : null,
        measurements: result.measurements ?? null,
        photoFrames: frames,
      });
    }
    void refreshSessions();
  }, [refreshSessions]);

  const trackSession = useCallback(
    (initial: ReconstructionResult) => {
      stopSubscription();
      setActiveSession(initial);
      setAppError(null);

      if (initial.status === 'completed') {
        applyCompletedSession(initial);
        return;
      }
      if (initial.status === 'failed') {
        setReconstructing(false);
        setAppError(initial.error?.message ?? 'Reconstruction failed.');
        return;
      }

      setReconstructing(true);
      subscriptionRef.current = subscribeToSession(initial.session_id, {
        onUpdate: (update) => {
          setActiveSession(update);
        },
        onComplete: (completed) => {
          subscriptionRef.current = null;
          applyCompletedSession(completed);
        },
        onError: (err) => {
          subscriptionRef.current = null;
          setReconstructing(false);
          setAppError(err.message);
        },
      });
    },
    [applyCompletedSession, stopSubscription],
  );

  const handleRunDataset = useCallback(
    async (datasetId: DatasetId, mode: 'lidar_rgbd' | 'rgb_only') => {
      const retry = () => {
        void handleRunDataset(datasetId, mode);
      };
      lastFailedActionRef.current = retry;
      setAppError(null);
      setReconstructing(true);
      setMeasureActive(false);
      if (cameraMode === 'photo') setCameraMode('dollhouse');

      try {
        const ds = datasets.find((d) => d.dataset_id === datasetId);
        const created = await apiClient.createSessionFromDataset(datasetId, {
          mode,
          name: `${ds?.name ?? datasetId} (${mode === 'lidar_rgbd' ? 'LiDAR' : 'RGB'})`,
        });
        trackSession(created);
      } catch (err) {
        setReconstructing(false);
        setAppError(err instanceof Error ? err.message : 'Failed to start dataset reconstruction.');
      }
    },
    [cameraMode, datasets, trackSession],
  );

  const handleRunUpload = useCallback(
    async (payload: {
      frames: File[];
      depthMaps: File[];
      manifest?: File;
      name: string;
      sensorMode: SensorMode;
      scaleReferenceM: number | null;
    }) => {
      lastFailedActionRef.current = () => {
        void handleRunUpload(payload);
      };
      setAppError(null);
      setReconstructing(true);
      setMeasureActive(false);
      try {
        const created = await apiClient.createSessionFromUpload({
          frames: payload.frames,
          depthMaps: payload.depthMaps,
          manifest: payload.manifest,
          name: payload.name,
          sensorMode: payload.sensorMode,
          scaleReferenceM: payload.scaleReferenceM,
        });
        trackSession(created);
      } catch (err) {
        setReconstructing(false);
        setAppError(err instanceof Error ? err.message : 'Upload reconstruction failed.');
      }
    },
    [trackSession],
  );

  const handleSelectSession = useCallback(
    async (sessionId: string) => {
      setAppError(null);
      setMeasureActive(false);
      try {
        const fetched = await apiClient.getSession(sessionId);
        trackSession(fetched);
      } catch (err) {
        setAppError(err instanceof Error ? err.message : 'Could not load session details.');
      }
    },
    [trackSession],
  );

  const handleSelectEntity = useCallback((nodeName: string) => {
    setSelectedEntity(nodeName);
    viewerRef.current?.selectEntity(nodeName, true);
    if (cameraMode === 'topdown') {
      setCameraMode('dollhouse');
    }
  }, [cameraMode]);

  const handleSelectPhotoFrame = useCallback((frameId: string) => {
    setActivePhotoFrameId(frameId);
    setCameraMode('photo');
    viewerRef.current?.setPhotoFrame(frameId);
  }, []);

  const handleTeleportXZ = useCallback((x: number, z: number) => {
    setCameraXZ([x, z]);
    setCameraMode('fpv');
    viewerRef.current?.teleportTo(x, z);
  }, []);

  const handleCalibrateSubmit = useCallback(
    async (req: CalibrateScaleRequest) => {
      if (!activeSession) return;
      setCalibrating(true);
      setCalibrateError(null);
      try {
        const updated = await apiClient.calibrateScale(activeSession.session_id, req);
        setCalibrateOpen(false);
        applyCompletedSession(updated);
      } catch (err) {
        setCalibrateError(err instanceof Error ? err.message : 'Scale calibration failed.');
      } finally {
        setCalibrating(false);
      }
    },
    [activeSession, applyCompletedSession],
  );

  const handleDeleteAnnotation = useCallback((id: string) => {
    setAnnotations((prev) => {
      const next = prev.filter((a) => a.annotation_id !== id);
      viewerRef.current?.setAnnotations(next);
      return next;
    });
  }, []);

  const handleClearAnnotations = useCallback(() => {
    setAnnotations([]);
    viewerRef.current?.setAnnotations([]);
  }, []);

  const activeMeasurementsWithLocal = useMemo(() => {
    if (!measurements) return null;
    return {
      ...measurements,
      annotations,
    };
  }, [measurements, annotations]);

  const showWelcomeOverlay = !activeSession && !reconstructing;
  const showReconstructingOverlay =
    activeSession && (activeSession.status === 'queued' || activeSession.status === 'processing');

  return (
    <div className="studio-shell">
      <TopStudioBar
        session={activeSession}
        cameraMode={cameraMode}
        onCameraModeChange={(mode) => {
          setCameraMode(mode);
          if (mode === 'photo' && activePhotoFrameId) {
            viewerRef.current?.setPhotoFrame(activePhotoFrameId);
          }
        }}
        unitSystem={unitSystem}
        onUnitSystemChange={setUnitSystem}
        leftOpen={leftOpen}
        onToggleLeft={() => setLeftOpen((p) => !p)}
        rightOpen={rightOpen}
        onToggleRight={() => setRightOpen((p) => !p)}
        hasPhotoFrames={photoFrames.length > 0}
      />

      <main className="studio-workspace">
        <LeftCaptureDrawer
          open={leftOpen}
          onClose={() => setLeftOpen(false)}
          datasets={datasets}
          datasetsLoading={datasetsLoading}
          datasetsError={datasetsError}
          onRetryDatasets={() => void loadDatasets()}
          sessions={sessions}
          activeSession={activeSession}
          reconstructing={reconstructing}
          unitSystem={unitSystem}
          onRunDataset={(id, mode) => void handleRunDataset(id, mode)}
          onRunUpload={(payload) => void handleRunUpload(payload)}
          onSelectSession={(id) => void handleSelectSession(id)}
          onOpenScaleCalibration={() => setCalibrateOpen(true)}
        />

        <section className="viewport-stage" aria-label="3D room viewport">
          <div className="webgl-canvas-host" ref={canvasHostRef} />

          {/* Photo-to-3D Overlay Image (Crossfade or Split Wipe) */}
          {cameraMode === 'photo' && activePhotoFrame ? (
            <div
              className="photo-comparison-layer"
              aria-hidden="true"
              style={
                photoOverlayStyle === 'crossfade'
                  ? { opacity: photoOpacity }
                  : {
                      opacity: 1,
                      clipPath: `inset(0 ${Math.max(0, 100 - photoWipePct)}% 0 0)`,
                    }
              }
            >
              <img
                src={resolveApiUrl(activePhotoFrame.image_url)}
                alt={`Captured frame ${activePhotoFrame.frame_id}`}
                className="photo-comparison-img"
              />
            </div>
          ) : null}

          {cameraMode === 'photo' && activePhotoFrame && photoOverlayStyle === 'split' ? (
            <div
              className="photo-wipe-divider"
              style={{ left: `${photoWipePct}%` }}
              aria-hidden="true"
            />
          ) : null}

          <ViewportOverlays labels={cameraMode === 'topdown' ? [] : projectedLabels} />

          {cameraMode === 'topdown' && activeMeasurementsWithLocal ? (
            <FloorplanPanel
              measurements={activeMeasurementsWithLocal}
              svgUrl={
                activeSession?.artifacts?.floorplan_svg_url
                  ? resolveArtifactUrl(
                      activeSession.artifacts.floorplan_svg_url,
                      activeSession.revision,
                    )
                  : null
              }
              unitSystem={unitSystem}
              cameraXZ={cameraXZ}
              selectedEntity={selectedEntity}
              onSelectEntity={handleSelectEntity}
              onTeleportXZ={handleTeleportXZ}
            />
          ) : null}

          {/* Error Banner */}
          {appError || viewerError ? (
            <div className="viewport-error-banner" role="alert">
              <div className="error-banner-text">
                <strong>Error:</strong> {appError ?? viewerError}
              </div>
              <div className="error-banner-actions">
                {appError && lastFailedActionRef.current ? (
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => lastFailedActionRef.current?.()}
                  >
                    Retry
                  </button>
                ) : null}
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => {
                    setAppError(null);
                    setViewerError(null);
                  }}
                >
                  Dismiss
                </button>
              </div>
            </div>
          ) : null}

          {/* Empty / Welcome Quick-Start State */}
          {showWelcomeOverlay ? (
            <div className="viewport-welcome-overlay">
              <div className="welcome-surface">
                <p className="welcome-kicker">Spatial Reconstruction Studio</p>
                <h1 className="welcome-title">Turn room captures into photorealistic 3D spaces</h1>
                <p className="welcome-copy">
                  Run a real dual-mode reconstruction on any benchmark room below or upload 3 to 60
                  multi-view photographs with optional LiDAR or ARCore depth maps.
                </p>

                {datasets.length > 0 ? (
                  <div className="welcome-quick-grid">
                    {datasets.map((ds) => (
                      <button
                        key={ds.dataset_id}
                        type="button"
                        className="quick-room-btn"
                        onClick={() => void handleRunDataset(ds.dataset_id, 'lidar_rgbd')}
                      >
                        <img src={resolveApiUrl(ds.thumbnail_url)} alt={ds.name} />
                        <div className="quick-room-meta">
                          <span className="quick-room-name">{ds.name}</span>
                          <span className="mono-muted">
                            {formatArea(ds.ground_truth.floor_area_m2, unitSystem)} | H{' '}
                            {formatLength(ds.ground_truth.ceiling_height_m, unitSystem)}
                          </span>
                        </div>
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            </div>
          ) : null}

          {/* Active Reconstruction Status Pill */}
          {showReconstructingOverlay ? (
            <div className="reconstructing-hud" role="status" aria-live="polite">
              <div className="section-row-between">
                <span className="hud-title">{formatStageLabel(activeSession.current_stage)}</span>
                <span className="mono-amber">{Math.round(activeSession.progress_pct)}%</span>
              </div>
              <progress
                className="studio-progress"
                aria-label="Active reconstruction progress"
                value={activeSession.progress_pct}
                max={100}
              />
            </div>
          ) : null}

          {/* On-Screen Walkthrough Controls */}
          {cameraMode === 'fpv' && activeSession?.status === 'completed' ? (
            <FpvTouchControls
              onStep={(fwd, right) => viewerRef.current?.stepMove(fwd, right)}
            />
          ) : null}

          {/* Photo Match Controls */}
          {cameraMode === 'photo' && photoFrames.length > 0 ? (
            <PhotoOverlayBar
              frames={photoFrames}
              activeFrameId={activePhotoFrameId}
              onSelectFrame={handleSelectPhotoFrame}
              overlayStyle={photoOverlayStyle}
              onOverlayStyleChange={setPhotoOverlayStyle}
              opacity={photoOpacity}
              onOpacityChange={setPhotoOpacity}
              wipePct={photoWipePct}
              onWipePctChange={setPhotoWipePct}
            />
          ) : null}

          {/* Bottom-left subtle camera mode readout when live */}
          {activeSession?.status === 'completed' && cameraMode !== 'topdown' && cameraMode !== 'photo' ? (
            <div className="viewport-hud-pill" aria-hidden="true">
              <span>{cameraMode === 'fpv' ? 'FPV 1.65 m' : 'DOLLHOUSE ORBIT'}</span>
              <span className="hud-sep">|</span>
              <span>{renderMode.toUpperCase()}</span>
              <span className="hud-sep">|</span>
              <span>{lighting.replace('_', ' ').toUpperCase()}</span>
            </div>
          ) : null}
        </section>

        <RightInspectorDrawer
          open={rightOpen}
          onClose={() => setRightOpen(false)}
          measurements={activeMeasurementsWithLocal}
          qualityMetrics={activeSession?.quality_metrics}
          unitSystem={unitSystem}
          selectedEntity={selectedEntity}
          onSelectEntity={handleSelectEntity}
          renderMode={renderMode}
          onRenderModeChange={setRenderMode}
          lighting={lighting}
          onLightingChange={setLighting}
          exposure={exposure}
          onExposureChange={setExposure}
          ceilingCutaway={ceilingCutaway}
          onCeilingCutawayChange={setCeilingCutaway}
          showWallLabels={showWallLabels}
          onShowWallLabelsChange={setShowWallLabels}
          measureActive={measureActive}
          onToggleMeasure={() => setMeasureActive((p) => !p)}
          snapToCorners={snapToCorners}
          onSnapToCornersChange={setSnapToCorners}
          hasPendingPoint={Boolean(pendingPointA)}
          onCancelPending={() => viewerRef.current?.cancelPendingMeasurement()}
          annotations={annotations}
          onDeleteAnnotation={handleDeleteAnnotation}
          onClearAnnotations={handleClearAnnotations}
          onOpenScaleCalibration={() => {
            setCalibrateError(null);
            setCalibrateOpen(true);
          }}
        />
      </main>

      <ScaleCalibrationDialog
        open={calibrateOpen}
        onClose={() => setCalibrateOpen(false)}
        measurements={activeMeasurementsWithLocal}
        annotations={annotations}
        unitSystem={unitSystem}
        submitting={calibrating}
        error={calibrateError}
        onSubmit={(req) => void handleCalibrateSubmit(req)}
      />
    </div>
  );
}
export default App;
