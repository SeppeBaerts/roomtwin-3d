import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import {
  ApiError,
  apiClient,
  resolveApiUrl,
  resolveArtifactUrl,
  subscribeToSession,
} from './api/client';
import { FloorplanPanel } from './components/FloorplanPanel';
import { FpvTouchControls } from './components/FpvTouchControls';
import { CloseIcon, SplitGripIcon } from './components/Icons';
import { LeftCaptureDrawer } from './components/LeftCaptureDrawer';
import { MobileSummaryCard } from './components/MobileSummaryCard';
import { OnboardingScreen } from './components/OnboardingScreen';
import { PhotoOverlayBar, type PhotoFitMode } from './components/PhotoOverlayBar';
import { RightInspectorDrawer } from './components/RightInspectorDrawer';
import { ScaleCalibrationDialog } from './components/ScaleCalibrationDialog';
import { TopStudioBar } from './components/TopStudioBar';
import { ViewportOverlays, type TouchReticleState } from './components/ViewportOverlays';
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
  computeNearestClearance,
  computeSnapshotFilename,
  extractSnapCandidates,
  getDefaultPhotoFitMode,
  polygonBoundsXZ,
} from './utils/geometry';
import { formatLength, formatStageLabel } from './utils/units';
import { RoomSceneManager } from './viewer/RoomSceneManager';

const QUICK_RENDER_MODES: Array<{ id: RenderMode; label: string; shortLabel: string }> = [
  { id: 'pbr', label: 'PBR', shortLabel: 'PBR' },
  { id: 'pointcloud', label: 'Point Cloud', shortLabel: 'Cloud' },
  { id: 'clay', label: 'Clay', shortLabel: 'Clay' },
];

export function App() {
  const canvasHostRef = useRef<HTMLDivElement>(null);
  const viewportStageRef = useRef<HTMLDivElement>(null);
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
  const [exposure, setExposure] = useState(1.08);
  const [fovDeg, setFovDeg] = useState(60);
  const [gyroEnabled, setGyroEnabled] = useState(false);
  const [gyroNotice, setGyroNotice] = useState<string | null>(null);
  const gyroSupported =
    typeof window !== 'undefined' && 'DeviceOrientationEvent' in window;
  const [ceilingCutaway, setCeilingCutaway] = useState(true);
  const [showWallLabels, setShowWallLabels] = useState(true);
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('metric');
  const [tourActive, setTourActive] = useState(false);

  const [measureActive, setMeasureActive] = useState(false);
  const [snapToCorners, setSnapToCorners] = useState(true);
  const [pendingPointA, setPendingPointA] = useState<Vec3 | null>(null);
  const [annotations, setAnnotations] = useState<MeasurementAnnotation[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<string | null>(null);

  const [activePhotoFrameId, setActivePhotoFrameId] = useState<string | null>(null);
  const [photoOverlayStyle, setPhotoOverlayStyle] = useState<PhotoOverlayStyle>('crossfade');
  const [photoFitMode, setPhotoFitMode] = useState<PhotoFitMode>(() =>
    typeof window !== 'undefined'
      ? getDefaultPhotoFitMode(window.innerWidth, window.innerHeight)
      : 'cover',
  );
  const [photoOpacity, setPhotoOpacity] = useState(0.45);
  const [photoWipePct, setPhotoWipePct] = useState(50);
  const [draggingWipe, setDraggingWipe] = useState(false);

  const [projectedLabels, setProjectedLabels] = useState<ProjectedLabel[]>([]);
  const [touchReticle, setTouchReticle] = useState<TouchReticleState | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [appError, setAppError] = useState<string | null>(null);
  const [calibrateOpen, setCalibrateOpen] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrateError, setCalibrateError] = useState<string | null>(null);

  const [cameraXZ, setCameraXZ] = useState<Vec2>([0, 0]);

  const inOnboarding = !activeSession && !reconstructing;

  const photoFrames = useMemo(
    () => activeSession?.artifacts?.preview_frames ?? [],
    [activeSession],
  );
  const activePhotoFrame = useMemo(
    () =>
      photoFrames.find((f) => f.frame_id === activePhotoFrameId) ??
      photoFrames.find((f) => f.frame_id === 'frame_001') ??
      photoFrames[1] ??
      photoFrames[0] ??
      null,
    [photoFrames, activePhotoFrameId],
  );

  const measurements = activeSession?.measurements ?? null;

  const selectedFurniture = useMemo(
    () => measurements?.furniture.find((item) => item.mesh_node_name === selectedEntity) ?? null,
    [measurements, selectedEntity],
  );

  const nearestClearance = useMemo(
    () => (selectedFurniture && measurements ? computeNearestClearance(selectedFurniture, measurements) : null),
    [selectedFurniture, measurements],
  );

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
      // Non-fatal; datasets card surfaces backend availability issues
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

  const measurePickRef = useRef(handleMeasurePick);
  measurePickRef.current = handleMeasurePick;

  // Mount Three.js manager when studio view is active
  useEffect(() => {
    if (inOnboarding) return;
    const host = canvasHostRef.current;
    if (!host) return;
    const manager = new RoomSceneManager(host, {
      onEntitySelect: (nodeName) => setSelectedEntity(nodeName),
      onMeasurePick: (a, b) => {
        void measurePickRef.current(a, b);
      },
      onPendingPointChange: (pt) => setPendingPointA(pt),
      onTouchReticleChange: (reticle) => setTouchReticle(reticle),
      onProjectedLabelsChange: (labels) => setProjectedLabels(labels),
      onTourStateChange: (active) => setTourActive(active),
      onLoadStateChange: (state) => {
        setViewerError(state.error);
      },
    });
    manager.setCameraMode(cameraMode);
    manager.setRenderMode(renderMode);
    manager.setLighting(lighting);
    manager.setExposure(exposure);
    manager.setFovDeg?.(fovDeg);
    manager.setCeilingCutaway(ceilingCutaway);
    manager.setShowWallLabels(showWallLabels);
    manager.setUnitSystem(unitSystem);
    viewerRef.current = manager;

    if (activeSession?.status === 'completed' && activeSession.artifacts?.glb_url) {
      void manager.loadSession({
        sessionId: activeSession.session_id,
        glbUrl: resolveArtifactUrl(activeSession.artifacts.glb_url, activeSession.revision),
        plyUrl: activeSession.artifacts.ply_url
          ? resolveArtifactUrl(activeSession.artifacts.ply_url, activeSession.revision)
          : null,
        measurements: activeSession.measurements ?? null,
        photoFrames: activeSession.artifacts.preview_frames ?? [],
      });
    }

    return () => {
      manager.dispose();
      viewerRef.current = null;
    };
    // Intentionally scoped to onboarding/studio transitions so viewer state isn't torn down on UI toggles
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inOnboarding]);

  useEffect(() => {
    void loadDatasets();
    void refreshSessions();
    return () => stopSubscription();
  }, [loadDatasets, refreshSessions, stopSubscription]);

  useEffect(() => {
    viewerRef.current?.setCameraMode(cameraMode);
    if (cameraMode !== 'fpv' && gyroEnabled) {
      setGyroEnabled(false);
    }
    if (cameraMode === 'topdown' && window.__ROOMTWIN_VIEWER__) {
      const state = window.__ROOMTWIN_VIEWER__.getState();
      setCameraXZ([state.cameraPosition[0], state.cameraPosition[2]]);
    }
  }, [cameraMode, gyroEnabled]);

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
    viewerRef.current?.setFovDeg?.(fovDeg);
  }, [fovDeg]);

  useEffect(() => {
    viewerRef.current?.setGyroEnabled?.(gyroEnabled);
  }, [gyroEnabled]);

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

  useEffect(() => {
    viewerRef.current?.setPhotoFitMode?.(photoFitMode);
  }, [photoFitMode]);

  const applyCompletedSession = useCallback((result: ReconstructionResult) => {
    setActiveSession(result);
    setReconstructing(false);
    setTourActive(false);
    setAnnotations(result.measurements?.annotations ?? []);
    const frames = result.artifacts?.preview_frames ?? [];
    const preferredFrame =
      frames.find((f) => f.frame_id === 'frame_001') ?? frames[1] ?? frames[0] ?? null;
    setActivePhotoFrameId(preferredFrame?.frame_id ?? null);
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

  const handleToggleTour = useCallback(() => {
    if (tourActive) {
      viewerRef.current?.stopGuidedTour();
      setTourActive(false);
    } else {
      setCameraMode('fpv');
      setMeasureActive(false);
      const started = viewerRef.current?.startGuidedTour() ?? false;
      setTourActive(Boolean(started));
    }
  }, [tourActive]);

  const updateWipeFromClientX = useCallback((clientX: number) => {
    const stage = viewportStageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100)));
    setPhotoWipePct(pct);
  }, []);

  const handleWipePointerDown = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.stopPropagation();
      e.currentTarget.setPointerCapture?.(e.pointerId);
      setDraggingWipe(true);
      updateWipeFromClientX(e.clientX);
    },
    [updateWipeFromClientX],
  );

  const handleWipePointerMove = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      if (!draggingWipe) return;
      e.preventDefault();
      e.stopPropagation();
      updateWipeFromClientX(e.clientX);
    },
    [draggingWipe, updateWipeFromClientX],
  );

  const handleWipePointerUp = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDraggingWipe(false);
  }, []);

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
          name: `${ds?.name ?? datasetId} (${mode === 'lidar_rgbd' ? 'LiDAR' : 'Photo'})`,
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

  const handleNewCapture = useCallback(() => {
    stopSubscription();
    viewerRef.current?.clearSession();
    setActiveSession(null);
    setReconstructing(false);
    setMeasureActive(false);
    setPendingPointA(null);
    setAnnotations([]);
    setSelectedEntity(null);
    setProjectedLabels([]);
    setCameraMode('dollhouse');
    setAppError(null);
    setViewerError(null);
  }, [stopSubscription]);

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

  const handleUndoAnnotation = useCallback(() => {
    setAnnotations((prev) => {
      if (prev.length === 0) return prev;
      const next = prev.slice(0, -1);
      viewerRef.current?.setAnnotations(next);
      return next;
    });
  }, []);

  const handleClearAnnotations = useCallback(() => {
    setAnnotations([]);
    viewerRef.current?.setAnnotations([]);
  }, []);

  const handleCycleRenderMode = useCallback(() => {
    setRenderMode((prev) => {
      const idx = QUICK_RENDER_MODES.findIndex((m) => m.id === prev);
      const nextIdx = idx >= 0 ? (idx + 1) % QUICK_RENDER_MODES.length : 0;
      return QUICK_RENDER_MODES[nextIdx].id;
    });
  }, []);

  const handleToggleGyro = useCallback(async () => {
    if (gyroEnabled) {
      setGyroEnabled(false);
      setGyroNotice(null);
      return;
    }
    if (!gyroSupported) {
      setGyroNotice('Motion sensor unavailable on this device. Drag to look around.');
      return;
    }
    try {
      const evtCtor = DeviceOrientationEvent as unknown as {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      };
      if (typeof evtCtor.requestPermission === 'function') {
        const perm = await evtCtor.requestPermission();
        if (perm !== 'granted') {
          setGyroEnabled(false);
          setGyroNotice('Motion sensor access denied. Drag to look around instead.');
          return;
        }
      }
      setGyroNotice(null);
      setCameraMode('fpv');
      setGyroEnabled(true);
    } catch {
      setGyroEnabled(false);
      setGyroNotice('Motion sensor could not be enabled. Drag to look around.');
    }
  }, [gyroEnabled, gyroSupported]);

  const handleSaveSnapshot = useCallback(() => {
    const dataUrl = viewerRef.current?.captureSnapshotDataUrl?.() ?? null;
    if (!dataUrl) {
      setAppError('Could not capture 3D snapshot in this browser context.');
      return;
    }
    const filename = computeSnapshotFilename(
      activeSession?.name ?? activeSession?.dataset_id ?? 'room',
      cameraMode,
    );
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }, [activeSession?.dataset_id, activeSession?.name, cameraMode]);

  const currentQuickRender =
    QUICK_RENDER_MODES.find((m) => m.id === renderMode) ?? QUICK_RENDER_MODES[0];
  const nextQuickRender =
    QUICK_RENDER_MODES[
      (QUICK_RENDER_MODES.findIndex((m) => m.id === currentQuickRender.id) + 1) %
        QUICK_RENDER_MODES.length
    ];

  const activeMeasurementsWithLocal = useMemo(() => {
    if (!measurements) return null;
    return {
      ...measurements,
      annotations,
    };
  }, [measurements, annotations]);

  const showReconstructingOverlay =
    activeSession && (activeSession.status === 'queued' || activeSession.status === 'processing');

  return (
    <div className="studio-shell">
      <TopStudioBar
        mode={inOnboarding ? 'onboarding' : 'studio'}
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
        onToggleLeft={() => {
          setLeftOpen((prev) => {
            const next = !prev;
            if (next && typeof window !== 'undefined' && window.innerWidth < 960) {
              setRightOpen(false);
            }
            return next;
          });
        }}
        rightOpen={rightOpen}
        onToggleRight={() => {
          setRightOpen((prev) => {
            const next = !prev;
            if (next && typeof window !== 'undefined' && window.innerWidth < 960) {
              setLeftOpen(false);
            }
            return next;
          });
        }}
        hasPhotoFrames={photoFrames.length > 0}
        measureActive={measureActive}
        onToggleMeasure={() => setMeasureActive((p) => !p)}
        onNewCapture={handleNewCapture}
        onSaveSnapshot={handleSaveSnapshot}
      />

      {inOnboarding ? (
        <OnboardingScreen
          datasets={datasets}
          datasetsLoading={datasetsLoading}
          datasetsError={datasetsError}
          onRetryDatasets={() => void loadDatasets()}
          reconstructing={reconstructing}
          unitSystem={unitSystem}
          onRunDataset={(id, mode) => void handleRunDataset(id, mode)}
          onRunUpload={(payload) => void handleRunUpload(payload)}
        />
      ) : (
        <main className="studio-workspace">
          {leftOpen || rightOpen ? (
            <div
              className="mobile-sheet-backdrop"
              aria-hidden="true"
              onClick={() => {
                setLeftOpen(false);
                setRightOpen(false);
              }}
            />
          ) : null}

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

          <section className="viewport-frame" aria-label="3D room viewport">
            <div className="viewport-stage" ref={viewportStageRef}>
              <div className="webgl-canvas-host" ref={canvasHostRef} />

              {cameraMode === 'photo' && activePhotoFrame ? (
                <div
                  className={`photo-comparison-layer ${
                    photoFitMode === 'contain' && photoOverlayStyle === 'split'
                      ? 'is-fit-split'
                      : ''
                  }`}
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
                    className={`photo-comparison-img ${photoFitMode === 'contain' ? 'is-fit' : 'is-fill'}`}
                  />
                </div>
              ) : null}

              {cameraMode === 'photo' && activePhotoFrame && photoOverlayStyle === 'split' ? (
                <div
                  role="slider"
                  tabIndex={0}
                  aria-label="Drag to adjust photo split wipe"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={photoWipePct}
                  className={`photo-wipe-divider ${draggingWipe ? 'is-dragging' : ''}`}
                  style={{ left: `${photoWipePct}%` }}
                  onPointerDown={handleWipePointerDown}
                  onPointerMove={handleWipePointerMove}
                  onPointerUp={handleWipePointerUp}
                  onPointerCancel={handleWipePointerUp}
                  onKeyDown={(e) => {
                    if (e.key === 'ArrowLeft') {
                      e.preventDefault();
                      setPhotoWipePct((p) => Math.max(0, p - 5));
                    } else if (e.key === 'ArrowRight') {
                      e.preventDefault();
                      setPhotoWipePct((p) => Math.min(100, p + 5));
                    }
                  }}
                >
                  <span className="photo-wipe-tag photo-wipe-tag-left" aria-hidden="true">
                    Photo
                  </span>
                  <span className="photo-wipe-handle" aria-hidden="true">
                    <SplitGripIcon width={14} height={14} />
                  </span>
                  <span className="photo-wipe-tag photo-wipe-tag-right" aria-hidden="true">
                    3D Twin
                  </span>
                </div>
              ) : null}

              <ViewportOverlays
                labels={
                  cameraMode === 'topdown'
                    ? []
                    : cameraMode === 'fpv'
                      ? projectedLabels.filter((l) => l.kind !== 'wall')
                      : projectedLabels
                }
                touchReticle={
                  measureActive && cameraMode !== 'topdown' && cameraMode !== 'photo'
                    ? touchReticle
                    : null
                }
              />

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
                  onSelectEntity={(nodeName) => {
                    setSelectedEntity(nodeName);
                    viewerRef.current?.selectEntity(nodeName, false);
                  }}
                  onTeleportXZ={handleTeleportXZ}
                />
              ) : null}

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

              {showReconstructingOverlay ? (
                <div className="reconstructing-hud" role="status" aria-live="polite">
                  <div className="section-row-between">
                    <span className="hud-title">{formatStageLabel(activeSession.current_stage)}</span>
                    <span className="mono-value">{Math.round(activeSession.progress_pct)}%</span>
                  </div>
                  <progress
                    className="studio-progress"
                    aria-label="Active reconstruction progress"
                    value={activeSession.progress_pct}
                    max={100}
                  />
                </div>
              ) : null}

              {selectedFurniture && !measureActive && cameraMode !== 'photo' ? (
                <div
                  className="furniture-inspect-card"
                  role="region"
                  aria-label="Selected furniture details"
                >
                  <div className="furniture-inspect-body">
                    <div className="furniture-inspect-title-row">
                      <span className="furniture-inspect-name">{selectedFurniture.label}</span>
                      <span className="furniture-inspect-cat">{selectedFurniture.category}</span>
                    </div>
                    <span className="furniture-inspect-dims mono-value">
                      {formatLength(selectedFurniture.dimensions_xyz[0], unitSystem)} x{' '}
                      {formatLength(selectedFurniture.dimensions_xyz[2], unitSystem)} x{' '}
                      {formatLength(selectedFurniture.dimensions_xyz[1], unitSystem)}
                    </span>
                    {nearestClearance ? (
                      <span className="furniture-inspect-clearance">
                        {formatLength(nearestClearance.distanceM, unitSystem)} clearance to{' '}
                        {nearestClearance.targetLabel}
                      </span>
                    ) : null}
                  </div>
                  <button
                    type="button"
                    className="icon-btn icon-btn-sm"
                    aria-label="Dismiss furniture details"
                    onClick={() => {
                      setSelectedEntity(null);
                      viewerRef.current?.selectEntity(null, false);
                    }}
                  >
                    <CloseIcon width={13} height={13} />
                  </button>
                </div>
              ) : null}

              {measureActive && cameraMode !== 'topdown' && cameraMode !== 'photo' ? (
                <div className="measure-status-chip" role="status" aria-live="polite">
                  <span className="measure-status-text">
                    {pendingPointA ? 'Pick Point B' : 'Pick Point A'}
                  </span>
                  {pendingPointA ? (
                    <button
                      type="button"
                      className="measure-chip-action"
                      onClick={() => viewerRef.current?.cancelPendingMeasurement()}
                    >
                      Cancel
                    </button>
                  ) : null}
                  {annotations.length > 0 ? (
                    <>
                      <button
                        type="button"
                        className="measure-chip-action"
                        onClick={handleUndoAnnotation}
                      >
                        Undo
                      </button>
                      <button
                        type="button"
                        className="measure-chip-action"
                        onClick={handleClearAnnotations}
                      >
                        Clear
                      </button>
                    </>
                  ) : null}
                  {measurements?.scale_calibrated === false ? (
                    <button
                      type="button"
                      className="measure-chip-action is-accent"
                      onClick={() => {
                        setCalibrateError(null);
                        setCalibrateOpen(true);
                      }}
                    >
                      Calibrate
                    </button>
                  ) : null}
                </div>
              ) : null}

              {cameraMode === 'fpv' && activeSession?.status === 'completed' ? (
                <FpvTouchControls
                  onStep={(fwd, right) => viewerRef.current?.stepMove(fwd, right)}
                />
              ) : null}

              {cameraMode === 'photo' && photoFrames.length > 0 ? (
                <PhotoOverlayBar
                  frames={photoFrames}
                  activeFrameId={activePhotoFrame?.frame_id ?? activePhotoFrameId}
                  onSelectFrame={handleSelectPhotoFrame}
                  overlayStyle={photoOverlayStyle}
                  onOverlayStyleChange={setPhotoOverlayStyle}
                  opacity={photoOpacity}
                  onOpacityChange={setPhotoOpacity}
                  fitMode={photoFitMode}
                  onFitModeChange={setPhotoFitMode}
                />
              ) : null}

              {activeSession?.status === 'completed' &&
              cameraMode !== 'topdown' &&
              cameraMode !== 'photo' ? (
                <>
                  {!selectedFurniture ? (
                    <div className="viewport-hud-pill" aria-hidden="true">
                      <span>{cameraMode === 'fpv' ? 'Walkthrough 1.58 m' : 'Dollhouse 3D'}</span>
                      <span className="hud-sep">|</span>
                      <span>{renderMode.toUpperCase()}</span>
                    </div>
                  ) : null}

                  <div
                    className="viewport-quick-controls"
                    role="toolbar"
                    aria-label="Quick immersion and render controls"
                  >
                    <button
                      type="button"
                      className={`viewport-quick-pill desktop-inline-chrome ${tourActive ? 'is-active' : ''}`}
                      aria-pressed={tourActive}
                      onClick={handleToggleTour}
                    >
                      {tourActive ? 'Stop Tour' : 'Play Tour'}
                    </button>

                    <button
                      type="button"
                      className={`viewport-quick-pill mobile-inline-chrome ${tourActive ? 'is-active' : ''}`}
                      aria-pressed={tourActive}
                      onClick={handleToggleTour}
                    >
                      {tourActive ? 'Stop' : 'Tour'}
                    </button>

                    {cameraMode === 'fpv' && gyroSupported ? (
                      <button
                        type="button"
                        className={`viewport-quick-pill mobile-inline-chrome ${gyroEnabled ? 'is-active' : ''}`}
                        aria-pressed={gyroEnabled}
                        onClick={() => void handleToggleGyro()}
                      >
                        Gyro
                      </button>
                    ) : null}

                    <div
                      className="viewport-render-pill-group desktop-inline-chrome"
                      role="group"
                      aria-label="Quick render mode"
                    >
                      {QUICK_RENDER_MODES.map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          aria-pressed={renderMode === m.id}
                          className={`viewport-render-btn ${renderMode === m.id ? 'is-active' : ''}`}
                          onClick={() => setRenderMode(m.id)}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>

                    <button
                      type="button"
                      className="viewport-quick-pill mobile-inline-chrome"
                      onClick={handleCycleRenderMode}
                      aria-label={`View: ${currentQuickRender.shortLabel}. Tap to switch to ${nextQuickRender.shortLabel}`}
                    >
                      View: {currentQuickRender.shortLabel}
                    </button>
                  </div>
                </>
              ) : null}
            </div>
          </section>

          <MobileSummaryCard
            measurements={activeMeasurementsWithLocal}
            cameraMode={cameraMode}
            onCameraModeChange={(mode) => {
              setCameraMode(mode);
              if (mode === 'photo' && (activePhotoFrame?.frame_id ?? activePhotoFrameId)) {
                viewerRef.current?.setPhotoFrame(activePhotoFrame?.frame_id ?? activePhotoFrameId);
              }
            }}
            unitSystem={unitSystem}
            hasPhotoFrames={photoFrames.length > 0}
            onOpenDetails={() => {
              setLeftOpen(false);
              setRightOpen(true);
            }}
            onOpenScaleCalibration={() => {
              setCalibrateError(null);
              setCalibrateOpen(true);
            }}
          />

          <RightInspectorDrawer
            open={rightOpen}
            onClose={() => setRightOpen(false)}
            cameraMode={cameraMode}
            measurements={activeMeasurementsWithLocal}
            artifacts={activeSession?.artifacts}
            revision={activeSession?.revision}
            sessionId={activeSession?.session_id ?? null}
            sessionTitle={activeSession?.name}
            qualityMetrics={activeSession?.quality_metrics}
            unitSystem={unitSystem}
            onUnitSystemChange={setUnitSystem}
            selectedEntity={selectedEntity}
            onSelectEntity={handleSelectEntity}
            renderMode={renderMode}
            onRenderModeChange={setRenderMode}
            lighting={lighting}
            onLightingChange={setLighting}
            exposure={exposure}
            onExposureChange={setExposure}
            fovDeg={fovDeg}
            onFovDegChange={setFovDeg}
            gyroSupported={gyroSupported}
            gyroEnabled={gyroEnabled}
            gyroNotice={gyroNotice}
            onToggleGyro={() => void handleToggleGyro()}
            onSaveSnapshot={handleSaveSnapshot}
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
      )}

      {inOnboarding && (appError || viewerError) ? (
        <div className="global-toast-error" role="alert">
          <span>{appError ?? viewerError}</span>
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
      ) : null}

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
