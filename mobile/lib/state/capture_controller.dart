import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';

import '../models/contracts.dart';
import '../services/reconstruction_api_client.dart';
import '../services/sensor_bridge.dart';

/// Pure mathematical helper for keyframe gating and 360-degree yaw coverage.
abstract final class KeyframeGate {
  static const int yawSectorCount = 12;
  static const double defaultMinTranslationM = 0.25;
  static const double defaultMinRotationDeg = 15.0;
  static const double defaultMinBlurScore = 65.0;

  /// Euclidean translation distance in meters between two row-major 4x4 poses.
  static double translationDeltaM(List<double> poseA, List<double> poseB) {
    if (poseA.length != 16 || poseB.length != 16) return 0.0;
    final dx = poseA[3] - poseB[3];
    final dy = poseA[7] - poseB[7];
    final dz = poseA[11] - poseB[11];
    return math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  /// Geodesic rotation angle in degrees between two row-major 4x4 poses.
  static double rotationDeltaDeg(List<double> poseA, List<double> poseB) {
    if (poseA.length != 16 || poseB.length != 16) return 0.0;
    // Trace of R_A^T * R_B for row-major 4x4 matrices
    final dotCol0 =
        poseA[0] * poseB[0] + poseA[4] * poseB[4] + poseA[8] * poseB[8];
    final dotCol1 =
        poseA[1] * poseB[1] + poseA[5] * poseB[5] + poseA[9] * poseB[9];
    final dotCol2 =
        poseA[2] * poseB[2] + poseA[6] * poseB[6] + poseA[10] * poseB[10];
    final trace = dotCol0 + dotCol1 + dotCol2;
    final cosAngle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    return math.acos(cosAngle) * 180.0 / math.pi;
  }

  /// Maps a row-major 4x4 camera-to-world pose to a 30-degree yaw sector (0..11).
  static int yawSectorForPose(
    List<double> poseC2w4x4, {
    int sectorCount = yawSectorCount,
  }) {
    if (poseC2w4x4.length != 16) return 0;
    // OpenGL/ARKit/ARCore forward viewing axis is local -Z (column 2 negated)
    final forwardX = -poseC2w4x4[2];
    final forwardZ = -poseC2w4x4[10];
    var angle = math.atan2(forwardX, -forwardZ);
    if (angle < 0) angle += 2.0 * math.pi;
    final raw = (angle / (2.0 * math.pi) * sectorCount) + 1e-9;
    return raw.floor() % sectorCount;
  }

  /// Evaluates whether a candidate frame should trigger an automatic keyframe capture.
  static bool shouldAutoCapture({
    required TrackingQuality trackingState,
    required double blurScore,
    required List<double>? currentPose,
    required List<double>? lastCapturedPose,
    double minTranslationM = defaultMinTranslationM,
    double minRotationDeg = defaultMinRotationDeg,
    double minBlurScore = defaultMinBlurScore,
  }) {
    if (trackingState != TrackingQuality.normal) return false;
    if (blurScore < minBlurScore) return false;
    if (currentPose == null || currentPose.length != 16) return false;
    if (lastCapturedPose == null || lastCapturedPose.length != 16) return true;

    final tDelta = translationDeltaM(currentPose, lastCapturedPose);
    final rDelta = rotationDeltaDeg(currentPose, lastCapturedPose);
    return tDelta >= minTranslationM || rDelta >= minRotationDeg;
  }
}

/// Central ChangeNotifier state machine driving hardware capability detection,
/// guided room scanning, keyframe gating, bundle upload, and telemetry polling.
class CaptureController extends ChangeNotifier {
  CaptureController({
    this._sensorDriver,
    ReconstructionApiClient? apiClient,
    this.minTranslationM = KeyframeGate.defaultMinTranslationM,
    this.minRotationDeg = KeyframeGate.defaultMinRotationDeg,
    this.minBlurScore = KeyframeGate.defaultMinBlurScore,
    this.pollInterval = const Duration(milliseconds: 900),
  }) : _apiClient = apiClient ?? ReconstructionApiClient();

  SensorDriver? _sensorDriver;
  final ReconstructionApiClient _apiClient;
  final double minTranslationM;
  final double minRotationDeg;
  final double minBlurScore;
  final Duration pollInterval;

  StreamSubscription<PoseUpdateEvent>? _poseSubscription;
  Timer? _pollTimer;
  bool _captureInFlight = false;
  int _nextFrameSequence = 0;

  // Sensor & backend state
  DeviceCapabilities? capabilities;
  SensorMode activeMode = SensorMode.lidarRgbd;
  UnitSystem unitSystem = UnitSystem.metric;
  bool backendOnline = false;
  bool isLoadingHome = false;
  String? homeError;
  List<BenchmarkDatasetInfo> datasets = const [];
  List<SessionSummaryItem> recentSessions = const [];

  // Live capture state
  bool isScanning = false;
  bool autoCaptureEnabled = true;
  TrackingQuality trackingQuality = TrackingQuality.normal;
  double latestBlurScore = 0.0;
  double nearestSurfaceDistanceM = 0.0;
  double coverageRatio = 0.0;
  String guidanceMessage = 'Align camera toward a textured wall corner to begin.';
  final Set<int> visitedSectors = <int>{};
  List<double>? latestPose;
  final List<CapturedKeyframe> keyframes = <CapturedKeyframe>[];
  double? scaleReferenceM;
  String scaleReferenceType = 'ceiling_height';

  // Upload & reconstruction state
  bool isUploading = false;
  double uploadProgress = 0.0;
  ReconstructionResult? activeSession;
  String? sessionError;

  ReconstructionApiClient get apiClient => _apiClient;
  SensorDriver? get sensorDriver => _sensorDriver;
  String get serverBaseUrl => _apiClient.baseUrl;

  bool get canReconstruct => keyframes.length >= 3 && !isUploading;

  double get computedCoverageRatio =>
      visitedSectors.isEmpty ? coverageRatio : visitedSectors.length / KeyframeGate.yawSectorCount;

  Future<void> initialize() async {
    isLoadingHome = true;
    homeError = null;
    notifyListeners();

    try {
      _sensorDriver = await resolveSensorDriver(preferred: _sensorDriver);
      capabilities = await _sensorDriver!.getCapabilities();
      activeMode = capabilities!.recommendedMode;
    } catch (e) {
      homeError = 'Sensor initialization error: $e';
    }

    await refreshBackendData();
    isLoadingHome = false;
    notifyListeners();
  }

  Future<void> refreshBackendData() async {
    try {
      final health = await _apiClient.getHealth();
      backendOnline = health.isHealthy;
      if (backendOnline) {
        final results = await Future.wait([
          _apiClient.listDatasets(),
          _apiClient.listSessions(limit: 20),
        ]);
        datasets = results[0] as List<BenchmarkDatasetInfo>;
        recentSessions = results[1] as List<SessionSummaryItem>;
        homeError = null;
      }
    } catch (e) {
      backendOnline = false;
      homeError = 'Backend unreachable at ${_apiClient.baseUrl}';
    }
    notifyListeners();
  }

  Future<void> updateServerUrl(String newUrl) async {
    _apiClient.baseUrl = newUrl;
    await refreshBackendData();
  }

  void setUnitSystem(UnitSystem next) {
    if (unitSystem == next) return;
    unitSystem = next;
    notifyListeners();
  }

  void setActiveMode(SensorMode mode) {
    activeMode = mode;
    notifyListeners();
  }

  void setAutoCaptureEnabled(bool enabled) {
    autoCaptureEnabled = enabled;
    notifyListeners();
  }

  void setScaleReference({double? meters, String? referenceType}) {
    scaleReferenceM = meters;
    if (referenceType != null) scaleReferenceType = referenceType;
    notifyListeners();
  }

  Future<void> startScanSession() async {
    _sensorDriver ??= await resolveSensorDriver();
    keyframes.clear();
    visitedSectors.clear();
    _nextFrameSequence = 0;
    latestPose = null;
    coverageRatio = 0.0;
    latestBlurScore = 0.0;
    nearestSurfaceDistanceM = 0.0;
    sessionError = null;

    await _poseSubscription?.cancel();
    final res = await _sensorDriver!.startSession(
      mode: activeMode,
      captureDepth: activeMode != SensorMode.rgbOnly,
      captureConfidence: activeMode != SensorMode.rgbOnly,
      minTranslationM: minTranslationM,
      minRotationDeg: minRotationDeg,
    );
    final resolvedMode = res['activeMode'] as String?;
    if (resolvedMode != null) {
      activeMode = SensorMode.fromWire(resolvedMode);
    }

    isScanning = true;
    guidanceMessage = 'Slowly pan across the room keeping walls framed.';
    _poseSubscription = _sensorDriver!.poseStream.listen(handlePoseUpdate);
    notifyListeners();
  }

  void handlePoseUpdate(PoseUpdateEvent event) {
    trackingQuality = event.trackingState;
    latestBlurScore = event.blurScore;
    if (event.nearestSurfaceDistanceM != null) {
      nearestSurfaceDistanceM = event.nearestSurfaceDistanceM!;
    }
    if (event.guidanceMessage.isNotEmpty) {
      guidanceMessage = event.guidanceMessage;
    }
    if (event.poseC2w4x4 != null) {
      latestPose = event.poseC2w4x4;
      visitedSectors.add(KeyframeGate.yawSectorForPose(event.poseC2w4x4!));
    }
    coverageRatio = visitedSectors.isNotEmpty
        ? visitedSectors.length / KeyframeGate.yawSectorCount
        : event.coverageRatio;

    if (event.type == 'session_error') {
      sessionError = event.guidanceMessage;
    }

    if (autoCaptureEnabled && isScanning && !_captureInFlight && keyframes.length < 60) {
      final lastPose = keyframes.isEmpty ? null : keyframes.last.poseC2w4x4;
      final shouldCapture = KeyframeGate.shouldAutoCapture(
        trackingState: event.trackingState,
        blurScore: event.blurScore,
        currentPose: event.poseC2w4x4,
        lastCapturedPose: lastPose,
        minTranslationM: minTranslationM,
        minRotationDeg: minRotationDeg,
        minBlurScore: minBlurScore,
      );
      if (shouldCapture) {
        unawaited(captureKeyframe());
      }
    }

    notifyListeners();
  }

  Future<CapturedKeyframe?> captureKeyframe() async {
    if (_sensorDriver == null || _captureInFlight || keyframes.length >= 60) {
      return null;
    }
    _captureInFlight = true;
    try {
      final seq = _nextFrameSequence++;
      final nextId = 'frame_${seq.toString().padLeft(3, '0')}';
      final frame = await _sensorDriver!.captureKeyframe(frameId: nextId);
      keyframes.add(frame);
      if (frame.poseC2w4x4 != null) {
        visitedSectors.add(KeyframeGate.yawSectorForPose(frame.poseC2w4x4!));
        coverageRatio = visitedSectors.length / KeyframeGate.yawSectorCount;
      }
      guidanceMessage = 'Captured ${frame.frameId}. Continue panning smoothly.';
      notifyListeners();
      return frame;
    } catch (e) {
      guidanceMessage = 'Keyframe capture failed: $e';
      notifyListeners();
      return null;
    } finally {
      _captureInFlight = false;
    }
  }

  void deleteKeyframe(int index) {
    if (index < 0 || index >= keyframes.length) return;
    keyframes.removeAt(index);
    visitedSectors.clear();
    for (final kf in keyframes) {
      if (kf.poseC2w4x4 != null) {
        visitedSectors.add(KeyframeGate.yawSectorForPose(kf.poseC2w4x4!));
      }
    }
    coverageRatio = visitedSectors.length / KeyframeGate.yawSectorCount;
    notifyListeners();
  }

  Future<void> stopScanSession() async {
    await _poseSubscription?.cancel();
    _poseSubscription = null;
    if (_sensorDriver != null) {
      await _sensorDriver!.stopSession();
    }
    isScanning = false;
    notifyListeners();
  }

  CaptureBundleManifest buildManifest({String? sessionName}) {
    final caps = capabilities;
    final hasDepthFrames = keyframes.any((k) => k.hasDepth);
    final effectiveMode = hasDepthFrames ? activeMode : SensorMode.rgbOnly;

    return CaptureBundleManifest(
      sessionName: sessionName ?? 'RoomTwin Mobile Scan',
      sensorMode: effectiveMode,
      capturedAt: DateTime.now().toUtc().toIso8601String(),
      deviceInfo: caps == null
          ? null
          : DeviceInfo(
              platform: caps.platform == 'ios' || caps.platform == 'android'
                  ? caps.platform
                  : 'synthetic',
              deviceModel: caps.deviceModel,
              hasLidar: caps.supportsLidar,
              hasDepthApi: caps.supportsDepthApi,
            ),
      scaleReference: effectiveMode == SensorMode.rgbOnly && scaleReferenceM != null
          ? ScaleReference(
              referenceType: scaleReferenceType,
              knownDistanceM: scaleReferenceM!,
              label: 'User reference dimension',
            )
          : null,
      frames: keyframes.map((k) => k.toManifestFrame()).toList(growable: false),
    );
  }

  Future<ReconstructionResult?> uploadAndReconstruct({String? sessionName}) async {
    if (!canReconstruct) {
      sessionError = 'At least 3 keyframes are required to start reconstruction.';
      notifyListeners();
      return null;
    }

    await stopScanSession();
    isUploading = true;
    uploadProgress = 0.0;
    sessionError = null;
    notifyListeners();

    try {
      final manifest = buildManifest(sessionName: sessionName);
      final result = await _apiClient.uploadCaptureBundle(
        manifest: manifest,
        keyframes: List<CapturedKeyframe>.unmodifiable(keyframes),
        name: sessionName ?? 'RoomTwin Mobile Scan',
        scaleReferenceM: scaleReferenceM,
        onProgress: (p) {
          uploadProgress = p;
          notifyListeners();
        },
      );
      activeSession = result;
      isUploading = false;
      notifyListeners();
      startPollingSession(result.sessionId);
      return result;
    } catch (e) {
      isUploading = false;
      sessionError = e.toString();
      notifyListeners();
      return null;
    }
  }

  Future<ReconstructionResult?> reconstructBenchmarkDataset({
    required String datasetId,
    required String name,
    SensorMode mode = SensorMode.lidarRgbd,
  }) async {
    sessionError = null;
    isUploading = true;
    uploadProgress = 0.4;
    notifyListeners();

    try {
      final result = await _apiClient.createSessionFromDataset(
        datasetId: datasetId,
        mode: mode,
        name: name,
      );
      activeSession = result;
      isUploading = false;
      uploadProgress = 1.0;
      notifyListeners();
      startPollingSession(result.sessionId);
      return result;
    } catch (e) {
      isUploading = false;
      sessionError = e.toString();
      notifyListeners();
      return null;
    }
  }

  Future<ReconstructionResult?> openExistingSession(String sessionId) async {
    sessionError = null;
    try {
      final result = await _apiClient.getSession(sessionId);
      activeSession = result;
      notifyListeners();
      if (result.status == SessionStatus.queued ||
          result.status == SessionStatus.processing) {
        startPollingSession(result.sessionId);
      }
      return result;
    } catch (e) {
      sessionError = e.toString();
      notifyListeners();
      return null;
    }
  }

  void startPollingSession(String sessionId) {
    _pollTimer?.cancel();
    _pollTimer = Timer.periodic(pollInterval, (_) async {
      await pollSessionOnce(sessionId);
    });
  }

  Future<void> pollSessionOnce(String sessionId) async {
    try {
      final updated = await _apiClient.getSession(sessionId);
      activeSession = updated;
      if (updated.status == SessionStatus.completed ||
          updated.status == SessionStatus.failed) {
        _pollTimer?.cancel();
        _pollTimer = null;
        if (updated.status == SessionStatus.failed) {
          sessionError = updated.error?.message ?? 'Reconstruction pipeline failed.';
        }
      }
      notifyListeners();
    } catch (e) {
      sessionError = e.toString();
      _pollTimer?.cancel();
      _pollTimer = null;
      notifyListeners();
    }
  }

  Future<MeasurementAnnotation?> addMeasurement({
    required List<double> pointA,
    required List<double> pointB,
    String? label,
  }) async {
    final session = activeSession;
    if (session == null) return null;
    try {
      final annotation = await _apiClient.measureDistance(
        sessionId: session.sessionId,
        pointA: pointA,
        pointB: pointB,
        label: label,
        persist: true,
      );
      activeSession = await _apiClient.getSession(session.sessionId);
      notifyListeners();
      return annotation;
    } catch (e) {
      sessionError = e.toString();
      notifyListeners();
      return null;
    }
  }

  Future<ReconstructionResult?> calibrateScale({
    required double knownDistanceM,
    String? wallId,
    List<double>? pointA,
    List<double>? pointB,
  }) async {
    final session = activeSession;
    if (session == null) return null;
    try {
      final updated = await _apiClient.calibrateScale(
        sessionId: session.sessionId,
        knownDistanceM: knownDistanceM,
        wallId: wallId,
        pointA: pointA,
        pointB: pointB,
      );
      activeSession = updated;
      notifyListeners();
      return updated;
    } catch (e) {
      sessionError = e.toString();
      notifyListeners();
      return null;
    }
  }

  Future<bool> launchNativeArQuickLook() async {
    final session = activeSession;
    final usdz = session?.artifacts?.usdzUrl;
    if (usdz == null) return false;
    final driver = _sensorDriver ?? await resolveSensorDriver();
    try {
      final localPath = usdz.startsWith('/') && !usdz.startsWith('/api/')
          ? usdz
          : await _apiClient.downloadArtifactToTemp(
              relativeOrAbsoluteUrl: usdz,
              filename: '${session!.sessionId}_room.usdz',
            );
      return await driver.openArQuickLook(localPath);
    } catch (e) {
      sessionError = e.toString();
      notifyListeners();
      return false;
    }
  }

  Future<bool> launchAndroidSceneViewer() async {
    final session = activeSession;
    final glb = session?.artifacts?.glbUrl;
    if (glb == null) return false;
    final driver = _sensorDriver ?? await resolveSensorDriver();
    return driver.openSceneViewer(
      _apiClient.resolveArtifactUrl(glb),
      title: session?.name ?? 'RoomTwin 3D Room',
    );
  }

  Future<bool> openWebWalkthroughStudio(String url) async {
    final driver = _sensorDriver ?? await resolveSensorDriver();
    return driver.openExternalUrl(url);
  }

  void stopPolling() {
    _pollTimer?.cancel();
    _pollTimer = null;
  }

  @override
  void dispose() {
    stopPolling();
    unawaited(_poseSubscription?.cancel());
    unawaited(_sensorDriver?.disposeSession());
    _apiClient.close();
    super.dispose();
  }
}
