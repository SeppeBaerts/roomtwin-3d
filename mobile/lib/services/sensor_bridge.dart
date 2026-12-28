import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/services.dart';

import '../models/contracts.dart';

/// Locked platform channel identifiers from contracts/CONTRACTS.md Section 4.
abstract final class DepthChannelNames {
  static const String methodChannel = 'com.roomtwin.app/depth_scanner';
  static const String eventChannel = 'com.roomtwin.app/depth_stream';
}

/// Abstract interface for native depth/pose capture hardware so tests and
/// non-mobile hosts can inject a fake or [SimulatedSensorDriver].
abstract class SensorDriver {
  Stream<PoseUpdateEvent> get poseStream;

  Future<DeviceCapabilities> getCapabilities();

  Future<Map<String, dynamic>> startSession({
    required SensorMode mode,
    int targetFps = 30,
    bool captureDepth = true,
    bool captureConfidence = true,
    double minTranslationM = 0.25,
    double minRotationDeg = 15.0,
    String? outputDirectory,
  });

  Future<CapturedKeyframe> captureKeyframe({String? frameId});

  Future<Map<String, dynamic>> stopSession();

  Future<void> disposeSession();

  Future<Map<String, dynamic>> exportMeshAnchors();

  Future<bool> openArQuickLook(String usdzPath);

  Future<bool> openSceneViewer(String glbUrl, {String title = 'RoomTwin 3D Room'});

  Future<bool> openExternalUrl(String url);
}

/// Typed Flutter wrapper around the locked iOS Swift ARKit LiDAR and Android
/// Kotlin ARCore Depth API platform channels.
class NativeSensorBridge implements SensorDriver {
  NativeSensorBridge({
    MethodChannel? methodChannel,
    EventChannel? eventChannel,
  })  : _methodChannel =
            methodChannel ?? const MethodChannel(DepthChannelNames.methodChannel),
        _eventChannel =
            eventChannel ?? const EventChannel(DepthChannelNames.eventChannel);

  final MethodChannel _methodChannel;
  final EventChannel _eventChannel;
  Stream<PoseUpdateEvent>? _cachedStream;

  @override
  Stream<PoseUpdateEvent> get poseStream {
    return _cachedStream ??= _eventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => PoseUpdateEvent.fromMap(event as Map<Object?, Object?>));
  }

  @override
  Future<DeviceCapabilities> getCapabilities() async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'getCapabilities',
    );
    if (result == null) {
      throw const FormatException('Native getCapabilities returned null.');
    }
    return DeviceCapabilities.fromMap(result);
  }

  @override
  Future<Map<String, dynamic>> startSession({
    required SensorMode mode,
    int targetFps = 30,
    bool captureDepth = true,
    bool captureConfidence = true,
    double minTranslationM = 0.25,
    double minRotationDeg = 15.0,
    String? outputDirectory,
  }) async {
    final args = <String, dynamic>{
      'mode': mode.wireValue,
      'targetFps': targetFps,
      'captureDepth': captureDepth,
      'captureConfidence': captureConfidence,
      'minTranslationM': minTranslationM,
      'minRotationDeg': minRotationDeg,
      if (outputDirectory != null) 'outputDirectory': outputDirectory,
    };
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'startSession',
      args,
    );
    return (result ?? const {}).map((k, v) => MapEntry(k.toString(), v));
  }

  @override
  Future<CapturedKeyframe> captureKeyframe({String? frameId}) async {
    final args = frameId != null ? <String, dynamic>{'frameId': frameId} : null;
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'captureKeyframe',
      args,
    );
    if (result == null) {
      throw const FormatException('Native captureKeyframe returned null.');
    }
    return CapturedKeyframe.fromMap(result);
  }

  @override
  Future<Map<String, dynamic>> stopSession() async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'stopSession',
    );
    return (result ?? const {}).map((k, v) => MapEntry(k.toString(), v));
  }

  @override
  Future<void> disposeSession() async {
    await _methodChannel.invokeMapMethod<Object?, Object?>('disposeSession');
  }

  @override
  Future<Map<String, dynamic>> exportMeshAnchors() async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'exportMeshAnchors',
    );
    return (result ?? const {}).map((k, v) => MapEntry(k.toString(), v));
  }

  @override
  Future<bool> openArQuickLook(String usdzPath) async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'openArQuickLook',
      {'usdzPath': usdzPath},
    );
    return result?['opened'] == true;
  }

  @override
  Future<bool> openSceneViewer(String glbUrl, {String title = 'RoomTwin 3D Room'}) async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'openSceneViewer',
      {'glbUrl': glbUrl, 'title': title},
    );
    return result?['opened'] == true;
  }

  @override
  Future<bool> openExternalUrl(String url) async {
    final result = await _methodChannel.invokeMapMethod<Object?, Object?>(
      'openExternalUrl',
      {'url': url},
    );
    return result?['opened'] == true;
  }
}

/// Pure-Dart simulated sensor driver used automatically when native platform
/// channels are unavailable (desktop, web preview, emulator, or widget tests).
class SimulatedSensorDriver implements SensorDriver {
  SimulatedSensorDriver({
    this.capabilities = const DeviceCapabilities(
      platform: 'ios',
      deviceModel: 'Simulator (LiDAR Profile)',
      supportsLidar: true,
      supportsDepthApi: true,
      supportsSceneMesh: true,
      maxDepthRangeM: 5.0,
      recommendedMode: SensorMode.lidarRgbd,
    ),
    this.tickInterval = const Duration(milliseconds: 250),
  });

  final DeviceCapabilities capabilities;
  final Duration tickInterval;

  final StreamController<PoseUpdateEvent> _controller =
      StreamController<PoseUpdateEvent>.broadcast();
  Timer? _timer;
  int _step = 0;
  int _capturedCount = 0;
  bool _running = false;
  SensorMode _activeMode = SensorMode.lidarRgbd;

  @override
  Stream<PoseUpdateEvent> get poseStream => _controller.stream;

  @override
  Future<DeviceCapabilities> getCapabilities() async => capabilities;

  @override
  Future<Map<String, dynamic>> startSession({
    required SensorMode mode,
    int targetFps = 30,
    bool captureDepth = true,
    bool captureConfidence = true,
    double minTranslationM = 0.25,
    double minRotationDeg = 15.0,
    String? outputDirectory,
  }) async {
    _activeMode = mode;
    _running = true;
    _step = 0;
    _capturedCount = 0;
    _timer?.cancel();
    _timer = Timer.periodic(tickInterval, (_) => _emitSimulatedPose());
    _emitSimulatedPose();
    return {
      'started': true,
      'activeMode': _activeMode.wireValue,
      'sessionStartIso': DateTime.now().toUtc().toIso8601String(),
    };
  }

  void _emitSimulatedPose() {
    if (!_running || _controller.isClosed) return;
    final yawRad = (_step * 15.0) * math.pi / 180.0;
    const radius = 1.65;
    final tx = math.sin(yawRad) * 0.45;
    final tz = math.cos(yawRad) * radius;
    final pose = buildYawPoseMatrix(yawRad: yawRad, tx: tx, ty: 1.45, tz: tz);
    final coverage = ((_step % 12) + 1) / 12.0;

    _controller.add(
      PoseUpdateEvent(
        type: 'pose_update',
        timestampMs: DateTime.now().millisecondsSinceEpoch,
        trackingState: TrackingQuality.normal,
        poseC2w4x4: pose,
        estimatedFloorY: 0.0,
        nearestSurfaceDistanceM: 2.1 + 0.3 * math.sin(yawRad),
        coverageRatio: coverage.clamp(0.0, 1.0),
        blurScore: 175.0 + 25.0 * math.cos(yawRad),
        shouldCaptureKeyframe: _step % 2 == 0,
        guidanceMessage: coverage >= 1.0
            ? 'Full 360-degree coverage reached. Ready to reconstruct.'
            : 'Slowly pan right along the next wall corner.',
      ),
    );
    _step += 1;
  }

  @override
  Future<CapturedKeyframe> captureKeyframe({String? frameId}) async {
    final id = frameId ?? 'frame_${_capturedCount.toString().padLeft(3, '0')}';
    final yawRad = (_capturedCount * 30.0) * math.pi / 180.0;
    final pose = buildYawPoseMatrix(
      yawRad: yawRad,
      tx: math.sin(yawRad) * 0.4,
      ty: 1.45,
      tz: math.cos(yawRad) * 1.4,
    );
    final hasDepth = _activeMode != SensorMode.rgbOnly;
    final keyframe = CapturedKeyframe(
      frameId: id,
      rgbPath: '/tmp/roomtwin_sim/$id.jpg',
      depthPath: hasDepth ? '/tmp/roomtwin_sim/${id}_depth.png' : null,
      confidencePath: hasDepth ? '/tmp/roomtwin_sim/${id}_conf.png' : null,
      depthScaleMPerUnit: hasDepth ? 0.001 : null,
      timestampMs: DateTime.now().millisecondsSinceEpoch,
      trackingState: TrackingQuality.normal,
      blurScore: 188.0,
      intrinsics: const CameraIntrinsics(
        width: 640,
        height: 480,
        fx: 525.0,
        fy: 525.0,
        cx: 320.0,
        cy: 240.0,
      ),
      poseC2w4x4: pose,
    );
    _capturedCount += 1;
    return keyframe;
  }

  @override
  Future<Map<String, dynamic>> stopSession() async {
    _running = false;
    _timer?.cancel();
    _timer = null;
    return {
      'stopped': true,
      'capturedFrameCount': _capturedCount,
    };
  }

  @override
  Future<void> disposeSession() async {
    await stopSession();
    if (!_controller.isClosed) {
      await _controller.close();
    }
  }

  @override
  Future<Map<String, dynamic>> exportMeshAnchors() async => {
        'anchorCount': 0,
        'totalVertices': 0,
        'totalFaces': 0,
        'anchors': const <Map<String, dynamic>>[],
      };

  @override
  Future<bool> openArQuickLook(String usdzPath) async => true;

  @override
  Future<bool> openSceneViewer(String glbUrl, {String title = 'RoomTwin 3D Room'}) async =>
      true;

  @override
  Future<bool> openExternalUrl(String url) async => true;

  /// Helper producing a row-major 4x4 right-handed Y-up rotation + translation matrix.
  static List<double> buildYawPoseMatrix({
    required double yawRad,
    double tx = 0.0,
    double ty = 1.45,
    double tz = 0.0,
  }) {
    final c = math.cos(yawRad);
    final s = math.sin(yawRad);
    return [
      c, 0.0, s, tx,
      0.0, 1.0, 0.0, ty,
      -s, 0.0, c, tz,
      0.0, 0.0, 0.0, 1.0,
    ];
  }
}

/// Resolves the native platform bridge, gracefully falling back to
/// [SimulatedSensorDriver] when running without a registered native plugin.
Future<SensorDriver> resolveSensorDriver({
  SensorDriver? preferred,
}) async {
  if (preferred != null) return preferred;
  final native = NativeSensorBridge();
  try {
    await native.getCapabilities();
    return native;
  } on MissingPluginException {
    return SimulatedSensorDriver();
  } on PlatformException {
    return SimulatedSensorDriver();
  }
}
