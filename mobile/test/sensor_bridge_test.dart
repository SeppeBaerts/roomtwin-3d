import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roomtwin_mobile/models/contracts.dart';
import 'package:roomtwin_mobile/services/sensor_bridge.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const methodChannel = MethodChannel(DepthChannelNames.methodChannel);
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  tearDown(() {
    messenger.setMockMethodCallHandler(methodChannel, null);
  });

  group('NativeSensorBridge MethodChannel contract', () {
    test('parses iOS LiDAR capabilities', () async {
      final calls = <String>[];
      messenger.setMockMethodCallHandler(methodChannel, (call) async {
        calls.add(call.method);
        if (call.method == 'getCapabilities') {
          return {
            'platform': 'ios',
            'deviceModel': 'iPhone16,2',
            'supportsLidar': true,
            'supportsDepthApi': true,
            'supportsSceneMesh': true,
            'maxDepthRangeM': 5.0,
            'recommendedMode': 'lidar_rgbd',
          };
        }
        return null;
      });

      final bridge = NativeSensorBridge();
      final caps = await bridge.getCapabilities();

      expect(calls, ['getCapabilities']);
      expect(caps.platform, 'ios');
      expect(caps.supportsLidar, true);
      expect(caps.supportsSceneMesh, true);
      expect(caps.recommendedMode, SensorMode.lidarRgbd);
      expect(caps.hardwareBadgeLabel, 'iOS LiDAR');
    });

    test('parses Android ARCore Depth capabilities', () async {
      messenger.setMockMethodCallHandler(methodChannel, (call) async {
        return {
          'platform': 'android',
          'deviceModel': 'Google Pixel 9 Pro',
          'supportsLidar': false,
          'supportsDepthApi': true,
          'supportsSceneMesh': false,
          'maxDepthRangeM': 5.0,
          'recommendedMode': 'arcore_depth',
        };
      });

      final bridge = NativeSensorBridge();
      final caps = await bridge.getCapabilities();

      expect(caps.platform, 'android');
      expect(caps.supportsLidar, false);
      expect(caps.supportsDepthApi, true);
      expect(caps.recommendedMode, SensorMode.arcoreDepth);
      expect(caps.hardwareBadgeLabel, 'Android ARCore Depth');
    });

    test('parses RGB-only fallback capabilities and captures keyframe', () async {
      MethodCall? startCall;
      messenger.setMockMethodCallHandler(methodChannel, (call) async {
        switch (call.method) {
          case 'getCapabilities':
            return {
              'platform': 'android',
              'deviceModel': 'Budget Device',
              'supportsLidar': false,
              'supportsDepthApi': false,
              'supportsSceneMesh': false,
              'maxDepthRangeM': 0.0,
              'recommendedMode': 'rgb_only',
            };
          case 'startSession':
            startCall = call;
            return {
              'started': true,
              'activeMode': 'rgb_only',
              'sessionStartIso': '2026-12-28T00:30:00Z',
            };
          case 'captureKeyframe':
            return {
              'frameId': 'frame_000',
              'rgbPath': '/tmp/frame_000.jpg',
              'timestampMs': 1766881800123,
              'trackingState': 'limited',
              'blurScore': 142.5,
              'intrinsics': {
                'width': 1280,
                'height': 720,
                'fx': 1088.0,
                'fy': 1088.0,
                'cx': 640.0,
                'cy': 360.0,
              },
              'poseC2w4x4': [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
              ],
            };
          case 'stopSession':
            return {'stopped': true, 'capturedFrameCount': 1};
          case 'openArQuickLook':
            return {'opened': true};
          case 'openSceneViewer':
            return {'opened': true};
          default:
            return null;
        }
      });

      final bridge = NativeSensorBridge();
      final caps = await bridge.getCapabilities();
      expect(caps.recommendedMode, SensorMode.rgbOnly);
      expect(caps.hardwareBadgeLabel, 'Multi-View RGB');

      final started = await bridge.startSession(
        mode: SensorMode.rgbOnly,
        captureDepth: false,
        captureConfidence: false,
      );
      expect(started['started'], true);
      expect((startCall!.arguments as Map)['mode'], 'rgb_only');

      final kf = await bridge.captureKeyframe(frameId: 'frame_000');
      expect(kf.frameId, 'frame_000');
      expect(kf.hasDepth, false);
      expect(kf.intrinsics!.width, 1280);

      final stopped = await bridge.stopSession();
      expect(stopped['stopped'], true);
      expect(await bridge.openArQuickLook('/tmp/room.usdz'), true);
      expect(await bridge.openSceneViewer('http://127.0.0.1:8000/room.glb'), true);
    });

    test('SimulatedSensorDriver streams telemetry and captures RGB-D frames', () async {
      final sim = SimulatedSensorDriver(tickInterval: const Duration(milliseconds: 20));
      final events = <PoseUpdateEvent>[];
      final sub = sim.poseStream.listen(events.add);

      await sim.startSession(mode: SensorMode.lidarRgbd);
      await Future<void>.delayed(const Duration(milliseconds: 55));
      final kf = await sim.captureKeyframe();
      await sim.stopSession();
      await sub.cancel();
      await sim.disposeSession();

      expect(events, isNotEmpty);
      expect(events.first.poseC2w4x4!.length, 16);
      expect(kf.hasDepth, true);
      expect(kf.depthScaleMPerUnit, 0.001);
    });
  });
}
