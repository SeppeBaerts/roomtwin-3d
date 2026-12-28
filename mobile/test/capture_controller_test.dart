import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:roomtwin_mobile/models/contracts.dart';
import 'package:roomtwin_mobile/services/reconstruction_api_client.dart';
import 'package:roomtwin_mobile/services/sensor_bridge.dart';
import 'package:roomtwin_mobile/state/capture_controller.dart';

void main() {
  group('KeyframeGate math', () {
    test('computes translation delta and rotation delta accurately', () {
      final poseA = SimulatedSensorDriver.buildYawPoseMatrix(yawRad: 0.0, tx: 0.0, tz: 0.0);
      final poseB = SimulatedSensorDriver.buildYawPoseMatrix(yawRad: 0.0, tx: 0.3, tz: 0.4);
      expect(KeyframeGate.translationDeltaM(poseA, poseB), closeTo(0.5, 1e-6));
      expect(KeyframeGate.rotationDeltaDeg(poseA, poseB), closeTo(0.0, 1e-4));

      final poseRot = SimulatedSensorDriver.buildYawPoseMatrix(
        yawRad: 30.0 * math.pi / 180.0,
      );
      expect(KeyframeGate.rotationDeltaDeg(poseA, poseRot), closeTo(30.0, 1e-4));
    });

    test('rejects blurry or poorly tracked frames and enforces thresholds', () {
      final poseA = SimulatedSensorDriver.buildYawPoseMatrix(yawRad: 0.0);
      final poseSmallMove = SimulatedSensorDriver.buildYawPoseMatrix(
        yawRad: 5.0 * math.pi / 180.0,
        tx: 0.05,
      );
      final poseLargeMove = SimulatedSensorDriver.buildYawPoseMatrix(
        yawRad: 22.0 * math.pi / 180.0,
      );

      // First frame with sharp normal tracking should capture
      expect(
        KeyframeGate.shouldAutoCapture(
          trackingState: TrackingQuality.normal,
          blurScore: 150.0,
          currentPose: poseA,
          lastCapturedPose: null,
        ),
        true,
      );

      // Blurry frame rejected
      expect(
        KeyframeGate.shouldAutoCapture(
          trackingState: TrackingQuality.normal,
          blurScore: 20.0,
          currentPose: poseLargeMove,
          lastCapturedPose: poseA,
        ),
        false,
      );

      // Limited tracking rejected
      expect(
        KeyframeGate.shouldAutoCapture(
          trackingState: TrackingQuality.limited,
          blurScore: 180.0,
          currentPose: poseLargeMove,
          lastCapturedPose: poseA,
        ),
        false,
      );

      // Below translation & rotation threshold rejected
      expect(
        KeyframeGate.shouldAutoCapture(
          trackingState: TrackingQuality.normal,
          blurScore: 180.0,
          currentPose: poseSmallMove,
          lastCapturedPose: poseA,
        ),
        false,
      );

      // Above rotation threshold accepted
      expect(
        KeyframeGate.shouldAutoCapture(
          trackingState: TrackingQuality.normal,
          blurScore: 180.0,
          currentPose: poseLargeMove,
          lastCapturedPose: poseA,
        ),
        true,
      );
    });

    test('maps 360 degree yaw angles into 12 distinct sectors', () {
      final seen = <int>{};
      for (var deg = 0; deg < 360; deg += 30) {
        final pose = SimulatedSensorDriver.buildYawPoseMatrix(
          yawRad: deg * math.pi / 180.0,
        );
        seen.add(KeyframeGate.yawSectorForPose(pose));
      }
      expect(seen.length, 12);
    });
  });

  group('CaptureController state machine', () {
    test('captures, deletes frames, and tracks coverage sectors', () async {
      final sim = SimulatedSensorDriver(tickInterval: const Duration(seconds: 5));
      final ctrl = CaptureController(
        sensorDriver: sim,
        apiClient: ReconstructionApiClient(
          httpClient: MockClient((req) async => http.Response('{}', 200)),
        ),
      );
      ctrl.setAutoCaptureEnabled(false);

      await ctrl.startScanSession();
      final f0 = await ctrl.captureKeyframe();
      final f1 = await ctrl.captureKeyframe();
      final f2 = await ctrl.captureKeyframe();

      expect(f0, isNotNull);
      expect(f1, isNotNull);
      expect(f2, isNotNull);
      expect(ctrl.keyframes.length, 3);
      expect(ctrl.canReconstruct, true);
      expect(ctrl.visitedSectors.length, greaterThanOrEqualTo(2));

      ctrl.deleteKeyframe(1);
      expect(ctrl.keyframes.length, 2);
      expect(ctrl.canReconstruct, false);

      // Next capture after deletion must NOT reuse frame_002
      final f3 = await ctrl.captureKeyframe();
      expect(f3, isNotNull);
      expect(f3!.frameId, 'frame_003');
      expect(
        ctrl.keyframes.map((k) => k.frameId).toList(),
        ['frame_000', 'frame_002', 'frame_003'],
      );
      expect(ctrl.keyframes.map((k) => k.frameId).toSet().length, 3);

      await ctrl.stopScanSession();
      ctrl.dispose();
      await sim.disposeSession();
    });

    test('polls session status until completed', () async {
      var pollCount = 0;
      final client = ReconstructionApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/sessions/ses_poll_1') {
            pollCount += 1;
            final completed = pollCount >= 2;
            return http.Response(
              jsonEncode({
                'schema_version': '1.0.0',
                'session_id': 'ses_poll_1',
                'name': 'Poll Test',
                'sensor_mode': 'lidar_rgbd',
                'status': completed ? 'completed' : 'processing',
                'current_stage': completed ? 'completed' : 'fusing_geometry',
                'progress_pct': completed ? 100.0 : 48.0,
                'scale_calibrated': true,
                'scale_factor': 1.0,
                'frame_count': 6,
                'stage_timings_ms': {'ingesting': 80.0},
                'warnings': <String>[],
                'created_at': '2026-12-28T00:30:00Z',
                'updated_at': '2026-12-28T00:30:02Z',
              }),
              200,
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final ctrl = CaptureController(
        sensorDriver: SimulatedSensorDriver(tickInterval: const Duration(seconds: 5)),
        apiClient: client,
      );

      await ctrl.pollSessionOnce('ses_poll_1');
      expect(ctrl.activeSession!.status, SessionStatus.processing);
      expect(ctrl.activeSession!.currentStage, PipelineStage.fusingGeometry);

      await ctrl.pollSessionOnce('ses_poll_1');
      expect(ctrl.activeSession!.status, SessionStatus.completed);
      expect(ctrl.activeSession!.progressPct, 100.0);

      ctrl.dispose();
    });
  });
}
