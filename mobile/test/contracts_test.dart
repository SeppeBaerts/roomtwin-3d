import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:roomtwin_mobile/models/contracts.dart';

void main() {
  group('Contract JSON round-trip serialization', () {
    test('CaptureBundleManifest matches capture_bundle.schema.json keys', () {
      final manifest = CaptureBundleManifest(
        sessionName: 'Modern Living Room Scan',
        sensorMode: SensorMode.lidarRgbd,
        capturedAt: '2026-12-28T00:30:00Z',
        deviceInfo: const DeviceInfo(
          platform: 'ios',
          deviceModel: 'iPhone16,2',
          osVersion: '19.1',
          hasLidar: true,
          hasDepthApi: true,
        ),
        scaleReference: const ScaleReference(
          referenceType: 'ceiling_height',
          knownDistanceM: 2.8,
          label: 'Ceiling height',
        ),
        frames: List.generate(
          3,
          (i) => CaptureFrame(
            frameId: 'frame_00$i',
            rgbFilename: 'frame_00$i.jpg',
            depthFilename: 'frame_00${i}_depth.png',
            confidenceFilename: 'frame_00${i}_conf.png',
            depthScaleMPerUnit: 0.001,
            timestampMs: 1766881800000 + i * 500,
            intrinsics: const CameraIntrinsics(
              width: 640,
              height: 480,
              fx: 525.0,
              fy: 525.0,
              cx: 320.0,
              cy: 240.0,
            ),
            poseC2w4x4: const [
              1, 0, 0, 0,
              0, 1, 0, 1.45,
              0, 0, 1, 1.8,
              0, 0, 0, 1,
            ],
            trackingState: TrackingQuality.normal,
            blurScore: 185.4,
          ),
        ),
      );

      final encoded = jsonEncode(manifest.toJson());
      final decoded = CaptureBundleManifest.fromJson(
        jsonDecode(encoded) as Map<String, dynamic>,
      );

      expect(decoded.schemaVersion, '1.0.0');
      expect(decoded.sensorMode, SensorMode.lidarRgbd);
      expect(decoded.coordinateSystem, 'right_handed_y_up_meters');
      expect(decoded.frames.length, 3);
      expect(decoded.frames.first.depthScaleMPerUnit, 0.001);
      expect(decoded.frames.first.poseC2w4x4!.length, 16);
      expect(decoded.deviceInfo!.hasLidar, true);
      expect(decoded.scaleReference!.knownDistanceM, 2.8);
    });

    test('ReconstructionResult & RoomMeasurements round-trip strictly', () {
      final rawJson = _sampleCompletedResultJson();
      final result = ReconstructionResult.fromJson(rawJson);

      expect(result.sessionId, 'ses_smoke_01');
      expect(result.status, SessionStatus.completed);
      expect(result.currentStage, PipelineStage.completed);
      expect(result.progressPct, 100.0);
      expect(result.measurements, isNotNull);
      expect(result.measurements!.summary.floorAreaM2, 22.68);
      expect(result.measurements!.walls.length, 4);
      expect(result.measurements!.openings.first.isWindow, true);
      expect(result.measurements!.furniture.first.label, 'Sectional Sofa');
      expect(result.artifacts!.glbUrl, '/api/sessions/ses_smoke_01/artifacts/room.glb');

      final reencoded = ReconstructionResult.fromJson(
        jsonDecode(jsonEncode(result.toJson())) as Map<String, dynamic>,
      );
      expect(reencoded.toJson(), equals(result.toJson()));
    });

    test('rejects invalid sensor_mode and malformed pose length', () {
      expect(
        () => SensorMode.fromWire('invalid_sensor'),
        throwsFormatException,
      );
      expect(
        () => CapturedKeyframe.fromMap({
          'frameId': 'frame_000',
          'rgbPath': '/tmp/frame_000.jpg',
          'poseC2w4x4': [1.0, 0.0, 0.0],
        }),
        throwsFormatException,
      );
    });
  });

  group('UnitFormatter', () {
    test('formats metric lengths, areas, volumes, and error bounds', () {
      expect(UnitFormatter.formatLength(5.4, UnitSystem.metric), '5.40 m');
      expect(UnitFormatter.formatLengthCompact(2.8, UnitSystem.metric), '2.80m');
      expect(UnitFormatter.formatArea(22.68, UnitSystem.metric), '22.68 m2');
      expect(UnitFormatter.formatVolume(63.5, UnitSystem.metric), '63.50 m3');
      expect(UnitFormatter.formatErrorBound(1.5, UnitSystem.metric), '+/- 1.5 cm');
    });

    test('formats imperial lengths, areas, volumes, and error bounds', () {
      expect(UnitFormatter.formatLength(2.8, UnitSystem.imperial), "9' 2\"");
      expect(UnitFormatter.formatLengthCompact(1.0, UnitSystem.imperial), '3.28ft');
      expect(UnitFormatter.formatArea(22.68, UnitSystem.imperial), '244.1 ft2');
      expect(UnitFormatter.formatVolume(63.5, UnitSystem.imperial), '2242.5 ft3');
      expect(UnitFormatter.formatErrorBound(2.54, UnitSystem.imperial), '+/- 1.0 in');
    });

    test('handles negative lengths and non-finite values safely', () {
      expect(UnitFormatter.formatLength(-0.5, UnitSystem.imperial), "-1' 8\"");
      expect(UnitFormatter.formatLength(-0.001, UnitSystem.imperial), "0' 0\"");
      expect(UnitFormatter.formatLength(-2.5, UnitSystem.metric), '-2.50 m');

      expect(UnitFormatter.formatLength(double.nan, UnitSystem.metric), '--');
      expect(UnitFormatter.formatLength(double.infinity, UnitSystem.imperial), '--');
      expect(UnitFormatter.formatLengthCompact(double.nan, UnitSystem.metric), '--');
      expect(UnitFormatter.formatArea(double.infinity, UnitSystem.imperial), '--');
      expect(UnitFormatter.formatVolume(double.negativeInfinity, UnitSystem.metric), '--');
      expect(UnitFormatter.formatErrorBound(double.nan, UnitSystem.imperial), '--');
    });
  });
}

Map<String, dynamic> _sampleCompletedResultJson() => {
      'schema_version': '1.0.0',
      'session_id': 'ses_smoke_01',
      'name': 'Modern Living Room',
      'dataset_id': 'modern_living_room',
      'sensor_mode': 'lidar_rgbd',
      'status': 'completed',
      'current_stage': 'completed',
      'progress_pct': 100.0,
      'revision': 1,
      'scale_calibrated': true,
      'scale_factor': 1.0,
      'frame_count': 12,
      'stage_timings_ms': {'ingesting': 120.0, 'fusing_geometry': 540.0},
      'total_duration_ms': 1800.0,
      'warnings': <String>[],
      'artifacts': {
        'glb_url': '/api/sessions/ses_smoke_01/artifacts/room.glb',
        'usdz_url': '/api/sessions/ses_smoke_01/artifacts/room.usdz',
        'ply_url': '/api/sessions/ses_smoke_01/artifacts/room.ply',
        'floorplan_svg_url': '/api/sessions/ses_smoke_01/artifacts/floorplan.svg',
        'measurements_json_url': '/api/sessions/ses_smoke_01/artifacts/measurements.json',
      },
      'quality_metrics': {
        'fused_point_count': 18400,
        'mesh_vertex_count': 1240,
        'mesh_triangle_count': 2100,
        'mean_plane_residual_cm': 0.9,
        'texture_coverage_pct': 94.2,
        'pbr_maps_generated': true,
      },
      'measurements': {
        'schema_version': '1.0.0',
        'room_id': 'ses_smoke_01',
        'units': 'meters',
        'coordinate_system': 'right_handed_y_up_meters',
        'scale_calibrated': true,
        'scale_factor': 1.0,
        'accuracy_estimate': {
          'mode': 'lidar_rgbd',
          'wall_error_bound_cm': 1.5,
          'area_error_bound_pct': 1.2,
          'confidence_level': 'high',
        },
        'summary': {
          'floor_area_m2': 22.68,
          'wall_area_m2': 53.76,
          'net_wall_area_m2': 48.36,
          'volume_m3': 63.504,
          'perimeter_m': 19.2,
          'ceiling_height_m': 2.8,
          'wall_count': 4,
          'opening_count': 2,
          'furniture_count': 1,
          'bounding_box_m': {
            'min_xyz': [-2.7, 0.0, -2.1],
            'max_xyz': [2.7, 2.8, 2.1],
            'width_x': 5.4,
            'height_y': 2.8,
            'depth_z': 4.2,
          },
        },
        'floor_polygon_xz': [
          [-2.7, -2.1],
          [2.7, -2.1],
          [2.7, 2.1],
          [-2.7, 2.1],
        ],
        'walls': [
          {
            'wall_id': 'wall_0',
            'mesh_node_name': 'wall_0',
            'label': 'North Wall',
            'start_xz': [-2.7, -2.1],
            'end_xz': [2.7, -2.1],
            'length_m': 5.4,
            'height_m': 2.8,
            'area_m2': 15.12,
            'inward_normal': [0.0, 0.0, 1.0],
          },
          {
            'wall_id': 'wall_1',
            'mesh_node_name': 'wall_1',
            'label': 'East Wall',
            'start_xz': [2.7, -2.1],
            'end_xz': [2.7, 2.1],
            'length_m': 4.2,
            'height_m': 2.8,
            'area_m2': 11.76,
            'inward_normal': [-1.0, 0.0, 0.0],
          },
          {
            'wall_id': 'wall_2',
            'mesh_node_name': 'wall_2',
            'label': 'South Wall',
            'start_xz': [2.7, 2.1],
            'end_xz': [-2.7, 2.1],
            'length_m': 5.4,
            'height_m': 2.8,
            'area_m2': 15.12,
            'inward_normal': [0.0, 0.0, -1.0],
          },
          {
            'wall_id': 'wall_3',
            'mesh_node_name': 'wall_3',
            'label': 'West Wall',
            'start_xz': [-2.7, 2.1],
            'end_xz': [-2.7, -2.1],
            'length_m': 4.2,
            'height_m': 2.8,
            'area_m2': 11.76,
            'inward_normal': [1.0, 0.0, 0.0],
          },
        ],
        'openings': [
          {
            'opening_id': 'window_0',
            'opening_type': 'window',
            'wall_id': 'wall_2',
            'mesh_node_name': 'window_0',
            'offset_along_wall_m': 1.4,
            'width_m': 2.4,
            'height_m': 1.5,
            'sill_height_m': 0.85,
            'center_xyz': [0.1, 1.6, 2.1],
          },
          {
            'opening_id': 'door_0',
            'opening_type': 'door',
            'wall_id': 'wall_1',
            'mesh_node_name': 'door_0',
            'offset_along_wall_m': 0.8,
            'width_m': 0.9,
            'height_m': 2.0,
            'sill_height_m': 0.0,
            'center_xyz': [2.7, 1.0, -0.85],
          },
        ],
        'furniture': [
          {
            'object_id': 'furniture_sofa_0',
            'label': 'Sectional Sofa',
            'category': 'sofa',
            'mesh_node_name': 'furniture_sofa_0',
            'center_xyz': [0.0, 0.42, -1.1],
            'dimensions_xyz': [2.4, 0.84, 0.95],
            'yaw_rad': 0.0,
            'confidence': 0.92,
          },
        ],
        'annotations': <Map<String, dynamic>>[],
      },
      'created_at': '2026-12-28T00:30:00Z',
      'updated_at': '2026-12-28T00:30:04Z',
    };
