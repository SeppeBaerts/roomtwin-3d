import 'dart:convert';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:roomtwin_mobile/models/contracts.dart';
import 'package:roomtwin_mobile/screens/home_screen.dart';
import 'package:roomtwin_mobile/screens/room_twin_screen.dart';
import 'package:roomtwin_mobile/screens/scan_capture_screen.dart';
import 'package:roomtwin_mobile/services/reconstruction_api_client.dart';
import 'package:roomtwin_mobile/services/sensor_bridge.dart';
import 'package:roomtwin_mobile/state/capture_controller.dart';
import 'package:roomtwin_mobile/theme/studio_theme.dart';

void main() {
  testWidgets('HomeScreen displays detected sensor badge, benchmarks, and CTA', (tester) async {
    final api = ReconstructionApiClient(
      httpClient: MockClient((req) async {
        if (req.url.path == '/api/health') {
          return http.Response(
            jsonEncode({
              'status': 'ok',
              'service': 'roomtwin-3d-backend',
              'version': '1.0.0',
              'supported_modes': ['lidar_rgbd', 'arcore_depth', 'rgb_only'],
              'datasets_available': 3,
            }),
            200,
          );
        }
        if (req.url.path == '/api/datasets') {
          return http.Response(
            jsonEncode({
              'datasets': [
                {
                  'dataset_id': 'modern_living_room',
                  'name': 'Modern Living Room',
                  'description': 'Daylight living room with oak parquet floor.',
                  'layout_type': 'rectangular',
                  'frame_count': 12,
                  'supported_modes': ['lidar_rgbd', 'rgb_only'],
                  'thumbnail_url': '/api/datasets/modern_living_room/frames/frame_000',
                  'ground_truth': {
                    'floor_area_m2': 22.68,
                    'ceiling_height_m': 2.8,
                    'wall_count': 4,
                  },
                },
              ],
            }),
            200,
          );
        }
        return http.Response(jsonEncode({'sessions': <Object>[]}), 200);
      }),
    );

    final sim = SimulatedSensorDriver(tickInterval: const Duration(seconds: 5));
    final ctrl = CaptureController(sensorDriver: sim, apiClient: api);
    await ctrl.initialize();

    await tester.pumpWidget(
      MaterialApp(
        theme: StudioTheme.buildDarkTheme(),
        home: HomeScreen(controller: ctrl),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('RoomTwin 3D'), findsOneWidget);
    expect(find.text('iOS LiDAR'), findsOneWidget);
    expect(find.text('Backend Online'), findsOneWidget);
    expect(find.text('Start Guided Room Scan'), findsOneWidget);
    expect(find.text('Modern Living Room'), findsOneWidget);

    ctrl.dispose();
    await sim.disposeSession();
  });

  testWidgets('ScanCaptureScreen renders radar and captures keyframes', (tester) async {
    final sim = SimulatedSensorDriver(tickInterval: const Duration(seconds: 5));
    final ctrl = CaptureController(
      sensorDriver: sim,
      apiClient: ReconstructionApiClient(
        httpClient: MockClient((_) async => http.Response('{}', 200)),
      ),
    );
    ctrl.setAutoCaptureEnabled(false);

    await tester.pumpWidget(
      MaterialApp(
        theme: StudioTheme.buildDarkTheme(),
        home: ScanCaptureScreen(controller: ctrl),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Guided Room Scan'), findsOneWidget);
    expect(find.text('Capture Keyframe'), findsOneWidget);

    await tester.tap(find.text('Capture Keyframe'));
    await tester.pumpAndSettle();
    expect(ctrl.keyframes.length, 1);

    ctrl.dispose();
    await sim.disposeSession();
  });

  testWidgets('RoomTwinScreen renders blueprint, measurements, and 3D & AR tabs', (tester) async {
    final sim = SimulatedSensorDriver(tickInterval: const Duration(seconds: 5));
    final ctrl = CaptureController(
      sensorDriver: sim,
      apiClient: ReconstructionApiClient(
        httpClient: MockClient((_) async => http.Response('{}', 200)),
      ),
    );
    ctrl.activeSession = ReconstructionResult.fromJson(_completedResultFixture());

    await tester.pumpWidget(
      MaterialApp(
        theme: StudioTheme.buildDarkTheme(),
        home: RoomTwinScreen(controller: ctrl),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('2D Blueprint'), findsOneWidget);
    expect(find.text('Measurements'), findsOneWidget);
    expect(find.text('3D & AR'), findsOneWidget);

    await tester.tap(find.text('Measurements'));
    await tester.pumpAndSettle();
    expect(find.text('22.68 m2'), findsOneWidget);
    expect(find.text('North Wall'), findsOneWidget);

    // Toggle to Imperial units
    await tester.tap(find.text('Metric (m)'));
    await tester.pumpAndSettle();
    expect(find.text('244.1 ft2'), findsOneWidget);

    await tester.tap(find.text('3D & AR'));
    await tester.pumpAndSettle();
    expect(find.text('Open in iOS AR Quick Look (USDZ)'), findsOneWidget);
    expect(find.text('Open in Android Scene Viewer (GLB)'), findsOneWidget);
    expect(find.text('Open 3D Walkthrough Studio'), findsOneWidget);

    ctrl.dispose();
    await sim.disposeSession();
  });
}

Map<String, dynamic> _completedResultFixture() => {
      'schema_version': '1.0.0',
      'session_id': 'ses_widget_01',
      'name': 'Living Room Twin',
      'sensor_mode': 'lidar_rgbd',
      'status': 'completed',
      'current_stage': 'completed',
      'progress_pct': 100.0,
      'scale_calibrated': true,
      'scale_factor': 1.0,
      'frame_count': 12,
      'stage_timings_ms': {'ingesting': 100.0},
      'warnings': <String>[],
      'artifacts': {
        'glb_url': '/api/sessions/ses_widget_01/artifacts/room.glb',
        'usdz_url': '/api/sessions/ses_widget_01/artifacts/room.usdz',
        'ply_url': '/api/sessions/ses_widget_01/artifacts/room.ply',
        'floorplan_svg_url': '/api/sessions/ses_widget_01/artifacts/floorplan.svg',
        'measurements_json_url': '/api/sessions/ses_widget_01/artifacts/measurements.json',
      },
      'measurements': {
        'schema_version': '1.0.0',
        'room_id': 'ses_widget_01',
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
          'volume_m3': 63.5,
          'perimeter_m': 19.2,
          'ceiling_height_m': 2.8,
          'wall_count': 4,
          'opening_count': 1,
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
