import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:roomtwin_mobile/models/contracts.dart';
import 'package:roomtwin_mobile/services/reconstruction_api_client.dart';

void main() {
  group('ReconstructionApiClient', () {
    test('loads health, datasets, and starts benchmark reconstruction', () async {
      final client = ReconstructionApiClient(
        baseUrl: 'http://127.0.0.1:8000/',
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
                    'description': 'Daylight living room',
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
          if (req.url.path == '/api/sessions/from-dataset/modern_living_room') {
            final body = jsonDecode(req.body) as Map<String, dynamic>;
            expect(body['mode'], 'lidar_rgbd');
            return http.Response(
              jsonEncode(_minimalSession('ses_ds_01', 'queued', 'queued', 0.0)),
              202,
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final health = await client.getHealth();
      expect(health.isHealthy, true);
      expect(health.datasetsAvailable, 3);

      final datasets = await client.listDatasets();
      expect(datasets.single.datasetId, 'modern_living_room');
      expect(datasets.single.floorAreaM2, 22.68);

      final created = await client.createSessionFromDataset(
        datasetId: 'modern_living_room',
        name: 'Benchmark Run',
      );
      expect(created.sessionId, 'ses_ds_01');
      expect(created.status, SessionStatus.queued);

      expect(
        client.resolveArtifactUrl('/api/sessions/ses_ds_01/artifacts/room.glb'),
        'http://127.0.0.1:8000/api/sessions/ses_ds_01/artifacts/room.glb',
      );
      client.close();
    });

    test('uploads multipart capture bundle with manifest, RGB, and depth files', () async {
      final tempDir = await Directory.systemTemp.createTemp('roomtwin_test_');
      addTearDown(() => tempDir.delete(recursive: true));

      final keyframes = <CapturedKeyframe>[];
      for (var i = 0; i < 3; i++) {
        final rgb = File('${tempDir.path}/frame_00$i.jpg');
        final depth = File('${tempDir.path}/frame_00${i}_depth.png');
        final conf = File('${tempDir.path}/frame_00${i}_conf.png');
        await rgb.writeAsBytes([0xFF, 0xD8, 0xFF, 0xD9]);
        await depth.writeAsBytes([0x89, 0x50, 0x4E, 0x47]);
        await conf.writeAsBytes([0x89, 0x50, 0x4E, 0x47]);

        keyframes.add(
          CapturedKeyframe(
            frameId: 'frame_00$i',
            rgbPath: rgb.path,
            depthPath: depth.path,
            confidencePath: conf.path,
            depthScaleMPerUnit: 0.001,
            timestampMs: 1766881800000 + i * 200,
            trackingState: TrackingQuality.normal,
            blurScore: 190.0,
          ),
        );
      }

      var sawManifest = false;
      var sawMultipartBoundary = false;

      final client = ReconstructionApiClient(
        httpClient: MockClient((req) async {
          expect(req.method, 'POST');
          expect(req.url.path, '/api/sessions');
          final contentType = req.headers['content-type'] ?? '';
          sawMultipartBoundary = contentType.contains('multipart/form-data');
          final bodyText = utf8.decode(req.bodyBytes, allowMalformed: true);
          sawManifest = bodyText.contains('schema_version') &&
              bodyText.contains('frame_000_depth.png') &&
              bodyText.contains('frame_000_conf.png');
          return http.Response(
            jsonEncode(_minimalSession('ses_up_01', 'queued', 'ingesting', 10.0)),
            202,
          );
        }),
      );

      final manifest = CaptureBundleManifest(
        sensorMode: SensorMode.lidarRgbd,
        frames: keyframes.map((k) => k.toManifestFrame()).toList(growable: false),
      );
      final result = await client.uploadCaptureBundle(
        manifest: manifest,
        keyframes: keyframes,
        name: 'Uploaded Scan',
      );

      expect(sawMultipartBoundary, true);
      expect(sawManifest, true);
      expect(result.sessionId, 'ses_up_01');
      client.close();
    });

    test('parses standard backend error envelope cleanly', () async {
      final client = ReconstructionApiClient(
        httpClient: MockClient((_) async {
          return http.Response(
            jsonEncode({
              'error': {
                'code': 'INVALID_CAPTURE_BUNDLE',
                'message': 'At least 3 RGB frames are required.',
                'details': {'received_frames': 1},
              },
            }),
            400,
          );
        }),
      );

      expect(
        () => client.getSession('bad_id'),
        throwsA(
          isA<ApiException>()
              .having((e) => e.statusCode, 'statusCode', 400)
              .having((e) => e.code, 'code', 'INVALID_CAPTURE_BUNDLE'),
        ),
      );
      client.close();
    });

    test('calls measure and calibrate-scale endpoints with exact keys', () async {
      final client = ReconstructionApiClient(
        httpClient: MockClient((req) async {
          if (req.url.path == '/api/sessions/ses_1/measure') {
            final body = jsonDecode(req.body) as Map<String, dynamic>;
            expect(body['snap_to_corners'], true);
            expect(body['persist'], true);
            return http.Response(
              jsonEncode({
                'annotation_id': 'ann_01',
                'label': 'Wall Span',
                'raw_point_a': [-2.7, 0.0, -2.1],
                'raw_point_b': [2.7, 0.0, -2.1],
                'snapped_point_a': [-2.7, 0.0, -2.1],
                'snapped_point_b': [2.7, 0.0, -2.1],
                'snapped_a': true,
                'snapped_b': true,
                'distance_m': 5.4,
                'horizontal_distance_m': 5.4,
                'vertical_delta_m': 0.0,
                'delta_xyz': [5.4, 0.0, 0.0],
                'accuracy_bound_cm': 1.5,
                'scale_calibrated': true,
              }),
              200,
            );
          }
          if (req.url.path == '/api/sessions/ses_1/calibrate-scale') {
            final body = jsonDecode(req.body) as Map<String, dynamic>;
            expect(body['wall_id'], 'wall_0');
            expect(body['known_distance_m'], 5.4);
            return http.Response(
              jsonEncode(_minimalSession('ses_1', 'completed', 'completed', 100.0)),
              200,
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final ann = await client.measureDistance(
        sessionId: 'ses_1',
        pointA: [-2.7, 0.0, -2.1],
        pointB: [2.7, 0.0, -2.1],
        label: 'Wall Span',
      );
      expect(ann.distanceM, 5.4);
      expect(ann.snappedA, true);

      final recal = await client.calibrateScale(
        sessionId: 'ses_1',
        wallId: 'wall_0',
        knownDistanceM: 5.4,
      );
      expect(recal.scaleCalibrated, true);
      client.close();
    });

    test('encodes path segments and sanitizes traversal sequences in temp filenames', () async {
      final requestedPaths = <String>[];
      final client = ReconstructionApiClient(
        httpClient: MockClient((req) async {
          requestedPaths.add(req.url.path);
          if (req.url.path.endsWith('/room.usdz')) {
            return http.Response.bytes([1, 2, 3, 4], 200);
          }
          return http.Response(
            jsonEncode(_minimalSession('ses_safe', 'completed', 'completed', 100.0)),
            200,
          );
        }),
      );

      await client.getSession('../admin/secret');
      await client.createSessionFromDataset(datasetId: '../bad id');
      expect(requestedPaths[0], '/api/sessions/..%2Fadmin%2Fsecret');
      expect(requestedPaths[1], '/api/sessions/from-dataset/..%2Fbad%20id');

      final tempPath = await client.downloadArtifactToTemp(
        relativeOrAbsoluteUrl: '/api/sessions/ses_1/artifacts/room.usdz',
        filename: '../../evil..room.usdz',
      );
      expect(tempPath.contains('..'), false);
      final downloaded = File(tempPath);
      expect(await downloaded.exists(), true);
      await downloaded.delete();
      client.close();
    });
  });
}

Map<String, dynamic> _minimalSession(
  String id,
  String status,
  String stage,
  double pct,
) =>
    {
      'schema_version': '1.0.0',
      'session_id': id,
      'name': 'Test Session',
      'sensor_mode': 'lidar_rgbd',
      'status': status,
      'current_stage': stage,
      'progress_pct': pct,
      'scale_calibrated': true,
      'scale_factor': 1.0,
      'frame_count': 3,
      'stage_timings_ms': <String, double>{},
      'warnings': <String>[],
      'created_at': '2026-12-28T00:30:00Z',
      'updated_at': '2026-12-28T00:30:00Z',
    };
