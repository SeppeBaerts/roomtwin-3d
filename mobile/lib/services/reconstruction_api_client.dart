import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../models/contracts.dart';

class ApiException implements Exception {
  const ApiException({
    required this.statusCode,
    required this.code,
    required this.message,
    this.details,
  });

  final int statusCode;
  final String code;
  final String message;
  final Map<String, dynamic>? details;

  @override
  String toString() => 'ApiException($statusCode, $code): $message';
}

/// REST client for the RoomTwin 3D FastAPI backend (contracts/CONTRACTS.md Section 2).
class ReconstructionApiClient {
  ReconstructionApiClient({
    String baseUrl = defaultBaseUrl,
    http.Client? httpClient,
  })  : _baseUrl = _normalizeBaseUrl(baseUrl),
        _client = httpClient ?? http.Client();

  static const String defaultBaseUrl = 'http://127.0.0.1:8000';

  String _baseUrl;
  final http.Client _client;

  String get baseUrl => _baseUrl;

  set baseUrl(String value) {
    _baseUrl = _normalizeBaseUrl(value);
  }

  static String _normalizeBaseUrl(String url) {
    final trimmed = url.trim();
    if (trimmed.endsWith('/')) {
      return trimmed.substring(0, trimmed.length - 1);
    }
    return trimmed;
  }

  Uri _uri(String path, [Map<String, String>? queryParameters]) {
    final normalizedPath = path.startsWith('/') ? path : '/$path';
    final base = Uri.parse('$_baseUrl$normalizedPath');
    if (queryParameters == null || queryParameters.isEmpty) {
      return base;
    }
    return base.replace(queryParameters: queryParameters);
  }

  String resolveArtifactUrl(String relativeOrAbsolute) {
    if (relativeOrAbsolute.startsWith('http://') ||
        relativeOrAbsolute.startsWith('https://')) {
      return relativeOrAbsolute;
    }
    final normalized = relativeOrAbsolute.startsWith('/')
        ? relativeOrAbsolute
        : '/$relativeOrAbsolute';
    return '$_baseUrl$normalized';
  }

  /// GET /api/health
  Future<HealthResponse> getHealth() async {
    final response = await _client.get(_uri('/api/health'));
    final json = _decodeResponse(response);
    return HealthResponse.fromJson(json);
  }

  /// GET /api/datasets
  Future<List<BenchmarkDatasetInfo>> listDatasets() async {
    final response = await _client.get(_uri('/api/datasets'));
    final json = _decodeResponse(response);
    final rawList = json['datasets'];
    if (rawList is! List) return const [];
    return rawList
        .whereType<Map<Object?, Object?>>()
        .map((e) => BenchmarkDatasetInfo.fromJson(
              e.map((k, v) => MapEntry(k.toString(), v)),
            ))
        .toList(growable: false);
  }

  /// GET /api/sessions
  Future<List<SessionSummaryItem>> listSessions({int limit = 50}) async {
    final response = await _client.get(
      _uri('/api/sessions', {'limit': limit.toString()}),
    );
    final json = _decodeResponse(response);
    final rawList = json['sessions'];
    if (rawList is! List) return const [];
    return rawList
        .whereType<Map<Object?, Object?>>()
        .map((e) => SessionSummaryItem.fromJson(
              e.map((k, v) => MapEntry(k.toString(), v)),
            ))
        .toList(growable: false);
  }

  /// POST /api/sessions/from-dataset/{dataset_id}
  Future<ReconstructionResult> createSessionFromDataset({
    required String datasetId,
    SensorMode mode = SensorMode.lidarRgbd,
    double? scaleReferenceM,
    String? name,
  }) async {
    final body = <String, dynamic>{
      'mode': mode.wireValue,
      'scale_reference_m': scaleReferenceM,
      if (name != null) 'name': name,
    };
    final encodedDatasetId = Uri.encodeComponent(datasetId);
    final response = await _client.post(
      _uri('/api/sessions/from-dataset/$encodedDatasetId'),
      headers: const {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    final json = _decodeResponse(response);
    return ReconstructionResult.fromJson(json);
  }

  /// POST /api/sessions (multipart/form-data upload of manifest + RGB + depth + confidence)
  Future<ReconstructionResult> uploadCaptureBundle({
    required CaptureBundleManifest manifest,
    required List<CapturedKeyframe> keyframes,
    String? name,
    double? scaleReferenceM,
    void Function(double progress)? onProgress,
  }) async {
    final request = http.MultipartRequest('POST', _uri('/api/sessions'));
    request.fields['manifest'] = jsonEncode(manifest.toJson());
    request.fields['sensor_mode'] = manifest.sensorMode.wireValue;
    if (name != null && name.isNotEmpty) {
      request.fields['name'] = name;
    }
    if (scaleReferenceM != null) {
      request.fields['scale_reference_m'] = scaleReferenceM.toString();
    }

    final totalFiles = keyframes.length;
    for (var i = 0; i < totalFiles; i++) {
      final kf = keyframes[i];
      final rgbFile = File(kf.rgbPath);
      if (await rgbFile.exists()) {
        request.files.add(
          await http.MultipartFile.fromPath(
            'frames',
            rgbFile.path,
            filename: kf.rgbFilename,
          ),
        );
      } else {
        // Explicit error when a referenced capture file is missing on disk
        throw ApiException(
          statusCode: 0,
          code: 'MISSING_FRAME_FILE',
          message: 'Captured RGB file does not exist: ${kf.rgbPath}',
        );
      }

      if (kf.depthPath != null) {
        final depthFile = File(kf.depthPath!);
        if (await depthFile.exists()) {
          request.files.add(
            await http.MultipartFile.fromPath(
              'depth_maps',
              depthFile.path,
              filename: kf.depthFilename,
            ),
          );
        }
      }

      if (kf.confidencePath != null) {
        final confFile = File(kf.confidencePath!);
        if (await confFile.exists()) {
          request.files.add(
            await http.MultipartFile.fromPath(
              'depth_maps',
              confFile.path,
              filename: kf.confidenceFilename,
            ),
          );
        }
      }

      onProgress?.call(((i + 1) / totalFiles) * 0.7);
    }

    final streamedResponse = await _client.send(request);
    final response = await http.Response.fromStream(streamedResponse);
    onProgress?.call(1.0);
    final json = _decodeResponse(response);
    return ReconstructionResult.fromJson(json);
  }

  /// GET /api/sessions/{session_id}
  Future<ReconstructionResult> getSession(String sessionId) async {
    final encodedId = Uri.encodeComponent(sessionId);
    final response = await _client.get(_uri('/api/sessions/$encodedId'));
    final json = _decodeResponse(response);
    return ReconstructionResult.fromJson(json);
  }

  /// POST /api/sessions/{session_id}/measure
  Future<MeasurementAnnotation> measureDistance({
    required String sessionId,
    required List<double> pointA,
    required List<double> pointB,
    bool snapToCorners = true,
    double snapRadiusM = 0.12,
    String? label,
    bool persist = true,
  }) async {
    final encodedId = Uri.encodeComponent(sessionId);
    final body = <String, dynamic>{
      'point_a': pointA,
      'point_b': pointB,
      'snap_to_corners': snapToCorners,
      'snap_radius_m': snapRadiusM,
      if (label != null) 'label': label,
      'persist': persist,
    };
    final response = await _client.post(
      _uri('/api/sessions/$encodedId/measure'),
      headers: const {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    final json = _decodeResponse(response);
    return MeasurementAnnotation.fromJson(json);
  }

  /// POST /api/sessions/{session_id}/calibrate-scale
  Future<ReconstructionResult> calibrateScale({
    required String sessionId,
    required double knownDistanceM,
    String? wallId,
    List<double>? pointA,
    List<double>? pointB,
  }) async {
    final encodedId = Uri.encodeComponent(sessionId);
    final body = <String, dynamic>{
      'known_distance_m': knownDistanceM,
      if (wallId != null) 'wall_id': wallId,
      if (pointA != null) 'point_a': pointA,
      if (pointB != null) 'point_b': pointB,
    };
    final response = await _client.post(
      _uri('/api/sessions/$encodedId/calibrate-scale'),
      headers: const {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    final json = _decodeResponse(response);
    return ReconstructionResult.fromJson(json);
  }

  Map<String, dynamic> _decodeResponse(http.Response response) {
    final bodyText = response.body;
    final dynamic decoded;
    try {
      decoded = bodyText.isEmpty ? <String, dynamic>{} : jsonDecode(bodyText);
    } catch (_) {
      throw ApiException(
        statusCode: response.statusCode,
        code: 'INVALID_JSON',
        message: 'Server returned invalid JSON (HTTP ${response.statusCode}).',
      );
    }

    if (response.statusCode >= 200 && response.statusCode < 300) {
      if (decoded is Map<String, dynamic>) return decoded;
      if (decoded is Map) {
        return decoded.map((k, v) => MapEntry(k.toString(), v));
      }
      throw const ApiException(
        statusCode: 0,
        code: 'UNEXPECTED_PAYLOAD',
        message: 'Expected JSON object response.',
      );
    }

    if (decoded is Map && decoded['error'] is Map) {
      final err = (decoded['error'] as Map).map((k, v) => MapEntry(k.toString(), v));
      throw ApiException(
        statusCode: response.statusCode,
        code: (err['code'] as String?) ?? 'HTTP_${response.statusCode}',
        message: (err['message'] as String?) ?? 'Request failed.',
        details: err['details'] is Map
            ? (err['details'] as Map).map((k, v) => MapEntry(k.toString(), v))
            : null,
      );
    }

    throw ApiException(
      statusCode: response.statusCode,
      code: 'HTTP_${response.statusCode}',
      message: 'Request failed with HTTP ${response.statusCode}.',
    );
  }

  /// Downloads a remote artifact (e.g., room.usdz for iOS Quick Look) to a local
  /// temporary file and returns its path.
  Future<String> downloadArtifactToTemp({
    required String relativeOrAbsoluteUrl,
    required String filename,
  }) async {
    final fullUrl = resolveArtifactUrl(relativeOrAbsoluteUrl);
    final response = await _client.get(Uri.parse(fullUrl));
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw ApiException(
        statusCode: response.statusCode,
        code: 'ARTIFACT_DOWNLOAD_FAILED',
        message: 'Failed to download $filename (HTTP ${response.statusCode}).',
      );
    }
    final safeName = filename
        .replaceAll(RegExp(r'[^a-zA-Z0-9._-]'), '_')
        .replaceAll(RegExp(r'\.{2,}'), '_');
    final tempFile = File('${Directory.systemTemp.path}/roomtwin_$safeName');
    await tempFile.writeAsBytes(response.bodyBytes, flush: true);
    return tempFile.path;
  }

  void close() {
    _client.close();
  }
}
