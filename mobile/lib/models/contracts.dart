import 'dart:math' as math;

/// Locked cross-component contracts and Dart models aligned strictly with:
/// - contracts/CONTRACTS.md
/// - contracts/capture_bundle.schema.json
/// - contracts/reconstruction_result.schema.json
/// - contracts/measurements.schema.json

enum SensorMode {
  lidarRgbd('lidar_rgbd', 'LiDAR RGB-D'),
  arcoreDepth('arcore_depth', 'ARCore Depth'),
  rgbOnly('rgb_only', 'Multi-View RGB');

  const SensorMode(this.wireValue, this.displayLabel);
  final String wireValue;
  final String displayLabel;

  static SensorMode fromWire(String value) {
    for (final mode in SensorMode.values) {
      if (mode.wireValue == value) return mode;
    }
    throw FormatException('Unsupported sensor_mode: $value');
  }
}

enum SessionStatus {
  queued('queued'),
  processing('processing'),
  completed('completed'),
  failed('failed');

  const SessionStatus(this.wireValue);
  final String wireValue;

  static SessionStatus fromWire(String value) {
    for (final s in SessionStatus.values) {
      if (s.wireValue == value) return s;
    }
    throw FormatException('Unsupported status: $value');
  }
}

enum PipelineStage {
  queued('queued', 'Queued', 0),
  ingesting('ingesting', 'Ingesting Capture Bundle', 10),
  estimatingPoses('estimating_poses', 'Estimating 6DoF Poses', 25),
  fusingGeometry('fusing_geometry', 'Fusing Metric Geometry', 45),
  extractingPlanes('extracting_planes', 'Extracting Structural Planes', 62),
  bakingTextures('baking_textures', 'Baking Projective Textures', 78),
  synthesizingPbr('synthesizing_pbr', 'Synthesizing PBR Maps', 88),
  exportingArtifacts('exporting_artifacts', 'Exporting GLB, USDZ, PLY & SVG', 95),
  completed('completed', 'Completed', 100),
  failed('failed', 'Failed', 0);

  const PipelineStage(this.wireValue, this.displayLabel, this.nominalPct);
  final String wireValue;
  final String displayLabel;
  final int nominalPct;

  static List<PipelineStage> get activeStages => const [
        PipelineStage.ingesting,
        PipelineStage.estimatingPoses,
        PipelineStage.fusingGeometry,
        PipelineStage.extractingPlanes,
        PipelineStage.bakingTextures,
        PipelineStage.synthesizingPbr,
        PipelineStage.exportingArtifacts,
      ];

  static PipelineStage fromWire(String value) {
    for (final stage in PipelineStage.values) {
      if (stage.wireValue == value) return stage;
    }
    return PipelineStage.queued;
  }
}

enum TrackingQuality {
  normal('normal', 'Tracking Optimal'),
  limited('limited', 'Tracking Limited'),
  unavailable('unavailable', 'Tracking Unavailable');

  const TrackingQuality(this.wireValue, this.displayLabel);
  final String wireValue;
  final String displayLabel;

  static TrackingQuality fromWire(String? value) {
    for (final q in TrackingQuality.values) {
      if (q.wireValue == value) return q;
    }
    return TrackingQuality.unavailable;
  }
}

enum UnitSystem {
  metric,
  imperial;

  String get shortLabel => this == UnitSystem.metric ? 'Metric (m)' : 'Imperial (ft)';
}

/// Formatting helpers for metric (m/cm/m2/m3) and imperial (ft-in/ft2/ft3) display.
abstract final class UnitFormatter {
  static const double _metersToFeet = 3.280839895;
  static const double _sqMetersToSqFeet = 10.763910417;
  static const double _cuMetersToCuFeet = 35.314666721;

  static String formatLength(double meters, UnitSystem units) {
    if (!meters.isFinite) return '--';
    if (units == UnitSystem.metric) {
      return '${meters.toStringAsFixed(2)} m';
    }
    final isNegative = meters < 0;
    final totalInches = (meters.abs() * _metersToFeet * 12.0).round();
    final feet = totalInches ~/ 12;
    final inches = totalInches % 12;
    final prefix = (isNegative && totalInches > 0) ? '-' : '';
    return "$prefix$feet' $inches\"";
  }

  static String formatLengthCompact(double meters, UnitSystem units) {
    if (!meters.isFinite) return '--';
    if (units == UnitSystem.metric) {
      return '${meters.toStringAsFixed(2)}m';
    }
    return '${(meters * _metersToFeet).toStringAsFixed(2)}ft';
  }

  static String formatArea(double sqMeters, UnitSystem units) {
    if (!sqMeters.isFinite) return '--';
    if (units == UnitSystem.metric) {
      return '${sqMeters.toStringAsFixed(2)} m2';
    }
    return '${(sqMeters * _sqMetersToSqFeet).toStringAsFixed(1)} ft2';
  }

  static String formatVolume(double cuMeters, UnitSystem units) {
    if (!cuMeters.isFinite) return '--';
    if (units == UnitSystem.metric) {
      return '${cuMeters.toStringAsFixed(2)} m3';
    }
    return '${(cuMeters * _cuMetersToCuFeet).toStringAsFixed(1)} ft3';
  }

  static String formatErrorBound(double cm, UnitSystem units) {
    if (!cm.isFinite) return '--';
    if (units == UnitSystem.metric) {
      return '+/- ${cm.toStringAsFixed(1)} cm';
    }
    final inches = cm / 2.54;
    return '+/- ${inches.toStringAsFixed(1)} in';
  }
}

double _asDouble(Object? raw, {required String field}) {
  if (raw is num && raw.isFinite) return raw.toDouble();
  throw FormatException('Expected finite number for $field, got $raw');
}

int _asInt(Object? raw, {required String field}) {
  if (raw is int) return raw;
  if (raw is num && raw.isFinite) return raw.toInt();
  throw FormatException('Expected integer for $field, got $raw');
}

String _asString(Object? raw, {required String field}) {
  if (raw is String) return raw;
  throw FormatException('Expected string for $field, got $raw');
}

List<double> _asDoubleList(Object? raw, {required String field, int? exactLength}) {
  if (raw is! List) {
    throw FormatException('Expected list for $field');
  }
  final out = raw.map((e) => _asDouble(e, field: field)).toList(growable: false);
  if (exactLength != null && out.length != exactLength) {
    throw FormatException('Expected $exactLength elements for $field, got ${out.length}');
  }
  return out;
}

Map<String, dynamic> _asMap(Object? raw, {required String field}) {
  if (raw is Map<String, dynamic>) return raw;
  if (raw is Map) {
    return raw.map((k, v) => MapEntry(k.toString(), v));
  }
  throw FormatException('Expected map for $field');
}

// ---------------------------------------------------------------------------
// Native Platform Channel Contracts (CONTRACTS.md Section 4)
// ---------------------------------------------------------------------------

class DeviceCapabilities {
  const DeviceCapabilities({
    required this.platform,
    required this.deviceModel,
    required this.supportsLidar,
    required this.supportsDepthApi,
    required this.supportsSceneMesh,
    required this.maxDepthRangeM,
    required this.recommendedMode,
  });

  final String platform;
  final String deviceModel;
  final bool supportsLidar;
  final bool supportsDepthApi;
  final bool supportsSceneMesh;
  final double maxDepthRangeM;
  final SensorMode recommendedMode;

  String get hardwareBadgeLabel {
    if (supportsLidar) return 'iOS LiDAR';
    if (supportsDepthApi) return 'Android ARCore Depth';
    return 'Multi-View RGB';
  }

  factory DeviceCapabilities.fromMap(Map<Object?, Object?> raw) {
    final map = raw.map((k, v) => MapEntry(k.toString(), v));
    final platform = _asString(map['platform'] ?? 'unknown', field: 'platform');
    final deviceModel = _asString(map['deviceModel'] ?? 'Unknown Device', field: 'deviceModel');
    final supportsLidar = map['supportsLidar'] == true;
    final supportsDepthApi = map['supportsDepthApi'] == true;
    final supportsSceneMesh = map['supportsSceneMesh'] == true;
    final maxDepthRangeM = map['maxDepthRangeM'] is num
        ? (map['maxDepthRangeM'] as num).toDouble()
        : 0.0;
    final rawMode = map['recommendedMode'] as String?;
    final mode = rawMode != null
        ? SensorMode.fromWire(rawMode)
        : (supportsLidar
            ? SensorMode.lidarRgbd
            : (supportsDepthApi ? SensorMode.arcoreDepth : SensorMode.rgbOnly));
    return DeviceCapabilities(
      platform: platform,
      deviceModel: deviceModel,
      supportsLidar: supportsLidar,
      supportsDepthApi: supportsDepthApi,
      supportsSceneMesh: supportsSceneMesh,
      maxDepthRangeM: maxDepthRangeM,
      recommendedMode: mode,
    );
  }

  Map<String, dynamic> toMap() => {
        'platform': platform,
        'deviceModel': deviceModel,
        'supportsLidar': supportsLidar,
        'supportsDepthApi': supportsDepthApi,
        'supportsSceneMesh': supportsSceneMesh,
        'maxDepthRangeM': maxDepthRangeM,
        'recommendedMode': recommendedMode.wireValue,
      };
}

class PoseUpdateEvent {
  const PoseUpdateEvent({
    required this.type,
    required this.timestampMs,
    required this.trackingState,
    this.poseC2w4x4,
    this.estimatedFloorY,
    this.nearestSurfaceDistanceM,
    required this.coverageRatio,
    required this.blurScore,
    required this.shouldCaptureKeyframe,
    required this.guidanceMessage,
    this.errorCode,
  });

  final String type;
  final int timestampMs;
  final TrackingQuality trackingState;
  final List<double>? poseC2w4x4;
  final double? estimatedFloorY;
  final double? nearestSurfaceDistanceM;
  final double coverageRatio;
  final double blurScore;
  final bool shouldCaptureKeyframe;
  final String guidanceMessage;
  final String? errorCode;

  factory PoseUpdateEvent.fromMap(Map<Object?, Object?> raw) {
    final map = raw.map((k, v) => MapEntry(k.toString(), v));
    return PoseUpdateEvent(
      type: _asString(map['type'] ?? 'pose_update', field: 'type'),
      timestampMs: map['timestampMs'] is num ? (map['timestampMs'] as num).toInt() : 0,
      trackingState: TrackingQuality.fromWire(map['trackingState'] as String?),
      poseC2w4x4: map['poseC2w4x4'] != null
          ? _asDoubleList(map['poseC2w4x4'], field: 'poseC2w4x4', exactLength: 16)
          : null,
      estimatedFloorY: map['estimatedFloorY'] is num
          ? (map['estimatedFloorY'] as num).toDouble()
          : null,
      nearestSurfaceDistanceM: map['nearestSurfaceDistanceM'] is num
          ? (map['nearestSurfaceDistanceM'] as num).toDouble()
          : null,
      coverageRatio: map['coverageRatio'] is num
          ? (map['coverageRatio'] as num).toDouble().clamp(0.0, 1.0)
          : 0.0,
      blurScore: map['blurScore'] is num ? (map['blurScore'] as num).toDouble() : 0.0,
      shouldCaptureKeyframe: map['shouldCaptureKeyframe'] == true,
      guidanceMessage: (map['guidanceMessage'] as String?) ?? '',
      errorCode: map['errorCode'] as String?,
    );
  }
}

class CameraIntrinsics {
  const CameraIntrinsics({
    required this.width,
    required this.height,
    required this.fx,
    required this.fy,
    required this.cx,
    required this.cy,
    this.distortionCoeffs,
  });

  final int width;
  final int height;
  final double fx;
  final double fy;
  final double cx;
  final double cy;
  final List<double>? distortionCoeffs;

  factory CameraIntrinsics.fromJson(Map<String, dynamic> json) {
    return CameraIntrinsics(
      width: _asInt(json['width'], field: 'width'),
      height: _asInt(json['height'], field: 'height'),
      fx: _asDouble(json['fx'], field: 'fx'),
      fy: _asDouble(json['fy'], field: 'fy'),
      cx: _asDouble(json['cx'], field: 'cx'),
      cy: _asDouble(json['cy'], field: 'cy'),
      distortionCoeffs: json['distortion_coeffs'] != null
          ? _asDoubleList(json['distortion_coeffs'], field: 'distortion_coeffs')
          : null,
    );
  }

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'width': width,
      'height': height,
      'fx': fx,
      'fy': fy,
      'cx': cx,
      'cy': cy,
    };
    if (distortionCoeffs != null) {
      map['distortion_coeffs'] = distortionCoeffs;
    }
    return map;
  }
}

/// Keyframe returned by native `captureKeyframe` MethodChannel call.
class CapturedKeyframe {
  const CapturedKeyframe({
    required this.frameId,
    required this.rgbPath,
    this.depthPath,
    this.confidencePath,
    this.depthScaleMPerUnit,
    required this.timestampMs,
    required this.trackingState,
    required this.blurScore,
    this.intrinsics,
    this.poseC2w4x4,
  });

  final String frameId;
  final String rgbPath;
  final String? depthPath;
  final String? confidencePath;
  final double? depthScaleMPerUnit;
  final int timestampMs;
  final TrackingQuality trackingState;
  final double blurScore;
  final CameraIntrinsics? intrinsics;
  final List<double>? poseC2w4x4;

  bool get hasDepth => depthPath != null && depthPath!.isNotEmpty;

  String get rgbFilename => _basename(rgbPath);
  String? get depthFilename => depthPath == null ? null : _basename(depthPath!);
  String? get confidenceFilename =>
      confidencePath == null ? null : _basename(confidencePath!);

  static String _basename(String path) {
    final idx = math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
    return idx >= 0 ? path.substring(idx + 1) : path;
  }

  factory CapturedKeyframe.fromMap(Map<Object?, Object?> raw) {
    final map = raw.map((k, v) => MapEntry(k.toString(), v));
    return CapturedKeyframe(
      frameId: _asString(map['frameId'], field: 'frameId'),
      rgbPath: _asString(map['rgbPath'], field: 'rgbPath'),
      depthPath: map['depthPath'] as String?,
      confidencePath: map['confidencePath'] as String?,
      depthScaleMPerUnit: map['depthScaleMPerUnit'] is num
          ? (map['depthScaleMPerUnit'] as num).toDouble()
          : null,
      timestampMs: map['timestampMs'] is num ? (map['timestampMs'] as num).toInt() : 0,
      trackingState: TrackingQuality.fromWire(map['trackingState'] as String?),
      blurScore: map['blurScore'] is num ? (map['blurScore'] as num).toDouble() : 0.0,
      intrinsics: map['intrinsics'] != null
          ? CameraIntrinsics.fromJson(_asMap(map['intrinsics'], field: 'intrinsics'))
          : null,
      poseC2w4x4: map['poseC2w4x4'] != null
          ? _asDoubleList(map['poseC2w4x4'], field: 'poseC2w4x4', exactLength: 16)
          : null,
    );
  }

  CaptureFrame toManifestFrame() => CaptureFrame(
        frameId: frameId,
        rgbFilename: rgbFilename,
        depthFilename: depthFilename,
        confidenceFilename: confidenceFilename,
        depthScaleMPerUnit: depthScaleMPerUnit ?? (hasDepth ? 0.001 : null),
        timestampMs: timestampMs,
        intrinsics: intrinsics,
        poseC2w4x4: poseC2w4x4,
        trackingState: trackingState,
        blurScore: blurScore,
      );
}

// ---------------------------------------------------------------------------
// capture_bundle.schema.json
// ---------------------------------------------------------------------------

class DeviceInfo {
  const DeviceInfo({
    required this.platform,
    this.deviceModel,
    this.osVersion,
    this.hasLidar,
    this.hasDepthApi,
  });

  final String platform;
  final String? deviceModel;
  final String? osVersion;
  final bool? hasLidar;
  final bool? hasDepthApi;

  factory DeviceInfo.fromJson(Map<String, dynamic> json) => DeviceInfo(
        platform: _asString(json['platform'], field: 'platform'),
        deviceModel: json['device_model'] as String?,
        osVersion: json['os_version'] as String?,
        hasLidar: json['has_lidar'] as bool?,
        hasDepthApi: json['has_depth_api'] as bool?,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{'platform': platform};
    if (deviceModel != null) map['device_model'] = deviceModel;
    if (osVersion != null) map['os_version'] = osVersion;
    if (hasLidar != null) map['has_lidar'] = hasLidar;
    if (hasDepthApi != null) map['has_depth_api'] = hasDepthApi;
    return map;
  }
}

class ScaleReference {
  const ScaleReference({
    this.referenceType = 'custom_segment',
    required this.knownDistanceM,
    this.label,
  });

  final String referenceType;
  final double knownDistanceM;
  final String? label;

  factory ScaleReference.fromJson(Map<String, dynamic> json) => ScaleReference(
        referenceType: (json['reference_type'] as String?) ?? 'custom_segment',
        knownDistanceM: _asDouble(json['known_distance_m'], field: 'known_distance_m'),
        label: json['label'] as String?,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'reference_type': referenceType,
      'known_distance_m': knownDistanceM,
    };
    if (label != null) map['label'] = label;
    return map;
  }
}

class CaptureFrame {
  const CaptureFrame({
    required this.frameId,
    required this.rgbFilename,
    this.depthFilename,
    this.confidenceFilename,
    this.depthScaleMPerUnit,
    this.timestampMs,
    this.intrinsics,
    this.poseC2w4x4,
    this.trackingState = TrackingQuality.normal,
    this.blurScore,
    this.exposureEv,
  });

  final String frameId;
  final String rgbFilename;
  final String? depthFilename;
  final String? confidenceFilename;
  final double? depthScaleMPerUnit;
  final int? timestampMs;
  final CameraIntrinsics? intrinsics;
  final List<double>? poseC2w4x4;
  final TrackingQuality trackingState;
  final double? blurScore;
  final double? exposureEv;

  factory CaptureFrame.fromJson(Map<String, dynamic> json) => CaptureFrame(
        frameId: _asString(json['frame_id'], field: 'frame_id'),
        rgbFilename: _asString(json['rgb_filename'], field: 'rgb_filename'),
        depthFilename: json['depth_filename'] as String?,
        confidenceFilename: json['confidence_filename'] as String?,
        depthScaleMPerUnit: json['depth_scale_m_per_unit'] != null
            ? _asDouble(json['depth_scale_m_per_unit'], field: 'depth_scale_m_per_unit')
            : null,
        timestampMs: json['timestamp_ms'] != null
            ? _asInt(json['timestamp_ms'], field: 'timestamp_ms')
            : null,
        intrinsics: json['intrinsics'] != null
            ? CameraIntrinsics.fromJson(_asMap(json['intrinsics'], field: 'intrinsics'))
            : null,
        poseC2w4x4: json['pose_c2w_4x4'] != null
            ? _asDoubleList(json['pose_c2w_4x4'], field: 'pose_c2w_4x4', exactLength: 16)
            : null,
        trackingState: TrackingQuality.fromWire(json['tracking_state'] as String?),
        blurScore: json['blur_score'] != null
            ? _asDouble(json['blur_score'], field: 'blur_score')
            : null,
        exposureEv: json['exposure_ev'] != null
            ? _asDouble(json['exposure_ev'], field: 'exposure_ev')
            : null,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'frame_id': frameId,
      'rgb_filename': rgbFilename,
      'tracking_state': trackingState.wireValue,
    };
    if (depthFilename != null) map['depth_filename'] = depthFilename;
    if (confidenceFilename != null) map['confidence_filename'] = confidenceFilename;
    if (depthScaleMPerUnit != null) map['depth_scale_m_per_unit'] = depthScaleMPerUnit;
    if (timestampMs != null) map['timestamp_ms'] = timestampMs;
    if (intrinsics != null) map['intrinsics'] = intrinsics!.toJson();
    if (poseC2w4x4 != null) map['pose_c2w_4x4'] = poseC2w4x4;
    if (blurScore != null) map['blur_score'] = blurScore;
    if (exposureEv != null) map['exposure_ev'] = exposureEv;
    return map;
  }
}

class CaptureBundleManifest {
  const CaptureBundleManifest({
    this.schemaVersion = '1.0.0',
    this.sessionName,
    required this.sensorMode,
    this.coordinateSystem = 'right_handed_y_up_meters',
    this.capturedAt,
    this.deviceInfo,
    this.scaleReference,
    required this.frames,
  });

  final String schemaVersion;
  final String? sessionName;
  final SensorMode sensorMode;
  final String coordinateSystem;
  final String? capturedAt;
  final DeviceInfo? deviceInfo;
  final ScaleReference? scaleReference;
  final List<CaptureFrame> frames;

  factory CaptureBundleManifest.fromJson(Map<String, dynamic> json) {
    final rawFrames = json['frames'];
    if (rawFrames is! List) {
      throw const FormatException('Expected list for frames');
    }
    return CaptureBundleManifest(
      schemaVersion: _asString(json['schema_version'], field: 'schema_version'),
      sessionName: json['session_name'] as String?,
      sensorMode: SensorMode.fromWire(_asString(json['sensor_mode'], field: 'sensor_mode')),
      coordinateSystem:
          (json['coordinate_system'] as String?) ?? 'right_handed_y_up_meters',
      capturedAt: json['captured_at'] as String?,
      deviceInfo: json['device_info'] != null
          ? DeviceInfo.fromJson(_asMap(json['device_info'], field: 'device_info'))
          : null,
      scaleReference: json['scale_reference'] != null
          ? ScaleReference.fromJson(
              _asMap(json['scale_reference'], field: 'scale_reference'),
            )
          : null,
      frames: rawFrames
          .map((f) => CaptureFrame.fromJson(_asMap(f, field: 'frames[]')))
          .toList(growable: false),
    );
  }

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'schema_version': schemaVersion,
      'sensor_mode': sensorMode.wireValue,
      'coordinate_system': coordinateSystem,
      'frames': frames.map((f) => f.toJson()).toList(growable: false),
    };
    if (sessionName != null) map['session_name'] = sessionName;
    if (capturedAt != null) map['captured_at'] = capturedAt;
    if (deviceInfo != null) map['device_info'] = deviceInfo!.toJson();
    if (scaleReference != null) map['scale_reference'] = scaleReference!.toJson();
    return map;
  }
}

// ---------------------------------------------------------------------------
// measurements.schema.json
// ---------------------------------------------------------------------------

class AccuracyEstimate {
  const AccuracyEstimate({
    required this.mode,
    required this.wallErrorBoundCm,
    required this.areaErrorBoundPct,
    required this.confidenceLevel,
  });

  final SensorMode mode;
  final double wallErrorBoundCm;
  final double areaErrorBoundPct;
  final String confidenceLevel;

  factory AccuracyEstimate.fromJson(Map<String, dynamic> json) => AccuracyEstimate(
        mode: SensorMode.fromWire(_asString(json['mode'], field: 'mode')),
        wallErrorBoundCm: _asDouble(json['wall_error_bound_cm'], field: 'wall_error_bound_cm'),
        areaErrorBoundPct:
            _asDouble(json['area_error_bound_pct'], field: 'area_error_bound_pct'),
        confidenceLevel: _asString(json['confidence_level'], field: 'confidence_level'),
      );

  Map<String, dynamic> toJson() => {
        'mode': mode.wireValue,
        'wall_error_bound_cm': wallErrorBoundCm,
        'area_error_bound_pct': areaErrorBoundPct,
        'confidence_level': confidenceLevel,
      };
}

class RoomBoundingBox {
  const RoomBoundingBox({
    required this.minXyz,
    required this.maxXyz,
    required this.widthX,
    required this.heightY,
    required this.depthZ,
  });

  final List<double> minXyz;
  final List<double> maxXyz;
  final double widthX;
  final double heightY;
  final double depthZ;

  factory RoomBoundingBox.fromJson(Map<String, dynamic> json) => RoomBoundingBox(
        minXyz: _asDoubleList(json['min_xyz'], field: 'min_xyz', exactLength: 3),
        maxXyz: _asDoubleList(json['max_xyz'], field: 'max_xyz', exactLength: 3),
        widthX: _asDouble(json['width_x'], field: 'width_x'),
        heightY: _asDouble(json['height_y'], field: 'height_y'),
        depthZ: _asDouble(json['depth_z'], field: 'depth_z'),
      );

  Map<String, dynamic> toJson() => {
        'min_xyz': minXyz,
        'max_xyz': maxXyz,
        'width_x': widthX,
        'height_y': heightY,
        'depth_z': depthZ,
      };
}

class MeasurementsSummary {
  const MeasurementsSummary({
    required this.floorAreaM2,
    required this.wallAreaM2,
    required this.netWallAreaM2,
    required this.volumeM3,
    required this.perimeterM,
    required this.ceilingHeightM,
    required this.wallCount,
    required this.openingCount,
    required this.furnitureCount,
    required this.boundingBoxM,
  });

  final double floorAreaM2;
  final double wallAreaM2;
  final double netWallAreaM2;
  final double volumeM3;
  final double perimeterM;
  final double ceilingHeightM;
  final int wallCount;
  final int openingCount;
  final int furnitureCount;
  final RoomBoundingBox boundingBoxM;

  factory MeasurementsSummary.fromJson(Map<String, dynamic> json) =>
      MeasurementsSummary(
        floorAreaM2: _asDouble(json['floor_area_m2'], field: 'floor_area_m2'),
        wallAreaM2: _asDouble(json['wall_area_m2'], field: 'wall_area_m2'),
        netWallAreaM2: _asDouble(json['net_wall_area_m2'], field: 'net_wall_area_m2'),
        volumeM3: _asDouble(json['volume_m3'], field: 'volume_m3'),
        perimeterM: _asDouble(json['perimeter_m'], field: 'perimeter_m'),
        ceilingHeightM: _asDouble(json['ceiling_height_m'], field: 'ceiling_height_m'),
        wallCount: _asInt(json['wall_count'], field: 'wall_count'),
        openingCount: _asInt(json['opening_count'], field: 'opening_count'),
        furnitureCount: _asInt(json['furniture_count'], field: 'furniture_count'),
        boundingBoxM: RoomBoundingBox.fromJson(
          _asMap(json['bounding_box_m'], field: 'bounding_box_m'),
        ),
      );

  Map<String, dynamic> toJson() => {
        'floor_area_m2': floorAreaM2,
        'wall_area_m2': wallAreaM2,
        'net_wall_area_m2': netWallAreaM2,
        'volume_m3': volumeM3,
        'perimeter_m': perimeterM,
        'ceiling_height_m': ceilingHeightM,
        'wall_count': wallCount,
        'opening_count': openingCount,
        'furniture_count': furnitureCount,
        'bounding_box_m': boundingBoxM.toJson(),
      };
}

class WallSegment {
  const WallSegment({
    required this.wallId,
    required this.meshNodeName,
    this.label,
    required this.startXz,
    required this.endXz,
    required this.lengthM,
    required this.heightM,
    required this.areaM2,
    required this.inwardNormal,
    this.surfaceMaterial,
  });

  final String wallId;
  final String meshNodeName;
  final String? label;
  final List<double> startXz;
  final List<double> endXz;
  final double lengthM;
  final double heightM;
  final double areaM2;
  final List<double> inwardNormal;
  final String? surfaceMaterial;

  factory WallSegment.fromJson(Map<String, dynamic> json) => WallSegment(
        wallId: _asString(json['wall_id'], field: 'wall_id'),
        meshNodeName: _asString(json['mesh_node_name'], field: 'mesh_node_name'),
        label: json['label'] as String?,
        startXz: _asDoubleList(json['start_xz'], field: 'start_xz', exactLength: 2),
        endXz: _asDoubleList(json['end_xz'], field: 'end_xz', exactLength: 2),
        lengthM: _asDouble(json['length_m'], field: 'length_m'),
        heightM: _asDouble(json['height_m'], field: 'height_m'),
        areaM2: _asDouble(json['area_m2'], field: 'area_m2'),
        inwardNormal:
            _asDoubleList(json['inward_normal'], field: 'inward_normal', exactLength: 3),
        surfaceMaterial: json['surface_material'] as String?,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'wall_id': wallId,
      'mesh_node_name': meshNodeName,
      'start_xz': startXz,
      'end_xz': endXz,
      'length_m': lengthM,
      'height_m': heightM,
      'area_m2': areaM2,
      'inward_normal': inwardNormal,
    };
    if (label != null) map['label'] = label;
    if (surfaceMaterial != null) map['surface_material'] = surfaceMaterial;
    return map;
  }
}

class RoomOpening {
  const RoomOpening({
    required this.openingId,
    required this.openingType,
    required this.wallId,
    required this.meshNodeName,
    required this.offsetAlongWallM,
    required this.widthM,
    required this.heightM,
    required this.sillHeightM,
    required this.centerXyz,
  });

  final String openingId;
  final String openingType;
  final String wallId;
  final String meshNodeName;
  final double offsetAlongWallM;
  final double widthM;
  final double heightM;
  final double sillHeightM;
  final List<double> centerXyz;

  bool get isWindow => openingType == 'window';

  factory RoomOpening.fromJson(Map<String, dynamic> json) => RoomOpening(
        openingId: _asString(json['opening_id'], field: 'opening_id'),
        openingType: _asString(json['opening_type'], field: 'opening_type'),
        wallId: _asString(json['wall_id'], field: 'wall_id'),
        meshNodeName: _asString(json['mesh_node_name'], field: 'mesh_node_name'),
        offsetAlongWallM:
            _asDouble(json['offset_along_wall_m'], field: 'offset_along_wall_m'),
        widthM: _asDouble(json['width_m'], field: 'width_m'),
        heightM: _asDouble(json['height_m'], field: 'height_m'),
        sillHeightM: _asDouble(json['sill_height_m'], field: 'sill_height_m'),
        centerXyz: _asDoubleList(json['center_xyz'], field: 'center_xyz', exactLength: 3),
      );

  Map<String, dynamic> toJson() => {
        'opening_id': openingId,
        'opening_type': openingType,
        'wall_id': wallId,
        'mesh_node_name': meshNodeName,
        'offset_along_wall_m': offsetAlongWallM,
        'width_m': widthM,
        'height_m': heightM,
        'sill_height_m': sillHeightM,
        'center_xyz': centerXyz,
      };
}

class FurnitureObject {
  const FurnitureObject({
    required this.objectId,
    required this.label,
    required this.category,
    required this.meshNodeName,
    required this.centerXyz,
    required this.dimensionsXyz,
    required this.yawRad,
    required this.confidence,
  });

  final String objectId;
  final String label;
  final String category;
  final String meshNodeName;
  final List<double> centerXyz;
  final List<double> dimensionsXyz;
  final double yawRad;
  final double confidence;

  factory FurnitureObject.fromJson(Map<String, dynamic> json) => FurnitureObject(
        objectId: _asString(json['object_id'], field: 'object_id'),
        label: _asString(json['label'], field: 'label'),
        category: _asString(json['category'], field: 'category'),
        meshNodeName: _asString(json['mesh_node_name'], field: 'mesh_node_name'),
        centerXyz: _asDoubleList(json['center_xyz'], field: 'center_xyz', exactLength: 3),
        dimensionsXyz:
            _asDoubleList(json['dimensions_xyz'], field: 'dimensions_xyz', exactLength: 3),
        yawRad: _asDouble(json['yaw_rad'], field: 'yaw_rad'),
        confidence: _asDouble(json['confidence'], field: 'confidence'),
      );

  Map<String, dynamic> toJson() => {
        'object_id': objectId,
        'label': label,
        'category': category,
        'mesh_node_name': meshNodeName,
        'center_xyz': centerXyz,
        'dimensions_xyz': dimensionsXyz,
        'yaw_rad': yawRad,
        'confidence': confidence,
      };
}

class LightPortal {
  const LightPortal({
    required this.portalId,
    required this.positionXyz,
    required this.inwardNormal,
    required this.widthM,
    required this.heightM,
    required this.intensity,
    required this.colorKelvin,
  });

  final String portalId;
  final List<double> positionXyz;
  final List<double> inwardNormal;
  final double widthM;
  final double heightM;
  final double intensity;
  final double colorKelvin;

  factory LightPortal.fromJson(Map<String, dynamic> json) => LightPortal(
        portalId: _asString(json['portal_id'], field: 'portal_id'),
        positionXyz:
            _asDoubleList(json['position_xyz'], field: 'position_xyz', exactLength: 3),
        inwardNormal:
            _asDoubleList(json['inward_normal'], field: 'inward_normal', exactLength: 3),
        widthM: _asDouble(json['width_m'], field: 'width_m'),
        heightM: _asDouble(json['height_m'], field: 'height_m'),
        intensity: _asDouble(json['intensity'], field: 'intensity'),
        colorKelvin: _asDouble(json['color_kelvin'], field: 'color_kelvin'),
      );

  Map<String, dynamic> toJson() => {
        'portal_id': portalId,
        'position_xyz': positionXyz,
        'inward_normal': inwardNormal,
        'width_m': widthM,
        'height_m': heightM,
        'intensity': intensity,
        'color_kelvin': colorKelvin,
      };
}

class MeasurementAnnotation {
  const MeasurementAnnotation({
    required this.annotationId,
    required this.label,
    required this.rawPointA,
    required this.rawPointB,
    required this.snappedPointA,
    required this.snappedPointB,
    required this.snappedA,
    required this.snappedB,
    this.snapTargetA,
    this.snapTargetB,
    required this.distanceM,
    required this.horizontalDistanceM,
    required this.verticalDeltaM,
    required this.deltaXyz,
    required this.accuracyBoundCm,
    required this.scaleCalibrated,
  });

  final String annotationId;
  final String label;
  final List<double> rawPointA;
  final List<double> rawPointB;
  final List<double> snappedPointA;
  final List<double> snappedPointB;
  final bool snappedA;
  final bool snappedB;
  final String? snapTargetA;
  final String? snapTargetB;
  final double distanceM;
  final double horizontalDistanceM;
  final double verticalDeltaM;
  final List<double> deltaXyz;
  final double accuracyBoundCm;
  final bool scaleCalibrated;

  factory MeasurementAnnotation.fromJson(Map<String, dynamic> json) =>
      MeasurementAnnotation(
        annotationId: _asString(json['annotation_id'], field: 'annotation_id'),
        label: _asString(json['label'], field: 'label'),
        rawPointA: _asDoubleList(json['raw_point_a'], field: 'raw_point_a', exactLength: 3),
        rawPointB: _asDoubleList(json['raw_point_b'], field: 'raw_point_b', exactLength: 3),
        snappedPointA:
            _asDoubleList(json['snapped_point_a'], field: 'snapped_point_a', exactLength: 3),
        snappedPointB:
            _asDoubleList(json['snapped_point_b'], field: 'snapped_point_b', exactLength: 3),
        snappedA: json['snapped_a'] == true,
        snappedB: json['snapped_b'] == true,
        snapTargetA: json['snap_target_a'] as String?,
        snapTargetB: json['snap_target_b'] as String?,
        distanceM: _asDouble(json['distance_m'], field: 'distance_m'),
        horizontalDistanceM:
            _asDouble(json['horizontal_distance_m'], field: 'horizontal_distance_m'),
        verticalDeltaM: _asDouble(json['vertical_delta_m'], field: 'vertical_delta_m'),
        deltaXyz: _asDoubleList(json['delta_xyz'], field: 'delta_xyz', exactLength: 3),
        accuracyBoundCm: _asDouble(json['accuracy_bound_cm'], field: 'accuracy_bound_cm'),
        scaleCalibrated: json['scale_calibrated'] == true,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'annotation_id': annotationId,
      'label': label,
      'raw_point_a': rawPointA,
      'raw_point_b': rawPointB,
      'snapped_point_a': snappedPointA,
      'snapped_point_b': snappedPointB,
      'snapped_a': snappedA,
      'snapped_b': snappedB,
      'distance_m': distanceM,
      'horizontal_distance_m': horizontalDistanceM,
      'vertical_delta_m': verticalDeltaM,
      'delta_xyz': deltaXyz,
      'accuracy_bound_cm': accuracyBoundCm,
      'scale_calibrated': scaleCalibrated,
    };
    if (snapTargetA != null) map['snap_target_a'] = snapTargetA;
    if (snapTargetB != null) map['snap_target_b'] = snapTargetB;
    return map;
  }
}

class RoomMeasurements {
  const RoomMeasurements({
    this.schemaVersion = '1.0.0',
    required this.roomId,
    this.units = 'meters',
    this.coordinateSystem = 'right_handed_y_up_meters',
    required this.scaleCalibrated,
    this.scaleFactor = 1.0,
    required this.accuracyEstimate,
    required this.summary,
    required this.floorPolygonXz,
    required this.walls,
    required this.openings,
    required this.furniture,
    this.lightPortals,
    required this.annotations,
  });

  final String schemaVersion;
  final String roomId;
  final String units;
  final String coordinateSystem;
  final bool scaleCalibrated;
  final double scaleFactor;
  final AccuracyEstimate accuracyEstimate;
  final MeasurementsSummary summary;
  final List<List<double>> floorPolygonXz;
  final List<WallSegment> walls;
  final List<RoomOpening> openings;
  final List<FurnitureObject> furniture;
  final List<LightPortal>? lightPortals;
  final List<MeasurementAnnotation> annotations;

  factory RoomMeasurements.fromJson(Map<String, dynamic> json) {
    final polyRaw = json['floor_polygon_xz'];
    if (polyRaw is! List) {
      throw const FormatException('Expected list for floor_polygon_xz');
    }
    return RoomMeasurements(
      schemaVersion: _asString(json['schema_version'], field: 'schema_version'),
      roomId: _asString(json['room_id'], field: 'room_id'),
      units: _asString(json['units'], field: 'units'),
      coordinateSystem: _asString(json['coordinate_system'], field: 'coordinate_system'),
      scaleCalibrated: json['scale_calibrated'] == true,
      scaleFactor: json['scale_factor'] != null
          ? _asDouble(json['scale_factor'], field: 'scale_factor')
          : 1.0,
      accuracyEstimate: AccuracyEstimate.fromJson(
        _asMap(json['accuracy_estimate'], field: 'accuracy_estimate'),
      ),
      summary: MeasurementsSummary.fromJson(_asMap(json['summary'], field: 'summary')),
      floorPolygonXz: polyRaw
          .map((pt) => _asDoubleList(pt, field: 'floor_polygon_xz[]', exactLength: 2))
          .toList(growable: false),
      walls: (json['walls'] as List)
          .map((w) => WallSegment.fromJson(_asMap(w, field: 'walls[]')))
          .toList(growable: false),
      openings: (json['openings'] as List)
          .map((o) => RoomOpening.fromJson(_asMap(o, field: 'openings[]')))
          .toList(growable: false),
      furniture: (json['furniture'] as List)
          .map((f) => FurnitureObject.fromJson(_asMap(f, field: 'furniture[]')))
          .toList(growable: false),
      lightPortals: json['light_portals'] != null
          ? (json['light_portals'] as List)
              .map((lp) => LightPortal.fromJson(_asMap(lp, field: 'light_portals[]')))
              .toList(growable: false)
          : null,
      annotations: (json['annotations'] as List)
          .map((a) =>
              MeasurementAnnotation.fromJson(_asMap(a, field: 'annotations[]')))
          .toList(growable: false),
    );
  }

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'schema_version': schemaVersion,
      'room_id': roomId,
      'units': units,
      'coordinate_system': coordinateSystem,
      'scale_calibrated': scaleCalibrated,
      'scale_factor': scaleFactor,
      'accuracy_estimate': accuracyEstimate.toJson(),
      'summary': summary.toJson(),
      'floor_polygon_xz': floorPolygonXz,
      'walls': walls.map((w) => w.toJson()).toList(growable: false),
      'openings': openings.map((o) => o.toJson()).toList(growable: false),
      'furniture': furniture.map((f) => f.toJson()).toList(growable: false),
      'annotations': annotations.map((a) => a.toJson()).toList(growable: false),
    };
    if (lightPortals != null) {
      map['light_portals'] =
          lightPortals!.map((lp) => lp.toJson()).toList(growable: false);
    }
    return map;
  }
}

// ---------------------------------------------------------------------------
// reconstruction_result.schema.json & API envelopes
// ---------------------------------------------------------------------------

class SessionErrorInfo {
  const SessionErrorInfo({
    required this.code,
    required this.message,
    this.details,
  });

  final String code;
  final String message;
  final Map<String, dynamic>? details;

  factory SessionErrorInfo.fromJson(Map<String, dynamic> json) => SessionErrorInfo(
        code: _asString(json['code'], field: 'code'),
        message: _asString(json['message'], field: 'message'),
        details: json['details'] != null
            ? _asMap(json['details'], field: 'details')
            : null,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'code': code,
      'message': message,
    };
    if (details != null) map['details'] = details;
    return map;
  }
}

class CameraViewFrame {
  const CameraViewFrame({
    required this.frameId,
    required this.imageUrl,
    this.blurScore,
    required this.intrinsics,
    required this.poseC2w4x4,
  });

  final String frameId;
  final String imageUrl;
  final double? blurScore;
  final CameraIntrinsics intrinsics;
  final List<double> poseC2w4x4;

  factory CameraViewFrame.fromJson(Map<String, dynamic> json) => CameraViewFrame(
        frameId: _asString(json['frame_id'], field: 'frame_id'),
        imageUrl: _asString(json['image_url'], field: 'image_url'),
        blurScore: json['blur_score'] != null
            ? _asDouble(json['blur_score'], field: 'blur_score')
            : null,
        intrinsics:
            CameraIntrinsics.fromJson(_asMap(json['intrinsics'], field: 'intrinsics')),
        poseC2w4x4: _asDoubleList(
          json['pose_c2w_4x4'],
          field: 'pose_c2w_4x4',
          exactLength: 16,
        ),
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'frame_id': frameId,
      'image_url': imageUrl,
      'intrinsics': intrinsics.toJson(),
      'pose_c2w_4x4': poseC2w4x4,
    };
    if (blurScore != null) map['blur_score'] = blurScore;
    return map;
  }
}

class ReconstructionArtifacts {
  const ReconstructionArtifacts({
    required this.glbUrl,
    required this.usdzUrl,
    required this.plyUrl,
    required this.floorplanSvgUrl,
    required this.measurementsJsonUrl,
    this.textures,
    this.previewFrames,
  });

  final String glbUrl;
  final String usdzUrl;
  final String plyUrl;
  final String floorplanSvgUrl;
  final String measurementsJsonUrl;
  final List<String>? textures;
  final List<CameraViewFrame>? previewFrames;

  factory ReconstructionArtifacts.fromJson(Map<String, dynamic> json) =>
      ReconstructionArtifacts(
        glbUrl: _asString(json['glb_url'], field: 'glb_url'),
        usdzUrl: _asString(json['usdz_url'], field: 'usdz_url'),
        plyUrl: _asString(json['ply_url'], field: 'ply_url'),
        floorplanSvgUrl: _asString(json['floorplan_svg_url'], field: 'floorplan_svg_url'),
        measurementsJsonUrl:
            _asString(json['measurements_json_url'], field: 'measurements_json_url'),
        textures: json['textures'] != null
            ? (json['textures'] as List).map((e) => e.toString()).toList(growable: false)
            : null,
        previewFrames: json['preview_frames'] != null
            ? (json['preview_frames'] as List)
                .map((e) => CameraViewFrame.fromJson(_asMap(e, field: 'preview_frames[]')))
                .toList(growable: false)
            : null,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'glb_url': glbUrl,
      'usdz_url': usdzUrl,
      'ply_url': plyUrl,
      'floorplan_svg_url': floorplanSvgUrl,
      'measurements_json_url': measurementsJsonUrl,
    };
    if (textures != null) map['textures'] = textures;
    if (previewFrames != null) {
      map['preview_frames'] =
          previewFrames!.map((e) => e.toJson()).toList(growable: false);
    }
    return map;
  }
}

class QualityMetrics {
  const QualityMetrics({
    this.fusedPointCount,
    this.meshVertexCount,
    this.meshTriangleCount,
    this.meanPlaneResidualCm,
    this.textureCoveragePct,
    this.pbrMapsGenerated,
  });

  final int? fusedPointCount;
  final int? meshVertexCount;
  final int? meshTriangleCount;
  final double? meanPlaneResidualCm;
  final double? textureCoveragePct;
  final bool? pbrMapsGenerated;

  factory QualityMetrics.fromJson(Map<String, dynamic> json) => QualityMetrics(
        fusedPointCount: json['fused_point_count'] != null
            ? _asInt(json['fused_point_count'], field: 'fused_point_count')
            : null,
        meshVertexCount: json['mesh_vertex_count'] != null
            ? _asInt(json['mesh_vertex_count'], field: 'mesh_vertex_count')
            : null,
        meshTriangleCount: json['mesh_triangle_count'] != null
            ? _asInt(json['mesh_triangle_count'], field: 'mesh_triangle_count')
            : null,
        meanPlaneResidualCm: json['mean_plane_residual_cm'] != null
            ? _asDouble(json['mean_plane_residual_cm'], field: 'mean_plane_residual_cm')
            : null,
        textureCoveragePct: json['texture_coverage_pct'] != null
            ? _asDouble(json['texture_coverage_pct'], field: 'texture_coverage_pct')
            : null,
        pbrMapsGenerated: json['pbr_maps_generated'] as bool?,
      );

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{};
    if (fusedPointCount != null) map['fused_point_count'] = fusedPointCount;
    if (meshVertexCount != null) map['mesh_vertex_count'] = meshVertexCount;
    if (meshTriangleCount != null) map['mesh_triangle_count'] = meshTriangleCount;
    if (meanPlaneResidualCm != null) {
      map['mean_plane_residual_cm'] = meanPlaneResidualCm;
    }
    if (textureCoveragePct != null) {
      map['texture_coverage_pct'] = textureCoveragePct;
    }
    if (pbrMapsGenerated != null) map['pbr_maps_generated'] = pbrMapsGenerated;
    return map;
  }
}

class ReconstructionResult {
  const ReconstructionResult({
    this.schemaVersion = '1.0.0',
    required this.sessionId,
    required this.name,
    this.datasetId,
    required this.sensorMode,
    required this.status,
    required this.currentStage,
    required this.progressPct,
    this.revision = 1,
    required this.scaleCalibrated,
    required this.scaleFactor,
    required this.frameCount,
    required this.stageTimingsMs,
    this.totalDurationMs,
    required this.warnings,
    this.error,
    this.artifacts,
    this.qualityMetrics,
    this.measurements,
    required this.createdAt,
    required this.updatedAt,
  });

  final String schemaVersion;
  final String sessionId;
  final String name;
  final String? datasetId;
  final SensorMode sensorMode;
  final SessionStatus status;
  final PipelineStage currentStage;
  final double progressPct;
  final int revision;
  final bool scaleCalibrated;
  final double scaleFactor;
  final int frameCount;
  final Map<String, double> stageTimingsMs;
  final double? totalDurationMs;
  final List<String> warnings;
  final SessionErrorInfo? error;
  final ReconstructionArtifacts? artifacts;
  final QualityMetrics? qualityMetrics;
  final RoomMeasurements? measurements;
  final String createdAt;
  final String updatedAt;

  factory ReconstructionResult.fromJson(Map<String, dynamic> json) {
    final timingsRaw = _asMap(json['stage_timings_ms'], field: 'stage_timings_ms');
    final timings = timingsRaw.map(
      (k, v) => MapEntry(k, _asDouble(v, field: 'stage_timings_ms.$k')),
    );
    return ReconstructionResult(
      schemaVersion: _asString(json['schema_version'], field: 'schema_version'),
      sessionId: _asString(json['session_id'], field: 'session_id'),
      name: _asString(json['name'], field: 'name'),
      datasetId: json['dataset_id'] as String?,
      sensorMode: SensorMode.fromWire(_asString(json['sensor_mode'], field: 'sensor_mode')),
      status: SessionStatus.fromWire(_asString(json['status'], field: 'status')),
      currentStage:
          PipelineStage.fromWire(_asString(json['current_stage'], field: 'current_stage')),
      progressPct: _asDouble(json['progress_pct'], field: 'progress_pct'),
      revision: json['revision'] != null ? _asInt(json['revision'], field: 'revision') : 1,
      scaleCalibrated: json['scale_calibrated'] == true,
      scaleFactor: _asDouble(json['scale_factor'], field: 'scale_factor'),
      frameCount: _asInt(json['frame_count'], field: 'frame_count'),
      stageTimingsMs: timings,
      totalDurationMs: json['total_duration_ms'] != null
          ? _asDouble(json['total_duration_ms'], field: 'total_duration_ms')
          : null,
      warnings: (json['warnings'] as List)
          .map((e) => e.toString())
          .toList(growable: false),
      error: json['error'] != null
          ? SessionErrorInfo.fromJson(_asMap(json['error'], field: 'error'))
          : null,
      artifacts: json['artifacts'] != null
          ? ReconstructionArtifacts.fromJson(
              _asMap(json['artifacts'], field: 'artifacts'),
            )
          : null,
      qualityMetrics: json['quality_metrics'] != null
          ? QualityMetrics.fromJson(
              _asMap(json['quality_metrics'], field: 'quality_metrics'),
            )
          : null,
      measurements: json['measurements'] != null
          ? RoomMeasurements.fromJson(_asMap(json['measurements'], field: 'measurements'))
          : null,
      createdAt: _asString(json['created_at'], field: 'created_at'),
      updatedAt: _asString(json['updated_at'], field: 'updated_at'),
    );
  }

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{
      'schema_version': schemaVersion,
      'session_id': sessionId,
      'name': name,
      'sensor_mode': sensorMode.wireValue,
      'status': status.wireValue,
      'current_stage': currentStage.wireValue,
      'progress_pct': progressPct,
      'revision': revision,
      'scale_calibrated': scaleCalibrated,
      'scale_factor': scaleFactor,
      'frame_count': frameCount,
      'stage_timings_ms': stageTimingsMs,
      'warnings': warnings,
      'created_at': createdAt,
      'updated_at': updatedAt,
    };
    if (datasetId != null) map['dataset_id'] = datasetId;
    if (totalDurationMs != null) map['total_duration_ms'] = totalDurationMs;
    if (error != null) map['error'] = error!.toJson();
    if (artifacts != null) map['artifacts'] = artifacts!.toJson();
    if (qualityMetrics != null) map['quality_metrics'] = qualityMetrics!.toJson();
    if (measurements != null) map['measurements'] = measurements!.toJson();
    return map;
  }
}

class SessionSummaryItem {
  const SessionSummaryItem({
    required this.sessionId,
    required this.name,
    this.datasetId,
    required this.sensorMode,
    required this.status,
    required this.currentStage,
    required this.progressPct,
    required this.scaleCalibrated,
    required this.frameCount,
    required this.createdAt,
    required this.updatedAt,
  });

  final String sessionId;
  final String name;
  final String? datasetId;
  final SensorMode sensorMode;
  final SessionStatus status;
  final PipelineStage currentStage;
  final double progressPct;
  final bool scaleCalibrated;
  final int frameCount;
  final String createdAt;
  final String updatedAt;

  factory SessionSummaryItem.fromJson(Map<String, dynamic> json) => SessionSummaryItem(
        sessionId: _asString(json['session_id'], field: 'session_id'),
        name: _asString(json['name'], field: 'name'),
        datasetId: json['dataset_id'] as String?,
        sensorMode: SensorMode.fromWire(_asString(json['sensor_mode'], field: 'sensor_mode')),
        status: SessionStatus.fromWire(_asString(json['status'], field: 'status')),
        currentStage:
            PipelineStage.fromWire(_asString(json['current_stage'], field: 'current_stage')),
        progressPct: _asDouble(json['progress_pct'], field: 'progress_pct'),
        scaleCalibrated: json['scale_calibrated'] == true,
        frameCount: _asInt(json['frame_count'], field: 'frame_count'),
        createdAt: _asString(json['created_at'], field: 'created_at'),
        updatedAt: _asString(json['updated_at'], field: 'updated_at'),
      );
}

class BenchmarkDatasetInfo {
  const BenchmarkDatasetInfo({
    required this.datasetId,
    required this.name,
    required this.description,
    required this.layoutType,
    required this.frameCount,
    required this.supportedModes,
    required this.thumbnailUrl,
    required this.floorAreaM2,
    required this.ceilingHeightM,
    required this.wallCount,
  });

  final String datasetId;
  final String name;
  final String description;
  final String layoutType;
  final int frameCount;
  final List<SensorMode> supportedModes;
  final String thumbnailUrl;
  final double floorAreaM2;
  final double ceilingHeightM;
  final int wallCount;

  factory BenchmarkDatasetInfo.fromJson(Map<String, dynamic> json) {
    final gt = json['ground_truth'] != null
        ? _asMap(json['ground_truth'], field: 'ground_truth')
        : <String, dynamic>{};
    return BenchmarkDatasetInfo(
      datasetId: _asString(json['dataset_id'], field: 'dataset_id'),
      name: _asString(json['name'], field: 'name'),
      description: (json['description'] as String?) ?? '',
      layoutType: (json['layout_type'] as String?) ?? 'rectangular',
      frameCount: json['frame_count'] is num ? (json['frame_count'] as num).toInt() : 12,
      supportedModes: json['supported_modes'] is List
          ? (json['supported_modes'] as List)
              .map((m) => SensorMode.fromWire(m.toString()))
              .toList(growable: false)
          : const [SensorMode.lidarRgbd, SensorMode.rgbOnly],
      thumbnailUrl: (json['thumbnail_url'] as String?) ?? '',
      floorAreaM2: gt['floor_area_m2'] is num ? (gt['floor_area_m2'] as num).toDouble() : 0.0,
      ceilingHeightM:
          gt['ceiling_height_m'] is num ? (gt['ceiling_height_m'] as num).toDouble() : 0.0,
      wallCount: gt['wall_count'] is num ? (gt['wall_count'] as num).toInt() : 4,
    );
  }
}

class HealthResponse {
  const HealthResponse({
    required this.status,
    required this.service,
    required this.version,
    required this.supportedModes,
    required this.datasetsAvailable,
  });

  final String status;
  final String service;
  final String version;
  final List<SensorMode> supportedModes;
  final int datasetsAvailable;

  bool get isHealthy => status == 'ok';

  factory HealthResponse.fromJson(Map<String, dynamic> json) => HealthResponse(
        status: _asString(json['status'], field: 'status'),
        service: _asString(json['service'], field: 'service'),
        version: _asString(json['version'], field: 'version'),
        supportedModes: (json['supported_modes'] as List)
            .map((m) => SensorMode.fromWire(m.toString()))
            .toList(growable: false),
        datasetsAvailable: _asInt(json['datasets_available'], field: 'datasets_available'),
      );
}
