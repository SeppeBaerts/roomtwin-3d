import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../theme/studio_theme.dart';

/// Interactive 2D metric blueprint canvas drawing `floor_polygon_xz`, wall
/// dimensions, window/door openings, furniture footprints, and tap-to-measure
/// ruler segments.
class BlueprintCanvasWidget extends StatefulWidget {
  const BlueprintCanvasWidget({
    super.key,
    required this.measurements,
    required this.unitSystem,
    this.onMeasureSegment,
  });

  final RoomMeasurements measurements;
  final UnitSystem unitSystem;
  final void Function(List<double> pointA, List<double> pointB)? onMeasureSegment;

  @override
  State<BlueprintCanvasWidget> createState() => _BlueprintCanvasWidgetState();
}

class _BlueprintCanvasWidgetState extends State<BlueprintCanvasWidget> {
  Offset? _rulerStartXz;
  Offset? _rulerEndXz;

  _BlueprintTransform _computeTransform(Size size) {
    final pts = widget.measurements.floorPolygonXz;
    if (pts.isEmpty) {
      return _BlueprintTransform(
        minX: -2,
        minZ: -2,
        scale: 40,
        offsetX: size.width / 2,
        offsetY: size.height / 2,
      );
    }
    var minX = pts.first[0];
    var maxX = pts.first[0];
    var minZ = pts.first[1];
    var maxZ = pts.first[1];
    for (final p in pts) {
      minX = math.min(minX, p[0]);
      maxX = math.max(maxX, p[0]);
      minZ = math.min(minZ, p[1]);
      maxZ = math.max(maxZ, p[1]);
    }
    final spanX = math.max(0.5, maxX - minX);
    final spanZ = math.max(0.5, maxZ - minZ);
    const padding = 48.0;
    final availW = math.max(60.0, size.width - padding * 2);
    final availH = math.max(60.0, size.height - padding * 2);
    final scale = math.min(availW / spanX, availH / spanZ);
    final drawW = spanX * scale;
    final drawH = spanZ * scale;
    return _BlueprintTransform(
      minX: minX,
      minZ: minZ,
      scale: scale,
      offsetX: (size.width - drawW) / 2,
      offsetY: (size.height - drawH) / 2,
    );
  }

  void _handleTapDown(TapDownDetails details, BoxConstraints constraints) {
    final size = Size(constraints.maxWidth, constraints.maxHeight);
    final tf = _computeTransform(size);
    final tappedXz = tf.screenToWorld(details.localPosition);

    setState(() {
      if (_rulerStartXz == null || (_rulerStartXz != null && _rulerEndXz != null)) {
        _rulerStartXz = _snapToNearestCorner(tappedXz);
        _rulerEndXz = null;
      } else {
        _rulerEndXz = _snapToNearestCorner(tappedXz);
        final a = [_rulerStartXz!.dx, 0.0, _rulerStartXz!.dy];
        final b = [_rulerEndXz!.dx, 0.0, _rulerEndXz!.dy];
        widget.onMeasureSegment?.call(a, b);
      }
    });
  }

  Offset _snapToNearestCorner(Offset worldXz) {
    const snapRadiusM = 0.25;
    var best = worldXz;
    var bestDist = snapRadiusM;
    for (final pt in widget.measurements.floorPolygonXz) {
      final candidate = Offset(pt[0], pt[1]);
      final dist = (candidate - worldXz).distance;
      if (dist < bestDist) {
        bestDist = dist;
        best = candidate;
      }
    }
    return best;
  }

  @override
  Widget build(BuildContext context) {
    final rulerDistance = (_rulerStartXz != null && _rulerEndXz != null)
        ? (_rulerEndXz! - _rulerStartXz!).distance
        : null;

    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          child: Row(
            children: [
              Expanded(
                child: Text(
                  rulerDistance != null
                      ? 'Measured: ${UnitFormatter.formatLength(rulerDistance, widget.unitSystem)}'
                      : (_rulerStartXz != null
                          ? 'Tap second point to measure distance'
                          : 'Tap any two corners or points to measure'),
                  style: TextStyle(
                    color: rulerDistance != null
                        ? StudioTheme.accentCyan
                        : StudioTheme.textSecondary,
                    fontSize: 12,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              if (_rulerStartXz != null)
                TextButton(
                  onPressed: () {
                    setState(() {
                      _rulerStartXz = null;
                      _rulerEndXz = null;
                    });
                  },
                  child: const Text('Clear Ruler'),
                ),
            ],
          ),
        ),
        Expanded(
          child: Container(
            margin: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            decoration: BoxDecoration(
              color: StudioTheme.bgSurface,
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: StudioTheme.borderSubtle),
            ),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(12),
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTapDown: (details) => _handleTapDown(details, constraints),
                    child: CustomPaint(
                      size: Size(constraints.maxWidth, constraints.maxHeight),
                      painter: _BlueprintPainter(
                        measurements: widget.measurements,
                        unitSystem: widget.unitSystem,
                        transform: _computeTransform(
                          Size(constraints.maxWidth, constraints.maxHeight),
                        ),
                        rulerStartXz: _rulerStartXz,
                        rulerEndXz: _rulerEndXz,
                      ),
                    ),
                  );
                },
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _BlueprintTransform {
  const _BlueprintTransform({
    required this.minX,
    required this.minZ,
    required this.scale,
    required this.offsetX,
    required this.offsetY,
  });

  final double minX;
  final double minZ;
  final double scale;
  final double offsetX;
  final double offsetY;

  Offset worldToScreen(double x, double z) => Offset(
        offsetX + (x - minX) * scale,
        offsetY + (z - minZ) * scale,
      );

  Offset screenToWorld(Offset screen) => Offset(
        minX + (screen.dx - offsetX) / scale,
        minZ + (screen.dy - offsetY) / scale,
      );
}

class _BlueprintPainter extends CustomPainter {
  _BlueprintPainter({
    required this.measurements,
    required this.unitSystem,
    required this.transform,
    this.rulerStartXz,
    this.rulerEndXz,
  });

  final RoomMeasurements measurements;
  final UnitSystem unitSystem;
  final _BlueprintTransform transform;
  final Offset? rulerStartXz;
  final Offset? rulerEndXz;

  @override
  void paint(Canvas canvas, Size size) {
    // Subtle blueprint grid
    final gridPaint = Paint()
      ..color = StudioTheme.borderSubtle.withValues(alpha: 0.45)
      ..strokeWidth = 0.75;
    const gridStep = 28.0;
    for (var x = 0.0; x < size.width; x += gridStep) {
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), gridPaint);
    }
    for (var y = 0.0; y < size.height; y += gridStep) {
      canvas.drawLine(Offset(0, y), Offset(size.width, y), gridPaint);
    }

    // Floor polygon fill
    final poly = measurements.floorPolygonXz;
    if (poly.length >= 3) {
      final path = Path();
      final first = transform.worldToScreen(poly.first[0], poly.first[1]);
      path.moveTo(first.dx, first.dy);
      for (var i = 1; i < poly.length; i++) {
        final pt = transform.worldToScreen(poly[i][0], poly[i][1]);
        path.lineTo(pt.dx, pt.dy);
      }
      path.close();

      canvas.drawPath(
        path,
        Paint()..color = StudioTheme.bgElevated.withValues(alpha: 0.92),
      );
    }

    // Furniture footprints
    for (final item in measurements.furniture) {
      final cx = item.centerXyz[0];
      final cz = item.centerXyz[2];
      final w = item.dimensionsXyz[0] * transform.scale;
      final d = item.dimensionsXyz[2] * transform.scale;
      final screenCenter = transform.worldToScreen(cx, cz);

      canvas.save();
      canvas.translate(screenCenter.dx, screenCenter.dy);
      canvas.rotate(-item.yawRad);
      final rect = Rect.fromCenter(center: Offset.zero, width: w, height: d);
      canvas.drawRRect(
        RRect.fromRectAndRadius(rect, const Radius.circular(3)),
        Paint()..color = const Color(0xFF1F2B3D),
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(rect, const Radius.circular(3)),
        Paint()
          ..color = const Color(0xFF475569)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.0,
      );
      canvas.restore();

      _drawLabel(
        canvas,
        screenCenter,
        item.label,
        color: StudioTheme.textSecondary,
        fontSize: 9.5,
      );
    }

    // Structural walls and metric labels
    final wallPaint = Paint()
      ..color = StudioTheme.textPrimary
      ..strokeWidth = 3.5
      ..strokeCap = StrokeCap.round;

    for (final wall in measurements.walls) {
      final p1 = transform.worldToScreen(wall.startXz[0], wall.startXz[1]);
      final p2 = transform.worldToScreen(wall.endXz[0], wall.endXz[1]);
      canvas.drawLine(p1, p2, wallPaint);

      final mid = Offset((p1.dx + p2.dx) / 2, (p1.dy + p2.dy) / 2);
      final normalX = wall.inwardNormal[0];
      final normalZ = wall.inwardNormal[2];
      final labelOffset = Offset(
        mid.dx - normalX * 18,
        mid.dy - normalZ * 18,
      );
      _drawLabel(
        canvas,
        labelOffset,
        UnitFormatter.formatLengthCompact(wall.lengthM, unitSystem),
        color: StudioTheme.accentCyan,
        fontSize: 10.5,
        withPill: true,
      );
    }

    // Openings (windows = cyan, doors = amber)
    for (final opening in measurements.openings) {
      final wall = measurements.walls.where((w) => w.wallId == opening.wallId).firstOrNull;
      if (wall == null) continue;
      final dx = wall.endXz[0] - wall.startXz[0];
      final dz = wall.endXz[1] - wall.startXz[1];
      final len = math.sqrt(dx * dx + dz * dz);
      if (len <= 0.001) continue;
      final ux = dx / len;
      final uz = dz / len;
      final sX = wall.startXz[0] + ux * opening.offsetAlongWallM;
      final sZ = wall.startXz[1] + uz * opening.offsetAlongWallM;
      final eX = sX + ux * opening.widthM;
      final eZ = sZ + uz * opening.widthM;
      final p1 = transform.worldToScreen(sX, sZ);
      final p2 = transform.worldToScreen(eX, eZ);
      canvas.drawLine(
        p1,
        p2,
        Paint()
          ..color = opening.isWindow ? StudioTheme.accentCyan : StudioTheme.accentAmber
          ..strokeWidth = 6.0
          ..strokeCap = StrokeCap.butt,
      );
    }

    // Corner vertices
    for (final pt in poly) {
      final screen = transform.worldToScreen(pt[0], pt[1]);
      canvas.drawCircle(screen, 3.8, Paint()..color = StudioTheme.textPrimary);
    }

    // Persisted server annotations
    for (final ann in measurements.annotations) {
      final a = transform.worldToScreen(ann.snappedPointA[0], ann.snappedPointA[2]);
      final b = transform.worldToScreen(ann.snappedPointB[0], ann.snappedPointB[2]);
      canvas.drawLine(
        a,
        b,
        Paint()
          ..color = StudioTheme.accentEmerald.withValues(alpha: 0.75)
          ..strokeWidth = 1.6,
      );
    }

    // Active tap-to-measure ruler
    if (rulerStartXz != null) {
      final a = transform.worldToScreen(rulerStartXz!.dx, rulerStartXz!.dy);
      canvas.drawCircle(a, 6.0, Paint()..color = StudioTheme.accentCyan);
      if (rulerEndXz != null) {
        final b = transform.worldToScreen(rulerEndXz!.dx, rulerEndXz!.dy);
        canvas.drawLine(
          a,
          b,
          Paint()
            ..color = StudioTheme.accentCyan
            ..strokeWidth = 2.4,
        );
        canvas.drawCircle(b, 6.0, Paint()..color = StudioTheme.accentCyan);
        final mid = Offset((a.dx + b.dx) / 2, (a.dy + b.dy) / 2 - 14);
        final dist = (rulerEndXz! - rulerStartXz!).distance;
        _drawLabel(
          canvas,
          mid,
          UnitFormatter.formatLength(dist, unitSystem),
          color: StudioTheme.textPrimary,
          fontSize: 11,
          withPill: true,
        );
      }
    }
  }

  void _drawLabel(
    Canvas canvas,
    Offset center,
    String text, {
    required Color color,
    required double fontSize,
    bool withPill = false,
  }) {
    final painter = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: color,
          fontSize: fontSize,
          fontWeight: FontWeight.w600,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final topLeft = Offset(
      center.dx - painter.width / 2,
      center.dy - painter.height / 2,
    );

    if (withPill) {
      final bgRect = RRect.fromRectAndRadius(
        Rect.fromLTWH(
          topLeft.dx - 5,
          topLeft.dy - 2,
          painter.width + 10,
          painter.height + 4,
        ),
        const Radius.circular(4),
      );
      canvas.drawRRect(bgRect, Paint()..color = StudioTheme.bgCanvas.withValues(alpha: 0.9));
      canvas.drawRRect(
        bgRect,
        Paint()
          ..color = StudioTheme.borderStrong
          ..style = PaintingStyle.stroke
          ..strokeWidth = 0.75,
      );
    }

    painter.paint(canvas, topLeft);
  }

  @override
  bool shouldRepaint(covariant _BlueprintPainter oldDelegate) {
    return oldDelegate.measurements != measurements ||
        oldDelegate.unitSystem != unitSystem ||
        oldDelegate.rulerStartXz != rulerStartXz ||
        oldDelegate.rulerEndXz != rulerEndXz;
  }
}
