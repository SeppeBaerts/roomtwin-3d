import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../theme/studio_theme.dart';

/// 360-degree angular coverage radar visualizing captured 30-degree yaw sectors
/// and the live camera heading vector during guided room scanning.
class CoverageRadarPainter extends CustomPainter {
  CoverageRadarPainter({
    required this.visitedSectors,
    required this.sectorCount,
    this.headingRad,
    this.nearestDistanceM = 0.0,
    this.blurOk = true,
  });

  final Set<int> visitedSectors;
  final int sectorCount;
  final double? headingRad;
  final double nearestDistanceM;
  final bool blurOk;

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2, size.height / 2);
    final outerRadius = math.min(size.width, size.height) / 2 - 12;
    final innerRadius = outerRadius * 0.56;
    final sweep = (2 * math.pi) / sectorCount;

    // Background rings
    final bgPaint = Paint()
      ..color = StudioTheme.bgSurface.withValues(alpha: 0.88)
      ..style = PaintingStyle.fill;
    canvas.drawCircle(center, outerRadius + 8, bgPaint);

    final gridPaint = Paint()
      ..color = StudioTheme.borderSubtle
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0;
    canvas.drawCircle(center, outerRadius, gridPaint);
    canvas.drawCircle(center, outerRadius * 0.78, gridPaint);
    canvas.drawCircle(center, innerRadius, gridPaint);

    // Draw 12 yaw sector arcs (starting North = -pi/2)
    final arcRect = Rect.fromCircle(
      center: center,
      radius: (outerRadius + innerRadius) * 0.5,
    );
    final bandWidth = outerRadius - innerRadius - 8;

    for (var i = 0; i < sectorCount; i++) {
      final startAngle = -math.pi / 2 + i * sweep + 0.035;
      final isVisited = visitedSectors.contains(i);
      final sectorPaint = Paint()
        ..color = isVisited
            ? StudioTheme.accentEmerald.withValues(alpha: 0.78)
            : StudioTheme.bgElevated.withValues(alpha: 0.9)
        ..style = PaintingStyle.stroke
        ..strokeWidth = bandWidth
        ..strokeCap = StrokeCap.butt;
      canvas.drawArc(arcRect, startAngle, sweep - 0.07, false, sectorPaint);
    }

    // Crosshair lines
    final axisPaint = Paint()
      ..color = StudioTheme.borderSubtle.withValues(alpha: 0.65)
      ..strokeWidth = 1.0;
    canvas.drawLine(
      Offset(center.dx - innerRadius + 6, center.dy),
      Offset(center.dx + innerRadius - 6, center.dy),
      axisPaint,
    );
    canvas.drawLine(
      Offset(center.dx, center.dy - innerRadius + 6),
      Offset(center.dx, center.dy + innerRadius - 6),
      axisPaint,
    );

    // Live camera heading wedge
    if (headingRad != null) {
      final headingAngle = -math.pi / 2 + headingRad!;
      final fovPaint = Paint()
        ..color = (blurOk ? StudioTheme.accentCyan : StudioTheme.accentAmber)
            .withValues(alpha: 0.30)
        ..style = PaintingStyle.fill;
      canvas.drawArc(
        Rect.fromCircle(center: center, radius: outerRadius - 2),
        headingAngle - 0.28,
        0.56,
        true,
        fovPaint,
      );

      final rayEnd = Offset(
        center.dx + math.cos(headingAngle) * (outerRadius + 4),
        center.dy + math.sin(headingAngle) * (outerRadius + 4),
      );
      final rayPaint = Paint()
        ..color = blurOk ? StudioTheme.accentCyan : StudioTheme.accentAmber
        ..strokeWidth = 2.0;
      canvas.drawLine(center, rayEnd, rayPaint);
    }

    // Center sensor dot
    final dotPaint = Paint()
      ..color = blurOk ? StudioTheme.accentCyan : StudioTheme.accentAmber;
    canvas.drawCircle(center, 5.0, dotPaint);
  }

  @override
  bool shouldRepaint(covariant CoverageRadarPainter oldDelegate) {
    return oldDelegate.visitedSectors.length != visitedSectors.length ||
        oldDelegate.headingRad != headingRad ||
        oldDelegate.blurOk != blurOk ||
        oldDelegate.nearestDistanceM != nearestDistanceM;
  }
}

/// Interactive wrapper rendering the 360-degree coverage radar with crisp
/// numeric coverage readout.
class CoverageRadarWidget extends StatelessWidget {
  const CoverageRadarWidget({
    super.key,
    required this.visitedSectors,
    this.sectorCount = 12,
    this.poseC2w4x4,
    this.nearestDistanceM = 0.0,
    this.blurOk = true,
    this.size = 190,
  });

  final Set<int> visitedSectors;
  final int sectorCount;
  final List<double>? poseC2w4x4;
  final double nearestDistanceM;
  final bool blurOk;
  final double size;

  double? _headingRadFromPose(List<double>? pose) {
    if (pose == null || pose.length != 16) return null;
    final forwardX = -pose[2];
    final forwardZ = -pose[10];
    return math.atan2(forwardX, -forwardZ);
  }

  @override
  Widget build(BuildContext context) {
    final pct = ((visitedSectors.length / sectorCount) * 100).round();
    return SizedBox(
      width: size,
      height: size,
      child: Stack(
        alignment: Alignment.center,
        children: [
          CustomPaint(
            size: Size(size, size),
            painter: CoverageRadarPainter(
              visitedSectors: Set<int>.unmodifiable(visitedSectors),
              sectorCount: sectorCount,
              headingRad: _headingRadFromPose(poseC2w4x4),
              nearestDistanceM: nearestDistanceM,
              blurOk: blurOk,
            ),
          ),
          Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                '$pct%',
                style: const TextStyle(
                  color: StudioTheme.textPrimary,
                  fontSize: 22,
                  fontWeight: FontWeight.w700,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
              Text(
                '${visitedSectors.length}/$sectorCount sectors',
                style: const TextStyle(
                  color: StudioTheme.textSecondary,
                  fontSize: 10,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
