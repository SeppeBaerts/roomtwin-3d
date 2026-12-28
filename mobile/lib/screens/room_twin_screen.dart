import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../state/capture_controller.dart';
import '../theme/studio_theme.dart';
import '../widgets/blueprint_canvas.dart';

class RoomTwinScreen extends StatefulWidget {
  const RoomTwinScreen({super.key, required this.controller});

  final CaptureController controller;

  @override
  State<RoomTwinScreen> createState() => _RoomTwinScreenState();
}

class _RoomTwinScreenState extends State<RoomTwinScreen> {
  Future<void> _showScaleCalibrationDialog(RoomMeasurements measurements) async {
    final textController = TextEditingController(
      text: measurements.walls.isNotEmpty
          ? measurements.walls.first.lengthM.toStringAsFixed(2)
          : '4.00',
    );
    String? selectedWallId =
        measurements.walls.isNotEmpty ? measurements.walls.first.wallId : null;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          backgroundColor: StudioTheme.bgSurface,
          title: const Text('Calibrate Room Scale'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text(
                'Select a reference wall and enter its true physical length in meters. All exported 3D artifacts will be rescaled.',
                style: TextStyle(color: StudioTheme.textSecondary, fontSize: 12.5),
              ),
              const SizedBox(height: 12),
              if (measurements.walls.isNotEmpty)
                DropdownButtonFormField<String>(
                  initialValue: selectedWallId,
                  decoration: const InputDecoration(labelText: 'Reference Wall'),
                  items: measurements.walls
                      .map(
                        (w) => DropdownMenuItem(
                          value: w.wallId,
                          child: Text(
                            '${w.label ?? w.wallId} (${w.lengthM.toStringAsFixed(2)} m)',
                          ),
                        ),
                      )
                      .toList(growable: false),
                  onChanged: (v) => setDialogState(() => selectedWallId = v),
                ),
              const SizedBox(height: 10),
              TextField(
                controller: textController,
                keyboardType: const TextInputType.numberWithOptions(decimal: true),
                decoration: const InputDecoration(
                  labelText: 'Known Length (meters)',
                  hintText: '5.40',
                ),
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('Cancel'),
            ),
            ElevatedButton(
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('Apply Calibration'),
            ),
          ],
        ),
      ),
    );
    final rawValue = textController.text.trim();
    textController.dispose();

    if (confirmed == true && selectedWallId != null) {
      final parsed = double.tryParse(rawValue);
      if (parsed == null || parsed < 0.1 || parsed > 50.0) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Enter a valid distance between 0.10 and 50.0 m.')),
        );
        return;
      }
      final updated = await widget.controller.calibrateScale(
        knownDistanceM: parsed,
        wallId: selectedWallId,
      );
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            updated != null
                ? 'Room rescaled to match ${parsed.toStringAsFixed(2)} m reference.'
                : (widget.controller.sessionError ?? 'Scale calibration failed.'),
          ),
        ),
      );
    }
  }

  Future<void> _handleBlueprintMeasure(
    List<double> pointA,
    List<double> pointB,
  ) async {
    final ann = await widget.controller.addMeasurement(
      pointA: pointA,
      pointB: pointB,
      label: 'Blueprint Span',
    );
    if (!mounted) return;
    if (ann != null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Saved measurement: ${UnitFormatter.formatLength(ann.distanceM, widget.controller.unitSystem)}',
          ),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: widget.controller,
      builder: (context, _) {
        final ctrl = widget.controller;
        final session = ctrl.activeSession;
        final measurements = session?.measurements;

        return DefaultTabController(
          length: 3,
          child: Scaffold(
            appBar: AppBar(
              title: Text(session?.name ?? 'Room Twin'),
              actions: [
                TextButton(
                  onPressed: () => ctrl.setUnitSystem(
                    ctrl.unitSystem == UnitSystem.metric
                        ? UnitSystem.imperial
                        : UnitSystem.metric,
                  ),
                  child: Text(ctrl.unitSystem.shortLabel),
                ),
              ],
              bottom: const TabBar(
                indicatorColor: StudioTheme.accentCyan,
                labelColor: StudioTheme.accentCyan,
                unselectedLabelColor: StudioTheme.textSecondary,
                tabs: [
                  Tab(text: '2D Blueprint'),
                  Tab(text: 'Measurements'),
                  Tab(text: '3D & AR'),
                ],
              ),
            ),
            body: measurements == null
                ? const Center(
                    child: Text(
                      'Measurements are not yet available for this session.',
                      style: TextStyle(color: StudioTheme.textSecondary),
                    ),
                  )
                : TabBarView(
                    children: [
                      BlueprintCanvasWidget(
                        measurements: measurements,
                        unitSystem: ctrl.unitSystem,
                        onMeasureSegment: _handleBlueprintMeasure,
                      ),
                      _buildMeasurementsTab(measurements, ctrl.unitSystem, session!),
                      _buildThreeDAndArTab(session, measurements, ctrl),
                    ],
                  ),
          ),
        );
      },
    );
  }

  Widget _buildMeasurementsTab(
    RoomMeasurements measurements,
    UnitSystem units,
    ReconstructionResult session,
  ) {
    final s = measurements.summary;
    final acc = measurements.accuracyEstimate;

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Wrap(
          spacing: 10,
          runSpacing: 10,
          children: [
            _MetricCard(
              label: 'FLOOR AREA',
              value: UnitFormatter.formatArea(s.floorAreaM2, units),
            ),
            _MetricCard(
              label: 'CEILING HEIGHT',
              value: UnitFormatter.formatLength(s.ceilingHeightM, units),
            ),
            _MetricCard(
              label: 'VOLUME',
              value: UnitFormatter.formatVolume(s.volumeM3, units),
            ),
            _MetricCard(
              label: 'PERIMETER',
              value: UnitFormatter.formatLength(s.perimeterM, units),
            ),
          ],
        ),
        const SizedBox(height: 14),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(14),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        measurements.scaleCalibrated
                            ? 'Metric Scale Calibrated'
                            : 'Uncalibrated Relative Scale',
                        style: TextStyle(
                          color: measurements.scaleCalibrated
                              ? StudioTheme.accentEmerald
                              : StudioTheme.accentAmber,
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        'Accuracy: ${UnitFormatter.formatErrorBound(acc.wallErrorBoundCm, units)} wall  |  ${acc.areaErrorBoundPct.toStringAsFixed(1)}% area',
                        style: const TextStyle(
                          color: StudioTheme.textSecondary,
                          fontSize: 12,
                        ),
                      ),
                    ],
                  ),
                ),
                OutlinedButton(
                  onPressed: () => _showScaleCalibrationDialog(measurements),
                  child: const Text('Calibrate Scale'),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 18),
        _buildSubHeading('Walls (${measurements.walls.length})'),
        const SizedBox(height: 8),
        Card(
          child: Column(
            children: [
              for (var i = 0; i < measurements.walls.length; i++) ...[
                _buildDetailRow(
                  title: measurements.walls[i].label ?? measurements.walls[i].wallId,
                  subtitle:
                      'Area ${UnitFormatter.formatArea(measurements.walls[i].areaM2, units)}',
                  trailing: UnitFormatter.formatLength(measurements.walls[i].lengthM, units),
                ),
                if (i < measurements.walls.length - 1) const Divider(),
              ],
            ],
          ),
        ),
        if (measurements.openings.isNotEmpty) ...[
          const SizedBox(height: 18),
          _buildSubHeading('Openings (${measurements.openings.length})'),
          const SizedBox(height: 8),
          Card(
            child: Column(
              children: [
                for (var i = 0; i < measurements.openings.length; i++) ...[
                  _buildDetailRow(
                    title: measurements.openings[i].openingId,
                    subtitle:
                        '${measurements.openings[i].openingType.toUpperCase()} on ${measurements.openings[i].wallId}',
                    trailing:
                        '${UnitFormatter.formatLength(measurements.openings[i].widthM, units)} x ${UnitFormatter.formatLength(measurements.openings[i].heightM, units)}',
                  ),
                  if (i < measurements.openings.length - 1) const Divider(),
                ],
              ],
            ),
          ),
        ],
        if (measurements.furniture.isNotEmpty) ...[
          const SizedBox(height: 18),
          _buildSubHeading('Furniture (${measurements.furniture.length})'),
          const SizedBox(height: 8),
          Card(
            child: Column(
              children: [
                for (var i = 0; i < measurements.furniture.length; i++) ...[
                  _buildDetailRow(
                    title: measurements.furniture[i].label,
                    subtitle:
                        '${measurements.furniture[i].category}  |  ${(measurements.furniture[i].confidence * 100).round()}% confidence',
                    trailing:
                        '${UnitFormatter.formatLengthCompact(measurements.furniture[i].dimensionsXyz[0], units)} x ${UnitFormatter.formatLengthCompact(measurements.furniture[i].dimensionsXyz[2], units)}',
                  ),
                  if (i < measurements.furniture.length - 1) const Divider(),
                ],
              ],
            ),
          ),
        ],
        if (session.warnings.isNotEmpty) ...[
          const SizedBox(height: 18),
          _buildSubHeading('Pipeline Warnings'),
          const SizedBox(height: 8),
          ...session.warnings.map(
            (w) => Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: Text(
                w,
                style: const TextStyle(color: StudioTheme.accentAmber, fontSize: 12),
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildThreeDAndArTab(
    ReconstructionResult session,
    RoomMeasurements measurements,
    CaptureController ctrl,
  ) {
    final artifacts = session.artifacts;
    final webStudioUrl =
        '${ctrl.serverBaseUrl.replaceFirst(':8000', ':5173')}?session=${session.sessionId}';

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Native Augmented Reality',
                  style: TextStyle(
                    color: StudioTheme.textPrimary,
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 6),
                const Text(
                  'Place this reconstructed room twin at true 1:1 metric scale using ARKit Quick Look (iOS USDZ) or Google ARCore Scene Viewer (Android GLB).',
                  style: TextStyle(
                    color: StudioTheme.textSecondary,
                    fontSize: 12.5,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 14),
                SizedBox(
                  width: double.infinity,
                  child: ElevatedButton(
                    onPressed: artifacts?.usdzUrl == null
                        ? null
                        : () async {
                            final ok = await ctrl.launchNativeArQuickLook();
                            if (!mounted) return;
                            ScaffoldMessenger.of(context).showSnackBar(
                              SnackBar(
                                content: Text(
                                  ok
                                      ? 'Launched iOS AR Quick Look viewer.'
                                      : 'Unable to open USDZ in AR Quick Look.',
                                ),
                              ),
                            );
                          },
                    child: const Text('Open in iOS AR Quick Look (USDZ)'),
                  ),
                ),
                const SizedBox(height: 10),
                SizedBox(
                  width: double.infinity,
                  child: OutlinedButton(
                    onPressed: artifacts?.glbUrl == null
                        ? null
                        : () async {
                            final ok = await ctrl.launchAndroidSceneViewer();
                            if (!mounted) return;
                            ScaffoldMessenger.of(context).showSnackBar(
                              SnackBar(
                                content: Text(
                                  ok
                                      ? 'Launched Android Scene Viewer.'
                                      : 'Unable to open GLB in Scene Viewer.',
                                ),
                              ),
                            );
                          },
                    child: const Text('Open in Android Scene Viewer (GLB)'),
                  ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 14),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  '3D WebGL Walkthrough Studio',
                  style: TextStyle(
                    color: StudioTheme.textPrimary,
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  'Inspect textured PBR walls, Dollhouse cutaway, Photo-to-3D frustums, and 3D laser tape measure.\n$webStudioUrl',
                  style: const TextStyle(
                    color: StudioTheme.textSecondary,
                    fontSize: 12,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  child: OutlinedButton(
                    onPressed: () => ctrl.openWebWalkthroughStudio(webStudioUrl),
                    child: const Text('Open 3D Walkthrough Studio'),
                  ),
                ),
              ],
            ),
          ),
        ),
        if (artifacts != null) ...[
          const SizedBox(height: 18),
          _buildSubHeading('Generated Artifacts'),
          const SizedBox(height: 8),
          Card(
            child: Column(
              children: [
                _buildDetailRow(title: 'GLB PBR Mesh', subtitle: artifacts.glbUrl, trailing: 'glTF 2.0'),
                const Divider(),
                _buildDetailRow(title: 'USDZ AR Package', subtitle: artifacts.usdzUrl, trailing: 'Quick Look'),
                const Divider(),
                _buildDetailRow(title: 'Dense Point Cloud', subtitle: artifacts.plyUrl, trailing: 'PLY'),
                const Divider(),
                _buildDetailRow(title: '2D Blueprint', subtitle: artifacts.floorplanSvgUrl, trailing: 'SVG'),
                const Divider(),
                _buildDetailRow(title: 'Metric JSON', subtitle: artifacts.measurementsJsonUrl, trailing: 'JSON'),
              ],
            ),
          ),
        ],
        if (session.qualityMetrics != null) ...[
          const SizedBox(height: 18),
          _buildSubHeading('Reconstruction Quality'),
          const SizedBox(height: 8),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Text(
                'Vertices: ${session.qualityMetrics!.meshVertexCount ?? 0}  |  '
                'Triangles: ${session.qualityMetrics!.meshTriangleCount ?? 0}  |  '
                'Plane residual: ${(session.qualityMetrics!.meanPlaneResidualCm ?? 0).toStringAsFixed(2)} cm  |  '
                'Floor: ${UnitFormatter.formatArea(measurements.summary.floorAreaM2, ctrl.unitSystem)}',
                style: const TextStyle(
                  color: StudioTheme.textSecondary,
                  fontSize: 12,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildSubHeading(String text) {
    return Text(
      text,
      style: const TextStyle(
        color: StudioTheme.textPrimary,
        fontSize: 14,
        fontWeight: FontWeight.w600,
      ),
    );
  }

  Widget _buildDetailRow({
    required String title,
    required String subtitle,
    required String trailing,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: const TextStyle(
                    color: StudioTheme.textPrimary,
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  subtitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    color: StudioTheme.textMuted,
                    fontSize: 11,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Text(
            trailing,
            style: const TextStyle(
              color: StudioTheme.accentCyan,
              fontSize: 12,
              fontWeight: FontWeight.w600,
              fontFeatures: [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}

class _MetricCard extends StatelessWidget {
  const _MetricCard({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 164,
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                label,
                style: const TextStyle(
                  color: StudioTheme.textMuted,
                  fontSize: 10,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.5,
                ),
              ),
              const SizedBox(height: 6),
              Text(
                value,
                style: const TextStyle(
                  color: StudioTheme.textPrimary,
                  fontSize: 18,
                  fontWeight: FontWeight.w700,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
