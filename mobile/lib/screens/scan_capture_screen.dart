import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../state/capture_controller.dart';
import '../theme/studio_theme.dart';
import '../widgets/coverage_radar_painter.dart';
import 'reconstruction_screen.dart';

class ScanCaptureScreen extends StatefulWidget {
  const ScanCaptureScreen({super.key, required this.controller});

  final CaptureController controller;

  @override
  State<ScanCaptureScreen> createState() => _ScanCaptureScreenState();
}

class _ScanCaptureScreenState extends State<ScanCaptureScreen> {
  final TextEditingController _scaleRefController = TextEditingController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && !widget.controller.isScanning) {
        widget.controller.startScanSession();
      }
    });
  }

  @override
  void dispose() {
    _scaleRefController.dispose();
    widget.controller.stopScanSession();
    super.dispose();
  }

  Future<void> _showScaleReferenceDialog() async {
    final existing = widget.controller.scaleReferenceM;
    _scaleRefController.text = existing != null ? existing.toStringAsFixed(2) : '2.70';
    String selectedType = widget.controller.scaleReferenceType;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          backgroundColor: StudioTheme.bgSurface,
          title: const Text('RGB Reference Scale'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text(
                'Provide one known physical dimension in meters to lock metric scale for multi-view RGB reconstruction.',
                style: TextStyle(color: StudioTheme.textSecondary, fontSize: 12.5),
              ),
              const SizedBox(height: 12),
              DropdownButtonFormField<String>(
                initialValue: selectedType,
                decoration: const InputDecoration(labelText: 'Reference Type'),
                items: const [
                  DropdownMenuItem(value: 'ceiling_height', child: Text('Ceiling Height')),
                  DropdownMenuItem(value: 'wall_length', child: Text('Wall Length')),
                  DropdownMenuItem(value: 'door_height', child: Text('Door Height')),
                  DropdownMenuItem(value: 'custom_segment', child: Text('Custom Segment')),
                ],
                onChanged: (v) {
                  if (v != null) setDialogState(() => selectedType = v);
                },
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _scaleRefController,
                keyboardType: const TextInputType.numberWithOptions(decimal: true),
                decoration: const InputDecoration(
                  labelText: 'Known Distance (meters)',
                  hintText: '2.70',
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
              child: const Text('Apply Scale'),
            ),
          ],
        ),
      ),
    );

    if (confirmed == true) {
      final parsed = double.tryParse(_scaleRefController.text.trim());
      if (parsed != null && parsed >= 0.1 && parsed <= 50.0) {
        widget.controller.setScaleReference(
          meters: parsed,
          referenceType: selectedType,
        );
      }
    }
  }

  Future<void> _handleUploadAndReconstruct() async {
    final result = await widget.controller.uploadAndReconstruct(
      sessionName: 'RoomTwin Mobile Scan',
    );
    if (!mounted) return;
    if (result != null) {
      await Navigator.of(context).pushReplacement(
        MaterialPageRoute<void>(
          builder: (_) => ReconstructionScreen(controller: widget.controller),
        ),
      );
    } else if (widget.controller.sessionError != null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(widget.controller.sessionError!)),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: widget.controller,
      builder: (context, _) {
        final ctrl = widget.controller;
        final blurOk = ctrl.latestBlurScore >= ctrl.minBlurScore || ctrl.latestBlurScore == 0;
        final isRgbOnly = ctrl.activeMode == SensorMode.rgbOnly;

        return Scaffold(
          appBar: AppBar(
            title: const Text('Guided Room Scan'),
            actions: [
              Padding(
                padding: const EdgeInsets.only(right: 12),
                child: Center(
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                    decoration: BoxDecoration(
                      color: (isRgbOnly
                              ? StudioTheme.accentAmber
                              : StudioTheme.accentEmerald)
                          .withValues(alpha: 0.16),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Text(
                      ctrl.activeMode.displayLabel,
                      style: TextStyle(
                        color: isRgbOnly
                            ? StudioTheme.accentAmber
                            : StudioTheme.accentEmerald,
                        fontSize: 11,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
          body: Column(
            children: [
              _buildTelemetryBar(ctrl, blurOk),
              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
                  child: Column(
                    children: [
                      CoverageRadarWidget(
                        visitedSectors: ctrl.visitedSectors,
                        poseC2w4x4: ctrl.latestPose,
                        nearestDistanceM: ctrl.nearestSurfaceDistanceM,
                        blurOk: blurOk,
                        size: 204,
                      ),
                      const SizedBox(height: 14),
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                        decoration: BoxDecoration(
                          color: StudioTheme.bgSurface,
                          borderRadius: BorderRadius.circular(10),
                          border: Border.all(color: StudioTheme.borderSubtle),
                        ),
                        child: Text(
                          ctrl.guidanceMessage,
                          textAlign: TextAlign.center,
                          style: const TextStyle(
                            color: StudioTheme.textPrimary,
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                      if (isRgbOnly) ...[
                        const SizedBox(height: 10),
                        OutlinedButton(
                          onPressed: _showScaleReferenceDialog,
                          child: Text(
                            ctrl.scaleReferenceM == null
                                ? 'Set Reference Scale (Recommended for RGB)'
                                : 'Reference Scale: ${ctrl.scaleReferenceM!.toStringAsFixed(2)} m',
                          ),
                        ),
                      ],
                      const SizedBox(height: 16),
                      _buildCaptureControls(ctrl),
                    ],
                  ),
                ),
              ),
              _buildKeyframeFilmstrip(ctrl),
              _buildBottomUploadBar(ctrl),
            ],
          ),
        );
      },
    );
  }

  Widget _buildTelemetryBar(CaptureController ctrl, bool blurOk) {
    final trackColor = switch (ctrl.trackingQuality) {
      TrackingQuality.normal => StudioTheme.accentEmerald,
      TrackingQuality.limited => StudioTheme.accentAmber,
      TrackingQuality.unavailable => StudioTheme.accentRed,
    };

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
      decoration: const BoxDecoration(
        color: StudioTheme.bgSurface,
        border: Border(bottom: BorderSide(color: StudioTheme.borderSubtle)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          _TelemetryChip(label: 'TRACKING', value: ctrl.trackingQuality.wireValue.toUpperCase(), color: trackColor),
          _TelemetryChip(
            label: 'SHARPNESS',
            value: ctrl.latestBlurScore.toStringAsFixed(0),
            color: blurOk ? StudioTheme.accentEmerald : StudioTheme.accentAmber,
          ),
          _TelemetryChip(
            label: 'RANGE',
            value: ctrl.nearestSurfaceDistanceM > 0
                ? '${ctrl.nearestSurfaceDistanceM.toStringAsFixed(2)} m'
                : '--',
            color: StudioTheme.accentCyan,
          ),
          _TelemetryChip(
            label: 'FRAMES',
            value: '${ctrl.keyframes.length}/60',
            color: StudioTheme.textPrimary,
          ),
        ],
      ),
    );
  }

  Widget _buildCaptureControls(CaptureController ctrl) {
    return Row(
      children: [
        Expanded(
          child: OutlinedButton(
            onPressed: () => ctrl.setAutoCaptureEnabled(!ctrl.autoCaptureEnabled),
            child: Text(ctrl.autoCaptureEnabled ? 'Auto-Capture: ON' : 'Auto-Capture: OFF'),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: ElevatedButton(
            onPressed: ctrl.captureKeyframe,
            child: const Text('Capture Keyframe'),
          ),
        ),
      ],
    );
  }

  Widget _buildKeyframeFilmstrip(CaptureController ctrl) {
    return Container(
      height: 88,
      decoration: const BoxDecoration(
        color: StudioTheme.bgSurface,
        border: Border(top: BorderSide(color: StudioTheme.borderSubtle)),
      ),
      child: ctrl.keyframes.isEmpty
          ? const Center(
              child: Text(
                'Capture at least 3 overlapping keyframes to reconstruct',
                style: TextStyle(color: StudioTheme.textMuted, fontSize: 12),
              ),
            )
          : ListView.separated(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              itemCount: ctrl.keyframes.length,
              separatorBuilder: (_, __) => const SizedBox(width: 8),
              itemBuilder: (context, index) {
                final kf = ctrl.keyframes[index];
                return Container(
                  width: 96,
                  padding: const EdgeInsets.all(6),
                  decoration: BoxDecoration(
                    color: StudioTheme.bgElevated,
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: StudioTheme.borderStrong),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              kf.frameId.replaceFirst('frame_', 'F'),
                              style: const TextStyle(
                                color: StudioTheme.textPrimary,
                                fontSize: 11,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                          InkWell(
                            onTap: () => ctrl.deleteKeyframe(index),
                            child: const Icon(
                              Icons.close,
                              size: 14,
                              color: StudioTheme.textSecondary,
                              semanticLabel: 'Delete keyframe',
                            ),
                          ),
                        ],
                      ),
                      const Spacer(),
                      Text(
                        kf.hasDepth ? 'RGB-D' : 'RGB',
                        style: TextStyle(
                          color: kf.hasDepth
                              ? StudioTheme.accentEmerald
                              : StudioTheme.accentAmber,
                          fontSize: 10,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      Text(
                        'Blur ${kf.blurScore.round()}',
                        style: const TextStyle(
                          color: StudioTheme.textMuted,
                          fontSize: 9.5,
                        ),
                      ),
                    ],
                  ),
                );
              },
            ),
    );
  }

  Widget _buildBottomUploadBar(CaptureController ctrl) {
    return SafeArea(
      top: false,
      child: Container(
        padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
        color: StudioTheme.bgCanvas,
        child: SizedBox(
          width: double.infinity,
          child: ElevatedButton(
            onPressed: ctrl.canReconstruct ? _handleUploadAndReconstruct : null,
            child: Text(
              ctrl.isUploading
                  ? 'Uploading ${(ctrl.uploadProgress * 100).round()}%'
                  : 'Upload & Reconstruct (${ctrl.keyframes.length} frames)',
            ),
          ),
        ),
      ),
    );
  }
}

class _TelemetryChip extends StatelessWidget {
  const _TelemetryChip({
    required this.label,
    required this.value,
    required this.color,
  });

  final String label;
  final String value;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: const TextStyle(
            color: StudioTheme.textMuted,
            fontSize: 9.5,
            fontWeight: FontWeight.w600,
            letterSpacing: 0.4,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          value,
          style: TextStyle(
            color: color,
            fontSize: 12.5,
            fontWeight: FontWeight.w700,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }
}
