import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../state/capture_controller.dart';
import '../theme/studio_theme.dart';
import 'reconstruction_screen.dart';
import 'room_twin_screen.dart';
import 'scan_capture_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key, required this.controller});

  final CaptureController controller;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  Future<void> _showServerConfigDialog() async {
    final textController = TextEditingController(text: widget.controller.serverBaseUrl);
    final updated = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        backgroundColor: StudioTheme.bgSurface,
        title: const Text('Backend Server URL'),
        content: TextField(
          controller: textController,
          decoration: const InputDecoration(
            labelText: 'FastAPI Base URL',
            hintText: 'http://127.0.0.1:8000',
          ),
          keyboardType: TextInputType.url,
          autocorrect: false,
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            onPressed: () => Navigator.of(context).pop(textController.text.trim()),
            child: const Text('Save & Connect'),
          ),
        ],
      ),
    );
    textController.dispose();
    if (updated != null && updated.isNotEmpty) {
      await widget.controller.updateServerUrl(updated);
    }
  }

  Future<void> _openGuidedScan() async {
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => ScanCaptureScreen(controller: widget.controller),
      ),
    );
  }

  Future<void> _runBenchmarkDataset(BenchmarkDatasetInfo dataset) async {
    final result = await widget.controller.reconstructBenchmarkDataset(
      datasetId: dataset.datasetId,
      name: dataset.name,
      mode: widget.controller.capabilities?.recommendedMode == SensorMode.rgbOnly
          ? SensorMode.rgbOnly
          : SensorMode.lidarRgbd,
    );
    if (!mounted) return;
    if (result != null) {
      await Navigator.of(context).push(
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

  Future<void> _openSession(SessionSummaryItem summary) async {
    final result = await widget.controller.openExistingSession(summary.sessionId);
    if (!mounted || result == null) return;
    if (result.status == SessionStatus.completed && result.measurements != null) {
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => RoomTwinScreen(controller: widget.controller),
        ),
      );
    } else {
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => ReconstructionScreen(controller: widget.controller),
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
        final caps = ctrl.capabilities;

        return Scaffold(
          appBar: AppBar(
            title: const Text('RoomTwin 3D'),
            actions: [
              TextButton(
                onPressed: () => ctrl.setUnitSystem(
                  ctrl.unitSystem == UnitSystem.metric
                      ? UnitSystem.imperial
                      : UnitSystem.metric,
                ),
                child: Text(ctrl.unitSystem.shortLabel),
              ),
              IconButton(
                icon: const Icon(Icons.dns_outlined, size: 20),
                tooltip: 'Configure Backend Server',
                onPressed: _showServerConfigDialog,
              ),
              IconButton(
                icon: const Icon(Icons.refresh, size: 20),
                tooltip: 'Refresh Status',
                onPressed: ctrl.refreshBackendData,
              ),
            ],
          ),
          body: RefreshIndicator(
            onRefresh: ctrl.refreshBackendData,
            color: StudioTheme.accentCyan,
            child: ListView(
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 28),
              children: [
                _buildHardwareStatusCard(caps, ctrl),
                const SizedBox(height: 16),
                ElevatedButton(
                  onPressed: _openGuidedScan,
                  child: const Text('Start Guided Room Scan'),
                ),
                if (ctrl.homeError != null) ...[
                  const SizedBox(height: 12),
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: StudioTheme.accentAmberMuted,
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(
                        color: StudioTheme.accentAmber.withValues(alpha: 0.45),
                      ),
                    ),
                    child: Text(
                      ctrl.homeError!,
                      style: const TextStyle(
                        color: StudioTheme.accentAmber,
                        fontSize: 12,
                      ),
                    ),
                  ),
                ],
                const SizedBox(height: 24),
                _buildSectionHeader('Try Benchmark Rooms', '${ctrl.datasets.length} available'),
                const SizedBox(height: 10),
                if (ctrl.isLoadingHome && ctrl.datasets.isEmpty)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 20),
                    child: Center(child: CircularProgressIndicator()),
                  )
                else if (ctrl.datasets.isEmpty)
                  _buildEmptyCard('Connect to the RoomTwin backend to run benchmark rooms.')
                else
                  ...ctrl.datasets.map((ds) => _buildDatasetCard(ds, ctrl.unitSystem)),
                const SizedBox(height: 24),
                _buildSectionHeader(
                  'Recent Sessions',
                  '${ctrl.recentSessions.length} sessions',
                ),
                const SizedBox(height: 10),
                if (ctrl.recentSessions.isEmpty)
                  _buildEmptyCard('No reconstruction sessions yet.')
                else
                  ...ctrl.recentSessions.map(_buildSessionRow),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildHardwareStatusCard(DeviceCapabilities? caps, CaptureController ctrl) {
    final badgeLabel = caps?.hardwareBadgeLabel ?? 'Detecting Sensor';
    final hasDepth = caps?.supportsLidar == true || caps?.supportsDepthApi == true;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    caps?.deviceModel ?? 'Initializing Capture Hardware',
                    style: const TextStyle(
                      color: StudioTheme.textPrimary,
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                _StatusBadge(
                  label: badgeLabel,
                  color: hasDepth ? StudioTheme.accentEmerald : StudioTheme.accentAmber,
                ),
              ],
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: Text(
                    'Active Mode: ${ctrl.activeMode.displayLabel}',
                    style: const TextStyle(
                      color: StudioTheme.textSecondary,
                      fontSize: 12.5,
                    ),
                  ),
                ),
                _StatusBadge(
                  label: ctrl.backendOnline ? 'Backend Online' : 'Backend Offline',
                  color: ctrl.backendOnline
                      ? StudioTheme.accentEmerald
                      : StudioTheme.accentRed,
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              caps == null
                  ? 'Probing native ARKit LiDAR and ARCore Depth API capabilities.'
                  : (hasDepth
                      ? 'Metric depth active up to ${caps.maxDepthRangeM.toStringAsFixed(1)} m with 6DoF pose tracking.'
                      : 'Depth sensor unavailable. Multi-view RGB mode with scale calibration enabled.'),
              style: const TextStyle(
                color: StudioTheme.textMuted,
                fontSize: 12,
                height: 1.35,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              'Server: ${ctrl.serverBaseUrl}',
              style: const TextStyle(
                color: StudioTheme.textMuted,
                fontSize: 11.5,
                fontFeatures: [FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSectionHeader(String title, String meta) {
    return Row(
      children: [
        Expanded(
          child: Text(
            title,
            style: const TextStyle(
              color: StudioTheme.textPrimary,
              fontSize: 15,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        Text(
          meta,
          style: const TextStyle(
            color: StudioTheme.textMuted,
            fontSize: 12,
          ),
        ),
      ],
    );
  }

  Widget _buildDatasetCard(BenchmarkDatasetInfo ds, UnitSystem units) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      ds.name,
                      style: const TextStyle(
                        color: StudioTheme.textPrimary,
                        fontSize: 14,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  _StatusBadge(
                    label: ds.layoutType.replaceAll('_', ' ').toUpperCase(),
                    color: StudioTheme.accentCyan,
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                ds.description,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  color: StudioTheme.textSecondary,
                  fontSize: 12,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      '${UnitFormatter.formatArea(ds.floorAreaM2, units)}  |  ${ds.wallCount} walls  |  ${ds.frameCount} frames',
                      style: const TextStyle(
                        color: StudioTheme.textMuted,
                        fontSize: 11.5,
                        fontFeatures: [FontFeature.tabularFigures()],
                      ),
                    ),
                  ),
                  OutlinedButton(
                    onPressed: () => _runBenchmarkDataset(ds),
                    child: const Text('Reconstruct'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildSessionRow(SessionSummaryItem session) {
    final color = switch (session.status) {
      SessionStatus.completed => StudioTheme.accentEmerald,
      SessionStatus.failed => StudioTheme.accentRed,
      SessionStatus.processing || SessionStatus.queued => StudioTheme.accentCyan,
    };

    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Card(
        child: InkWell(
          borderRadius: BorderRadius.circular(12),
          onTap: () => _openSession(session),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        session.name,
                        style: const TextStyle(
                          color: StudioTheme.textPrimary,
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        '${session.sensorMode.displayLabel}  |  ${session.frameCount} frames  |  ${session.progressPct.round()}%',
                        style: const TextStyle(
                          color: StudioTheme.textMuted,
                          fontSize: 11.5,
                          fontFeatures: [FontFeature.tabularFigures()],
                        ),
                      ),
                    ],
                  ),
                ),
                _StatusBadge(
                  label: session.status.wireValue.toUpperCase(),
                  color: color,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildEmptyCard(String message) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Text(
          message,
          style: const TextStyle(color: StudioTheme.textMuted, fontSize: 12.5),
        ),
      ),
    );
  }
}

class _StatusBadge extends StatelessWidget {
  const _StatusBadge({required this.label, required this.color});

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: color.withValues(alpha: 0.4)),
      ),
      child: Text(
        label,
        style: TextStyle(
          color: color,
          fontSize: 10.5,
          fontWeight: FontWeight.w600,
          letterSpacing: 0.2,
        ),
      ),
    );
  }
}
