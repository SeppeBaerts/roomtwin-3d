import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../state/capture_controller.dart';
import '../theme/studio_theme.dart';
import 'room_twin_screen.dart';

class ReconstructionScreen extends StatefulWidget {
  const ReconstructionScreen({super.key, required this.controller});

  final CaptureController controller;

  @override
  State<ReconstructionScreen> createState() => _ReconstructionScreenState();
}

class _ReconstructionScreenState extends State<ReconstructionScreen> {
  bool _navigatedToResult = false;

  @override
  void initState() {
    super.initState();
    widget.controller.addListener(_onControllerUpdated);
    WidgetsBinding.instance.addPostFrameCallback((_) => _checkCompletion());
  }

  @override
  void dispose() {
    widget.controller.removeListener(_onControllerUpdated);
    super.dispose();
  }

  void _onControllerUpdated() {
    _checkCompletion();
  }

  void _checkCompletion() {
    if (!mounted || _navigatedToResult) return;
    final session = widget.controller.activeSession;
    if (session != null &&
        session.status == SessionStatus.completed &&
        session.measurements != null) {
      _navigatedToResult = true;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute<void>(
          builder: (_) => RoomTwinScreen(controller: widget.controller),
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
        final isFailed = session?.status == SessionStatus.failed;
        final pct = ((session?.progressPct ?? 0.0).clamp(0.0, 100.0)) / 100.0;
        final activeStage = session?.currentStage ?? PipelineStage.queued;
        final stages = PipelineStage.activeStages;
        final activeIndex = stages.indexOf(activeStage);

        return Scaffold(
          appBar: AppBar(
            title: const Text('Reconstructing Room'),
          ),
          body: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        session?.name ?? 'RoomTwin Reconstruction',
                        style: const TextStyle(
                          color: StudioTheme.textPrimary,
                          fontSize: 16,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        isFailed
                            ? 'Pipeline failed'
                            : '${activeStage.displayLabel} (${(pct * 100).round()}%)',
                        style: TextStyle(
                          color: isFailed
                              ? StudioTheme.accentRed
                              : StudioTheme.accentCyan,
                          fontSize: 13,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                      const SizedBox(height: 12),
                      ClipRRect(
                        borderRadius: BorderRadius.circular(6),
                        child: LinearProgressIndicator(
                          value: isFailed ? 1.0 : pct,
                          minHeight: 8,
                          backgroundColor: StudioTheme.bgElevated,
                          valueColor: AlwaysStoppedAnimation<Color>(
                            isFailed ? StudioTheme.accentRed : StudioTheme.accentCyan,
                          ),
                        ),
                      ),
                      if (session != null) ...[
                        const SizedBox(height: 10),
                        Text(
                          'Session ${session.sessionId}  |  ${session.sensorMode.displayLabel}  |  ${session.frameCount} frames',
                          style: const TextStyle(
                            color: StudioTheme.textMuted,
                            fontSize: 11.5,
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 16),
              const Text(
                'Pipeline Stage Telemetry',
                style: TextStyle(
                  color: StudioTheme.textPrimary,
                  fontSize: 14,
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: 10),
              Card(
                child: Column(
                  children: [
                    for (var i = 0; i < stages.length; i++) ...[
                      _buildStageRow(
                        stage: stages[i],
                        isDone: session?.status == SessionStatus.completed ||
                            (activeIndex >= 0 && i < activeIndex),
                        isActive: !isFailed && i == activeIndex,
                        timingMs: session?.stageTimingsMs[stages[i].wireValue],
                      ),
                      if (i < stages.length - 1) const Divider(),
                    ],
                  ],
                ),
              ),
              if (ctrl.sessionError != null || isFailed) ...[
                const SizedBox(height: 16),
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: StudioTheme.accentRedMuted,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: StudioTheme.accentRed.withValues(alpha: 0.45),
                    ),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Reconstruction Error',
                        style: TextStyle(
                          color: StudioTheme.accentRed,
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        session?.error?.message ?? ctrl.sessionError ?? 'Unknown error.',
                        style: const TextStyle(
                          color: StudioTheme.textPrimary,
                          fontSize: 12.5,
                        ),
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          if (session != null)
                            OutlinedButton(
                              onPressed: () => ctrl.pollSessionOnce(session.sessionId),
                              child: const Text('Retry Status Check'),
                            ),
                          const SizedBox(width: 10),
                          TextButton(
                            onPressed: () => Navigator.of(context).pop(),
                            child: const Text('Back to Home'),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ],
            ],
          ),
        );
      },
    );
  }

  Widget _buildStageRow({
    required PipelineStage stage,
    required bool isDone,
    required bool isActive,
    double? timingMs,
  }) {
    final color = isDone
        ? StudioTheme.accentEmerald
        : (isActive ? StudioTheme.accentCyan : StudioTheme.textMuted);

    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      child: Row(
        children: [
          Icon(
            isDone
                ? Icons.check_circle
                : (isActive ? Icons.radio_button_checked : Icons.circle_outlined),
            color: color,
            size: 18,
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              stage.displayLabel,
              style: TextStyle(
                color: isDone || isActive
                    ? StudioTheme.textPrimary
                    : StudioTheme.textSecondary,
                fontSize: 13,
                fontWeight: isActive ? FontWeight.w600 : FontWeight.w400,
              ),
            ),
          ),
          Text(
            timingMs != null
                ? '${(timingMs / 1000).toStringAsFixed(2)} s'
                : (isActive ? 'Running' : (isDone ? 'Done' : 'Pending')),
            style: TextStyle(
              color: color,
              fontSize: 11.5,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}
