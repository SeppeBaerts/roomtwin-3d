import 'package:material_ui/material_ui.dart';

import 'screens/home_screen.dart';
import 'state/capture_controller.dart';
import 'theme/studio_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const RoomTwinApp());
}

class RoomTwinApp extends StatefulWidget {
  const RoomTwinApp({super.key, this.controller});

  final CaptureController? controller;

  @override
  State<RoomTwinApp> createState() => _RoomTwinAppState();
}

class _RoomTwinAppState extends State<RoomTwinApp> {
  late final CaptureController _controller;
  late final bool _ownsController;

  @override
  void initState() {
    super.initState();
    _ownsController = widget.controller == null;
    _controller = widget.controller ?? CaptureController();
    _controller.initialize();
  }

  @override
  void dispose() {
    if (_ownsController) {
      _controller.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'RoomTwin 3D',
      debugShowCheckedModeBanner: false,
      theme: StudioTheme.buildDarkTheme(),
      home: HomeScreen(controller: _controller),
    );
  }
}
