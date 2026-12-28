import 'package:material_ui/material_ui.dart';

/// Dark architectural studio palette matching the RoomTwin 3D Web Studio.
abstract final class StudioTheme {
  static const Color bgCanvas = Color(0xFF0A0D12);
  static const Color bgSurface = Color(0xFF12161E);
  static const Color bgElevated = Color(0xFF181D27);
  static const Color borderSubtle = Color(0xFF232A36);
  static const Color borderStrong = Color(0xFF333D4E);

  static const Color textPrimary = Color(0xFFEBF0F5);
  static const Color textSecondary = Color(0xFF9AA5B4);
  static const Color textMuted = Color(0xFF647082);

  static const Color accentCyan = Color(0xFF22D3EE);
  static const Color accentCyanMuted = Color(0x2622D3EE);
  static const Color accentEmerald = Color(0xFF10B981);
  static const Color accentEmeraldMuted = Color(0x2610B981);
  static const Color accentAmber = Color(0xFFF59E0B);
  static const Color accentAmberMuted = Color(0x26F59E0B);
  static const Color accentRed = Color(0xFFEF4444);
  static const Color accentRedMuted = Color(0x26EF4444);

  static ThemeData buildDarkTheme() {
    final base = ThemeData.dark(useMaterial3: true);
    return base.copyWith(
      scaffoldBackgroundColor: bgCanvas,
      colorScheme: const ColorScheme.dark(
        primary: accentCyan,
        onPrimary: Color(0xFF06161A),
        secondary: accentEmerald,
        onSecondary: Color(0xFF041911),
        surface: bgSurface,
        onSurface: textPrimary,
        error: accentRed,
        onError: textPrimary,
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: bgCanvas,
        foregroundColor: textPrimary,
        elevation: 0,
        centerTitle: false,
        titleTextStyle: TextStyle(
          color: textPrimary,
          fontSize: 17,
          fontWeight: FontWeight.w600,
          letterSpacing: -0.2,
        ),
        surfaceTintColor: Colors.transparent,
      ),
      cardTheme: CardThemeData(
        color: bgSurface,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: const BorderSide(color: borderSubtle),
        ),
      ),
      dividerTheme: const DividerThemeData(
        color: borderSubtle,
        thickness: 1,
        space: 1,
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: accentCyan,
          foregroundColor: const Color(0xFF06161A),
          disabledBackgroundColor: bgElevated,
          disabledForegroundColor: textMuted,
          elevation: 0,
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
          textStyle: const TextStyle(
            fontSize: 14,
            fontWeight: FontWeight.w600,
            letterSpacing: 0.1,
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: textPrimary,
          side: const BorderSide(color: borderStrong),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
          textStyle: const TextStyle(
            fontSize: 13,
            fontWeight: FontWeight.w500,
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: bgElevated,
        labelStyle: const TextStyle(color: textSecondary, fontSize: 13),
        hintStyle: const TextStyle(color: textMuted, fontSize: 13),
        contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: const BorderSide(color: borderSubtle),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: const BorderSide(color: accentCyan),
        ),
        errorBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: const BorderSide(color: accentRed),
        ),
      ),
      snackBarTheme: const SnackBarThemeData(
        backgroundColor: bgElevated,
        contentTextStyle: TextStyle(color: textPrimary, fontSize: 13),
        behavior: SnackBarBehavior.floating,
      ),
    );
  }
}
