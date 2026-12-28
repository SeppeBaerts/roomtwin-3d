package com.roomtwin.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Native Android Flutter plugin bridging ARCore Depth API / ToF sensors,
 * CameraX multi-view RGB fallback, lossless 16-bit unsigned millimeter PNG
 * encoding, and Google ARCore Scene Viewer launch.
 *
 * Locked platform channels (contracts/CONTRACTS.md Section 4):
 * - MethodChannel: com.roomtwin.app/depth_scanner
 * - EventChannel:  com.roomtwin.app/depth_stream
 */
class DepthScannerPlugin :
    FlutterPlugin,
    ActivityAware,
    MethodChannel.MethodCallHandler,
    EventChannel.StreamHandler {

    companion object {
        private const val METHOD_CHANNEL = "com.roomtwin.app/depth_scanner"
        private const val EVENT_CHANNEL = "com.roomtwin.app/depth_stream"
        private const val YAW_SECTOR_COUNT = 12
        private const val BLUR_SHARPNESS_THRESHOLD = 65.0
        private const val POLL_INTERVAL_MS = 80L // ~12.5 Hz
        private const val SCENE_VIEWER_BASE = "https://arvr.google.com/scene-viewer/1.0"
        private val FRAME_ID_REGEX = Regex("^[a-zA-Z0-9_-]{1,64}$")
    }

    private lateinit var appContext: Context
    private lateinit var methodChannel: MethodChannel
    private lateinit var eventChannel: EventChannel

    private var activity: Activity? = null
    private var eventSink: EventChannel.EventSink? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private val workerExecutor = Executors.newSingleThreadExecutor()
    private val sessionLock = Any()

    // ARCore session state (guarded by sessionLock)
    private var arSession: Session? = null
    private val isArSessionRunning = AtomicBoolean(false)
    private var latestFrame: Frame? = null

    // CameraX fallback state
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageCapture: ImageCapture? = null
    private var isCameraXRunning = AtomicBoolean(false)

    // Active capture configuration and telemetry state
    private var activeMode: String = "rgb_only"
    private var captureDepth: Boolean = true
    private var captureConfidence: Boolean = true
    private var minTranslationM: Double = 0.25
    private var minRotationDeg: Double = 15.0
    private var outputDirectory: File? = null
    private var capturedFrameCount: Int = 0
    private var lastKeyframePoseColMajor: FloatArray? = null
    private var latestBlurScore: Double = 0.0
    private val visitedYawSectors = HashSet<Int>()

    private val telemetryRunnable = object : Runnable {
        override fun run() {
            if (!isArSessionRunning.get()) return
            workerExecutor.execute { pollArCoreFrame() }
            mainHandler.postDelayed(this, POLL_INTERVAL_MS)
        }
    }

    // MARK: - FlutterPlugin Lifecycle

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        appContext = binding.applicationContext
        methodChannel = MethodChannel(binding.binaryMessenger, METHOD_CHANNEL)
        methodChannel.setMethodCallHandler(this)
        eventChannel = EventChannel(binding.binaryMessenger, EVENT_CHANNEL)
        eventChannel.setStreamHandler(this)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        stopInternal()
        disposeInternal()
        methodChannel.setMethodCallHandler(null)
        eventChannel.setStreamHandler(null)
        workerExecutor.shutdown()
    }

    // MARK: - ActivityAware Lifecycle

    override fun onAttachedToActivity(binding: ActivityPluginBinding) {
        activity = binding.activity
    }

    override fun onDetachedFromActivityForConfigChanges() {
        activity = null
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) {
        activity = binding.activity
    }

    override fun onDetachedFromActivity() {
        activity = null
    }

    // MARK: - EventChannel.StreamHandler

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        eventSink = events
    }

    override fun onCancel(arguments: Any?) {
        eventSink = null
    }

    // MARK: - MethodChannel Dispatch

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "getCapabilities" -> result.success(buildCapabilitiesPayload())
            "startSession" -> handleStartSession(call, result)
            "captureKeyframe" -> handleCaptureKeyframe(call, result)
            "stopSession" -> handleStopSession(result)
            "disposeSession" -> handleDisposeSession(result)
            "exportMeshAnchors" -> result.success(
                mapOf(
                    "anchorCount" to 0,
                    "totalVertices" to 0,
                    "totalFaces" to 0,
                    "anchors" to emptyList<Map<String, Any>>()
                )
            )
            "openSceneViewer" -> handleOpenSceneViewer(call, result)
            "openExternalUrl" -> handleOpenExternalUrl(call, result)
            else -> result.notImplemented()
        }
    }

    // MARK: - Capabilities Detection

    private fun hasHardwareDepthCapability(): Boolean {
        return try {
            val manager = appContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            manager.cameraIdList.any { id ->
                val chars = manager.getCameraCharacteristics(id)
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                    ?: return@any false
                caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT)
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun checkArCoreDepthSupport(): Boolean {
        val availability = ArCoreApk.getInstance().checkAvailability(appContext)
        if (!availability.isSupported) return false
        var tempSession: Session? = null
        return try {
            tempSession = Session(appContext)
            tempSession.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
        } catch (_: Exception) {
            hasHardwareDepthCapability()
        } finally {
            try {
                tempSession?.close()
            } catch (_: Exception) {
                // Ignore close failure on probe session
            }
        }
    }

    private fun buildCapabilitiesPayload(): Map<String, Any> {
        val supportsDepthApi = checkArCoreDepthSupport()
        val recommendedMode = if (supportsDepthApi) "arcore_depth" else "rgb_only"
        val model = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
        return mapOf(
            "platform" to "android",
            "deviceModel" to model,
            "supportsLidar" to false,
            "supportsDepthApi" to supportsDepthApi,
            "supportsSceneMesh" to false,
            "maxDepthRangeM" to if (supportsDepthApi) 5.0 else 0.0,
            "recommendedMode" to recommendedMode
        )
    }

    // MARK: - Session Lifecycle

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            appContext,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun handleStartSession(call: MethodCall, result: MethodChannel.Result) {
        if (!hasCameraPermission()) {
            result.error(
                "PERMISSION_DENIED",
                "CAMERA permission must be granted before starting capture.",
                null
            )
            return
        }

        val requestedMode = call.argument<String>("mode")
            ?: if (checkArCoreDepthSupport()) "arcore_depth" else "rgb_only"
        captureDepth = call.argument<Boolean>("captureDepth") ?: true
        captureConfidence = call.argument<Boolean>("captureConfidence") ?: true
        minTranslationM = call.argument<Double>("minTranslationM") ?: 0.25
        minRotationDeg = call.argument<Double>("minRotationDeg") ?: 15.0

        val outDirArg = call.argument<String>("outputDirectory")
        val targetDir = if (!outDirArg.isNullOrBlank()) {
            File(outDirArg)
        } else {
            File(appContext.cacheDir, "roomtwin_${System.currentTimeMillis()}")
        }
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            result.error(
                "STORAGE_ERROR",
                "Unable to create capture output directory: ${targetDir.absolutePath}",
                null
            )
            return
        }

        outputDirectory = targetDir
        synchronized(sessionLock) {
            capturedFrameCount = 0
            lastKeyframePoseColMajor = null
            visitedYawSectors.clear()
            latestBlurScore = 0.0
        }

        val supportsArCoreDepth = checkArCoreDepthSupport()
        if (requestedMode == "arcore_depth" && supportsArCoreDepth) {
            try {
                startArCoreSession(enableDepth = captureDepth)
                activeMode = "arcore_depth"
            } catch (e: Exception) {
                emitSessionError("ARCORE_INIT_ERROR", e.message ?: "ARCore initialization failed.")
                activeMode = "rgb_only"
                startCameraXFallback()
            }
        } else {
            activeMode = "rgb_only"
            startCameraXFallback()
        }

        val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }.format(Date())

        result.success(
            mapOf(
                "started" to true,
                "activeMode" to activeMode,
                "sessionStartIso" to iso
            )
        )
    }

    private fun startArCoreSession(enableDepth: Boolean) {
        synchronized(sessionLock) {
            val session = arSession ?: Session(appContext)
            val config = Config(session).apply {
                planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                focusMode = Config.FocusMode.AUTO
                updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                depthMode = if (enableDepth && session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) {
                    Config.DepthMode.AUTOMATIC
                } else {
                    Config.DepthMode.DISABLED
                }
            }
            session.configure(config)
            session.resume()
            arSession = session
            isArSessionRunning.set(true)
            isCameraXRunning.set(false)
        }
        mainHandler.post(telemetryRunnable)
    }

    private fun startCameraXFallback() {
        val lifecycleOwner = activity as? LifecycleOwner
        if (lifecycleOwner == null) {
            emitSessionError(
                "NO_LIFECYCLE_OWNER",
                "Host activity is not a LifecycleOwner for CameraX RGB fallback."
            )
            return
        }

        val providerFuture = ProcessCameraProvider.getInstance(appContext)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(workerExecutor) { imageProxy ->
                    analyzeFallbackImageProxy(imageProxy)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    capture,
                    analysis
                )
                imageCapture = capture
                isCameraXRunning.set(true)
                isArSessionRunning.set(false)
            } catch (e: Exception) {
                emitSessionError("CAMERAX_ERROR", e.message ?: "Failed to start CameraX fallback.")
            }
        }, ContextCompat.getMainExecutor(appContext))
    }

    private fun handleStopSession(result: MethodChannel.Result) {
        stopInternal()
        val count = synchronized(sessionLock) { capturedFrameCount }
        result.success(
            mapOf(
                "stopped" to true,
                "capturedFrameCount" to count
            )
        )
    }

    private fun handleDisposeSession(result: MethodChannel.Result) {
        stopInternal()
        disposeInternal()
        result.success(mapOf("disposed" to true))
    }

    private fun stopInternal() {
        isArSessionRunning.set(false)
        isCameraXRunning.set(false)
        mainHandler.removeCallbacks(telemetryRunnable)
        synchronized(sessionLock) {
            try {
                arSession?.pause()
            } catch (_: Exception) {
                // Safe pause guard
            }
        }
        try {
            cameraProvider?.unbindAll()
        } catch (_: Exception) {
            // Safe unbind guard
        }
    }

    private fun disposeInternal() {
        synchronized(sessionLock) {
            try {
                arSession?.close()
            } catch (_: Exception) {
                // Safe close guard
            }
            arSession = null
            latestFrame = null
            visitedYawSectors.clear()
            lastKeyframePoseColMajor = null
        }
        cameraProvider = null
        imageCapture = null
    }

    // MARK: - ARCore Frame Polling

    private fun pollArCoreFrame() {
        if (!isArSessionRunning.get()) return
        try {
            val frame: Frame
            val estimatedFloorY: Double
            synchronized(sessionLock) {
                val session = arSession ?: return
                if (!isArSessionRunning.get()) return
                frame = session.update()
                latestFrame = frame
                estimatedFloorY = estimateFloorY(session)
            }

            val camera = frame.camera
            val trackingState = mapTrackingState(camera.trackingState)

            val colMajor = FloatArray(16)
            camera.displayOrientedPose.toMatrix(colMajor, 0)
            val rowMajor = colMajorToRowMajor(colMajor)

            var blurScore = synchronized(sessionLock) { latestBlurScore }
            var nearestDistanceM = 0.0

            try {
                frame.acquireCameraImage().use { rgbImage ->
                    blurScore = computeLaplacianVariance(rgbImage)
                    synchronized(sessionLock) { latestBlurScore = blurScore }
                }
            } catch (_: NotYetAvailableException) {
                // Camera image not yet ready on first frame
            }

            if (activeMode == "arcore_depth" && captureDepth && trackingState == "normal") {
                try {
                    frame.acquireDepthImage16Bits().use { depthImg ->
                        nearestDistanceM = estimateNearestDepthMeters(depthImg)
                    }
                } catch (_: NotYetAvailableException) {
                    // Depth map still warming up
                }
            }

            val sector = yawSector(colMajor)
            val hadNewSector: Boolean
            val coverageRatio: Double
            synchronized(sessionLock) {
                hadNewSector = visitedYawSectors.add(sector)
                coverageRatio = visitedYawSectors.size.toDouble() / YAW_SECTOR_COUNT.toDouble()
            }
            val shouldCapture = evaluateKeyframeGate(colMajor, blurScore, trackingState)
            val guidance = buildGuidanceMessage(trackingState, blurScore, coverageRatio, shouldCapture)
            val timestampMs = System.currentTimeMillis()

            emitEvent(
                mapOf(
                    "type" to if (trackingState == "normal") "pose_update" else "tracking_warning",
                    "timestampMs" to timestampMs,
                    "trackingState" to trackingState,
                    "poseC2w4x4" to rowMajor,
                    "estimatedFloorY" to estimatedFloorY,
                    "nearestSurfaceDistanceM" to nearestDistanceM,
                    "coverageRatio" to coverageRatio,
                    "blurScore" to blurScore,
                    "shouldCaptureKeyframe" to shouldCapture,
                    "guidanceMessage" to guidance
                )
            )

            if (hadNewSector) {
                emitEvent(
                    mapOf(
                        "type" to "coverage_update",
                        "timestampMs" to timestampMs,
                        "trackingState" to trackingState,
                        "poseC2w4x4" to rowMajor,
                        "coverageRatio" to coverageRatio,
                        "blurScore" to blurScore,
                        "shouldCaptureKeyframe" to shouldCapture,
                        "guidanceMessage" to guidance
                    )
                )
            }
        } catch (_: CameraNotAvailableException) {
            emitSessionError("CAMERA_NOT_AVAILABLE", "ARCore camera stream interrupted.")
        } catch (_: Exception) {
            // Transient frame acquisition errors are ignored during streaming
        }
    }

    private fun estimateFloorY(session: Session): Double {
        return try {
            val planes = session.getAllTrackables(Plane::class.java)
            var lowestY = Double.POSITIVE_INFINITY
            for (plane in planes) {
                if (plane.trackingState == TrackingState.TRACKING &&
                    plane.type == Plane.Type.HORIZONTAL_UPWARD_FACING
                ) {
                    val y = plane.centerPose.ty().toDouble()
                    if (y < lowestY) lowestY = y
                }
            }
            if (lowestY.isFinite()) lowestY else 0.0
        } catch (_: Exception) {
            0.0
        }
    }

    // MARK: - Keyframe Capture

    private fun handleCaptureKeyframe(call: MethodCall, result: MethodChannel.Result) {
        val nextDefaultId = synchronized(sessionLock) {
            String.format(Locale.US, "frame_%03d", capturedFrameCount)
        }
        val frameId = call.argument<String>("frameId") ?: nextDefaultId
        if (!FRAME_ID_REGEX.matches(frameId)) {
            result.error(
                "INVALID_ARGUMENT",
                "frameId must match ^[a-zA-Z0-9_-]{1,64}$",
                null
            )
            return
        }
        val outDir = outputDirectory
        if (outDir == null) {
            result.error("SESSION_NOT_STARTED", "Call startSession before captureKeyframe.", null)
            return
        }

        if (isArSessionRunning.get()) {
            workerExecutor.execute {
                captureArCoreKeyframe(frameId, outDir, result)
            }
            return
        }

        if (isCameraXRunning.get() && imageCapture != null) {
            captureCameraXKeyframe(frameId, outDir, result)
            return
        }

        result.error("NO_ACTIVE_SESSION", "Neither ARCore nor CameraX session is running.", null)
    }

    private fun captureArCoreKeyframe(
        frameId: String,
        outDir: File,
        result: MethodChannel.Result
    ) {
        val frame = synchronized(sessionLock) {
            latestFrame ?: try {
                arSession?.update()
            } catch (_: Exception) {
                null
            }
        }
        if (frame == null) {
            mainHandler.post {
                result.error("NO_ACTIVE_FRAME", "No ARCore frame available.", null)
            }
            return
        }

        val rgbFile = File(outDir, "$frameId.jpg")
        val blurScore: Double
        val imageWidth: Int
        val imageHeight: Int

        try {
            frame.acquireCameraImage().use { rgbImage ->
                imageWidth = rgbImage.width
                imageHeight = rgbImage.height
                blurScore = computeLaplacianVariance(rgbImage)
                writeYuvImageAsJpeg(rgbImage, rgbFile)
            }
        } catch (e: Exception) {
            mainHandler.post {
                result.error("RGB_CAPTURE_ERROR", "Failed to capture RGB frame: ${e.message}", null)
            }
            return
        }

        var depthPath: String? = null
        var confidencePath: String? = null
        var depthScale: Double? = null

        if (activeMode == "arcore_depth" && captureDepth) {
            // ARCore acquireDepthImage16Bits() provides full 16-bit unsigned little-endian
            // millimeters (0..65535, 0 = unknown, NO embedded confidence bits).
            try {
                frame.acquireDepthImage16Bits().use { depthImg ->
                    val depthFile = File(outDir, "${frameId}_depth.png")
                    writeDepth16AsLosslessPng(depthImg, depthFile)
                    depthPath = depthFile.absolutePath
                    depthScale = 0.001
                }
            } catch (_: NotYetAvailableException) {
                // Depth map unavailable for this frame; proceed with RGB + pose
            } catch (_: Exception) {
                // Skip corrupt depth buffer safely
            }

            if (captureConfidence) {
                try {
                    frame.acquireRawDepthConfidenceImage().use { confImg ->
                        val confFile = File(outDir, "${frameId}_conf.png")
                        writeY8AsGrayscalePng(confImg, confFile)
                        confidencePath = confFile.absolutePath
                    }
                } catch (_: NotYetAvailableException) {
                    // Optional confidence map unavailable on this frame
                } catch (_: Exception) {
                    // Ignore optional confidence read failures
                }
            }
        }

        val camera = frame.camera
        val colMajor = FloatArray(16)
        camera.displayOrientedPose.toMatrix(colMajor, 0)
        val rowMajor = colMajorToRowMajor(colMajor)
        val intrinsics = camera.imageIntrinsics
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint
        val dims = intrinsics.imageDimensions
        val trackingState = mapTrackingState(camera.trackingState)
        val timestampMs = System.currentTimeMillis()

        val coverageRatio: Double
        synchronized(sessionLock) {
            capturedFrameCount += 1
            lastKeyframePoseColMajor = colMajor.copyOf()
            visitedYawSectors.add(yawSector(colMajor))
            coverageRatio = visitedYawSectors.size.toDouble() / YAW_SECTOR_COUNT.toDouble()
        }

        val payload = HashMap<String, Any>()
        payload["frameId"] = frameId
        payload["rgbPath"] = rgbFile.absolutePath
        if (depthPath != null) payload["depthPath"] = depthPath
        if (confidencePath != null) payload["confidencePath"] = confidencePath
        if (depthScale != null) payload["depthScaleMPerUnit"] = depthScale
        payload["timestampMs"] = timestampMs
        payload["trackingState"] = trackingState
        payload["blurScore"] = blurScore
        payload["intrinsics"] = mapOf(
            "width" to if (dims.isNotEmpty()) dims[0] else imageWidth,
            "height" to if (dims.size > 1) dims[1] else imageHeight,
            "fx" to focal[0].toDouble(),
            "fy" to focal[1].toDouble(),
            "cx" to principal[0].toDouble(),
            "cy" to principal[1].toDouble()
        )
        payload["poseC2w4x4"] = rowMajor

        emitEvent(
            mapOf(
                "type" to "keyframe_captured",
                "timestampMs" to timestampMs,
                "trackingState" to trackingState,
                "poseC2w4x4" to rowMajor,
                "coverageRatio" to coverageRatio,
                "blurScore" to blurScore,
                "shouldCaptureKeyframe" to false,
                "guidanceMessage" to "Keyframe $frameId captured. Continue panning slowly."
            )
        )

        mainHandler.post { result.success(payload) }
    }

    private fun captureCameraXKeyframe(
        frameId: String,
        outDir: File,
        result: MethodChannel.Result
    ) {
        val capture = imageCapture ?: run {
            result.error("CAMERAX_NOT_READY", "ImageCapture is not initialized.", null)
            return
        }
        val rgbFile = File(outDir, "$frameId.jpg")
        val outputOptions = ImageCapture.OutputFileOptions.Builder(rgbFile).build()

        capture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(appContext),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                    BitmapFactory.decodeFile(rgbFile.absolutePath, bounds)
                    val w = if (bounds.outWidth > 0) bounds.outWidth else 1280
                    val h = if (bounds.outHeight > 0) bounds.outHeight else 720
                    val focalPx = max(w, h) * 0.85
                    val blurScore: Double
                    synchronized(sessionLock) {
                        capturedFrameCount += 1
                        blurScore = latestBlurScore
                    }
                    result.success(
                        mapOf(
                            "frameId" to frameId,
                            "rgbPath" to rgbFile.absolutePath,
                            "timestampMs" to System.currentTimeMillis(),
                            "trackingState" to "limited",
                            "blurScore" to blurScore,
                            "intrinsics" to mapOf(
                                "width" to w,
                                "height" to h,
                                "fx" to focalPx,
                                "fy" to focalPx,
                                "cx" to w * 0.5,
                                "cy" to h * 0.5
                            ),
                            "poseC2w4x4" to identityMatrix4x4()
                        )
                    )
                }

                override fun onError(exception: ImageCaptureException) {
                    result.error("PHOTO_CAPTURE_ERROR", exception.message, null)
                }
            }
        )
    }

    private fun analyzeFallbackImageProxy(imageProxy: ImageProxy) {
        try {
            val plane = imageProxy.planes.firstOrNull() ?: return
            val blurScore = computeLaplacianVarianceFromBuffer(
                plane.buffer,
                imageProxy.width,
                imageProxy.height,
                plane.rowStride,
                plane.pixelStride
            )
            val coverageRatio: Double
            synchronized(sessionLock) {
                latestBlurScore = blurScore
                coverageRatio = visitedYawSectors.size.toDouble() / YAW_SECTOR_COUNT.toDouble()
            }
            emitEvent(
                mapOf(
                    "type" to "pose_update",
                    "timestampMs" to System.currentTimeMillis(),
                    "trackingState" to "limited",
                    "poseC2w4x4" to identityMatrix4x4(),
                    "coverageRatio" to coverageRatio,
                    "blurScore" to blurScore,
                    "shouldCaptureKeyframe" to (blurScore >= BLUR_SHARPNESS_THRESHOLD),
                    "guidanceMessage" to "RGB fallback active. Capture overlapping views around the room."
                )
            )
        } finally {
            imageProxy.close()
        }
    }

    // MARK: - Scene Viewer & External URL Launchers

    private fun handleOpenSceneViewer(call: MethodCall, result: MethodChannel.Result) {
        val glbUrl = call.argument<String>("glbUrl")
        if (glbUrl.isNullOrBlank()) {
            result.error("INVALID_ARGUMENT", "glbUrl is required.", null)
            return
        }
        val title = call.argument<String>("title") ?: "RoomTwin 3D Room"
        val viewerUri = Uri.parse(SCENE_VIEWER_BASE).buildUpon()
            .appendQueryParameter("file", glbUrl)
            .appendQueryParameter("mode", "ar_preferred")
            .appendQueryParameter("title", title)
            .build()

        val intent = Intent(Intent.ACTION_VIEW).apply {
            data = viewerUri
            setPackage("com.google.android.googlequicksearchbox")
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            val host = activity ?: appContext
            if (intent.resolveActivity(appContext.packageManager) != null) {
                host.startActivity(intent)
            } else {
                val fallback = Intent(Intent.ACTION_VIEW, viewerUri).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                host.startActivity(fallback)
            }
            result.success(mapOf("opened" to true))
        } catch (e: Exception) {
            result.error("SCENE_VIEWER_ERROR", e.message ?: "Unable to launch Scene Viewer.", null)
        }
    }

    private fun handleOpenExternalUrl(call: MethodCall, result: MethodChannel.Result) {
        val url = call.argument<String>("url")
        if (url.isNullOrBlank()) {
            result.error("INVALID_URL", "A valid URL string is required.", null)
            return
        }
        try {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            (activity ?: appContext).startActivity(intent)
            result.success(mapOf("opened" to true))
        } catch (e: Exception) {
            result.error("URL_OPEN_ERROR", e.message ?: "Unable to open URL.", null)
        }
    }

    // MARK: - Image & Lossless 16-bit/8-bit Grayscale PNG Encoders

    private fun writeYuvImageAsJpeg(image: Image, outputFile: File) {
        val nv21 = yuv420888ToNv21(image)
        val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        FileOutputStream(outputFile).use { out ->
            yuv.compressToJpeg(Rect(0, 0, image.width, image.height), 90, out)
        }
    }

    private fun yuv420888ToNv21(image: Image): ByteArray {
        val width = image.width
        val height = image.height
        val nv21 = ByteArray(width * height + (width * height) / 2)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer.duplicate()
        val uBuf = uPlane.buffer.duplicate()
        val vBuf = vPlane.buffer.duplicate()

        var pos = 0
        for (row in 0 until height) {
            val rowOffset = row * yPlane.rowStride
            for (col in 0 until width) {
                nv21[pos++] = yBuf.get(rowOffset + col * yPlane.pixelStride)
            }
        }

        val chromaHeight = height / 2
        val chromaWidth = width / 2
        for (row in 0 until chromaHeight) {
            val vRow = row * vPlane.rowStride
            val uRow = row * uPlane.rowStride
            for (col in 0 until chromaWidth) {
                nv21[pos++] = vBuf.get(vRow + col * vPlane.pixelStride)
                nv21[pos++] = uBuf.get(uRow + col * uPlane.pixelStride)
            }
        }
        return nv21
    }

    /**
     * Writes an ARCore ImageFormat.DEPTH16 buffer (full 16-bit unsigned little-endian
     * millimeters, NO 3-bit confidence masking) as a lossless 16-bit big-endian
     * grayscale PNG with depth_scale_m_per_unit = 0.001.
     */
    private fun writeDepth16AsLosslessPng(depthImage: Image, outputFile: File) {
        val width = depthImage.width
        val height = depthImage.height
        val plane = depthImage.planes[0]
        val buf = plane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride

        // Each PNG scanline has 1 filter byte (0 = None) + width * 2 bytes (big-endian uint16)
        val rawScanlines = ByteArray(height * (1 + width * 2))
        var outPos = 0
        for (y in 0 until height) {
            rawScanlines[outPos++] = 0 // Filter type None
            val rowBase = y * rowStride
            for (x in 0 until width) {
                val byteOffset = rowBase + x * pixelStride
                val lo = buf.get(byteOffset).toInt() and 0xFF
                val hi = buf.get(byteOffset + 1).toInt() and 0xFF
                // Full 16-bit unsigned millimeter value converted to PNG big-endian byte order
                rawScanlines[outPos++] = hi.toByte()
                rawScanlines[outPos++] = lo.toByte()
            }
        }

        writeGrayscalePng(outputFile, width, height, bitDepth = 16, rawScanlines = rawScanlines)
    }

    /**
     * Writes an ARCore ImageFormat.Y8 confidence buffer (0..255) as a lossless
     * 8-bit grayscale PNG.
     */
    private fun writeY8AsGrayscalePng(confImage: Image, outputFile: File) {
        val width = confImage.width
        val height = confImage.height
        val plane = confImage.planes[0]
        val buf = plane.buffer.duplicate()
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride

        val rawScanlines = ByteArray(height * (1 + width))
        var outPos = 0
        for (y in 0 until height) {
            rawScanlines[outPos++] = 0
            val rowBase = y * rowStride
            for (x in 0 until width) {
                rawScanlines[outPos++] = buf.get(rowBase + x * pixelStride)
            }
        }

        writeGrayscalePng(outputFile, width, height, bitDepth = 8, rawScanlines = rawScanlines)
    }

    private fun writeGrayscalePng(
        outputFile: File,
        width: Int,
        height: Int,
        bitDepth: Int,
        rawScanlines: ByteArray
    ) {
        val ihdr = ByteArrayOutputStream(13).apply {
            write(intToBigEndian(width))
            write(intToBigEndian(height))
            write(bitDepth) // 8 or 16 bit grayscale
            write(0)        // Color type 0 = Grayscale
            write(0)        // Compression method = Deflate
            write(0)        // Filter method = Adaptive
            write(0)        // Interlace = None
        }.toByteArray()

        val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
        deflater.setInput(rawScanlines)
        deflater.finish()
        val idatStream = ByteArrayOutputStream(rawScanlines.size / 2)
        val buffer = ByteArray(16384)
        while (!deflater.finished()) {
            val count = deflater.deflate(buffer)
            idatStream.write(buffer, 0, count)
        }
        deflater.end()

        FileOutputStream(outputFile).use { out ->
            // PNG magic signature
            out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
            writePngChunk(out, "IHDR", ihdr)
            writePngChunk(out, "IDAT", idatStream.toByteArray())
            writePngChunk(out, "IEND", ByteArray(0))
        }
    }

    private fun writePngChunk(out: FileOutputStream, type: String, data: ByteArray) {
        val typeBytes = type.toByteArray(Charsets.US_ASCII)
        out.write(intToBigEndian(data.size))
        out.write(typeBytes)
        if (data.isNotEmpty()) {
            out.write(data)
        }
        val crc = CRC32().apply {
            update(typeBytes)
            if (data.isNotEmpty()) update(data)
        }.value.toInt()
        out.write(intToBigEndian(crc))
    }

    private fun intToBigEndian(value: Int): ByteArray = byteArrayOf(
        ((value ushr 24) and 0xFF).toByte(),
        ((value ushr 16) and 0xFF).toByte(),
        ((value ushr 8) and 0xFF).toByte(),
        (value and 0xFF).toByte()
    )

    // MARK: - Telemetry & Gating Math

    private fun evaluateKeyframeGate(
        currColMajor: FloatArray,
        blurScore: Double,
        trackingState: String
    ): Boolean {
        if (trackingState != "normal") return false
        if (blurScore < BLUR_SHARPNESS_THRESHOLD) return false
        val prev = synchronized(sessionLock) { lastKeyframePoseColMajor } ?: return true

        val dx = (currColMajor[12] - prev[12]).toDouble()
        val dy = (currColMajor[13] - prev[13]).toDouble()
        val dz = (currColMajor[14] - prev[14]).toDouble()
        val translation = sqrt(dx * dx + dy * dy + dz * dz)

        // Trace of R_prev^T * R_curr for column-major 4x4 matrices
        val dot0 = currColMajor[0] * prev[0] + currColMajor[1] * prev[1] + currColMajor[2] * prev[2]
        val dot1 = currColMajor[4] * prev[4] + currColMajor[5] * prev[5] + currColMajor[6] * prev[6]
        val dot2 = currColMajor[8] * prev[8] + currColMajor[9] * prev[9] + currColMajor[10] * prev[10]
        val trace = (dot0 + dot1 + dot2).toDouble()
        val cosAngle = min(max((trace - 1.0) * 0.5, -1.0), 1.0)
        val rotationDeg = acos(cosAngle) * 180.0 / Math.PI

        return translation >= minTranslationM || rotationDeg >= minRotationDeg
    }

    private fun buildGuidanceMessage(
        trackingState: String,
        blurScore: Double,
        coverageRatio: Double,
        shouldCapture: Boolean
    ): String = when {
        trackingState != "normal" -> "Tracking limited. Move slowly toward textured wall surfaces."
        blurScore < BLUR_SHARPNESS_THRESHOLD -> "Hold steady to reduce motion blur."
        coverageRatio >= 0.99 -> "Full 360-degree coverage reached. Ready to reconstruct."
        shouldCapture -> "Good viewpoint. Capture keyframe or continue panning slowly."
        else -> "Slowly pan right along the next wall corner."
    }

    private fun computeLaplacianVariance(image: Image): Double {
        val plane = image.planes.firstOrNull() ?: return 0.0
        return computeLaplacianVarianceFromBuffer(
            plane.buffer,
            image.width,
            image.height,
            plane.rowStride,
            plane.pixelStride
        )
    }

    private fun computeLaplacianVarianceFromBuffer(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int
    ): Double {
        if (width <= 4 || height <= 4) return 0.0
        val dup = buffer.duplicate()
        val stepX = max(1, width / 160)
        val stepY = max(1, height / 120)

        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0

        var y = stepY
        while (y < height - stepY) {
            var x = stepX
            while (x < width - stepX) {
                val c = (dup.get(y * rowStride + x * pixelStride).toInt() and 0xFF).toDouble()
                val up = (dup.get((y - stepY) * rowStride + x * pixelStride).toInt() and 0xFF).toDouble()
                val down = (dup.get((y + stepY) * rowStride + x * pixelStride).toInt() and 0xFF).toDouble()
                val left = (dup.get(y * rowStride + (x - stepX) * pixelStride).toInt() and 0xFF).toDouble()
                val right = (dup.get(y * rowStride + (x + stepX) * pixelStride).toInt() and 0xFF).toDouble()
                val lap = up + down + left + right - (4.0 * c)
                sum += lap
                sumSq += lap * lap
                count += 1.0
                x += stepX
            }
            y += stepY
        }
        if (count == 0.0) return 0.0
        val mean = sum / count
        return max(0.0, (sumSq / count) - (mean * mean))
    }

    private fun estimateNearestDepthMeters(depthImage: Image): Double {
        val plane = depthImage.planes[0]
        val buf = plane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val width = depthImage.width
        val height = depthImage.height
        val stepX = max(1, width / 24)
        val stepY = max(1, height / 24)
        var minMm = Int.MAX_VALUE

        var y = height / 4
        while (y < (height * 3) / 4) {
            val rowBase = y * plane.rowStride
            var x = width / 4
            while (x < (width * 3) / 4) {
                val off = rowBase + x * plane.pixelStride
                val mm = (buf.get(off).toInt() and 0xFF) or
                    ((buf.get(off + 1).toInt() and 0xFF) shl 8)
                if (mm > 100 && mm < minMm) {
                    minMm = mm
                }
                x += stepX
            }
            y += stepY
        }
        return if (minMm < Int.MAX_VALUE) minMm / 1000.0 else 0.0
    }

    private fun yawSector(colMajor: FloatArray): Int {
        // Camera forward axis in OpenGL/ARCore is local -Z (column 2 negated)
        val forwardX = -colMajor[8].toDouble()
        val forwardZ = -colMajor[10].toDouble()
        var angle = atan2(forwardX, -forwardZ)
        if (angle < 0.0) angle += 2.0 * Math.PI
        val sector = ((angle / (2.0 * Math.PI)) * YAW_SECTOR_COUNT).toInt()
        return min(max(sector, 0), YAW_SECTOR_COUNT - 1)
    }

    /** Transposes ARCore column-major 4x4 float array to row-major 16-double list. */
    private fun colMajorToRowMajor(m: FloatArray): List<Double> = listOf(
        m[0].toDouble(), m[4].toDouble(), m[8].toDouble(), m[12].toDouble(),
        m[1].toDouble(), m[5].toDouble(), m[9].toDouble(), m[13].toDouble(),
        m[2].toDouble(), m[6].toDouble(), m[10].toDouble(), m[14].toDouble(),
        m[3].toDouble(), m[7].toDouble(), m[11].toDouble(), m[15].toDouble()
    )

    private fun identityMatrix4x4(): List<Double> = listOf(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    )

    private fun mapTrackingState(state: TrackingState): String = when (state) {
        TrackingState.TRACKING -> "normal"
        TrackingState.PAUSED -> "limited"
        TrackingState.STOPPED -> "unavailable"
    }

    private fun emitEvent(payload: Map<String, Any>) {
        mainHandler.post { eventSink?.success(payload) }
    }

    private fun emitSessionError(code: String, message: String) {
        emitEvent(
            mapOf(
                "type" to "session_error",
                "timestampMs" to System.currentTimeMillis(),
                "trackingState" to "unavailable",
                "errorCode" to code,
                "guidanceMessage" to message
            )
        )
    }
}
