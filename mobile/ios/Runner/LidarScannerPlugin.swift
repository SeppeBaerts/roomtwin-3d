import ARKit
import AVFoundation
import CoreImage
import Flutter
import ImageIO
import QuickLook
import UIKit
import UniformTypeIdentifiers

/// Native iOS Flutter plugin bridging ARKit LiDAR depth capture, 6DoF pose
/// tracking, RGB fallback capture, mesh anchor export, and AR Quick Look.
///
/// Locked platform channels (contracts/CONTRACTS.md Section 4):
/// - MethodChannel: `com.roomtwin.app/depth_scanner`
/// - EventChannel:  `com.roomtwin.app/depth_stream`
public final class LidarScannerPlugin: NSObject,
    FlutterPlugin,
    FlutterStreamHandler,
    ARSessionDelegate,
    AVCapturePhotoCaptureDelegate,
    AVCaptureVideoDataOutputSampleBufferDelegate,
    QLPreviewControllerDataSource
{
    private static let methodChannelName = "com.roomtwin.app/depth_scanner"
    private static let eventChannelName = "com.roomtwin.app/depth_stream"
    private static let yawSectorCount = 12
    private static let blurSharpnessThreshold: Double = 65.0
    private static let maxTelemetryIntervalSec: TimeInterval = 0.08 // ~12.5 Hz
    private static let frameIdRegex = try! NSRegularExpression(pattern: "^[a-zA-Z0-9_-]{1,64}$")

    private let processingQueue = DispatchQueue(
        label: "com.roomtwin.app.lidar.processing",
        qos: .userInitiated
    )
    private let stateLock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var eventSink: FlutterEventSink?
    private weak var hostViewController: UIViewController?

    // ARKit LiDAR / World Tracking session state
    private var arSession: ARSession?
    private var isArSessionActive = false

    // Multi-view RGB fallback session (non-LiDAR devices without ARKit)
    private var avSession: AVCaptureSession?
    private var photoOutput: AVCapturePhotoOutput?
    private var videoOutput: AVCaptureVideoDataOutput?
    private var isRgbFallbackActive = false
    private var latestRgbSampleBuffer: CMSampleBuffer?
    private var pendingPhotoResult: FlutterResult?
    private var pendingPhotoFrameId: String?

    // Active capture parameters & telemetry state
    private var activeMode: String = "rgb_only"
    private var captureDepth: Bool = true
    private var captureConfidence: Bool = true
    private var minTranslationM: Double = 0.25
    private var minRotationDeg: Double = 15.0
    private var outputDirectoryUrl: URL?
    private var capturedFrameCount: Int = 0
    private var lastFrameTimestamp: TimeInterval = 0
    private var lastKeyframePose: simd_float4x4?
    private var latestBlurScore: Double = 0
    private var visitedYawSectors: Set<Int> = []
    private var previewUrlForQuickLook: URL?

    // MARK: - Plugin Registration

    public static func register(with registrar: FlutterPluginRegistrar) {
        let instance = LidarScannerPlugin()
        let methodChannel = FlutterMethodChannel(
            name: methodChannelName,
            binaryMessenger: registrar.messenger()
        )
        let eventChannel = FlutterEventChannel(
            name: eventChannelName,
            binaryMessenger: registrar.messenger()
        )
        registrar.addMethodCallDelegate(instance, channel: methodChannel)
        eventChannel.setStreamHandler(instance)

        if let rootVc = UIApplication.shared.connectedScenes
            .compactMap({ $0 as? UIWindowScene })
            .flatMap({ $0.windows })
            .first(where: { $0.isKeyWindow })?.rootViewController
        {
            instance.hostViewController = rootVc
        }
    }

    // MARK: - FlutterStreamHandler

    public func onListen(
        withArguments arguments: Any?,
        eventSink events: @escaping FlutterEventSink
    ) -> FlutterError? {
        eventSink = events
        return nil
    }

    public func onCancel(withArguments arguments: Any?) -> FlutterError? {
        eventSink = nil
        return nil
    }

    // MARK: - MethodChannel Dispatch

    public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
        switch call.method {
        case "getCapabilities":
            result(buildCapabilitiesPayload())
        case "startSession":
            handleStartSession(arguments: call.arguments as? [String: Any], result: result)
        case "captureKeyframe":
            handleCaptureKeyframe(arguments: call.arguments as? [String: Any], result: result)
        case "stopSession":
            handleStopSession(result: result)
        case "disposeSession":
            handleDisposeSession(result: result)
        case "exportMeshAnchors":
            handleExportMeshAnchors(result: result)
        case "openArQuickLook":
            handleOpenArQuickLook(arguments: call.arguments as? [String: Any], result: result)
        case "openExternalUrl":
            handleOpenExternalUrl(arguments: call.arguments as? [String: Any], result: result)
        default:
            result(FlutterMethodNotImplemented)
        }
    }

    // MARK: - Capabilities

    private func hardwareModelIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let mirror = Mirror(reflecting: systemInfo.machine)
        return mirror.children.reduce(into: "") { acc, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            acc.append(Character(UnicodeScalar(UInt8(value))))
        }
    }

    private func hasLidarSupport() -> Bool {
        guard ARWorldTrackingConfiguration.isSupported else { return false }
        return ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
            || ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    private func hasSceneMeshSupport() -> Bool {
        guard ARWorldTrackingConfiguration.isSupported else { return false }
        return ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification)
            || ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
    }

    private func buildCapabilitiesPayload() -> [String: Any] {
        let supportsLidar = hasLidarSupport()
        let supportsMesh = hasSceneMeshSupport()
        let recommendedMode = supportsLidar ? "lidar_rgbd" : "rgb_only"
        return [
            "platform": "ios",
            "deviceModel": hardwareModelIdentifier(),
            "supportsLidar": supportsLidar,
            "supportsDepthApi": supportsLidar,
            "supportsSceneMesh": supportsMesh,
            "maxDepthRangeM": supportsLidar ? 5.0 : 0.0,
            "recommendedMode": recommendedMode,
        ]
    }

    // MARK: - Session Lifecycle

    private func handleStartSession(arguments: [String: Any]?, result: @escaping FlutterResult) {
        let requestedMode = (arguments?["mode"] as? String) ?? (hasLidarSupport() ? "lidar_rgbd" : "rgb_only")
        captureDepth = (arguments?["captureDepth"] as? Bool) ?? true
        captureConfidence = (arguments?["captureConfidence"] as? Bool) ?? true
        minTranslationM = (arguments?["minTranslationM"] as? Double) ?? 0.25
        minRotationDeg = (arguments?["minRotationDeg"] as? Double) ?? 15.0

        let outDirString = arguments?["outputDirectory"] as? String
        let directoryUrl: URL
        if let outDirString, !outDirString.isEmpty {
            directoryUrl = URL(fileURLWithPath: outDirString, isDirectory: true)
        } else {
            directoryUrl = FileManager.default.temporaryDirectory
                .appendingPathComponent("roomtwin_\(Int(Date().timeIntervalSince1970 * 1000))", isDirectory: true)
        }

        do {
            try FileManager.default.createDirectory(at: directoryUrl, withIntermediateDirectories: true)
        } catch {
            result(FlutterError(
                code: "STORAGE_ERROR",
                message: "Unable to create capture output directory: \(error.localizedDescription)",
                details: nil
            ))
            return
        }

        outputDirectoryUrl = directoryUrl
        stateLock.lock()
        capturedFrameCount = 0
        lastKeyframePose = nil
        visitedYawSectors.removeAll()
        lastFrameTimestamp = 0
        latestBlurScore = 0
        stateLock.unlock()

        let supportsLidar = hasLidarSupport()
        if ARWorldTrackingConfiguration.isSupported {
            activeMode = (requestedMode == "lidar_rgbd" && supportsLidar) ? "lidar_rgbd" : "rgb_only"
            startArKitSession(enableDepth: activeMode == "lidar_rgbd" && captureDepth)
        } else {
            // Non-ARKit fallback: pure multi-view RGB capture using AVCaptureSession
            activeMode = "rgb_only"
            startRgbFallbackSession()
        }

        let isoFormatter = ISO8601DateFormatter()
        isoFormatter.formatOptions = [.withInternetDateTime]
        result([
            "started": true,
            "activeMode": activeMode,
            "sessionStartIso": isoFormatter.string(from: Date()),
        ])
    }

    private func startArKitSession(enableDepth: Bool) {
        let session = arSession ?? ARSession()
        session.delegate = self
        session.delegateQueue = processingQueue

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal, .vertical]
        config.isAutoFocusEnabled = true

        if enableDepth {
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
                config.frameSemantics.insert(.smoothedSceneDepth)
            } else if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
                config.frameSemantics.insert(.sceneDepth)
            }
            if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
                config.sceneReconstruction = .meshWithClassification
            } else if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
                config.sceneReconstruction = .mesh
            }
        }

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        arSession = session
        isArSessionActive = true
        isRgbFallbackActive = false
    }

    private func startRgbFallbackSession() {
        let session = AVCaptureSession()
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input)
        else {
            session.commitConfiguration()
            emitSessionError(code: "CAMERA_UNAVAILABLE", message: "Back camera is unavailable.")
            return
        }
        session.addInput(input)

        let photo = AVCapturePhotoOutput()
        if session.canAddOutput(photo) {
            session.addOutput(photo)
            photoOutput = photo
        }

        let video = AVCaptureVideoDataOutput()
        video.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        video.alwaysDiscardsLateVideoFrames = true
        video.setSampleBufferDelegate(self, queue: processingQueue)
        if session.canAddOutput(video) {
            session.addOutput(video)
            videoOutput = video
        }

        session.commitConfiguration()
        avSession = session
        isRgbFallbackActive = true
        isArSessionActive = false

        processingQueue.async {
            session.startRunning()
        }
    }

    private func handleStopSession(result: @escaping FlutterResult) {
        if let arSession {
            arSession.pause()
        }
        if let avSession, avSession.isRunning {
            processingQueue.async {
                avSession.stopRunning()
            }
        }
        isArSessionActive = false
        isRgbFallbackActive = false
        stateLock.lock()
        let count = capturedFrameCount
        stateLock.unlock()
        result([
            "stopped": true,
            "capturedFrameCount": count,
        ])
    }

    private func handleDisposeSession(result: @escaping FlutterResult) {
        arSession?.pause()
        arSession?.delegate = nil
        arSession = nil
        if let avSession, avSession.isRunning {
            avSession.stopRunning()
        }
        avSession = nil
        photoOutput = nil
        videoOutput = nil
        latestRgbSampleBuffer = nil
        isArSessionActive = false
        isRgbFallbackActive = false
        stateLock.lock()
        visitedYawSectors.removeAll()
        lastKeyframePose = nil
        pendingPhotoResult = nil
        pendingPhotoFrameId = nil
        stateLock.unlock()
        result(["disposed": true])
    }

    // MARK: - ARSessionDelegate

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard isArSessionActive else { return }
        stateLock.lock()
        let elapsed = frame.timestamp - lastFrameTimestamp
        if elapsed < Self.maxTelemetryIntervalSec {
            stateLock.unlock()
            return
        }
        lastFrameTimestamp = frame.timestamp
        stateLock.unlock()

        let pose = frame.camera.transform
        let poseRowMajor = Self.simdToRowMajor(pose)
        let trackingState = Self.mapTrackingState(frame.camera.trackingState)
        let blurScore = Self.computeLaplacianVariance(pixelBuffer: frame.capturedImage)

        let sector = Self.yawSector(for: pose, sectorCount: Self.yawSectorCount)
        stateLock.lock()
        latestBlurScore = blurScore
        let hadNewSector = visitedYawSectors.insert(sector).inserted
        let coverageRatio = Double(visitedYawSectors.count) / Double(Self.yawSectorCount)
        let prevPose = lastKeyframePose
        stateLock.unlock()

        let depthBuffer = frame.smoothedSceneDepth?.depthMap ?? frame.sceneDepth?.depthMap
        let nearestDistanceM = Self.estimateNearestDepthMeters(depthBuffer: depthBuffer)
        let floorY = Self.estimateFloorY(frame: frame)
        let shouldCapture = evaluateKeyframeGate(
            pose: pose,
            prevPose: prevPose,
            blurScore: blurScore,
            trackingState: trackingState
        )

        let guidanceMessage = buildGuidanceMessage(
            trackingState: trackingState,
            blurScore: blurScore,
            coverageRatio: coverageRatio,
            shouldCapture: shouldCapture
        )

        emitEvent([
            "type": trackingState == "normal" ? "pose_update" : "tracking_warning",
            "timestampMs": Int64(Date().timeIntervalSince1970 * 1000),
            "trackingState": trackingState,
            "poseC2w4x4": poseRowMajor,
            "estimatedFloorY": floorY,
            "nearestSurfaceDistanceM": nearestDistanceM,
            "coverageRatio": coverageRatio,
            "blurScore": blurScore,
            "shouldCaptureKeyframe": shouldCapture,
            "guidanceMessage": guidanceMessage,
        ])

        if hadNewSector {
            emitEvent([
                "type": "coverage_update",
                "timestampMs": Int64(Date().timeIntervalSince1970 * 1000),
                "trackingState": trackingState,
                "coverageRatio": coverageRatio,
                "poseC2w4x4": poseRowMajor,
                "blurScore": blurScore,
                "shouldCaptureKeyframe": shouldCapture,
                "guidanceMessage": guidanceMessage,
            ])
        }
    }

    public func session(_ session: ARSession, didFailWithError error: Error) {
        emitSessionError(code: "ARKIT_SESSION_ERROR", message: error.localizedDescription)
    }

    // MARK: - Keyframe Capture

    private static func isValidFrameId(_ frameId: String) -> Bool {
        let range = NSRange(location: 0, length: frameId.utf16.count)
        return frameIdRegex.firstMatch(in: frameId, options: [], range: range) != nil
    }

    private func handleCaptureKeyframe(arguments: [String: Any]?, result: @escaping FlutterResult) {
        stateLock.lock()
        let defaultId = String(format: "frame_%03d", capturedFrameCount)
        stateLock.unlock()
        let frameId = (arguments?["frameId"] as? String) ?? defaultId

        guard Self.isValidFrameId(frameId) else {
            result(FlutterError(
                code: "INVALID_ARGUMENT",
                message: "frameId must match ^[a-zA-Z0-9_-]{1,64}$",
                details: nil
            ))
            return
        }

        guard let outputDir = outputDirectoryUrl else {
            result(FlutterError(
                code: "SESSION_NOT_STARTED",
                message: "Call startSession before capturing keyframes.",
                details: nil
            ))
            return
        }

        if isArSessionActive, let frame = arSession?.currentFrame {
            processingQueue.async { [weak self] in
                guard let self else { return }
                self.encodeAndReturnArKeyframe(
                    frame: frame,
                    frameId: frameId,
                    outputDir: outputDir,
                    result: result
                )
            }
            return
        }

        if isRgbFallbackActive, let photoOutput {
            stateLock.lock()
            if pendingPhotoResult != nil {
                stateLock.unlock()
                result(FlutterError(
                    code: "CAPTURE_IN_PROGRESS",
                    message: "An RGB keyframe capture is already in progress.",
                    details: nil
                ))
                return
            }
            pendingPhotoResult = result
            pendingPhotoFrameId = frameId
            stateLock.unlock()
            let settings = AVCapturePhotoSettings()
            photoOutput.capturePhoto(with: settings, delegate: self)
            return
        }

        result(FlutterError(
            code: "NO_ACTIVE_FRAME",
            message: "No active ARKit or RGB capture frame available.",
            details: nil
        ))
    }

    private func encodeAndReturnArKeyframe(
        frame: ARFrame,
        frameId: String,
        outputDir: URL,
        result: @escaping FlutterResult
    ) {
        let rgbUrl = outputDir.appendingPathComponent("\(frameId).jpg")
        guard writeJpeg(pixelBuffer: frame.capturedImage, to: rgbUrl) else {
            DispatchQueue.main.async {
                result(FlutterError(
                    code: "RGB_ENCODE_ERROR",
                    message: "Failed to encode captured YCbCr image to sRGB JPEG.",
                    details: nil
                ))
            }
            return
        }

        var depthPath: String?
        var confidencePath: String?
        var depthScale: Double?

        if activeMode == "lidar_rgbd" && captureDepth {
            let sceneDepth = frame.smoothedSceneDepth ?? frame.sceneDepth
            if let depthMap = sceneDepth?.depthMap {
                let depthUrl = outputDir.appendingPathComponent("\(frameId)_depth.png")
                if writeDepthFloat32AsUint16Png(depthBuffer: depthMap, to: depthUrl) {
                    depthPath = depthUrl.path
                    depthScale = 0.001
                }
            }
            if captureConfidence, let confMap = sceneDepth?.confidenceMap {
                let confUrl = outputDir.appendingPathComponent("\(frameId)_conf.png")
                if writeConfidencePng(confidenceBuffer: confMap, to: confUrl) {
                    confidencePath = confUrl.path
                }
            }
        }

        let pose = frame.camera.transform
        let poseRowMajor = Self.simdToRowMajor(pose)
        let intrinsics = frame.camera.intrinsics
        let imageWidth = CVPixelBufferGetWidth(frame.capturedImage)
        let imageHeight = CVPixelBufferGetHeight(frame.capturedImage)
        let blurScore = Self.computeLaplacianVariance(pixelBuffer: frame.capturedImage)
        let trackingState = Self.mapTrackingState(frame.camera.trackingState)
        let timestampMs = Int64(Date().timeIntervalSince1970 * 1000)

        stateLock.lock()
        capturedFrameCount += 1
        lastKeyframePose = pose
        visitedYawSectors.insert(Self.yawSector(for: pose, sectorCount: Self.yawSectorCount))
        let coverageRatio = Double(visitedYawSectors.count) / Double(Self.yawSectorCount)
        stateLock.unlock()

        var payload: [String: Any] = [
            "frameId": frameId,
            "rgbPath": rgbUrl.path,
            "timestampMs": timestampMs,
            "trackingState": trackingState,
            "blurScore": blurScore,
            "intrinsics": [
                "width": imageWidth,
                "height": imageHeight,
                "fx": Double(intrinsics.columns.0.x),
                "fy": Double(intrinsics.columns.1.y),
                "cx": Double(intrinsics.columns.2.x),
                "cy": Double(intrinsics.columns.2.y),
            ],
            "poseC2w4x4": poseRowMajor,
        ]
        if let depthPath {
            payload["depthPath"] = depthPath
        }
        if let confidencePath {
            payload["confidencePath"] = confidencePath
        }
        if let depthScale {
            payload["depthScaleMPerUnit"] = depthScale
        }

        emitEvent([
            "type": "keyframe_captured",
            "timestampMs": timestampMs,
            "trackingState": trackingState,
            "poseC2w4x4": poseRowMajor,
            "coverageRatio": coverageRatio,
            "blurScore": blurScore,
            "shouldCaptureKeyframe": false,
            "guidanceMessage": "Keyframe \(frameId) captured. Continue panning smoothly.",
        ])

        DispatchQueue.main.async {
            result(payload)
        }
    }

    // MARK: - AVCapture RGB Fallback Delegates

    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        latestRgbSampleBuffer = sampleBuffer
        let now = Date().timeIntervalSince1970
        stateLock.lock()
        if now - lastFrameTimestamp < Self.maxTelemetryIntervalSec {
            stateLock.unlock()
            return
        }
        lastFrameTimestamp = now
        stateLock.unlock()

        if let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
            let blur = Self.computeLaplacianVariance(pixelBuffer: pixelBuffer)
            stateLock.lock()
            latestBlurScore = blur
            let coverageRatio = Double(visitedYawSectors.count) / Double(Self.yawSectorCount)
            stateLock.unlock()
            emitEvent([
                "type": "pose_update",
                "timestampMs": Int64(now * 1000),
                "trackingState": "limited",
                "poseC2w4x4": Self.identityMatrix4x4(),
                "coverageRatio": coverageRatio,
                "blurScore": blur,
                "shouldCaptureKeyframe": blur >= Self.blurSharpnessThreshold,
                "guidanceMessage": "RGB fallback mode active. Capture overlapping views around the room.",
            ])
        }
    }

    public func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        stateLock.lock()
        let result = pendingPhotoResult
        let frameId = pendingPhotoFrameId
        pendingPhotoResult = nil
        pendingPhotoFrameId = nil
        stateLock.unlock()

        guard let result, let frameId else { return }

        if let error {
            DispatchQueue.main.async {
                result(FlutterError(code: "PHOTO_CAPTURE_ERROR", message: error.localizedDescription, details: nil))
            }
            return
        }
        guard let data = photo.fileDataRepresentation(), let outputDir = outputDirectoryUrl else {
            DispatchQueue.main.async {
                result(FlutterError(code: "PHOTO_DATA_EMPTY", message: "Empty JPEG photo buffer.", details: nil))
            }
            return
        }
        let rgbUrl = outputDir.appendingPathComponent("\(frameId).jpg")
        do {
            try data.write(to: rgbUrl, options: .atomic)
        } catch {
            DispatchQueue.main.async {
                result(FlutterError(code: "PHOTO_WRITE_ERROR", message: error.localizedDescription, details: nil))
            }
            return
        }

        let dims = photo.resolvedSettings.photoDimensions
        let w = Int(dims.width)
        let h = Int(dims.height)
        let focalPx = Double(max(w, h)) * 0.85
        let timestampMs = Int64(Date().timeIntervalSince1970 * 1000)

        stateLock.lock()
        capturedFrameCount += 1
        let blur = latestBlurScore
        stateLock.unlock()

        let payload: [String: Any] = [
            "frameId": frameId,
            "rgbPath": rgbUrl.path,
            "timestampMs": timestampMs,
            "trackingState": "limited",
            "blurScore": blur,
            "intrinsics": [
                "width": w,
                "height": h,
                "fx": focalPx,
                "fy": focalPx,
                "cx": Double(w) * 0.5,
                "cy": Double(h) * 0.5,
            ],
            "poseC2w4x4": Self.identityMatrix4x4(),
        ]
        DispatchQueue.main.async {
            result(payload)
        }
    }

    // MARK: - Mesh Anchors, AR Quick Look & External URL

    private func handleExportMeshAnchors(result: @escaping FlutterResult) {
        guard let anchors = arSession?.currentFrame?.anchors else {
            result(["anchorCount": 0, "totalVertices": 0, "totalFaces": 0, "anchors": []])
            return
        }
        let meshAnchors = anchors.compactMap { $0 as? ARMeshAnchor }
        var totalVertices = 0
        var totalFaces = 0
        var summaries: [[String: Any]] = []

        for anchor in meshAnchors {
            let geom = anchor.geometry
            let vertexCount = geom.vertices.count
            let faceCount = geom.faces.count
            totalVertices += vertexCount
            totalFaces += faceCount
            summaries.append([
                "identifier": anchor.identifier.uuidString,
                "vertexCount": vertexCount,
                "faceCount": faceCount,
                "transformC2w4x4": Self.simdToRowMajor(anchor.transform),
            ])
        }

        result([
            "anchorCount": meshAnchors.count,
            "totalVertices": totalVertices,
            "totalFaces": totalFaces,
            "anchors": summaries,
        ])
    }

    private func handleOpenArQuickLook(arguments: [String: Any]?, result: @escaping FlutterResult) {
        guard let path = arguments?["usdzPath"] as? String, !path.isEmpty else {
            result(FlutterError(code: "INVALID_ARGUMENT", message: "usdzPath is required.", details: nil))
            return
        }
        let url = path.hasPrefix("file://") ? URL(string: path) : URL(fileURLWithPath: path)
        guard let fileUrl = url, FileManager.default.fileExists(atPath: fileUrl.path) else {
            result(FlutterError(code: "FILE_NOT_FOUND", message: "USDZ file not found at \(path).", details: nil))
            return
        }
        previewUrlForQuickLook = fileUrl

        DispatchQueue.main.async { [weak self] in
            guard let self, let presenter = self.activeViewController() else {
                result(FlutterError(code: "NO_VIEW_CONTROLLER", message: "Unable to present Quick Look.", details: nil))
                return
            }
            let controller = QLPreviewController()
            controller.dataSource = self
            presenter.present(controller, animated: true) {
                result(["opened": true])
            }
        }
    }

    private func handleOpenExternalUrl(arguments: [String: Any]?, result: @escaping FlutterResult) {
        guard let rawUrl = arguments?["url"] as? String,
              let url = URL(string: rawUrl)
        else {
            result(FlutterError(code: "INVALID_URL", message: "A valid URL string is required.", details: nil))
            return
        }
        DispatchQueue.main.async {
            UIApplication.shared.open(url, options: [:]) { success in
                result(["opened": success])
            }
        }
    }

    public func numberOfPreviewItems(in controller: QLPreviewController) -> Int {
        return previewUrlForQuickLook == nil ? 0 : 1
    }

    public func previewController(_ controller: QLPreviewController, previewItemAt index: Int) -> QLPreviewItem {
        return (previewUrlForQuickLook ?? URL(fileURLWithPath: "/")) as NSURL
    }

    private func activeViewController() -> UIViewController? {
        if let hostViewController {
            return hostViewController
        }
        return UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .flatMap { $0.windows }
            .first(where: { $0.isKeyWindow })?.rootViewController
    }

    // MARK: - Image & Depth Encoding Helpers

    private func writeJpeg(pixelBuffer: CVPixelBuffer, to url: URL) -> Bool {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent, format: .RGBA8, colorSpace: colorSpace),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
        else {
            return false
        }
        let options: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.90]
        CGImageDestinationAddImage(dest, cgImage, options as CFDictionary)
        return CGImageDestinationFinalize(dest)
    }

    /// Converts ARKit float32 depth (meters) into a lossless 16-bit big-endian
    /// grayscale PNG encoded in integer millimeters (0..65535, scale 0.001 m/unit).
    private func writeDepthFloat32AsUint16Png(depthBuffer: CVPixelBuffer, to url: URL) -> Bool {
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(depthBuffer) else {
            return false
        }
        let width = CVPixelBufferGetWidth(depthBuffer)
        let height = CVPixelBufferGetHeight(depthBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthBuffer)
        let floatsPerRow = bytesPerRow / MemoryLayout<Float32>.size
        let src = baseAddress.assumingMemoryBound(to: Float32.self)

        var output = Data(count: width * height * MemoryLayout<UInt16>.size)
        output.withUnsafeMutableBytes { rawOut in
            guard let dst = rawOut.bindMemory(to: UInt16.self).baseAddress else { return }
            for y in 0..<height {
                let rowOffset = y * floatsPerRow
                let dstRow = y * width
                for x in 0..<width {
                    let meters = src[rowOffset + x]
                    let mm: UInt16
                    if !meters.isFinite || meters <= 0.0 {
                        mm = 0
                    } else {
                        let clamped = min(max(Double(meters) * 1000.0, 0.0), 65535.0)
                        mm = UInt16(clamped.rounded())
                    }
                    // PNG 16-bit grayscale expects big-endian byte order
                    dst[dstRow + x] = mm.bigEndian
                }
            }
        }

        return writeGrayscalePng(
            data: output,
            width: width,
            height: height,
            bitsPerComponent: 16,
            bitmapInfo: CGBitmapInfo(
                rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Big.rawValue
            ),
            to: url
        )
    }

    /// Maps ARKit UInt8 confidence enum (0=low, 1=medium, 2=high) to 0/127/255 PNG.
    private func writeConfidencePng(confidenceBuffer: CVPixelBuffer, to url: URL) -> Bool {
        CVPixelBufferLockBaseAddress(confidenceBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(confidenceBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(confidenceBuffer) else {
            return false
        }
        let width = CVPixelBufferGetWidth(confidenceBuffer)
        let height = CVPixelBufferGetHeight(confidenceBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(confidenceBuffer)
        let src = baseAddress.assumingMemoryBound(to: UInt8.self)

        var output = Data(count: width * height)
        output.withUnsafeMutableBytes { rawOut in
            guard let dst = rawOut.bindMemory(to: UInt8.self).baseAddress else { return }
            for y in 0..<height {
                let rowOffset = y * bytesPerRow
                let dstRow = y * width
                for x in 0..<width {
                    let rawLevel = src[rowOffset + x]
                    let scaled: UInt8
                    switch rawLevel {
                    case 2:
                        scaled = 255
                    case 1:
                        scaled = 127
                    default:
                        scaled = 0
                    }
                    dst[dstRow + x] = scaled
                }
            }
        }

        return writeGrayscalePng(
            data: output,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            to: url
        )
    }

    private func writeGrayscalePng(
        data: Data,
        width: Int,
        height: Int,
        bitsPerComponent: Int,
        bitmapInfo: CGBitmapInfo,
        to url: URL
    ) -> Bool {
        let bytesPerPixel = bitsPerComponent / 8
        let bytesPerRow = width * bytesPerPixel
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let provider = CGDataProvider(data: data as CFData),
              let cgImage = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: bitsPerComponent,
                  bitsPerPixel: bitsPerComponent,
                  bytesPerRow: bytesPerRow,
                  space: colorSpace,
                  bitmapInfo: bitmapInfo,
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else {
            return false
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        return CGImageDestinationFinalize(dest)
    }

    // MARK: - Telemetry & Gating Math

    private func evaluateKeyframeGate(
        pose: simd_float4x4,
        prevPose: simd_float4x4?,
        blurScore: Double,
        trackingState: String
    ) -> Bool {
        guard trackingState == "normal" else { return false }
        guard blurScore >= Self.blurSharpnessThreshold else { return false }
        guard let prev = prevPose else { return true }

        let currPos = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        let prevPos = SIMD3<Float>(prev.columns.3.x, prev.columns.3.y, prev.columns.3.z)
        let translation = Double(simd_length(currPos - prevPos))

        let rCurr = simd_float3x3(
            SIMD3<Float>(pose.columns.0.x, pose.columns.0.y, pose.columns.0.z),
            SIMD3<Float>(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z),
            SIMD3<Float>(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        )
        let rPrev = simd_float3x3(
            SIMD3<Float>(prev.columns.0.x, prev.columns.0.y, prev.columns.0.z),
            SIMD3<Float>(prev.columns.1.x, prev.columns.1.y, prev.columns.1.z),
            SIMD3<Float>(prev.columns.2.x, prev.columns.2.y, prev.columns.2.z)
        )
        let rDelta = rPrev.transpose * rCurr
        let trace = Double(rDelta.columns.0.x + rDelta.columns.1.y + rDelta.columns.2.z)
        let cosAngle = min(max((trace - 1.0) * 0.5, -1.0), 1.0)
        let rotationDeg = acos(cosAngle) * 180.0 / Double.pi

        return translation >= minTranslationM || rotationDeg >= minRotationDeg
    }

    private func buildGuidanceMessage(
        trackingState: String,
        blurScore: Double,
        coverageRatio: Double,
        shouldCapture: Bool
    ) -> String {
        if trackingState != "normal" {
            return "Tracking limited. Move slowly toward textured wall surfaces."
        }
        if blurScore < Self.blurSharpnessThreshold {
            return "Hold steady to reduce motion blur."
        }
        if coverageRatio >= 0.99 {
            return "Full 360-degree coverage reached. Ready to reconstruct."
        }
        if shouldCapture {
            return "Good viewpoint. Capture keyframe or continue panning slowly."
        }
        return "Slowly pan right along the next wall corner."
    }

    /// Computes variance of a 3x3 Laplacian filter on the Y (luma) plane.
    private static func computeLaplacianVariance(pixelBuffer: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else {
            return 0.0
        }
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        guard width > 4 && height > 4 else { return 0.0 }

        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let stepX = max(1, width / 160)
        let stepY = max(1, height / 120)

        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0

        var y = stepY
        while y < height - stepY {
            var x = stepX
            while x < width - stepX {
                let c = Double(ptr[y * bytesPerRow + x])
                let up = Double(ptr[(y - stepY) * bytesPerRow + x])
                let down = Double(ptr[(y + stepY) * bytesPerRow + x])
                let left = Double(ptr[y * bytesPerRow + (x - stepX)])
                let right = Double(ptr[y * bytesPerRow + (x + stepX)])
                let lap = up + down + left + right - (4.0 * c)
                sum += lap
                sumSq += lap * lap
                count += 1.0
                x += stepX
            }
            y += stepY
        }
        guard count > 0 else { return 0.0 }
        let mean = sum / count
        return max(0.0, (sumSq / count) - (mean * mean))
    }

    private static func estimateNearestDepthMeters(depthBuffer: CVPixelBuffer?) -> Double {
        guard let depthBuffer else { return 0.0 }
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(depthBuffer) else { return 0.0 }
        let width = CVPixelBufferGetWidth(depthBuffer)
        let height = CVPixelBufferGetHeight(depthBuffer)
        let floatsPerRow = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float32>.size
        let ptr = base.assumingMemoryBound(to: Float32.self)

        var minDist = Double.greatestFiniteMagnitude
        let stepY = max(1, height / 24)
        let stepX = max(1, width / 24)
        var y = height / 4
        while y < (height * 3) / 4 {
            var x = width / 4
            while x < (width * 3) / 4 {
                let v = Double(ptr[y * floatsPerRow + x])
                if v.isFinite && v > 0.1 && v < minDist {
                    minDist = v
                }
                x += stepX
            }
            y += stepY
        }
        return minDist.isFinite && minDist < Double.greatestFiniteMagnitude ? minDist : 0.0
    }

    private static func estimateFloorY(frame: ARFrame) -> Double {
        let floorAnchors = frame.anchors.compactMap { $0 as? ARPlaneAnchor }.filter {
            $0.alignment == .horizontal
        }
        guard let lowest = floorAnchors.min(by: { $0.transform.columns.3.y < $1.transform.columns.3.y }) else {
            return 0.0
        }
        return Double(lowest.transform.columns.3.y)
    }

    private static func yawSector(for pose: simd_float4x4, sectorCount: Int) -> Int {
        // Camera forward direction in ARKit/OpenGL is local -Z
        let forwardX = -Double(pose.columns.2.x)
        let forwardZ = -Double(pose.columns.2.z)
        var angle = atan2(forwardX, -forwardZ)
        if angle < 0 {
            angle += 2.0 * Double.pi
        }
        let sector = Int((angle / (2.0 * Double.pi)) * Double(sectorCount))
        return min(max(sector, 0), sectorCount - 1)
    }

    /// Transposes ARKit column-major simd_float4x4 into a row-major 16-float list.
    private static func simdToRowMajor(_ m: simd_float4x4) -> [Double] {
        return [
            Double(m.columns.0.x), Double(m.columns.1.x), Double(m.columns.2.x), Double(m.columns.3.x),
            Double(m.columns.0.y), Double(m.columns.1.y), Double(m.columns.2.y), Double(m.columns.3.y),
            Double(m.columns.0.z), Double(m.columns.1.z), Double(m.columns.2.z), Double(m.columns.3.z),
            Double(m.columns.0.w), Double(m.columns.1.w), Double(m.columns.2.w), Double(m.columns.3.w),
        ]
    }

    private static func identityMatrix4x4() -> [Double] {
        return [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    }

    private static func mapTrackingState(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "normal"
        case .limited:
            return "limited"
        case .notAvailable:
            return "unavailable"
        }
    }

    private func emitEvent(_ payload: [String: Any]) {
        DispatchQueue.main.async { [weak self] in
            self?.eventSink?(payload)
        }
    }

    private func emitSessionError(code: String, message: String) {
        emitEvent([
            "type": "session_error",
            "timestampMs": Int64(Date().timeIntervalSince1970 * 1000),
            "trackingState": "unavailable",
            "errorCode": code,
            "guidanceMessage": message,
        ])
    }
}
