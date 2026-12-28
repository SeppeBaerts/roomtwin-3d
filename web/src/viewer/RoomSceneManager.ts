import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import type {
  CameraMode,
  CameraViewFrame,
  LightingAtmosphere,
  MeasurementAnnotation,
  ProjectedLabel,
  RenderMode,
  RoomMeasurements,
  UnitSystem,
  Vec2,
  Vec3,
  ViewerDebugState,
} from '../types/contracts';
import {
  clampArchitecturalFov,
  clampPointInsidePolygonXZ,
  clampProjectedLabel,
  computeContainedVerticalFovDeg,
  computeFocusCameraPosition,
  computeHeroFpvViewpoints,
  computeMatchedVerticalFovDeg,
  extractSnapCandidates,
  extractWallIdFromAttachment,
  formatMeasureTargetBadge,
  getDefaultPhotoFitMode,
  getInteriorLampMoodPreset,
  getWindowSkyPreset,
  isCeilingCutawayFixture,
  isPointInPolygonXZ,
  isWallCutawayFacing,
  kelvinToHexColor,
  parsePoseC2W,
  polygonBoundsXZ,
  shouldShowFloatingWallLabels,
  snapPointToCandidates,
  type HeroViewpoint,
  type SnapCandidate,
} from '../utils/geometry';
import { formatLength, formatUncertainty } from '../utils/units';

const EYE_HEIGHT_M = 1.58;
const FPV_FOV_DEG = 60;
const FPV_MOVE_SPEED = 2.6;
const FPV_WALL_MARGIN_M = 0.28;
const DEFAULT_EXPOSURE = 1.08;
const TOUCH_MEASURE_OFFSET_Y = 72;

const DEPTH_VERTEX_SHADER = /* glsl */ `
  varying float vViewDepth;
  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vViewDepth = -mvPosition.z;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const DEPTH_FRAGMENT_SHADER = /* glsl */ `
  uniform float uNearDepth;
  uniform float uFarDepth;
  varying float vViewDepth;

  vec3 turboColormap(float x) {
    const vec4 kRedVec4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kBlueVec4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kRedVec2 = vec2(-152.94239396, 59.28637943);
    const vec2 kGreenVec2 = vec2(4.27729857, 2.82956604);
    const vec2 kBlueVec2 = vec2(-89.90310912, 27.34824973);

    x = clamp(x, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(
      dot(v4, kRedVec4) + dot(v2, kRedVec2),
      dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
      dot(v4, kBlueVec4) + dot(v2, kBlueVec2)
    ), 0.0, 1.0);
  }

  void main() {
    float t = clamp((vViewDepth - uNearDepth) / max(0.001, uFarDepth - uNearDepth), 0.0, 1.0);
    vec3 color = turboColormap(1.0 - t);
    gl_FragColor = vec4(color, 1.0);
  }
`;

export interface TouchReticlePayload {
  x: number;
  y: number;
  snapped: boolean;
  targetLabel: string;
  distanceText?: string | null;
}

export interface RoomSceneCallbacks {
  onEntitySelect?: (nodeName: string | null) => void;
  onMeasurePick?: (pointA: Vec3, pointB: Vec3) => void;
  onPendingPointChange?: (pointA: Vec3 | null) => void;
  onTouchReticleChange?: (reticle: TouchReticlePayload | null) => void;
  onProjectedLabelsChange?: (labels: ProjectedLabel[]) => void;
  onTourStateChange?: (active: boolean) => void;
  onLoadStateChange?: (state: {
    glbLoaded: boolean;
    plyLoaded: boolean;
    error: string | null;
    meshCount: number;
    vertexCount: number;
    triangleCount: number;
  }) => void;
}

interface OriginalMaterialRecord {
  material: THREE.Material | THREE.Material[];
  castShadow: boolean;
  receiveShadow: boolean;
}

interface CameraAnimation {
  startTime: number;
  durationMs: number;
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  startFov: number;
  endFov: number;
  startQuaternion?: THREE.Quaternion;
  endQuaternion?: THREE.Quaternion;
}

export class RoomSceneManager {
  private readonly container: HTMLElement;
  private readonly callbacks: RoomSceneCallbacks;

  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene;
  private perspectiveCamera: THREE.PerspectiveCamera;
  private orthoCamera: THREE.OrthographicCamera;
  private activeCamera: THREE.Camera;
  private orbitControls: OrbitControls | null = null;
  private pmremGenerator: THREE.PMREMGenerator | null = null;
  private envRT: THREE.WebGLRenderTarget | null = null;

  private stageGroup = new THREE.Group();
  private roomGroup = new THREE.Group();
  private contactShadowGroup = new THREE.Group();
  private lightGroup = new THREE.Group();
  private pointCloudGroup = new THREE.Group();
  private measureGroup = new THREE.Group();
  private snapDotsGroup = new THREE.Group();
  private reticleGroup = new THREE.Group();
  private highlightHelper: THREE.BoxHelper | null = null;

  private sharedPointSpriteTexture: THREE.Texture | null = null;
  private sharedContactShadowTexture: THREE.Texture | null = null;
  private sharedSunbeamTexture: THREE.Texture | null = null;

  private semanticNodes = new Map<string, THREE.Object3D>();
  private ceilingNodes: THREE.Object3D[] = [];
  private wallNodes: THREE.Object3D[] = [];
  private wallNodeById = new Map<string, THREE.Object3D>();
  private wallAttachments = new Map<string, THREE.Object3D[]>();
  private wireframeWallIdMap = new Map<THREE.Object3D, string>();
  private windowSkyMaterials: THREE.MeshStandardMaterial[] = [];
  private lampBulbMaterials: THREE.MeshStandardMaterial[] = [];
  private lampFixturePositions: Vec3[] = [];
  private lampBulbIntensity = 0.15;
  private lampPointLightCount = 0;
  private floorMeshes: THREE.Mesh[] = [];
  private roomMeshes: THREE.Mesh[] = [];
  private originalMaterials = new Map<THREE.Mesh, OriginalMaterialRecord>();

  private sharedClayMaterial: THREE.MeshStandardMaterial;
  private sharedDepthMaterial: THREE.ShaderMaterial;
  private sharedWireframeShellMaterial: THREE.MeshBasicMaterial;
  private wireframeOverlayGroup = new THREE.Group();

  private cameraMode: CameraMode = 'dollhouse';
  private renderMode: RenderMode = 'pbr';
  private lighting: LightingAtmosphere = 'daylight';
  private exposure = DEFAULT_EXPOSURE;
  private fovDeg = FPV_FOV_DEG;
  private ceilingCutaway = true;
  private ceilingHidden = false;
  private showWallLabels = true;
  private unitSystem: UnitSystem = 'metric';
  private photoFitMode: 'cover' | 'contain' =
    typeof window !== 'undefined'
      ? getDefaultPhotoFitMode(window.innerWidth, window.innerHeight)
      : 'cover';
  private activeTouchMeasurePointerId: number | null = null;
  private lastTouchReticleVisible = false;

  // Phone gyroscope / magic-window look state
  private gyroEnabled = false;
  private gyroBaseline: { alpha: number; beta: number; gamma: number } | null = null;
  private gyroBaseYaw = 0;
  private gyroBasePitch = 0;
  private gyroDeltaYaw = 0;
  private gyroDeltaPitch = 0;
  private gyroHandlerAttached = false;

  private sessionId: string | null = null;
  private plyUrl: string | null = null;
  private measurements: RoomMeasurements | null = null;
  private annotations: MeasurementAnnotation[] = [];
  private photoFrames: CameraViewFrame[] = [];
  private activePhotoFrameId: string | null = null;
  private snapCandidates: SnapCandidate[] = [];
  private heroViewpoints: HeroViewpoint[] = [];

  private measureActive = false;
  private snapToCorners = true;
  private pendingPointA: Vec3 | null = null;
  private hoverPoint: Vec3 | null = null;
  private hoverSnapped = false;
  private hoverSnapLabel: string | null = null;
  private selectedEntity: string | null = null;

  private glbLoaded = false;
  private plyLoaded = false;
  private plyLoading = false;
  private webglError: string | null = null;
  private meshCount = 0;
  private vertexCount = 0;
  private triangleCount = 0;

  // First-person state
  private fpvPos = new THREE.Vector3(0, EYE_HEIGHT_M, 1.4);
  private fpvTargetPos = new THREE.Vector3(0, EYE_HEIGHT_M, 1.4);
  private fpvYaw = 0;
  private fpvPitch = -0.05;
  private fpvTargetYaw = 0;
  private fpvTargetPitch = -0.05;
  private pressedKeys = new Set<string>();
  private isPointerDown = false;
  private pointerLastPos = { x: 0, y: 0 };
  private pointerMovedDist = 0;
  private cameraAnim: CameraAnimation | null = null;

  // Cinematic Guided Room Tour state
  private tourActive = false;
  private tourIndex = 0;
  private tourPhaseStart = 0;
  private tourFromPos = new THREE.Vector3();
  private tourToPos = new THREE.Vector3();
  private tourFromTarget = new THREE.Vector3();
  private tourToTarget = new THREE.Vector3();

  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private resizeObserver: ResizeObserver | null = null;
  private rafId: number | null = null;
  private lastFrameTime = performance.now();
  private lastLabelEmitTime = 0;
  private disposed = false;

  private loadToken = 0;

  constructor(container: HTMLElement, callbacks: RoomSceneCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#ebe8e2');

    const width = Math.max(1, container.clientWidth || 1280);
    const height = Math.max(1, container.clientHeight || 720);

    this.perspectiveCamera = new THREE.PerspectiveCamera(56, width / height, 0.05, 120);
    this.perspectiveCamera.position.set(5.4, 4.8, 5.6);

    const frustum = 6;
    const aspect = width / height;
    this.orthoCamera = new THREE.OrthographicCamera(
      (-frustum * aspect) / 2,
      (frustum * aspect) / 2,
      frustum / 2,
      -frustum / 2,
      0.05,
      100,
    );
    this.orthoCamera.position.set(0, 12, 0);
    this.orthoCamera.up.set(0, 0, -1);
    this.orthoCamera.lookAt(0, 0, 0);

    this.activeCamera = this.perspectiveCamera;

    this.sharedClayMaterial = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#d9d3c9'),
      roughness: 0.92,
      metalness: 0.0,
    });

    this.sharedDepthMaterial = new THREE.ShaderMaterial({
      vertexShader: DEPTH_VERTEX_SHADER,
      fragmentShader: DEPTH_FRAGMENT_SHADER,
      uniforms: {
        uNearDepth: { value: 0.35 },
        uFarDepth: { value: 9.0 },
      },
    });

    this.sharedWireframeShellMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color('#13161b'),
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });

    this.scene.add(this.stageGroup);
    this.scene.add(this.lightGroup);
    this.scene.add(this.roomGroup);
    this.scene.add(this.contactShadowGroup);
    this.scene.add(this.wireframeOverlayGroup);
    this.scene.add(this.pointCloudGroup);
    this.scene.add(this.measureGroup);
    this.scene.add(this.snapDotsGroup);
    this.scene.add(this.reticleGroup);

    this.buildWelcomeStage();
    this.buildReticle();
    this.rebuildLighting();
    this.initRenderer(width, height);
    this.bindEvents();
    this.exposeDebugHook();
    this.animate();
  }

  private initRenderer(width: number, height: number): void {
    try {
      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(width, height);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = this.exposure;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;

      this.container.appendChild(renderer.domElement);
      this.renderer = renderer;

      // Physically-based HDRI IBL environment via RoomEnvironment
      this.pmremGenerator = new THREE.PMREMGenerator(renderer);
      this.pmremGenerator.compileEquirectangularShader();
      const roomEnv = new RoomEnvironment();
      this.envRT = this.pmremGenerator.fromScene(roomEnv, 0.04);
      this.scene.environment = this.envRT.texture;
      roomEnv.dispose();

      const controls = new OrbitControls(this.perspectiveCamera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.07;
      controls.maxDistance = 28;
      controls.minDistance = 0.6;
      controls.maxPolarAngle = Math.PI * 0.495;
      controls.target.set(0, 1.15, 0);
      controls.update();
      this.orbitControls = controls;
      this.updateControlsMode();
    } catch (err) {
      this.webglError =
        err instanceof Error
          ? `WebGL2 renderer unavailable: ${err.message}`
          : 'WebGL2 renderer could not be initialized in this browser context.';
      this.notifyLoadState();
    }
  }

  private buildWelcomeStage(): void {
    this.clearGroup(this.stageGroup);
    const grid = new THREE.GridHelper(18, 36, 0xcac3b6, 0xddd8ce);
    grid.position.y = 0;
    const mat = grid.material as THREE.Material;
    mat.transparent = true;
    mat.opacity = 0.72;
    this.stageGroup.add(grid);

    const floorPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(18, 18),
      new THREE.MeshStandardMaterial({
        color: '#e7e3db',
        roughness: 0.94,
        metalness: 0.02,
      }),
    );
    floorPlane.rotation.x = -Math.PI / 2;
    floorPlane.position.y = -0.004;
    floorPlane.receiveShadow = true;
    this.stageGroup.add(floorPlane);

    const originRing = new THREE.Mesh(
      new THREE.RingGeometry(0.45, 0.48, 48),
      new THREE.MeshBasicMaterial({
        color: '#8a6234',
        transparent: true,
        opacity: 0.55,
        side: THREE.DoubleSide,
      }),
    );
    originRing.rotation.x = -Math.PI / 2;
    originRing.position.y = 0.002;
    this.stageGroup.add(originRing);
  }

  private buildReticle(): void {
    this.clearGroup(this.reticleGroup);
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.045, 0.072, 24),
      new THREE.MeshBasicMaterial({
        color: '#e6a84c',
        side: THREE.DoubleSide,
        depthTest: false,
        transparent: true,
        opacity: 0.95,
      }),
    );
    ring.name = 'reticle_ring';

    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 14, 14),
      new THREE.MeshBasicMaterial({
        color: '#f5efe6',
        depthTest: false,
      }),
    );
    dot.name = 'reticle_dot';

    this.reticleGroup.add(ring);
    this.reticleGroup.add(dot);
    this.reticleGroup.visible = false;
  }

  private isSharedMaterial(mat: THREE.Material): boolean {
    return (
      mat === this.sharedClayMaterial ||
      mat === this.sharedDepthMaterial ||
      mat === this.sharedWireframeShellMaterial
    );
  }

  private disposeMaterialWithTextures(
    mat: THREE.Material,
    disposedMaterials: Set<THREE.Material>,
    disposedTextures: Set<THREE.Texture>,
  ): void {
    if (this.isSharedMaterial(mat) || disposedMaterials.has(mat)) return;
    disposedMaterials.add(mat);

    const candidate = mat as unknown as Record<string, unknown>;
    const texKeys = [
      'map',
      'normalMap',
      'roughnessMap',
      'metalnessMap',
      'aoMap',
      'emissiveMap',
      'bumpMap',
      'alphaMap',
      'displacementMap',
      'lightMap',
      'specularMap',
      'clearcoatMap',
      'clearcoatNormalMap',
      'clearcoatRoughnessMap',
    ];
    for (const key of texKeys) {
      const value = candidate[key];
      if (
        value instanceof THREE.Texture &&
        value !== this.sharedPointSpriteTexture &&
        value !== this.sharedContactShadowTexture &&
        value !== this.sharedSunbeamTexture &&
        !disposedTextures.has(value)
      ) {
        disposedTextures.add(value);
        value.dispose();
      }
    }
    mat.dispose();
  }

  private getPointSpriteTexture(): THREE.Texture | null {
    if (this.sharedPointSpriteTexture) return this.sharedPointSpriteTexture;
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 30);
    grad.addColorStop(0, 'rgba(255,255,255,1)');
    grad.addColorStop(0.72, 'rgba(255,255,255,0.96)');
    grad.addColorStop(0.92, 'rgba(255,255,255,0.28)');
    grad.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    this.sharedPointSpriteTexture = tex;
    return tex;
  }

  private getContactShadowTexture(): THREE.Texture | null {
    if (this.sharedContactShadowTexture) return this.sharedContactShadowTexture;
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    const grad = ctx.createRadialGradient(64, 64, 10, 64, 64, 62);
    grad.addColorStop(0, 'rgba(18,16,14,0.52)');
    grad.addColorStop(0.55, 'rgba(18,16,14,0.28)');
    grad.addColorStop(0.85, 'rgba(18,16,14,0.08)');
    grad.addColorStop(1, 'rgba(18,16,14,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    this.sharedContactShadowTexture = tex;
    return tex;
  }

  private getSunbeamTexture(): THREE.Texture | null {
    if (this.sharedSunbeamTexture) return this.sharedSunbeamTexture;
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    // Vertical gradient fading from window edge (top) to room interior (bottom)
    const vGrad = ctx.createLinearGradient(0, 0, 0, 128);
    vGrad.addColorStop(0, 'rgba(255,255,255,0.85)');
    vGrad.addColorStop(0.35, 'rgba(255,255,255,0.42)');
    vGrad.addColorStop(0.75, 'rgba(255,255,255,0.12)');
    vGrad.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = vGrad;
    ctx.fillRect(0, 0, 128, 128);
    // Soft horizontal falloff on edges
    ctx.globalCompositeOperation = 'destination-in';
    const hGrad = ctx.createLinearGradient(0, 0, 128, 0);
    hGrad.addColorStop(0, 'rgba(255,255,255,0)');
    hGrad.addColorStop(0.18, 'rgba(255,255,255,1)');
    hGrad.addColorStop(0.82, 'rgba(255,255,255,1)');
    hGrad.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = hGrad;
    ctx.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    this.sharedSunbeamTexture = tex;
    return tex;
  }

  private disposeOriginalMaterials(): void {
    const disposedMaterials = new Set<THREE.Material>();
    const disposedTextures = new Set<THREE.Texture>();
    this.originalMaterials.forEach((rec) => {
      const list = Array.isArray(rec.material) ? rec.material : [rec.material];
      list.forEach((m) => this.disposeMaterialWithTextures(m, disposedMaterials, disposedTextures));
    });
    this.originalMaterials.clear();
  }

  private clearGroup(group: THREE.Group): void {
    const disposedMaterials = new Set<THREE.Material>();
    const disposedTextures = new Set<THREE.Texture>();
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      child.traverse((obj) => {
        if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
          obj.geometry?.dispose();
          if (Array.isArray(obj.material)) {
            obj.material.forEach((m) =>
              this.disposeMaterialWithTextures(m, disposedMaterials, disposedTextures),
            );
          } else if (obj.material) {
            this.disposeMaterialWithTextures(obj.material, disposedMaterials, disposedTextures);
          }
        }
      });
    }
  }

  private rebuildLighting(): void {
    this.clearGroup(this.lightGroup);

    const bounds = polygonBoundsXZ(this.measurements?.floor_polygon_xz ?? []);
    const ceilH = this.measurements?.summary.ceiling_height_m ?? 2.8;
    const portals = this.measurements?.light_portals ?? [];

    const preset = this.lighting;
    let bgHex = '#eae7e1';
    let hemiSky = 0xd6e9ff;
    let hemiGround = 0x4f4032;
    let hemiIntensity = 0.40;
    let keyColor = kelvinToHexColor(5600);
    let keyIntensity = 3.15;
    let keyElevation = 0.62;
    let fillIntensity = 0.36;
    let portalBoost = 1.25;

    if (preset === 'golden_hour') {
      bgHex = '#ddd0bf';
      hemiSky = 0x5c6e8e;
      hemiGround = 0x3b2414;
      hemiIntensity = 0.34;
      keyColor = kelvinToHexColor(2900);
      keyIntensity = 3.85;
      keyElevation = 0.24;
      fillIntensity = 0.32;
      portalBoost = 1.9;
    } else if (preset === 'evening_warm') {
      bgHex = '#141923';
      hemiSky = 0x2a3d66;
      hemiGround = 0x2e1e12;
      hemiIntensity = 0.24;
      keyColor = kelvinToHexColor(6800);
      keyIntensity = 0.45;
      keyElevation = 0.55;
      fillIntensity = 1.3;
      portalBoost = 0.32;
    } else if (preset === 'studio_neutral') {
      bgHex = '#ecebe7';
      hemiSky = 0xf4f6f8;
      hemiGround = 0x686d75;
      hemiIntensity = 0.58;
      keyColor = kelvinToHexColor(5000);
      keyIntensity = 2.05;
      keyElevation = 0.78;
      fillIntensity = 0.55;
      portalBoost = 0.75;
    }

    this.scene.background = new THREE.Color(bgHex);

    const hemi = new THREE.HemisphereLight(hemiSky, hemiGround, hemiIntensity);
    hemi.position.set(bounds.centerX, ceilH + 2.0, bounds.centerZ);
    this.lightGroup.add(hemi);

    // Compute directional sunlight vector from primary window portal if available
    const keyLight = new THREE.DirectionalLight(keyColor, keyIntensity);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    const pad = Math.max(bounds.width, bounds.depth) * 0.72 + 1.0;
    keyLight.shadow.camera.left = -pad;
    keyLight.shadow.camera.right = pad;
    keyLight.shadow.camera.top = pad;
    keyLight.shadow.camera.bottom = -pad;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 26;
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.022;
    keyLight.shadow.radius = 2.5;

    if (portals.length > 0 && preset !== 'evening_warm') {
      const p = portals[0];
      const invDir = new THREE.Vector3(-p.inward_normal[0], keyElevation, -p.inward_normal[2]).normalize();
      keyLight.position.set(
        bounds.centerX + invDir.x * 8.5,
        Math.max(2.2, ceilH + invDir.y * 6.0),
        bounds.centerZ + invDir.z * 8.5,
      );
    } else {
      keyLight.position.set(
        bounds.centerX + 4.8,
        ceilH + 5.0 * keyElevation + 1.8,
        bounds.centerZ + 4.2,
      );
    }
    keyLight.target.position.set(bounds.centerX, 0.35, bounds.centerZ);
    this.lightGroup.add(keyLight);
    this.lightGroup.add(keyLight.target);

    // Spawn physically inspired bounce point lights & subtle sunlit window glow from light_portals
    const effectivePortals =
      portals.length > 0
        ? portals
        : (this.measurements?.openings
            .filter((o) => o.opening_type === 'window')
            .map((o) => {
              const wall = this.measurements?.walls.find((w) => w.wall_id === o.wall_id);
              return {
                portal_id: o.opening_id,
                position_xyz: o.center_xyz,
                inward_normal: wall?.inward_normal ?? ([0, 0, -1] as Vec3),
                width_m: o.width_m,
                height_m: o.height_m,
                intensity: 1.6,
                color_kelvin: preset === 'golden_hour' ? 2900 : 5600,
              };
            }) ?? []);

    const sunbeamTex = this.getSunbeamTexture();

    effectivePortals.forEach((portal) => {
      const kelvin =
        preset === 'golden_hour'
          ? 2850
          : preset === 'evening_warm'
            ? 6500
            : preset === 'studio_neutral'
              ? 5200
              : Math.max(5200, portal.color_kelvin);
      const bounceColor = kelvinToHexColor(kelvin);
      const portalLight = new THREE.PointLight(
        bounceColor,
        Math.min(22, Math.max(1.4, portal.intensity * 4.8 * portalBoost)),
        Math.max(bounds.width, bounds.depth) * 2.1,
        2,
      );
      portalLight.position.set(
        portal.position_xyz[0] + portal.inward_normal[0] * 0.52,
        Math.max(0.85, portal.position_xyz[1]),
        portal.position_xyz[2] + portal.inward_normal[2] * 0.52,
      );
      this.lightGroup.add(portalLight);

      // Subtle volumetric sunlit window glow and angled sunbeam plane in Daylight & Golden Hour
      if (sunbeamTex && (preset === 'daylight' || preset === 'golden_hour')) {
        const normal = new THREE.Vector3(
          portal.inward_normal[0],
          0,
          portal.inward_normal[2],
        ).normalize();
        const beamLength = preset === 'golden_hour' ? 2.6 : 1.9;
        const beamColor = preset === 'golden_hour' ? 0xffb357 : 0xfff5e0;
        const beamOpacity = preset === 'golden_hour' ? 0.22 : 0.11;

        const beamGeo = new THREE.PlaneGeometry(Math.max(0.8, portal.width_m * 0.92), beamLength);
        const beamMat = new THREE.MeshBasicMaterial({
          color: beamColor,
          map: sunbeamTex,
          transparent: true,
          opacity: beamOpacity,
          blending: THREE.AdditiveBlending,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const beam = new THREE.Mesh(beamGeo, beamMat);
        const dropAngle = preset === 'golden_hour' ? 0.34 : 0.62;
        const beamDir = new THREE.Vector3(normal.x, -dropAngle, normal.z).normalize();
        const startPos = new THREE.Vector3(
          portal.position_xyz[0] + normal.x * 0.08,
          Math.max(1.0, portal.position_xyz[1]),
          portal.position_xyz[2] + normal.z * 0.08,
        );
        beam.position.copy(startPos).addScaledVector(beamDir, beamLength * 0.5);
        // Align plane's -Y axis along beamDir so top of gradient starts at the window
        const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), beamDir);
        beam.quaternion.copy(q);
        beam.renderOrder = 2;
        this.lightGroup.add(beam);
      }
    });

    // Interior pendant / ceiling fill light (warm 2600K centerpiece in Evening mode)
    const fillColor =
      preset === 'evening_warm'
        ? kelvinToHexColor(2600)
        : preset === 'golden_hour'
          ? kelvinToHexColor(3100)
          : kelvinToHexColor(4800);
    const interiorFill = new THREE.PointLight(
      fillColor,
      (preset === 'evening_warm' ? 18 : 5.2) * fillIntensity,
      Math.max(bounds.width, bounds.depth) * 2.5,
      2,
    );
    interiorFill.position.set(bounds.centerX, Math.max(1.5, ceilH - 0.35), bounds.centerZ);
    this.lightGroup.add(interiorFill);

    const lampMood = getInteriorLampMoodPreset(preset);
    this.lampPointLightCount = 0;

    if (lampMood.pointLightIntensity > 0 && this.lampFixturePositions.length > 0) {
      this.lampFixturePositions.forEach(([lx, ly, lz]) => {
        const lampLight = new THREE.PointLight(
          lampMood.pointLightColorHex,
          lampMood.pointLightIntensity,
          lampMood.pointLightDistance,
          lampMood.pointLightDecay,
        );
        lampLight.position.set(lx, Math.max(0.45, ly), lz);
        this.lightGroup.add(lampLight);
        this.lampPointLightCount += 1;
      });
    } else if (preset === 'evening_warm') {
      // Secondary warm 2600K accent lamps near corners when no GLB fixtures are present
      const accentPositions: Vec3[] = [
        [bounds.minX + 0.85, 1.32, bounds.minZ + 0.85],
        [bounds.maxX - 0.85, 1.32, bounds.maxZ - 0.85],
      ];
      accentPositions.forEach(([ax, ay, az]) => {
        const lamp = new THREE.PointLight(kelvinToHexColor(2600), 8.5, 7.2, 2);
        lamp.position.set(ax, ay, az);
        this.lightGroup.add(lamp);
      });
    }

    this.applyWindowSkyMood();
    this.applyInteriorLampMood();
  }

  private applyWindowSkyMood(): void {
    if (this.windowSkyMaterials.length === 0) return;
    const sky = getWindowSkyPreset(this.lighting);
    this.windowSkyMaterials.forEach((mat) => {
      mat.emissive.setHex(sky.emissiveHex);
      mat.emissiveIntensity = sky.emissiveIntensity;
      mat.color.setHex(sky.colorHex);
      mat.needsUpdate = true;
    });
  }

  private applyInteriorLampMood(): void {
    const mood = getInteriorLampMoodPreset(this.lighting);
    this.lampBulbIntensity = mood.emissiveIntensity;
    if (this.lampBulbMaterials.length === 0) return;
    this.lampBulbMaterials.forEach((mat) => {
      mat.emissive.setHex(mood.emissiveHex);
      mat.emissiveIntensity = mood.emissiveIntensity;
      mat.needsUpdate = true;
    });
  }

  private rebuildSnapDots(): void {
    this.clearGroup(this.snapDotsGroup);
    if (!this.snapCandidates.length) {
      this.snapDotsGroup.visible = false;
      return;
    }
    const dotGeo = new THREE.SphereGeometry(0.025, 10, 10);
    const dotMat = new THREE.MeshBasicMaterial({
      color: '#e6a84c',
      transparent: true,
      opacity: 0.72,
      depthTest: false,
    });
    const dotCandidates = this.snapCandidates.filter(
      (c) => c.kind === 'corner' || c.kind === 'opening' || c.kind === 'furniture',
    );
    dotCandidates.forEach((c) => {
      const m = new THREE.Mesh(dotGeo, dotMat);
      m.position.set(c.point[0], c.point[1], c.point[2]);
      m.renderOrder = 8;
      this.snapDotsGroup.add(m);
    });
    this.updateSnapDotsVisibility();
  }

  private updateSnapDotsVisibility(): void {
    this.snapDotsGroup.visible =
      this.measureActive &&
      this.snapToCorners &&
      this.cameraMode !== 'topdown' &&
      this.cameraMode !== 'photo';
  }

  private rebuildContactShadows(): void {
    this.clearGroup(this.contactShadowGroup);
    if (!this.measurements || this.measurements.furniture.length === 0) return;
    const shadowTex = this.getContactShadowTexture();
    if (!shadowTex) return;

    this.measurements.furniture.forEach((item) => {
      const [cx, , cz] = item.center_xyz;
      const [wx, , wz] = item.dimensions_xyz;
      const geo = new THREE.PlaneGeometry(wx * 1.18, wz * 1.18);
      const mat = new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      });
      const decal = new THREE.Mesh(geo, mat);
      decal.rotation.order = 'YXZ';
      decal.rotation.set(-Math.PI / 2, item.yaw_rad, 0);
      decal.position.set(cx, 0.003, cz);
      decal.renderOrder = 1;
      this.contactShadowGroup.add(decal);
    });
    this.contactShadowGroup.visible = this.renderMode === 'pbr' || this.renderMode === 'clay';
  }

  public async loadSession(params: {
    sessionId: string;
    glbUrl: string;
    plyUrl: string | null;
    measurements: RoomMeasurements | null;
    photoFrames: CameraViewFrame[];
  }): Promise<void> {
    const token = ++this.loadToken;
    this.stopGuidedTour();
    this.sessionId = params.sessionId;
    this.plyUrl = params.plyUrl;
    this.measurements = params.measurements;
    this.annotations = params.measurements?.annotations ?? [];
    this.photoFrames = params.photoFrames;
    this.snapCandidates = extractSnapCandidates(params.measurements);
    this.heroViewpoints = computeHeroFpvViewpoints(params.measurements, EYE_HEIGHT_M);
    this.pendingPointA = null;
    this.selectedEntity = null;
    const preferredFrame =
      params.photoFrames.find((f) => f.frame_id === 'frame_001') ??
      params.photoFrames[1] ??
      params.photoFrames[0] ??
      null;
    this.activePhotoFrameId = preferredFrame?.frame_id ?? null;
    this.glbLoaded = false;
    this.plyLoaded = false;
    this.webglError = null;
    this.notifyLoadState();

    this.disposeOriginalMaterials();
    this.clearGroup(this.roomGroup);
    this.clearGroup(this.contactShadowGroup);
    this.clearGroup(this.wireframeOverlayGroup);
    this.clearGroup(this.pointCloudGroup);
    this.clearHighlight();
    this.semanticNodes.clear();
    this.ceilingNodes = [];
    this.wallNodes = [];
    this.wallNodeById.clear();
    this.wallAttachments.clear();
    this.wireframeWallIdMap.clear();
    this.windowSkyMaterials = [];
    this.lampBulbMaterials = [];
    this.lampFixturePositions = [];
    this.lampPointLightCount = 0;
    this.floorMeshes = [];
    this.roomMeshes = [];
    this.clearGroup(this.snapDotsGroup);

    this.rebuildLighting();
    this.rebuildContactShadows();
    this.rebuildMeasurementMeshes();
    this.rebuildSnapDots();

    const attachToWall = (wallId: string, obj: THREE.Object3D) => {
      const list = this.wallAttachments.get(wallId) ?? [];
      if (!list.includes(obj)) {
        list.push(obj);
        this.wallAttachments.set(wallId, list);
      }
    };

    const loader = new GLTFLoader();
    try {
      const gltf = await loader.loadAsync(params.glbUrl);
      if (this.disposed || token !== this.loadToken) return;

      this.stageGroup.visible = false;
      this.roomGroup.add(gltf.scene);
      gltf.scene.updateMatrixWorld(true);

      const maxAniso = this.renderer?.capabilities.getMaxAnisotropy() ?? 8;
      let meshCount = 0;
      let vertexCount = 0;
      let triangleCount = 0;

      const openingToWallId = new Map<string, string>();
      (this.measurements?.openings ?? []).forEach((op) => {
        openingToWallId.set(op.opening_id, op.wall_id);
        openingToWallId.set(op.mesh_node_name, op.wall_id);
      });

      const fixtureCandidateNodes: THREE.Object3D[] = [];
      const bulbPositions: Vec3[] = [];
      const tmpBox = new THREE.Box3();
      const tmpCenter = new THREE.Vector3();

      // Index semantic nodes per CONTRACTS.md Section 3.2 and bind trims/curtains/openings to parent walls
      gltf.scene.traverse((obj) => {
        const name = obj.name || '';
        if (!name) return;
        this.semanticNodes.set(name, obj);
        if (isCeilingCutawayFixture(name)) {
          this.ceilingNodes.push(obj);
          if (name.startsWith('fixture_pendant_')) {
            fixtureCandidateNodes.push(obj);
          }
        } else if (name.startsWith('fixture_lamp_')) {
          fixtureCandidateNodes.push(obj);
        } else if (name.startsWith('wall_')) {
          this.wallNodes.push(obj);
          this.wallNodeById.set(name, obj);
        } else {
          const parentWallId = extractWallIdFromAttachment(
            name,
            obj.userData?.wall_id,
            openingToWallId,
          );
          if (parentWallId) {
            attachToWall(parentWallId, obj);
          }
        }
      });

      gltf.scene.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh)) return;
        meshCount += 1;

        const semanticName = this.findSemanticAncestorName(obj);
        obj.userData.semanticName = semanticName;

        const isCeiling = semanticName === 'ceiling' || semanticName.startsWith('ceiling_');
        const isFloor = semanticName === 'floor' || semanticName.startsWith('floor_');
        const isWindow = semanticName.startsWith('window_');
        const isFurniture = semanticName.startsWith('furniture_');
        const isFixture = semanticName.startsWith('fixture_');
        const meshNameLower = (obj.name || '').toLowerCase();

        if (isFloor) {
          this.floorMeshes.push(obj);
        }
        this.roomMeshes.push(obj);

        const posAttr = obj.geometry.getAttribute('position');
        if (posAttr) {
          vertexCount += posAttr.count;
        }
        if (obj.geometry.index) {
          triangleCount += Math.round(obj.geometry.index.count / 3);
        } else if (posAttr) {
          triangleCount += Math.round(posAttr.count / 3);
        }

        let isLampBulbMesh =
          meshNameLower.includes('interior_lamp_bulb') || meshNameLower.includes('lamp_bulb');

        // Ensure aoMap receives uv1 if glTF packed single uv channel
        if (
          !obj.geometry.getAttribute('uv1') &&
          obj.geometry.getAttribute('uv')
        ) {
          obj.geometry.setAttribute('uv1', obj.geometry.getAttribute('uv'));
        }

        const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
        materials.forEach((mat) => {
          if (mat instanceof THREE.MeshStandardMaterial) {
            const textures = [
              mat.map,
              mat.normalMap,
              mat.roughnessMap,
              mat.metalnessMap,
              mat.aoMap,
              mat.emissiveMap,
            ];
            textures.forEach((tex) => {
              if (tex) {
                tex.anisotropy = maxAniso;
                tex.needsUpdate = true;
              }
            });

            const matNameLower = (mat.name || '').toLowerCase();
            const isLampBulb =
              matNameLower.includes('interior_lamp_bulb') ||
              meshNameLower.includes('interior_lamp_bulb') ||
              meshNameLower.includes('lamp_bulb');
            const isGlass =
              isWindow &&
              (matNameLower.includes('glass') || (mat.transparent && mat.opacity < 0.9));
            const isSky =
              !isLampBulb &&
              (matNameLower.includes('window_sky') ||
                matNameLower.includes('sky_daylight') ||
                meshNameLower.includes('window_sky') ||
                (isWindow &&
                  !isGlass &&
                  mat.emissive.r + mat.emissive.g + mat.emissive.b > 0.05));

            if (isLampBulb) {
              isLampBulbMesh = true;
              mat.roughness = 0.28;
              mat.metalness = 0.0;
              mat.envMapIntensity = 0.4;
              if (!this.lampBulbMaterials.includes(mat)) {
                this.lampBulbMaterials.push(mat);
              }
            } else if (isSky) {
              mat.transparent = false;
              mat.opacity = 1.0;
              mat.depthWrite = true;
              mat.side = THREE.FrontSide;
              mat.roughness = 0.95;
              mat.metalness = 0.0;
              mat.envMapIntensity = 0.1;
              if (!this.windowSkyMaterials.includes(mat)) {
                this.windowSkyMaterials.push(mat);
              }
            } else if (isGlass) {
              mat.transparent = true;
              mat.opacity = Math.min(mat.opacity, 0.34);
              mat.depthWrite = false;
              mat.side = THREE.FrontSide;
              mat.roughness = 0.06;
              mat.metalness = 0.12;
              mat.envMapIntensity = 1.5;
            } else if (isWindow) {
              // Window casing, mullions, and sill stay solid opaque architectural trim
              mat.envMapIntensity = 0.28;
            } else if (isCeiling) {
              mat.envMapIntensity = 0.22;
            } else if (isFloor) {
              mat.envMapIntensity = 0.58;
            } else if (isFurniture || isFixture) {
              mat.envMapIntensity = 0.64;
            } else {
              mat.envMapIntensity = 0.24;
            }
            mat.needsUpdate = true;
          }
        });

        const castShadow = !isWindow && !isFloor && !isLampBulbMesh;
        const receiveShadow = !isWindow && !isLampBulbMesh;
        obj.castShadow = castShadow;
        obj.receiveShadow = receiveShadow;

        if (isLampBulbMesh) {
          tmpBox.setFromObject(obj);
          if (!tmpBox.isEmpty()) {
            tmpBox.getCenter(tmpCenter);
            bulbPositions.push([tmpCenter.x, tmpCenter.y, tmpCenter.z]);
          }
        }

        this.originalMaterials.set(obj, {
          material: obj.material,
          castShadow,
          receiveShadow,
        });
      });

      // Deduplicate nearby lamp/bulb positions so each physical fixture spawns one soft warm PointLight
      const rawLampPositions: Vec3[] =
        bulbPositions.length > 0
          ? bulbPositions
          : fixtureCandidateNodes
              .map((node) => {
                tmpBox.setFromObject(node);
                if (tmpBox.isEmpty()) return null;
                tmpBox.getCenter(tmpCenter);
                return [tmpCenter.x, tmpCenter.y, tmpCenter.z] as Vec3;
              })
              .filter((p): p is Vec3 => p !== null);

      const dedupedLampPositions: Vec3[] = [];
      for (const pos of rawLampPositions) {
        const tooClose = dedupedLampPositions.some(
          (other) => Math.hypot(pos[0] - other[0], pos[1] - other[1], pos[2] - other[2]) < 0.35,
        );
        if (!tooClose) dedupedLampPositions.push(pos);
      }
      this.lampFixturePositions = dedupedLampPositions;

      // Rebuild lighting now that GLB lamp fixture positions and bulb materials are indexed
      this.rebuildLighting();

      this.meshCount = meshCount;
      this.vertexCount = vertexCount;
      this.triangleCount = triangleCount;
      this.glbLoaded = true;

      this.buildWireframeOverlay();
      this.applyRenderMode();
      this.frameCameraForMode(this.cameraMode, false);
      this.updateCeilingVisibility();
      this.notifyLoadState();

      if (this.renderMode === 'pointcloud') {
        void this.ensurePointCloudLoaded();
      }
    } catch (err) {
      if (this.disposed || token !== this.loadToken) return;
      this.stageGroup.visible = true;
      this.webglError =
        err instanceof Error ? `Failed to load 3D model: ${err.message}` : 'Failed to load room.glb.';
      this.notifyLoadState();
    }
  }

  public clearSession(): void {
    this.loadToken += 1;
    this.stopGuidedTour();
    this.sessionId = null;
    this.plyUrl = null;
    this.measurements = null;
    this.annotations = [];
    this.photoFrames = [];
    this.snapCandidates = [];
    this.heroViewpoints = [];
    this.pendingPointA = null;
    this.selectedEntity = null;
    this.glbLoaded = false;
    this.plyLoaded = false;
    this.webglError = null;
    this.meshCount = 0;
    this.vertexCount = 0;
    this.triangleCount = 0;

    this.disposeOriginalMaterials();
    this.clearGroup(this.roomGroup);
    this.clearGroup(this.contactShadowGroup);
    this.clearGroup(this.wireframeOverlayGroup);
    this.clearGroup(this.pointCloudGroup);
    this.clearGroup(this.measureGroup);
    this.clearGroup(this.snapDotsGroup);
    this.clearHighlight();
    this.semanticNodes.clear();
    this.ceilingNodes = [];
    this.wallNodes = [];
    this.wallNodeById.clear();
    this.wallAttachments.clear();
    this.wireframeWallIdMap.clear();
    this.windowSkyMaterials = [];
    this.lampBulbMaterials = [];
    this.lampFixturePositions = [];
    this.lampPointLightCount = 0;
    this.floorMeshes = [];
    this.roomMeshes = [];

    this.stageGroup.visible = true;
    this.rebuildLighting();
    this.notifyLoadState();
  }

  private findSemanticAncestorName(obj: THREE.Object3D): string {
    let curr: THREE.Object3D | null = obj;
    while (curr) {
      const n = curr.name || '';
      if (
        n === 'floor' ||
        n.startsWith('floor_') ||
        n === 'ceiling' ||
        n.startsWith('ceiling_') ||
        n.startsWith('wall_') ||
        n.startsWith('window_') ||
        n.startsWith('door_') ||
        n.startsWith('furniture_') ||
        n.startsWith('fixture_') ||
        n.startsWith('trim_')
      ) {
        return n;
      }
      curr = curr.parent;
    }
    return obj.name || 'room';
  }

  private buildWireframeOverlay(): void {
    this.clearGroup(this.wireframeOverlayGroup);
    this.wireframeWallIdMap.clear();
    const openingToWallId = new Map<string, string>();
    (this.measurements?.openings ?? []).forEach((op) => {
      openingToWallId.set(op.opening_id, op.wall_id);
      openingToWallId.set(op.mesh_node_name, op.wall_id);
    });

    this.roomMeshes.forEach((mesh) => {
      const sem = String(mesh.userData.semanticName || '');
      const edges = new THREE.EdgesGeometry(mesh.geometry, 24);
      const lineMat = new THREE.LineBasicMaterial({
        color: sem.startsWith('furniture_') || sem.startsWith('fixture_') ? '#e6a84c' : '#cbd5e1',
        transparent: true,
        opacity: 0.72,
      });
      const lines = new THREE.LineSegments(edges, lineMat);
      mesh.updateWorldMatrix(true, false);
      lines.applyMatrix4(mesh.matrixWorld);
      lines.userData.semanticName = sem;

      if (sem.startsWith('wall_')) {
        this.wireframeWallIdMap.set(lines, sem);
      } else {
        const ownerWall = extractWallIdFromAttachment(
          sem,
          mesh.userData?.wall_id ?? mesh.parent?.userData?.wall_id,
          openingToWallId,
        );
        if (ownerWall) {
          this.wireframeWallIdMap.set(lines, ownerWall);
        }
      }

      this.wireframeOverlayGroup.add(lines);
    });
    this.wireframeOverlayGroup.visible = this.renderMode === 'wireframe';
  }

  private async ensurePointCloudLoaded(): Promise<void> {
    if (this.plyLoaded || this.plyLoading) return;
    this.plyLoading = true;
    const token = this.loadToken;
    this.clearGroup(this.pointCloudGroup);

    try {
      if (this.plyUrl) {
        const loader = new PLYLoader();
        const geometry = await loader.loadAsync(this.plyUrl);
        if (this.disposed || token !== this.loadToken) return;
        const hasColor = Boolean(geometry.getAttribute('color'));
        const spriteTex = this.getPointSpriteTexture();
        const mat = new THREE.PointsMaterial({
          size: 0.022,
          sizeAttenuation: true,
          vertexColors: hasColor,
          color: hasColor ? 0xffffff : 0xe6a84c,
          map: spriteTex ?? undefined,
          transparent: Boolean(spriteTex),
          alphaTest: spriteTex ? 0.15 : 0,
        });
        const points = new THREE.Points(geometry, mat);
        points.name = 'room_pointcloud';
        this.pointCloudGroup.add(points);
        this.plyLoaded = true;
        this.notifyLoadState();
        this.pointCloudGroup.visible = this.renderMode === 'pointcloud';
        return;
      }
    } catch {
      // Fall back to vertex sampling from loaded GLB so Point Cloud mode still works gracefully
    } finally {
      this.plyLoading = false;
    }

    if (this.roomMeshes.length > 0 && token === this.loadToken) {
      const positions: number[] = [];
      const colors: number[] = [];
      const tmpV = new THREE.Vector3();
      const tmpC = new THREE.Color('#d8d3c9');
      this.roomMeshes.forEach((mesh) => {
        const pos = mesh.geometry.getAttribute('position');
        if (!pos) return;
        mesh.updateWorldMatrix(true, false);
        const step = Math.max(1, Math.floor(pos.count / 1200));
        const sem = String(mesh.userData.semanticName || '');
        if (sem.startsWith('wall_')) tmpC.set('#d6cfc4');
        else if (sem.startsWith('floor')) tmpC.set('#9c7b58');
        else if (sem.startsWith('furniture_')) tmpC.set('#e6a84c');
        else if (sem.startsWith('window_')) tmpC.set('#93c5fd');
        else tmpC.set('#cbd5e1');

        for (let i = 0; i < pos.count; i += step) {
          tmpV.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
          positions.push(tmpV.x, tmpV.y, tmpV.z);
          colors.push(tmpC.r, tmpC.g, tmpC.b);
        }
      });
      const fallbackGeo = new THREE.BufferGeometry();
      fallbackGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      fallbackGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      const spriteTex = this.getPointSpriteTexture();
      const points = new THREE.Points(
        fallbackGeo,
        new THREE.PointsMaterial({
          size: 0.026,
          sizeAttenuation: true,
          vertexColors: true,
          map: spriteTex ?? undefined,
          transparent: Boolean(spriteTex),
          alphaTest: spriteTex ? 0.15 : 0,
        }),
      );
      this.pointCloudGroup.add(points);
      this.plyLoaded = true;
      this.pointCloudGroup.visible = this.renderMode === 'pointcloud';
      this.notifyLoadState();
    }
  }

  public setRenderMode(mode: RenderMode): void {
    this.renderMode = mode;
    if (mode === 'pointcloud') {
      void this.ensurePointCloudLoaded();
    }
    this.applyRenderMode();
  }

  private applyRenderMode(): void {
    const isPC = this.renderMode === 'pointcloud';
    const isWire = this.renderMode === 'wireframe';

    this.roomGroup.visible = !isPC;
    this.contactShadowGroup.visible = this.renderMode === 'pbr' || this.renderMode === 'clay';
    this.pointCloudGroup.visible = isPC;
    this.wireframeOverlayGroup.visible = isWire;

    this.roomMeshes.forEach((mesh) => {
      const rec = this.originalMaterials.get(mesh);
      if (!rec) return;

      if (this.renderMode === 'pbr') {
        mesh.material = rec.material;
        mesh.castShadow = rec.castShadow;
        mesh.receiveShadow = rec.receiveShadow;
      } else if (this.renderMode === 'clay') {
        mesh.material = this.sharedClayMaterial;
        mesh.castShadow = rec.castShadow;
        mesh.receiveShadow = true;
      } else if (this.renderMode === 'depth') {
        mesh.material = this.sharedDepthMaterial;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
      } else if (this.renderMode === 'wireframe') {
        mesh.material = this.sharedWireframeShellMaterial;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
      }
    });

    this.updateCeilingVisibility();
  }

  public setLighting(preset: LightingAtmosphere): void {
    this.lighting = preset;
    this.rebuildLighting();
  }

  public setExposure(exposure: number): void {
    const clamped = Math.min(1.8, Math.max(0.6, exposure));
    this.exposure = clamped;
    if (this.renderer) {
      this.renderer.toneMappingExposure = clamped;
    }
  }

  public setFovDeg(fovDeg: number): void {
    const clamped = clampArchitecturalFov(fovDeg);
    this.fovDeg = clamped;
    if (this.cameraMode === 'fpv' || this.cameraMode === 'dollhouse') {
      this.perspectiveCamera.fov = clamped;
      this.perspectiveCamera.updateProjectionMatrix();
    }
  }

  public captureSnapshotDataUrl(): string | null {
    if (!this.renderer || this.disposed) return null;
    try {
      const prevReticle = this.reticleGroup.visible;
      this.reticleGroup.visible = false;
      this.renderer.render(this.scene, this.activeCamera);
      const dataUrl = this.renderer.domElement.toDataURL('image/png');
      this.reticleGroup.visible = prevReticle;
      return dataUrl && dataUrl.startsWith('data:image/png') ? dataUrl : null;
    } catch {
      return null;
    }
  }

  public setGyroEnabled(enabled: boolean): void {
    this.gyroEnabled = enabled;
    this.gyroBaseline = null;
    this.gyroDeltaYaw = 0;
    this.gyroDeltaPitch = 0;
    this.gyroBaseYaw = this.fpvTargetYaw;
    this.gyroBasePitch = this.fpvTargetPitch;

    if (typeof window === 'undefined') return;
    if (enabled && !this.gyroHandlerAttached) {
      window.addEventListener('deviceorientation', this.onDeviceOrientation, true);
      this.gyroHandlerAttached = true;
    } else if (!enabled && this.gyroHandlerAttached) {
      window.removeEventListener('deviceorientation', this.onDeviceOrientation, true);
      this.gyroHandlerAttached = false;
    }
  }

  private onDeviceOrientation = (e: DeviceOrientationEvent): void => {
    if (!this.gyroEnabled || this.cameraMode !== 'fpv' || this.tourActive) return;
    if (e.alpha === null || e.beta === null || e.gamma === null) return;

    if (!this.gyroBaseline) {
      this.gyroBaseline = { alpha: e.alpha, beta: e.beta, gamma: e.gamma };
      this.gyroBaseYaw = this.fpvTargetYaw;
      this.gyroBasePitch = this.fpvTargetPitch;
      this.gyroDeltaYaw = 0;
      this.gyroDeltaPitch = 0;
      return;
    }

    // Wrap shortest yaw delta across 0/360 degree boundary
    const rawYawDelta = ((e.alpha - this.gyroBaseline.alpha + 540) % 360) - 180;
    const rawPitchDelta = e.beta - this.gyroBaseline.beta;

    // Smooth low-pass filter so handheld jitter never shakes the architectural view
    const smooth = 0.18;
    this.gyroDeltaYaw += (rawYawDelta - this.gyroDeltaYaw) * smooth;
    this.gyroDeltaPitch += (rawPitchDelta - this.gyroDeltaPitch) * smooth;

    this.fpvTargetYaw = this.gyroBaseYaw + THREE.MathUtils.degToRad(this.gyroDeltaYaw);
    this.fpvTargetPitch = Math.max(
      -1.25,
      Math.min(1.25, this.gyroBasePitch + THREE.MathUtils.degToRad(this.gyroDeltaPitch * 0.85)),
    );
  };

  public setCeilingCutaway(enabled: boolean): void {
    this.ceilingCutaway = enabled;
    this.updateCeilingVisibility();
  }

  public setShowWallLabels(show: boolean): void {
    this.showWallLabels = show;
  }

  public setUnitSystem(unit: UnitSystem): void {
    this.unitSystem = unit;
  }

  public setMeasureActive(active: boolean): void {
    this.measureActive = active;
    if (!active) {
      this.pendingPointA = null;
      this.hoverPoint = null;
      this.activeTouchMeasurePointerId = null;
      this.lastTouchReticleVisible = false;
      this.reticleGroup.visible = false;
      this.callbacks.onPendingPointChange?.(null);
      this.callbacks.onTouchReticleChange?.(null);
      this.rebuildMeasurementMeshes();
    }
    this.updateSnapDotsVisibility();
    if (this.renderer) {
      this.renderer.domElement.style.cursor = active ? 'crosshair' : 'grab';
    }
  }

  public setSnapToCorners(enabled: boolean): void {
    this.snapToCorners = enabled;
    this.updateSnapDotsVisibility();
  }

  public cancelPendingMeasurement(): void {
    this.pendingPointA = null;
    this.callbacks.onPendingPointChange?.(null);
    this.rebuildMeasurementMeshes();
  }

  public setAnnotations(annotations: MeasurementAnnotation[]): void {
    this.annotations = annotations;
    this.rebuildMeasurementMeshes();
  }

  private rebuildMeasurementMeshes(): void {
    this.clearGroup(this.measureGroup);

    const addLineAndEndpoints = (a: Vec3, b: Vec3, colorHex: string, radius = 0.022) => {
      const va = new THREE.Vector3(...a);
      const vb = new THREE.Vector3(...b);
      const dist = va.distanceTo(vb);

      const sphereGeo = new THREE.SphereGeometry(radius * 1.45, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({ color: colorHex, depthTest: false });
      const sa = new THREE.Mesh(sphereGeo, sphereMat);
      sa.position.copy(va);
      sa.renderOrder = 10;
      const sb = new THREE.Mesh(sphereGeo, sphereMat);
      sb.position.copy(vb);
      sb.renderOrder = 10;
      this.measureGroup.add(sa, sb);

      if (dist > 0.005) {
        const dir = vb.clone().sub(va).normalize();
        const cylGeo = new THREE.CylinderGeometry(radius * 0.42, radius * 0.42, dist, 10);
        const cylMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          depthTest: false,
          transparent: true,
          opacity: 0.94,
        });
        const cyl = new THREE.Mesh(cylGeo, cylMat);
        cyl.position.copy(va).addScaledVector(dir, dist * 0.5);
        cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
        cyl.renderOrder = 9;
        this.measureGroup.add(cyl);
      }
    };

    this.annotations.forEach((ann) => {
      addLineAndEndpoints(ann.snapped_point_a, ann.snapped_point_b, '#e6a84c', 0.02);
    });

    if (this.pendingPointA) {
      const sa = new THREE.Mesh(
        new THREE.SphereGeometry(0.032, 16, 16),
        new THREE.MeshBasicMaterial({ color: '#f5efe6', depthTest: false }),
      );
      sa.position.set(...this.pendingPointA);
      sa.renderOrder = 11;
      this.measureGroup.add(sa);

      if (this.hoverPoint) {
        addLineAndEndpoints(this.pendingPointA, this.hoverPoint, '#f5efe6', 0.015);
      }
    }
  }

  public setCameraMode(mode: CameraMode): void {
    if (this.cameraMode === mode) return;
    this.stopGuidedTour();
    this.cameraMode = mode;
    this.updateControlsMode();
    // Snap instantly when entering Photo Match so Split Wipe aligns pixel-for-pixel on frame 1
    this.frameCameraForMode(mode, mode !== 'photo');
    this.updateCeilingVisibility();
  }

  public startGuidedTour(): boolean {
    if (!this.glbLoaded) return false;
    if (this.heroViewpoints.length === 0) {
      this.heroViewpoints = computeHeroFpvViewpoints(this.measurements, EYE_HEIGHT_M);
    }
    if (this.heroViewpoints.length === 0) return false;

    this.cameraAnim = null;
    if (this.cameraMode !== 'fpv') {
      this.cameraMode = 'fpv';
      this.updateControlsMode();
      this.updateCeilingVisibility();
    }

    this.tourActive = true;
    this.tourIndex = 0;
    this.tourPhaseStart = performance.now();

    const first = this.heroViewpoints[0];
    this.tourFromPos.copy(this.perspectiveCamera.position);
    const curDir = new THREE.Vector3(0, 0, -1).applyQuaternion(this.perspectiveCamera.quaternion);
    this.tourFromTarget.copy(this.perspectiveCamera.position).addScaledVector(curDir, 2.5);
    this.tourToPos.set(...first.position);
    this.tourToTarget.set(...first.lookTarget);

    this.callbacks.onTourStateChange?.(true);
    return true;
  }

  public stopGuidedTour(): void {
    if (!this.tourActive) return;
    this.tourActive = false;
    // Sync FPV orientation to current camera pose so user can seamlessly continue looking/walking
    this.fpvPos.copy(this.perspectiveCamera.position);
    this.fpvTargetPos.copy(this.perspectiveCamera.position);
    const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(this.perspectiveCamera.quaternion).normalize();
    this.fpvYaw = Math.atan2(-dir.x, -dir.z);
    this.fpvTargetYaw = this.fpvYaw;
    this.fpvPitch = Math.asin(Math.max(-1, Math.min(1, dir.y)));
    this.fpvTargetPitch = this.fpvPitch;
    this.callbacks.onTourStateChange?.(false);
  }

  public isTourActive(): boolean {
    return this.tourActive;
  }

  private updateControlsMode(): void {
    if (this.cameraMode === 'topdown') {
      this.activeCamera = this.orthoCamera;
      if (this.orbitControls) {
        this.orbitControls.enabled = false;
      }
    } else if (this.cameraMode === 'dollhouse') {
      this.activeCamera = this.perspectiveCamera;
      if (this.orbitControls) {
        this.orbitControls.enabled = true;
        this.orbitControls.enableRotate = true;
        this.orbitControls.enablePan = true;
        this.orbitControls.enableZoom = true;
        this.orbitControls.maxPolarAngle = Math.PI * 0.495;
      }
    } else {
      this.activeCamera = this.perspectiveCamera;
      if (this.orbitControls) {
        this.orbitControls.enabled = false;
      }
    }
  }

  private frameCameraForMode(mode: CameraMode, animate: boolean): void {
    const polygon = this.measurements?.floor_polygon_xz ?? [];
    const bounds = polygonBoundsXZ(polygon);
    const ceilH = this.measurements?.summary.ceiling_height_m ?? 2.8;

    if (mode === 'topdown') {
      const span = Math.max(bounds.width, bounds.depth) * 1.28;
      const w = Math.max(1, this.container.clientWidth || 1280);
      const h = Math.max(1, this.container.clientHeight || 720);
      const aspect = w / h;
      if (aspect >= 1) {
        this.orthoCamera.top = span * 0.5;
        this.orthoCamera.bottom = -span * 0.5;
        this.orthoCamera.left = -span * 0.5 * aspect;
        this.orthoCamera.right = span * 0.5 * aspect;
      } else {
        this.orthoCamera.left = -span * 0.5;
        this.orthoCamera.right = span * 0.5;
        this.orthoCamera.top = (span * 0.5) / aspect;
        this.orthoCamera.bottom = (-span * 0.5) / aspect;
      }
      this.orthoCamera.position.set(bounds.centerX, ceilH + 10, bounds.centerZ);
      this.orthoCamera.up.set(0, 0, -1);
      this.orthoCamera.lookAt(bounds.centerX, 0, bounds.centerZ);
      this.orthoCamera.updateProjectionMatrix();
      this.cameraAnim = null;
      return;
    }

    if (mode === 'dollhouse') {
      const dist = Math.max(bounds.width, bounds.depth) * 1.22;
      const endPos = new THREE.Vector3(
        bounds.centerX + dist * 0.72,
        ceilH + dist * 0.62,
        bounds.centerZ + dist * 0.82,
      );
      const endTarget = new THREE.Vector3(bounds.centerX, ceilH * 0.36, bounds.centerZ);
      if (animate) {
        this.startCameraAnim(endPos, endTarget, 52, 420);
      } else {
        this.perspectiveCamera.position.copy(endPos);
        this.perspectiveCamera.fov = 52;
        this.perspectiveCamera.updateProjectionMatrix();
        this.perspectiveCamera.lookAt(endTarget);
        if (this.orbitControls) {
          this.orbitControls.target.copy(endTarget);
          this.orbitControls.update();
        }
      }
      return;
    }

    if (mode === 'fpv') {
      if (this.heroViewpoints.length === 0) {
        this.heroViewpoints = computeHeroFpvViewpoints(this.measurements, EYE_HEIGHT_M);
      }
      const hero = this.heroViewpoints[0];
      const targetPos = new THREE.Vector3(...hero.position);
      const lookTarget = new THREE.Vector3(...hero.lookTarget);

      this.fpvTargetPos.copy(targetPos);
      this.fpvPos.copy(targetPos);

      const dir = lookTarget.clone().sub(targetPos).normalize();
      this.fpvTargetYaw = Math.atan2(-dir.x, -dir.z);
      this.fpvTargetPitch = Math.max(-0.45, Math.min(0.35, Math.asin(Math.max(-1, Math.min(1, dir.y)))));
      this.fpvYaw = this.fpvTargetYaw;
      this.fpvPitch = this.fpvTargetPitch;

      const forwardLook = targetPos.clone().add(this.getFpvForward());
      if (animate) {
        this.startCameraAnim(targetPos, forwardLook, this.fovDeg, 440);
      } else {
        this.perspectiveCamera.position.copy(targetPos);
        this.perspectiveCamera.fov = this.fovDeg;
        this.perspectiveCamera.updateProjectionMatrix();
        this.perspectiveCamera.lookAt(forwardLook);
      }
      return;
    }

    if (mode === 'photo') {
      const frame =
        this.photoFrames.find((f) => f.frame_id === this.activePhotoFrameId) ?? this.photoFrames[0];
      if (frame) {
        this.applyPhotoFrameCamera(frame, animate);
      }
    }
  }

  public setPhotoFrames(frames: CameraViewFrame[]): void {
    this.photoFrames = frames;
    if (!this.activePhotoFrameId && frames.length > 0) {
      this.activePhotoFrameId = frames[0].frame_id;
    }
  }

  public setPhotoFrame(frameId: string | null): void {
    this.stopGuidedTour();
    this.activePhotoFrameId = frameId;
    if (!frameId) return;
    const frame = this.photoFrames.find((f) => f.frame_id === frameId);
    if (frame) {
      const enteringPhoto = this.cameraMode !== 'photo';
      if (enteringPhoto) {
        this.cameraMode = 'photo';
        this.updateControlsMode();
      }
      // Snap immediately when entering Photo Match (cancelling any cameraAnim); slerp only when changing shots while already in Photo Match
      this.applyPhotoFrameCamera(frame, !enteringPhoto);
      this.updateCeilingVisibility();
    }
  }

  public setPhotoFitMode(fitMode: 'cover' | 'contain'): void {
    this.photoFitMode = fitMode;
    if (this.cameraMode === 'photo') {
      const frame =
        this.photoFrames.find((f) => f.frame_id === this.activePhotoFrameId) ?? this.photoFrames[0];
      if (frame) {
        this.applyPhotoFrameCamera(frame, false);
      }
    }
  }

  private getPhotoFovDeg(frame: CameraViewFrame, vpAspect: number): number {
    return this.photoFitMode === 'contain'
      ? computeContainedVerticalFovDeg(frame.intrinsics, vpAspect)
      : computeMatchedVerticalFovDeg(frame.intrinsics, vpAspect);
  }

  private applyPhotoFrameCamera(frame: CameraViewFrame, animate: boolean): void {
    const parsed = parsePoseC2W(frame.pose_c2w_4x4, 2.5);
    const vpAspect =
      (this.container.clientWidth || 1280) / Math.max(1, this.container.clientHeight || 720);
    const fovDeg = this.getPhotoFovDeg(frame, vpAspect);
    if (animate) {
      this.startCameraAnim(parsed.position, parsed.lookTarget, fovDeg, 450, parsed.quaternion);
    } else {
      this.cameraAnim = null;
      this.perspectiveCamera.position.copy(parsed.position);
      this.perspectiveCamera.aspect = vpAspect;
      this.perspectiveCamera.fov = fovDeg;
      this.perspectiveCamera.updateProjectionMatrix();
      this.perspectiveCamera.quaternion.copy(parsed.quaternion);
      this.perspectiveCamera.updateMatrixWorld(true);
    }
  }

  private startCameraAnim(
    endPos: THREE.Vector3,
    endTarget: THREE.Vector3,
    endFov: number,
    durationMs: number,
    endQuaternion?: THREE.Quaternion,
  ): void {
    const currentTarget = new THREE.Vector3();
    if (this.orbitControls && this.orbitControls.enabled) {
      currentTarget.copy(this.orbitControls.target);
    } else {
      const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(this.perspectiveCamera.quaternion);
      currentTarget.copy(this.perspectiveCamera.position).addScaledVector(dir, 2.5);
    }
    this.cameraAnim = {
      startTime: performance.now(),
      durationMs,
      startPos: this.perspectiveCamera.position.clone(),
      endPos: endPos.clone(),
      startTarget: currentTarget,
      endTarget: endTarget.clone(),
      startFov: this.perspectiveCamera.fov,
      endFov,
      startQuaternion: endQuaternion ? this.perspectiveCamera.quaternion.clone() : undefined,
      endQuaternion: endQuaternion ? endQuaternion.clone() : undefined,
    };
  }

  public teleportTo(x: number, z: number): void {
    this.stopGuidedTour();
    const polygon = this.measurements?.floor_polygon_xz ?? [];
    const clamped =
      polygon.length >= 3 ? clampPointInsidePolygonXZ(x, z, polygon, FPV_WALL_MARGIN_M) : ([x, z] as Vec2);
    if (this.cameraMode !== 'fpv') {
      this.cameraMode = 'fpv';
      this.updateControlsMode();
      this.updateCeilingVisibility();
    }
    this.fpvTargetPos.set(clamped[0], EYE_HEIGHT_M, clamped[1]);
    const forward = this.getFpvForward();
    const target = this.fpvTargetPos.clone().addScaledVector(forward, 2.5);
    this.startCameraAnim(this.fpvTargetPos, target, this.fovDeg, 340);
  }

  public stepMove(forwardAmount: number, rightAmount: number): void {
    this.stopGuidedTour();
    if (this.cameraMode !== 'fpv') {
      this.setCameraMode('fpv');
    }
    this.moveFpvRelative(forwardAmount, rightAmount);
  }

  private moveFpvRelative(forwardAmount: number, rightAmount: number): void {
    const forward = new THREE.Vector3(-Math.sin(this.fpvTargetYaw), 0, -Math.cos(this.fpvTargetYaw));
    const right = new THREE.Vector3(Math.cos(this.fpvTargetYaw), 0, -Math.sin(this.fpvTargetYaw));
    const nextX = this.fpvTargetPos.x + forward.x * forwardAmount + right.x * rightAmount;
    const nextZ = this.fpvTargetPos.z + forward.z * forwardAmount + right.z * rightAmount;
    const polygon = this.measurements?.floor_polygon_xz ?? [];
    const clamped =
      polygon.length >= 3
        ? clampPointInsidePolygonXZ(nextX, nextZ, polygon, FPV_WALL_MARGIN_M)
        : ([nextX, nextZ] as Vec2);
    this.fpvTargetPos.x = clamped[0];
    this.fpvTargetPos.z = clamped[1];
  }

  private getFpvForward(): THREE.Vector3 {
    const cosPitch = Math.cos(this.fpvPitch);
    return new THREE.Vector3(
      -Math.sin(this.fpvYaw) * cosPitch,
      Math.sin(this.fpvPitch),
      -Math.cos(this.fpvYaw) * cosPitch,
    ).normalize();
  }

  public selectEntity(nodeName: string | null, focus = false): void {
    this.selectedEntity = nodeName;
    this.clearHighlight();
    if (!nodeName) return;
    const node = this.semanticNodes.get(nodeName);
    if (!node) return;

    this.highlightHelper = new THREE.BoxHelper(node, 0xe6a84c);
    this.scene.add(this.highlightHelper);

    if (focus) {
      const box = new THREE.Box3().setFromObject(node);
      if (!box.isEmpty()) {
        const center = box.getCenter(new THREE.Vector3());

        if (this.cameraMode === 'fpv') {
          const dirToCenter = new THREE.Vector3(center.x - this.fpvPos.x, 0, center.z - this.fpvPos.z);
          this.fpvTargetYaw = Math.atan2(-dirToCenter.x, -dirToCenter.z);
          this.fpvTargetPitch = Math.max(-0.5, Math.min(0.4, Math.atan2(center.y - EYE_HEIGHT_M, Math.max(0.5, dirToCenter.length()))));
        } else {
          if (this.cameraMode === 'topdown' || this.cameraMode === 'photo') {
            this.cameraMode = 'dollhouse';
            this.updateControlsMode();
          }
          const focusResult = computeFocusCameraPosition(
            {
              minX: box.min.x,
              minY: box.min.y,
              minZ: box.min.z,
              maxX: box.max.x,
              maxY: box.max.y,
              maxZ: box.max.z,
            },
            nodeName,
            this.measurements,
          );
          const endPos = new THREE.Vector3(...focusResult.camPos);
          const lookTarget = new THREE.Vector3(...focusResult.lookTarget);
          this.startCameraAnim(endPos, lookTarget, 50, 380);
        }
      }
    }
  }

  private clearHighlight(): void {
    if (this.highlightHelper) {
      this.scene.remove(this.highlightHelper);
      this.highlightHelper.dispose();
      this.highlightHelper = null;
    }
  }

  private updateCeilingVisibility(): void {
    let shouldHide = false;
    if (this.cameraMode === 'topdown') {
      shouldHide = true;
    } else if (this.cameraMode === 'dollhouse') {
      const ceilH = this.measurements?.summary.ceiling_height_m ?? 2.8;
      const lookingFromAbove = this.perspectiveCamera.position.y > ceilH * 0.85;
      shouldHide = this.ceilingCutaway || lookingFromAbove;
    } else if (this.cameraMode === 'fpv' || this.cameraMode === 'photo') {
      shouldHide = false;
    }

    this.ceilingHidden = shouldHide;
    this.ceilingNodes.forEach((node) => {
      node.visible = !shouldHide;
    });

    // Dynamically bind every wall's trim_wall_cap_{i}, trim_baseboard_{i}, and front-wall
    // window_* / door_* meshes to its parent wall's outward cutaway visibility in Dollhouse mode.
    const camPos = this.perspectiveCamera.position;
    const polygon = this.measurements?.floor_polygon_xz ?? [];
    const camOutside =
      polygon.length < 3 || !isPointInPolygonXZ(camPos.x, camPos.z, polygon);
    const cutawayWalls = new Set<string>();

    if (this.cameraMode === 'dollhouse' && this.ceilingCutaway && camOutside) {
      for (const wall of this.measurements?.walls ?? []) {
        if (isWallCutawayFacing(wall, [camPos.x, camPos.y, camPos.z])) {
          cutawayWalls.add(wall.wall_id);
          cutawayWalls.add(wall.mesh_node_name);
        }
      }
    }

    this.wallNodeById.forEach((node, wallId) => {
      node.visible = !cutawayWalls.has(wallId);
    });
    this.wallAttachments.forEach((attachments, wallId) => {
      const visible = !cutawayWalls.has(wallId);
      attachments.forEach((obj) => {
        obj.visible = visible;
      });
    });

    this.wireframeOverlayGroup.children.forEach((child) => {
      const sem = String(child.userData.semanticName || '');
      if (isCeilingCutawayFixture(sem)) {
        child.visible = !shouldHide;
        return;
      }
      const ownerWallId = this.wireframeWallIdMap.get(child);
      if (ownerWallId) {
        child.visible = !cutawayWalls.has(ownerWallId);
      } else {
        child.visible = true;
      }
    });

    this.updateSnapDotsVisibility();
  }

  private raycastRoom(clientX: number, clientY: number): THREE.Intersection | null {
    if (!this.renderer || this.roomMeshes.length === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.activeCamera);

    const targets = this.roomMeshes.filter((m) => {
      let node: THREE.Object3D | null = m;
      while (node) {
        if (!node.visible) return false;
        node = node.parent;
      }
      return true;
    });
    const hits = this.raycaster.intersectObjects(targets, false);
    return hits[0] ?? null;
  }

  private updateHoverMeasure(clientX: number, clientY: number): void {
    if (!this.measureActive) {
      this.reticleGroup.visible = false;
      return;
    }
    const hit = this.raycastRoom(clientX, clientY);
    if (!hit) {
      this.reticleGroup.visible = false;
      this.hoverPoint = null;
      return;
    }
    const raw: Vec3 = [hit.point.x, hit.point.y, hit.point.z];
    if (this.snapToCorners) {
      const snap = snapPointToCandidates(raw, this.snapCandidates, 0.18);
      this.hoverPoint = snap.snappedPoint;
      this.hoverSnapped = snap.snapped;
      this.hoverSnapLabel = snap.targetId;
    } else {
      this.hoverPoint = raw;
      this.hoverSnapped = false;
      this.hoverSnapLabel = null;
    }

    this.reticleGroup.position.set(...this.hoverPoint);
    this.reticleGroup.lookAt(this.activeCamera.position);
    const ring = this.reticleGroup.getObjectByName('reticle_ring') as THREE.Mesh | undefined;
    if (ring && ring.material instanceof THREE.MeshBasicMaterial) {
      ring.material.color.set(this.hoverSnapped ? '#e6a84c' : '#f5efe6');
    }
    this.reticleGroup.visible = true;

    if (this.pendingPointA) {
      this.rebuildMeasurementMeshes();
    }
  }

  private handleCanvasClick(clientX: number, clientY: number): void {
    const hit = this.raycastRoom(clientX, clientY);
    if (this.measureActive) {
      if (!hit) return;
      const raw: Vec3 = [hit.point.x, hit.point.y, hit.point.z];
      const snapped = this.snapToCorners
        ? snapPointToCandidates(raw, this.snapCandidates, 0.18).snappedPoint
        : raw;

      if (!this.pendingPointA) {
        this.pendingPointA = snapped;
        this.callbacks.onPendingPointChange?.(snapped);
        this.rebuildMeasurementMeshes();
      } else {
        const pointA = this.pendingPointA;
        this.pendingPointA = null;
        this.callbacks.onPendingPointChange?.(null);
        this.callbacks.onMeasurePick?.(pointA, snapped);
        this.rebuildMeasurementMeshes();
      }
      return;
    }

    if (!hit) {
      this.selectEntity(null, false);
      this.callbacks.onEntitySelect?.(null);
      return;
    }

    const semanticName = String(hit.object.userData.semanticName || '');
    if (this.cameraMode === 'fpv' && (semanticName === 'floor' || semanticName.startsWith('floor_'))) {
      this.teleportTo(hit.point.x, hit.point.z);
      return;
    }

    if (semanticName && semanticName !== 'room') {
      this.selectEntity(semanticName, false);
      this.callbacks.onEntitySelect?.(semanticName);
    }
  }

  private projectPointToScreen(point: Vec3): { x: number; y: number; visible: boolean } {
    if (!this.renderer) return { x: 0, y: 0, visible: false };
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    const v = new THREE.Vector3(point[0], point[1], point[2]).project(this.activeCamera);
    const visible = v.z >= -1 && v.z <= 1 && v.x >= -1.05 && v.x <= 1.05 && v.y >= -1.05 && v.y <= 1.05;
    return {
      x: (v.x * 0.5 + 0.5) * w,
      y: (-v.y * 0.5 + 0.5) * h,
      visible,
    };
  }

  private emitProjectedLabels(): void {
    if (!this.callbacks.onProjectedLabelsChange) return;
    const labels: ProjectedLabel[] = [];
    const vpWidth = Math.max(1, this.container.clientWidth || 1280);
    const vpHeight = Math.max(1, this.container.clientHeight || 720);
    const isNarrow = vpWidth < 640;
    const padX = isNarrow ? 36 : 48;
    const padY = 24;

    if (
      shouldShowFloatingWallLabels(this.cameraMode, this.showWallLabels, this.measureActive) &&
      this.measurements &&
      this.glbLoaded
    ) {
      const camPos = this.activeCamera.position;
      const candidates: Array<{
        wallId: string;
        text: string;
        subtext?: string;
        x: number;
        y: number;
        priority: number;
      }> = [];

      this.measurements.walls.forEach((wall) => {
        const mx = (wall.start_xz[0] + wall.end_xz[0]) * 0.5;
        const mz = (wall.start_xz[1] + wall.end_xz[1]) * 0.5;
        const my = Math.min(1.25, wall.height_m * 0.45);
        const proj = this.projectPointToScreen([mx, my, mz]);
        if (!proj.visible) return;

        // Check front-facing orientation: vector from wall midpoint toward camera dotted with inward normal
        const toCamX = camPos.x - mx;
        const toCamZ = camPos.z - mz;
        const toCamLen = Math.hypot(toCamX, toCamZ) || 1;
        const facingDot =
          (toCamX * wall.inward_normal[0] + toCamZ * wall.inward_normal[2]) / toCamLen;

        // On narrow screens, skip back-facing walls
        if (isNarrow && facingDot < 0.05) return;

        const centerBias =
          1 -
          Math.min(
            1,
            Math.hypot((proj.x - vpWidth * 0.5) / vpWidth, (proj.y - vpHeight * 0.5) / vpHeight),
          );
        const priority = Math.max(0, facingDot) * 2.0 + centerBias * 1.5 + Math.min(wall.length_m, 6) * 0.25;
        const clamped = clampProjectedLabel(proj.x, proj.y, vpWidth, vpHeight, padX, padY);
        candidates.push({
          wallId: wall.wall_id,
          text: formatLength(wall.length_m, this.unitSystem),
          subtext: isNarrow ? undefined : wall.wall_id.replace('_', ' ').toUpperCase(),
          x: clamped.x,
          y: clamped.y,
          priority,
        });
      });

      const selectedWalls = isNarrow
        ? candidates.sort((a, b) => b.priority - a.priority).slice(0, 3)
        : candidates;

      selectedWalls.forEach((w) => {
        labels.push({
          id: `lbl_${w.wallId}`,
          text: w.text,
          subtext: w.subtext,
          x: w.x,
          y: w.y,
          visible: true,
          kind: 'wall',
        });
      });
    }

    this.annotations.forEach((ann) => {
      const mid: Vec3 = [
        (ann.snapped_point_a[0] + ann.snapped_point_b[0]) * 0.5,
        (ann.snapped_point_a[1] + ann.snapped_point_b[1]) * 0.5 + 0.08,
        (ann.snapped_point_a[2] + ann.snapped_point_b[2]) * 0.5,
      ];
      const proj = this.projectPointToScreen(mid);
      if (proj.visible) {
        const clamped = clampProjectedLabel(proj.x, proj.y, vpWidth, vpHeight, padX, padY);
        labels.push({
          id: `ann_${ann.annotation_id}`,
          text: formatLength(ann.distance_m, this.unitSystem),
          subtext: formatUncertainty(ann.accuracy_bound_cm, this.unitSystem),
          x: clamped.x,
          y: clamped.y,
          visible: true,
          kind: 'measurement',
          snapped: ann.snapped_a || ann.snapped_b,
        });
      }
    });

    if (this.measureActive && this.hoverPoint && !this.lastTouchReticleVisible) {
      const proj = this.projectPointToScreen(this.hoverPoint);
      if (proj.visible) {
        const targetBadge = formatMeasureTargetBadge(
          this.hoverSnapped,
          this.hoverSnapLabel,
          this.snapCandidates,
        );
        const clamped = clampProjectedLabel(proj.x + 14, proj.y - 18, vpWidth, vpHeight, padX, padY);
        if (this.pendingPointA) {
          const d = Math.hypot(
            this.hoverPoint[0] - this.pendingPointA[0],
            this.hoverPoint[1] - this.pendingPointA[1],
            this.hoverPoint[2] - this.pendingPointA[2],
          );
          labels.push({
            id: 'lbl_pending',
            text: formatLength(d, this.unitSystem),
            subtext: targetBadge,
            x: clamped.x,
            y: clamped.y,
            visible: true,
            kind: 'pending',
            snapped: this.hoverSnapped,
          });
        } else if (this.hoverSnapped) {
          labels.push({
            id: 'lbl_snap_hint',
            text: targetBadge,
            x: clamped.x,
            y: clamped.y,
            visible: true,
            kind: 'snap',
            snapped: true,
          });
        }
      }
    }

    this.callbacks.onProjectedLabelsChange(labels);
  }

  private getEffectiveMeasureCoords(e: PointerEvent): { x: number; y: number } {
    if (this.measureActive && e.pointerType === 'touch') {
      return { x: e.clientX, y: Math.max(0, e.clientY - TOUCH_MEASURE_OFFSET_Y) };
    }
    return { x: e.clientX, y: e.clientY };
  }

  private buildReticlePayload(effX: number, effY: number): TouchReticlePayload {
    const rect = this.container.getBoundingClientRect();
    const targetLabel = formatMeasureTargetBadge(
      this.hoverSnapped,
      this.hoverSnapLabel,
      this.snapCandidates,
    );
    let distanceText: string | null = null;
    if (this.pendingPointA && this.hoverPoint) {
      const d = Math.hypot(
        this.hoverPoint[0] - this.pendingPointA[0],
        this.hoverPoint[1] - this.pendingPointA[1],
        this.hoverPoint[2] - this.pendingPointA[2],
      );
      distanceText = formatLength(d, this.unitSystem);
    }
    return {
      x: effX - rect.left,
      y: effY - rect.top,
      snapped: this.hoverSnapped,
      targetLabel,
      distanceText,
    };
  }

  private emitTouchReticle(e: PointerEvent, effX: number, effY: number): void {
    if (!this.callbacks.onTouchReticleChange) return;
    const isTouchDrag = e.pointerType === 'touch' && this.isPointerDown;
    const isMouseHover = e.pointerType !== 'touch' && Boolean(this.hoverPoint);
    if (!this.measureActive || (!isTouchDrag && !isMouseHover)) {
      this.lastTouchReticleVisible = false;
      this.callbacks.onTouchReticleChange(null);
      return;
    }
    this.lastTouchReticleVisible = true;
    this.callbacks.onTouchReticleChange(this.buildReticlePayload(effX, effY));
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.isPointerDown = true;
    this.pointerLastPos = { x: e.clientX, y: e.clientY };
    this.pointerMovedDist = 0;
    if (this.measureActive && e.pointerType === 'touch') {
      this.activeTouchMeasurePointerId = e.pointerId;
      const eff = this.getEffectiveMeasureCoords(e);
      this.updateHoverMeasure(eff.x, eff.y);
      this.emitTouchReticle(e, eff.x, eff.y);
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    const isTouchMeasureDrag =
      this.measureActive && e.pointerType === 'touch' && this.activeTouchMeasurePointerId === e.pointerId;
    if (e.target === this.renderer?.domElement || isTouchMeasureDrag) {
      const eff = this.getEffectiveMeasureCoords(e);
      this.updateHoverMeasure(eff.x, eff.y);
      if (isTouchMeasureDrag || (this.measureActive && e.pointerType !== 'touch')) {
        this.emitTouchReticle(e, eff.x, eff.y);
      }
    } else if (this.measureActive) {
      this.reticleGroup.visible = false;
      this.hoverPoint = null;
      this.lastTouchReticleVisible = false;
      this.callbacks.onTouchReticleChange?.(null);
    }
    if (!this.isPointerDown) return;

    const dx = e.clientX - this.pointerLastPos.x;
    const dy = e.clientY - this.pointerLastPos.y;
    this.pointerLastPos = { x: e.clientX, y: e.clientY };
    this.pointerMovedDist += Math.hypot(dx, dy);

    // During touch measure dragging, let the finger aim the offset reticle instead of spinning FPV camera
    if (isTouchMeasureDrag) return;

    if (this.cameraMode === 'fpv') {
      if (this.tourActive && this.pointerMovedDist > 5) {
        this.stopGuidedTour();
      }
      this.cameraAnim = null;
      this.fpvTargetYaw -= dx * 0.0045;
      this.fpvTargetPitch = Math.max(-1.38, Math.min(1.38, this.fpvTargetPitch - dy * 0.0042));
      if (this.gyroEnabled) {
        this.gyroBaseline = null;
      }
    }
  };

  private onPointerUp = (e: PointerEvent): void => {
    const isTouchMeasure =
      this.measureActive && e.pointerType === 'touch' && this.activeTouchMeasurePointerId === e.pointerId;
    if (isTouchMeasure) {
      const eff = this.getEffectiveMeasureCoords(e);
      this.handleCanvasClick(eff.x, eff.y);
      this.activeTouchMeasurePointerId = null;
      this.lastTouchReticleVisible = false;
      this.callbacks.onTouchReticleChange?.(null);
      this.isPointerDown = false;
      return;
    }
    if (this.isPointerDown && this.pointerMovedDist < 6) {
      this.handleCanvasClick(e.clientX, e.clientY);
    }
    this.isPointerDown = false;
  };

  private onPointerCancel = (): void => {
    this.isPointerDown = false;
    this.activeTouchMeasurePointerId = null;
    this.lastTouchReticleVisible = false;
    this.callbacks.onTouchReticleChange?.(null);
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.key === 'Escape') {
      if (this.tourActive) {
        this.stopGuidedTour();
        return;
      }
      if (this.measureActive && this.pendingPointA) {
        this.cancelPendingMeasurement();
        return;
      }
    }
    const lower = e.key.toLowerCase();
    if (
      this.tourActive &&
      (lower === 'w' ||
        lower === 'a' ||
        lower === 's' ||
        lower === 'd' ||
        lower === 'arrowup' ||
        lower === 'arrowdown' ||
        lower === 'arrowleft' ||
        lower === 'arrowright')
    ) {
      this.stopGuidedTour();
    }
    this.pressedKeys.add(lower);
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    this.pressedKeys.delete(e.key.toLowerCase());
  };

  private bindEvents(): void {
    const dom = this.renderer?.domElement;
    if (dom) {
      dom.addEventListener('pointerdown', this.onPointerDown);
      window.addEventListener('pointermove', this.onPointerMove);
      window.addEventListener('pointerup', this.onPointerUp);
      window.addEventListener('pointercancel', this.onPointerCancel);
    }
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);

    this.resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, entry.contentRect.width);
        const h = Math.max(1, entry.contentRect.height);
        this.handleResize(w, h);
      }
    });
    this.resizeObserver.observe(this.container);
  }

  private handleResize(width: number, height: number): void {
    const aspect = width / height;
    this.perspectiveCamera.aspect = aspect;
    if (this.cameraMode === 'photo') {
      const frame =
        this.photoFrames.find((f) => f.frame_id === this.activePhotoFrameId) ?? this.photoFrames[0];
      if (frame) {
        this.perspectiveCamera.fov = this.getPhotoFovDeg(frame, aspect);
      }
    }
    this.perspectiveCamera.updateProjectionMatrix();

    if (this.cameraMode === 'topdown') {
      const bounds = polygonBoundsXZ(this.measurements?.floor_polygon_xz ?? []);
      const span = Math.max(bounds.width, bounds.depth) * 1.28;
      const aspect = width / height;
      if (aspect >= 1) {
        this.orthoCamera.top = span * 0.5;
        this.orthoCamera.bottom = -span * 0.5;
        this.orthoCamera.left = -span * 0.5 * aspect;
        this.orthoCamera.right = span * 0.5 * aspect;
      } else {
        this.orthoCamera.left = -span * 0.5;
        this.orthoCamera.right = span * 0.5;
        this.orthoCamera.top = (span * 0.5) / aspect;
        this.orthoCamera.bottom = (-span * 0.5) / aspect;
      }
      this.orthoCamera.updateProjectionMatrix();
    }

    if (this.renderer) {
      this.renderer.setSize(width, height);
    }
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.animate);

    const now = performance.now();
    const dt = Math.min(0.08, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;

    if (this.tourActive && this.heroViewpoints.length > 0) {
      const glideMs = 4200;
      const pauseMs = 1100;
      const elapsed = now - this.tourPhaseStart;
      if (elapsed <= glideMs) {
        const t = Math.min(1, Math.max(0, elapsed / glideMs));
        // Smooth ease-in-out cubic
        const eased = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        this.perspectiveCamera.position.lerpVectors(this.tourFromPos, this.tourToPos, eased);
        const look = new THREE.Vector3().lerpVectors(
          this.tourFromTarget,
          this.tourToTarget,
          eased,
        );
        this.perspectiveCamera.fov = THREE.MathUtils.lerp(
          this.perspectiveCamera.fov,
          this.fovDeg,
          Math.min(1, dt * 6),
        );
        this.perspectiveCamera.updateProjectionMatrix();
        this.perspectiveCamera.lookAt(look);
      } else if (elapsed <= glideMs + pauseMs) {
        this.perspectiveCamera.position.copy(this.tourToPos);
        this.perspectiveCamera.lookAt(this.tourToTarget);
      } else {
        this.tourIndex = (this.tourIndex + 1) % this.heroViewpoints.length;
        const next = this.heroViewpoints[this.tourIndex];
        this.tourFromPos.copy(this.perspectiveCamera.position);
        this.tourFromTarget.copy(this.tourToTarget);
        this.tourToPos.set(...next.position);
        this.tourToTarget.set(...next.lookTarget);
        this.tourPhaseStart = now;
      }
    } else if (this.cameraAnim) {
      const tRaw = (now - this.cameraAnim.startTime) / Math.max(1, this.cameraAnim.durationMs);
      const t = Math.min(1, Math.max(0, tRaw));
      const eased = 1 - Math.pow(1 - t, 3);
      this.perspectiveCamera.position.lerpVectors(this.cameraAnim.startPos, this.cameraAnim.endPos, eased);
      const look = new THREE.Vector3().lerpVectors(this.cameraAnim.startTarget, this.cameraAnim.endTarget, eased);
      this.perspectiveCamera.fov = THREE.MathUtils.lerp(this.cameraAnim.startFov, this.cameraAnim.endFov, eased);
      this.perspectiveCamera.updateProjectionMatrix();
      if (this.cameraAnim.startQuaternion && this.cameraAnim.endQuaternion) {
        this.perspectiveCamera.quaternion.slerpQuaternions(
          this.cameraAnim.startQuaternion,
          this.cameraAnim.endQuaternion,
          eased,
        );
      } else {
        this.perspectiveCamera.lookAt(look);
      }
      if (this.orbitControls) {
        this.orbitControls.target.copy(look);
      }
      if (this.cameraMode === 'dollhouse') {
        this.updateCeilingVisibility();
      }
      if (t >= 1) {
        if (this.cameraMode === 'fpv') {
          this.fpvPos.copy(this.cameraAnim.endPos);
          this.fpvTargetPos.copy(this.cameraAnim.endPos);
        }
        this.cameraAnim = null;
      }
    } else if (this.cameraMode === 'fpv') {
      let moveForward = 0;
      let moveRight = 0;
      if (this.pressedKeys.has('w') || this.pressedKeys.has('arrowup')) moveForward += 1;
      if (this.pressedKeys.has('s') || this.pressedKeys.has('arrowdown')) moveForward -= 1;
      if (this.pressedKeys.has('d') || this.pressedKeys.has('arrowright')) moveRight += 1;
      if (this.pressedKeys.has('a') || this.pressedKeys.has('arrowleft')) moveRight -= 1;

      if (moveForward !== 0 || moveRight !== 0) {
        const norm = Math.hypot(moveForward, moveRight);
        this.moveFpvRelative((moveForward / norm) * FPV_MOVE_SPEED * dt, (moveRight / norm) * FPV_MOVE_SPEED * dt);
      }

      const damp = 1 - Math.exp(-12 * dt);
      this.fpvPos.lerp(this.fpvTargetPos, damp);
      this.fpvYaw = THREE.MathUtils.lerp(this.fpvYaw, this.fpvTargetYaw, damp);
      this.fpvPitch = THREE.MathUtils.lerp(this.fpvPitch, this.fpvTargetPitch, damp);
      this.perspectiveCamera.position.copy(this.fpvPos);
      const lookTarget = this.fpvPos.clone().add(this.getFpvForward());
      this.perspectiveCamera.lookAt(lookTarget);
    } else if (this.cameraMode === 'dollhouse' && this.orbitControls) {
      this.orbitControls.update();
      this.updateCeilingVisibility();
    }

    if (this.renderer) {
      this.renderer.render(this.scene, this.activeCamera);
    }

    if (now - this.lastLabelEmitTime > 32) {
      this.lastLabelEmitTime = now;
      this.emitProjectedLabels();
    }
  };

  private notifyLoadState(): void {
    this.callbacks.onLoadStateChange?.({
      glbLoaded: this.glbLoaded,
      plyLoaded: this.plyLoaded,
      error: this.webglError,
      meshCount: this.meshCount,
      vertexCount: this.vertexCount,
      triangleCount: this.triangleCount,
    });
  }

  private getDebugState(): ViewerDebugState {
    const camPos = this.activeCamera.position;
    const target =
      this.orbitControls && this.cameraMode === 'dollhouse'
        ? this.orbitControls.target
        : this.activeCamera.position
            .clone()
            .add(new THREE.Vector3(0, 0, -2).applyQuaternion(this.activeCamera.quaternion));
    return {
      cameraMode: this.cameraMode,
      renderMode: this.renderMode,
      lighting: this.lighting,
      exposure: this.exposure,
      ceilingCutaway: this.ceilingCutaway,
      ceilingHidden: this.ceilingHidden,
      showWallLabels: this.showWallLabels,
      measureActive: this.measureActive,
      snapToCorners: this.snapToCorners,
      sessionId: this.sessionId,
      cameraPosition: [
        Number(camPos.x.toFixed(4)),
        Number(camPos.y.toFixed(4)),
        Number(camPos.z.toFixed(4)),
      ],
      cameraTarget: [
        Number(target.x.toFixed(4)),
        Number(target.y.toFixed(4)),
        Number(target.z.toFixed(4)),
      ],
      cameraFovDeg:
        this.activeCamera instanceof THREE.PerspectiveCamera
          ? Number(this.activeCamera.fov.toFixed(2))
          : 0,
      loadedNodes: Array.from(this.semanticNodes.keys()),
      meshCount: this.meshCount,
      vertexCount: this.vertexCount,
      triangleCount: this.triangleCount,
      measurementCount: this.annotations.length,
      selectedEntity: this.selectedEntity,
      activePhotoFrameId: this.activePhotoFrameId,
      glbLoaded: this.glbLoaded,
      plyLoaded: this.plyLoaded,
      webglError: this.webglError,
      tourActive: this.tourActive,
      gyroActive: this.gyroEnabled,
      lampBulbIntensity: Number(this.lampBulbIntensity.toFixed(2)),
      lampPointLightCount: this.lampPointLightCount,
    };
  }

  private exposeDebugHook(): void {
    if (typeof window === 'undefined') return;
    window.__ROOMTWIN_VIEWER__ = {
      getState: () => this.getDebugState(),
      setCamera: (position, target, fovDeg) => {
        this.stopGuidedTour();
        this.cameraAnim = null;
        this.perspectiveCamera.position.set(position[0], position[1], position[2]);
        if (fovDeg && Number.isFinite(fovDeg)) {
          this.perspectiveCamera.fov = fovDeg;
          this.perspectiveCamera.updateProjectionMatrix();
        }
        this.perspectiveCamera.lookAt(target[0], target[1], target[2]);
        this.fpvPos.set(position[0], position[1], position[2]);
        this.fpvTargetPos.set(position[0], position[1], position[2]);
        const dir = new THREE.Vector3(
          target[0] - position[0],
          target[1] - position[1],
          target[2] - position[2],
        ).normalize();
        this.fpvYaw = Math.atan2(-dir.x, -dir.z);
        this.fpvTargetYaw = this.fpvYaw;
        this.fpvPitch = Math.asin(Math.max(-1, Math.min(1, dir.y)));
        this.fpvTargetPitch = this.fpvPitch;
        if (this.orbitControls) {
          this.orbitControls.target.set(target[0], target[1], target[2]);
          this.orbitControls.update();
        }
        this.updateCeilingVisibility();
      },
      setCameraMode: (mode) => this.setCameraMode(mode),
      setRenderMode: (mode) => this.setRenderMode(mode),
      setLighting: (preset) => this.setLighting(preset),
      setExposure: (exposure) => this.setExposure(exposure),
      setCeilingCutaway: (enabled) => this.setCeilingCutaway(enabled),
      setFovDeg: (fovDeg) => this.setFovDeg(fovDeg),
      captureSnapshotDataUrl: () => this.captureSnapshotDataUrl(),
      teleportTo: (x, z) => this.teleportTo(x, z),
      focusEntity: (nodeName) => this.selectEntity(nodeName, true),
      setPhotoFrame: (frameId) => this.setPhotoFrame(frameId),
      projectPoint: (point) => this.projectPointToScreen(point),
      startGuidedTour: () => this.startGuidedTour(),
      stopGuidedTour: () => this.stopGuidedTour(),
    };
  }

  public dispose(): void {
    this.disposed = true;
    this.tourActive = false;
    this.gyroEnabled = false;
    if (this.gyroHandlerAttached && typeof window !== 'undefined') {
      window.removeEventListener('deviceorientation', this.onDeviceOrientation, true);
      this.gyroHandlerAttached = false;
    }
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resizeObserver?.disconnect();
    const dom = this.renderer?.domElement;
    if (dom) {
      dom.removeEventListener('pointerdown', this.onPointerDown);
    }
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    window.removeEventListener('pointercancel', this.onPointerCancel);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);

    this.clearHighlight();
    this.disposeOriginalMaterials();
    this.clearGroup(this.stageGroup);
    this.clearGroup(this.lightGroup);
    this.clearGroup(this.roomGroup);
    this.clearGroup(this.contactShadowGroup);
    this.clearGroup(this.wireframeOverlayGroup);
    this.clearGroup(this.pointCloudGroup);
    this.clearGroup(this.measureGroup);
    this.clearGroup(this.snapDotsGroup);
    this.clearGroup(this.reticleGroup);

    this.sharedPointSpriteTexture?.dispose();
    this.sharedContactShadowTexture?.dispose();
    this.sharedSunbeamTexture?.dispose();
    this.sharedClayMaterial.dispose();
    this.sharedDepthMaterial.dispose();
    this.sharedWireframeShellMaterial.dispose();
    this.orbitControls?.dispose();
    this.envRT?.dispose();
    this.pmremGenerator?.dispose();

    if (this.renderer) {
      this.renderer.dispose();
      this.renderer.domElement.remove();
      this.renderer = null;
    }

    if (typeof window !== 'undefined' && window.__ROOMTWIN_VIEWER__) {
      delete window.__ROOMTWIN_VIEWER__;
    }
  }
}
