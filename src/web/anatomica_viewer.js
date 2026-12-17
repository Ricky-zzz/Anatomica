import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const ANATOMICA_VIEWER_CONFIG = Object.freeze({
  fovDeg: 180 / 4.2,
  near: 0.1,
  far: 50,
  defaultBgHex: 0xf4f6fa,
  exposure: 1.04,
  environmentIntensity: 0.36,
  keyLight: Object.freeze({
    color: 0xfff8ef,
    intensity: 1.65,
    position: [1.4, 1.15, 3.1],
    shadowMapSize: 1024,
  }),
  fillLight: Object.freeze({
    color: 0xf4f7ff,
    intensity: 0.78,
    position: [-1.6, 0.35, 2.8],
  }),
  rimLight: Object.freeze({
    color: 0xffffff,
    intensity: 0.40,
    position: [0.2, 2.2, -1.4],
  }),
});

function inferMaterialTagFromName(name) {
  const n = (name || '').toLowerCase();
  if (!n) return '';
  if (n.startsWith('eye_cornea')) return 'cornea';
  if (n === 'shirt_bust') return 'cloth';
  if (n === 'neck_skin_bridge') return 'skin_neck';
  if (n === 'eyelashes') return 'eyelashes';
  if (n === 'eye_occlusion') return 'eye_occlusion';
  if (n === 'lacrimal_meniscus') return 'lacrimal_meniscus';
  if (n.startsWith('sweat_') || n.startsWith('epiphora_') || n.startsWith('rhinorrhea_')) return 'tear';
  if (n === 'teeth') return 'teeth';
  if (n === 'gums_tongue') return 'mucosa';
  if (n === 'eyebrow_cards') return 'eyebrows';
  if (n === 'hair_cards') return 'hair';
  return '';
}

export function resolveMaterialTag(obj) {
  const explicit =
    obj?.userData?.anatomica_material ||
    obj?.parent?.userData?.anatomica_material ||
    obj?.material?.userData?.anatomica_material;
  if (explicit) return String(explicit);

  const byName = inferMaterialTagFromName(obj?.name) || inferMaterialTagFromName(obj?.parent?.name);
  if (byName) return byName;

  if ((obj?.name === 'flame_head' || obj?.parent?.name === 'flame_head') && obj?.material?.map) {
    return 'skin';
  }
  return '';
}

function convertVertexColorsSRGBToLinear(geometry) {
  const colorAttr = geometry?.attributes?.color;
  if (!colorAttr) return false;
  const linColors = new Float32Array(colorAttr.count * colorAttr.itemSize);
  const tmpColor = new THREE.Color();
  for (let i = 0; i < colorAttr.count; i++) {
    tmpColor.fromBufferAttribute(colorAttr, i).convertSRGBToLinear();
    const base = i * colorAttr.itemSize;
    linColors[base] = tmpColor.r;
    linColors[base + 1] = tmpColor.g;
    linColors[base + 2] = tmpColor.b;
    if (colorAttr.itemSize === 4) {
      linColors[base + 3] = colorAttr.getW(i);
    }
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(linColors, colorAttr.itemSize));
  return true;
}

function createMaterialForTag(tag, obj) {
  const origMat = obj.material || {};
  const hasVertexColor = Boolean(obj.geometry?.attributes?.color);
  const baseColor = origMat.color ? origMat.color.clone() : new THREE.Color(0xffffff);
  const isBacklitThinTear = obj.name === 'lacrimal_meniscus' || obj.parent?.name === 'lacrimal_meniscus';

  switch (tag) {
    case 'skin': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughnessMap: origMat.roughnessMap || null,
        aoMap: origMat.aoMap || null,
        aoMapIntensity: origMat.aoMap ? 0.22 : 0.0,
        roughness: origMat.roughnessMap ? 1.0 : 0.65,
        metalness: 0.0,
        clearcoat: 0.06,
        clearcoatRoughness: 0.45,
        clearcoatRoughnessMap: origMat.roughnessMap || null,
        sheen: 0.05,
        sheenRoughness: 0.82,
        sheenColor: new THREE.Color(0xffe4d0),
        ior: 1.38,
        specularIntensity: 0.22,
        envMapIntensity: 0.38,
        side: origMat.side ?? THREE.FrontSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'skin_neck': {
      convertVertexColorsSRGBToLinear(obj.geometry);
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        vertexColors: hasVertexColor,
        roughness: 0.70,
        metalness: 0.0,
        clearcoat: 0.03,
        clearcoatRoughness: 0.58,
        sheen: 0.03,
        sheenRoughness: 0.85,
        sheenColor: new THREE.Color(0xffe4d0),
        specularIntensity: 0.15,
        envMapIntensity: 0.26,
        side: THREE.DoubleSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'cornea': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.11,
        roughness: 0.03,
        metalness: 0.0,
        ior: 1.376,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        specularIntensity: 1.0,
        envMapIntensity: 1.35,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 3;
      return mat;
    }

    case 'lacrimal_meniscus':
    case 'tear': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: isBacklitThinTear ? 0xf6faff : 0xf4f9ff,
        roughness: 0.04,
        metalness: 0.0,
        ior: 1.333,
        transmission: isBacklitThinTear ? 0.0 : 0.86,
        thickness: isBacklitThinTear ? 0.0 : 0.06,
        transparent: isBacklitThinTear,
        opacity: isBacklitThinTear ? 0.34 : 1.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        specularIntensity: 1.0,
        envMapIntensity: 1.45,
        depthWrite: !isBacklitThinTear,
        side: origMat.side ?? THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 4;
      return mat;
    }

    case 'hair': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        alphaTest: origMat.alphaTest > 0 ? origMat.alphaTest : 0.32,
        transparent: false,
        roughness: 0.64,
        metalness: 0.0,
        sheen: 0.08,
        sheenRoughness: 0.65,
        sheenColor: new THREE.Color(0x52453b),
        envMapIntensity: 0.42,
        side: THREE.DoubleSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = true;
      return mat;
    }

    case 'eyebrows': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        transparent: true,
        opacity: origMat.opacity ?? 1.0,
        depthWrite: false,
        roughness: 0.72,
        metalness: 0.0,
        sheen: 0.14,
        sheenRoughness: 0.7,
        envMapIntensity: 0.7,
        side: THREE.DoubleSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = true;
      obj.renderOrder = 2;
      return mat;
    }

    case 'eyelashes': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        alphaTest: origMat.alphaTest > 0 ? origMat.alphaTest : 0.45,
        transparent: false,
        roughness: 0.55,
        metalness: 0.0,
        envMapIntensity: 0.7,
        side: THREE.DoubleSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = true;
      return mat;
    }

    case 'eye_occlusion': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        transparent: true,
        opacity: Math.min(origMat.opacity ?? 0.05, 0.06),
        depthWrite: false,
        roughness: 0.9,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 1;
      return mat;
    }

    case 'cloth': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        roughnessMap: origMat.roughnessMap || null,
        aoMap: origMat.aoMap || null,
        aoMapIntensity: origMat.aoMap ? 0.65 : 0.0,
        roughness: origMat.roughnessMap ? 1.0 : 0.88,
        metalness: 0.0,
        sheen: 0.36,
        sheenRoughness: 0.86,
        sheenColor: new THREE.Color(0xd8dde4),
        envMapIntensity: 0.75,
        side: THREE.DoubleSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'teeth': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        roughness: 0.22,
        metalness: 0.0,
        ior: 1.55,
        clearcoat: 0.6,
        clearcoatRoughness: 0.12,
        envMapIntensity: 0.9,
        side: origMat.side ?? THREE.FrontSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'mucosa': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        roughness: 0.28,
        metalness: 0.0,
        clearcoat: 0.45,
        clearcoatRoughness: 0.18,
        envMapIntensity: 0.85,
        side: origMat.side ?? THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = true;
      return mat;
    }

    default: {
      // Legacy v1 or vertex-colored fallback: convert sRGB vertex colors to linear
      if (!origMat.map && hasVertexColor) {
        convertVertexColorsSRGBToLinear(obj.geometry);
        return new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          roughness: origMat.roughness ?? 0.85,
          metalness: 0.0,
          flatShading: false,
          side: THREE.DoubleSide,
        });
      }
      return null;
    }
  }
}

function buildRigDefaults(assetExtras) {
  const rig = assetExtras?.anatomica_rig || {};
  return {
    target_names: Array.isArray(rig.target_names) ? rig.target_names : [],
    smile_left_gain: typeof rig.smile_left_gain === 'number' ? rig.smile_left_gain : 1.0,
    smile_right_gain: typeof rig.smile_right_gain === 'number' ? rig.smile_right_gain : 1.0,
    brow_left_gain: typeof rig.brow_left_gain === 'number' ? rig.brow_left_gain : 1.0,
    brow_right_gain: typeof rig.brow_right_gain === 'number' ? rig.brow_right_gain : 1.0,
    blink_left_gain: typeof rig.blink_left_gain === 'number' ? rig.blink_left_gain : 1.0,
    blink_right_gain: typeof rig.blink_right_gain === 'number' ? rig.blink_right_gain : 1.0,
    has_severity_deltas: Boolean(rig.has_severity_deltas),
    signs_summary: Array.isArray(rig.signs_summary) ? rig.signs_summary : [],
  };
}

export function upgradeGltfMaterials(root) {
  const summary = {
    hasShirt: false,
    parts: [],
    materials: {},
    morphTargets: new Set(),
    morphBindings: [],
  };

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    if (obj.name === 'shirt_bust' || obj.parent?.name === 'shirt_bust') {
      summary.hasShirt = true;
    }
    if (obj.geometry && !obj.geometry.attributes?.normal) {
      obj.geometry.computeVertexNormals();
    }

    if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
      summary.morphBindings.push({
        mesh: obj,
        dict: obj.morphTargetDictionary,
        influences: obj.morphTargetInfluences,
      });
      for (const tName of Object.keys(obj.morphTargetDictionary)) {
        summary.morphTargets.add(tName);
      }
    }

    const tag = resolveMaterialTag(obj);
    const oldMat = obj.material;
    const nextMat = createMaterialForTag(tag, obj);
    if (nextMat) {
      nextMat.userData = { ...(oldMat?.userData || {}), anatomica_material: tag || 'legacy_vertex' };
      obj.material = nextMat;
      if (oldMat && oldMat !== nextMat && typeof oldMat.dispose === 'function') {
        oldMat.dispose();
      }
    }
    const partName = obj.name || obj.parent?.name || `mesh_${summary.parts.length}`;
    summary.parts.push(partName);
    summary.materials[partName] = tag || 'legacy';
  });

  summary.morphTargets = Array.from(summary.morphTargets);
  return summary;
}

export function disposeObject3DResources(root) {
  if (!root) return;
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();

  root.traverse((obj) => {
    if (obj.geometry) geometries.add(obj.geometry);
    const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
    for (const m of mats) {
      materials.add(m);
      for (const val of Object.values(m)) {
        if (val && val.isTexture) textures.add(val);
      }
    }
  });

  for (const tex of textures) tex.dispose();
  for (const mat of materials) mat.dispose();
  for (const geom of geometries) geom.dispose();
}

export function getCameraPreset(view, hasShirt) {
  const yCenter = hasShirt ? -0.14 : -0.04;
  const zDist = hasShirt ? 3.58 : 3.15;

  switch (view) {
    case 'left':
    case 'left_3q':
      return {
        position: [zDist * 0.56, yCenter + 0.06, zDist * 0.83],
        target: [0, yCenter, 0],
      };
    case 'right':
    case 'right_3q':
      return {
        position: [-zDist * 0.56, yCenter + 0.06, zDist * 0.83],
        target: [0, yCenter, 0],
      };
    case 'angle':
    case 'three_quarter':
      return {
        position: [-zDist * 0.48, yCenter + 0.14, zDist * 0.88],
        target: [0, yCenter, 0],
      };
    case 'eyes':
      return {
        position: [0, 0.22, 1.48],
        target: [0, 0.20, 0.35],
      };
    case 'mouth':
      return {
        position: [0, -0.22, 1.48],
        target: [0, -0.22, 0.35],
      };
    case 'front':
    default:
      return {
        position: [0, yCenter, zDist],
        target: [0, yCenter, 0],
      };
  }
}

function getThemeBgHex() {
  return document.documentElement.classList.contains('dark') ? 0x18181b : 0xfafafa;
}

export function createAnatomicaViewer(container, options = {}) {
  const interactive = options.interactive !== false;
  const fillContainer = Boolean(options.fillContainer);
  const preserveDrawingBuffer = Boolean(options.preserveDrawingBuffer);
  const fixedPixelRatio = options.pixelRatio ?? (interactive ? Math.min(window.devicePixelRatio || 1, 2) : 1);
  const initialW = options.width || container.clientWidth || (fillContainer ? 960 : 380);
  const initialH = options.height || (fillContainer ? (container.clientHeight || 620) : 290);

  const scene = new THREE.Scene();
  const initialBg = options.bgHex ?? (interactive ? getThemeBgHex() : ANATOMICA_VIEWER_CONFIG.defaultBgHex);
  scene.background = new THREE.Color(initialBg);

  const camera = new THREE.PerspectiveCamera(
    ANATOMICA_VIEWER_CONFIG.fovDeg,
    initialW / Math.max(initialH, 1),
    ANATOMICA_VIEWER_CONFIG.near,
    ANATOMICA_VIEWER_CONFIG.far
  );

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer,
  });
  renderer.setPixelRatio(fixedPixelRatio);
  renderer.setSize(initialW, initialH);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = options.toneMapping ?? THREE.NeutralToneMapping;
  renderer.toneMappingExposure = options.exposure ?? ANATOMICA_VIEWER_CONFIG.exposure;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.className = fillContainer ? 'viewer-canvas viewer-canvas--full' : 'viewer-canvas';
  container.appendChild(renderer.domElement);

  const pmremGenerator = new THREE.PMREMGenerator(renderer);
  pmremGenerator.compileEquirectangularShader();
  const roomEnv = new RoomEnvironment();
  const envRenderTarget = pmremGenerator.fromScene(roomEnv, 0.04);
  roomEnv.dispose();
  scene.environment = envRenderTarget.texture;
  scene.environmentIntensity = options.environmentIntensity ?? ANATOMICA_VIEWER_CONFIG.environmentIntensity;

  const cfg = ANATOMICA_VIEWER_CONFIG;
  const keyLight = new THREE.DirectionalLight(cfg.keyLight.color, cfg.keyLight.intensity);
  keyLight.position.set(...cfg.keyLight.position);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(cfg.keyLight.shadowMapSize, cfg.keyLight.shadowMapSize);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 8.0;
  keyLight.shadow.camera.left = -1.6;
  keyLight.shadow.camera.right = 1.6;
  keyLight.shadow.camera.top = 1.6;
  keyLight.shadow.camera.bottom = -1.6;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.025;
  keyLight.shadow.radius = 3.0;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(cfg.fillLight.color, cfg.fillLight.intensity);
  fillLight.position.set(...cfg.fillLight.position);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(cfg.rimLight.color, cfg.rimLight.intensity);
  rimLight.position.set(...cfg.rimLight.position);
  scene.add(rimLight);

  const controls = interactive ? new OrbitControls(camera, renderer.domElement) : null;
  if (controls) {
    controls.enableDamping = true;
  }

  let currentRoot = null;
  let currentRig = buildRigDefaults(null);
  let morphBindings = [];
  const currentMorphWeights = Object.create(null);
  let examAction = 'neutral';
  let penlightEnabled = false;
  let pointerHovering = false;
  const pointerNorm = { x: 0, y: 0 };
  let severity01 = 0.5;
  let explicitMorphOverrides = null;
  let hasShirt = true;
  let alive = true;
  let resizeObs = null;

  // Optional visual penlight indicator inside viewer container
  let penlightDot = null;
  if (interactive) {
    if (getComputedStyle(container).position === 'static') {
      container.style.position = 'relative';
    }
    penlightDot = document.createElement('div');
    penlightDot.style.cssText =
      'position:absolute;width:14px;height:14px;border-radius:9999px;pointer-events:none;' +
      'background:radial-gradient(circle,#fffef0 0%,#fde047 55%,rgba(250,204,21,0) 100%);' +
      'box-shadow:0 0 12px 3px rgba(250,204,21,0.7);transform:translate(-50%,-50%);display:none;z-index:5;';
    container.appendChild(penlightDot);
  }

  const onPointerMove = (ev) => {
    if (!penlightEnabled) return;
    const rect = renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = ((ev.clientX - rect.left) / rect.width) * 2.0 - 1.0;
    const ny = -(((ev.clientY - rect.top) / rect.height) * 2.0 - 1.0);
    pointerNorm.x = Math.max(-1.0, Math.min(1.0, nx));
    pointerNorm.y = Math.max(-1.0, Math.min(1.0, ny));
    pointerHovering = true;
    if (penlightDot) {
      penlightDot.style.left = `${ev.clientX - rect.left}px`;
      penlightDot.style.top = `${ev.clientY - rect.top}px`;
      penlightDot.style.display = 'block';
    }
  };
  const onPointerLeave = () => {
    pointerHovering = false;
  };
  if (interactive) {
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);
  }

  const setMorphDirect = (weightsObj) => {
    for (const binding of morphBindings) {
      binding.influences.fill(0.0);
      if (!weightsObj) continue;
      for (const [tName, val] of Object.entries(weightsObj)) {
        const idx = binding.dict[tName];
        if (idx !== undefined) {
          binding.influences[idx] = Number(val) || 0.0;
        }
      }
    }
  };

  const computeTargetWeights = (tSec, allowIdleBlink) => {
    const out = {
      blink_left: 0,
      blink_right: 0,
      smile_left: 0,
      smile_right: 0,
      brow_left: 0,
      brow_right: 0,
      jaw_open: 0,
      gaze_left: 0,
      gaze_right: 0,
      gaze_up: 0,
      gaze_down: 0,
      severity_mild: 0,
      severity_severe: 0,
    };

    if (severity01 < 0.5) {
      out.severity_mild = (0.5 - severity01) * 2.0;
    } else if (severity01 > 0.5) {
      out.severity_severe = (severity01 - 0.5) * 2.0;
    }

    if (examAction === 'smile') {
      out.smile_left = currentRig.smile_left_gain;
      out.smile_right = currentRig.smile_right_gain;
    } else if (examAction === 'brow_raise') {
      out.brow_left = currentRig.brow_left_gain;
      out.brow_right = currentRig.brow_right_gain;
    } else if (examAction === 'jaw_open') {
      out.jaw_open = 1.0;
    } else if (examAction === 'blink') {
      out.blink_left = currentRig.blink_left_gain;
      out.blink_right = currentRig.blink_right_gain;
    }

    if (allowIdleBlink && examAction !== 'blink') {
      const cycle = tSec % 4.4;
      if (cycle < 0.22) {
        const s = Math.sin((Math.PI * cycle) / 0.22);
        const pulse = s * s;
        out.blink_left = Math.max(out.blink_left, pulse * currentRig.blink_left_gain);
        out.blink_right = Math.max(out.blink_right, pulse * currentRig.blink_right_gain);
      }
    }

    if (penlightEnabled) {
      let gx = pointerNorm.x;
      let gy = pointerNorm.y;
      if (!pointerHovering) {
        gx = 0.82 * Math.sin(tSec * 1.35);
        gy = 0.55 * Math.sin(tSec * 0.68);
        if (penlightDot) {
          const w = renderer.domElement.clientWidth || initialW;
          const h = renderer.domElement.clientHeight || initialH;
          penlightDot.style.left = `${(0.5 + 0.35 * gx) * w}px`;
          penlightDot.style.top = `${(0.45 - 0.28 * gy) * h}px`;
          penlightDot.style.display = 'block';
        }
      }
      if (gx >= 0) out.gaze_left = Math.min(gx, 1.0);
      else out.gaze_right = Math.min(-gx, 1.0);
      if (gy >= 0) out.gaze_up = Math.min(gy, 1.0);
      else out.gaze_down = Math.min(-gy, 1.0);
    }

    if (explicitMorphOverrides) {
      for (const [k, v] of Object.entries(explicitMorphOverrides)) {
        out[k] = Number(v) || 0.0;
      }
    }
    return out;
  };

  const setView = (view = 'front') => {
    const preset = getCameraPreset(view, hasShirt);
    camera.position.set(...preset.position);
    if (controls) {
      controls.target.set(...preset.target);
      controls.update();
    } else {
      camera.lookAt(...preset.target);
      camera.updateMatrixWorld(true);
    }
  };
  setView('front');

  const resize = (w, h) => {
    if (w > 10 && h > 10) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  };

  if (interactive && fillContainer && typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(() => {
      if (!alive) return;
      resize(container.clientWidth || initialW, container.clientHeight || initialH);
    });
    resizeObs.observe(container);
  }

  const loader = new GLTFLoader();
  const disposeCurrentModel = () => {
    if (currentRoot) {
      scene.remove(currentRoot);
      disposeObject3DResources(currentRoot);
      currentRoot = null;
    }
    morphBindings = [];
    currentRig = buildRigDefaults(null);
  };

  const loadGlb = (glbUrl) =>
    new Promise((resolve, reject) => {
      loader.load(
        glbUrl,
        (gltf) => {
          disposeCurrentModel();
          const summary = upgradeGltfMaterials(gltf.scene);
          currentRig = buildRigDefaults(gltf.asset?.extras);
          morphBindings = summary.morphBindings || [];
          hasShirt = summary.hasShirt;
          currentRoot = gltf.scene;
          scene.add(currentRoot);
          setView('front');
          for (const k of Object.keys(currentMorphWeights)) {
            currentMorphWeights[k] = 0;
          }
          resolve({
            hasShirt: summary.hasShirt,
            parts: summary.parts,
            materials: summary.materials,
            morphTargets: summary.morphTargets,
            rig: currentRig,
          });
        },
        undefined,
        (err) => reject(err || new Error(`Failed to load GLB: ${glbUrl}`))
      );
    });

  const renderNow = () => {
    renderer.render(scene, camera);
  };

  const applyExamState = ({ examAction: nextAction, severity, morphWeights } = {}) => {
    if (nextAction !== undefined) examAction = nextAction || 'neutral';
    if (severity !== undefined) severity01 = Math.max(0.0, Math.min(1.0, Number(severity)));
    explicitMorphOverrides = morphWeights || null;
    const weightsNow = computeTargetWeights(0, false);
    Object.assign(currentMorphWeights, weightsNow);
    setMorphDirect(weightsNow);
  };

  if (interactive) {
    let lastMs = performance.now();
    const animate = (nowMs) => {
      if (!alive || !document.body.contains(renderer.domElement)) {
        renderer.domElement.removeEventListener('pointermove', onPointerMove);
        renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
        if (resizeObs) resizeObs.disconnect();
        if (controls) controls.dispose();
        disposeCurrentModel();
        envRenderTarget.dispose();
        pmremGenerator.dispose();
        renderer.dispose();
        return;
      }
      requestAnimationFrame(animate);
      const dt = Math.min(Math.max((nowMs - lastMs) / 1000.0, 0.001), 0.1);
      lastMs = nowMs;
      const tSec = nowMs / 1000.0;

      if (currentRoot) {
        const breath = Math.sin(tSec * 1.55);
        currentRoot.position.y = breath * 0.0035;
        currentRoot.rotation.x = Math.sin(tSec * 1.55 - 0.5) * 0.005;

        const targetW = computeTargetWeights(tSec, true);
        const alpha = 1.0 - Math.exp(-16.0 * dt);
        for (const [k, tv] of Object.entries(targetW)) {
          const prev = currentMorphWeights[k] || 0.0;
          currentMorphWeights[k] = prev + (tv - prev) * alpha;
        }
        setMorphDirect(currentMorphWeights);
      }

      if (controls) controls.update();
      renderer.render(scene, camera);
    };
    requestAnimationFrame(animate);
  }

  const dispose = () => {
    alive = false;
    if (interactive) {
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
    }
    if (penlightDot && penlightDot.parentNode) {
      penlightDot.parentNode.removeChild(penlightDot);
    }
    if (resizeObs) resizeObs.disconnect();
    if (controls) controls.dispose();
    disposeCurrentModel();
    envRenderTarget.dispose();
    pmremGenerator.dispose();
    renderer.dispose();
  };

  return {
    scene,
    camera,
    renderer,
    controls,
    setView,
    setExamAction(action) {
      examAction = action || 'neutral';
    },
    setPenlight(enabled) {
      penlightEnabled = Boolean(enabled);
      if (!penlightEnabled) {
        pointerHovering = false;
        if (penlightDot) penlightDot.style.display = 'none';
      }
    },
    setSeverity(val01) {
      severity01 = Math.max(0.0, Math.min(1.0, Number(val01)));
    },
    getRigInfo() {
      return currentRig;
    },
    applyExamState,
    setBackgroundHex(hex) {
      scene.background = new THREE.Color(hex);
    },
    setExposure(val) {
      renderer.toneMappingExposure = val;
    },
    setEnvironmentIntensity(val) {
      scene.environmentIntensity = val;
    },
    resize,
    loadGlb,
    renderNow,
    disposeCurrentModel,
    dispose,
  };
}

export function registerGlobalViewerHooks() {
  window._threeReady = { THREE, OrbitControls, GLTFLoader, RoomEnvironment };
  window._activeScenes = window._activeScenes || [];

  window.updateThreeTheme = function () {
    const hex = getThemeBgHex();
    window._activeScenes = window._activeScenes.filter((entry) => {
      if (!document.body.contains(entry.domElement)) return false;
      entry.scene.background = new THREE.Color(hex);
      return true;
    });
  };

  window.dispose3DViewer = function (containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    if (typeof container._dispose === 'function') {
      container._dispose();
    }
    container.innerHTML = '';
  };

  window.mount3DViewer = function (containerId, glbUrl, fallbackPngUrl, options = {}) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (typeof container._dispose === 'function') {
      container._dispose();
    }
    container.innerHTML = '';

    const viewer = createAnatomicaViewer(container, {
      interactive: true,
      fillContainer: Boolean(options.fillContainer),
    });
    window._activeScenes.push({
      scene: viewer.scene,
      domElement: viewer.renderer.domElement,
    });

    container._dispose = viewer.dispose;
    container._resetView = (mode) => viewer.setView(mode);
    container._setExamAction = (action) => viewer.setExamAction(action);
    container._setPenlight = (enabled) => viewer.setPenlight(enabled);
    container._setSeverity = (val01) => viewer.setSeverity(val01);
    container._getRigInfo = () => viewer.getRigInfo();

    viewer
      .loadGlb(glbUrl)
      .then((summary) => {
        if (typeof options.onLoaded === 'function') {
          options.onLoaded(summary);
        }
      })
      .catch(() => {
        if (fallbackPngUrl) {
          viewer.dispose();
          container.innerHTML = `<img src="${fallbackPngUrl}" class="output-img" />`;
        }
      });
  };
}
