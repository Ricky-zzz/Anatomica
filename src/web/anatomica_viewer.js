import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';

// Upgrade Three.js r169 AgX Base to Blender-style AgX Punchy (NeutralToneMapping remains untouched)
if (
  THREE.ShaderChunk?.tonemapping_pars_fragment &&
  !THREE.ShaderChunk.tonemapping_pars_fragment.includes('/* anatomica_agx_punchy */')
) {
  const agxAnchorRe = /color = agxDefaultContrastApprox\(\s*color\s*\);\s*color = AgXOutsetMatrix \* color;/;
  if (agxAnchorRe.test(THREE.ShaderChunk.tonemapping_pars_fragment)) {
    THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
      agxAnchorRe,
      'color = agxDefaultContrastApprox( color );\n' +
        '\t/* anatomica_agx_punchy */\n' +
        '\tcolor = pow( max( vec3( 0.0 ), color ), vec3( 1.22 ) );\n' +
        '\tfloat agxLuma = dot( color, vec3( 0.2126, 0.7152, 0.0722 ) );\n' +
        '\tcolor = clamp( vec3( agxLuma ) + 1.30 * ( color - vec3( agxLuma ) ), 0.0, 1.0 );\n' +
        '\tcolor = AgXOutsetMatrix * color;'
    );
  } else {
    console.warn('Anatomica: AgX Punchy patch anchor not found in THREE.ShaderChunk.tonemapping_pars_fragment');
  }
}

export const ANATOMICA_VIEWER_CONFIG = Object.freeze({
  fovDeg: 28.0,
  near: 0.25,
  far: 60.0,
  defaultBgHex: 0xf4f6fa,
  exposure: 1.04,
  environmentIntensity: 0.36,
  keyLight: Object.freeze({
    color: 0xfff8ef,
    intensity: 1.65,
    position: [1.4, 1.15, 3.1],
    shadowMapSize: 2048,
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

export const ANATOMICA_LIGHTING_PRESETS = Object.freeze({
  clinical: Object.freeze({
    toneMapping: THREE.NeutralToneMapping,
    exposure: 1.06,
    envSource: 'room',
    environmentIntensity: 0.32,
    bgType: 'solid',
    bgHex: 0xf4f6fa,
    keyLight: Object.freeze({ color: 0xfff8ef, intensity: 1.96, position: [1.58, 1.36, 2.66] }),
    fillLight: Object.freeze({ color: 0xeef4ff, intensity: 0.56, position: [-1.78, 0.26, 2.42] }),
    rimLight: Object.freeze({ color: 0xf6faff, intensity: 0.86, position: [-0.95, 1.95, -1.95] }),
    hemiLight: Object.freeze({ skyColor: 0xe8eef7, groundColor: 0x3a322d, intensity: 0.0 }),
  }),
  studio: Object.freeze({
    toneMapping: THREE.AgXToneMapping,
    exposure: 1.18,
    envSource: 'hdri',
    hdriUrl: '/vendor/env/studio_small_09_1k.hdr',
    environmentIntensity: 0.22,
    bgType: 'vignette',
    vignetteStops: Object.freeze(['#3d414a', '#262930', '#16181d']),
    keyLight: Object.freeze({ color: 0xfff5e8, intensity: 2.45, position: [1.75, 1.55, 2.15] }),
    fillLight: Object.freeze({ color: 0xd0e2ff, intensity: 0.30, position: [-2.05, 0.15, 1.75] }),
    rimLight: Object.freeze({ color: 0xeaf2ff, intensity: 0.90, position: [-1.15, 1.85, -2.10] }),
    hemiLight: Object.freeze({ skyColor: 0xe8eef7, groundColor: 0x3a322d, intensity: 0.04 }),
  }),
});

function inferMaterialTagFromName(name) {
  const n = (name || '').toLowerCase();
  if (!n) return '';
  if (n.startsWith('eye_cornea')) return 'cornea';
  if (n === 'm_scleraleft' || n === 'm_scleraright') return 'eye_sclera';
  if (n === 'm_irisleft' || n === 'm_irisright') return 'eye_iris';
  if (n === 'm_eyeblend') return 'eye_blend';
  if (n === 'm_eyeocclusion') return 'eye_occlusion';
  if (n === 'm_eyelashes') return 'eyelashes';
  if (n.startsWith('m_lacrimalfluid')) return 'lacrimal_meniscus';
  if (n.startsWith('wet_film_') || n.startsWith('ict_epiphora_') || n.startsWith('ict_rhinorrhea_') || n.startsWith('ict_sweat_')) return 'wet_film';
  if (n.startsWith('ict_custom_blood_') || n.startsWith('ict_custom_bleeding_')) return 'wet_blood';
  if (n === 'm_teeth') return 'teeth';
  if (n === 'm_gumstongue') return 'mucosa';
  if (n === 'shirt_bust') return 'cloth';
  if (n === 'neck_skin_bridge') return 'skin_neck';
  if (n === 'eyelashes') return 'eyelashes';
  if (n === 'eye_occlusion') return 'eye_occlusion';
  if (n === 'lacrimal_meniscus') return 'lacrimal_meniscus';
  if (n.startsWith('sweat_') || n.startsWith('epiphora_') || n.startsWith('rhinorrhea_')) return 'tear';
  if (n === 'teeth') return 'teeth';
  if (n === 'gums_tongue') return 'mucosa';
  if (n === 'eyebrow_cards') return 'eyebrows';
  if (n === 'beard_cards' || n.startsWith('beard_')) return 'beard';
  if (n === 'hair_cards' || n === 'hair_flyaway_cards' || n.startsWith('hair_')) return 'hair';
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

function createMicroDetailTextures(renderer) {
  const maxAniso = Math.min(renderer?.capabilities?.getMaxAnisotropy?.() || 1, 4);
  const makeFallback = () => {
    const data = new Uint8Array([128, 128, 255, 255]);
    const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.NoColorSpace;
    tex.userData = { _anatomicaSharedTexture: true, _isFallback: true };
    tex.needsUpdate = true;
    return tex;
  };
  const fallbackPore = makeFallback();
  const fallbackLip = makeFallback();

  const ctx = {
    poreTex: fallbackPore,
    lipTex: fallbackLip,
    loaded: false,
    promise: null,
    dispose() {
      if (ctx.poreTex) ctx.poreTex.dispose();
      if (ctx.lipTex) ctx.lipTex.dispose();
      if (fallbackPore !== ctx.poreTex) fallbackPore.dispose();
      if (fallbackLip !== ctx.lipTex) fallbackLip.dispose();
    },
  };

  const texLoader = new THREE.TextureLoader();
  const loadOne = (url, assignFn) =>
    new Promise((resolve) => {
      texLoader.load(
        url,
        (tex) => {
          tex.wrapS = THREE.RepeatWrapping;
          tex.wrapT = THREE.RepeatWrapping;
          tex.colorSpace = THREE.NoColorSpace;
          tex.anisotropy = maxAniso;
          tex.flipY = true;
          tex.userData = { _anatomicaSharedTexture: true };
          tex.needsUpdate = true;
          assignFn(tex);
          resolve(true);
        },
        undefined,
        () => resolve(false)
      );
    });

  ctx.promise = Promise.all([
    loadOne('/vendor/textures/skin_micro_pores_normal.png', (t) => {
      ctx.poreTex = t;
    }),
    loadOne('/vendor/textures/lip_micro_lines_normal.png', (t) => {
      ctx.lipTex = t;
    }),
  ]).then(() => {
    ctx.loaded = true;
    return ctx;
  });

  return ctx;
}

function applySkinSSSShader(mat, skinParams, detailCtx = null, { isFace = true } = {}) {
  const sssStrength = typeof skinParams.sss_strength === 'number' ? skinParams.sss_strength : 0.58;
  const sssTintArr = Array.isArray(skinParams.sss_tint) && skinParams.sss_tint.length === 3
    ? skinParams.sss_tint
    : [1.0, 0.34, 0.22];
  const sssAuxInAo = skinParams.sss_aux_in_ao !== false ? 1.0 : 0.0;
  const microDetailStrength =
    typeof skinParams.micro_detail_strength === 'number' ? skinParams.micro_detail_strength : 0.24;

  const uniforms = {
    uSkinSssStrength: { value: sssStrength },
    uSkinSssTint: { value: new THREE.Color(sssTintArr[0], sssTintArr[1], sssTintArr[2]) },
    uSkinSssAuxInAo: { value: sssAuxInAo },
    uBrowRaiseL: { value: 0.0 },
    uBrowRaiseR: { value: 0.0 },
    uMicroPoreMap: { value: detailCtx?.poreTex || null },
    uLipDetailMap: { value: detailCtx?.lipTex || null },
    uMicroDetailStrength: { value: microDetailStrength },
    uIsFaceSkin: { value: isFace ? 1.0 : 0.0 },
  };
  mat.userData._sssUniforms = uniforms;
  mat.customProgramCacheKey = () => 'anatomica_skin_sss_v4';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSkinSssStrength = uniforms.uSkinSssStrength;
    shader.uniforms.uSkinSssTint = uniforms.uSkinSssTint;
    shader.uniforms.uSkinSssAuxInAo = uniforms.uSkinSssAuxInAo;
    shader.uniforms.uBrowRaiseL = uniforms.uBrowRaiseL;
    shader.uniforms.uBrowRaiseR = uniforms.uBrowRaiseR;
    shader.uniforms.uMicroPoreMap = uniforms.uMicroPoreMap;
    shader.uniforms.uLipDetailMap = uniforms.uLipDetailMap;
    shader.uniforms.uMicroDetailStrength = uniforms.uMicroDetailStrength;
    shader.uniforms.uIsFaceSkin = uniforms.uIsFaceSkin;

    const sssPars = /* glsl */ `
uniform float uSkinSssStrength;
uniform vec3 uSkinSssTint;
uniform float uSkinSssAuxInAo;
uniform float uBrowRaiseL;
uniform float uBrowRaiseR;
uniform sampler2D uMicroPoreMap;
uniform sampler2D uLipDetailMap;
uniform float uMicroDetailStrength;
uniform float uIsFaceSkin;
vec2 gAnatomicaSkinAux;

void RE_Direct_AnatomicaSkin(
  const in IncidentLight directLight,
  const in vec3 geometryPosition,
  const in vec3 geometryNormal,
  const in vec3 geometryViewDir,
  const in vec3 geometryClearcoatNormal,
  const in PhysicalMaterial material,
  inout ReflectedLight reflectedLight
) {
  float rawNL = dot( geometryNormal, directLight.direction );
  float dotNL = saturate( rawNL );
  vec3 irradiance = dotNL * directLight.color;

  #ifdef USE_CLEARCOAT
    float dotNLcc = saturate( dot( geometryClearcoatNormal, directLight.direction ) );
    vec3 ccIrradiance = dotNLcc * directLight.color;
    clearcoatSpecularDirect += ccIrradiance * BRDF_GGX_Clearcoat( directLight.direction, geometryViewDir, geometryClearcoatNormal, material );
  #endif
  #ifdef USE_SHEEN
    sheenSpecularDirect += irradiance * BRDF_Sheen( directLight.direction, geometryViewDir, geometryNormal, material.sheenColor, material.sheenRoughness );
  #endif
  // Dual-Lobe GGX Skin Specular: broad epidermal velvet + tight sebum/pore micro-glint
  // Smoothly gate tight lobe off high-roughness matte zones (painted scalp/hairline >= 0.90) so scalps never shine!
  float tightMask = 1.0 - smoothstep( 0.76, 0.90, material.roughness );
  PhysicalMaterial matBroad = material;
  matBroad.roughness = clamp( material.roughness * 1.14, 0.34, 0.96 );
  PhysicalMaterial matTight = material;
  matTight.roughness = clamp( material.roughness * 0.365, 0.155, 0.45 );
  reflectedLight.directSpecular += irradiance * (
    mix( 1.0, 0.55, tightMask ) * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, matBroad ) +
    ( 0.45 * tightMask ) * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, matTight )
  );

  float curv = clamp( gAnatomicaSkinAux.x, 0.0, 1.0 );
  float thin = clamp( gAnatomicaSkinAux.y, 0.0, 1.0 );
  float sssW = clamp( uSkinSssStrength, 0.0, 1.5 );

  // Pre-integrated red-channel diffuse N.L wrap modulated by baked curvature & thickness
  float wrapR = mix( 0.24, 0.62, curv ) * sssW;
  float wrapG = wrapR * 0.42;
  float wrapB = wrapR * 0.22;
  vec3 wrapNL = vec3(
    saturate( ( rawNL + wrapR ) / ( 1.0 + wrapR ) ),
    saturate( ( rawNL + wrapG ) / ( 1.0 + wrapG ) ),
    saturate( ( rawNL + wrapB ) / ( 1.0 + wrapB ) )
  );
  // Warm scatter tint peaks strictly along the shadow terminator (stays color-neutral on frontal cheeks)
  float band = smoothstep( 0.48, 0.0, dotNL );
  vec3 termMix = mix( vec3( dotNL ), wrapNL, band * clamp( 0.50 + 0.42 * sssW, 0.0, 1.0 ) );
  // Subtle red-weighted dermal scatter bloom right at the shadow edge
  float terminatorGlow = smoothstep( -0.35, 0.05, rawNL ) * smoothstep( 0.40, 0.05, rawNL ) * sssW;
  vec3 sssEdge = uSkinSssTint * ( terminatorGlow * ( 0.09 + 0.13 * thin ) );
  // Backlit thin-feature translucency (ears, nostrils, lips, eyelids)
  float backScatter = pow( saturate( dot( geometryViewDir, -directLight.direction ) ), 2.6 )
                    * saturate( 0.45 - rawNL ) * thin * sssW * 0.55;
  vec3 diffIrradiance = ( termMix + sssEdge + uSkinSssTint * backScatter ) * directLight.color;
  reflectedLight.directDiffuse += diffIrradiance * BRDF_Lambert( material.diffuseColor );
}
#undef RE_Direct
#define RE_Direct RE_Direct_AnatomicaSkin
`;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_physical_pars_fragment>',
      '#include <lights_physical_pars_fragment>\n' + sssPars
    );

    const microDetailHook = /* glsl */ `
#if defined( USE_NORMALMAP_TANGENTSPACE ) && defined( USE_MAP )
  {
    // Verified ICT M_Face glTF UV lip bounds: u in [0.377..0.623], v in [0.483..0.652], center (0.500, 0.566)
    vec2 lipDelta = ( vMapUv - vec2( 0.500, 0.566 ) ) / vec2( 0.126, 0.086 );
    float lipMask = uIsFaceSkin * ( 1.0 - smoothstep( 0.62, 1.04, length( lipDelta ) ) );
    // Age-gated pores masked cleanly off lips; subtle anisotropic vertical lines strictly inside lips
    float poreW = uMicroDetailStrength * mix( 0.50, 1.0, uIsFaceSkin ) * ( 1.0 - lipMask );
    float lipW = mix( 0.24, 0.50, clamp( uMicroDetailStrength * 1.4, 0.0, 1.0 ) ) * lipMask;
    if ( poreW > 0.002 || lipW > 0.002 ) {
      vec3 baseN = normalize( mapN );
      vec3 poreN = texture2D( uMicroPoreMap, vMapUv * 18.0 ).xyz * 2.0 - 1.0;
      vec3 lipN = texture2D( uLipDetailMap, vMapUv * vec2( 14.0, 9.0 ) ).xyz * 2.0 - 1.0;
      // Whiteout tangent-space blending
      vec3 blendedN = normalize( vec3(
        baseN.xy + poreN.xy * poreW + lipN.xy * lipW,
        baseN.z * mix( 1.0, max( poreN.z, 0.1 ), clamp( poreW, 0.0, 1.0 ) )
                * mix( 1.0, max( lipN.z, 0.1 ), clamp( lipW, 0.0, 1.0 ) )
      ) );
      normal = normalize( tbn * blendedN );
    }
  }
#endif
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <normal_fragment_maps>',
      '#include <normal_fragment_maps>\n' + microDetailHook
    );

    const sssBegin = /* glsl */ `
gAnatomicaSkinAux = vec2( 0.5, 0.25 );
#ifdef USE_AOMAP
  if ( uSkinSssAuxInAo > 0.5 ) {
    gAnatomicaSkinAux = texture2D( aoMap, vAoMapUv ).gb;
  }
#endif
#ifdef USE_MAP
  // Dynamic forehead expression wrinkle shading strictly on M_Face forehead band (glTF V in [0.05..0.21])
  if ( uIsFaceSkin > 0.5 && ( uBrowRaiseL + uBrowRaiseR ) > 0.01 ) {
    float fhU = vMapUv.x;
    float fhV = vMapUv.y;
    float fhBand = smoothstep( 0.05, 0.095, fhV ) * smoothstep( 0.215, 0.175, fhV )
                 * smoothstep( 0.24, 0.35, fhU ) * smoothstep( 0.76, 0.65, fhU );
    if ( fhBand > 0.001 ) {
      // M_Face UV: u > 0.5 is patient left, u < 0.5 is patient right
      float sideBlend = smoothstep( 0.44, 0.56, fhU );
      float browW = mix( uBrowRaiseR, uBrowRaiseL, sideBlend ) * fhBand;
      float arch = 0.018 * pow( ( fhU - 0.5 ) * 2.4, 2.0 );
      float wave = sin( ( fhV + arch ) * 175.0 );
      float crease = smoothstep( 0.20, 0.95, wave ) * browW;
      diffuseColor.rgb *= ( 1.0 - 0.055 * crease );
      normal = normalize( normal + vec3( 0.0, cos( ( fhV + arch ) * 175.0 ) * 0.10 * browW, 0.0 ) );
    }
  }
#endif
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_fragment_begin>',
      sssBegin + '\n#include <lights_fragment_begin>'
    );
  };
}

function applyIrisParallaxShader(mat) {
  mat.customProgramCacheKey = () => 'anatomica_iris_parallax_v4';
  mat.onBeforeCompile = (shader) => {
    const irisMapHook = /* glsl */ `
#ifdef USE_MAP
  vec2 irisUv = vMapUv;
  vec3 gIrisT = vec3( 1.0, 0.0, 0.0 );
  vec3 gIrisB = vec3( 0.0, 1.0, 0.0 );
  #ifdef FLAT_SHADED
    vec3 gIrisN = normalize( cross( dFdx( vViewPosition ), dFdy( vViewPosition ) ) );
  #else
    vec3 gIrisN = normalize( vNormal );
    #ifdef DOUBLE_SIDED
      gIrisN *= ( gl_FrontFacing ? 1.0 : -1.0 );
    #endif
  #endif
  float gIrisValid = 0.0;
  float gIrisR = 1.0;
  if ( vMapUv.x >= 0.22 ) {
    vec2 dc = vMapUv - vec2( 0.50, 0.50 );
    gIrisR = length( dc );
    if ( gIrisR < 0.47 ) {
      vec3 dPdx = dFdx( -vViewPosition );
      vec3 dPdy = dFdy( -vViewPosition );
      vec2 dUVdx = dFdx( vMapUv );
      vec2 dUVdy = dFdy( vMapUv );
      float det = dUVdx.x * dUVdy.y - dUVdy.x * dUVdx.y;
      if ( abs( det ) > 1e-7 ) {
        float invDet = 1.0 / det;
        vec3 rawT = ( dPdx * dUVdy.y - dPdy * dUVdx.y ) * invDet;
        vec3 rawB = ( dPdy * dUVdx.x - dPdx * dUVdy.x ) * invDet;
        vec3 pT = rawT - gIrisN * dot( rawT, gIrisN );
        vec3 pB = rawB - gIrisN * dot( rawB, gIrisN );
        float lenT = length( pT );
        float lenB = length( pB );
        if ( lenT > 1e-5 && lenB > 1e-5 ) {
          gIrisT = pT / lenT;
          gIrisB = pB / lenB;
          gIrisValid = 1.0;
          // Anterior-chamber Snell refraction parallax (cornea IOR = 1.376, tapered smoothly to 0 at limbus r>=0.46)
          vec3 Vdir = normalize( vViewPosition );
          vec3 refr = refract( -Vdir, gIrisN, 1.0 / 1.376 );
          float refrZ = max( abs( dot( refr, gIrisN ) ), 0.28 );
          float taper = 1.0 - smoothstep( 0.24, 0.46, gIrisR );
          float parallaxDepth = 0.042;
          vec2 shift = vec2( dot( refr, gIrisT ), dot( refr, gIrisB ) ) / refrZ * ( parallaxDepth * taper );
          float sLen = length( shift );
          if ( sLen > 0.045 ) shift *= 0.045 / sLen;
          irisUv = clamp( vMapUv + shift, vec2( 0.225, 0.01 ), vec2( 0.99, 0.99 ) );
        }
      }
    }
  }
  vec4 sampledDiffuseColor = texture2D( map, irisUv );
  diffuseColor *= sampledDiffuseColor;
#endif
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      irisMapHook
    );

    const irisCausticHook = /* glsl */ `
#if NUM_DIR_LIGHTS > 0 && defined( USE_MAP )
  if ( gIrisValid > 0.5 && gIrisR > 0.11 && gIrisR < 0.44 ) {
    vec3 lDir = normalize( directionalLights[ 0 ].direction );
    vec2 lTan = vec2( dot( lDir, gIrisT ), dot( lDir, gIrisB ) );
    float lTanLen = length( lTan );
    if ( lTanLen > 0.05 ) {
      vec2 lTanU = lTan / lTanLen;
      vec2 pRadU = ( irisUv - vec2( 0.50, 0.50 ) ) / max( length( irisUv - vec2( 0.50, 0.50 ) ), 1e-4 );
      // Opposing-side corneal caustic scatter: light entering one side brightens opposite stroma
      float opp = pow( saturate( dot( -lTanU, pRadU ) ), 2.0 );
      float ringEnv = smoothstep( 0.11, 0.20, gIrisR ) * ( 1.0 - smoothstep( 0.34, 0.44, gIrisR ) );
      vec3 keyClamped = min( directionalLights[ 0 ].color, vec3( 1.25 ) );
      outgoingLight += diffuseColor.rgb * keyClamped * ( opp * ringEnv * 0.28 );
    }
  }
#endif
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      irisCausticHook + '\n#include <opaque_fragment>'
    );
  };
}

function applyHairAnisotropicSheenShader(mat, { isBeard = false } = {}) {
  // Seam-free UV-tangent Kajiya-Kay dual-lobe sheen + subtle edge rim scatter (WebGL2, HDR-safe)
  mat.customProgramCacheKey = () => (isBeard ? 'anatomica_beard_aniso_v3' : 'anatomica_hair_aniso_v3');
  mat.onBeforeCompile = (shader) => {
    const exp1 = isBeard ? '64.0' : '92.0';
    const w1 = isBeard ? '0.036' : '0.082';
    const exp2 = isBeard ? '24.0' : '30.0';
    const w2 = isBeard ? '0.042' : '0.092';
    const rimW = isBeard ? '0.045' : '0.090';
    const hairPars = /* glsl */ `
float anatomicaStrandSpec( vec3 T, vec3 H, float expVal ) {
  float dotTH = dot( T, H );
  float sinTH = sqrt( max( 1.0 - dotTH * dotTH, 0.0 ) );
  return pow( sinTH, expVal );
}
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_physical_pars_fragment>',
      '#include <lights_physical_pars_fragment>\n' + hairPars
    );
    const hairHook = /* glsl */ `
#if NUM_DIR_LIGHTS > 0
  {
    vec3 hairN = normalize( normal );
    vec3 hairV = normalize( vViewPosition );
    // Consistent view-space vertical flow reference (prevents 180-deg flip across mirrored UV seams!)
    vec3 upRef = normalize( ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz );
    vec3 refT = upRef - hairN * dot( upRef, hairN );
    vec3 hairT = length( refT ) > 1e-4 ? normalize( refT ) : normalize( cross( hairN, vec3( 1.0, 0.0, 0.0 ) ) + vec3( 0.0, 0.001, 0.0 ) );
    #ifdef USE_MAP
      vec3 dPdx = dFdx( -vViewPosition );
      vec3 dPdy = dFdy( -vViewPosition );
      vec2 dUVdx = dFdx( vMapUv );
      vec2 dUVdy = dFdy( vMapUv );
      float uvDet = dUVdx.x * dUVdy.y - dUVdy.x * dUVdx.y;
      if ( abs( uvDet ) > 1e-6 ) {
        vec3 rawTv = ( dPdy * dUVdx.x - dPdx * dUVdy.x ) / uvDet;
        vec3 projTv = rawTv - hairN * dot( rawTv, hairN );
        float tvLen = length( projTv );
        if ( tvLen > 1e-4 && tvLen < 1e4 ) {
          projTv /= tvLen;
          if ( dot( projTv, hairT ) < 0.0 ) projTv = -projTv;
          hairT = normalize( mix( hairT, projTv, 0.72 ) );
        }
      }
    #endif
    float shiftJitter = 0.0;
    #ifdef USE_ROUGHNESSMAP
      shiftJitter = ( texture2D( roughnessMap, vRoughnessMapUv ).b - 0.5 ) * 0.14;
    #endif
    // Clamp HDR key light so dark espresso/black hair keeps a silky ribbon sheen (never washes silver!)
    vec3 keyCol = min( directionalLights[ 0 ].color, vec3( 1.25 ) );
    vec3 hairL = normalize( directionalLights[ 0 ].direction );
    vec3 hairH = normalize( hairL + hairV );
    vec3 t1 = normalize( hairT + hairN * ( 0.10 + shiftJitter ) );
    vec3 t2 = normalize( hairT + hairN * ( -0.15 + shiftJitter * 1.1 ) );
    float wrapNL = saturate( dot( hairN, hairL ) * 0.55 + 0.45 );
    float hairLuma = dot( diffuseColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) );
    float lumaScale = mix( 0.55, 1.0, saturate( hairLuma * 4.5 ) );
    float spec1 = anatomicaStrandSpec( t1, hairH, ${exp1} ) * ${w1} * lumaScale;
    float spec2 = anatomicaStrandSpec( t2, hairH, ${exp2} ) * ${w2} * mix( 0.58, 1.0, saturate( hairLuma * 3.5 ) );
    vec3 primaryCol = mix( vec3( 1.0, 0.96, 0.92 ), diffuseColor.rgb * 2.8 + vec3( 0.08 ), 0.55 );
    vec3 secondaryCol = diffuseColor.rgb * 2.4 + vec3( 0.03 );
    vec3 kkSpec = ( spec1 * primaryCol + spec2 * secondaryCol ) * keyCol * wrapNL;
    #if NUM_DIR_LIGHTS > 2
      vec3 rimColHdr = min( directionalLights[ 2 ].color, vec3( 1.0 ) );
      vec3 rimL = normalize( directionalLights[ 2 ].direction );
      float fresnel = pow( 1.0 - saturate( abs( dot( hairN, hairV ) ) ), 3.4 );
      float backScatter = smoothstep( 0.05, 0.60, dot( hairV, -rimL ) );
      vec3 rimTint = diffuseColor.rgb * 2.1 + vec3( 0.04 );
      kkSpec += rimTint * rimColHdr * ( fresnel * backScatter * ${rimW} * lumaScale );
    #endif
    outgoingLight += kkSpec;
  }
#endif
`;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      hairHook + '\n#include <opaque_fragment>'
    );
  };
}

function createMaterialForTag(tag, obj, detailCtx = null) {
  const origMat = obj.material || {};
  const hasVertexColor = Boolean(obj.geometry?.attributes?.color);
  const baseColor = origMat.color ? origMat.color.clone() : new THREE.Color(0xffffff);
  const isBacklitThinTear = obj.name === 'lacrimal_meniscus' || obj.parent?.name === 'lacrimal_meniscus';
  const skinParams =
    obj?.userData?.anatomica_skin_params ||
    obj?.parent?.userData?.anatomica_skin_params ||
    origMat?.userData?.anatomica_skin_params ||
    null;

  switch (tag) {
    case 'skin': {
      if (skinParams) {
        const isFace = obj.name === 'M_Face' || obj.parent?.name === 'M_Face';
        const nScale = typeof skinParams.normal_scale === 'number' ? skinParams.normal_scale : 0.24;
        const aoInt = typeof skinParams.ao_intensity === 'number' ? skinParams.ao_intensity : 0.30;
        const ccVal = typeof skinParams.clearcoat === 'number' ? skinParams.clearcoat : 0.0;
        const ccRough = ccVal > 0.18 ? Math.max(0.14, 0.50 - (ccVal - 0.14) * 1.1) : 0.50;
        const rawSpecInt = typeof skinParams.specular_intensity === 'number' ? skinParams.specular_intensity : 0.22;
        const specInt = ccVal > 0.01
          ? Math.min(0.72, rawSpecInt * 1.42)
          : Math.min(0.43, rawSpecInt * 1.60);
        const mat = new THREE.MeshPhysicalMaterial({
          color: baseColor,
          map: origMat.map || null,
          normalMap: origMat.normalMap || null,
          normalScale: new THREE.Vector2(nScale, nScale),
          roughnessMap: origMat.roughnessMap || null,
          aoMap: origMat.aoMap || null,
          aoMapIntensity: origMat.aoMap ? Math.min(aoInt, 0.34) : 0.0,
          roughness: origMat.roughnessMap ? 1.0 : 0.70,
          metalness: 0.0,
          clearcoat: ccVal,
          clearcoatRoughness: ccRough,
          clearcoatRoughnessMap: origMat.roughnessMap || null,
          sheen: 0.12,
          sheenRoughness: 0.86,
          sheenColor: new THREE.Color(0xf4f0ee),
          ior: 1.38,
          specularIntensity: specInt,
          envMapIntensity: 0.38,
          side: origMat.side ?? THREE.FrontSide,
        });
        applySkinSSSShader(mat, skinParams, detailCtx, { isFace });
        obj.castShadow = true;
        obj.receiveShadow = true;
        return mat;
      }

      // Backward-compatible v2 FLAME skin material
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

    case 'eye_sclera': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        map: origMat.map || null,
        transparent: true,
        opacity: origMat.opacity ?? 1.0,
        roughness: 0.08,
        metalness: 0.0,
        ior: 1.376,
        clearcoat: 0.9,
        clearcoatRoughness: 0.04,
        specularIntensity: 0.85,
        envMapIntensity: 0.42,
        depthWrite: true,
        side: THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 1;
      return mat;
    }

    case 'eye_iris': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        map: origMat.map || null,
        roughness: 0.44,
        metalness: 0.0,
        clearcoat: 0.0,
        specularIntensity: 0.18,
        envMapIntensity: 0.22,
        side: THREE.FrontSide,
      });
      if (origMat.map) {
        applyIrisParallaxShader(mat);
      }
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 0;
      return mat;
    }

    case 'eye_cornea_additive': {
      const glassyBoost = Number(
        obj?.userData?.anatomica_glassy_boost ||
        obj?.parent?.userData?.anatomica_glassy_boost ||
        origMat?.userData?.anatomica_glassy_boost ||
        0
      );
      const gb = Math.max(0, Math.min(1, glassyBoost));
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0x000000,
        transparent: true,
        opacity: 0.72 + 0.24 * gb,
        blending: THREE.AdditiveBlending,
        roughness: 0.06 - 0.03 * gb,
        metalness: 0.0,
        ior: 1.376,
        clearcoat: 1.0,
        clearcoatRoughness: 0.05 - 0.03 * gb,
        specularIntensity: 1.0,
        envMapIntensity: 0.22 + 0.28 * gb,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 4;
      return mat;
    }

    case 'wet_film': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0x000000,
        transparent: true,
        opacity: 0.42,
        blending: THREE.AdditiveBlending,
        roughness: 0.03,
        metalness: 0.0,
        ior: 1.333,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        specularIntensity: 0.90,
        envMapIntensity: 0.85,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 4;
      return mat;
    }

    case 'wet_blood': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        roughness: 0.14,
        metalness: 0.0,
        ior: 1.36,
        clearcoat: 0.92,
        clearcoatRoughness: 0.08,
        specularIntensity: 0.85,
        envMapIntensity: 0.45,
        side: THREE.FrontSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = true;
      return mat;
    }

    case 'eye_blend': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        map: origMat.map || null,
        transparent: true,
        opacity: origMat.opacity ?? 1.0,
        depthWrite: false,
        roughness: 0.20,
        metalness: 0.0,
        clearcoat: 0.70,
        clearcoatRoughness: 0.12,
        envMapIntensity: 0.35,
        side: THREE.DoubleSide,
      });
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 2;
      return mat;
    }

    case 'lacrimal_meniscus': {
      if (origMat.map) {
        const mat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff,
          map: origMat.map,
          transparent: true,
          opacity: origMat.opacity ?? 1.0,
          roughness: 0.015,
          metalness: 0.0,
          ior: 1.333,
          clearcoat: 1.0,
          clearcoatRoughness: 0.01,
          specularIntensity: 1.0,
          envMapIntensity: 1.35,
          depthWrite: false,
          side: origMat.side ?? THREE.FrontSide,
        });
        obj.castShadow = false;
        obj.receiveShadow = false;
        obj.renderOrder = 3;
        return mat;
      }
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

    case 'beard':
    case 'hair': {
      const isBeard = tag === 'beard';
      const isSoftBlend = Boolean(origMat.transparent);
      const sheenCol = isBeard ? new THREE.Color(0x5a4c42) : new THREE.Color(0x6b5c50);
      if (isSoftBlend) {
        // Single soft alpha-blend pass for already-transparent wispy newborn hair (infant_wispy)
        const mat = new THREE.MeshPhysicalMaterial({
          color: baseColor,
          map: origMat.map || null,
          normalMap: origMat.normalMap || null,
          normalScale: new THREE.Vector2(0.55, 0.55),
          roughnessMap: origMat.roughnessMap || null,
          alphaTest: 0.01,
          transparent: true,
          depthWrite: false,
          roughness: origMat.roughnessMap ? 1.0 : 0.58,
          metalness: 0.0,
          sheen: 0.12,
          sheenRoughness: 0.64,
          sheenColor: sheenCol,
          envMapIntensity: 0.38,
          side: THREE.DoubleSide,
        });
        applyHairAnisotropicSheenShader(mat, { isBeard });
        obj.castShadow = false;
        obj.receiveShadow = true;
        obj.renderOrder = 2;
        return mat;
      }

      // Dual-Pass Hair/Beard Rendering:
      //  1. Core pass (depth-write alphaTest + alphaToCoverage; only hair casts shadow to prevent beard shadow acne!)
      //  Beard uses higher coreAlphaTest=0.62 so short beards/goatees/edges render smoothly through soft alpha-blended wispMat!
      const coreAlphaTest = isBeard ? 0.62 : 0.48;
      const coreMat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        normalScale: new THREE.Vector2(isBeard ? 0.62 : 0.55, isBeard ? 0.62 : 0.55),
        roughnessMap: origMat.roughnessMap || null,
        alphaTest: coreAlphaTest,
        transparent: false,
        depthWrite: true,
        alphaToCoverage: true,
        roughness: origMat.roughnessMap ? 1.0 : (isBeard ? 0.78 : 0.70),
        metalness: 0.0,
        specularIntensity: isBeard ? 0.14 : 0.22,
        sheen: isBeard ? 0.04 : 0.05,
        sheenRoughness: isBeard ? 0.78 : 0.72,
        sheenColor: sheenCol,
        envMapIntensity: isBeard ? 0.10 : 0.12,
        side: THREE.DoubleSide,
      });
      applyHairAnisotropicSheenShader(coreMat, { isBeard });
      obj.castShadow = !isBeard;
      obj.receiveShadow = true;
      obj.renderOrder = 1;
      if (!isBeard) {
        obj.customDepthMaterial = new THREE.MeshDepthMaterial({
          depthPacking: THREE.RGBADepthPacking,
          map: origMat.map || null,
          alphaTest: coreAlphaTest,
          side: THREE.DoubleSide,
        });
      }

      //  2. Wispy soft-edge pass (cloned post-traverse sharing geometry & morphTargetInfluences!)
      const wispMat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        normalScale: new THREE.Vector2(isBeard ? 0.58 : 0.50, isBeard ? 0.58 : 0.50),
        roughnessMap: origMat.roughnessMap || null,
        alphaTest: isBeard ? 0.04 : 0.14,
        transparent: true,
        depthWrite: false,
        opacity: isBeard ? 0.86 : 0.84,
        polygonOffset: true,
        polygonOffsetFactor: -0.5,
        polygonOffsetUnits: -0.5,
        roughness: origMat.roughnessMap ? 1.0 : (isBeard ? 0.78 : 0.70),
        metalness: 0.0,
        specularIntensity: isBeard ? 0.14 : 0.24,
        sheen: isBeard ? 0.04 : 0.06,
        sheenRoughness: isBeard ? 0.78 : 0.70,
        sheenColor: sheenCol,
        envMapIntensity: isBeard ? 0.10 : 0.16,
        side: THREE.DoubleSide,
      });
      applyHairAnisotropicSheenShader(wispMat, { isBeard });
      wispMat.userData = { ...(origMat?.userData || {}), anatomica_material: `${tag}_wisps` };
      obj.userData._anatomicaDualPassWisp = { mat: wispMat, isBeard, tag };
      return coreMat;
    }

    case 'eyebrows': {
      if (!origMat.map) {
        // Untextured fallback
        const mat = new THREE.MeshPhysicalMaterial({
          color: baseColor,
          roughness: 0.68,
          metalness: 0.0,
          sheen: 0.03,
          sheenRoughness: 0.78,
          sheenColor: baseColor.clone(),
          envMapIntensity: 0.12,
          side: THREE.DoubleSide,
        });
        obj.castShadow = false;
        obj.receiveShadow = true;
        return mat;
      }
      // Plan 3 / v4 Phase 3 dual-pass feathered-alpha eyebrow cards (core alphaToCoverage + soft wispy edge pass)
      const sheenCol = new THREE.Color(0x5a4c42);
      const coreMat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        normalScale: new THREE.Vector2(0.55, 0.55),
        alphaTest: 0.54,
        transparent: false,
        depthWrite: true,
        alphaToCoverage: true,
        roughness: 0.66,
        metalness: 0.0,
        specularIntensity: 0.26,
        sheen: 0.04,
        sheenRoughness: 0.76,
        sheenColor: sheenCol,
        envMapIntensity: 0.16,
        side: THREE.DoubleSide,
      });
      applyHairAnisotropicSheenShader(coreMat, { isBeard: true });
      obj.castShadow = false;
      obj.receiveShadow = true;
      obj.renderOrder = 2;

      const wispMat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: origMat.map || null,
        normalMap: origMat.normalMap || null,
        normalScale: new THREE.Vector2(0.50, 0.50),
        alphaTest: 0.01,
        transparent: true,
        depthWrite: false,
        opacity: 0.92,
        polygonOffset: true,
        polygonOffsetFactor: -0.5,
        polygonOffsetUnits: -0.5,
        roughness: 0.66,
        metalness: 0.0,
        specularIntensity: 0.26,
        sheen: 0.04,
        sheenRoughness: 0.76,
        sheenColor: sheenCol,
        envMapIntensity: 0.16,
        side: THREE.DoubleSide,
      });
      applyHairAnisotropicSheenShader(wispMat, { isBeard: true });
      wispMat.userData = { ...(origMat?.userData || {}), anatomica_material: 'eyebrows_wisps' };
      obj.userData._anatomicaDualPassWisp = { mat: wispMat, isBeard: true, tag: 'eyebrows' };
      return coreMat;
    }

    case 'eyelashes': {
      if (origMat.transparent) {
        // Phase 4 ICT feathered alpha-blend multi-layered eyelashes
        const mat = new THREE.MeshPhysicalMaterial({
          color: baseColor,
          map: origMat.map || null,
          transparent: true,
          alphaTest: 0.02,
          depthWrite: false,
          roughness: 0.56,
          metalness: 0.0,
          sheen: 0.08,
          envMapIntensity: 0.25,
          side: THREE.DoubleSide,
        });
        obj.castShadow = false;
        obj.receiveShadow = false;
        obj.renderOrder = 3;
        return mat;
      }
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
      if (origMat.map) {
        // Phase 4 ICT gradient upper-eyelid shadow & corner AO
        const mat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff,
          map: origMat.map,
          transparent: true,
          opacity: origMat.opacity ?? 1.0,
          depthWrite: false,
          roughness: 0.95,
          metalness: 0.0,
          envMapIntensity: 0.0,
          side: THREE.DoubleSide,
        });
        obj.castShadow = false;
        obj.receiveShadow = false;
        obj.renderOrder = 2;
        return mat;
      }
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
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: origMat.roughnessMap || null,
        aoMap: origMat.aoMap || null,
        aoMapIntensity: origMat.aoMap ? 0.86 : 0.0,
        roughness: origMat.roughnessMap ? 1.0 : 0.88,
        metalness: 0.0,
        sheen: 0.36,
        sheenRoughness: 0.86,
        sheenColor: new THREE.Color(0xd8dde4),
        envMapIntensity: 0.45,
        side: THREE.DoubleSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'teeth': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: origMat.map ? 0xffffff : baseColor,
        map: origMat.map || null,
        roughness: 0.28,
        metalness: 0.0,
        ior: 1.52,
        clearcoat: 0.36,
        clearcoatRoughness: 0.18,
        envMapIntensity: 0.38,
        side: origMat.side ?? THREE.FrontSide,
      });
      obj.castShadow = true;
      obj.receiveShadow = true;
      return mat;
    }

    case 'mucosa': {
      const mat = new THREE.MeshPhysicalMaterial({
        color: origMat.map ? 0xffffff : baseColor,
        map: origMat.map || null,
        roughness: 0.34,
        metalness: 0.0,
        clearcoat: 0.42,
        clearcoatRoughness: 0.22,
        envMapIntensity: 0.35,
        side: THREE.DoubleSide,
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

export function upgradeGltfMaterials(root, detailCtx = null) {
  const summary = {
    hasShirt: false,
    parts: [],
    materials: {},
    morphTargets: new Set(),
    morphBindings: [],
    skinUniforms: [],
  };
  const pendingWispClones = [];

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
    const nextMat = createMaterialForTag(tag, obj, detailCtx);
    if (nextMat) {
      nextMat.userData = { ...(oldMat?.userData || {}), ...nextMat.userData, anatomica_material: tag || 'legacy_vertex' };
      const isFaceNode = obj.name === 'M_Face' || obj.parent?.name === 'M_Face';
      if (isFaceNode && nextMat.userData._sssUniforms) {
        summary.skinUniforms.push(nextMat.userData._sssUniforms);
      }
      obj.material = nextMat;
      if (oldMat && oldMat !== nextMat && typeof oldMat.dispose === 'function') {
        oldMat.dispose();
      }
      const wispSpec = obj.userData._anatomicaDualPassWisp;
      if (wispSpec && obj.parent) {
        pendingWispClones.push({ obj, wispSpec });
        delete obj.userData._anatomicaDualPassWisp;
      }
    }
    const partName = obj.name || obj.parent?.name || `mesh_${summary.parts.length}`;
    summary.parts.push(partName);
    summary.materials[partName] = tag || 'legacy';
  });

  // Attach wispy soft-edge clones AFTER traverse (never mutate parent children during traversal!)
  for (const { obj, wispSpec } of pendingWispClones) {
    const wispClone = new THREE.Mesh(obj.geometry, wispSpec.mat);
    wispClone.name = `${obj.name || wispSpec.tag}_wisps`;
    wispClone.position.copy(obj.position);
    wispClone.quaternion.copy(obj.quaternion);
    wispClone.scale.copy(obj.scale);
    wispClone.visible = obj.visible;
    wispClone.castShadow = false;
    wispClone.receiveShadow = true;
    wispClone.renderOrder = 3;
    if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
      wispClone.morphTargetDictionary = obj.morphTargetDictionary;
      wispClone.morphTargetInfluences = obj.morphTargetInfluences;
    }
    obj.parent.add(wispClone);
    summary.parts.push(wispClone.name);
    summary.materials[wispClone.name] = `${wispSpec.tag}_wisps`;
  }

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
    if (obj.customDepthMaterial) materials.add(obj.customDepthMaterial);
    const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
    for (const m of mats) {
      materials.add(m);
      for (const val of Object.values(m)) {
        if (val && val.isTexture && !val.userData?._anatomicaSharedTexture) {
          textures.add(val);
        }
      }
    }
  });

  for (const tex of textures) tex.dispose();
  for (const mat of materials) mat.dispose();
  for (const geom of geometries) geom.dispose();
}

export function getCameraPreset(view, hasShirt) {
  const yCenter = hasShirt ? -0.14 : -0.04;
  const zDist = hasShirt ? 5.60 : 4.92;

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
        position: [0, 0.21, 2.32],
        target: [0, 0.20, 0.35],
      };
    case 'mouth':
      return {
        position: [0, -0.22, 2.32],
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

function createStudioVignetteTexture(stops = ANATOMICA_LIGHTING_PRESETS.studio.vignetteStops) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(256, 224, 16, 256, 224, 362);
  grad.addColorStop(0.0, stops[0] || '#353b47');
  grad.addColorStop(0.48, stops[1] || '#22262f');
  grad.addColorStop(1.0, stops[2] || '#13161c');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function getThemeBgHex() {
  return document.documentElement.classList.contains('dark') ? 0x18181b : 0xfafafa;
}

export function createAnatomicaViewer(container, options = {}) {
  const interactive = options.interactive !== false;
  const fillContainer = Boolean(options.fillContainer);
  const preserveDrawingBuffer = Boolean(options.preserveDrawingBuffer);
  const isCoarsePointer =
    interactive &&
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches;
  const maxInteractiveDpr = isCoarsePointer ? 1.5 : 2;
  const fixedPixelRatio = options.pixelRatio ?? (interactive ? Math.min(window.devicePixelRatio || 1, maxInteractiveDpr) : 1);
  const initialW = options.width || container.clientWidth || (fillContainer ? 960 : 380);
  const initialH = options.height || (fillContainer ? (container.clientHeight || 620) : 290);

  const scene = new THREE.Scene();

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
  const roomEnvTarget = pmremGenerator.fromScene(roomEnv, 0.04);
  roomEnv.dispose();

  let hdriEnvTarget = null;
  let hdriLoadPromise = null;
  let studioVignetteTex = null;
  let currentLightingMode = 'clinical';
  let activeEnvSource = 'room';
  const microDetailCtx = createMicroDetailTextures(renderer);

  scene.environment = roomEnvTarget.texture;
  scene.environmentIntensity = options.environmentIntensity ?? ANATOMICA_VIEWER_CONFIG.environmentIntensity;

  const cfg = ANATOMICA_VIEWER_CONFIG;
  const maxTexSize = renderer.capabilities?.maxTextureSize || 2048;
  const shadowMapSize = isCoarsePointer
    ? 1024
    : (maxTexSize >= 2048 ? cfg.keyLight.shadowMapSize : 1024);
  const keyLight = new THREE.DirectionalLight(cfg.keyLight.color, cfg.keyLight.intensity);
  keyLight.position.set(...cfg.keyLight.position);
  keyLight.target.position.set(0, -0.05, 0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
  keyLight.shadow.camera.near = 0.8;
  keyLight.shadow.camera.far = 6.5;
  keyLight.shadow.camera.left = -1.05;
  keyLight.shadow.camera.right = 1.05;
  keyLight.shadow.camera.top = 1.05;
  keyLight.shadow.camera.bottom = -1.05;
  keyLight.shadow.bias = -0.0003;
  keyLight.shadow.normalBias = 0.014;
  keyLight.shadow.radius = 2.5;
  scene.add(keyLight);
  scene.add(keyLight.target);

  const fillLight = new THREE.DirectionalLight(cfg.fillLight.color, cfg.fillLight.intensity);
  fillLight.position.set(...cfg.fillLight.position);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(cfg.rimLight.color, cfg.rimLight.intensity);
  rimLight.position.set(...cfg.rimLight.position);
  scene.add(rimLight);

  const hemiLight = new THREE.HemisphereLight(0xe8eef7, 0x3a322d, 0.0);
  scene.add(hemiLight);

  const controls = interactive ? new OrbitControls(camera, renderer.domElement) : null;
  if (controls) {
    controls.enableDamping = true;
  }

  let currentRoot = null;
  let currentRig = buildRigDefaults(null);
  let morphBindings = [];
  let skinUniforms = [];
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

  const ensureHdriEnvLoaded = (hdriUrl) => {
    if (hdriEnvTarget) {
      return Promise.resolve('hdri');
    }
    if (hdriLoadPromise) {
      return hdriLoadPromise;
    }
    hdriLoadPromise = new Promise((resolve) => {
      const rgbeLoader = new RGBELoader();
      rgbeLoader.setDataType(THREE.HalfFloatType);
      rgbeLoader.load(
        hdriUrl,
        (hdrTex) => {
          if (!alive) {
            hdrTex.dispose();
            resolve('disposed');
            return;
          }
          try {
            hdrTex.mapping = THREE.EquirectangularReflectionMapping;
            const target = pmremGenerator.fromEquirectangular(hdrTex);
            hdrTex.dispose();
            hdriEnvTarget = target;
            if (currentLightingMode === 'studio') {
              scene.environment = hdriEnvTarget.texture;
              activeEnvSource = 'hdri';
            }
            resolve('hdri');
          } catch (err) {
            hdrTex.dispose();
            console.warn('Anatomica HDRI PMREM failed; falling back to RoomEnvironment:', err);
            activeEnvSource = 'room_fallback';
            resolve('room_fallback');
          }
        },
        undefined,
        (err) => {
          console.warn('Anatomica HDRI load failed; falling back to RoomEnvironment:', err);
          if (currentLightingMode === 'studio') {
            scene.environment = roomEnvTarget.texture;
          }
          activeEnvSource = 'room_fallback';
          resolve('room_fallback');
        }
      );
    });
    return hdriLoadPromise;
  };

  const setLightingMode = (mode, modeOpts = {}) => {
    const nextMode = mode === 'studio' ? 'studio' : 'clinical';
    currentLightingMode = nextMode;
    const preset = ANATOMICA_LIGHTING_PRESETS[nextMode];

    renderer.toneMapping = preset.toneMapping;
    renderer.toneMappingExposure = preset.exposure;
    scene.environmentIntensity = preset.environmentIntensity;

    keyLight.color.setHex(preset.keyLight.color);
    keyLight.intensity = preset.keyLight.intensity;
    keyLight.position.set(...preset.keyLight.position);
    keyLight.shadow.camera.updateProjectionMatrix();

    fillLight.color.setHex(preset.fillLight.color);
    fillLight.intensity = preset.fillLight.intensity;
    fillLight.position.set(...preset.fillLight.position);

    rimLight.color.setHex(preset.rimLight.color);
    rimLight.intensity = preset.rimLight.intensity;
    rimLight.position.set(...preset.rimLight.position);

    hemiLight.color.setHex(preset.hemiLight.skyColor);
    hemiLight.groundColor.setHex(preset.hemiLight.groundColor);
    hemiLight.intensity = preset.hemiLight.intensity;

    if (preset.bgType === 'vignette') {
      if (!studioVignetteTex) {
        studioVignetteTex = createStudioVignetteTexture(preset.vignetteStops);
      }
      scene.background = studioVignetteTex;
    } else {
      const solidHex = modeOpts.bgHex ?? (interactive ? getThemeBgHex() : preset.bgHex);
      scene.background = new THREE.Color(solidHex);
    }

    if (preset.envSource === 'hdri') {
      if (hdriEnvTarget) {
        scene.environment = hdriEnvTarget.texture;
        activeEnvSource = 'hdri';
      } else {
        scene.environment = roomEnvTarget.texture;
        activeEnvSource = 'room_loading';
        ensureHdriEnvLoaded(preset.hdriUrl);
      }
    } else {
      scene.environment = roomEnvTarget.texture;
      activeEnvSource = 'room';
    }
  };

  const whenEnvironmentReady = () => {
    const envP =
      currentLightingMode !== 'studio' || hdriEnvTarget !== null
        ? Promise.resolve(activeEnvSource)
        : activeEnvSource === 'room_fallback'
          ? Promise.resolve('room_fallback')
          : hdriLoadPromise || ensureHdriEnvLoaded(ANATOMICA_LIGHTING_PRESETS.studio.hdriUrl);
    return Promise.all([envP, microDetailCtx.promise]).then(([envRes]) => {
      if (skinUniforms.length > 0) {
        for (const u of skinUniforms) {
          if (u.uMicroPoreMap && microDetailCtx.poreTex) u.uMicroPoreMap.value = microDetailCtx.poreTex;
          if (u.uLipDetailMap && microDetailCtx.lipTex) u.uLipDetailMap.value = microDetailCtx.lipTex;
        }
      }
      return envRes;
    });
  };

  const initialLightingMode = options.lightingMode ?? (interactive ? 'studio' : 'clinical');
  setLightingMode(initialLightingMode, { bgHex: options.bgHex });
  if (options.bgHex !== undefined && options.bgHex !== null) {
    scene.background = new THREE.Color(options.bgHex);
  }
  if (options.toneMapping !== undefined) {
    renderer.toneMapping = options.toneMapping;
  }
  if (options.exposure !== undefined) {
    renderer.toneMappingExposure = options.exposure;
  }
  if (options.environmentIntensity !== undefined) {
    scene.environmentIntensity = options.environmentIntensity;
  }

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
    const bL = Math.max(0.0, Math.min(1.0, Number(weightsObj?.brow_left) || 0.0));
    const bR = Math.max(0.0, Math.min(1.0, Number(weightsObj?.brow_right) || 0.0));
    for (const u of skinUniforms) {
      if (u.uBrowRaiseL) u.uBrowRaiseL.value = bL;
      if (u.uBrowRaiseR) u.uBrowRaiseR.value = bR;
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
      pupil_dilate_left: 0,
      pupil_dilate_right: 0,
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
      // Subtle physiological pupillary light reflex: constricts as penlight crosses center axis
      const distCenter = Math.min(1.0, Math.hypot(gx, gy) / 1.15);
      const pupilReflex = Math.max(0.0, Math.min(0.55, 0.55 * distCenter));
      out.pupil_dilate_left = pupilReflex;
      out.pupil_dilate_right = pupilReflex;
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
    skinUniforms = [];
    currentRig = buildRigDefaults(null);
  };

  const loadGlb = (glbUrl) =>
    new Promise((resolve, reject) => {
      loader.load(
        glbUrl,
        (gltf) => {
          disposeCurrentModel();
          const summary = upgradeGltfMaterials(gltf.scene, microDetailCtx);
          currentRig = buildRigDefaults(gltf.asset?.extras);
          morphBindings = summary.morphBindings || [];
          skinUniforms = summary.skinUniforms || [];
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

  const disposeEnvResources = () => {
    roomEnvTarget.dispose();
    if (hdriEnvTarget) {
      hdriEnvTarget.dispose();
      hdriEnvTarget = null;
    }
    if (studioVignetteTex) {
      studioVignetteTex.dispose();
      studioVignetteTex = null;
    }
    pmremGenerator.dispose();
    microDetailCtx.dispose();
  };

  if (interactive) {
    let lastMs = performance.now();
    const animate = (nowMs) => {
      if (!alive || !document.body.contains(renderer.domElement)) {
        alive = false;
        renderer.domElement.removeEventListener('pointermove', onPointerMove);
        renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
        if (resizeObs) resizeObs.disconnect();
        if (controls) controls.dispose();
        disposeCurrentModel();
        disposeEnvResources();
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
    disposeEnvResources();
    renderer.dispose();
  };

  return {
    scene,
    camera,
    renderer,
    controls,
    setView,
    setLightingMode,
    getLightingMode: () => currentLightingMode,
    getEnvironmentSource: () => activeEnvSource,
    whenEnvironmentReady,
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
  window._threeReady = { THREE, OrbitControls, GLTFLoader, RoomEnvironment, RGBELoader };
  window._activeScenes = window._activeScenes || [];

  window.updateThreeTheme = function () {
    const hex = getThemeBgHex();
    window._activeScenes = window._activeScenes.filter((entry) => {
      if (!document.body.contains(entry.domElement)) return false;
      if (entry.viewer?.getLightingMode?.() === 'clinical') {
        entry.scene.background = new THREE.Color(hex);
      }
      return true;
    });
  };

  window.setAll3DLightingMode = function (mode) {
    const next = mode === 'studio' ? 'studio' : 'clinical';
    window._activeScenes = window._activeScenes.filter((entry) => {
      if (!document.body.contains(entry.domElement)) return false;
      entry.viewer?.setLightingMode?.(next);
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
      lightingMode: options.lightingMode || 'studio',
    });
    window._activeScenes.push({
      scene: viewer.scene,
      viewer,
      domElement: viewer.renderer.domElement,
    });

    container._dispose = viewer.dispose;
    container._resetView = (mode) => viewer.setView(mode);
    container._setExamAction = (action) => viewer.setExamAction(action);
    container._setPenlight = (enabled) => viewer.setPenlight(enabled);
    container._setSeverity = (val01) => viewer.setSeverity(val01);
    container._getRigInfo = () => viewer.getRigInfo();
    container._setLightingMode = (mode) => viewer.setLightingMode(mode);
    container._getLightingMode = () => viewer.getLightingMode();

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

  let _offscreenCaptureViewer = null;
  let _offscreenCaptureHost = null;
  let _captureChain = Promise.resolve();

  function _nextAnimFrame() {
    return new Promise((resolve) => requestAnimationFrame(() => resolve()));
  }

  window.captureGlbClinicalPng = function (glbUrl, opts = {}) {
    const size = Math.max(256, Math.min(1024, Number(opts.size || 1024)));
    const lightingMode = opts.lightingMode === 'studio' ? 'studio' : 'clinical';

    const task = async () => {
      if (!_offscreenCaptureHost) {
        _offscreenCaptureHost = document.createElement('div');
        _offscreenCaptureHost.setAttribute('aria-hidden', 'true');
        _offscreenCaptureHost.style.cssText =
          'position:fixed;left:-9999px;top:-9999px;width:1024px;height:1024px;pointer-events:none;visibility:hidden;overflow:hidden;';
        document.body.appendChild(_offscreenCaptureHost);
      }
      if (!_offscreenCaptureViewer) {
        _offscreenCaptureViewer = createAnatomicaViewer(_offscreenCaptureHost, {
          interactive: false,
          preserveDrawingBuffer: true,
          pixelRatio: 1,
          width: size,
          height: size,
          lightingMode,
        });
      }
      const viewer = _offscreenCaptureViewer;
      _offscreenCaptureHost.style.width = `${size}px`;
      _offscreenCaptureHost.style.height = `${size}px`;
      viewer.resize(size, size);
      viewer.setLightingMode(lightingMode);
      await viewer.whenEnvironmentReady();
      try {
        await viewer.loadGlb(glbUrl);
        viewer.applyExamState({
          examAction: opts.examAction || 'neutral',
          severity: opts.severity !== undefined ? opts.severity : 0.5,
          morphWeights: opts.morphWeights || null,
        });
        viewer.setView(opts.view || 'front');
        viewer.renderNow();
        await _nextAnimFrame();
        viewer.renderNow();
        await _nextAnimFrame();
        return viewer.renderer.domElement.toDataURL('image/png');
      } finally {
        viewer.disposeCurrentModel();
      }
    };

    const run = _captureChain.then(task, task);
    _captureChain = run.catch(() => {});
    return run;
  };
}
