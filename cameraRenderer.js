/**
 * Stage 2: Priority-Ordered Camera Read-Only Shading Pass (Every Frame)
 *
 * - Renders scene surfels ordered by priorityLevel (1 -> 2 -> 3 -> 4 -> 0).
 * - Reads integratedColor, levelColors, and outRays strictly from GPU DataTextures
 *   uploaded when Stage 1 finishes (ZERO lighting/shadow/tree math when moving camera).
 * - Computes view-dependent PBR specular in fragment shader by comparing viewDir
 *   against cached outRays (reflectDir + carriedRadiance) using roughness & metallic.
 * - Applies ACES Filmic tonemapping + sRGB conversion.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { MATERIALS } from './geometryCache.js';
import { createProceduralPBRTextures } from './textures.js';

export const VIEW_MODES = {
  FINAL_COMBINED: 0,
  PRIORITY_MAP: 1,
  MULTI_HIT_MERGE: 2,
  PRUNING_HEATMAP: 3,
  TREE_BRANCHES: 4,
};

const MAX_OUT_RAYS = 24;
const SURFACE_TEX_WIDTH = 8;
const OUT_RAYS_TEX_WIDTH = MAX_OUT_RAYS * 2;

const LEVEL_COLORS_HEX = {
  1: [0.96, 0.77, 0.26], // Gold
  2: [0.13, 0.83, 0.93], // Cyan
  3: [0.91, 0.27, 0.79], // Magenta
  4: [0.65, 0.55, 0.98], // Violet
};

const SURFEL_VERT = /* glsl */ `
  attribute vec3 aFaceNormal;
  attribute vec3 aBarycentric;
  attribute vec2 aUV;
  attribute float aTriID;
  attribute vec3 aVertLvl1;
  attribute vec3 aVertLvl2;
  attribute vec3 aVertLvl3;
  attribute vec3 aVertLvl4;

  out vec3 vWorldPos;
  out vec3 vSmoothNormal;
  out vec3 vFaceNormal;
  out vec3 vBarycentric;
  out vec2 vUV;
  out vec3 vVertLvl1;
  out vec3 vVertLvl2;
  out vec3 vVertLvl3;
  out vec3 vVertLvl4;
  flat out int vTriID;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vSmoothNormal = normalize(mat3(modelMatrix) * normal);
    vFaceNormal = normalize(mat3(modelMatrix) * aFaceNormal);
    vBarycentric = aBarycentric;
    vUV = aUV;
    vVertLvl1 = aVertLvl1;
    vVertLvl2 = aVertLvl2;
    vVertLvl3 = aVertLvl3;
    vVertLvl4 = aVertLvl4;
    vTriID = int(aTriID + 0.5);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const SURFEL_FRAG = /* glsl */ `
  precision highp float;
  precision highp int;
  precision highp sampler2DArray;

  uniform sampler2D uSurfaceDataTex;
  uniform sampler2D uOutRaysTex;
  uniform sampler2DArray uAlbedoMaps;
  uniform sampler2DArray uNormalMaps;
  uniform sampler2DArray uRoughnessMaps;
  uniform sampler2DArray uMetallicAOMaps;
  uniform int uViewMode;
  uniform float uRenderMaxLevel;
  uniform int uSelectedTriID;
  uniform bool uShowWireframe;
  uniform bool uUsePBRTextures;
  uniform float uExposure;

  in vec3 vWorldPos;
  in vec3 vSmoothNormal;
  in vec3 vFaceNormal;
  in vec3 vBarycentric;
  in vec2 vUV;
  in vec3 vVertLvl1;
  in vec3 vVertLvl2;
  in vec3 vVertLvl3;
  in vec3 vVertLvl4;
  flat in int vTriID;

  out vec4 fragColor;

  const int MAX_RAYS = ${MAX_OUT_RAYS};
  const float PI = 3.14159265359;

  vec3 srgbToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  float distributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
  }

  float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
  }

  float geometrySmith(float NdotV, float NdotL, float roughness) {
    return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
  }

  vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
  }

  vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv, vec3 mapN) {
    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;

    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    return normalize(TBN * mapN);
  }

  vec3 acesFilmic(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
  }

  vec3 linearToSRGB(vec3 c) {
    vec3 clamped = max(c, vec3(0.0));
    vec3 low = clamped * 12.92;
    vec3 high = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
    return mix(low, high, step(vec3(0.0031308), clamped));
  }

  float edgeFactor(vec3 bary, float widthPx) {
    vec3 d = fwidth(bary);
    vec3 a3 = smoothstep(vec3(0.0), d * widthPx, bary);
    return min(min(a3.x, a3.y), a3.z);
  }

  void main() {
    vec4 meta = texelFetch(uSurfaceDataTex, ivec2(0, vTriID), 0);
    vec4 lvl1 = texelFetch(uSurfaceDataTex, ivec2(1, vTriID), 0);
    vec4 lvl2 = texelFetch(uSurfaceDataTex, ivec2(2, vTriID), 0);
    vec4 lvl3 = texelFetch(uSurfaceDataTex, ivec2(3, vTriID), 0);
    vec4 lvl4 = texelFetch(uSurfaceDataTex, ivec2(4, vTriID), 0);
    vec4 matInfo = texelFetch(uSurfaceDataTex, ivec2(5, vTriID), 0);
    vec4 extraInfo = texelFetch(uSurfaceDataTex, ivec2(6, vTriID), 0);

    float priorityLevel = meta.x;
    float incomingCount = meta.z;
    int rayCount = min(int(meta.w + 0.5), MAX_RAYS);

    float lateIntegrations = lvl1.w;
    float prunedGate1 = lvl2.w;
    float prunedCycles = lvl4.w;

    vec3 albedo = matInfo.rgb;
    float roughness = matInfo.a;
    float metallic = extraInfo.x;
    float matLayer = extraInfo.w;

    vec3 N = normalize(vSmoothNormal);
    vec3 Nf = normalize(vFaceNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);

    vec3 texAlbedo = albedo;
    float texRoughness = roughness;
    float texMetallic = metallic;
    float texAO = 1.0;
    vec3 Nmapped = N;

    if (uUsePBRTextures) {
      vec3 uvw = vec3(vUV, matLayer);
      texAlbedo = srgbToLinear(texture(uAlbedoMaps, uvw).rgb);
      vec3 mapN = texture(uNormalMaps, uvw).xyz * 2.0 - 1.0;
      texRoughness = texture(uRoughnessMaps, uvw).r;
      vec3 mao = texture(uMetallicAOMaps, uvw).rgb;
      texMetallic = mao.r;
      texAO = mao.g;
      Nmapped = perturbNormal(N, vWorldPos, vUV, mapN);
    }

    bool isVisibleAtStep = (priorityLevel >= 0.5) && (priorityLevel <= uRenderMaxLevel + 0.1);
    float wire = 1.0 - edgeFactor(vBarycentric, 1.05);

    vec3 outColor = vec3(0.0);

    if (uViewMode == ${VIEW_MODES.FINAL_COMBINED}) {
      vec3 diffuseGI = vec3(0.0);
      vec3 specular = vec3(0.0);

      // Smoothly interpolated per-vertex GI filtered by uRenderMaxLevel
      if (uRenderMaxLevel >= 0.9) diffuseGI += vVertLvl1;
      if (uRenderMaxLevel >= 1.9) diffuseGI += vVertLvl2;
      if (uRenderMaxLevel >= 2.9) diffuseGI += vVertLvl3;
      if (uRenderMaxLevel >= 3.9) diffuseGI += vVertLvl4;

      float hasSmoothLight = dot(diffuseGI, vec3(1.0));
      if (isVisibleAtStep || hasSmoothLight > 0.001) {
        // Cook-Torrance GGX PBR Specular + Bounce-Tree directional normal relief
        float NdotV = max(dot(Nmapped, V), 0.001);
        vec3 F0 = mix(vec3(0.04), texAlbedo, texMetallic);
        float r = clamp(texRoughness, 0.06, 1.0);

        float diffWeightSum = 0.0;
        float diffMappedSum = 0.0;
        float diffFlatSum = 0.0;

        for (int k = 0; k < MAX_RAYS; k++) {
          if (k >= rayCount) break;
          vec4 rDirLvl = texelFetch(uOutRaysTex, ivec2(2 * k, vTriID), 0);
          float srcLvl = rDirLvl.w;
          if (srcLvl < 0.5 || srcLvl > uRenderMaxLevel + 0.1) continue;

          vec4 rRad = texelFetch(uOutRaysTex, ivec2(2 * k + 1, vTriID), 0);
          vec3 Rface = normalize(rDirLvl.xyz);

          // Recover incoming direction L around face normal, then evaluate Cook-Torrance GGX
          vec3 L = normalize(reflect(-Rface, Nf));
          float NdotLFlat = max(dot(N, L), 0.0);
          float NdotL = max(dot(Nmapped, L), 0.0);

          float radWeight = dot(rRad.rgb, vec3(0.333));
          diffWeightSum += radWeight;
          diffMappedSum += radWeight * NdotL;
          diffFlatSum += radWeight * NdotLFlat;

          if (NdotL > 0.0) {
            vec3 H = normalize(V + L);
            float NdotH = max(dot(Nmapped, H), 0.0);
            float VdotH = max(dot(V, H), 0.0);

            float NDF = distributionGGX(NdotH, r);
            float G = geometrySmith(NdotV, NdotL, r);
            vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);

            vec3 specBRDF = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
            specular += specBRDF * rRad.rgb * NdotL * mix(0.85, 1.45, texMetallic);
          }
        }

        // Apply albedo detail ratio, AO, and Bounce-Tree driven normal-map micro-relief
        if (uUsePBRTextures) {
          vec3 detailRatio = texAlbedo / max(albedo, vec3(0.05));
          vec3 fallbackL = normalize(N * 0.85 + vec3(-0.28, 0.22, 0.32));
          float fallbackRatio = max(dot(Nmapped, fallbackL), 0.1) / max(dot(N, fallbackL), 0.25);
          float rayRatio = diffFlatSum > 0.02 ? (diffMappedSum / diffFlatSum) : fallbackRatio;
          float reliefRatio = mix(fallbackRatio, rayRatio, smoothstep(0.0, 0.12, diffWeightSum));
          float microRelief = clamp(mix(1.0, reliefRatio, 0.82), 0.45, 1.48);
          diffuseGI = diffuseGI * detailRatio * texAO * microRelief;
        }

        // Subtle ambient floor on reached surfaces so deep colors retain shape
        diffuseGI += texAlbedo * (1.0 - texMetallic) * texAO * 0.008;

        // Cornell-room IBL reflection term for metallic and dielectric PBR surfaces
        vec3 Rview = reflect(-V, Nmapped);
        vec3 roomEnv = mix(
          vec3(0.28, 0.27, 0.25),
          vec3(0.58, 0.55, 0.50),
          clamp(Rview.y * 0.5 + 0.5, 0.0, 1.0)
        );
        // Subtle red/green wall reflection tint along -X / +X
        roomEnv = mix(roomEnv, vec3(0.65, 0.12, 0.10), clamp(-Rview.x, 0.0, 1.0) * 0.55);
        roomEnv = mix(roomEnv, vec3(0.12, 0.60, 0.18), clamp(Rview.x, 0.0, 1.0) * 0.55);
        vec3 Fenv = fresnelSchlickRoughness(NdotV, F0, r);
        float envBounceScale = (uRenderMaxLevel >= 1.9 ? 1.0 : 0.45) * (0.25 + 0.75 * texAO);
        specular += Fenv * roomEnv * envBounceScale * mix(0.65, 1.0, texMetallic);
      } else {
        // Unreached at current Priority Render Step: subtle silhouette
        diffuseGI = vec3(0.004);
      }

      vec3 hdr = (diffuseGI + specular) * uExposure;
      outColor = linearToSRGB(acesFilmic(hdr));
      if (uShowWireframe) {
        outColor = mix(outColor, vec3(0.45, 0.65, 0.9), wire * 0.35);
      }
    } else if (uViewMode == ${VIEW_MODES.PRIORITY_MAP}) {
      vec3 levelCol = vec3(0.145, 0.16, 0.195); // Unlit dark gray
      if (isVisibleAtStep) {
        if (priorityLevel < 1.5) {
          levelCol = vec3(0.96, 0.77, 0.26); // Level 1 = Gold
        } else if (priorityLevel < 2.5) {
          levelCol = vec3(0.13, 0.83, 0.93); // Level 2 = Cyan
        } else if (priorityLevel < 3.5) {
          levelCol = vec3(0.91, 0.27, 0.79); // Level 3 = Magenta
        } else {
          levelCol = vec3(0.65, 0.55, 0.98); // Level 4 = Violet
        }
      }
      float shade = 0.76 + 0.24 * max(dot(Nf, normalize(vec3(0.3, 0.8, 0.5))), 0.0);
      outColor = levelCol * shade;
      outColor = mix(outColor, vec3(0.05, 0.06, 0.08), wire * 0.55);
    } else if (uViewMode == ${VIEW_MODES.MULTI_HIT_MERGE}) {
      vec3 mergeCol = vec3(0.09, 0.10, 0.13);
      if (isVisibleAtStep) {
        if (lateIntegrations > 0.5) {
          float t = clamp(log2(1.0 + lateIntegrations) / 4.0, 0.0, 1.0);
          mergeCol = mix(vec3(0.98, 0.58, 0.14), vec3(0.98, 0.20, 0.36), t);
        } else if (incomingCount > 1.5) {
          float t = clamp((incomingCount - 2.0) / 8.0, 0.0, 1.0);
          mergeCol = mix(vec3(0.12, 0.68, 0.95), vec3(0.16, 0.88, 0.58), t);
        } else {
          mergeCol = vec3(0.21, 0.28, 0.39);
        }
      }
      float shade = 0.78 + 0.22 * max(dot(Nf, normalize(vec3(0.25, 0.85, 0.45))), 0.0);
      outColor = mergeCol * shade;
      outColor = mix(outColor, vec3(0.04, 0.05, 0.07), wire * 0.5);
    } else if (uViewMode == ${VIEW_MODES.PRUNING_HEATMAP}) {
      float g1Norm = clamp(log2(1.0 + prunedGate1) / 8.5, 0.0, 1.0);
      float cycNorm = clamp(log2(1.0 + prunedCycles) / 4.2, 0.0, 1.0);
      vec3 g1Col = mix(
        vec3(0.07, 0.09, 0.14),
        mix(vec3(0.96, 0.76, 0.12), vec3(0.94, 0.23, 0.18), clamp((g1Norm - 0.35) / 0.65, 0.0, 1.0)),
        g1Norm
      );
      vec3 cycCol = vec3(0.78, 0.35, 0.98) * cycNorm;
      vec3 heatCol = clamp(g1Col + cycCol * 0.85, 0.0, 1.0);
      float shade = 0.82 + 0.18 * max(dot(Nf, normalize(vec3(0.25, 0.85, 0.45))), 0.0);
      outColor = heatCol * shade;
      outColor = mix(outColor, vec3(0.04, 0.05, 0.07), wire * 0.45);
    } else if (uViewMode == ${VIEW_MODES.TREE_BRANCHES}) {
      float shade = 0.22 + 0.22 * max(dot(Nf, normalize(vec3(0.3, 0.8, 0.5))), 0.0);
      vec3 ghostCol = albedo * shade * 0.42;
      outColor = mix(ghostCol, vec3(0.22, 0.30, 0.44), wire * 0.55);
    }

    if (vTriID == uSelectedTriID) {
      outColor = mix(outColor, vec3(1.0, 1.0, 1.0), 0.35 + wire * 0.65);
    }

    fragColor = vec4(outColor, 1.0);
  }
`;

const BRANCH_VERT = /* glsl */ `
  attribute float aBranchLevel;
  attribute vec3 aBranchColor;
  uniform float uRenderMaxLevel;

  out vec3 vColor;
  out float vVisible;

  void main() {
    vColor = aBranchColor;
    vVisible = (aBranchLevel <= uRenderMaxLevel + 0.1) ? 1.0 : 0.0;
    gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
  }
`;

const BRANCH_FRAG = /* glsl */ `
  precision highp float;
  in vec3 vColor;
  in float vVisible;
  out vec4 fragColor;

  void main() {
    if (vVisible < 0.5) discard;
    fragColor = vec4(vColor, 0.82);
  }
`;

export class CameraRenderer {
  constructor(container, onCameraActivity = null, onLightGizmoMoved = null) {
    this.container = container;
    this.onCameraActivity = onCameraActivity;
    this.onLightGizmoMoved = onLightGizmoMoved;

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x090b10, 1);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();

    const aspect = container.clientWidth / Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(44, aspect, 0.08, 60);
    this.camera.position.set(0.0, 2.05, 6.15);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0.0, 1.9, -0.15);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 1.6;
    this.controls.maxDistance = 12.0;
    this.controls.maxPolarAngle = Math.PI * 0.88;
    this.controls.update();

    this.controls.addEventListener('change', () => {
      if (this.onCameraActivity) this.onCameraActivity();
    });

    this.triangleCount = 0;
    this.surfaceDataArray = null;
    this.outRaysDataArray = null;
    this.surfaceDataTex = null;
    this.outRaysTex = null;

    this.surfelGeometry = new THREE.BufferGeometry();
    this.surfelMaterial = null;
    this.surfelMesh = null;

    this.branchGeometry = new THREE.BufferGeometry();
    this.branchMaterial = null;
    this.branchLines = null;

    this.lightGizmos = [];
    this.activeLightGizmoIndex = -1;
    this.transformControls = null;
    this.selectedTriID = -1;
    this.viewMode = VIEW_MODES.FINAL_COMBINED;
    this.renderMaxLevel = 3;
    this.showWireframe = false;
    this.usePBRTextures = true;
    this.pbrTextures = createProceduralPBRTextures();

    this._initMaterialsAndHelpers();
    this._handleResize = this.resize.bind(this);
    window.addEventListener('resize', this._handleResize);
  }

  _initMaterialsAndHelpers() {
    this.branchMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: BRANCH_VERT,
      fragmentShader: BRANCH_FRAG,
      uniforms: {
        uRenderMaxLevel: { value: this.renderMaxLevel },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.branchLines = new THREE.LineSegments(this.branchGeometry, this.branchMaterial);
    this.branchLines.visible = false;
    this.branchLines.frustumCulled = false;
    this.scene.add(this.branchLines);

    // Light position gizmos
    for (let i = 0; i < 2; i++) {
      const group = new THREE.Group();
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.075, 16, 12),
        new THREE.MeshBasicMaterial({ color: i === 0 ? 0xffdfb0 : 0x9ecbff })
      );
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.105, 0.125, 24),
        new THREE.MeshBasicMaterial({
          color: i === 0 ? 0xffc66e : 0x67b6ff,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.75,
        })
      );
      group.add(core);
      group.add(ring);
      this.scene.add(group);
      this.lightGizmos.push({ group, core, ring });
    }

    // 3D TransformControls for direct light dragging
    this.transformControls = new TransformControls(this.camera, this.renderer.domElement);
    this.transformControls.setMode('translate');
    this.transformControls.setSize(0.65);
    this.transformControls.addEventListener('dragging-changed', (e) => {
      this.controls.enabled = !e.value;
    });
    this.transformControls.addEventListener('objectChange', () => {
      const idx = this.activeLightGizmoIndex;
      if (idx < 0 || idx >= this.lightGizmos.length) return;
      const p = this.lightGizmos[idx].group.position;
      // Clamp light safely inside Cornell Box interior
      p.x = Math.max(-1.75, Math.min(1.75, p.x));
      p.y = Math.max(0.35, Math.min(3.85, p.y));
      p.z = Math.max(-1.75, Math.min(1.75, p.z));
      if (this.onLightGizmoMoved) {
        this.onLightGizmoMoved(idx, [p.x, p.y, p.z]);
      }
    });
    const gizmoHelper = this.transformControls.getHelper
      ? this.transformControls.getHelper()
      : this.transformControls;
    this.scene.add(gizmoHelper);
  }

  _ensureTextures(N) {
    if (this.triangleCount === N && this.surfaceDataTex) return;
    this.triangleCount = N;

    this.surfaceDataArray = new Float32Array(SURFACE_TEX_WIDTH * N * 4);
    this.outRaysDataArray = new Float32Array(OUT_RAYS_TEX_WIDTH * N * 4);

    if (this.surfaceDataTex) this.surfaceDataTex.dispose();
    if (this.outRaysTex) this.outRaysTex.dispose();

    this.surfaceDataTex = new THREE.DataTexture(
      this.surfaceDataArray,
      SURFACE_TEX_WIDTH,
      N,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.surfaceDataTex.minFilter = THREE.NearestFilter;
    this.surfaceDataTex.magFilter = THREE.NearestFilter;
    this.surfaceDataTex.generateMipmaps = false;

    this.outRaysTex = new THREE.DataTexture(
      this.outRaysDataArray,
      OUT_RAYS_TEX_WIDTH,
      N,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.outRaysTex.minFilter = THREE.NearestFilter;
    this.outRaysTex.magFilter = THREE.NearestFilter;
    this.outRaysTex.generateMipmaps = false;

    if (!this.surfelMaterial) {
      this.surfelMaterial = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: SURFEL_VERT,
        fragmentShader: SURFEL_FRAG,
        uniforms: {
          uSurfaceDataTex: { value: this.surfaceDataTex },
          uOutRaysTex: { value: this.outRaysTex },
          uAlbedoMaps: { value: this.pbrTextures.albedoMaps },
          uNormalMaps: { value: this.pbrTextures.normalMaps },
          uRoughnessMaps: { value: this.pbrTextures.roughnessMaps },
          uMetallicAOMaps: { value: this.pbrTextures.metallicAOMaps },
          uViewMode: { value: this.viewMode },
          uRenderMaxLevel: { value: this.renderMaxLevel },
          uSelectedTriID: { value: this.selectedTriID },
          uShowWireframe: { value: this.showWireframe },
          uUsePBRTextures: { value: this.usePBRTextures },
          uExposure: { value: 1.35 },
        },
        side: THREE.FrontSide,
      });

      this.surfelMesh = new THREE.Mesh(this.surfelGeometry, this.surfelMaterial);
      this.surfelMesh.frustumCulled = false;
      this.scene.add(this.surfelMesh);
    } else {
      this.surfelMaterial.uniforms.uSurfaceDataTex.value = this.surfaceDataTex;
      this.surfelMaterial.uniforms.uOutRaysTex.value = this.outRaysTex;
    }
  }

  /**
   * Synchronizes GPU buffers and DataTextures from Stage 0 + Stage 1 caches.
   * Called ONLY after Stage 1 solves — NEVER during camera orbit/pan/zoom.
   */
  syncFromCache(geometryCache, bounceSolver, lights) {
    const N = geometryCache.triangleCount;
    this._ensureTextures(N);

    const cache = bounceSolver.surfaceLightCache;
    const verts = geometryCache.worldVertices;
    const vNorms = geometryCache.worldVertexNormals;
    const fNorms = geometryCache.worldNormal;
    const uvs = geometryCache.worldUVs;
    const centroids = geometryCache.worldCentroid;
    const matIDs = geometryCache.materialID;
    const objIDs = geometryCache.objectID;

    // 1. Upload SurfaceLightCache into DataTextures
    const surfData = this.surfaceDataArray;
    const outData = this.outRaysDataArray;
    outData.fill(0);

    for (let i = 0; i < N; i++) {
      const node = cache[i];
      const mat = MATERIALS[matIDs[i]];
      const base = i * SURFACE_TEX_WIDTH * 4;

      // Texel 0: (priorityLevel, hasEmitted, incomingHits.length, outRays.length)
      surfData[base + 0] = node.priorityLevel;
      surfData[base + 1] = node.hasEmitted ? 1 : 0;
      surfData[base + 2] = node.incomingHits.length;
      surfData[base + 3] = Math.min(node.outRays.length, MAX_OUT_RAYS);

      // Texel 1: (level1.rgb, lateIntegrations)
      surfData[base + 4] = node.levelColors[0][0];
      surfData[base + 5] = node.levelColors[0][1];
      surfData[base + 6] = node.levelColors[0][2];
      surfData[base + 7] = node.lateIntegrations;

      // Texel 2: (level2.rgb, prunedGate1)
      surfData[base + 8] = node.levelColors[1][0];
      surfData[base + 9] = node.levelColors[1][1];
      surfData[base + 10] = node.levelColors[1][2];
      surfData[base + 11] = node.prunedGate1;

      // Texel 3: (level3.rgb, prunedGate2)
      surfData[base + 12] = node.levelColors[2][0];
      surfData[base + 13] = node.levelColors[2][1];
      surfData[base + 14] = node.levelColors[2][2];
      surfData[base + 15] = node.prunedGate2;

      // Texel 4: (level4.rgb, prunedCycles)
      surfData[base + 16] = node.levelColors[3][0];
      surfData[base + 17] = node.levelColors[3][1];
      surfData[base + 18] = node.levelColors[3][2];
      surfData[base + 19] = node.prunedCycles;

      // Texel 5: (albedo.rgb, roughness)
      surfData[base + 20] = mat.albedo[0];
      surfData[base + 21] = mat.albedo[1];
      surfData[base + 22] = mat.albedo[2];
      surfData[base + 23] = mat.roughness;

      // Texel 6: (metallic, integratedIntensity, objectID, texLayer)
      surfData[base + 24] = mat.metallic;
      surfData[base + 25] = node.integratedIntensity;
      surfData[base + 26] = objIDs[i];
      surfData[base + 27] = mat.texLayer !== undefined ? mat.texLayer : matIDs[i];

      // Texel 7: (centroid.xyz, 1)
      const c3 = i * 3;
      surfData[base + 28] = centroids[c3];
      surfData[base + 29] = centroids[c3 + 1];
      surfData[base + 30] = centroids[c3 + 2];
      surfData[base + 31] = 1.0;

      // Pack outRays: prioritize earliest priority hits + strongest radiance
      const rays = node.outRays;
      if (rays.length > 0) {
        let selected = rays;
        if (rays.length > MAX_OUT_RAYS) {
          selected = [...rays].sort((a, b) => {
            if (a.sourceLevel === 1 && b.sourceLevel !== 1) return -1;
            if (b.sourceLevel === 1 && a.sourceLevel !== 1) return 1;
            const ra = a.carriedRadiance[0] + a.carriedRadiance[1] + a.carriedRadiance[2];
            const rb = b.carriedRadiance[0] + b.carriedRadiance[1] + b.carriedRadiance[2];
            return rb - ra;
          });
        }
        const count = Math.min(selected.length, MAX_OUT_RAYS);
        const rBase = i * OUT_RAYS_TEX_WIDTH * 4;
        for (let k = 0; k < count; k++) {
          const r = selected[k];
          const slot = rBase + k * 8;
          outData[slot + 0] = r.reflectDir[0];
          outData[slot + 1] = r.reflectDir[1];
          outData[slot + 2] = r.reflectDir[2];
          outData[slot + 3] = r.sourceLevel;

          outData[slot + 4] = r.carriedRadiance[0];
          outData[slot + 5] = r.carriedRadiance[1];
          outData[slot + 6] = r.carriedRadiance[2];
          outData[slot + 7] = 1.0;
        }
      }
    }

    this.surfaceDataTex.needsUpdate = true;
    this.outRaysTex.needsUpdate = true;

    // 2. Build Smooth Per-Vertex GI Cache (averaging levelColors across shared smooth vertices per object)
    const vertexGroups = new Map();
    const q = (v) => Math.round(v * 2000);
    for (let t = 0; t < N; t++) {
      const oid = objIDs[t];
      const n3 = t * 3;
      const fnx = fNorms[n3],
        fny = fNorms[n3 + 1],
        fnz = fNorms[n3 + 2];
      const area = Math.max(geometryCache.surfaceArea[t], 1e-5);
      const node = cache[t];

      for (let v = 0; v < 3; v++) {
        const p3 = t * 9 + v * 3;
        const key = `${oid}:${q(verts[p3])},${q(verts[p3 + 1])},${q(verts[p3 + 2])}`;
        let list = vertexGroups.get(key);
        if (!list) {
          list = [];
          vertexGroups.set(key, list);
        }
        list.push({ t, fnx, fny, fnz, area, node });
      }
    }

    const triVertColors = new Float32Array(N * 3 * 12); // 3 verts * 4 levels * 3 floats
    for (let t = 0; t < N; t++) {
      const oid = objIDs[t];
      const n3 = t * 3;
      const fnx = fNorms[n3],
        fny = fNorms[n3 + 1],
        fnz = fNorms[n3 + 2];

      for (let v = 0; v < 3; v++) {
        const p3 = t * 9 + v * 3;
        const key = `${oid}:${q(verts[p3])},${q(verts[p3 + 1])},${q(verts[p3 + 2])}`;
        const list = vertexGroups.get(key);

        let wSum = 0;
        let l1r = 0, l1g = 0, l1b = 0;
        let l2r = 0, l2g = 0, l2b = 0;
        let l3r = 0, l3g = 0, l3b = 0;
        let l4r = 0, l4g = 0, l4b = 0;

        for (let k = 0; k < list.length; k++) {
          const item = list[k];
          // Keep hard edges (e.g. box corners) sharp
          if (fnx * item.fnx + fny * item.fny + fnz * item.fnz < 0.45) continue;
          const w = item.area;
          wSum += w;
          const lc = item.node.levelColors;
          l1r += lc[0][0] * w; l1g += lc[0][1] * w; l1b += lc[0][2] * w;
          l2r += lc[1][0] * w; l2g += lc[1][1] * w; l2b += lc[1][2] * w;
          l3r += lc[2][0] * w; l3g += lc[2][1] * w; l3b += lc[2][2] * w;
          l4r += lc[3][0] * w; l4g += lc[3][1] * w; l4b += lc[3][2] * w;
        }

        const invW = wSum > 0 ? 1.0 / wSum : 1.0;
        const dst = (t * 3 + v) * 12;
        triVertColors[dst + 0] = l1r * invW;
        triVertColors[dst + 1] = l1g * invW;
        triVertColors[dst + 2] = l1b * invW;
        triVertColors[dst + 3] = l2r * invW;
        triVertColors[dst + 4] = l2g * invW;
        triVertColors[dst + 5] = l2b * invW;
        triVertColors[dst + 6] = l3r * invW;
        triVertColors[dst + 7] = l3g * invW;
        triVertColors[dst + 8] = l3b * invW;
        triVertColors[dst + 9] = l4r * invW;
        triVertColors[dst + 10] = l4g * invW;
        triVertColors[dst + 11] = l4b * invW;
      }
    }

    // 3. Build Priority-Ordered Geometry (Impact 1 -> Impact 2 -> Impact 3 -> Impact 4 -> Unlit)
    const buckets = [[], [], [], [], []]; // idx 0..3 = priority 1..4, idx 4 = priority 0 (unlit)
    for (let i = 0; i < N; i++) {
      const p = cache[i].priorityLevel;
      if (p >= 1 && p <= 4) buckets[p - 1].push(i);
      else buckets[4].push(i);
    }

    const positions = new Float32Array(N * 9);
    const normals = new Float32Array(N * 9);
    const faceNormals = new Float32Array(N * 9);
    const barycentrics = new Float32Array(N * 9);
    const uvAttr = new Float32Array(N * 6);
    const triIDs = new Float32Array(N * 3);
    const vertLvl1 = new Float32Array(N * 9);
    const vertLvl2 = new Float32Array(N * 9);
    const vertLvl3 = new Float32Array(N * 9);
    const vertLvl4 = new Float32Array(N * 9);

    this.surfelGeometry.clearGroups();
    let writeTri = 0;

    for (let bIdx = 0; bIdx < buckets.length; bIdx++) {
      const list = buckets[bIdx];
      const groupStartVert = writeTri * 3;

      for (let j = 0; j < list.length; j++) {
        const tri = list[j];
        const srcV = tri * 9;
        const srcN = tri * 3;
        const srcUV = tri * 6;
        const dstV = writeTri * 9;
        const dstUV = writeTri * 6;
        const dstT = writeTri * 3;

        for (let k = 0; k < 9; k++) {
          positions[dstV + k] = verts[srcV + k];
          normals[dstV + k] = vNorms[srcV + k];
        }
        for (let k = 0; k < 6; k++) {
          uvAttr[dstUV + k] = uvs[srcUV + k];
        }

        const fnx = fNorms[srcN];
        const fny = fNorms[srcN + 1];
        const fnz = fNorms[srcN + 2];
        for (let v = 0; v < 3; v++) {
          faceNormals[dstV + v * 3] = fnx;
          faceNormals[dstV + v * 3 + 1] = fny;
          faceNormals[dstV + v * 3 + 2] = fnz;
          triIDs[dstT + v] = tri;

          const vcSrc = (tri * 3 + v) * 12;
          const vcDst = dstV + v * 3;
          vertLvl1[vcDst] = triVertColors[vcSrc + 0];
          vertLvl1[vcDst + 1] = triVertColors[vcSrc + 1];
          vertLvl1[vcDst + 2] = triVertColors[vcSrc + 2];
          vertLvl2[vcDst] = triVertColors[vcSrc + 3];
          vertLvl2[vcDst + 1] = triVertColors[vcSrc + 4];
          vertLvl2[vcDst + 2] = triVertColors[vcSrc + 5];
          vertLvl3[vcDst] = triVertColors[vcSrc + 6];
          vertLvl3[vcDst + 1] = triVertColors[vcSrc + 7];
          vertLvl3[vcDst + 2] = triVertColors[vcSrc + 8];
          vertLvl4[vcDst] = triVertColors[vcSrc + 9];
          vertLvl4[vcDst + 1] = triVertColors[vcSrc + 10];
          vertLvl4[vcDst + 2] = triVertColors[vcSrc + 11];
        }

        // Barycentric coordinates
        barycentrics[dstV + 0] = 1;
        barycentrics[dstV + 1] = 0;
        barycentrics[dstV + 2] = 0;
        barycentrics[dstV + 3] = 0;
        barycentrics[dstV + 4] = 1;
        barycentrics[dstV + 5] = 0;
        barycentrics[dstV + 6] = 0;
        barycentrics[dstV + 7] = 0;
        barycentrics[dstV + 8] = 1;

        writeTri++;
      }

      if (list.length > 0) {
        this.surfelGeometry.addGroup(groupStartVert, list.length * 3, 0);
      }
    }

    this.surfelGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.surfelGeometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    this.surfelGeometry.setAttribute('aFaceNormal', new THREE.BufferAttribute(faceNormals, 3));
    this.surfelGeometry.setAttribute('aBarycentric', new THREE.BufferAttribute(barycentrics, 3));
    this.surfelGeometry.setAttribute('aUV', new THREE.BufferAttribute(uvAttr, 2));
    this.surfelGeometry.setAttribute('aTriID', new THREE.BufferAttribute(triIDs, 1));
    this.surfelGeometry.setAttribute('aVertLvl1', new THREE.BufferAttribute(vertLvl1, 3));
    this.surfelGeometry.setAttribute('aVertLvl2', new THREE.BufferAttribute(vertLvl2, 3));
    this.surfelGeometry.setAttribute('aVertLvl3', new THREE.BufferAttribute(vertLvl3, 3));
    this.surfelGeometry.setAttribute('aVertLvl4', new THREE.BufferAttribute(vertLvl4, 3));
    this.surfelGeometry.computeBoundingSphere();

    // 3. Build 3D Priority Tree Branch Lines
    const branches = bounceSolver.treeBranches;
    const bCount = branches.length;
    const linePos = new Float32Array(bCount * 6);
    const lineCol = new Float32Array(bCount * 6);
    const lineLvl = new Float32Array(bCount * 2);

    for (let i = 0; i < bCount; i++) {
      const br = branches[i];
      const p6 = i * 6;
      linePos[p6 + 0] = br.fromX;
      linePos[p6 + 1] = br.fromY;
      linePos[p6 + 2] = br.fromZ;
      linePos[p6 + 3] = br.toX;
      linePos[p6 + 4] = br.toY;
      linePos[p6 + 5] = br.toZ;

      const col = LEVEL_COLORS_HEX[br.level] || LEVEL_COLORS_HEX[4];
      const dim = br.isLate ? 1.0 : 0.78;
      lineCol[p6 + 0] = col[0] * dim;
      lineCol[p6 + 1] = col[1] * dim;
      lineCol[p6 + 2] = col[2] * dim;
      lineCol[p6 + 3] = col[0] * dim;
      lineCol[p6 + 4] = col[1] * dim;
      lineCol[p6 + 5] = col[2] * dim;

      lineLvl[i * 2] = br.level;
      lineLvl[i * 2 + 1] = br.level;
    }

    this.branchGeometry.setAttribute('position', new THREE.BufferAttribute(linePos, 3));
    this.branchGeometry.setAttribute('aBranchColor', new THREE.BufferAttribute(lineCol, 3));
    this.branchGeometry.setAttribute('aBranchLevel', new THREE.BufferAttribute(lineLvl, 1));
    this.branchGeometry.computeBoundingSphere();

    this.updateLightGizmos(lights);
  }

  updateLightGizmos(lights) {
    for (let i = 0; i < this.lightGizmos.length && i < lights.length; i++) {
      const l = lights[i];
      const g = this.lightGizmos[i];
      g.group.visible = l.enabled && l.intensity > 0;
      g.group.position.set(l.position[0], l.position[1], l.position[2]);
      const col = new THREE.Color(l.color[0], l.color[1], l.color[2]);
      g.core.material.color.copy(col);
      g.ring.material.color.copy(col);
      const s = 0.7 + Math.min(l.intensity / 30.0, 1.0) * 0.6;
      g.group.scale.setScalar(s);
    }
  }

  setViewMode(mode) {
    this.viewMode = mode;
    if (this.surfelMaterial) {
      this.surfelMaterial.uniforms.uViewMode.value = mode;
    }
    this.branchLines.visible = mode === VIEW_MODES.TREE_BRANCHES;
  }

  setRenderMaxLevel(maxLevel) {
    this.renderMaxLevel = maxLevel;
    if (this.surfelMaterial) {
      this.surfelMaterial.uniforms.uRenderMaxLevel.value = maxLevel;
    }
    if (this.branchMaterial) {
      this.branchMaterial.uniforms.uRenderMaxLevel.value = maxLevel;
    }
  }

  setWireframe(enabled) {
    this.showWireframe = enabled;
    if (this.surfelMaterial) {
      this.surfelMaterial.uniforms.uShowWireframe.value = enabled;
    }
  }

  setUsePBRTextures(enabled) {
    this.usePBRTextures = enabled;
    if (this.surfelMaterial) {
      this.surfelMaterial.uniforms.uUsePBRTextures.value = enabled;
    }
  }

  setSelectedTriID(triID) {
    this.selectedTriID = triID;
    if (this.surfelMaterial) {
      this.surfelMaterial.uniforms.uSelectedTriID.value = triID;
    }
  }

  setActiveLightGizmo(index) {
    this.activeLightGizmoIndex = index;
    if (index >= 0 && index < this.lightGizmos.length) {
      this.transformControls.attach(this.lightGizmos[index].group);
    } else {
      this.transformControls.detach();
    }
  }

  pickLightGizmo(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), this.camera);
    const cores = this.lightGizmos.map((g) => g.core);
    const hits = raycaster.intersectObjects(cores, false);
    if (hits.length > 0) {
      return cores.indexOf(hits[0].object);
    }
    return -1;
  }

  pickSurfel(clientX, clientY, bvh) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;

    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), this.camera);
    const o = raycaster.ray.origin;
    const d = raycaster.ray.direction;

    const hit = bvh.raycastNearest(o.x, o.y, o.z, d.x, d.y, d.z, -1);
    return hit.hit ? hit.triIndex : -1;
  }

  resize() {
    const w = this.container.clientWidth;
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  render() {
    this.controls.update();
    // Billboard light gizmo rings toward camera
    for (const g of this.lightGizmos) {
      g.ring.quaternion.copy(this.camera.quaternion);
    }
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    window.removeEventListener('resize', this._handleResize);
    if (this.transformControls) this.transformControls.dispose();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
