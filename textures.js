/**
 * Procedural PBR Texture Atlas Generator (WebGL2 DataArrayTexture layers)
 *
 * Generates 512x512 tileable PBR maps (Albedo, Tangent Normal, Roughness, Metallic/AO)
 * for all scene surfaces and selectable presets:
 *   0: Matte White (Architectural concrete/plaster panels - Back Wall, Floor, Ceiling)
 *   1: Matte Red (Textured brick/plaster stucco - Left Red Wall)
 *   2: Matte Green (Textured brick/plaster stucco - Right Green Wall)
 *   3: Sphere Preset A - Brushed Gold-Titanium
 *   4: Sphere Preset B - Hammered Copper
 *   5: Sphere Preset C - Carbon Fiber Weave
 *   6: Sphere Preset D - Matte Terracotta / Stone
 *   7: Box Preset A - Framed Wooden Crate
 *   8: Box Preset B - Woven Cotton Fabric
 *   9: Box Preset C - Corrugated Cardboard Carton
 *  10: Box Preset D - Carved Limestone
 *  11: Semi-Glossy Pillar - Veined Marble
 */

import * as THREE from 'three';

const TEX_SIZE = 512;
const LAYER_COUNT = 12;

function hash2(x, y, seed = 0) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function valueNoise(x, y, period, seed) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);

  const x0 = ((xi % period) + period) % period;
  const y0 = ((yi % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y1 = (y0 + 1) % period;

  const a = hash2(x0, y0, seed);
  const b = hash2(x1, y0, seed);
  const c = hash2(x0, y1, seed);
  const d = hash2(x1, y1, seed);

  return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
}

function fbm(u, v, baseFreq, octaves, seed) {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let freq = baseFreq;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise(u * freq, v * freq, freq, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return sum / norm;
}

function clamp01(x) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function toByte(x) {
  return Math.round(clamp01(x) * 255);
}

function generateLayerPixels(layerId, size) {
  const count = size * size;
  const albedo = new Uint8Array(count * 4);
  const roughness = new Uint8Array(count * 4);
  const metallicAO = new Uint8Array(count * 4);
  const heightMap = new Float32Array(count);

  let normalStrength = 3.2;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const p4 = idx * 4;

      let r = 0.8,
        g = 0.8,
        b = 0.8;
      let rough = 0.85;
      let metal = 0.0;
      let ao = 1.0;
      let h = 0.5;

      if (layerId === 0) {
        // Matte White: architectural plaster/concrete panels + crisp bevel seams (Back/Floor/Ceiling)
        const n1 = fbm(u, v, 8, 4, 11);
        const n2 = fbm(u, v, 32, 3, 37);
        const nFine = fbm(u, v, 64, 2, 71);
        const gx = Math.abs(((u * 3) % 1) - 0.5);
        const gy = Math.abs(((v * 3) % 1) - 0.5);
        const seam = Math.max(
          gx > 0.478 ? (gx - 0.478) / 0.022 : 0,
          gy > 0.478 ? (gy - 0.478) / 0.022 : 0
        );
        const tone = 0.85 + (n1 - 0.5) * 0.12 + (n2 - 0.5) * 0.08 + (nFine - 0.5) * 0.04 - seam * 0.18;
        r = tone * 1.01;
        g = tone * 0.99;
        b = tone * 0.95;
        rough = clamp01(0.82 + (n1 - 0.5) * 0.16 + seam * 0.12);
        ao = 1.0 - seam * 0.55;
        h = 0.58 + (n1 - 0.5) * 0.25 + (n2 - 0.5) * 0.16 + (nFine - 0.5) * 0.08 - seam * 0.55;
        normalStrength = 8.5;
      } else if (layerId === 1 || layerId === 2) {
        // Matte Red / Green Walls: painted brick + stucco relief
        const seed = layerId === 1 ? 101 : 202;
        const rows = 8;
        const cols = 4;
        const row = Math.floor(v * rows);
        const brickU = (u * cols + (row % 2) * 0.5) % 1;
        const brickV = (v * rows) % 1;
        const edgeX = Math.min(brickU, 1.0 - brickU);
        const edgeY = Math.min(brickV, 1.0 - brickV);
        const mortar = Math.max(
          edgeX < 0.045 ? 1.0 - edgeX / 0.045 : 0.0,
          edgeY < 0.08 ? 1.0 - edgeY / 0.08 : 0.0
        );
        const brickId = Math.floor(u * cols + (row % 2) * 0.5) % cols;
        const brickVar = hash2(brickId, row, seed) * 0.14 - 0.07;
        const stucco = fbm(u, v, 16, 4, seed + 29);
        const fine = fbm(u, v, 48, 2, seed + 61);
        const vary = brickVar + (stucco - 0.5) * 0.18 + (fine - 0.5) * 0.08 - mortar * 0.24;

        if (layerId === 1) {
          r = 0.87 + vary * 0.55;
          g = 0.14 + vary * 0.12 + mortar * 0.08;
          b = 0.12 + vary * 0.1 + mortar * 0.08;
        } else {
          r = 0.13 + vary * 0.1 + mortar * 0.08;
          g = 0.79 + vary * 0.48;
          b = 0.21 + vary * 0.15 + mortar * 0.08;
        }
        rough = clamp01(0.76 + (fine - 0.5) * 0.18 + mortar * 0.18);
        ao = 1.0 - mortar * 0.58;
        h = 0.65 + (stucco - 0.5) * 0.22 + (fine - 0.5) * 0.12 - mortar * 0.62;
        normalStrength = 10.5;
      } else if (layerId === 3) {
        // Sphere Preset A: Brushed Gold-Titanium
        const streak = valueNoise(u * 10, v * 128, 128, 303);
        const micro = fbm(u, v, 24, 3, 331);
        const brushed = (streak - 0.5) * 0.18 + (micro - 0.5) * 0.08;
        r = 0.95 + brushed * 0.35;
        g = 0.88 + brushed * 0.32;
        b = 0.74 + brushed * 0.28;
        rough = clamp01(0.15 + (streak - 0.5) * 0.12 + (micro - 0.5) * 0.08);
        metal = clamp01(0.9 + (micro - 0.5) * 0.06);
        ao = 0.94 + micro * 0.06;
        h = 0.5 + (streak - 0.5) * 0.34 + (micro - 0.5) * 0.14;
        normalStrength = 4.8;
      } else if (layerId === 4) {
        // Sphere Preset B: Hammered Copper
        const cellFreq = 12;
        const gx = u * cellFreq;
        const gy = v * cellFreq;
        const cx = Math.floor(gx);
        const cy = Math.floor(gy);
        let minD = 99;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = ((cx + dx) % cellFreq + cellFreq) % cellFreq;
            const ny = ((cy + dy) % cellFreq + cellFreq) % cellFreq;
            const px = cx + dx + 0.2 + 0.6 * hash2(nx, ny, 411);
            const py = cy + dy + 0.2 + 0.6 * hash2(nx, ny, 439);
            const d = Math.hypot(gx - px, gy - py);
            if (d < minD) minD = d;
          }
        }
        const dimple = clamp01(minD * 1.35);
        const patina = fbm(u, v, 16, 3, 457);
        r = 0.94 - (1.0 - dimple) * 0.14 + (patina - 0.5) * 0.08;
        g = 0.54 - (1.0 - dimple) * 0.1 + (patina - 0.5) * 0.08;
        b = 0.38 - (1.0 - dimple) * 0.08 + (patina - 0.5) * 0.06;
        rough = clamp01(0.2 + (1.0 - dimple) * 0.18 + (patina - 0.5) * 0.1);
        metal = 0.92;
        ao = 0.78 + dimple * 0.22;
        h = 0.35 + dimple * 0.55 + (patina - 0.5) * 0.1;
        normalStrength = 8.5;
      } else if (layerId === 5) {
        // Sphere Preset C: Carbon Fiber Weave
        const freq = 24;
        const tx = Math.floor(u * freq);
        const ty = Math.floor(v * freq);
        const fx = (u * freq) % 1;
        const fy = (v * freq) % 1;
        const isWarp = (tx + ty) % 2 === 0;
        const fiber = isWarp ? Math.sin(fx * Math.PI) : Math.sin(fy * Math.PI);
        const sheen = isWarp ? 0.26 : 0.16;
        r = sheen + fiber * 0.12;
        g = sheen + fiber * 0.12;
        b = sheen + 0.02 + fiber * 0.13;
        rough = clamp01(0.22 + (1.0 - fiber) * 0.28);
        metal = 0.45 + fiber * 0.2;
        ao = 0.65 + fiber * 0.35;
        h = 0.3 + fiber * 0.6;
        normalStrength = 4.0;
      } else if (layerId === 6) {
        // Sphere Preset D: Matte Terracotta / Ceramic Stone
        const n1 = fbm(u, v, 8, 4, 601);
        const n2 = fbm(u, v, 32, 3, 631);
        const pores = valueNoise(u * 48, v * 48, 48, 661);
        const pit = pores < 0.22 ? (0.22 - pores) * 2.5 : 0.0;
        r = 0.78 + (n1 - 0.5) * 0.14 - pit * 0.18;
        g = 0.46 + (n1 - 0.5) * 0.1 - pit * 0.12;
        b = 0.34 + (n1 - 0.5) * 0.08 - pit * 0.1;
        rough = clamp01(0.84 + (n2 - 0.5) * 0.14 + pit * 0.1);
        metal = 0.0;
        ao = 1.0 - pit * 0.35;
        h = 0.55 + (n1 - 0.5) * 0.2 + (n2 - 0.5) * 0.15 - pit * 0.45;
        normalStrength = 4.2;
      } else if (layerId === 7) {
        // Box Preset A: PBR Wooden Crate (chamfered frame, diagonal brace, satin grain, metal rivets)
        const grain = fbm(u * 2, v * 18, 16, 4, 709);
        const ring = Math.sin((u * 14 + grain * 2.8) * Math.PI * 2) * 0.5 + 0.5;

        // Smooth chamfered border & diagonal brace distances
        const dEdge = Math.min(u, 1.0 - u, v, 1.0 - v);
        const frameMask = clamp01((0.12 - dEdge) / 0.025);
        const dDiag = Math.abs(u - v);
        const diagMask = clamp01((0.072 - dDiag) / 0.022) * (1.0 - frameMask * 0.5);
        const raised = Math.max(frameMask, diagMask);

        // Recessed plank grooves inside the frame
        const plankDist = Math.abs(((v * 4) % 1) - 0.5);
        const groove = clamp01((plankDist - 0.46) / 0.025) * (1.0 - raised);

        // Brushed steel corner rivets on frame corners
        const rU = Math.min(Math.abs(u - 0.06), Math.abs(u - 0.94));
        const rV = Math.min(Math.abs(v - 0.06), Math.abs(v - 0.94));
        const rDist = Math.hypot(rU, rV);
        const rivet = clamp01((0.022 - rDist) / 0.008);
        const rivetDome = rivet > 0 ? Math.sqrt(Math.max(0, 1.0 - Math.pow(rDist / 0.022, 2))) : 0.0;

        const woodBase = 0.68 + (ring - 0.5) * 0.22 + (grain - 0.5) * 0.14 + raised * 0.14 - groove * 0.34;
        r = woodBase * 1.12;
        g = woodBase * 0.88;
        b = woodBase * 0.62;

        if (rivet > 0.01) {
          r = r * (1 - rivet) + 0.72 * rivet;
          g = g * (1 - rivet) + 0.74 * rivet;
          b = b * (1 - rivet) + 0.76 * rivet;
        }

        // Satin-varnished raised wood (0.42..0.62) vs rougher grooves (0.88) vs metallic rivets (0.24)
        rough = clamp01((0.52 + (1.0 - ring) * 0.18 - raised * 0.08 + groove * 0.34) * (1 - rivet) + 0.24 * rivet);
        metal = rivet * 0.88;
        ao = (1.0 - groove * 0.62) * (0.86 + 0.14 * raised);
        h = 0.32 + raised * 0.38 + (ring - 0.5) * 0.16 + (grain - 0.5) * 0.1 - groove * 0.32 + rivetDome * 0.28;
        normalStrength = 9.5;
      } else if (layerId === 8) {
        // Box Preset B: Woven Cotton / Canvas Fabric
        const warp = Math.sin(u * 64 * Math.PI * 2) * 0.5 + 0.5;
        const weft = Math.sin(v * 64 * Math.PI * 2) * 0.5 + 0.5;
        const weave = warp * 0.5 + weft * 0.5;
        const fold = fbm(u, v, 5, 3, 809);
        const seam = clamp01((0.03 - Math.min(u, 1.0 - u, v, 1.0 - v)) / 0.015);
        const base = 0.78 + (weave - 0.5) * 0.18 + (fold - 0.5) * 0.18 - seam * 0.18;
        r = base * 1.02;
        g = base * 0.98;
        b = base * 0.91;
        rough = clamp01(0.84 + (1.0 - weave) * 0.12);
        ao = (0.76 + weave * 0.24) * (1.0 - seam * 0.35);
        h = 0.38 + weave * 0.42 + (fold - 0.5) * 0.24 - seam * 0.25;
        normalStrength = 8.5;
      } else if (layerId === 9) {
        // Box Preset C: Corrugated Cardboard Carton (beveled flaps + glossy packing tape)
        const flute = Math.sin(u * 36 * Math.PI * 2) * 0.5 + 0.5;
        const fiber = fbm(u, v, 24, 3, 907);
        const tape = clamp01((0.09 - Math.abs(u - 0.5)) / 0.015);
        const seam = clamp01((0.016 - Math.abs(v - 0.5)) / 0.012);
        const base = 0.72 + (flute - 0.5) * 0.1 + (fiber - 0.5) * 0.12 - seam * 0.3 + tape * 0.14;
        r = base * 1.08;
        g = base * 0.92;
        b = base * 0.72;
        rough = clamp01((0.86 + (fiber - 0.5) * 0.1) * (1 - tape) + 0.2 * tape);
        ao = 1.0 - seam * 0.52;
        h = 0.45 + flute * 0.2 + tape * 0.16 - seam * 0.48;
        normalStrength = 8.0;
      } else if (layerId === 10) {
        // Box Preset D: Carved Limestone
        const n1 = fbm(u, v, 8, 4, 1009);
        const n2 = fbm(u, v, 32, 3, 1031);
        const gx = Math.abs(((u * 2) % 1) - 0.5);
        const gy = Math.abs(((v * 2) % 1) - 0.5);
        const seam = Math.max(
          gx > 0.465 ? (gx - 0.465) / 0.035 : 0,
          gy > 0.465 ? (gy - 0.465) / 0.035 : 0
        );
        const base = 0.79 + (n1 - 0.5) * 0.18 + (n2 - 0.5) * 0.1 - seam * 0.22;
        r = base * 1.02;
        g = base * 0.99;
        b = base * 0.92;
        rough = clamp01(0.82 + (n2 - 0.5) * 0.14 + seam * 0.1);
        ao = 1.0 - seam * 0.52;
        h = 0.55 + (n1 - 0.5) * 0.26 + (n2 - 0.5) * 0.16 - seam * 0.52;
        normalStrength = 9.0;
      } else {
        // Semi-Glossy Pillar: Veined Marble
        const warp = fbm(u, v, 6, 4, 509);
        const veinRaw = Math.abs(Math.sin((u * 4 + v * 2 + warp * 2.4) * Math.PI));
        const vein = Math.pow(1.0 - veinRaw, 6.0);
        const speckle = fbm(u, v, 24, 2, 541);
        const base = 0.82 + (speckle - 0.5) * 0.1 - vein * 0.36;
        r = base * 0.94;
        g = base * 0.98;
        b = base * 1.05;
        rough = clamp01(0.24 + vein * 0.28 + (speckle - 0.5) * 0.1);
        metal = clamp01(0.14 + (1.0 - vein) * 0.08);
        ao = 1.0 - vein * 0.22;
        h = 0.5 + (speckle - 0.5) * 0.14 - vein * 0.34;
        normalStrength = 6.2;
      }

      const toSRGB = (c) => Math.pow(clamp01(c), 1 / 2.2);
      albedo[p4 + 0] = toByte(toSRGB(r));
      albedo[p4 + 1] = toByte(toSRGB(g));
      albedo[p4 + 2] = toByte(toSRGB(b));
      albedo[p4 + 3] = 255;

      const rb = toByte(rough);
      roughness[p4 + 0] = rb;
      roughness[p4 + 1] = rb;
      roughness[p4 + 2] = rb;
      roughness[p4 + 3] = 255;

      metallicAO[p4 + 0] = toByte(metal);
      metallicAO[p4 + 1] = toByte(ao);
      metallicAO[p4 + 2] = toByte(h);
      metallicAO[p4 + 3] = 255;

      heightMap[idx] = h;
    }
  }

  const normal = new Uint8Array(count * 4);
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const hL = heightMap[y * size + xm];
      const hR = heightMap[y * size + xp];
      const hD = heightMap[ym * size + x];
      const hU = heightMap[yp * size + x];

      const dx = (hL - hR) * normalStrength;
      const dy = (hD - hU) * normalStrength;
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);

      const p4 = (y * size + x) * 4;
      normal[p4 + 0] = toByte(dx * invLen * 0.5 + 0.5);
      normal[p4 + 1] = toByte(dy * invLen * 0.5 + 0.5);
      normal[p4 + 2] = toByte(dz * invLen * 0.5 + 0.5);
      normal[p4 + 3] = 255;
    }
  }

  return { albedo, normal, roughness, metallicAO };
}

export function createProceduralPBRTextures() {
  const layerPixels = TEX_SIZE * TEX_SIZE * 4;
  const albedoAll = new Uint8Array(layerPixels * LAYER_COUNT);
  const normalAll = new Uint8Array(layerPixels * LAYER_COUNT);
  const roughnessAll = new Uint8Array(layerPixels * LAYER_COUNT);
  const metallicAOAll = new Uint8Array(layerPixels * LAYER_COUNT);

  for (let l = 0; l < LAYER_COUNT; l++) {
    const layer = generateLayerPixels(l, TEX_SIZE);
    const offset = l * layerPixels;
    albedoAll.set(layer.albedo, offset);
    normalAll.set(layer.normal, offset);
    roughnessAll.set(layer.roughness, offset);
    metallicAOAll.set(layer.metallicAO, offset);
  }

  const makeArrayTex = (data, colorSpace) => {
    const tex = new THREE.DataArrayTexture(data, TEX_SIZE, TEX_SIZE, LAYER_COUNT);
    tex.format = THREE.RGBAFormat;
    tex.type = THREE.UnsignedByteType;
    tex.colorSpace = colorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.needsUpdate = true;
    return tex;
  };

  return {
    albedoMaps: makeArrayTex(albedoAll, THREE.SRGBColorSpace),
    normalMaps: makeArrayTex(normalAll, THREE.NoColorSpace),
    roughnessMaps: makeArrayTex(roughnessAll, THREE.NoColorSpace),
    metallicAOMaps: makeArrayTex(metallicAOAll, THREE.NoColorSpace),
  };
}
