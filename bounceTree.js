/**
 * Stage 1: Unified Priority-Pinned Bounce Tree (Dirty-Light or Dirty-Object Only)
 *
 * Implements:
 * - ONE node per surface in SurfaceLightCache[N]
 * - Breadth-First traversal by priority level (1 .. maxBounces)
 * - 1. Facing Filter
 * - 2. Visibility / Shadow Check (BVH segment test)
 * - 3. Cycle / Loop Guard (self-hit & ancestorSet check)
 * - 4. Gate 1: Input Rejection Test
 * - 5. Priority Pinning & Multi-Branch Integration
 * - 6. Gate 2: Outgoing Reach Test (BVH raycastNearest -> dNearest)
 * - 7. Level Sync Barrier
 * - 8. Non-Looping Next-Bounce Emission (hasEmitted + cloned ancestorSet + energy clamp < 0.95)
 */

import { MATERIALS } from './geometryCache.js';

const LUMINANCE_R = 0.2126;
const LUMINANCE_G = 0.7152;
const LUMINANCE_B = 0.0722;
const FALLOFF_POINT = 0.55;
const FALLOFF_GATE2 = 0.5;

function luminance(r, g, b) {
  return LUMINANCE_R * r + LUMINANCE_G * g + LUMINANCE_B * b;
}

export class BounceTreeSolver {
  constructor(triangleCount) {
    this.triangleCount = triangleCount;
    this.stage1Runs = 0;

    // ONE node per surface in SurfaceLightCache[N]
    this.surfaceLightCache = new Array(triangleCount);
    for (let i = 0; i < triangleCount; i++) {
      this.surfaceLightCache[i] = {
        surfaceID: i,
        priorityLevel: 0,
        hasEmitted: false,
        integratedColor: [0, 0, 0],
        integratedIntensity: 0,
        // Per-level incremental colors [level1, level2, level3, level4] for read-only Stage 2 step slider
        levelColors: [
          [0, 0, 0],
          [0, 0, 0],
          [0, 0, 0],
          [0, 0, 0],
        ],
        incomingHits: [],
        outRays: [],
        // Debug / Telemetry fields
        lateIntegrations: 0,
        prunedGate1: 0,
        prunedGate2: 0,
        prunedCycles: 0,
        // Internal sync-barrier state
        _passedGate2AtPinnedLevel: false,
        _contribAncestors: new Set(),
      };
    }

    // Telemetry counters
    this.stats = {
      raysPrunedGate1: 0,
      raysPrunedGate2: 0,
      cyclesBlocked: 0,
      lateIntegrations: 0,
      totalAcceptedHits: 0,
      pinnedPerLevel: [0, 0, 0, 0, 0],
      unlitCount: triangleCount,
      emittersPerLevel: [0, 0, 0, 0, 0],
      solveTimeMs: 0,
    };

    // Representative 3D tree branch edges for View Mode 5
    this.treeBranches = [];
  }

  _resetCache() {
    const N = this.triangleCount;
    const cache = this.surfaceLightCache;
    for (let i = 0; i < N; i++) {
      const node = cache[i];
      node.priorityLevel = 0;
      node.hasEmitted = false;
      node.integratedColor[0] = 0;
      node.integratedColor[1] = 0;
      node.integratedColor[2] = 0;
      node.integratedIntensity = 0;
      for (let l = 0; l < 4; l++) {
        node.levelColors[l][0] = 0;
        node.levelColors[l][1] = 0;
        node.levelColors[l][2] = 0;
      }
      node.incomingHits.length = 0;
      node.outRays.length = 0;
      node.lateIntegrations = 0;
      node.prunedGate1 = 0;
      node.prunedGate2 = 0;
      node.prunedCycles = 0;
      node._passedGate2AtPinnedLevel = false;
      node._contribAncestors.clear();
    }

    this.stats.raysPrunedGate1 = 0;
    this.stats.raysPrunedGate2 = 0;
    this.stats.cyclesBlocked = 0;
    this.stats.lateIntegrations = 0;
    this.stats.totalAcceptedHits = 0;
    this.stats.pinnedPerLevel.fill(0);
    this.stats.emittersPerLevel.fill(0);
    this.stats.unlitCount = N;
    this.treeBranches.length = 0;
  }

  /**
   * Executes Stage 1 BFS Priority-Pinned Bounce Tree.
   */
  solve(geometryCache, bvh, lights, params) {
    const t0 = performance.now();
    this._resetCache();

    const N = this.triangleCount;
    const centroids = geometryCache.worldCentroid;
    const normals = geometryCache.worldNormal;
    const areas = geometryCache.surfaceArea;
    const matIDs = geometryCache.materialID;
    const cache = this.surfaceLightCache;

    const maxBounces = Math.max(1, Math.min(4, params.maxBounces | 0));
    const inputRejectionThreshold = params.inputRejectionThreshold;
    const outgoingReachThreshold = params.outgoingReachThreshold;

    // Seed Level 1 emitters from active point lights
    let currentEmitters = [];
    for (let li = 0; li < lights.length; li++) {
      const light = lights[li];
      if (!light.enabled || light.intensity <= 0) continue;
      currentEmitters.push({
        surfaceID: -1,
        lightIndex: li,
        px: light.position[0],
        py: light.position[1],
        pz: light.position[2],
        nx: 0,
        ny: 0,
        nz: 0,
        area: 0,
        radR: light.color[0] * light.intensity,
        radG: light.color[1] * light.intensity,
        radB: light.color[2] * light.intensity,
        ancestorSet: new Set(),
        ancestorArr: [],
      });
    }

    const nearestOut = { hit: false, distance: Infinity, triIndex: -1 };
    const levelBranches = [];

    // Breadth-First by Priority: level = 1 .. maxBounces
    for (let level = 1; level <= maxBounces; level++) {
      if (currentEmitters.length === 0) break;
      this.stats.emittersPerLevel[level] = currentEmitters.length;
      levelBranches.length = 0;

      // Step 1..6 across all emitters at current priority level
      for (let ei = 0; ei < currentEmitters.length; ei++) {
        const emitter = currentEmitters[ei];
        const eID = emitter.surfaceID;
        const isSurface = eID >= 0;
        const ex = emitter.px;
        const ey = emitter.py;
        const ez = emitter.pz;
        const enx = emitter.nx;
        const eny = emitter.ny;
        const enz = emitter.nz;
        const eArea = emitter.area;
        const erR = emitter.radR;
        const erG = emitter.radG;
        const erB = emitter.radB;
        const eAncestors = emitter.ancestorSet;
        const eAncArr = emitter.ancestorArr;
        const eAncLen = eAncArr.length;

        for (let surfaceID = 0; surfaceID < N; surfaceID++) {
          const c3 = surfaceID * 3;
          const sx = centroids[c3];
          const sy = centroids[c3 + 1];
          const sz = centroids[c3 + 2];

          const dx = ex - sx;
          const dy = ey - sy;
          const dz = ez - sz;
          const distSq = dx * dx + dy * dy + dz * dz;
          if (distSq < 1e-8) {
            if (surfaceID === eID) {
              // Self-hit guard (if coincident)
              continue;
            }
            continue;
          }

          const dist = Math.sqrt(distSq);
          const invDist = 1.0 / dist;
          const lx = dx * invDist;
          const ly = dy * invDist;
          const lz = dz * invDist;

          const nx = normals[c3];
          const ny = normals[c3 + 1];
          const nz = normals[c3 + 2];

          // 1. Facing Filter
          const cosRecv = nx * lx + ny * ly + nz * lz;
          if (cosRecv <= 1e-4) continue;

          let cosEmit = 1.0;
          if (isSurface) {
            cosEmit = -(enx * lx + eny * ly + enz * lz);
            if (cosEmit <= 1e-4) continue;
          }

          // 2. Visibility / Shadow Check
          const ox = sx + nx * 1e-3;
          const oy = sy + ny * 1e-3;
          const oz = sz + nz * 1e-3;
          const sdx = ex - ox;
          const sdy = ey - oy;
          const sdz = ez - oz;
          const sDist = Math.sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
          const sInv = sDist > 1e-8 ? 1.0 / sDist : 1.0;
          const rayMax = isSurface ? sDist - 2e-3 : sDist - 5e-4;

          if (
            sDist > 1e-4 &&
            bvh.isOccluded(ox, oy, oz, sdx * sInv, sdy * sInv, sdz * sInv, rayMax, surfaceID, eID)
          ) {
            continue;
          }

          const node = cache[surfaceID];

          // 3. Cycle / Loop Guard (Mandatory)
          if (isSurface) {
            let isCycle = surfaceID === eID;
            if (!isCycle) {
              if (eAncLen <= 4) {
                for (let k = 0; k < eAncLen; k++) {
                  if (eAncArr[k] === surfaceID) {
                    isCycle = true;
                    break;
                  }
                }
              } else if (eAncestors.has(surfaceID)) {
                isCycle = true;
              }
            }
            if (isCycle) {
              this.stats.cyclesBlocked += 1;
              node.prunedCycles += 1;
              continue;
            }
          }

          // Compute incoming radiance and attenuated incoming intensity
          const mat = MATERIALS[matIDs[surfaceID]];
          const diffuseFactor = 1.0 - mat.metallic;

          let inRadR, inRadG, inRadB;
          let reflRadR, reflRadG, reflRadB;
          let specCarryR, specCarryG, specCarryB;

          if (!isSurface) {
            const atten = 1.0 / (distSq + FALLOFF_POINT);
            inRadR = erR * atten;
            inRadG = erG * atten;
            inRadB = erB * atten;

            const effR = (inRadR * cosRecv) / Math.PI;
            const effG = (inRadG * cosRecv) / Math.PI;
            const effB = (inRadB * cosRecv) / Math.PI;

            reflRadR = effR * mat.albedo[0];
            reflRadG = effG * mat.albedo[1];
            reflRadB = effB * mat.albedo[2];

            // Carried specular ray radiance for Stage 2
            specCarryR = effR * mat.albedo[0] * 1.6;
            specCarryG = effG * mat.albedo[1] * 1.6;
            specCarryB = effB * mat.albedo[2] * 1.6;

            inRadR = effR;
            inRadG = effG;
            inRadB = effB;
          } else {
            // Surfel-to-surfel radiosity form factor
            const formFactor = (eArea * cosEmit * cosRecv) / (Math.PI * distSq + eArea + 0.12);
            inRadR = erR * formFactor;
            inRadG = erG * formFactor;
            inRadB = erB * formFactor;

            // Directional ray radiance along segment for Gate 2 (geometric bounce cascade)
            const rayAtten = (cosEmit * cosRecv * 1.8) / (1.0 + 0.06 * distSq);
            reflRadR = erR * rayAtten * mat.albedo[0];
            reflRadG = erG * rayAtten * mat.albedo[1];
            reflRadB = erB * rayAtten * mat.albedo[2];

            specCarryR = reflRadR * 0.12;
            specCarryG = reflRadG * 0.12;
            specCarryB = reflRadB * 0.12;
          }

          // Diffuse contribution to integratedColor
          const contribR = inRadR * mat.albedo[0] * diffuseFactor;
          const contribG = inRadG * mat.albedo[1] * diffuseFactor;
          const contribB = inRadB * mat.albedo[2] * diffuseFactor;
          // For metallic surfaces, also include small reflectance floor in Gate 1 intensity check
          const inIntensity = Math.max(
            luminance(contribR, contribG, contribB),
            luminance(inRadR * mat.albedo[0], inRadG * mat.albedo[1], inRadB * mat.albedo[2]) * 0.25
          );

          // 4. Gate 1 — Dynamic Input Rejection Test (scales with current integratedIntensity)
          const curE = node.integratedIntensity;
          const sat1 = curE / (curE + 0.25);
          const dynamicGate1Threshold = inputRejectionThreshold * (0.04 + 1.8 * sat1);
          const gate1Ratio = inIntensity / (curE + 0.001);
          if (gate1Ratio < dynamicGate1Threshold) {
            this.stats.raysPrunedGate1 += 1;
            node.prunedGate1 += 1;
            continue;
          }

          // 5. Priority Pinning & Integration (Multiple Branches -> Single Node)
          let isLateIntegration = false;
          if (node.priorityLevel === 0) {
            node.priorityLevel = level;
            this.stats.pinnedPerLevel[level] += 1;
            this.stats.unlitCount -= 1;
          } else if (node.priorityLevel < level) {
            // Keep priorityLevel pinned at its earlier/lowest impact level
            this.stats.lateIntegrations += 1;
            node.lateIntegrations += 1;
            isLateIntegration = true;
          }

          if (node.priorityLevel === level && isSurface) {
            for (let k = 0; k < eAncLen; k++) {
              node._contribAncestors.add(eAncArr[k]);
            }
          }

          node.incomingHits.push({
            sourceLevel: level,
            sourceID: eID,
            inDir: [lx, ly, lz],
            originalRadiance: [reflRadR, reflRadG, reflRadB],
          });

          node.integratedColor[0] += contribR;
          node.integratedColor[1] += contribG;
          node.integratedColor[2] += contribB;
          node.integratedIntensity = luminance(
            node.integratedColor[0],
            node.integratedColor[1],
            node.integratedColor[2]
          );

          const lvlSlot = Math.min(3, level - 1);
          node.levelColors[lvlSlot][0] += contribR;
          node.levelColors[lvlSlot][1] += contribG;
          node.levelColors[lvlSlot][2] += contribB;
          this.stats.totalAcceptedHits += 1;

          // Record branch for 3D tree visualizer
          levelBranches.push({
            fromX: ex,
            fromY: ey,
            fromZ: ez,
            toX: sx,
            toY: sy,
            toZ: sz,
            level,
            strength: Math.max(inIntensity, luminance(reflRadR, reflRadG, reflRadB) * 0.25),
            isLate: isLateIntegration,
          });

          // 6. Gate 2 — Dynamic Outgoing Reach Test (scales with integratedIntensity)
          // reflectDir = reflect(-L, worldNormal) = 2 * dot(N, L) * N - L
          const twoCos = 2.0 * cosRecv;
          let rx = twoCos * nx - lx;
          let ry = twoCos * ny - ly;
          let rz = twoCos * nz - lz;
          const rLen = Math.hypot(rx, ry, rz) || 1;
          rx /= rLen;
          ry /= rLen;
          rz /= rLen;

          bvh.raycastNearest(ox, oy, oz, rx, ry, rz, surfaceID, nearestOut);
          const dNearest = nearestOut.hit ? nearestOut.distance : Infinity;

          const origReflIntensity = luminance(reflRadR, reflRadG, reflRadB);
          const reachMetric =
            dNearest < Infinity ? origReflIntensity / (dNearest * dNearest + FALLOFF_GATE2) : 0.0;

          const postE = node.integratedIntensity;
          const sat2 = postE / (postE + 0.25);
          const dynamicGate2Threshold = outgoingReachThreshold * (0.2 + 1.35 * sat2);

          if (reachMetric >= dynamicGate2Threshold) {
            node.outRays.push({
              sourceLevel: level,
              reflectDir: [rx, ry, rz],
              carriedRadiance: [specCarryR, specCarryG, specCarryB],
            });
            if (node.priorityLevel === level) {
              node._passedGate2AtPinnedLevel = true;
            }
          } else {
            this.stats.raysPrunedGate2 += 1;
            node.prunedGate2 += 1;
          }
        }
      }

      // Keep clearest representative branches per level for 3D visualization
      const maxBranchesPerLevel = level === 1 ? 260 : level === 2 ? 320 : 220;
      if (levelBranches.length > maxBranchesPerLevel) {
        levelBranches.sort((a, b) => b.strength - a.strength);
        for (let i = 0; i < maxBranchesPerLevel; i++) {
          this.treeBranches.push(levelBranches[i]);
        }
      } else {
        for (let i = 0; i < levelBranches.length; i++) {
          this.treeBranches.push(levelBranches[i]);
        }
      }

      // 7. Level Sync Barrier — wait until all emitters at `level` finish integrating.
      // 8. Non-Looping Next-Bounce Emission (level + 1)
      if (level < maxBounces) {
        const nextEmitters = [];
        for (let surfaceID = 0; surfaceID < N; surfaceID++) {
          const node = cache[surfaceID];
          // Only surfaces pinned at current `level`, passed Gate 2, and not yet emitted
          if (
            node.priorityLevel === level &&
            node._passedGate2AtPinnedLevel &&
            node.hasEmitted === false
          ) {
            node.hasEmitted = true;

            const mat = MATERIALS[matIDs[surfaceID]];
            let carryR = node.integratedColor[0] * mat.albedo[0];
            let carryG = node.integratedColor[1] * mat.albedo[1];
            let carryB = node.integratedColor[2] * mat.albedo[2];

            // Energy conservation clamp < 0.95 (hue-preserving)
            const maxC = Math.max(carryR, carryG, carryB);
            if (maxC >= 0.95) {
              const s = 0.949 / maxC;
              carryR *= s;
              carryG *= s;
              carryB *= s;
            }

            if (luminance(carryR, carryG, carryB) > 1e-5) {
              const c3 = surfaceID * 3;
              const clonedAncestors = new Set(node._contribAncestors);
              clonedAncestors.add(surfaceID);

              nextEmitters.push({
                surfaceID,
                lightIndex: -1,
                px: centroids[c3],
                py: centroids[c3 + 1],
                pz: centroids[c3 + 2],
                nx: normals[c3],
                ny: normals[c3 + 1],
                nz: normals[c3 + 2],
                area: areas[surfaceID],
                radR: carryR,
                radG: carryG,
                radB: carryB,
                ancestorSet: clonedAncestors,
                ancestorArr: Array.from(clonedAncestors),
              });
            }
          }
        }
        currentEmitters = nextEmitters;
      }
    }

    this.stage1Runs += 1;
    this.stats.solveTimeMs = performance.now() - t0;
    return this.stats;
  }
}
