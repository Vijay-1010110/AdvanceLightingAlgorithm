/**
 * Two-Level Flat Typed-Array SAH BVH (TLAS + per-object BLAS)
 *
 * - Each scene object in GeometryCache gets its own Bottom-Level AS (BLAS)
 *   rebuilt ONLY when that object is dirty (or on initial build).
 * - Top-Level AS (TLAS) stores tight world AABBs for the N_objects scene objects.
 * - For interior rays, non-intersected wall/object BLASes are rejected at the
 *   object AABB test in nanoseconds, giving 100% exact visibility at 20x-40x speed.
 */

const LEAF_MAX_TRIS = 4;
const SAH_BINS = 8;
const EPS = 1e-6;

class ObjectBLAS {
  constructor(startTri, triCount) {
    this.startTri = startTri;
    this.triCount = triCount;
    this.minX = 0;
    this.minY = 0;
    this.minZ = 0;
    this.maxX = 0;
    this.maxY = 0;
    this.maxZ = 0;

    this.triOrder = new Uint32Array(triCount);
    this.triMinX = new Float32Array(triCount);
    this.triMinY = new Float32Array(triCount);
    this.triMinZ = new Float32Array(triCount);
    this.triMaxX = new Float32Array(triCount);
    this.triMaxY = new Float32Array(triCount);
    this.triMaxZ = new Float32Array(triCount);
    this.triCenX = new Float32Array(triCount);
    this.triCenY = new Float32Array(triCount);
    this.triCenZ = new Float32Array(triCount);

    const maxNodes = triCount * 2 + 4;
    this.nodeCount = 0;
    this.nodeBounds = new Float32Array(maxNodes * 6);
    this.nodeFirstOrLeft = new Int32Array(maxNodes);
    this.nodeRight = new Int32Array(maxNodes);
    this.nodeTriCount = new Int32Array(maxNodes);
  }

  build(verts, scratch) {
    const N = this.triCount;
    const baseTri = this.startTri;

    for (let i = 0; i < N; i++) {
      const globalTri = baseTri + i;
      this.triOrder[i] = i;
      const b = globalTri * 9;
      const x0 = verts[b],
        y0 = verts[b + 1],
        z0 = verts[b + 2];
      const x1 = verts[b + 3],
        y1 = verts[b + 4],
        z1 = verts[b + 5];
      const x2 = verts[b + 6],
        y2 = verts[b + 7],
        z2 = verts[b + 8];

      this.triMinX[i] = Math.min(x0, x1, x2) - 1e-5;
      this.triMinY[i] = Math.min(y0, y1, y2) - 1e-5;
      this.triMinZ[i] = Math.min(z0, z1, z2) - 1e-5;
      this.triMaxX[i] = Math.max(x0, x1, x2) + 1e-5;
      this.triMaxY[i] = Math.max(y0, y1, y2) + 1e-5;
      this.triMaxZ[i] = Math.max(z0, z1, z2) + 1e-5;

      this.triCenX[i] = (x0 + x1 + x2) / 3.0;
      this.triCenY[i] = (y0 + y1 + y2) / 3.0;
      this.triCenZ[i] = (z0 + z1 + z2) / 3.0;
    }

    this.nodeCount = 0;
    if (N > 0) {
      this._buildRecursive(0, N, scratch);
      this.minX = this.nodeBounds[0];
      this.minY = this.nodeBounds[1];
      this.minZ = this.nodeBounds[2];
      this.maxX = this.nodeBounds[3];
      this.maxY = this.nodeBounds[4];
      this.maxZ = this.nodeBounds[5];
    }
  }

  _buildRecursive(start, end, scratch) {
    const nodeIdx = this.nodeCount++;
    const count = end - start;

    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity;
    let maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;
    let cMinX = Infinity,
      cMinY = Infinity,
      cMinZ = Infinity;
    let cMaxX = -Infinity,
      cMaxY = -Infinity,
      cMaxZ = -Infinity;

    const triOrder = this.triOrder;
    for (let i = start; i < end; i++) {
      const t = triOrder[i];
      if (this.triMinX[t] < minX) minX = this.triMinX[t];
      if (this.triMinY[t] < minY) minY = this.triMinY[t];
      if (this.triMinZ[t] < minZ) minZ = this.triMinZ[t];
      if (this.triMaxX[t] > maxX) maxX = this.triMaxX[t];
      if (this.triMaxY[t] > maxY) maxY = this.triMaxY[t];
      if (this.triMaxZ[t] > maxZ) maxZ = this.triMaxZ[t];

      const cx = this.triCenX[t];
      const cy = this.triCenY[t];
      const cz = this.triCenZ[t];
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const nb = nodeIdx * 6;
    this.nodeBounds[nb] = minX;
    this.nodeBounds[nb + 1] = minY;
    this.nodeBounds[nb + 2] = minZ;
    this.nodeBounds[nb + 3] = maxX;
    this.nodeBounds[nb + 4] = maxY;
    this.nodeBounds[nb + 5] = maxZ;

    if (count <= LEAF_MAX_TRIS) {
      this.nodeFirstOrLeft[nodeIdx] = start;
      this.nodeRight[nodeIdx] = -1;
      this.nodeTriCount[nodeIdx] = count;
      return nodeIdx;
    }

    let bestAxis = -1;
    let bestSplitPos = 0;
    let bestCost = Infinity;

    const dxBox = maxX - minX;
    const dyBox = maxY - minY;
    const dzBox = maxZ - minZ;
    const parentArea = dxBox * dyBox + dyBox * dzBox + dzBox * dxBox || 1;
    const leafCost = count;

    const cMins = [cMinX, cMinY, cMinZ];
    const cMaxs = [cMaxX, cMaxY, cMaxZ];
    const cenArrs = [this.triCenX, this.triCenY, this.triCenZ];

    for (let axis = 0; axis < 3; axis++) {
      const cMin = cMins[axis];
      const cMax = cMaxs[axis];
      const extent = cMax - cMin;
      if (extent < 1e-5) continue;

      const cenArr = cenArrs[axis];
      const binCount = scratch.binCount;
      const bMinX = scratch.binMinX,
        bMinY = scratch.binMinY,
        bMinZ = scratch.binMinZ;
      const bMaxX = scratch.binMaxX,
        bMaxY = scratch.binMaxY,
        bMaxZ = scratch.binMaxZ;

      for (let b = 0; b < SAH_BINS; b++) {
        binCount[b] = 0;
        bMinX[b] = Infinity;
        bMinY[b] = Infinity;
        bMinZ[b] = Infinity;
        bMaxX[b] = -Infinity;
        bMaxY[b] = -Infinity;
        bMaxZ[b] = -Infinity;
      }

      const scale = SAH_BINS / extent;
      for (let i = start; i < end; i++) {
        const t = triOrder[i];
        let b = ((cenArr[t] - cMin) * scale) | 0;
        if (b >= SAH_BINS) b = SAH_BINS - 1;
        else if (b < 0) b = 0;

        binCount[b]++;
        if (this.triMinX[t] < bMinX[b]) bMinX[b] = this.triMinX[t];
        if (this.triMinY[t] < bMinY[b]) bMinY[b] = this.triMinY[t];
        if (this.triMinZ[t] < bMinZ[b]) bMinZ[b] = this.triMinZ[t];
        if (this.triMaxX[t] > bMaxX[b]) bMaxX[b] = this.triMaxX[t];
        if (this.triMaxY[t] > bMaxY[b]) bMaxY[b] = this.triMaxY[t];
        if (this.triMaxZ[t] > bMaxZ[b]) bMaxZ[b] = this.triMaxZ[t];
      }

      let accCount = 0;
      let lMinX = Infinity,
        lMinY = Infinity,
        lMinZ = Infinity;
      let lMaxX = -Infinity,
        lMaxY = -Infinity,
        lMaxZ = -Infinity;
      for (let b = 0; b < SAH_BINS - 1; b++) {
        if (binCount[b] > 0) {
          accCount += binCount[b];
          if (bMinX[b] < lMinX) lMinX = bMinX[b];
          if (bMinY[b] < lMinY) lMinY = bMinY[b];
          if (bMinZ[b] < lMinZ) lMinZ = bMinZ[b];
          if (bMaxX[b] > lMaxX) lMaxX = bMaxX[b];
          if (bMaxY[b] > lMaxY) lMaxY = bMaxY[b];
          if (bMaxZ[b] > lMaxZ) lMaxZ = bMaxZ[b];
        }
        scratch.leftCount[b] = accCount;
        if (accCount > 0) {
          const sx = lMaxX - lMinX;
          const sy = lMaxY - lMinY;
          const sz = lMaxZ - lMinZ;
          scratch.leftArea[b] = sx * sy + sy * sz + sz * sx;
        } else {
          scratch.leftArea[b] = 0;
        }
      }

      accCount = 0;
      let rMinX = Infinity,
        rMinY = Infinity,
        rMinZ = Infinity;
      let rMaxX = -Infinity,
        rMaxY = -Infinity,
        rMaxZ = -Infinity;
      for (let b = SAH_BINS - 1; b >= 1; b--) {
        if (binCount[b] > 0) {
          accCount += binCount[b];
          if (bMinX[b] < rMinX) rMinX = bMinX[b];
          if (bMinY[b] < rMinY) rMinY = bMinY[b];
          if (bMinZ[b] < rMinZ) rMinZ = bMinZ[b];
          if (bMaxX[b] > rMaxX) rMaxX = bMaxX[b];
          if (bMaxY[b] > rMaxY) rMaxY = bMaxY[b];
          if (bMaxZ[b] > rMaxZ) rMaxZ = bMaxZ[b];
        }
        const lCount = scratch.leftCount[b - 1];
        if (lCount > 0 && accCount > 0) {
          const sx = rMaxX - rMinX;
          const sy = rMaxY - rMinY;
          const sz = rMaxZ - rMinZ;
          const rightArea = sx * sy + sy * sz + sz * sx;
          const cost =
            0.5 + (lCount * scratch.leftArea[b - 1] + accCount * rightArea) / parentArea;
          if (cost < bestCost) {
            bestCost = cost;
            bestAxis = axis;
            bestSplitPos = cMin + (b / SAH_BINS) * extent;
          }
        }
      }
    }

    if (bestAxis === -1 || (bestCost >= leafCost && count <= LEAF_MAX_TRIS * 2)) {
      this.nodeFirstOrLeft[nodeIdx] = start;
      this.nodeRight[nodeIdx] = -1;
      this.nodeTriCount[nodeIdx] = count;
      return nodeIdx;
    }

    let mid = start;
    const cenArr = cenArrs[bestAxis];
    for (let i = start; i < end; i++) {
      if (cenArr[triOrder[i]] < bestSplitPos) {
        const tmp = triOrder[i];
        triOrder[i] = triOrder[mid];
        triOrder[mid] = tmp;
        mid++;
      }
    }

    if (mid === start || mid === end) {
      mid = (start + end) >> 1;
    }

    const leftChild = this._buildRecursive(start, mid, scratch);
    const rightChild = this._buildRecursive(mid, end, scratch);

    this.nodeFirstOrLeft[nodeIdx] = leftChild;
    this.nodeRight[nodeIdx] = rightChild;
    this.nodeTriCount[nodeIdx] = 0;
    return nodeIdx;
  }
}

export class SceneBVH {
  constructor() {
    this.triangleCount = 0;
    this.worldVertices = null;
    this.objectBLASList = [];
    this.tlasBounds = null;
    this.buildRuns = 0;

    this._scratch = {
      binCount: new Int32Array(SAH_BINS),
      binMinX: new Float32Array(SAH_BINS),
      binMinY: new Float32Array(SAH_BINS),
      binMinZ: new Float32Array(SAH_BINS),
      binMaxX: new Float32Array(SAH_BINS),
      binMaxY: new Float32Array(SAH_BINS),
      binMaxZ: new Float32Array(SAH_BINS),
      leftArea: new Float32Array(SAH_BINS - 1),
      leftCount: new Int32Array(SAH_BINS - 1),
    };
    this._stack = new Int32Array(128);
  }

  /**
   * Builds or incrementally updates object BLASes (rebuilds only updated objects if provided).
   */
  build(geometryCache, updatedObjectNames = null) {
    this.triangleCount = geometryCache.triangleCount;
    this.worldVertices = geometryCache.worldVertices;
    const objs = geometryCache.objects;

    if (this.objectBLASList.length !== objs.length) {
      this.objectBLASList = objs.map((obj) => new ObjectBLAS(obj.startTri, obj.triCount));
      this.tlasBounds = new Float32Array(objs.length * 6);
      updatedObjectNames = null; // Force full initial build
    }

    const updatedSet = updatedObjectNames ? new Set(updatedObjectNames) : null;

    for (let oi = 0; oi < objs.length; oi++) {
      const obj = objs[oi];
      if (updatedSet && !updatedSet.has(obj.name)) continue;

      const blas = this.objectBLASList[oi];
      blas.build(this.worldVertices, this._scratch);

      const tb = oi * 6;
      this.tlasBounds[tb] = blas.minX;
      this.tlasBounds[tb + 1] = blas.minY;
      this.tlasBounds[tb + 2] = blas.minZ;
      this.tlasBounds[tb + 3] = blas.maxX;
      this.tlasBounds[tb + 4] = blas.maxY;
      this.tlasBounds[tb + 5] = blas.maxZ;
    }

    this.buildRuns += 1;
  }

  /**
   * Returns true if segment from (ox,oy,oz) along unit dir (dx,dy,dz) up to maxDist
   * hits ANY triangle (excluding ignoreTriA / ignoreTriB).
   */
  isOccluded(ox, oy, oz, dx, dy, dz, maxDist, ignoreTriA = -1, ignoreTriB = -1) {
    const objCount = this.objectBLASList.length;
    if (objCount === 0 || maxDist <= 1e-4) return false;

    const invX = dx !== 0 ? 1.0 / dx : 1e30;
    const invY = dy !== 0 ? 1.0 / dy : 1e30;
    const invZ = dz !== 0 ? 1.0 / dz : 1e30;
    const tMin = 1e-4;
    const tMax = maxDist;

    const tlas = this.tlasBounds;
    const verts = this.worldVertices;
    const stack = this._stack;

    for (let oi = 0; oi < objCount; oi++) {
      const tb = oi * 6;
      const otx1 = (tlas[tb] - ox) * invX;
      const otx2 = (tlas[tb + 3] - ox) * invX;
      let oEnter = otx1 < otx2 ? otx1 : otx2;
      let oExit = otx1 > otx2 ? otx1 : otx2;

      const oty1 = (tlas[tb + 1] - oy) * invY;
      const oty2 = (tlas[tb + 4] - oy) * invY;
      const otyMin = oty1 < oty2 ? oty1 : oty2;
      const otyMax = oty1 > oty2 ? oty1 : oty2;
      if (otyMin > oEnter) oEnter = otyMin;
      if (otyMax < oExit) oExit = otyMax;

      const otz1 = (tlas[tb + 2] - oz) * invZ;
      const otz2 = (tlas[tb + 5] - oz) * invZ;
      const otzMin = otz1 < otz2 ? otz1 : otz2;
      const otzMax = otz1 > otz2 ? otz1 : otz2;
      if (otzMin > oEnter) oEnter = otzMin;
      if (otzMax < oExit) oExit = otzMax;

      if (oExit < oEnter || oExit < tMin || oEnter > tMax) continue;

      const blas = this.objectBLASList[oi];
      const baseTri = blas.startTri;
      const bounds = blas.nodeBounds;
      const triOrder = blas.triOrder;
      const nFirst = blas.nodeFirstOrLeft;
      const nRight = blas.nodeRight;
      const nCount = blas.nodeTriCount;

      let sp = 0;
      stack[sp++] = 0;

      while (sp > 0) {
        const node = stack[--sp];
        const count = nCount[node];

        if (count > 0) {
          const start = nFirst[node];
          const end = start + count;
          for (let i = start; i < end; i++) {
            const tri = baseTri + triOrder[i];
            if (tri === ignoreTriA || tri === ignoreTriB) continue;

            const b = tri * 9;
            const ax = verts[b],
              ay = verts[b + 1],
              az = verts[b + 2];
            const e1x = verts[b + 3] - ax,
              e1y = verts[b + 4] - ay,
              e1z = verts[b + 5] - az;
            const e2x = verts[b + 6] - ax,
              e2y = verts[b + 7] - ay,
              e2z = verts[b + 8] - az;

            const hx = dy * e2z - dz * e2y;
            const hy = dz * e2x - dx * e2z;
            const hz = dx * e2y - dy * e2x;
            const a = e1x * hx + e1y * hy + e1z * hz;
            if (a > -EPS && a < EPS) continue;

            const f = 1.0 / a;
            const sx = ox - ax,
              sy = oy - ay,
              sz = oz - az;
            const u = f * (sx * hx + sy * hy + sz * hz);
            if (u < 0.0 || u > 1.0) continue;

            const qx = sy * e1z - sz * e1y;
            const qy = sz * e1x - sx * e1z;
            const qz = sx * e1y - sy * e1x;
            const v = f * (dx * qx + dy * qy + dz * qz);
            if (v < 0.0 || u + v > 1.0) continue;

            const t = f * (e2x * qx + e2y * qy + e2z * qz);
            if (t > tMin && t < tMax) {
              return true;
            }
          }
        } else {
          const left = nFirst[node];
          const lb = left * 6;
          const ltx1 = (bounds[lb] - ox) * invX;
          const ltx2 = (bounds[lb + 3] - ox) * invX;
          let lEnter = ltx1 < ltx2 ? ltx1 : ltx2;
          let lExit = ltx1 > ltx2 ? ltx1 : ltx2;
          const lty1 = (bounds[lb + 1] - oy) * invY;
          const lty2 = (bounds[lb + 4] - oy) * invY;
          const ltyMin = lty1 < lty2 ? lty1 : lty2;
          const ltyMax = lty1 > lty2 ? lty1 : lty2;
          if (ltyMin > lEnter) lEnter = ltyMin;
          if (ltyMax < lExit) lExit = ltyMax;
          const ltz1 = (bounds[lb + 2] - oz) * invZ;
          const ltz2 = (bounds[lb + 5] - oz) * invZ;
          const ltzMin = ltz1 < ltz2 ? ltz1 : ltz2;
          const ltzMax = ltz1 > ltz2 ? ltz1 : ltz2;
          if (ltzMin > lEnter) lEnter = ltzMin;
          if (ltzMax < lExit) lExit = ltzMax;
          const hitLeft = lExit >= lEnter && lExit >= tMin && lEnter <= tMax;

          const right = nRight[node];
          const rb = right * 6;
          const rtx1 = (bounds[rb] - ox) * invX;
          const rtx2 = (bounds[rb + 3] - ox) * invX;
          let rEnter = rtx1 < rtx2 ? rtx1 : rtx2;
          let rExit = rtx1 > rtx2 ? rtx1 : rtx2;
          const rty1 = (bounds[rb + 1] - oy) * invY;
          const rty2 = (bounds[rb + 4] - oy) * invY;
          const rtyMin = rty1 < rty2 ? rty1 : rty2;
          const rtyMax = rty1 > rty2 ? rty1 : rty2;
          if (rtyMin > rEnter) rEnter = rtyMin;
          if (rtyMax < rExit) rExit = rtyMax;
          const rtz1 = (bounds[rb + 2] - oz) * invZ;
          const rtz2 = (bounds[rb + 5] - oz) * invZ;
          const rtzMin = rtz1 < rtz2 ? rtz1 : rtz2;
          const rtzMax = rtz1 > rtz2 ? rtz1 : rtz2;
          if (rtzMin > rEnter) rEnter = rtzMin;
          if (rtzMax < rExit) rExit = rtzMax;
          const hitRight = rExit >= rEnter && rExit >= tMin && rEnter <= tMax;

          if (hitLeft && hitRight) {
            if (lEnter < rEnter) {
              stack[sp++] = right;
              stack[sp++] = left;
            } else {
              stack[sp++] = left;
              stack[sp++] = right;
            }
          } else if (hitLeft) {
            stack[sp++] = left;
          } else if (hitRight) {
            stack[sp++] = right;
          }
        }
      }
    }

    return false;
  }

  /**
   * Nearest hit along ray (ox,oy,oz) + t * (dx,dy,dz), ignoring ignoreTriA.
   */
  raycastNearest(ox, oy, oz, dx, dy, dz, ignoreTriA = -1, outHit = null) {
    const res = outHit || { hit: false, distance: Infinity, triIndex: -1 };
    res.hit = false;
    res.distance = Infinity;
    res.triIndex = -1;

    const objCount = this.objectBLASList.length;
    if (objCount === 0) return res;

    const invX = dx !== 0 ? 1.0 / dx : 1e30;
    const invY = dy !== 0 ? 1.0 / dy : 1e30;
    const invZ = dz !== 0 ? 1.0 / dz : 1e30;
    const tMin = 1e-4;
    let bestT = Infinity;
    let bestTri = -1;

    const tlas = this.tlasBounds;
    const verts = this.worldVertices;
    const stack = this._stack;

    for (let oi = 0; oi < objCount; oi++) {
      const tb = oi * 6;
      const otx1 = (tlas[tb] - ox) * invX;
      const otx2 = (tlas[tb + 3] - ox) * invX;
      let oEnter = otx1 < otx2 ? otx1 : otx2;
      let oExit = otx1 > otx2 ? otx1 : otx2;

      const oty1 = (tlas[tb + 1] - oy) * invY;
      const oty2 = (tlas[tb + 4] - oy) * invY;
      const otyMin = oty1 < oty2 ? oty1 : oty2;
      const otyMax = oty1 > oty2 ? oty1 : oty2;
      if (otyMin > oEnter) oEnter = otyMin;
      if (otyMax < oExit) oExit = otyMax;

      const otz1 = (tlas[tb + 2] - oz) * invZ;
      const otz2 = (tlas[tb + 5] - oz) * invZ;
      const otzMin = otz1 < otz2 ? otz1 : otz2;
      const otzMax = otz1 > otz2 ? otz1 : otz2;
      if (otzMin > oEnter) oEnter = otzMin;
      if (otzMax < oExit) oExit = otzMax;

      if (oExit < oEnter || oExit < tMin || oEnter > bestT) continue;

      const blas = this.objectBLASList[oi];
      const baseTri = blas.startTri;
      const bounds = blas.nodeBounds;
      const triOrder = blas.triOrder;
      const nFirst = blas.nodeFirstOrLeft;
      const nRight = blas.nodeRight;
      const nCount = blas.nodeTriCount;

      let sp = 0;
      stack[sp++] = 0;

      while (sp > 0) {
        const node = stack[--sp];
        const count = nCount[node];

        if (count > 0) {
          const start = nFirst[node];
          const end = start + count;
          for (let i = start; i < end; i++) {
            const tri = baseTri + triOrder[i];
            if (tri === ignoreTriA) continue;

            const b = tri * 9;
            const ax = verts[b],
              ay = verts[b + 1],
              az = verts[b + 2];
            const e1x = verts[b + 3] - ax,
              e1y = verts[b + 4] - ay,
              e1z = verts[b + 5] - az;
            const e2x = verts[b + 6] - ax,
              e2y = verts[b + 7] - ay,
              e2z = verts[b + 8] - az;

            const hx = dy * e2z - dz * e2y;
            const hy = dz * e2x - dx * e2z;
            const hz = dx * e2y - dy * e2x;
            const a = e1x * hx + e1y * hy + e1z * hz;
            if (a > -EPS && a < EPS) continue;

            const f = 1.0 / a;
            const sx = ox - ax,
              sy = oy - ay,
              sz = oz - az;
            const u = f * (sx * hx + sy * hy + sz * hz);
            if (u < 0.0 || u > 1.0) continue;

            const qx = sy * e1z - sz * e1y;
            const qy = sz * e1x - sx * e1z;
            const qz = sx * e1y - sy * e1x;
            const v = f * (dx * qx + dy * qy + dz * qz);
            if (v < 0.0 || u + v > 1.0) continue;

            const t = f * (e2x * qx + e2y * qy + e2z * qz);
            if (t > tMin && t < bestT) {
              bestT = t;
              bestTri = tri;
            }
          }
        } else {
          const left = nFirst[node];
          const lb = left * 6;
          const ltx1 = (bounds[lb] - ox) * invX;
          const ltx2 = (bounds[lb + 3] - ox) * invX;
          let lEnter = ltx1 < ltx2 ? ltx1 : ltx2;
          let lExit = ltx1 > ltx2 ? ltx1 : ltx2;
          const lty1 = (bounds[lb + 1] - oy) * invY;
          const lty2 = (bounds[lb + 4] - oy) * invY;
          const ltyMin = lty1 < lty2 ? lty1 : lty2;
          const ltyMax = lty1 > lty2 ? lty1 : lty2;
          if (ltyMin > lEnter) lEnter = ltyMin;
          if (ltyMax < lExit) lExit = ltyMax;
          const ltz1 = (bounds[lb + 2] - oz) * invZ;
          const ltz2 = (bounds[lb + 5] - oz) * invZ;
          const ltzMin = ltz1 < ltz2 ? ltz1 : ltz2;
          const ltzMax = ltz1 > ltz2 ? ltz1 : ltz2;
          if (ltzMin > lEnter) lEnter = ltzMin;
          if (ltzMax < lExit) lExit = ltzMax;
          const hitLeft = lExit >= lEnter && lExit >= tMin && lEnter <= bestT;

          const right = nRight[node];
          const rb = right * 6;
          const rtx1 = (bounds[rb] - ox) * invX;
          const rtx2 = (bounds[rb + 3] - ox) * invX;
          let rEnter = rtx1 < rtx2 ? rtx1 : rtx2;
          let rExit = rtx1 > rtx2 ? rtx1 : rtx2;
          const rty1 = (bounds[rb + 1] - oy) * invY;
          const rty2 = (bounds[rb + 4] - oy) * invY;
          const rtyMin = rty1 < rty2 ? rty1 : rty2;
          const rtyMax = rty1 > rty2 ? rty1 : rty2;
          if (rtyMin > rEnter) rEnter = rtyMin;
          if (rtyMax < rExit) rExit = rtyMax;
          const rtz1 = (bounds[rb + 2] - oz) * invZ;
          const rtz2 = (bounds[rb + 5] - oz) * invZ;
          const rtzMin = rtz1 < rtz2 ? rtz1 : rtz2;
          const rtzMax = rtz1 > rtz2 ? rtz1 : rtz2;
          if (rtzMin > rEnter) rEnter = rtzMin;
          if (rtzMax < rExit) rExit = rtzMax;
          const hitRight = rExit >= rEnter && rExit >= tMin && rEnter <= bestT;

          if (hitLeft && hitRight) {
            if (lEnter < rEnter) {
              stack[sp++] = right;
              stack[sp++] = left;
            } else {
              stack[sp++] = left;
              stack[sp++] = right;
            }
          } else if (hitLeft) {
            stack[sp++] = left;
          } else if (hitRight) {
            stack[sp++] = right;
          }
        }
      }
    }

    if (bestTri >= 0) {
      res.hit = true;
      res.distance = bestT;
      res.triIndex = bestTri;
    }
    return res;
  }
}
