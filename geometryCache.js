/**
 * Stage 0: World Geometry Cache (Dirty-Object Only)
 *
 * Stores flat typed arrays for all scene surfels/triangles:
 * - worldCentroid[3 * N]
 * - worldNormal[3 * N]
 * - surfaceArea[N]
 * - materialID[N]
 * - worldVertices[9 * N]       (v0, v1, v2 in world space for BVH & Stage 2)
 * - worldVertexNormals[9 * N]  (smooth normals per vertex for specular shading)
 *
 * Transforms vertices/normals ONCE on load, and re-transforms an object's slice
 * ONLY when object.isDirty === true.
 */

export const SPHERE_PRESETS = {
  'brushed-gold': {
    name: 'Brushed Gold Metal',
    albedo: [0.95, 0.88, 0.74],
    roughness: 0.16,
    metallic: 0.9,
    texLayer: 3,
  },
  'hammered-copper': {
    name: 'Hammered Copper',
    albedo: [0.92, 0.52, 0.36],
    roughness: 0.24,
    metallic: 0.92,
    texLayer: 4,
  },
  'carbon-weave': {
    name: 'Carbon Fiber Weave',
    albedo: [0.24, 0.25, 0.28],
    roughness: 0.32,
    metallic: 0.55,
    texLayer: 5,
  },
  'terracotta-stone': {
    name: 'Matte Terracotta',
    albedo: [0.78, 0.46, 0.34],
    roughness: 0.84,
    metallic: 0.0,
    texLayer: 6,
  },
};

export const BOX_PRESETS = {
  'wooden-crate': {
    name: 'Framed Wooden Crate',
    albedo: [0.79, 0.64, 0.48],
    roughness: 0.78,
    metallic: 0.0,
    texLayer: 7,
  },
  'woven-cotton': {
    name: 'Woven Cotton Fabric',
    albedo: [0.82, 0.78, 0.72],
    roughness: 0.9,
    metallic: 0.0,
    texLayer: 8,
  },
  'cardboard-carton': {
    name: 'Cardboard Carton',
    albedo: [0.76, 0.65, 0.5],
    roughness: 0.86,
    metallic: 0.0,
    texLayer: 9,
  },
  'carved-limestone': {
    name: 'Carved Limestone',
    albedo: [0.8, 0.78, 0.72],
    roughness: 0.84,
    metallic: 0.0,
    texLayer: 10,
  },
};

export const MATERIALS = [
  {
    id: 0,
    name: 'Matte White',
    albedo: [0.84, 0.82, 0.78],
    roughness: 0.9,
    metallic: 0.0,
    texLayer: 0,
  },
  {
    id: 1,
    name: 'Matte Red',
    albedo: [0.86, 0.13, 0.11],
    roughness: 0.9,
    metallic: 0.0,
    texLayer: 1,
  },
  {
    id: 2,
    name: 'Matte Green',
    albedo: [0.13, 0.78, 0.21],
    roughness: 0.9,
    metallic: 0.0,
    texLayer: 2,
  },
  {
    id: 3,
    ...SPHERE_PRESETS['brushed-gold'],
  },
  {
    id: 4,
    ...BOX_PRESETS['wooden-crate'],
  },
  {
    id: 5,
    name: 'Semi-Glossy Pillar',
    albedo: [0.76, 0.81, 0.88],
    roughness: 0.34,
    metallic: 0.18,
    texLayer: 11,
  },
];

function createSubdividedQuad(origin, edgeU, edgeV, segU, segV, uvScale = 2.0) {
  const triCount = segU * segV * 2;
  const positions = new Float32Array(triCount * 9);
  const normals = new Float32Array(triCount * 9);
  const uvs = new Float32Array(triCount * 6);

  // Face normal from edgeU x edgeV
  const nx = edgeU[1] * edgeV[2] - edgeU[2] * edgeV[1];
  const ny = edgeU[2] * edgeV[0] - edgeU[0] * edgeV[2];
  const nz = edgeU[0] * edgeV[1] - edgeU[1] * edgeV[0];
  const nLen = Math.hypot(nx, ny, nz) || 1;
  const fnx = nx / nLen;
  const fny = ny / nLen;
  const fnz = nz / nLen;

  let pIdx = 0;
  let nIdx = 0;
  let uvIdx = 0;

  const pushVert = (u, v) => {
    positions[pIdx++] = origin[0] + edgeU[0] * u + edgeV[0] * v;
    positions[pIdx++] = origin[1] + edgeU[1] * u + edgeV[1] * v;
    positions[pIdx++] = origin[2] + edgeU[2] * u + edgeV[2] * v;
    normals[nIdx++] = fnx;
    normals[nIdx++] = fny;
    normals[nIdx++] = fnz;
    uvs[uvIdx++] = u * uvScale;
    uvs[uvIdx++] = v * uvScale;
  };

  for (let iv = 0; iv < segV; iv++) {
    const v0 = iv / segV;
    const v1 = (iv + 1) / segV;
    for (let iu = 0; iu < segU; iu++) {
      const u0 = iu / segU;
      const u1 = (iu + 1) / segU;

      // Tri 1: (u0,v0) -> (u1,v0) -> (u1,v1)
      pushVert(u0, v0);
      pushVert(u1, v0);
      pushVert(u1, v1);

      // Tri 2: (u0,v0) -> (u1,v1) -> (u0,v1)
      pushVert(u0, v0);
      pushVert(u1, v1);
      pushVert(u0, v1);
    }
  }

  return { positions, normals, uvs, triCount };
}

function createSubdividedBox(w, h, d, segs) {
  const hw = w * 0.5;
  const hh = h * 0.5;
  const hd = d * 0.5;

  const faces = [
    // +Z front
    createSubdividedQuad([-hw, -hh, hd], [w, 0, 0], [0, h, 0], segs, segs, 1.0),
    // -Z back
    createSubdividedQuad([hw, -hh, -hd], [-w, 0, 0], [0, h, 0], segs, segs, 1.0),
    // +X right
    createSubdividedQuad([hw, -hh, hd], [0, 0, -d], [0, h, 0], segs, segs, 1.0),
    // -X left
    createSubdividedQuad([-hw, -hh, -hd], [0, 0, d], [0, h, 0], segs, segs, 1.0),
    // +Y top
    createSubdividedQuad([-hw, hh, hd], [w, 0, 0], [0, 0, -d], segs, segs, 1.0),
    // -Y bottom
    createSubdividedQuad([-hw, -hh, -hd], [w, 0, 0], [0, 0, d], segs, segs, 1.0),
  ];

  const totalTris = faces.reduce((s, f) => s + f.triCount, 0);
  const positions = new Float32Array(totalTris * 9);
  const normals = new Float32Array(totalTris * 9);
  const uvs = new Float32Array(totalTris * 6);
  let offset = 0;
  let uvOffset = 0;
  for (const f of faces) {
    positions.set(f.positions, offset);
    normals.set(f.normals, offset);
    uvs.set(f.uvs, uvOffset);
    offset += f.positions.length;
    uvOffset += f.uvs.length;
  }
  return { positions, normals, uvs, triCount: totalTris };
}

function createSubdividedSphere(radius, lonSegs, latSegs) {
  const tris = [];
  const vert = (iLat, iLon) => {
    const u = (iLon / lonSegs) * 2.0;
    const v = 1.0 - iLat / latSegs;
    const phi = (iLat / latSegs) * Math.PI;
    const theta = (iLon / lonSegs) * Math.PI * 2;
    const sinPhi = Math.sin(phi);
    const nx = sinPhi * Math.cos(theta);
    const ny = Math.cos(phi);
    const nz = -sinPhi * Math.sin(theta);
    return [nx * radius, ny * radius, nz * radius, nx, ny, nz, u, v];
  };

  for (let iLat = 0; iLat < latSegs; iLat++) {
    for (let iLon = 0; iLon < lonSegs; iLon++) {
      const a = vert(iLat, iLon);
      const b = vert(iLat + 1, iLon);
      const c = vert(iLat + 1, iLon + 1);
      const d = vert(iLat, iLon + 1);

      if (iLat !== 0) {
        tris.push(a, b, d);
      }
      if (iLat !== latSegs - 1) {
        tris.push(b, c, d);
      }
    }
  }

  const triCount = tris.length / 3;
  const positions = new Float32Array(triCount * 9);
  const normals = new Float32Array(triCount * 9);
  const uvs = new Float32Array(triCount * 6);

  for (let i = 0; i < tris.length; i++) {
    const v = tris[i];
    positions[i * 3 + 0] = v[0];
    positions[i * 3 + 1] = v[1];
    positions[i * 3 + 2] = v[2];
    normals[i * 3 + 0] = v[3];
    normals[i * 3 + 1] = v[4];
    normals[i * 3 + 2] = v[5];
    uvs[i * 2 + 0] = v[6];
    uvs[i * 2 + 1] = v[7];
  }

  return { positions, normals, uvs, triCount };
}

function createSubdividedPillar(radius, height, radialSegs, heightSegs) {
  const tris = [];
  const hh = height * 0.5;

  // Side quads
  for (let iy = 0; iy < heightSegs; iy++) {
    const v0 = (iy / heightSegs) * 2.0;
    const v1 = ((iy + 1) / heightSegs) * 2.0;
    const y0 = -hh + (iy / heightSegs) * height;
    const y1 = -hh + ((iy + 1) / heightSegs) * height;
    for (let ir = 0; ir < radialSegs; ir++) {
      const u0 = (ir / radialSegs) * 2.0;
      const u1 = ((ir + 1) / radialSegs) * 2.0;
      const t0 = (ir / radialSegs) * Math.PI * 2;
      const t1 = ((ir + 1) / radialSegs) * Math.PI * 2;
      const c0 = Math.cos(t0);
      const s0 = -Math.sin(t0);
      const c1 = Math.cos(t1);
      const s1 = -Math.sin(t1);

      const a = [c0 * radius, y0, s0 * radius, c0, 0, s0, u0, v0];
      const b = [c1 * radius, y0, s1 * radius, c1, 0, s1, u1, v0];
      const c = [c1 * radius, y1, s1 * radius, c1, 0, s1, u1, v1];
      const d = [c0 * radius, y1, s0 * radius, c0, 0, s0, u0, v1];

      tris.push(a, b, c);
      tris.push(a, c, d);
    }
  }

  // Top & bottom caps
  const topCenter = [0, hh, 0, 0, 1, 0, 0.5, 0.5];
  const botCenter = [0, -hh, 0, 0, -1, 0, 0.5, 0.5];
  for (let ir = 0; ir < radialSegs; ir++) {
    const t0 = (ir / radialSegs) * Math.PI * 2;
    const t1 = ((ir + 1) / radialSegs) * Math.PI * 2;
    const c0 = Math.cos(t0);
    const s0 = -Math.sin(t0);
    const c1 = Math.cos(t1);
    const s1 = -Math.sin(t1);

    tris.push(
      topCenter,
      [c0 * radius, hh, s0 * radius, 0, 1, 0, 0.5 + c0 * 0.5, 0.5 + s0 * 0.5],
      [c1 * radius, hh, s1 * radius, 0, 1, 0, 0.5 + c1 * 0.5, 0.5 + s1 * 0.5]
    );
    tris.push(
      botCenter,
      [c1 * radius, -hh, s1 * radius, 0, -1, 0, 0.5 + c1 * 0.5, 0.5 + s1 * 0.5],
      [c0 * radius, -hh, s0 * radius, 0, -1, 0, 0.5 + c0 * 0.5, 0.5 + s0 * 0.5]
    );
  }

  const triCount = tris.length / 3;
  const positions = new Float32Array(triCount * 9);
  const normals = new Float32Array(triCount * 9);
  const uvs = new Float32Array(triCount * 6);
  for (let i = 0; i < tris.length; i++) {
    const v = tris[i];
    positions[i * 3 + 0] = v[0];
    positions[i * 3 + 1] = v[1];
    positions[i * 3 + 2] = v[2];
    normals[i * 3 + 0] = v[3];
    normals[i * 3 + 1] = v[4];
    normals[i * 3 + 2] = v[5];
    uvs[i * 2 + 0] = v[6];
    uvs[i * 2 + 1] = v[7];
  }
  return { positions, normals, uvs, triCount };
}

export class GeometryCache {
  constructor() {
    this.objects = [];
    this.objectIndexByName = new Map();
    this.triangleCount = 0;
    this.stage0Runs = 0;
    this.lastUpdatedObjects = [];

    // Flat typed arrays allocated after registering scene objects
    this.worldCentroid = null;
    this.worldNormal = null;
    this.surfaceArea = null;
    this.materialID = null;
    this.objectID = null;
    this.worldVertices = null;
    this.worldVertexNormals = null;
    this.worldUVs = null;

    this._buildDefaultCornellScene();
  }

  _buildDefaultCornellScene() {
    const wallSegs = 10;
    const roomSize = 4.0;
    const half = roomSize * 0.5;

    const specs = [
      {
        name: 'Left Red Wall',
        materialId: 1,
        mesh: createSubdividedQuad([-half, 0, -half], [0, roomSize, 0], [0, 0, roomSize], wallSegs, wallSegs),
        position: [0, 0, 0],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Right Green Wall',
        materialId: 2,
        mesh: createSubdividedQuad([half, 0, -half], [0, 0, roomSize], [0, roomSize, 0], wallSegs, wallSegs),
        position: [0, 0, 0],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Back White Wall',
        materialId: 0,
        mesh: createSubdividedQuad([-half, 0, -half], [roomSize, 0, 0], [0, roomSize, 0], wallSegs, wallSegs),
        position: [0, 0, 0],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Floor White',
        materialId: 0,
        mesh: createSubdividedQuad([-half, 0, half], [roomSize, 0, 0], [0, 0, -roomSize], wallSegs, wallSegs),
        position: [0, 0, 0],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Ceiling White',
        materialId: 0,
        mesh: createSubdividedQuad([-half, roomSize, -half], [roomSize, 0, 0], [0, 0, roomSize], wallSegs, wallSegs),
        position: [0, 0, 0],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Glossy Metallic Sphere',
        materialId: 3,
        mesh: createSubdividedSphere(0.56, 18, 12),
        position: [-1.28, 0.56, -1.24],
        rotationY: 0,
        movable: false,
      },
      {
        name: 'Movable Matte Box',
        materialId: 4,
        mesh: createSubdividedBox(0.92, 1.0, 0.92, 4),
        position: [0.0, 0.5, 0.25],
        rotationY: 0.3,
        movable: true,
      },
      {
        name: 'Semi-Glossy Pillar',
        materialId: 5,
        mesh: createSubdividedPillar(0.40, 2.45, 14, 8),
        position: [1.36, 1.225, -1.32],
        rotationY: 0,
        movable: false,
      },
    ];

    let startTri = 0;
    for (let idx = 0; idx < specs.length; idx++) {
      const s = specs[idx];
      const obj = {
        id: idx,
        name: s.name,
        materialId: s.materialId,
        startTri,
        triCount: s.mesh.triCount,
        localPositions: s.mesh.positions,
        localNormals: s.mesh.normals,
        localUVs: s.mesh.uvs,
        position: [...s.position],
        rotationY: s.rotationY,
        movable: s.movable,
        isDirty: true,
      };
      this.objects.push(obj);
      this.objectIndexByName.set(s.name, idx);
      startTri += s.mesh.triCount;
    }

    const N = startTri;
    this.triangleCount = N;
    this.worldCentroid = new Float32Array(3 * N);
    this.worldNormal = new Float32Array(3 * N);
    this.surfaceArea = new Float32Array(N);
    this.materialID = new Uint32Array(N);
    this.objectID = new Uint32Array(N);
    this.worldVertices = new Float32Array(9 * N);
    this.worldVertexNormals = new Float32Array(9 * N);
    this.worldUVs = new Float32Array(6 * N);

    // Populate constant per-triangle IDs and UVs
    for (const obj of this.objects) {
      const end = obj.startTri + obj.triCount;
      this.worldUVs.set(obj.localUVs, obj.startTri * 6);
      for (let t = obj.startTri; t < end; t++) {
        this.materialID[t] = obj.materialId;
        this.objectID[t] = obj.id;
      }
    }
  }

  getObject(name) {
    const idx = this.objectIndexByName.get(name);
    return idx !== undefined ? this.objects[idx] : null;
  }

  setObjectPositionXZ(name, x, z) {
    const obj = this.getObject(name);
    if (!obj) return false;
    if (obj.position[0] === x && obj.position[2] === z) return false;
    obj.position[0] = x;
    obj.position[2] = z;
    obj.isDirty = true;
    return true;
  }

  hasDirtyObjects() {
    for (let i = 0; i < this.objects.length; i++) {
      if (this.objects[i].isDirty) return true;
    }
    return false;
  }

  /**
   * Stage 0 execution: transforms ONLY objects with isDirty === true.
   * Returns { ran: boolean, updatedObjects: string[] }.
   */
  updateDirtyObjects() {
    if (!this.hasDirtyObjects()) {
      this.lastUpdatedObjects = [];
      return { ran: false, updatedObjects: [] };
    }

    const updated = [];
    for (let i = 0; i < this.objects.length; i++) {
      const obj = this.objects[i];
      if (!obj.isDirty) continue;
      this._transformObjectSlice(obj);
      obj.isDirty = false;
      updated.push(obj.name);
    }

    this.stage0Runs += 1;
    this.lastUpdatedObjects = updated;
    return { ran: true, updatedObjects: updated };
  }

  _transformObjectSlice(obj) {
    const { startTri, triCount, localPositions, localNormals, position, rotationY } = obj;
    const cosY = Math.cos(rotationY);
    const sinY = Math.sin(rotationY);
    const tx = position[0];
    const ty = position[1];
    const tz = position[2];

    const worldVerts = this.worldVertices;
    const worldVNorms = this.worldVertexNormals;
    const centroids = this.worldCentroid;
    const faceNormals = this.worldNormal;
    const areas = this.surfaceArea;

    for (let localTri = 0; localTri < triCount; localTri++) {
      const tri = startTri + localTri;
      const srcBase = localTri * 9;
      const dstBase = tri * 9;

      // Transform 3 vertices (Y-rotation + translation)
      for (let v = 0; v < 3; v++) {
        const s = srcBase + v * 3;
        const d = dstBase + v * 3;

        const lx = localPositions[s];
        const ly = localPositions[s + 1];
        const lz = localPositions[s + 2];

        worldVerts[d] = lx * cosY + lz * sinY + tx;
        worldVerts[d + 1] = ly + ty;
        worldVerts[d + 2] = -lx * sinY + lz * cosY + tz;

        const nlx = localNormals[s];
        const nly = localNormals[s + 1];
        const nlz = localNormals[s + 2];

        const wnx = nlx * cosY + nlz * sinY;
        const wny = nly;
        const wnz = -nlx * sinY + nlz * cosY;
        const wnLen = Math.hypot(wnx, wny, wnz) || 1;
        worldVNorms[d] = wnx / wnLen;
        worldVNorms[d + 1] = wny / wnLen;
        worldVNorms[d + 2] = wnz / wnLen;
      }

      const ax = worldVerts[dstBase];
      const ay = worldVerts[dstBase + 1];
      const az = worldVerts[dstBase + 2];
      const bx = worldVerts[dstBase + 3];
      const by = worldVerts[dstBase + 4];
      const bz = worldVerts[dstBase + 5];
      const cx = worldVerts[dstBase + 6];
      const cy = worldVerts[dstBase + 7];
      const cz = worldVerts[dstBase + 8];

      const cBase = tri * 3;
      centroids[cBase] = (ax + bx + cx) / 3.0;
      centroids[cBase + 1] = (ay + by + cy) / 3.0;
      centroids[cBase + 2] = (az + bz + cz) / 3.0;

      const e1x = bx - ax;
      const e1y = by - ay;
      const e1z = bz - az;
      const e2x = cx - ax;
      const e2y = cy - ay;
      const e2z = cz - az;

      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const len = Math.hypot(nx, ny, nz);

      areas[tri] = 0.5 * len;
      if (len > 1e-12) {
        const inv = 1.0 / len;
        faceNormals[cBase] = nx * inv;
        faceNormals[cBase + 1] = ny * inv;
        faceNormals[cBase + 2] = nz * inv;
      } else {
        faceNormals[cBase] = 0;
        faceNormals[cBase + 1] = 1;
        faceNormals[cBase + 2] = 0;
      }
    }
  }
}
