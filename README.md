# Priority-Pinned World-Space Bounce-Tree Lighting Algorithm (Prototype 1)

An interactive real-time 3D Global Illumination (GI) prototype and C++ / OpenGL 4.5 benchmark suite implementing a **Priority-Pinned World-Space Bounce-Tree Lighting Algorithm** with Cook-Torrance GGX PBR shading.

---

## Core Algorithm Overview

The pipeline decouples world-space geometry caching, multi-bounce GI tree construction, and camera-space PBR shading into three strict stages:

### Stage 0 — World Geometry Cache (`Dirty-Object Only`)
- Stores flat typed arrays for all `N` scene surfels/triangles (`worldCentroid`, `worldNormal`, `surfaceArea`, `materialID`, `worldVertices`, `worldVertexNormals`, `worldUVs`).
- Transforms vertices and normals **once** on load and re-transforms only slices where `object.isDirty === true`.
- Moving the camera or point lights **never** triggers Stage 0.

### Stage 1 — Unified Priority-Pinned Bounce Tree (`Dirty-Light or Dirty-Object Only`)
Maintains **one node per surface** in `SurfaceLightCache[N]` (`priorityLevel`, `hasEmitted`, `integratedColor`, `integratedIntensity`, `incomingHits[]`, `outRays[]`) and executes **Breadth-First by Priority (`level = 1 .. maxBounces`)**:
1. **Facing Filter:** Keep surfaces where `dot(worldNormal, L) > 0` (and `dot(emitterNormal, -L) > 0` for surface emitters).
2. **Visibility / Shadow Check:** Two-level SAH BVH segment test (`surfacePos + N * eps` to `emitterPos`).
3. **Cycle / Loop Guard:** Rejects self-hits (`surfaceID === emitterID`) and any `surfaceID` in `emitter.ancestorSet` (eliminates `A -> B -> A` and `A -> B -> C -> A` ping-pong loops).
4. **Gate 1 — Dynamic Input Rejection Test:** Threshold scales dynamically with the surface's current `integratedIntensity`:
   - Unlit/shadowed surfaces (`E ≈ 0`) use a much lower effective threshold (`0.04 × baseThreshold`) so subtle indirect bounce light can illuminate dark areas.
   - Already-bright surfaces use a higher effective threshold (up to `1.84 × baseThreshold`) so minor hits are pruned unless they deliver a major contribution.
5. **Priority Pinning & Multi-Branch Integration:** First hit permanently pins `priorityLevel = level`; later hits from deeper levels integrate radiance into `integratedColor` without demoting `priorityLevel` or duplicating nodes.
6. **Gate 2 — Dynamic Outgoing Reach Test:** Queries BVH nearest hit distance `dNearest` along `reflect(-L, worldNormal)` and tests `origReflIntensity / (dNearest^2 + falloff)` against a saturation-scaled `outgoingReachThreshold`; passing rays are cached in `outRays[]`.
7. **Level Sync Barrier:** Waits until all emitters at `level` finish integrating.
8. **Non-Looping Next-Bounce Emission:** Only surfaces pinned at `level` that passed Gate 2 with `hasEmitted === false` emit into `level + 1` (setting `hasEmitted = true`, passing a cloned `ancestorSet`, and clamping carried radiance `< 0.95`).

### Stage 2 — Priority-Ordered Camera Read-Only Shading Pass
- Renders surfaces ordered by `priorityLevel` (`1 -> 2 -> 3 -> 4 -> Unlit`), reading `SurfaceLightCache` directly from GPU textures/SSBOs with **zero** Stage 0 or Stage 1 work during camera movement.
- Evaluates Cook-Torrance GGX PBR specular against cached `outRays[]` using procedural Albedo, Normal, Roughness, and Metallic/AO maps, followed by ACES Filmic tonemapping and sRGB conversion.

---

## Known Issues in Prototype 1 (To Be Addressed Next)

> [!WARNING]
> ### Shadow & Multi-Bounce Issues Identified in Prototype 1
> 1. **Per-Surfel Centroid Shadow Aliasing & Contact Artifacts:** Visibility (`bvh.isOccluded`) is evaluated only at each triangle's single `worldCentroid`. On larger floor/wall triangles or triangles partially covered by resting objects (`y = 0`), single-point shadow tests create coarse shadow boundaries, checkerboard contact gaps, or unlit patches around object bases.
> 2. **Shadow-Edge Interpolation Blurring / Light Leaks:** Smooth per-vertex GI averaging across shared vertices softens hard centroid shadow steps in Mode 1, which can bleed lit values across shadow edges into occluded regions on coarse meshes.
> 3. **Secondary Bounce Attenuation Bias vs. Path Tracing:** Carrying `integratedColor * albedo` at Step 8 applies `albedo` a second time relative to unbiased radiosity/path tracing, reducing secondary bounce brightness (`RMSE ≈ 0.17–0.36` vs. 24 spp Monte Carlo Path Tracing).
> 4. **Pre-Gate BVH Ray Overhead on High-Poly Meshes:** Because Gate 1 runs *after* `bvh.isOccluded`, millions of shadow rays are traced on high-poly scenes (`~4.58M` rays at `53.8k` tris) before being rejected by Gate 1.

---

## Implementations Included

### 1. WebGL2 / Three.js Interactive Prototype (Root)
- `geometryCache.js`, `bvh.js`, `bounceTree.js`, `cameraRenderer.js`, `textures.js`, `main.js`
- Features 5 debug view modes, Priority Render Step slider (`1 / 2 / 3 / All`), 3D `TransformControls` light dragging, selectable sphere/box PBR materials, live telemetry counters, and click-to-inspect `SurfaceLightCache[i]` readout.
```bash
npm install
npm run dev
```

### 2. Native C++20 / OpenGL 4.5 Benchmark & Visualizer (`cpp_opengl/`)
- Compares **Priority-Pinned Bounce Tree** against **Instant Radiosity (VPL)**, **Unpruned Radiosity**, and **Monte Carlo Path Tracing (24 spp Reference)** across Standard (`1,840` tris), High-Poly Sculpture (`24,112` tris), Ultra High-Poly (`53,856` tris), and custom `.obj` models.

| Scene | Algorithm | Time (ms) | Rays Cast | Pruned | Cycles | RMSE vs PT | PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Standard (1,840 tris)** | Priority-Pinned Bounce Tree | 28.85 | 485,753 | 360,380 | 11,928 | 0.3641 | 8.77 |
| | Instant Radiosity (96 VPL) | 4.45 | 111,027 | 0 | 0 | 0.2125 | 13.45 |
| | Unpruned Radiosity | 54.79 | 1,102,062 | 0 | 34,352 | 0.2659 | 11.50 |
| **High-Poly (24,112 tris)** | Priority-Pinned Bounce Tree | 649.42 | 5,852,947 | 1,800,360 | 17,843 | 0.1736 | 15.21 |
| | Instant Radiosity (96 VPL) | 127.26 | 1,145,123 | 0 | 0 | 0.1065 | 19.46 |
| **Ultra (53,856 tris)** | Priority-Pinned Bounce Tree | 1824.45 | 14,509,356 | 4,586,148 | 17,186 | 0.1773 | 15.02 |
| | Instant Radiosity (96 VPL) | 313.19 | 2,555,260 | 0 | 0 | 0.1099 | 19.18 |
