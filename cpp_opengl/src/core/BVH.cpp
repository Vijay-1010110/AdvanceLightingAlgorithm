#include "BVH.hpp"
#include "GeometryCache.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace gi {

namespace {
constexpr uint32_t LEAF_MAX_TRIS = 4;
constexpr int SAH_BINS = 8;
constexpr float RAY_EPS = 1e-6f;

inline bool intersectAABB(float minX, float minY, float minZ,
                          float maxX, float maxY, float maxZ,
                          float ox, float oy, float oz,
                          float invX, float invY, float invZ,
                          float tMin, float tMax, float& outEnter) {
    float tx1 = (minX - ox) * invX;
    float tx2 = (maxX - ox) * invX;
    float tEnter = tx1 < tx2 ? tx1 : tx2;
    float tExit = tx1 > tx2 ? tx1 : tx2;

    float ty1 = (minY - oy) * invY;
    float ty2 = (maxY - oy) * invY;
    float tyMin = ty1 < ty2 ? ty1 : ty2;
    float tyMax = ty1 > ty2 ? ty1 : ty2;
    if (tyMin > tEnter) tEnter = tyMin;
    if (tyMax < tExit) tExit = tyMax;

    float tz1 = (minZ - oz) * invZ;
    float tz2 = (maxZ - oz) * invZ;
    float tzMin = tz1 < tz2 ? tz1 : tz2;
    float tzMax = tz1 > tz2 ? tz1 : tz2;
    if (tzMin > tEnter) tEnter = tzMin;
    if (tzMax < tExit) tExit = tzMax;

    outEnter = tEnter;
    return tExit >= tEnter && tExit >= tMin && tEnter <= tMax;
}
} // namespace

void ObjectBLAS::build(const float* verts, uint32_t start, uint32_t count) {
    startTri = start;
    triCount = count;
    triOrder.resize(count);
    triMinX.resize(count); triMinY.resize(count); triMinZ.resize(count);
    triMaxX.resize(count); triMaxY.resize(count); triMaxZ.resize(count);
    triCenX.resize(count); triCenY.resize(count); triCenZ.resize(count);

    for (uint32_t i = 0; i < count; ++i) {
        triOrder[i] = i;
        uint32_t b = (start + i) * 9;
        float x0 = verts[b + 0], y0 = verts[b + 1], z0 = verts[b + 2];
        float x1 = verts[b + 3], y1 = verts[b + 4], z1 = verts[b + 5];
        float x2 = verts[b + 6], y2 = verts[b + 7], z2 = verts[b + 8];

        triMinX[i] = std::min({x0, x1, x2}) - 1e-5f;
        triMinY[i] = std::min({y0, y1, y2}) - 1e-5f;
        triMinZ[i] = std::min({z0, z1, z2}) - 1e-5f;
        triMaxX[i] = std::max({x0, x1, x2}) + 1e-5f;
        triMaxY[i] = std::max({y0, y1, y2}) + 1e-5f;
        triMaxZ[i] = std::max({z0, z1, z2}) + 1e-5f;
        triCenX[i] = (x0 + x1 + x2) / 3.0f;
        triCenY[i] = (y0 + y1 + y2) / 3.0f;
        triCenZ[i] = (z0 + z1 + z2) / 3.0f;
    }

    nodes.clear();
    nodes.reserve(count * 2 + 4);
    if (count > 0) {
        buildRecursive(0, count);
        minX = nodes[0].minX; minY = nodes[0].minY; minZ = nodes[0].minZ;
        maxX = nodes[0].maxX; maxY = nodes[0].maxY; maxZ = nodes[0].maxZ;
    }
}

int32_t ObjectBLAS::buildRecursive(uint32_t start, uint32_t end) {
    int32_t nodeIdx = int32_t(nodes.size());
    nodes.emplace_back();
    uint32_t count = end - start;

    float bMinX = 1e30f, bMinY = 1e30f, bMinZ = 1e30f;
    float bMaxX = -1e30f, bMaxY = -1e30f, bMaxZ = -1e30f;
    float cMinX = 1e30f, cMinY = 1e30f, cMinZ = 1e30f;
    float cMaxX = -1e30f, cMaxY = -1e30f, cMaxZ = -1e30f;

    for (uint32_t i = start; i < end; ++i) {
        uint32_t t = triOrder[i];
        bMinX = std::min(bMinX, triMinX[t]); bMinY = std::min(bMinY, triMinY[t]); bMinZ = std::min(bMinZ, triMinZ[t]);
        bMaxX = std::max(bMaxX, triMaxX[t]); bMaxY = std::max(bMaxY, triMaxY[t]); bMaxZ = std::max(bMaxZ, triMaxZ[t]);
        cMinX = std::min(cMinX, triCenX[t]); cMinY = std::min(cMinY, triCenY[t]); cMinZ = std::min(cMinZ, triCenZ[t]);
        cMaxX = std::max(cMaxX, triCenX[t]); cMaxY = std::max(cMaxY, triCenY[t]); cMaxZ = std::max(cMaxZ, triCenZ[t]);
    }

    nodes[nodeIdx].minX = bMinX; nodes[nodeIdx].minY = bMinY; nodes[nodeIdx].minZ = bMinZ;
    nodes[nodeIdx].maxX = bMaxX; nodes[nodeIdx].maxY = bMaxY; nodes[nodeIdx].maxZ = bMaxZ;

    if (count <= LEAF_MAX_TRIS) {
        nodes[nodeIdx].firstOrLeft = int32_t(start);
        nodes[nodeIdx].rightOrCount = int32_t(count);
        return nodeIdx;
    }

    float dxBox = bMaxX - bMinX, dyBox = bMaxY - bMinY, dzBox = bMaxZ - bMinZ;
    float parentArea = std::max(dxBox * dyBox + dyBox * dzBox + dzBox * dxBox, 1e-6f);

    int bestAxis = -1;
    float bestSplit = 0.0f;
    float bestCost = float(count);

    const float cMins[3] = {cMinX, cMinY, cMinZ};
    const float cMaxs[3] = {cMaxX, cMaxY, cMaxZ};
    const std::vector<float>* cenArrs[3] = {&triCenX, &triCenY, &triCenZ};

    for (int axis = 0; axis < 3; ++axis) {
        float extent = cMaxs[axis] - cMins[axis];
        if (extent < 1e-5f) continue;

        int binCount[SAH_BINS]{};
        float binMinX[SAH_BINS], binMinY[SAH_BINS], binMinZ[SAH_BINS];
        float binMaxX[SAH_BINS], binMaxY[SAH_BINS], binMaxZ[SAH_BINS];
        for (int b = 0; b < SAH_BINS; ++b) {
            binMinX[b] = binMinY[b] = binMinZ[b] = 1e30f;
            binMaxX[b] = binMaxY[b] = binMaxZ[b] = -1e30f;
        }

        const auto& cen = *cenArrs[axis];
        float scale = SAH_BINS / extent;
        for (uint32_t i = start; i < end; ++i) {
            uint32_t t = triOrder[i];
            int b = std::clamp(int((cen[t] - cMins[axis]) * scale), 0, SAH_BINS - 1);
            binCount[b]++;
            binMinX[b] = std::min(binMinX[b], triMinX[t]);
            binMinY[b] = std::min(binMinY[b], triMinY[t]);
            binMinZ[b] = std::min(binMinZ[b], triMinZ[t]);
            binMaxX[b] = std::max(binMaxX[b], triMaxX[t]);
            binMaxY[b] = std::max(binMaxY[b], triMaxY[t]);
            binMaxZ[b] = std::max(binMaxZ[b], triMaxZ[t]);
        }

        int leftCount[SAH_BINS - 1]{};
        float leftArea[SAH_BINS - 1]{};
        int acc = 0;
        float lx0 = 1e30f, ly0 = 1e30f, lz0 = 1e30f;
        float lx1 = -1e30f, ly1 = -1e30f, lz1 = -1e30f;
        for (int b = 0; b < SAH_BINS - 1; ++b) {
            if (binCount[b] > 0) {
                acc += binCount[b];
                lx0 = std::min(lx0, binMinX[b]); ly0 = std::min(ly0, binMinY[b]); lz0 = std::min(lz0, binMinZ[b]);
                lx1 = std::max(lx1, binMaxX[b]); ly1 = std::max(ly1, binMaxY[b]); lz1 = std::max(lz1, binMaxZ[b]);
            }
            leftCount[b] = acc;
            if (acc > 0) {
                float sx = lx1 - lx0, sy = ly1 - ly0, sz = lz1 - lz0;
                leftArea[b] = sx * sy + sy * sz + sz * sx;
            }
        }

        acc = 0;
        float rx0 = 1e30f, ry0 = 1e30f, rz0 = 1e30f;
        float rx1 = -1e30f, ry1 = -1e30f, rz1 = -1e30f;
        for (int b = SAH_BINS - 1; b >= 1; --b) {
            if (binCount[b] > 0) {
                acc += binCount[b];
                rx0 = std::min(rx0, binMinX[b]); ry0 = std::min(ry0, binMinY[b]); rz0 = std::min(rz0, binMinZ[b]);
                rx1 = std::max(rx1, binMaxX[b]); ry1 = std::max(ry1, binMaxY[b]); rz1 = std::max(rz1, binMaxZ[b]);
            }
            if (leftCount[b - 1] > 0 && acc > 0) {
                float sx = rx1 - rx0, sy = ry1 - ry0, sz = rz1 - rz0;
                float rArea = sx * sy + sy * sz + sz * sx;
                float cost = 0.5f + (leftCount[b - 1] * leftArea[b - 1] + acc * rArea) / parentArea;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestSplit = cMins[axis] + (float(b) / SAH_BINS) * extent;
                }
            }
        }
    }

    if (bestAxis == -1 && count <= LEAF_MAX_TRIS * 2) {
        nodes[nodeIdx].firstOrLeft = int32_t(start);
        nodes[nodeIdx].rightOrCount = int32_t(count);
        return nodeIdx;
    }
    if (bestAxis == -1) {
        bestAxis = (dxBox >= dyBox && dxBox >= dzBox) ? 0 : (dyBox >= dzBox ? 1 : 2);
        bestSplit = 0.5f * (cMins[bestAxis] + cMaxs[bestAxis]);
    }

    const auto& cen = *cenArrs[bestAxis];
    auto midIt = std::partition(triOrder.begin() + start, triOrder.begin() + end,
                                [&](uint32_t t) { return cen[t] < bestSplit; });
    uint32_t mid = uint32_t(midIt - triOrder.begin());
    if (mid == start || mid == end) mid = (start + end) >> 1;

    int32_t leftChild = buildRecursive(start, mid);
    int32_t rightChild = buildRecursive(mid, end);

    nodes[nodeIdx].firstOrLeft = leftChild;
    nodes[nodeIdx].rightOrCount = -rightChild;
    return nodeIdx;
}

void SceneBVH::build(const GeometryCache& cache, const std::vector<std::string>* updatedObjects) {
    triangleCount = cache.triangleCount;
    worldVertices = cache.worldVertices.data();

    const auto& objs = cache.objects;
    bool fullBuild = (blasList.size() != objs.size() || updatedObjects == nullptr);
    if (fullBuild) {
        blasList.resize(objs.size());
        tlasBounds.resize(objs.size());
    }

    std::unordered_set<std::string> updatedSet;
    if (updatedObjects) {
        updatedSet.insert(updatedObjects->begin(), updatedObjects->end());
    }

    for (size_t oi = 0; oi < objs.size(); ++oi) {
        const auto& obj = objs[oi];
        if (!fullBuild && updatedSet.find(obj.name) == updatedSet.end()) continue;

        blasList[oi].build(worldVertices, obj.startTri, obj.triCount);
        tlasBounds[oi] = {
            blasList[oi].minX, blasList[oi].minY, blasList[oi].minZ,
            blasList[oi].maxX, blasList[oi].maxY, blasList[oi].maxZ
        };
    }

    buildRuns += 1;
}

bool SceneBVH::isOccluded(float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          float maxDist, int32_t ignoreTriA, int32_t ignoreTriB) const {
    if (blasList.empty() || maxDist <= 1e-4f) return false;

    const float invX = dx != 0.0f ? 1.0f / dx : 1e30f;
    const float invY = dy != 0.0f ? 1.0f / dy : 1e30f;
    const float invZ = dz != 0.0f ? 1.0f / dz : 1e30f;
    const float tMin = 1e-4f;
    const float tMax = maxDist;

    int32_t stack[128];

    for (size_t oi = 0; oi < blasList.size(); ++oi) {
        const auto& tb = tlasBounds[oi];
        float oEnter = 0.0f;
        if (!intersectAABB(tb.minX, tb.minY, tb.minZ, tb.maxX, tb.maxY, tb.maxZ,
                           ox, oy, oz, invX, invY, invZ, tMin, tMax, oEnter)) {
            continue;
        }

        const auto& blas = blasList[oi];
        if (blas.nodes.empty()) continue;

        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const auto& node = blas.nodes[stack[--sp]];
            if (node.rightOrCount > 0) {
                uint32_t start = uint32_t(node.firstOrLeft);
                uint32_t end = start + uint32_t(node.rightOrCount);
                for (uint32_t i = start; i < end; ++i) {
                    int32_t tri = int32_t(blas.startTri + blas.triOrder[i]);
                    if (tri == ignoreTriA || tri == ignoreTriB) continue;

                    uint32_t b = uint32_t(tri) * 9;
                    float ax = worldVertices[b + 0], ay = worldVertices[b + 1], az = worldVertices[b + 2];
                    float e1x = worldVertices[b + 3] - ax, e1y = worldVertices[b + 4] - ay, e1z = worldVertices[b + 5] - az;
                    float e2x = worldVertices[b + 6] - ax, e2y = worldVertices[b + 7] - ay, e2z = worldVertices[b + 8] - az;

                    float hx = dy * e2z - dz * e2y;
                    float hy = dz * e2x - dx * e2z;
                    float hz = dx * e2y - dy * e2x;
                    float a = e1x * hx + e1y * hy + e1z * hz;
                    if (a > -RAY_EPS && a < RAY_EPS) continue;

                    float f = 1.0f / a;
                    float sx = ox - ax, sy = oy - ay, sz = oz - az;
                    float u = f * (sx * hx + sy * hy + sz * hz);
                    if (u < 0.0f || u > 1.0f) continue;

                    float qx = sy * e1z - sz * e1y;
                    float qy = sz * e1x - sx * e1z;
                    float qz = sx * e1y - sy * e1x;
                    float v = f * (dx * qx + dy * qy + dz * qz);
                    if (v < 0.0f || u + v > 1.0f) continue;

                    float t = f * (e2x * qx + e2y * qy + e2z * qz);
                    if (t > tMin && t < tMax) return true;
                }
            } else {
                int32_t left = node.firstOrLeft;
                int32_t right = -node.rightOrCount;
                const auto& nl = blas.nodes[left];
                const auto& nr = blas.nodes[right];
                float lEnter = 0.0f, rEnter = 0.0f;
                bool hl = intersectAABB(nl.minX, nl.minY, nl.minZ, nl.maxX, nl.maxY, nl.maxZ,
                                        ox, oy, oz, invX, invY, invZ, tMin, tMax, lEnter);
                bool hr = intersectAABB(nr.minX, nr.minY, nr.minZ, nr.maxX, nr.maxY, nr.maxZ,
                                        ox, oy, oz, invX, invY, invZ, tMin, tMax, rEnter);
                if (hl && hr) {
                    if (lEnter < rEnter) { stack[sp++] = right; stack[sp++] = left; }
                    else { stack[sp++] = left; stack[sp++] = right; }
                } else if (hl) {
                    stack[sp++] = left;
                } else if (hr) {
                    stack[sp++] = right;
                }
            }
        }
    }
    return false;
}

RayHit SceneBVH::raycastNearest(float ox, float oy, float oz,
                                float dx, float dy, float dz,
                                int32_t ignoreTriA) const {
    RayHit res;
    if (blasList.empty()) return res;

    const float invX = dx != 0.0f ? 1.0f / dx : 1e30f;
    const float invY = dy != 0.0f ? 1.0f / dy : 1e30f;
    const float invZ = dz != 0.0f ? 1.0f / dz : 1e30f;
    const float tMin = 1e-4f;
    float bestT = 1e30f;
    int32_t bestTri = -1;

    int32_t stack[128];

    for (size_t oi = 0; oi < blasList.size(); ++oi) {
        const auto& tb = tlasBounds[oi];
        float oEnter = 0.0f;
        if (!intersectAABB(tb.minX, tb.minY, tb.minZ, tb.maxX, tb.maxY, tb.maxZ,
                           ox, oy, oz, invX, invY, invZ, tMin, bestT, oEnter)) {
            continue;
        }

        const auto& blas = blasList[oi];
        if (blas.nodes.empty()) continue;

        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const auto& node = blas.nodes[stack[--sp]];
            if (node.rightOrCount > 0) {
                uint32_t start = uint32_t(node.firstOrLeft);
                uint32_t end = start + uint32_t(node.rightOrCount);
                for (uint32_t i = start; i < end; ++i) {
                    int32_t tri = int32_t(blas.startTri + blas.triOrder[i]);
                    if (tri == ignoreTriA) continue;

                    uint32_t b = uint32_t(tri) * 9;
                    float ax = worldVertices[b + 0], ay = worldVertices[b + 1], az = worldVertices[b + 2];
                    float e1x = worldVertices[b + 3] - ax, e1y = worldVertices[b + 4] - ay, e1z = worldVertices[b + 5] - az;
                    float e2x = worldVertices[b + 6] - ax, e2y = worldVertices[b + 7] - ay, e2z = worldVertices[b + 8] - az;

                    float hx = dy * e2z - dz * e2y;
                    float hy = dz * e2x - dx * e2z;
                    float hz = dx * e2y - dy * e2x;
                    float a = e1x * hx + e1y * hy + e1z * hz;
                    if (a > -RAY_EPS && a < RAY_EPS) continue;

                    float f = 1.0f / a;
                    float sx = ox - ax, sy = oy - ay, sz = oz - az;
                    float u = f * (sx * hx + sy * hy + sz * hz);
                    if (u < 0.0f || u > 1.0f) continue;

                    float qx = sy * e1z - sz * e1y;
                    float qy = sz * e1x - sx * e1z;
                    float qz = sx * e1y - sy * e1x;
                    float v = f * (dx * qx + dy * qy + dz * qz);
                    if (v < 0.0f || u + v > 1.0f) continue;

                    float t = f * (e2x * qx + e2y * qy + e2z * qz);
                    if (t > tMin && t < bestT) {
                        bestT = t;
                        bestTri = tri;
                    }
                }
            } else {
                int32_t left = node.firstOrLeft;
                int32_t right = -node.rightOrCount;
                const auto& nl = blas.nodes[left];
                const auto& nr = blas.nodes[right];
                float lEnter = 0.0f, rEnter = 0.0f;
                bool hl = intersectAABB(nl.minX, nl.minY, nl.minZ, nl.maxX, nl.maxY, nl.maxZ,
                                        ox, oy, oz, invX, invY, invZ, tMin, bestT, lEnter);
                bool hr = intersectAABB(nr.minX, nr.minY, nr.minZ, nr.maxX, nr.maxY, nr.maxZ,
                                        ox, oy, oz, invX, invY, invZ, tMin, bestT, rEnter);
                if (hl && hr) {
                    if (lEnter < rEnter) { stack[sp++] = right; stack[sp++] = left; }
                    else { stack[sp++] = left; stack[sp++] = right; }
                } else if (hl) {
                    stack[sp++] = left;
                } else if (hr) {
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

} // namespace gi
