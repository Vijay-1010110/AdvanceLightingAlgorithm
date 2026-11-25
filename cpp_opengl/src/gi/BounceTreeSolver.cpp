#include "BounceTreeSolver.hpp"
#include "../core/BVH.hpp"
#include "../core/GeometryCache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <unordered_map>

namespace gi {

namespace {
constexpr float FALLOFF_POINT = 0.55f;
constexpr float FALLOFF_GATE2 = 0.50f;
constexpr float PI_F = 3.14159265359f;

inline float luminance(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

struct Emitter {
    int32_t surfaceID = -1;
    glm::vec3 pos{0.0f};
    glm::vec3 normal{0.0f};
    float area = 0.0f;
    glm::vec3 radiance{0.0f};
    std::vector<int32_t> ancestors;
};

} // namespace

BounceTreeSolver::BounceTreeSolver(uint32_t triCount) {
    resize(triCount);
}

void BounceTreeSolver::resize(uint32_t triCount) {
    triangleCount = triCount;
    surfaceLightCache.resize(triCount);
    for (uint32_t i = 0; i < triCount; ++i) {
        surfaceLightCache[i].surfaceID = i;
    }
    resetCache();
}

void BounceTreeSolver::resetCache() {
    for (uint32_t i = 0; i < triangleCount; ++i) {
        auto& n = surfaceLightCache[i];
        n.priorityLevel = 0;
        n.hasEmitted = false;
        n.integratedColor = {0.0f, 0.0f, 0.0f};
        n.integratedIntensity = 0.0f;
        for (int l = 0; l < 4; ++l) n.levelColors[l] = {0.0f, 0.0f, 0.0f};
        n.incomingHits.clear();
        n.outRays.clear();
        n.lateIntegrations = 0;
        n.prunedGate1 = 0;
        n.prunedGate2 = 0;
        n.prunedCycles = 0;
        n.passedGate2AtPinnedLevel = false;
        n.contribAncestors.clear();
    }
    treeBranches.clear();
    stats = SolveStats{};
    stats.unlitCount = triangleCount;
}

SolveStats BounceTreeSolver::solve(const GeometryCache& cache,
                                   const SceneBVH& bvh,
                                   const std::vector<PointLight>& lights,
                                   const BounceTreeParams& params) {
    auto t0 = std::chrono::high_resolution_clock::now();
    if (triangleCount != cache.triangleCount) {
        resize(cache.triangleCount);
    } else {
        resetCache();
    }

    const uint32_t N = triangleCount;
    const float* centroids = cache.worldCentroid.data();
    const float* normals = cache.worldNormal.data();
    const float* areas = cache.surfaceArea.data();
    const uint32_t* matIDs = cache.materialID.data();
    const auto& materials = cache.materials;

    const int maxBounces = std::clamp(params.maxBounces, 1, 4);
    const float inputThresh = params.disableGates ? 0.0f : params.inputRejectionThreshold;
    const float reachThresh = params.disableGates ? 0.0f : params.outgoingReachThreshold;

    std::vector<Emitter> currentEmitters;
    for (const auto& l : lights) {
        if (!l.enabled || l.intensity <= 0.0f) continue;
        Emitter e;
        e.surfaceID = -1;
        e.pos = l.position;
        e.radiance = l.color * l.intensity;
        currentEmitters.push_back(std::move(e));
    }

    const uint32_t numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    for (int level = 1; level <= maxBounces; ++level) {
        if (currentEmitters.empty()) break;
        stats.emittersPerLevel[level] = uint32_t(currentEmitters.size());

        std::atomic<uint64_t> levelRaysCast{0};
        std::atomic<uint64_t> levelGate1{0};
        std::atomic<uint64_t> levelGate2{0};
        std::atomic<uint64_t> levelCycles{0};
        std::atomic<uint64_t> levelLate{0};
        std::atomic<uint64_t> levelAccepted{0};
        std::atomic<uint32_t> levelPinned{0};

        std::vector<std::vector<TreeBranch>> threadBranches(numThreads);
        std::atomic<uint32_t> nextSurface{0};
        const uint32_t chunkSize = std::max(64u, N / (numThreads * 4u));

        auto worker = [&](uint32_t tid) {
            auto& localBranches = threadBranches[tid];
            while (true) {
                uint32_t start = nextSurface.fetch_add(chunkSize, std::memory_order_relaxed);
                if (start >= N) break;
                uint32_t end = std::min(start + chunkSize, N);

                for (uint32_t surfaceID = start; surfaceID < end; ++surfaceID) {
                    const uint32_t c3 = surfaceID * 3;
                    const float sx = centroids[c3 + 0];
                    const float sy = centroids[c3 + 1];
                    const float sz = centroids[c3 + 2];
                    const float nx = normals[c3 + 0];
                    const float ny = normals[c3 + 1];
                    const float nz = normals[c3 + 2];
                    const Material& mat = materials[matIDs[surfaceID]];
                    const float diffuseFactor = 1.0f - mat.metallic;
                    SurfaceLightNode& node = surfaceLightCache[surfaceID];

                    const float ox = sx + nx * 1e-3f;
                    const float oy = sy + ny * 1e-3f;
                    const float oz = sz + nz * 1e-3f;

                    for (size_t ei = 0; ei < currentEmitters.size(); ++ei) {
                        const Emitter& em = currentEmitters[ei];
                        const int32_t eID = em.surfaceID;
                        const bool isSurface = eID >= 0;

                        const float dx = em.pos.x - sx;
                        const float dy = em.pos.y - sy;
                        const float dz = em.pos.z - sz;
                        const float distSq = dx * dx + dy * dy + dz * dz;
                        if (distSq < 1e-8f) continue;

                        const float dist = std::sqrt(distSq);
                        const float invDist = 1.0f / dist;
                        const float lx = dx * invDist;
                        const float ly = dy * invDist;
                        const float lz = dz * invDist;

                        // 1. Facing Filter
                        const float cosRecv = nx * lx + ny * ly + nz * lz;
                        if (cosRecv <= 1e-4f) continue;

                        float cosEmit = 1.0f;
                        if (isSurface) {
                            cosEmit = -(em.normal.x * lx + em.normal.y * ly + em.normal.z * lz);
                            if (cosEmit <= 1e-4f) continue;
                        }

                        // 2. Visibility / Shadow Check
                        const float sdx = em.pos.x - ox;
                        const float sdy = em.pos.y - oy;
                        const float sdz = em.pos.z - oz;
                        const float sDist = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
                        const float sInv = sDist > 1e-8f ? 1.0f / sDist : 1.0f;
                        const float rayMax = isSurface ? sDist - 2e-3f : sDist - 5e-4f;

                        levelRaysCast.fetch_add(1, std::memory_order_relaxed);
                        if (sDist > 1e-4f &&
                            bvh.isOccluded(ox, oy, oz, sdx * sInv, sdy * sInv, sdz * sInv, rayMax, int32_t(surfaceID), eID)) {
                            continue;
                        }

                        // 3. Cycle / Loop Guard (Mandatory)
                        if (isSurface) {
                            bool isCycle = (int32_t(surfaceID) == eID);
                            if (!isCycle) {
                                for (int32_t anc : em.ancestors) {
                                    if (anc == int32_t(surfaceID)) {
                                        isCycle = true;
                                        break;
                                    }
                                }
                            }
                            if (isCycle) {
                                levelCycles.fetch_add(1, std::memory_order_relaxed);
                                node.prunedCycles++;
                                continue;
                            }
                        }

                        // Radiance & intensity
                        glm::vec3 inRad(0.0f);
                        glm::vec3 reflRad(0.0f);
                        glm::vec3 specCarry(0.0f);

                        if (!isSurface) {
                            float atten = 1.0f / (distSq + FALLOFF_POINT);
                            glm::vec3 eff = (em.radiance * atten * cosRecv) / PI_F;
                            inRad = eff;
                            reflRad = eff * mat.albedo;
                            specCarry = eff * mat.albedo * 1.6f;
                        } else {
                            float formFactor = (em.area * cosEmit * cosRecv) / (PI_F * distSq + em.area + 0.12f);
                            inRad = em.radiance * formFactor;
                            float rayAtten = (cosEmit * cosRecv * 1.8f) / (1.0f + 0.06f * distSq);
                            reflRad = em.radiance * rayAtten * mat.albedo;
                            specCarry = reflRad * 0.12f;
                        }

                        glm::vec3 contrib = inRad * mat.albedo * diffuseFactor;
                        float inIntensity = std::max(
                            luminance(contrib.r, contrib.g, contrib.b),
                            luminance(inRad.r * mat.albedo.r, inRad.g * mat.albedo.g, inRad.b * mat.albedo.b) * 0.25f
                        );

                        // 4. Gate 1 — Dynamic Input Rejection Test
                        if (!params.disableGates) {
                            float curE = node.integratedIntensity;
                            float sat1 = curE / (curE + 0.25f);
                            float dynamicGate1 = inputThresh * (0.04f + 1.8f * sat1);
                            float ratio = inIntensity / (curE + 0.001f);
                            if (ratio < dynamicGate1) {
                                levelGate1.fetch_add(1, std::memory_order_relaxed);
                                node.prunedGate1++;
                                continue;
                            }
                        }

                        // 5. Priority Pinning & Multi-Branch Integration
                        bool isLate = false;
                        if (node.priorityLevel == 0) {
                            node.priorityLevel = level;
                            levelPinned.fetch_add(1, std::memory_order_relaxed);
                        } else if (node.priorityLevel < level) {
                            levelLate.fetch_add(1, std::memory_order_relaxed);
                            node.lateIntegrations++;
                            isLate = true;
                        }

                        if (node.priorityLevel == level && isSurface) {
                            for (int32_t anc : em.ancestors) {
                                if (std::find(node.contribAncestors.begin(), node.contribAncestors.end(), anc) == node.contribAncestors.end()) {
                                    node.contribAncestors.push_back(anc);
                                }
                            }
                        }

                        if (node.incomingHits.size() < 64) {
                            node.incomingHits.push_back({uint32_t(level), eID, {lx, ly, lz}, reflRad});
                        }

                        node.integratedColor += contrib;
                        node.integratedIntensity = luminance(node.integratedColor.r, node.integratedColor.g, node.integratedColor.b);
                        int lvlSlot = std::min(3, level - 1);
                        node.levelColors[lvlSlot] += contrib;
                        levelAccepted.fetch_add(1, std::memory_order_relaxed);

                        if (localBranches.size() < 320) {
                            localBranches.push_back({em.pos, {sx, sy, sz}, level, inIntensity, isLate});
                        }

                        // 6. Gate 2 — Dynamic Outgoing Reach Test
                        float twoCos = 2.0f * cosRecv;
                        glm::vec3 rDir = glm::normalize(glm::vec3(twoCos * nx - lx, twoCos * ny - ly, twoCos * nz - lz));
                        levelRaysCast.fetch_add(1, std::memory_order_relaxed);
                        RayHit hit = bvh.raycastNearest(ox, oy, oz, rDir.x, rDir.y, rDir.z, int32_t(surfaceID));
                        float dNearest = hit.hit ? hit.distance : 1e30f;

                        float origReflInt = luminance(reflRad.r, reflRad.g, reflRad.b);
                        float reachMetric = hit.hit ? (origReflInt / (dNearest * dNearest + FALLOFF_GATE2)) : 0.0f;

                        float postE = node.integratedIntensity;
                        float sat2 = postE / (postE + 0.25f);
                        float dynamicGate2 = reachThresh * (0.20f + 1.35f * sat2);

                        if (params.disableGates || reachMetric >= dynamicGate2) {
                            if (node.outRays.size() < 24) {
                                node.outRays.push_back({uint32_t(level), rDir, specCarry});
                            }
                            if (node.priorityLevel == level) {
                                node.passedGate2AtPinnedLevel = true;
                            }
                        } else {
                            levelGate2.fetch_add(1, std::memory_order_relaxed);
                            node.prunedGate2++;
                        }
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(numThreads);
        for (uint32_t t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();

        stats.raysCast += levelRaysCast.load();
        stats.raysPrunedGate1 += levelGate1.load();
        stats.raysPrunedGate2 += levelGate2.load();
        stats.cyclesBlocked += levelCycles.load();
        stats.lateIntegrations += levelLate.load();
        stats.totalAcceptedHits += levelAccepted.load();
        stats.pinnedPerLevel[level] = levelPinned.load();
        stats.unlitCount -= levelPinned.load();

        std::vector<TreeBranch> mergedBranches;
        for (auto& tb : threadBranches) {
            mergedBranches.insert(mergedBranches.end(), tb.begin(), tb.end());
        }
        if (mergedBranches.size() > 350) {
            std::sort(mergedBranches.begin(), mergedBranches.end(),
                      [](const TreeBranch& a, const TreeBranch& b) { return a.strength > b.strength; });
            mergedBranches.resize(350);
        }
        treeBranches.insert(treeBranches.end(), mergedBranches.begin(), mergedBranches.end());

        // 7. Level Sync Barrier -> 8. Non-Looping Next-Bounce Emission
        if (level < maxBounces) {
            std::vector<Emitter> nextEmitters;
            for (uint32_t surfaceID = 0; surfaceID < N; ++surfaceID) {
                auto& node = surfaceLightCache[surfaceID];
                if (node.priorityLevel == level && node.passedGate2AtPinnedLevel && !node.hasEmitted) {
                    node.hasEmitted = true;
                    const Material& mat = materials[matIDs[surfaceID]];
                    glm::vec3 carried = node.integratedColor * mat.albedo;
                    float maxC = std::max({carried.r, carried.g, carried.b});
                    if (maxC >= 0.95f) {
                        carried *= (0.949f / maxC);
                    }
                    if (luminance(carried.r, carried.g, carried.b) > 1e-5f) {
                        Emitter child;
                        child.surfaceID = int32_t(surfaceID);
                        uint32_t c3 = surfaceID * 3;
                        child.pos = {centroids[c3], centroids[c3 + 1], centroids[c3 + 2]};
                        child.normal = {normals[c3], normals[c3 + 1], normals[c3 + 2]};
                        child.area = areas[surfaceID];
                        child.radiance = carried;
                        child.ancestors = node.contribAncestors;
                        child.ancestors.push_back(int32_t(surfaceID));
                        nextEmitters.push_back(std::move(child));
                    }
                }
            }

            // Spatial macro-surfel emitter clustering for high-poly meshes (> 600 emitters)
            if (params.clusterHighPolyEmitters && int(nextEmitters.size()) > params.maxEmittersPerBounce) {
                struct Cluster {
                    Emitter rep;
                    float totalArea = 0.0f;
                    glm::vec3 weightedRad{0.0f};
                    float bestScore = -1.0f;
                };
                std::unordered_map<uint64_t, Cluster> voxelMap;
                const float cellSize = 0.32f;
                for (const auto& em : nextEmitters) {
                    int gx = int(std::floor((em.pos.x + 4.0f) / cellSize));
                    int gy = int(std::floor((em.pos.y + 4.0f) / cellSize));
                    int gz = int(std::floor((em.pos.z + 4.0f) / cellSize));
                    int qnx = int(std::round((em.normal.x + 1.0f) * 2.0f));
                    int qny = int(std::round((em.normal.y + 1.0f) * 2.0f));
                    int qnz = int(std::round((em.normal.z + 1.0f) * 2.0f));
                    uint64_t key = (uint64_t(gx & 0xFF) << 0) | (uint64_t(gy & 0xFF) << 8) |
                                   (uint64_t(gz & 0xFF) << 16) | (uint64_t(qnx & 7) << 24) |
                                   (uint64_t(qny & 7) << 27) | (uint64_t(qnz & 7) << 30);

                    auto& cl = voxelMap[key];
                    float score = luminance(em.radiance.r, em.radiance.g, em.radiance.b) * em.area;
                    if (score > cl.bestScore) {
                        cl.bestScore = score;
                        cl.rep = em;
                    }
                    cl.totalArea += em.area;
                    cl.weightedRad += em.radiance * em.area;
                }
                std::vector<Emitter> clustered;
                clustered.reserve(voxelMap.size());
                for (auto& kv : voxelMap) {
                    auto& cl = kv.second;
                    cl.rep.radiance = cl.weightedRad / std::max(cl.totalArea, 1e-5f);
                    cl.rep.area = cl.totalArea;
                    clustered.push_back(std::move(cl.rep));
                }
                if (int(clustered.size()) > params.maxEmittersPerBounce) {
                    std::sort(clustered.begin(), clustered.end(), [](const Emitter& a, const Emitter& b) {
                        return luminance(a.radiance.r, a.radiance.g, a.radiance.b) * a.area >
                               luminance(b.radiance.r, b.radiance.g, b.radiance.b) * b.area;
                    });
                    clustered.resize(params.maxEmittersPerBounce);
                }
                nextEmitters = std::move(clustered);
            }

            currentEmitters = std::move(nextEmitters);
        }
    }

    stage1Runs += 1;
    auto t1 = std::chrono::high_resolution_clock::now();
    stats.solveTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return stats;
}

} // namespace gi
