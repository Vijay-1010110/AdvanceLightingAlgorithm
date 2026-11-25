#include "ComparisonSolvers.hpp"
#include "../core/BVH.hpp"
#include "../core/GeometryCache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>

namespace gi {

namespace {
constexpr float PI_F = 3.14159265359f;
constexpr float FALLOFF_POINT = 0.55f;

inline float lum(const glm::vec3& c) {
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

glm::vec3 cosineHemisphere(const glm::vec3& N, float u1, float u2) {
    float r = std::sqrt(u1);
    float theta = 2.0f * PI_F * u2;
    float x = r * std::cos(theta);
    float y = r * std::sin(theta);
    float z = std::sqrt(std::max(0.0f, 1.0f - u1));

    glm::vec3 up = std::abs(N.z) < 0.999f ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0);
    glm::vec3 T = glm::normalize(glm::cross(up, N));
    glm::vec3 B = glm::cross(N, T);
    return glm::normalize(T * x + B * y + N * z);
}

glm::vec3 sampleUniformSphere(float u1, float u2) {
    float z = 1.0f - 2.0f * u1;
    float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    float phi = 2.0f * PI_F * u2;
    return {r * std::cos(phi), z, r * std::sin(phi)};
}
} // namespace

SolveStats ComparisonSolvers::solveVPL(BounceTreeSolver& target,
                                       const GeometryCache& cache,
                                       const SceneBVH& bvh,
                                       const std::vector<PointLight>& lights,
                                       int maxBounces,
                                       int vplPaths) {
    auto t0 = std::chrono::high_resolution_clock::now();
    target.resize(cache.triangleCount);
    const uint32_t N = cache.triangleCount;

    struct VPL {
        glm::vec3 pos{0.0f};
        glm::vec3 normal{0.0f};
        glm::vec3 power{0.0f};
        int bounce = 1;
        int32_t triID = -1;
    };

    std::vector<VPL> vpls;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    uint64_t raysCast = 0;

    // 1. Trace light paths from point lights to generate VPLs
    int activeLights = 0;
    for (const auto& l : lights) if (l.enabled && l.intensity > 0.0f) activeLights++;
    if (activeLights > 0) {
        int pathsPerLight = std::max(8, vplPaths / activeLights);
        for (const auto& l : lights) {
            if (!l.enabled || l.intensity <= 0.0f) continue;
            glm::vec3 flux = (l.color * l.intensity * 4.0f) / float(pathsPerLight);
            for (int p = 0; p < pathsPerLight; ++p) {
                glm::vec3 origin = l.position;
                glm::vec3 dir = sampleUniformSphere(dist01(rng), dist01(rng));
                glm::vec3 throughput = flux;
                int32_t ignoreTri = -1;

                for (int b = 1; b <= maxBounces; ++b) {
                    raysCast++;
                    RayHit hit = bvh.raycastNearest(origin.x, origin.y, origin.z, dir.x, dir.y, dir.z, ignoreTri);
                    if (!hit.hit) break;

                    uint32_t tid = uint32_t(hit.triIndex);
                    const float* v = &cache.worldVertices[tid * 9];
                    glm::vec3 hitPos = origin + dir * hit.distance;
                    glm::vec3 nrm(cache.worldNormal[tid * 3], cache.worldNormal[tid * 3 + 1], cache.worldNormal[tid * 3 + 2]);
                    if (glm::dot(nrm, -dir) <= 0.0f) break;

                    const Material& mat = cache.materials[cache.materialID[tid]];
                    throughput *= mat.albedo;
                    if (b >= 2) {
                        vpls.push_back({hitPos + nrm * 1e-3f, nrm, throughput, b, int32_t(tid)});
                    }
                    if (b < maxBounces) {
                        origin = hitPos + nrm * 1e-3f;
                        dir = cosineHemisphere(nrm, dist01(rng), dist01(rng));
                        ignoreTri = int32_t(tid);
                    }
                    (void)v;
                }
            }
        }
    }

    // 2. Shade all N surfels from Direct Lights + VPLs (multi-threaded)
    const uint32_t numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<uint32_t> nextTri{0};
    std::atomic<uint64_t> shadeRays{0};
    const uint32_t chunk = std::max(64u, N / (numThreads * 4u));

    auto worker = [&]() {
        while (true) {
            uint32_t start = nextTri.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= N) break;
            uint32_t end = std::min(start + chunk, N);
            for (uint32_t i = start; i < end; ++i) {
                uint32_t c3 = i * 3;
                glm::vec3 sx(cache.worldCentroid[c3], cache.worldCentroid[c3 + 1], cache.worldCentroid[c3 + 2]);
                glm::vec3 nx(cache.worldNormal[c3], cache.worldNormal[c3 + 1], cache.worldNormal[c3 + 2]);
                glm::vec3 ox = sx + nx * 1e-3f;
                const Material& mat = cache.materials[cache.materialID[i]];
                float diff = 1.0f - mat.metallic;
                auto& node = target.surfaceLightCache[i];

                // Direct lights
                for (const auto& l : lights) {
                    if (!l.enabled || l.intensity <= 0.0f) continue;
                    glm::vec3 d = l.position - sx;
                    float distSq = glm::dot(d, d);
                    float dist = std::sqrt(distSq);
                    glm::vec3 L = d / std::max(dist, 1e-5f);
                    float cosR = glm::dot(nx, L);
                    if (cosR <= 1e-4f) continue;

                    glm::vec3 sd = l.position - ox;
                    float sDist = glm::length(sd);
                    shadeRays.fetch_add(1, std::memory_order_relaxed);
                    if (bvh.isOccluded(ox.x, ox.y, ox.z, sd.x / sDist, sd.y / sDist, sd.z / sDist, sDist - 5e-4f, int32_t(i), -1)) {
                        continue;
                    }
                    glm::vec3 contrib = ((l.color * l.intensity) / (distSq + FALLOFF_POINT) * cosR / PI_F) * mat.albedo * diff;
                    node.levelColors[0] += contrib;
                    node.integratedColor += contrib;
                    if (node.priorityLevel == 0) node.priorityLevel = 1;
                    if (node.outRays.size() < 24) {
                        glm::vec3 rDir = glm::reflect(-L, nx);
                        node.outRays.push_back({1, rDir, ((l.color * l.intensity) / (distSq + FALLOFF_POINT) * cosR / PI_F) * mat.albedo * 1.6f});
                    }
                }

                // VPL indirect bounces (with classic r^2 singularity clamping)
                for (const auto& vpl : vpls) {
                    if (vpl.triID == int32_t(i)) continue;
                    glm::vec3 d = vpl.pos - sx;
                    float distSq = glm::dot(d, d);
                    float dist = std::sqrt(distSq);
                    glm::vec3 L = d / std::max(dist, 1e-5f);
                    float cosR = glm::dot(nx, L);
                    float cosE = glm::dot(vpl.normal, -L);
                    if (cosR <= 1e-4f || cosE <= 1e-4f) continue;

                    glm::vec3 sd = vpl.pos - ox;
                    float sDist = glm::length(sd);
                    shadeRays.fetch_add(1, std::memory_order_relaxed);
                    if (bvh.isOccluded(ox.x, ox.y, ox.z, sd.x / sDist, sd.y / sDist, sd.z / sDist, sDist - 2e-3f, int32_t(i), vpl.triID)) {
                        continue;
                    }
                    float g = (cosR * cosE) / std::max(distSq + 0.35f, 0.35f);
                    glm::vec3 contrib = vpl.power * g * mat.albedo * diff / PI_F;
                    int slot = std::min(3, vpl.bounce - 1);
                    node.levelColors[slot] += contrib;
                    node.integratedColor += contrib;
                    if (node.priorityLevel == 0) node.priorityLevel = vpl.bounce;
                }

                node.integratedIntensity = lum(node.integratedColor);
            }
        }
    };

    std::vector<std::thread> pool;
    for (uint32_t t = 0; t < numThreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    SolveStats st;
    st.raysCast = raysCast + shadeRays.load();
    for (uint32_t i = 0; i < N; ++i) {
        int p = target.surfaceLightCache[i].priorityLevel;
        if (p >= 1 && p <= 4) st.pinnedPerLevel[p]++;
        else st.unlitCount++;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    st.solveTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    target.stats = st;
    target.stage1Runs++;
    return st;
}

SolveStats ComparisonSolvers::solveMonteCarloPT(BounceTreeSolver& target,
                                                const GeometryCache& cache,
                                                const SceneBVH& bvh,
                                                const std::vector<PointLight>& lights,
                                                int maxBounces,
                                                int samplesPerSurfel) {
    auto t0 = std::chrono::high_resolution_clock::now();
    target.resize(cache.triangleCount);
    const uint32_t N = cache.triangleCount;

    const uint32_t numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<uint32_t> nextTri{0};
    std::atomic<uint64_t> totalRays{0};
    const uint32_t chunk = std::max(32u, N / (numThreads * 4u));

    auto worker = [&](uint32_t tid) {
        std::mt19937 rng(1337u + tid * 7919u);
        std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

        while (true) {
            uint32_t start = nextTri.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= N) break;
            uint32_t end = std::min(start + chunk, N);

            for (uint32_t i = start; i < end; ++i) {
                uint32_t c3 = i * 3;
                glm::vec3 sx(cache.worldCentroid[c3], cache.worldCentroid[c3 + 1], cache.worldCentroid[c3 + 2]);
                glm::vec3 nx(cache.worldNormal[c3], cache.worldNormal[c3 + 1], cache.worldNormal[c3 + 2]);
                glm::vec3 ox = sx + nx * 1e-3f;
                const Material& mat = cache.materials[cache.materialID[i]];
                float diff = 1.0f - mat.metallic;
                auto& node = target.surfaceLightCache[i];

                // Direct lights (Level 1)
                for (const auto& l : lights) {
                    if (!l.enabled || l.intensity <= 0.0f) continue;
                    glm::vec3 d = l.position - sx;
                    float distSq = glm::dot(d, d);
                    float dist = std::sqrt(distSq);
                    glm::vec3 L = d / std::max(dist, 1e-5f);
                    float cosR = glm::dot(nx, L);
                    if (cosR <= 1e-4f) continue;
                    glm::vec3 sd = l.position - ox;
                    float sDist = glm::length(sd);
                    totalRays.fetch_add(1, std::memory_order_relaxed);
                    if (!bvh.isOccluded(ox.x, ox.y, ox.z, sd.x / sDist, sd.y / sDist, sd.z / sDist, sDist - 5e-4f, int32_t(i), -1)) {
                        glm::vec3 contrib = ((l.color * l.intensity) / (distSq + FALLOFF_POINT) * cosR / PI_F) * mat.albedo * diff;
                        node.levelColors[0] += contrib;
                        node.integratedColor += contrib;
                        if (node.priorityLevel == 0) node.priorityLevel = 1;
                    }
                }

                // Indirect Monte Carlo path tracing (Levels 2 .. maxBounces)
                if (maxBounces >= 2) {
                    glm::vec3 indirectAccum[4]{};
                    for (int s = 0; s < samplesPerSurfel; ++s) {
                        glm::vec3 rayOrig = ox;
                        glm::vec3 rayDir = cosineHemisphere(nx, dist01(rng), dist01(rng));
                        glm::vec3 throughput = mat.albedo * diff;
                        int32_t ignoreTri = int32_t(i);

                        for (int b = 2; b <= maxBounces; ++b) {
                            totalRays.fetch_add(1, std::memory_order_relaxed);
                            RayHit hit = bvh.raycastNearest(rayOrig.x, rayOrig.y, rayOrig.z, rayDir.x, rayDir.y, rayDir.z, ignoreTri);
                            if (!hit.hit) break;

                            uint32_t hid = uint32_t(hit.triIndex);
                            glm::vec3 hPos = rayOrig + rayDir * hit.distance;
                            glm::vec3 hN(cache.worldNormal[hid * 3], cache.worldNormal[hid * 3 + 1], cache.worldNormal[hid * 3 + 2]);
                            if (glm::dot(hN, -rayDir) <= 0.0f) break;

                            const Material& hMat = cache.materials[cache.materialID[hid]];
                            glm::vec3 hOx = hPos + hN * 1e-3f;

                            // Next-event estimation to point lights
                            for (const auto& l : lights) {
                                if (!l.enabled || l.intensity <= 0.0f) continue;
                                glm::vec3 ld = l.position - hPos;
                                float lDistSq = glm::dot(ld, ld);
                                float lDist = std::sqrt(lDistSq);
                                glm::vec3 lDir = ld / std::max(lDist, 1e-5f);
                                float hCos = glm::dot(hN, lDir);
                                if (hCos <= 1e-4f) continue;
                                glm::vec3 lsd = l.position - hOx;
                                float lsDist = glm::length(lsd);
                                totalRays.fetch_add(1, std::memory_order_relaxed);
                                if (!bvh.isOccluded(hOx.x, hOx.y, hOx.z, lsd.x / lsDist, lsd.y / lsDist, lsd.z / lsDist, lsDist - 5e-4f, int32_t(hid), -1)) {
                                    glm::vec3 directAtHit = ((l.color * l.intensity) / (lDistSq + FALLOFF_POINT) * hCos / PI_F) * hMat.albedo * (1.0f - hMat.metallic);
                                    indirectAccum[std::min(3, b - 1)] += throughput * directAtHit;
                                }
                            }

                            throughput *= hMat.albedo * (1.0f - hMat.metallic);
                            rayOrig = hOx;
                            rayDir = cosineHemisphere(hN, dist01(rng), dist01(rng));
                            ignoreTri = int32_t(hid);
                        }
                    }

                    float invS = 1.0f / float(samplesPerSurfel);
                    for (int b = 2; b <= maxBounces; ++b) {
                        glm::vec3 c = indirectAccum[std::min(3, b - 1)] * invS;
                        node.levelColors[std::min(3, b - 1)] += c;
                        node.integratedColor += c;
                        if (node.priorityLevel == 0 && lum(c) > 1e-5f) node.priorityLevel = b;
                    }
                }
                node.integratedIntensity = lum(node.integratedColor);
            }
        }
    };

    std::vector<std::thread> pool;
    for (uint32_t t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    SolveStats st;
    st.raysCast = totalRays.load();
    for (uint32_t i = 0; i < N; ++i) {
        int p = target.surfaceLightCache[i].priorityLevel;
        if (p >= 1 && p <= 4) st.pinnedPerLevel[p]++;
        else st.unlitCount++;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    st.solveTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    target.stats = st;
    target.stage1Runs++;
    return st;
}

void ComparisonSolvers::computeErrorMetrics(const BounceTreeSolver& candidate,
                                            const BounceTreeSolver& reference,
                                            double& outRmse,
                                            double& outPsnrDb) {
    uint32_t N = std::min(candidate.triangleCount, reference.triangleCount);
    if (N == 0) {
        outRmse = 0.0;
        outPsnrDb = 99.0;
        return;
    }

    double mseSum = 0.0;
    double maxRef = 1.0;
    for (uint32_t i = 0; i < N; ++i) {
        glm::vec3 a = glm::clamp(candidate.surfaceLightCache[i].integratedColor, 0.0f, 4.0f);
        glm::vec3 b = glm::clamp(reference.surfaceLightCache[i].integratedColor, 0.0f, 4.0f);
        glm::vec3 d = a - b;
        mseSum += double(d.r * d.r + d.g * d.g + d.b * d.b) / 3.0;
    }
    double mse = mseSum / double(N);
    outRmse = std::sqrt(mse);
    outPsnrDb = mse > 1e-12 ? 10.0 * std::log10((maxRef * maxRef) / mse) : 99.0;
}

std::vector<BenchmarkRow> ComparisonSolvers::runFullBenchmark(const GeometryCache& cache,
                                                              const SceneBVH& bvh,
                                                              const std::vector<PointLight>& lights,
                                                              const BounceTreeParams& params) {
    std::vector<BenchmarkRow> rows;

    // 1. Monte Carlo Path Tracer Reference (Ground Truth)
    BounceTreeSolver refSolver(cache.triangleCount);
    SolveStats refSt = solveMonteCarloPT(refSolver, cache, bvh, lights, params.maxBounces, 24);

    // 2. Priority-Pinned Bounce Tree (Ours)
    BounceTreeSolver btSolver(cache.triangleCount);
    SolveStats btSt = btSolver.solve(cache, bvh, lights, params);
    double btRmse = 0.0, btPsnr = 0.0;
    computeErrorMetrics(btSolver, refSolver, btRmse, btPsnr);
    rows.push_back({
        "Priority-Pinned Bounce Tree (Ours)",
        btSt.solveTimeMs,
        btSt.raysCast,
        btSt.raysPrunedGate1 + btSt.raysPrunedGate2,
        btSt.cyclesBlocked,
        btRmse,
        btPsnr,
        true
    });

    // 3. Instant Radiosity (VPL)
    BounceTreeSolver vplSolver(cache.triangleCount);
    SolveStats vplSt = solveVPL(vplSolver, cache, bvh, lights, params.maxBounces, 96);
    double vplRmse = 0.0, vplPsnr = 0.0;
    computeErrorMetrics(vplSolver, refSolver, vplRmse, vplPsnr);
    rows.push_back({
        "Instant Radiosity (96 VPL Paths)",
        vplSt.solveTimeMs,
        vplSt.raysCast,
        0,
        0,
        vplRmse,
        vplPsnr,
        false
    });

    // 4. Unpruned Radiosity (Only on <= 12k tris so it doesn't stall ultra-high-poly runs)
    if (cache.triangleCount <= 12000) {
        BounceTreeParams unprunedParams = params;
        unprunedParams.disableGates = true;
        unprunedParams.maxEmittersPerBounce = 400;
        BounceTreeSolver unpSolver(cache.triangleCount);
        SolveStats unpSt = unpSolver.solve(cache, bvh, lights, unprunedParams);
        double unpRmse = 0.0, unpPsnr = 0.0;
        computeErrorMetrics(unpSolver, refSolver, unpRmse, unpPsnr);
        rows.push_back({
            "Unpruned Radiosity (No Gate 1/2)",
            unpSt.solveTimeMs,
            unpSt.raysCast,
            0,
            unpSt.cyclesBlocked,
            unpRmse,
            unpPsnr,
            true
        });
    }

    // 5. Reference entry
    rows.push_back({
        "Monte Carlo Path Tracer (24 spp Ref)",
        refSt.solveTimeMs,
        refSt.raysCast,
        0,
        0,
        0.0,
        99.0,
        false
    });

    return rows;
}

} // namespace gi
