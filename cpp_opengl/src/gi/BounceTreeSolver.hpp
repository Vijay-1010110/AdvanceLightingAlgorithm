#pragma once

#include <cstdint>
#include <unordered_set>
#include <vector>
#include <glm/glm.hpp>

namespace gi {

class GeometryCache;
class SceneBVH;

struct PointLight {
    bool enabled = true;
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f};
    float intensity = 20.0f;
};

struct OutRay {
    uint32_t sourceLevel = 0;
    glm::vec3 reflectDir{0.0f};
    glm::vec3 carriedRadiance{0.0f};
};

struct IncomingHit {
    uint32_t sourceLevel = 0;
    int32_t sourceID = -1;
    glm::vec3 inDir{0.0f};
    glm::vec3 originalRadiance{0.0f};
};

struct SurfaceLightNode {
    uint32_t surfaceID = 0;
    int32_t priorityLevel = 0;
    bool hasEmitted = false;
    glm::vec3 integratedColor{0.0f};
    float integratedIntensity = 0.0f;
    glm::vec3 levelColors[4]{};
    std::vector<IncomingHit> incomingHits;
    std::vector<OutRay> outRays;

    uint32_t lateIntegrations = 0;
    uint32_t prunedGate1 = 0;
    uint32_t prunedGate2 = 0;
    uint32_t prunedCycles = 0;

    bool passedGate2AtPinnedLevel = false;
    std::vector<int32_t> contribAncestors;
};

struct TreeBranch {
    glm::vec3 from{0.0f};
    glm::vec3 to{0.0f};
    int level = 1;
    float strength = 0.0f;
    bool isLate = false;
};

struct BounceTreeParams {
    int maxBounces = 3;
    float inputRejectionThreshold = 0.05f;
    float outgoingReachThreshold = 0.34f;
    // For >8k triangle high-poly meshes, cluster emitters per spatial voxel for interactive speed
    bool clusterHighPolyEmitters = true;
    int maxEmittersPerBounce = 380;
    bool disableGates = false; // Used for Unpruned Radiosity comparison
};

struct SolveStats {
    uint64_t raysCast = 0;
    uint64_t raysPrunedGate1 = 0;
    uint64_t raysPrunedGate2 = 0;
    uint64_t cyclesBlocked = 0;
    uint64_t lateIntegrations = 0;
    uint64_t totalAcceptedHits = 0;
    uint32_t pinnedPerLevel[5]{};
    uint32_t emittersPerLevel[5]{};
    uint32_t unlitCount = 0;
    double solveTimeMs = 0.0;
};

class BounceTreeSolver {
public:
    uint32_t triangleCount = 0;
    uint64_t stage1Runs = 0;
    std::vector<SurfaceLightNode> surfaceLightCache;
    std::vector<TreeBranch> treeBranches;
    SolveStats stats;

    explicit BounceTreeSolver(uint32_t triCount = 0);
    void resize(uint32_t triCount);
    void resetCache();

    SolveStats solve(const GeometryCache& cache,
                     const SceneBVH& bvh,
                     const std::vector<PointLight>& lights,
                     const BounceTreeParams& params);
};

} // namespace gi
