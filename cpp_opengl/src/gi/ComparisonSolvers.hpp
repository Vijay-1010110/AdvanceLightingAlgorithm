#pragma once

#include "BounceTreeSolver.hpp"
#include <string>
#include <vector>

namespace gi {

enum class GIAlgorithm : int {
    PriorityBounceTree = 0,
    InstantRadiosityVPL = 1,
    UnprunedRadiosity = 2,
    MonteCarloPathTracer = 3
};

struct BenchmarkRow {
    std::string algorithmName;
    double solveTimeMs = 0.0;
    uint64_t raysCast = 0;
    uint64_t prunedRays = 0;
    uint64_t cyclesBlocked = 0;
    double rmseVsPT = 0.0;
    double psnrDb = 0.0;
    bool supportsOutRaysSpecular = false;
};

class ComparisonSolvers {
public:
    // Keller-style Instant Radiosity (VPL)
    static SolveStats solveVPL(BounceTreeSolver& target,
                               const GeometryCache& cache,
                               const SceneBVH& bvh,
                               const std::vector<PointLight>& lights,
                               int maxBounces,
                               int vplPaths = 96);

    // Unbiased Monte Carlo Path-Traced Reference across all N surfels
    static SolveStats solveMonteCarloPT(BounceTreeSolver& target,
                                        const GeometryCache& cache,
                                        const SceneBVH& bvh,
                                        const std::vector<PointLight>& lights,
                                        int maxBounces,
                                        int samplesPerSurfel = 24);

    // Compute RMSE and PSNR (dB) comparing a solver's integratedColor against MC-PT reference
    static void computeErrorMetrics(const BounceTreeSolver& candidate,
                                    const BounceTreeSolver& reference,
                                    double& outRmse,
                                    double& outPsnrDb);

    // Run full head-to-head comparison across all algorithms on current scene
    static std::vector<BenchmarkRow> runFullBenchmark(const GeometryCache& cache,
                                                      const SceneBVH& bvh,
                                                      const std::vector<PointLight>& lights,
                                                      const BounceTreeParams& params);
};

} // namespace gi
