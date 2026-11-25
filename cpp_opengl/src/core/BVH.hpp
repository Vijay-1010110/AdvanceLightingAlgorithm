#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gi {

class GeometryCache;

struct RayHit {
    bool hit = false;
    float distance = 1e30f;
    int32_t triIndex = -1;
};

struct ObjectBLAS {
    uint32_t startTri = 0;
    uint32_t triCount = 0;
    float minX = 0, minY = 0, minZ = 0;
    float maxX = 0, maxY = 0, maxZ = 0;

    std::vector<uint32_t> triOrder;
    std::vector<float> triMinX, triMinY, triMinZ;
    std::vector<float> triMaxX, triMaxY, triMaxZ;
    std::vector<float> triCenX, triCenY, triCenZ;

    struct Node {
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        int32_t firstOrLeft = 0;
        int32_t rightOrCount = 0; // >0 => leaf tri count, <=0 => -rightChild
    };
    std::vector<Node> nodes;

    void build(const float* worldVertices, uint32_t start, uint32_t count);

private:
    int32_t buildRecursive(uint32_t start, uint32_t end);
};

class SceneBVH {
public:
    uint32_t triangleCount = 0;
    const float* worldVertices = nullptr;
    uint64_t buildRuns = 0;

    struct TLASBox {
        float minX, minY, minZ, maxX, maxY, maxZ;
    };
    std::vector<ObjectBLAS> blasList;
    std::vector<TLASBox> tlasBounds;

    void build(const GeometryCache& cache, const std::vector<std::string>* updatedObjects = nullptr);

    // Thread-safe read-only queries (use stack-local traversal arrays)
    bool isOccluded(float ox, float oy, float oz,
                    float dx, float dy, float dz,
                    float maxDist, int32_t ignoreTriA = -1, int32_t ignoreTriB = -1) const;

    RayHit raycastNearest(float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          int32_t ignoreTriA = -1) const;
};

} // namespace gi
