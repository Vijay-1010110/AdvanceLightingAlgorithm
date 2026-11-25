#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <glm/glm.hpp>

namespace gi {

struct Material {
    uint32_t id = 0;
    std::string name;
    glm::vec3 albedo{0.8f};
    float roughness = 0.85f;
    float metallic = 0.0f;
    uint32_t texLayer = 0;
};

struct SceneObject {
    uint32_t id = 0;
    std::string name;
    uint32_t materialId = 0;
    uint32_t startTri = 0;
    uint32_t triCount = 0;

    std::vector<float> localPositions; // 9 * triCount
    std::vector<float> localNormals;   // 9 * triCount
    std::vector<float> localUVs;       // 6 * triCount

    glm::vec3 position{0.0f};
    float rotationY = 0.0f;
    float scale = 1.0f;
    bool movable = false;
    bool isDirty = true;
};

enum class ScenePreset : int {
    StandardCornell = 0,
    HighPolySculpture = 1,
    UltraHighPoly = 2,
    CustomOBJ = 3
};

class GeometryCache {
public:
    std::vector<Material> materials;
    std::vector<SceneObject> objects;

    // Stage 0 flat typed arrays
    uint32_t triangleCount = 0;
    uint64_t stage0Runs = 0;
    std::vector<std::string> lastUpdatedObjects;

    std::vector<float> worldCentroid;      // 3 * N
    std::vector<float> worldNormal;        // 3 * N
    std::vector<float> surfaceArea;        // N
    std::vector<uint32_t> materialID;      // N
    std::vector<uint32_t> objectID;        // N
    std::vector<float> worldVertices;      // 9 * N
    std::vector<float> worldVertexNormals; // 9 * N
    std::vector<float> worldUVs;           // 6 * N

    GeometryCache();

    void loadPreset(ScenePreset preset, const std::string& customObjPath = "");
    bool setObjectPositionXZ(const std::string& name, float x, float z);
    bool hasDirtyObjects() const;

    struct Stage0Result {
        bool ran = false;
        std::vector<std::string> updatedObjects;
    };
    Stage0Result updateDirtyObjects();

    SceneObject* getObject(const std::string& name);

private:
    void initMaterials();
    void finalizeBuffers();
    void transformObjectSlice(const SceneObject& obj);
};

} // namespace gi
