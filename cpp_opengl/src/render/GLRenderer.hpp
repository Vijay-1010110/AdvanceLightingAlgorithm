#pragma once

#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

namespace gi {

class GeometryCache;
class BounceTreeSolver;
struct PointLight;

class GLRenderer {
public:
    int viewMode = 0;       // 0..4
    int renderMaxLevel = 4; // 1..4
    bool showWireframe = false;
    bool usePBRTextures = true;
    int selectedTriID = -1;

    // Orbit camera state
    float camYaw = 0.0f;
    float camPitch = 0.05f;
    float camDist = 6.2f;
    glm::vec3 camTarget{0.0f, 1.9f, -0.15f};

    GLRenderer();
    ~GLRenderer();

    bool init();
    void syncFromCache(const GeometryCache& cache, const BounceTreeSolver& solver);
    void render(int fbWidth, int fbHeight, const std::vector<PointLight>& lights);
    glm::vec3 getCameraPos() const;

private:
    uint32_t surfelProg = 0;
    uint32_t branchProg = 0;
    uint32_t lightProg = 0;

    uint32_t surfelVAO = 0, surfelVBO = 0;
    uint32_t branchVAO = 0, branchVBO = 0;
    uint32_t sphereVAO = 0, sphereVBO = 0;
    uint32_t sphereVertCount = 0;

    uint32_t surfaceSSBO = 0;
    uint32_t outRaysSSBO = 0;

    uint32_t texAlbedoArr = 0;
    uint32_t texNormalArr = 0;
    uint32_t texRoughnessArr = 0;
    uint32_t texMetalAOArr = 0;

    uint32_t surfelVertCount = 0;
    uint32_t branchVertCount = 0;

    struct DrawGroup {
        int start = 0;
        int count = 0;
    };
    DrawGroup priorityGroups[5]{};

    void createShaders();
    void createProceduralTextures();
    void createLightSphere();
};

} // namespace gi
