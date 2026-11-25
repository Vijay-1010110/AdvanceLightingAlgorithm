#include "core/GeometryCache.hpp"
#include "core/BVH.hpp"
#include "gi/BounceTreeSolver.hpp"
#include "gi/ComparisonSolvers.hpp"
#include "render/GLRenderer.hpp"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace gi;

static int runHeadlessBenchmark(ScenePreset preset, const std::string& objPath) {
    GeometryCache cache;
    cache.loadPreset(preset, objPath);
    cache.updateDirtyObjects();
    SceneBVH bvh;
    bvh.build(cache);

    std::vector<PointLight> lights = {
        {true, {-0.85f, 3.35f, 0.55f}, {1.0f, 0.86f, 0.66f}, 22.0f},
        {true, {0.45f, 2.75f, 0.85f}, {0.62f, 0.80f, 1.0f}, 11.0f},
    };
    BounceTreeParams params;
    params.maxBounces = 3;
    params.inputRejectionThreshold = 0.05f;
    params.outgoingReachThreshold = 0.34f;

    std::cout << "=== C++ OpenGL GI Algorithm Benchmark ===\n";
    std::cout << "Scene Triangles: " << cache.triangleCount << "\n";
    std::cout << "BVH Objects:     " << cache.objects.size() << "\n\n";

    auto rows = ComparisonSolvers::runFullBenchmark(cache, bvh, lights, params);
    std::cout << std::left << std::setw(38) << "Algorithm"
              << std::right << std::setw(12) << "Time (ms)"
              << std::setw(14) << "Rays Cast"
              << std::setw(12) << "Pruned"
              << std::setw(10) << "Cycles"
              << std::setw(10) << "RMSE"
              << std::setw(10) << "PSNR(dB)"
              << std::setw(10) << "Specular" << "\n";
    std::cout << std::string(116, '-') << "\n";
    for (const auto& r : rows) {
        std::cout << std::left << std::setw(38) << r.algorithmName
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << r.solveTimeMs
                  << std::setw(14) << r.raysCast
                  << std::setw(12) << r.prunedRays
                  << std::setw(10) << r.cyclesBlocked
                  << std::setprecision(4) << std::setw(10) << r.rmseVsPT
                  << std::setprecision(2) << std::setw(10) << r.psnrDb
                  << std::setw(10) << (r.supportsOutRaysSpecular ? "GGX" : "Diffuse") << "\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    bool cliBenchmark = false;
    ScenePreset cliPreset = ScenePreset::HighPolySculpture;
    std::string cliObjPath;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--benchmark") == 0) cliBenchmark = true;
        else if (std::strcmp(argv[i], "--ultra") == 0) cliPreset = ScenePreset::UltraHighPoly;
        else if (std::strcmp(argv[i], "--standard") == 0) cliPreset = ScenePreset::StandardCornell;
        else if (std::strcmp(argv[i], "--obj") == 0 && i + 1 < argc) {
            cliPreset = ScenePreset::CustomOBJ;
            cliObjPath = argv[++i];
        }
    }

    if (cliBenchmark) {
        return runHeadlessBenchmark(cliPreset, cliObjPath);
    }

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    GLFWwindow* window = glfwCreateWindow(1440, 900, "Priority-Pinned Bounce-Tree GI · OpenGL 4.5 C++", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create OpenGL 4.5 window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD\n";
        return -1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 450");

    GeometryCache cache;
    SceneBVH bvh;
    BounceTreeSolver solver;
    GLRenderer renderer;
    renderer.init();

    std::vector<PointLight> lights = {
        {true, {-0.85f, 3.35f, 0.55f}, {1.0f, 0.86f, 0.66f}, 22.0f},
        {true, {0.45f, 2.75f, 0.85f}, {0.62f, 0.80f, 1.0f}, 11.0f},
    };
    BounceTreeParams params;
    GIAlgorithm activeAlgo = GIAlgorithm::PriorityBounceTree;
    int selectedPresetIdx = int(ScenePreset::HighPolySculpture);
    char objPathBuf[256] = "";
    float boxX = 0.0f, boxZ = 0.25f;
    std::vector<BenchmarkRow> benchmarkRows;
    bool lightingDirty = true;

    auto runSolve = [&]() {
        auto s0 = cache.updateDirtyObjects();
        if (s0.ran) {
            bvh.build(cache, &s0.updatedObjects);
            lightingDirty = true;
        }
        if (lightingDirty) {
            if (activeAlgo == GIAlgorithm::PriorityBounceTree) {
                params.disableGates = false;
                solver.solve(cache, bvh, lights, params);
            } else if (activeAlgo == GIAlgorithm::InstantRadiosityVPL) {
                ComparisonSolvers::solveVPL(solver, cache, bvh, lights, params.maxBounces, 96);
            } else if (activeAlgo == GIAlgorithm::UnprunedRadiosity) {
                BounceTreeParams p = params;
                p.disableGates = true;
                solver.solve(cache, bvh, lights, p);
            } else {
                ComparisonSolvers::solveMonteCarloPT(solver, cache, bvh, lights, params.maxBounces, 16);
            }
            renderer.syncFromCache(cache, solver);
            lightingDirty = false;
        }
    };

    runSolve();

    bool draggingCam = false;
    double lastMouseX = 0.0, lastMouseY = 0.0;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGuiIO& io = ImGui::GetIO();
        if (!io.WantCaptureMouse) {
            if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
                double mx, my;
                glfwGetCursorPos(window, &mx, &my);
                if (!draggingCam) {
                    draggingCam = true;
                    lastMouseX = mx; lastMouseY = my;
                } else {
                    renderer.camYaw -= float(mx - lastMouseX) * 0.006f;
                    renderer.camPitch = std::clamp(renderer.camPitch + float(my - lastMouseY) * 0.006f, -1.2f, 1.2f);
                    lastMouseX = mx; lastMouseY = my;
                }
            } else {
                draggingCam = false;
            }
            if (io.MouseWheel != 0.0f) {
                renderer.camDist = std::clamp(renderer.camDist - io.MouseWheel * 0.4f, 1.8f, 12.0f);
            }
        }

        runSolve();

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        renderer.render(fbW, fbH, lights);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({390, 860}, ImGuiCond_FirstUseEver);
        ImGui::Begin("Priority-Pinned Bounce-Tree C++ / OpenGL 4.5");

        ImGui::Text("Surfels / Triangles: %u  |  FPS: %.1f", cache.triangleCount, io.Framerate);
        ImGui::Text("Stage 0 Runs: %llu  |  Stage 1 Runs: %llu (%.2f ms)",
                    (unsigned long long)cache.stage0Runs,
                    (unsigned long long)solver.stage1Runs,
                    solver.stats.solveTimeMs);
        ImGui::Text("Rays Cast: %llu  |  Gate1: %llu  |  Gate2: %llu",
                    (unsigned long long)solver.stats.raysCast,
                    (unsigned long long)solver.stats.raysPrunedGate1,
                    (unsigned long long)solver.stats.raysPrunedGate2);
        ImGui::Text("Cycles Blocked: %llu  |  Late Merges: %llu",
                    (unsigned long long)solver.stats.cyclesBlocked,
                    (unsigned long long)solver.stats.lateIntegrations);
        ImGui::Separator();

        const char* presetNames[] = {
            "Standard Cornell (~1.8k tris)",
            "High-Poly Sculpture (~30k tris)",
            "Ultra High-Poly (~75k tris)",
            "Custom .obj File"
        };
        if (ImGui::Combo("Scene Preset", &selectedPresetIdx, presetNames, 4)) {
            cache.loadPreset(ScenePreset(selectedPresetIdx), objPathBuf);
            bvh.blasList.clear();
            lightingDirty = true;
            benchmarkRows.clear();
        }
        if (selectedPresetIdx == int(ScenePreset::CustomOBJ)) {
            ImGui::InputText(".obj Path", objPathBuf, sizeof(objPathBuf));
            if (ImGui::Button("Load OBJ")) {
                cache.loadPreset(ScenePreset::CustomOBJ, objPathBuf);
                bvh.blasList.clear();
                lightingDirty = true;
                benchmarkRows.clear();
            }
        }

        const char* algoNames[] = {
            "Priority-Pinned Bounce Tree (Ours)",
            "Instant Radiosity (96 VPL Paths)",
            "Unpruned Radiosity (No Gate 1/2)",
            "Monte Carlo Path Tracer (16 spp)"
        };
        int algoIdx = int(activeAlgo);
        if (ImGui::Combo("GI Algorithm", &algoIdx, algoNames, 4)) {
            activeAlgo = GIAlgorithm(algoIdx);
            lightingDirty = true;
        }

        const char* viewNames[] = {
            "1. Final Combined (GI + GGX PBR)",
            "2. Priority Level Color Map",
            "3. Multi-Hit Merge Map",
            "4. Gate 1 & Cycle Heatmap",
            "5. 3D Priority Tree Branches"
        };
        ImGui::Combo("View Mode", &renderer.viewMode, viewNames, 5);
        ImGui::SliderInt("Render Up To Priority", &renderer.renderMaxLevel, 1, 4);
        ImGui::Checkbox("PBR Texture & Normal Maps", &renderer.usePBRTextures);
        ImGui::Checkbox("Surfel Wireframe", &renderer.showWireframe);
        ImGui::Separator();

        if (ImGui::SliderInt("Max Bounces", &params.maxBounces, 1, 4)) lightingDirty = true;
        if (ImGui::SliderFloat("Gate 1 (Input Rejection)", &params.inputRejectionThreshold, 0.0f, 0.30f, "%.3f")) lightingDirty = true;
        if (ImGui::SliderFloat("Gate 2 (Outgoing Reach)", &params.outgoingReachThreshold, 0.05f, 0.70f, "%.3f")) lightingDirty = true;
        if (ImGui::Checkbox("High-Poly Emitter Clustering", &params.clusterHighPolyEmitters)) lightingDirty = true;

        bool boxMoved = false;
        boxMoved |= ImGui::SliderFloat("Box X", &boxX, -1.0f, 1.0f);
        boxMoved |= ImGui::SliderFloat("Box Z", &boxZ, -0.6f, 1.15f);
        if (boxMoved) {
            cache.setObjectPositionXZ("Movable Matte Box", boxX, boxZ);
            lightingDirty = true;
        }

        if (ImGui::CollapsingHeader("Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::SliderFloat3("Light 1 Pos", &lights[0].position.x, -1.75f, 3.85f)) lightingDirty = true;
            if (ImGui::SliderFloat("Light 1 Int", &lights[0].intensity, 0.0f, 45.0f)) lightingDirty = true;
            if (ImGui::SliderFloat3("Light 2 Pos", &lights[1].position.x, -1.75f, 3.85f)) lightingDirty = true;
            if (ImGui::SliderFloat("Light 2 Int", &lights[1].intensity, 0.0f, 45.0f)) lightingDirty = true;
        }

        ImGui::Separator();
        if (ImGui::Button("Run Head-to-Head Algorithm Benchmark")) {
            benchmarkRows = ComparisonSolvers::runFullBenchmark(cache, bvh, lights, params);
        }
        if (!benchmarkRows.empty() && ImGui::BeginTable("BenchTable", 5, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("Algorithm");
            ImGui::TableSetupColumn("Time(ms)");
            ImGui::TableSetupColumn("Rays");
            ImGui::TableSetupColumn("RMSE");
            ImGui::TableSetupColumn("PSNR");
            ImGui::TableHeadersRow();
            for (const auto& r : benchmarkRows) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(r.algorithmName.c_str());
                ImGui::TableNextColumn(); ImGui::Text("%.1f", r.solveTimeMs);
                ImGui::TableNextColumn(); ImGui::Text("%llu", (unsigned long long)r.raysCast);
                ImGui::TableNextColumn(); ImGui::Text("%.4f", r.rmseVsPT);
                ImGui::TableNextColumn(); ImGui::Text("%.1f dB", r.psnrDb);
            }
            ImGui::EndTable();
        }

        ImGui::End();
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
