#include "GLRenderer.hpp"
#include "../core/GeometryCache.hpp"
#include "../gi/BounceTreeSolver.hpp"

#include <glad/glad.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <unordered_map>

namespace gi {

namespace {

struct alignas(16) SurfaceGPUData {
    glm::vec4 meta;      // priorityLevel, hasEmitted, incomingCount, outRayCount
    glm::vec4 lvl1;      // rgb, lateIntegrations
    glm::vec4 lvl2;      // rgb, prunedGate1
    glm::vec4 lvl3;      // rgb, prunedGate2
    glm::vec4 lvl4;      // rgb, prunedCycles
    glm::vec4 matInfo;   // albedo.rgb, roughness
    glm::vec4 extraInfo; // metallic, integratedIntensity, objectID, texLayer
};

struct alignas(16) OutRayGPU {
    glm::vec4 dirAndLevel; // reflectDir.xyz, sourceLevel
    glm::vec4 radAndPad;   // carriedRadiance.rgb, 1.0
};

struct SurfelVertex {
    float px, py, pz;
    float nx, ny, nz;
    float fnx, fny, fnz;
    float bx, by, bz;
    float u, v;
    float triID;
    float l1r, l1g, l1b;
    float l2r, l2g, l2b;
    float l3r, l3g, l3b;
    float l4r, l4g, l4b;
};

constexpr int MAX_OUT_RAYS = 24;

uint32_t compileShader(GLenum type, const char* src) {
    uint32_t s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    int ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::cerr << "Shader compile error:\n" << log << std::endl;
    }
    return s;
}

uint32_t linkProgram(const char* vsSrc, const char* fsSrc) {
    uint32_t vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    uint32_t fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    uint32_t p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    int ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::cerr << "Program link error:\n" << log << std::endl;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

const char* SURFEL_VS = R"GLSL(
#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aSmoothNorm;
layout(location = 2) in vec3 aFaceNorm;
layout(location = 3) in vec3 aBary;
layout(location = 4) in vec2 aUV;
layout(location = 5) in float aTriID;
layout(location = 6) in vec3 aVertLvl1;
layout(location = 7) in vec3 aVertLvl2;
layout(location = 8) in vec3 aVertLvl3;
layout(location = 9) in vec3 aVertLvl4;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vSmoothNormal;
out vec3 vFaceNormal;
out vec3 vBary;
out vec2 vUV;
out vec3 vVertLvl1;
out vec3 vVertLvl2;
out vec3 vVertLvl3;
out vec3 vVertLvl4;
flat out int vTriID;

void main() {
    vWorldPos = aPos;
    vSmoothNormal = normalize(aSmoothNorm);
    vFaceNormal = normalize(aFaceNorm);
    vBary = aBary;
    vUV = aUV;
    vVertLvl1 = aVertLvl1;
    vVertLvl2 = aVertLvl2;
    vVertLvl3 = aVertLvl3;
    vVertLvl4 = aVertLvl4;
    vTriID = int(aTriID + 0.5);
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
)GLSL";

const char* SURFEL_FS = R"GLSL(
#version 450 core

struct SurfaceGPUData {
    vec4 meta;
    vec4 lvl1;
    vec4 lvl2;
    vec4 lvl3;
    vec4 lvl4;
    vec4 matInfo;
    vec4 extraInfo;
};

struct OutRayGPU {
    vec4 dirAndLevel;
    vec4 radAndPad;
};

layout(std430, binding = 0) readonly buffer SurfaceBuffer {
    SurfaceGPUData surfaces[];
};

layout(std430, binding = 1) readonly buffer OutRayBuffer {
    OutRayGPU outRays[];
};

uniform sampler2DArray uAlbedoMaps;
uniform sampler2DArray uNormalMaps;
uniform sampler2DArray uRoughnessMaps;
uniform sampler2DArray uMetallicAOMaps;

uniform vec3 uCameraPos;
uniform int uViewMode;
uniform float uRenderMaxLevel;
uniform int uSelectedTriID;
uniform bool uShowWireframe;
uniform bool uUsePBRTextures;
uniform float uExposure;

in vec3 vWorldPos;
in vec3 vSmoothNormal;
in vec3 vFaceNormal;
in vec3 vBary;
in vec2 vUV;
in vec3 vVertLvl1;
in vec3 vVertLvl2;
in vec3 vVertLvl3;
in vec3 vVertLvl4;
flat in int vTriID;

out vec4 fragColor;

const int MAX_RAYS = 24;
const float PI = 3.14159265359;

vec3 acesFilmic(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
    vec3 cl = max(c, vec3(0.0));
    vec3 lo = cl * 12.92;
    vec3 hi = 1.055 * pow(cl, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), cl));
}

vec3 srgbToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

float edgeFactor(vec3 bary, float widthPx) {
    vec3 d = fwidth(bary);
    vec3 a3 = smoothstep(vec3(0.0), d * widthPx, bary);
    return min(min(a3.x, a3.y), a3.z);
}

vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv, vec3 mapN) {
    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    return normalize(TBN * mapN);
}

float distributionGGX(float NdotH, float r) {
    float a = r * r;
    float a2 = a * a;
    float d = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

float geometrySchlickGGX(float NdotV, float r) {
    float k = ((r + 1.0) * (r + 1.0)) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometrySmith(float NdotV, float NdotL, float r) {
    return geometrySchlickGGX(NdotV, r) * geometrySchlickGGX(NdotL, r);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float r) {
    return F0 + (max(vec3(1.0 - r), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    SurfaceGPUData sd = surfaces[vTriID];
    float priorityLevel = sd.meta.x;
    float incomingCount = sd.meta.z;
    int rayCount = min(int(sd.meta.w + 0.5), MAX_RAYS);

    float lateIntegrations = sd.lvl1.w;
    float prunedGate1 = sd.lvl2.w;
    float prunedCycles = sd.lvl4.w;

    vec3 albedo = sd.matInfo.rgb;
    float roughness = sd.matInfo.a;
    float metallic = sd.extraInfo.x;
    float texLayer = sd.extraInfo.w;

    vec3 N = normalize(vSmoothNormal);
    vec3 Nf = normalize(vFaceNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);

    vec3 texAlbedo = albedo;
    float texRoughness = roughness;
    float texMetallic = metallic;
    float texAO = 1.0;
    vec3 Nmapped = N;

    if (uUsePBRTextures) {
        vec3 uvw = vec3(vUV, texLayer);
        texAlbedo = srgbToLinear(texture(uAlbedoMaps, uvw).rgb);
        vec3 mapN = texture(uNormalMaps, uvw).xyz * 2.0 - 1.0;
        texRoughness = texture(uRoughnessMaps, uvw).r;
        vec3 mao = texture(uMetallicAOMaps, uvw).rgb;
        texMetallic = mao.r;
        texAO = mao.g;
        Nmapped = perturbNormal(N, vWorldPos, vUV, mapN);
    }

    bool isVisibleAtStep = (priorityLevel >= 0.5) && (priorityLevel <= uRenderMaxLevel + 0.1);
    float wire = 1.0 - edgeFactor(vBary, 1.05);
    vec3 outColor = vec3(0.0);

    if (uViewMode == 0) {
        vec3 diffuseGI = vec3(0.0);
        vec3 specular = vec3(0.0);
        if (uRenderMaxLevel >= 0.9) diffuseGI += vVertLvl1;
        if (uRenderMaxLevel >= 1.9) diffuseGI += vVertLvl2;
        if (uRenderMaxLevel >= 2.9) diffuseGI += vVertLvl3;
        if (uRenderMaxLevel >= 3.9) diffuseGI += vVertLvl4;

        if (isVisibleAtStep || dot(diffuseGI, vec3(1.0)) > 0.001) {
            float NdotV = max(dot(Nmapped, V), 0.001);
            vec3 F0 = mix(vec3(0.04), texAlbedo, texMetallic);
            float r = clamp(texRoughness, 0.06, 1.0);

            float diffWeightSum = 0.0;
            float diffMappedSum = 0.0;
            float diffFlatSum = 0.0;

            int baseRay = vTriID * MAX_RAYS;
            for (int k = 0; k < MAX_RAYS; ++k) {
                if (k >= rayCount) break;
                OutRayGPU ray = outRays[baseRay + k];
                float srcLvl = ray.dirAndLevel.w;
                if (srcLvl < 0.5 || srcLvl > uRenderMaxLevel + 0.1) continue;

                vec3 Rface = normalize(ray.dirAndLevel.xyz);
                vec3 L = normalize(reflect(-Rface, Nf));
                float NdotLFlat = max(dot(N, L), 0.0);
                float NdotL = max(dot(Nmapped, L), 0.0);
                float rw = dot(ray.radAndPad.rgb, vec3(0.333));
                diffWeightSum += rw;
                diffMappedSum += rw * NdotL;
                diffFlatSum += rw * NdotLFlat;

                if (NdotL > 0.0) {
                    vec3 H = normalize(V + L);
                    float NdotH = max(dot(Nmapped, H), 0.0);
                    float VdotH = max(dot(V, H), 0.0);
                    float NDF = distributionGGX(NdotH, r);
                    float G = geometrySmith(NdotV, NdotL, r);
                    vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
                    vec3 specBRDF = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
                    specular += specBRDF * ray.radAndPad.rgb * NdotL * mix(0.85, 1.45, texMetallic);
                }
            }

            if (uUsePBRTextures) {
                vec3 detailRatio = texAlbedo / max(albedo, vec3(0.05));
                vec3 fallbackL = normalize(N * 0.85 + vec3(-0.28, 0.22, 0.32));
                float fallbackRatio = max(dot(Nmapped, fallbackL), 0.1) / max(dot(N, fallbackL), 0.25);
                float rayRatio = diffFlatSum > 0.02 ? (diffMappedSum / diffFlatSum) : fallbackRatio;
                float reliefRatio = mix(fallbackRatio, rayRatio, smoothstep(0.0, 0.12, diffWeightSum));
                float microRelief = clamp(mix(1.0, reliefRatio, 0.82), 0.45, 1.48);
                diffuseGI = diffuseGI * detailRatio * texAO * microRelief;
            }

            diffuseGI += texAlbedo * (1.0 - texMetallic) * texAO * 0.008;

            vec3 Rview = reflect(-V, Nmapped);
            vec3 roomEnv = mix(vec3(0.28, 0.27, 0.25), vec3(0.58, 0.55, 0.50), clamp(Rview.y * 0.5 + 0.5, 0.0, 1.0));
            roomEnv = mix(roomEnv, vec3(0.65, 0.12, 0.10), clamp(-Rview.x, 0.0, 1.0) * 0.55);
            roomEnv = mix(roomEnv, vec3(0.12, 0.60, 0.18), clamp(Rview.x, 0.0, 1.0) * 0.55);
            vec3 Fenv = fresnelSchlickRoughness(NdotV, F0, r);
            float envBounceScale = (uRenderMaxLevel >= 1.9 ? 1.0 : 0.45) * (0.25 + 0.75 * texAO);
            specular += Fenv * roomEnv * envBounceScale * mix(0.65, 1.0, texMetallic);
        } else {
            diffuseGI = vec3(0.004);
        }

        outColor = linearToSRGB(acesFilmic((diffuseGI + specular) * uExposure));
        if (uShowWireframe) {
            outColor = mix(outColor, vec3(0.45, 0.65, 0.9), wire * 0.35);
        }
    } else if (uViewMode == 1) {
        vec3 levelCol = vec3(0.145, 0.16, 0.195);
        if (isVisibleAtStep) {
            if (priorityLevel < 1.5) levelCol = vec3(0.96, 0.77, 0.26);
            else if (priorityLevel < 2.5) levelCol = vec3(0.13, 0.83, 0.93);
            else if (priorityLevel < 3.5) levelCol = vec3(0.91, 0.27, 0.79);
            else levelCol = vec3(0.65, 0.55, 0.98);
        }
        float shade = 0.76 + 0.24 * max(dot(Nf, normalize(vec3(0.3, 0.8, 0.5))), 0.0);
        outColor = mix(levelCol * shade, vec3(0.05, 0.06, 0.08), wire * 0.45);
    } else if (uViewMode == 2) {
        vec3 mergeCol = vec3(0.09, 0.10, 0.13);
        if (isVisibleAtStep) {
            if (lateIntegrations > 0.5) {
                float t = clamp(log2(1.0 + lateIntegrations) / 4.0, 0.0, 1.0);
                mergeCol = mix(vec3(0.98, 0.58, 0.14), vec3(0.98, 0.20, 0.36), t);
            } else if (incomingCount > 1.5) {
                float t = clamp((incomingCount - 2.0) / 8.0, 0.0, 1.0);
                mergeCol = mix(vec3(0.12, 0.68, 0.95), vec3(0.16, 0.88, 0.58), t);
            } else {
                mergeCol = vec3(0.21, 0.28, 0.39);
            }
        }
        float shade = 0.78 + 0.22 * max(dot(Nf, normalize(vec3(0.25, 0.85, 0.45))), 0.0);
        outColor = mix(mergeCol * shade, vec3(0.04, 0.05, 0.07), wire * 0.45);
    } else if (uViewMode == 3) {
        float g1Norm = clamp(log2(1.0 + prunedGate1) / 8.5, 0.0, 1.0);
        float cycNorm = clamp(log2(1.0 + prunedCycles) / 4.2, 0.0, 1.0);
        vec3 g1Col = mix(vec3(0.07, 0.09, 0.14),
                         mix(vec3(0.96, 0.76, 0.12), vec3(0.94, 0.23, 0.18), clamp((g1Norm - 0.35) / 0.65, 0.0, 1.0)),
                         g1Norm);
        vec3 heatCol = clamp(g1Col + vec3(0.78, 0.35, 0.98) * cycNorm * 0.85, 0.0, 1.0);
        float shade = 0.82 + 0.18 * max(dot(Nf, normalize(vec3(0.25, 0.85, 0.45))), 0.0);
        outColor = mix(heatCol * shade, vec3(0.04, 0.05, 0.07), wire * 0.40);
    } else {
        float shade = 0.22 + 0.22 * max(dot(Nf, normalize(vec3(0.3, 0.8, 0.5))), 0.0);
        outColor = mix(albedo * shade * 0.42, vec3(0.22, 0.30, 0.44), wire * 0.5);
    }

    if (vTriID == uSelectedTriID) {
        outColor = mix(outColor, vec3(1.0), 0.35 + wire * 0.65);
    }
    fragColor = vec4(outColor, 1.0);
}
)GLSL";

const char* BRANCH_VS = R"GLSL(
#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aCol;
layout(location = 2) in float aLevel;

uniform mat4 uViewProj;
uniform float uRenderMaxLevel;

out vec3 vCol;
out float vVis;

void main() {
    vCol = aCol;
    vVis = (aLevel <= uRenderMaxLevel + 0.1) ? 1.0 : 0.0;
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
)GLSL";

const char* BRANCH_FS = R"GLSL(
#version 450 core
in vec3 vCol;
in float vVis;
out vec4 fragColor;
void main() {
    if (vVis < 0.5) discard;
    fragColor = vec4(vCol, 0.82);
}
)GLSL";

const char* LIGHT_VS = R"GLSL(
#version 450 core
layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)GLSL";

const char* LIGHT_FS = R"GLSL(
#version 450 core
uniform vec3 uColor;
out vec4 fragColor;
void main() {
    fragColor = vec4(uColor, 1.0);
}
)GLSL";

// Procedural 256x256x12 PBR texture generator (fast C++ native startup)
float hash2(int x, int y, int seed) {
    uint32_t n = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + uint32_t(seed) * 1442695041u;
    n = (n ^ (n >> 13));
    n *= 1274126177u;
    return float(n ^ (n >> 16)) / 4294967295.0f;
}

float valueNoise(float x, float y, int period, int seed) {
    int xi = int(std::floor(x));
    int yi = int(std::floor(y));
    float xf = x - xi, yf = y - yi;
    float u = xf * xf * (3.0f - 2.0f * xf);
    float v = yf * yf * (3.0f - 2.0f * yf);
    int x0 = ((xi % period) + period) % period;
    int y0 = ((yi % period) + period) % period;
    int x1 = (x0 + 1) % period;
    int y1 = (y0 + 1) % period;
    float a = hash2(x0, y0, seed), b = hash2(x1, y0, seed);
    float c = hash2(x0, y1, seed), d = hash2(x1, y1, seed);
    return (a * (1.0f - u) + b * u) * (1.0f - v) + (c * (1.0f - u) + d * u) * v;
}

float fbm(float u, float v, int baseFreq, int octaves, int seed) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    int freq = baseFreq;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * valueNoise(u * freq, v * freq, freq, seed + o * 17);
        norm += amp;
        amp *= 0.5f;
        freq *= 2;
    }
    return sum / norm;
}

inline uint8_t toByte(float x) {
    return uint8_t(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f);
}

} // namespace

GLRenderer::GLRenderer() = default;

GLRenderer::~GLRenderer() {
    if (surfelVAO) glDeleteVertexArrays(1, &surfelVAO);
    if (surfelVBO) glDeleteBuffers(1, &surfelVBO);
    if (branchVAO) glDeleteVertexArrays(1, &branchVAO);
    if (branchVBO) glDeleteBuffers(1, &branchVBO);
    if (sphereVAO) glDeleteVertexArrays(1, &sphereVAO);
    if (sphereVBO) glDeleteBuffers(1, &sphereVBO);
    if (surfaceSSBO) glDeleteBuffers(1, &surfaceSSBO);
    if (outRaysSSBO) glDeleteBuffers(1, &outRaysSSBO);
    if (texAlbedoArr) glDeleteTextures(1, &texAlbedoArr);
    if (texNormalArr) glDeleteTextures(1, &texNormalArr);
    if (texRoughnessArr) glDeleteTextures(1, &texRoughnessArr);
    if (texMetalAOArr) glDeleteTextures(1, &texMetalAOArr);
    if (surfelProg) glDeleteProgram(surfelProg);
    if (branchProg) glDeleteProgram(branchProg);
    if (lightProg) glDeleteProgram(lightProg);
}

bool GLRenderer::init() {
    createShaders();
    createProceduralTextures();
    createLightSphere();

    glGenVertexArrays(1, &surfelVAO);
    glGenBuffers(1, &surfelVBO);
    glBindVertexArray(surfelVAO);
    glBindBuffer(GL_ARRAY_BUFFER, surfelVBO);

    const GLsizei stride = sizeof(SurfelVertex);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, px));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, nx));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, fnx));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, bx));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 2, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, u));
    glEnableVertexAttribArray(5);
    glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, triID));
    glEnableVertexAttribArray(6);
    glVertexAttribPointer(6, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, l1r));
    glEnableVertexAttribArray(7);
    glVertexAttribPointer(7, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, l2r));
    glEnableVertexAttribArray(8);
    glVertexAttribPointer(8, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, l3r));
    glEnableVertexAttribArray(9);
    glVertexAttribPointer(9, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(SurfelVertex, l4r));

    glGenVertexArrays(1, &branchVAO);
    glGenBuffers(1, &branchVBO);
    glBindVertexArray(branchVAO);
    glBindBuffer(GL_ARRAY_BUFFER, branchVBO);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)(6 * sizeof(float)));

    glBindVertexArray(0);
    glGenBuffers(1, &surfaceSSBO);
    glGenBuffers(1, &outRaysSSBO);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    return true;
}

void GLRenderer::createShaders() {
    surfelProg = linkProgram(SURFEL_VS, SURFEL_FS);
    branchProg = linkProgram(BRANCH_VS, BRANCH_FS);
    lightProg = linkProgram(LIGHT_VS, LIGHT_FS);
}

void GLRenderer::createLightSphere() {
    std::vector<float> verts;
    const int lon = 14, lat = 10;
    const float r = 0.08f;
    auto push = [&](float theta, float phi) {
        verts.push_back(r * std::sin(phi) * std::cos(theta));
        verts.push_back(r * std::cos(phi));
        verts.push_back(r * std::sin(phi) * std::sin(theta));
    };
    for (int i = 0; i < lat; ++i) {
        float p0 = float(i) / lat * 3.14159265f;
        float p1 = float(i + 1) / lat * 3.14159265f;
        for (int j = 0; j < lon; ++j) {
            float t0 = float(j) / lon * 6.2831853f;
            float t1 = float(j + 1) / lon * 6.2831853f;
            push(t0, p0); push(t1, p0); push(t1, p1);
            push(t0, p0); push(t1, p1); push(t0, p1);
        }
    }
    sphereVertCount = uint32_t(verts.size() / 3);
    glGenVertexArrays(1, &sphereVAO);
    glGenBuffers(1, &sphereVBO);
    glBindVertexArray(sphereVAO);
    glBindBuffer(GL_ARRAY_BUFFER, sphereVBO);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(float), verts.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glBindVertexArray(0);
}

void GLRenderer::createProceduralTextures() {
    const int S = 256;
    const int L = 12;
    const size_t layerBytes = size_t(S) * S * 4;
    std::vector<uint8_t> albAll(layerBytes * L), nrmAll(layerBytes * L), rghAll(layerBytes * L), maoAll(layerBytes * L);
    std::vector<float> hMap(S * S);

    for (int lid = 0; lid < L; ++lid) {
        float nStrength = 5.0f;
        for (int y = 0; y < S; ++y) {
            float v = float(y) / S;
            for (int x = 0; x < S; ++x) {
                float u = float(x) / S;
                size_t idx = size_t(y) * S + x;
                size_t p4 = lid * layerBytes + idx * 4;

                float r = 0.8f, g = 0.8f, b = 0.8f, rough = 0.85f, metal = 0.0f, ao = 1.0f, h = 0.5f;
                if (lid == 0) {
                    float n1 = fbm(u, v, 8, 4, 11);
                    float gx = std::abs(std::fmod(u * 3.0f, 1.0f) - 0.5f);
                    float gy = std::abs(std::fmod(v * 3.0f, 1.0f) - 0.5f);
                    float seam = std::max(gx > 0.478f ? (gx - 0.478f) / 0.022f : 0.0f,
                                          gy > 0.478f ? (gy - 0.478f) / 0.022f : 0.0f);
                    float tone = 0.85f + (n1 - 0.5f) * 0.14f - seam * 0.18f;
                    r = tone * 1.01f; g = tone * 0.99f; b = tone * 0.95f;
                    rough = 0.82f + (n1 - 0.5f) * 0.16f + seam * 0.12f;
                    ao = 1.0f - seam * 0.52f;
                    h = 0.58f + (n1 - 0.5f) * 0.25f - seam * 0.55f;
                    nStrength = 4.8f;
                } else if (lid == 1 || lid == 2) {
                    int seed = lid == 1 ? 101 : 202;
                    int row = int(v * 8.0f);
                    float bu = std::fmod(u * 4.0f + (row % 2) * 0.5f, 1.0f);
                    float bv = std::fmod(v * 8.0f, 1.0f);
                    float ex = std::min(bu, 1.0f - bu), ey = std::min(bv, 1.0f - bv);
                    float mortar = std::max(ex < 0.045f ? 1.0f - ex / 0.045f : 0.0f,
                                            ey < 0.08f ? 1.0f - ey / 0.08f : 0.0f);
                    float stucco = fbm(u, v, 16, 4, seed + 29);
                    float vary = (stucco - 0.5f) * 0.18f - mortar * 0.24f;
                    if (lid == 1) { r = 0.87f + vary * 0.55f; g = 0.14f + vary * 0.12f; b = 0.12f + vary * 0.10f; }
                    else { r = 0.13f + vary * 0.10f; g = 0.79f + vary * 0.48f; b = 0.21f + vary * 0.15f; }
                    rough = 0.76f + (stucco - 0.5f) * 0.18f + mortar * 0.18f;
                    ao = 1.0f - mortar * 0.55f;
                    h = 0.65f + (stucco - 0.5f) * 0.22f - mortar * 0.6f;
                    nStrength = 5.6f;
                } else if (lid == 3) {
                    float streak = valueNoise(u * 10.0f, v * 128.0f, 128, 303);
                    float micro = fbm(u, v, 24, 3, 331);
                    float br = (streak - 0.5f) * 0.18f + (micro - 0.5f) * 0.08f;
                    r = 0.95f + br * 0.35f; g = 0.88f + br * 0.32f; b = 0.74f + br * 0.28f;
                    rough = 0.15f + (streak - 0.5f) * 0.12f;
                    metal = 0.90f;
                    h = 0.5f + (streak - 0.5f) * 0.3f;
                    nStrength = 2.8f;
                } else if (lid == 7) {
                    float grain = fbm(u * 2.0f, v * 18.0f, 16, 4, 709);
                    float ring = std::sin((u * 14.0f + grain * 2.8f) * 6.283185f) * 0.5f + 0.5f;
                    float dEdge = std::min({u, 1.0f - u, v, 1.0f - v});
                    float frame = std::clamp((0.12f - dEdge) / 0.025f, 0.0f, 1.0f);
                    float diag = std::clamp((0.072f - std::abs(u - v)) / 0.022f, 0.0f, 1.0f) * (1.0f - frame * 0.5f);
                    float raised = std::max(frame, diag);
                    float groove = std::clamp((std::abs(std::fmod(v * 4.0f, 1.0f) - 0.5f) - 0.46f) / 0.025f, 0.0f, 1.0f) * (1.0f - raised);
                    float rU = std::min(std::abs(u - 0.06f), std::abs(u - 0.94f));
                    float rV = std::min(std::abs(v - 0.06f), std::abs(v - 0.94f));
                    float rDist = std::hypot(rU, rV);
                    float rivet = std::clamp((0.022f - rDist) / 0.008f, 0.0f, 1.0f);
                    float wb = 0.68f + (ring - 0.5f) * 0.22f + (grain - 0.5f) * 0.14f + raised * 0.14f - groove * 0.34f;
                    r = wb * 1.12f * (1.0f - rivet) + 0.72f * rivet;
                    g = wb * 0.88f * (1.0f - rivet) + 0.74f * rivet;
                    b = wb * 0.62f * (1.0f - rivet) + 0.76f * rivet;
                    rough = (0.52f + (1.0f - ring) * 0.18f - raised * 0.08f + groove * 0.34f) * (1.0f - rivet) + 0.24f * rivet;
                    metal = rivet * 0.88f;
                    ao = (1.0f - groove * 0.6f) * (0.86f + 0.14f * raised);
                    h = 0.32f + raised * 0.38f + (ring - 0.5f) * 0.16f - groove * 0.32f + rivet * 0.25f;
                    nStrength = 5.4f;
                } else {
                    float warp = fbm(u, v, 6, 4, 509);
                    float vein = std::pow(1.0f - std::abs(std::sin((u * 4.0f + v * 2.0f + warp * 2.4f) * 3.14159f)), 6.0f);
                    float sp = fbm(u, v, 24, 2, 541);
                    float base = 0.82f + (sp - 0.5f) * 0.1f - vein * 0.36f;
                    r = base * 0.94f; g = base * 0.98f; b = base * 1.05f;
                    rough = 0.24f + vein * 0.28f;
                    metal = 0.14f;
                    ao = 1.0f - vein * 0.22f;
                    h = 0.5f - vein * 0.34f;
                    nStrength = 3.8f;
                }

                albAll[p4 + 0] = toByte(std::pow(std::clamp(r, 0.0f, 1.0f), 1.0f / 2.2f));
                albAll[p4 + 1] = toByte(std::pow(std::clamp(g, 0.0f, 1.0f), 1.0f / 2.2f));
                albAll[p4 + 2] = toByte(std::pow(std::clamp(b, 0.0f, 1.0f), 1.0f / 2.2f));
                albAll[p4 + 3] = 255;
                uint8_t rb = toByte(rough);
                rghAll[p4 + 0] = rb; rghAll[p4 + 1] = rb; rghAll[p4 + 2] = rb; rghAll[p4 + 3] = 255;
                maoAll[p4 + 0] = toByte(metal); maoAll[p4 + 1] = toByte(ao); maoAll[p4 + 2] = toByte(h); maoAll[p4 + 3] = 255;
                hMap[idx] = h;
            }
        }

        for (int y = 0; y < S; ++y) {
            int ym = (y - 1 + S) % S, yp = (y + 1) % S;
            for (int x = 0; x < S; ++x) {
                int xm = (x - 1 + S) % S, xp = (x + 1) % S;
                float dx = (hMap[y * S + xm] - hMap[y * S + xp]) * nStrength;
                float dy = (hMap[ym * S + x] - hMap[yp * S + x]) * nStrength;
                float inv = 1.0f / std::sqrt(dx * dx + dy * dy + 1.0f);
                size_t p4 = lid * layerBytes + (size_t(y) * S + x) * 4;
                nrmAll[p4 + 0] = toByte(dx * inv * 0.5f + 0.5f);
                nrmAll[p4 + 1] = toByte(dy * inv * 0.5f + 0.5f);
                nrmAll[p4 + 2] = toByte(inv * 0.5f + 0.5f);
                nrmAll[p4 + 3] = 255;
            }
        }
    }

    auto makeArr = [&](const std::vector<uint8_t>& data) {
        uint32_t tex = 0;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, S, S, L, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        return tex;
    };

    texAlbedoArr = makeArr(albAll);
    texNormalArr = makeArr(nrmAll);
    texRoughnessArr = makeArr(rghAll);
    texMetalAOArr = makeArr(maoAll);
}

void GLRenderer::syncFromCache(const GeometryCache& cache, const BounceTreeSolver& solver) {
    const uint32_t N = cache.triangleCount;
    if (N == 0) return;

    // 1. Upload SSBOs
    std::vector<SurfaceGPUData> gpuSurfs(N);
    std::vector<OutRayGPU> gpuRays(size_t(N) * MAX_OUT_RAYS);

    for (uint32_t i = 0; i < N; ++i) {
        const auto& node = solver.surfaceLightCache[i];
        const auto& mat = cache.materials[cache.materialID[i]];
        auto& g = gpuSurfs[i];
        g.meta = {float(node.priorityLevel), node.hasEmitted ? 1.0f : 0.0f,
                  float(node.incomingHits.size()), float(std::min<size_t>(node.outRays.size(), MAX_OUT_RAYS))};
        g.lvl1 = {node.levelColors[0], float(node.lateIntegrations)};
        g.lvl2 = {node.levelColors[1], float(node.prunedGate1)};
        g.lvl3 = {node.levelColors[2], float(node.prunedGate2)};
        g.lvl4 = {node.levelColors[3], float(node.prunedCycles)};
        g.matInfo = {mat.albedo, mat.roughness};
        g.extraInfo = {mat.metallic, node.integratedIntensity, float(cache.objectID[i]), float(mat.texLayer)};

        size_t rc = std::min<size_t>(node.outRays.size(), MAX_OUT_RAYS);
        for (size_t k = 0; k < rc; ++k) {
            gpuRays[size_t(i) * MAX_OUT_RAYS + k] = {
                {node.outRays[k].reflectDir, float(node.outRays[k].sourceLevel)},
                {node.outRays[k].carriedRadiance, 1.0f}
            };
        }
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, surfaceSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER, gpuSurfs.size() * sizeof(SurfaceGPUData), gpuSurfs.data(), GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, outRaysSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER, gpuRays.size() * sizeof(OutRayGPU), gpuRays.data(), GL_DYNAMIC_DRAW);

    // 2. Smooth per-vertex GI interpolation across shared smooth vertices per object
    struct VertEntry {
        uint32_t t;
        float fnx, fny, fnz, area;
    };
    auto quantKey = [](uint32_t oid, float x, float y, float z) -> uint64_t {
        uint64_t qx = uint64_t(int64_t(std::llround(x * 2000.0f)) & 0xFFFFF);
        uint64_t qy = uint64_t(int64_t(std::llround(y * 2000.0f)) & 0xFFFFF);
        uint64_t qz = uint64_t(int64_t(std::llround(z * 2000.0f)) & 0xFFFFF);
        return (uint64_t(oid & 0xF) << 60) | (qx << 40) | (qy << 20) | qz;
    };

    std::unordered_map<uint64_t, std::vector<VertEntry>> vMap;
    vMap.reserve(N);
    for (uint32_t t = 0; t < N; ++t) {
        uint32_t oid = cache.objectID[t];
        float fnx = cache.worldNormal[t * 3 + 0];
        float fny = cache.worldNormal[t * 3 + 1];
        float fnz = cache.worldNormal[t * 3 + 2];
        float area = std::max(cache.surfaceArea[t], 1e-5f);
        for (int v = 0; v < 3; ++v) {
            size_t p3 = size_t(t) * 9 + v * 3;
            uint64_t key = quantKey(oid, cache.worldVertices[p3], cache.worldVertices[p3 + 1], cache.worldVertices[p3 + 2]);
            vMap[key].push_back({t, fnx, fny, fnz, area});
        }
    }

    // 3. Bucket triangles in Priority Order (1 -> 2 -> 3 -> 4 -> 0)
    std::vector<uint32_t> buckets[5];
    for (uint32_t i = 0; i < N; ++i) {
        int p = solver.surfaceLightCache[i].priorityLevel;
        if (p >= 1 && p <= 4) buckets[p - 1].push_back(i);
        else buckets[4].push_back(i);
    }

    std::vector<SurfelVertex> verts;
    verts.reserve(size_t(N) * 3);
    const float baryCoords[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    for (int b = 0; b < 5; ++b) {
        priorityGroups[b].start = int(verts.size());
        for (uint32_t tri : buckets[b]) {
            uint32_t oid = cache.objectID[tri];
            float fnx = cache.worldNormal[tri * 3 + 0];
            float fny = cache.worldNormal[tri * 3 + 1];
            float fnz = cache.worldNormal[tri * 3 + 2];

            for (int v = 0; v < 3; ++v) {
                size_t p3 = size_t(tri) * 9 + v * 3;
                size_t uv2 = size_t(tri) * 6 + v * 2;
                float px = cache.worldVertices[p3], py = cache.worldVertices[p3 + 1], pz = cache.worldVertices[p3 + 2];
                uint64_t key = quantKey(oid, px, py, pz);
                const auto& list = vMap[key];

                float wSum = 0.0f;
                glm::vec3 lc[4]{};
                for (const auto& item : list) {
                    if (fnx * item.fnx + fny * item.fny + fnz * item.fnz < 0.45f) continue;
                    wSum += item.area;
                    const auto& n = solver.surfaceLightCache[item.t];
                    for (int l = 0; l < 4; ++l) lc[l] += n.levelColors[l] * item.area;
                }
                float invW = wSum > 0.0f ? 1.0f / wSum : 1.0f;
                for (int l = 0; l < 4; ++l) lc[l] *= invW;

                SurfelVertex sv{};
                sv.px = px; sv.py = py; sv.pz = pz;
                sv.nx = cache.worldVertexNormals[p3];
                sv.ny = cache.worldVertexNormals[p3 + 1];
                sv.nz = cache.worldVertexNormals[p3 + 2];
                sv.fnx = fnx; sv.fny = fny; sv.fnz = fnz;
                sv.bx = baryCoords[v][0]; sv.by = baryCoords[v][1]; sv.bz = baryCoords[v][2];
                sv.u = cache.worldUVs[uv2]; sv.v = cache.worldUVs[uv2 + 1];
                sv.triID = float(tri);
                sv.l1r = lc[0].r; sv.l1g = lc[0].g; sv.l1b = lc[0].b;
                sv.l2r = lc[1].r; sv.l2g = lc[1].g; sv.l2b = lc[1].b;
                sv.l3r = lc[2].r; sv.l3g = lc[2].g; sv.l3b = lc[2].b;
                sv.l4r = lc[3].r; sv.l4g = lc[3].g; sv.l4b = lc[3].b;
                verts.push_back(sv);
            }
        }
        priorityGroups[b].count = int(verts.size()) - priorityGroups[b].start;
    }

    surfelVertCount = uint32_t(verts.size());
    glBindBuffer(GL_ARRAY_BUFFER, surfelVBO);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(SurfelVertex), verts.data(), GL_DYNAMIC_DRAW);

    // 4. Upload 3D tree branches
    const glm::vec3 lvlColors[4] = {
        {0.96f, 0.77f, 0.26f},
        {0.13f, 0.83f, 0.93f},
        {0.91f, 0.27f, 0.79f},
        {0.65f, 0.55f, 0.98f},
    };
    std::vector<float> bVerts;
    bVerts.reserve(solver.treeBranches.size() * 14);
    for (const auto& br : solver.treeBranches) {
        glm::vec3 c = lvlColors[std::clamp(br.level - 1, 0, 3)] * (br.isLate ? 1.0f : 0.78f);
        bVerts.push_back(br.from.x); bVerts.push_back(br.from.y); bVerts.push_back(br.from.z);
        bVerts.push_back(c.r); bVerts.push_back(c.g); bVerts.push_back(c.b); bVerts.push_back(float(br.level));
        bVerts.push_back(br.to.x); bVerts.push_back(br.to.y); bVerts.push_back(br.to.z);
        bVerts.push_back(c.r); bVerts.push_back(c.g); bVerts.push_back(c.b); bVerts.push_back(float(br.level));
    }
    branchVertCount = uint32_t(bVerts.size() / 7);
    glBindBuffer(GL_ARRAY_BUFFER, branchVBO);
    glBufferData(GL_ARRAY_BUFFER, bVerts.size() * sizeof(float), bVerts.data(), GL_DYNAMIC_DRAW);
}

glm::vec3 GLRenderer::getCameraPos() const {
    float cx = camTarget.x + camDist * std::cos(camPitch) * std::sin(camYaw);
    float cy = camTarget.y + camDist * std::sin(camPitch);
    float cz = camTarget.z + camDist * std::cos(camPitch) * std::cos(camYaw);
    return {cx, cy, cz};
}

void GLRenderer::render(int fbWidth, int fbHeight, const std::vector<PointLight>& lights) {
    glViewport(0, 0, fbWidth, fbHeight);
    glClearColor(0.035f, 0.043f, 0.063f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (surfelVertCount == 0) return;

    float aspect = float(fbWidth) / std::max(fbHeight, 1);
    glm::vec3 camPos = getCameraPos();
    glm::mat4 proj = glm::perspective(glm::radians(44.0f), aspect, 0.08f, 60.0f);
    glm::mat4 view = glm::lookAt(camPos, camTarget, {0.0f, 1.0f, 0.0f});
    glm::mat4 viewProj = proj * view;

    glUseProgram(surfelProg);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, surfaceSSBO);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, outRaysSSBO);

    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D_ARRAY, texAlbedoArr);
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, texNormalArr);
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D_ARRAY, texRoughnessArr);
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D_ARRAY, texMetalAOArr);

    glUniform1i(glGetUniformLocation(surfelProg, "uAlbedoMaps"), 0);
    glUniform1i(glGetUniformLocation(surfelProg, "uNormalMaps"), 1);
    glUniform1i(glGetUniformLocation(surfelProg, "uRoughnessMaps"), 2);
    glUniform1i(glGetUniformLocation(surfelProg, "uMetallicAOMaps"), 3);

    glUniformMatrix4fv(glGetUniformLocation(surfelProg, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
    glUniform3fv(glGetUniformLocation(surfelProg, "uCameraPos"), 1, glm::value_ptr(camPos));
    glUniform1i(glGetUniformLocation(surfelProg, "uViewMode"), viewMode);
    glUniform1f(glGetUniformLocation(surfelProg, "uRenderMaxLevel"), float(renderMaxLevel));
    glUniform1i(glGetUniformLocation(surfelProg, "uSelectedTriID"), selectedTriID);
    glUniform1i(glGetUniformLocation(surfelProg, "uShowWireframe"), showWireframe ? 1 : 0);
    glUniform1i(glGetUniformLocation(surfelProg, "uUsePBRTextures"), usePBRTextures ? 1 : 0);
    glUniform1f(glGetUniformLocation(surfelProg, "uExposure"), 1.35f);

    glBindVertexArray(surfelVAO);
    for (int b = 0; b < 5; ++b) {
        if (priorityGroups[b].count > 0) {
            glDrawArrays(GL_TRIANGLES, priorityGroups[b].start, priorityGroups[b].count);
        }
    }

    if (viewMode == 4 && branchVertCount > 0) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glDepthMask(GL_FALSE);
        glUseProgram(branchProg);
        glUniformMatrix4fv(glGetUniformLocation(branchProg, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform1f(glGetUniformLocation(branchProg, "uRenderMaxLevel"), float(renderMaxLevel));
        glBindVertexArray(branchVAO);
        glDrawArrays(GL_LINES, 0, int(branchVertCount));
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
    }

    // Light markers
    glUseProgram(lightProg);
    glBindVertexArray(sphereVAO);
    for (const auto& l : lights) {
        if (!l.enabled || l.intensity <= 0.0f) continue;
        glm::mat4 mvp = viewProj * glm::translate(glm::mat4(1.0f), l.position);
        glUniformMatrix4fv(glGetUniformLocation(lightProg, "uMVP"), 1, GL_FALSE, glm::value_ptr(mvp));
        glUniform3fv(glGetUniformLocation(lightProg, "uColor"), 1, glm::value_ptr(l.color));
        glDrawArrays(GL_TRIANGLES, 0, int(sphereVertCount));
    }
    glBindVertexArray(0);
}

} // namespace gi
