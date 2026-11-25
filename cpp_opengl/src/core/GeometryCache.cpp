#include "GeometryCache.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <glm/gtc/constants.hpp>

namespace gi {

namespace {

struct MeshData {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    uint32_t triCount = 0;
};

void pushTri(MeshData& m,
             const glm::vec3& p0, const glm::vec3& n0, const glm::vec2& uv0,
             const glm::vec3& p1, const glm::vec3& n1, const glm::vec2& uv1,
             const glm::vec3& p2, const glm::vec3& n2, const glm::vec2& uv2) {
    const glm::vec3* ps[3] = {&p0, &p1, &p2};
    const glm::vec3* ns[3] = {&n0, &n1, &n2};
    const glm::vec2* uvs[3] = {&uv0, &uv1, &uv2};
    for (int i = 0; i < 3; ++i) {
        m.positions.push_back(ps[i]->x);
        m.positions.push_back(ps[i]->y);
        m.positions.push_back(ps[i]->z);
        m.normals.push_back(ns[i]->x);
        m.normals.push_back(ns[i]->y);
        m.normals.push_back(ns[i]->z);
        m.uvs.push_back(uvs[i]->x);
        m.uvs.push_back(uvs[i]->y);
    }
    m.triCount++;
}

MeshData createSubdividedQuad(const glm::vec3& origin, const glm::vec3& edgeU,
                              const glm::vec3& edgeV, int segU, int segV, float uvScale) {
    MeshData m;
    m.positions.reserve(segU * segV * 18);
    m.normals.reserve(segU * segV * 18);
    m.uvs.reserve(segU * segV * 12);
    glm::vec3 n = glm::normalize(glm::cross(edgeU, edgeV));

    for (int iv = 0; iv < segV; ++iv) {
        float v0 = float(iv) / segV;
        float v1 = float(iv + 1) / segV;
        for (int iu = 0; iu < segU; ++iu) {
            float u0 = float(iu) / segU;
            float u1 = float(iu + 1) / segU;

            glm::vec3 p00 = origin + edgeU * u0 + edgeV * v0;
            glm::vec3 p10 = origin + edgeU * u1 + edgeV * v0;
            glm::vec3 p11 = origin + edgeU * u1 + edgeV * v1;
            glm::vec3 p01 = origin + edgeU * u0 + edgeV * v1;

            glm::vec2 t00(u0 * uvScale, v0 * uvScale);
            glm::vec2 t10(u1 * uvScale, v0 * uvScale);
            glm::vec2 t11(u1 * uvScale, v1 * uvScale);
            glm::vec2 t01(u0 * uvScale, v1 * uvScale);

            pushTri(m, p00, n, t00, p10, n, t10, p11, n, t11);
            pushTri(m, p00, n, t00, p11, n, t11, p01, n, t01);
        }
    }
    return m;
}

MeshData createSubdividedBox(float w, float h, float d, int segs) {
    MeshData m;
    float hw = w * 0.5f, hh = h * 0.5f, hd = d * 0.5f;
    MeshData faces[6] = {
        createSubdividedQuad({-hw, -hh, hd}, {w, 0, 0}, {0, h, 0}, segs, segs, 1.0f),
        createSubdividedQuad({hw, -hh, -hd}, {-w, 0, 0}, {0, h, 0}, segs, segs, 1.0f),
        createSubdividedQuad({hw, -hh, hd}, {0, 0, -d}, {0, h, 0}, segs, segs, 1.0f),
        createSubdividedQuad({-hw, -hh, -hd}, {0, 0, d}, {0, h, 0}, segs, segs, 1.0f),
        createSubdividedQuad({-hw, hh, hd}, {w, 0, 0}, {0, 0, -d}, segs, segs, 1.0f),
        createSubdividedQuad({-hw, -hh, -hd}, {w, 0, 0}, {0, 0, d}, segs, segs, 1.0f),
    };
    for (const auto& f : faces) {
        m.positions.insert(m.positions.end(), f.positions.begin(), f.positions.end());
        m.normals.insert(m.normals.end(), f.normals.begin(), f.normals.end());
        m.uvs.insert(m.uvs.end(), f.uvs.begin(), f.uvs.end());
        m.triCount += f.triCount;
    }
    return m;
}

MeshData createSubdividedSphere(float radius, int lonSegs, int latSegs) {
    MeshData m;
    auto vert = [&](int iLat, int iLon, glm::vec3& p, glm::vec3& n, glm::vec2& uv) {
        float u = float(iLon) / lonSegs * 2.0f;
        float v = 1.0f - float(iLat) / latSegs;
        float phi = (float(iLat) / latSegs) * glm::pi<float>();
        float theta = (float(iLon) / lonSegs) * glm::two_pi<float>();
        float sp = std::sin(phi);
        n = glm::vec3(sp * std::cos(theta), std::cos(phi), -sp * std::sin(theta));
        p = n * radius;
        uv = glm::vec2(u, v);
    };

    for (int iLat = 0; iLat < latSegs; ++iLat) {
        for (int iLon = 0; iLon < lonSegs; ++iLon) {
            glm::vec3 pa, pb, pc, pd, na, nb, nc, nd;
            glm::vec2 ua, ub, uc, ud;
            vert(iLat, iLon, pa, na, ua);
            vert(iLat + 1, iLon, pb, nb, ub);
            vert(iLat + 1, iLon + 1, pc, nc, uc);
            vert(iLat, iLon + 1, pd, nd, ud);

            if (iLat != 0) pushTri(m, pa, na, ua, pb, nb, ub, pd, nd, ud);
            if (iLat != latSegs - 1) pushTri(m, pb, nb, ub, pc, nc, uc, pd, nd, ud);
        }
    }
    return m;
}

MeshData createFlutedPillar(float radius, float height, int radialSegs, int heightSegs, float fluteAmp) {
    MeshData m;
    float hh = height * 0.5f;
    auto sampleSide = [&](int ir, int iy, glm::vec3& p, glm::vec3& n, glm::vec2& uv) {
        float u = float(ir) / radialSegs * 2.0f;
        float v = float(iy) / heightSegs * 2.0f;
        float theta = (float(ir) / radialSegs) * glm::two_pi<float>();
        float y = -hh + (float(iy) / heightSegs) * height;
        float endFade = std::sin((float(iy) / heightSegs) * glm::pi<float>());
        float r = radius * (1.0f + fluteAmp * endFade * std::cos(16.0f * theta));
        float dr = -radius * fluteAmp * endFade * 16.0f * std::sin(16.0f * theta);
        float c = std::cos(theta), s = -std::sin(theta);
        p = glm::vec3(c * r, y, s * r);
        glm::vec3 dTheta(-s * r + c * dr, 0.0f, -c * r - s * dr);
        glm::vec3 dY(0.0f, 1.0f, 0.0f);
        n = glm::normalize(glm::cross(dTheta, dY));
        uv = glm::vec2(u, v);
    };

    for (int iy = 0; iy < heightSegs; ++iy) {
        for (int ir = 0; ir < radialSegs; ++ir) {
            glm::vec3 pa, pb, pc, pd, na, nb, nc, nd;
            glm::vec2 ua, ub, uc, ud;
            sampleSide(ir, iy, pa, na, ua);
            sampleSide(ir + 1, iy, pb, nb, ub);
            sampleSide(ir + 1, iy + 1, pc, nc, uc);
            sampleSide(ir, iy + 1, pd, nd, ud);
            pushTri(m, pa, na, ua, pb, nb, ub, pc, nc, uc);
            pushTri(m, pa, na, ua, pc, nc, uc, pd, nd, ud);
        }
    }

    for (int ir = 0; ir < radialSegs; ++ir) {
        float t0 = (float(ir) / radialSegs) * glm::two_pi<float>();
        float t1 = (float(ir + 1) / radialSegs) * glm::two_pi<float>();
        glm::vec3 p0(std::cos(t0) * radius, hh, -std::sin(t0) * radius);
        glm::vec3 p1(std::cos(t1) * radius, hh, -std::sin(t1) * radius);
        pushTri(m, {0, hh, 0}, {0, 1, 0}, {0.5f, 0.5f},
                p0, {0, 1, 0}, {0.5f + std::cos(t0) * 0.5f, 0.5f - std::sin(t0) * 0.5f},
                p1, {0, 1, 0}, {0.5f + std::cos(t1) * 0.5f, 0.5f - std::sin(t1) * 0.5f});

        glm::vec3 b0(std::cos(t0) * radius, -hh, -std::sin(t0) * radius);
        glm::vec3 b1(std::cos(t1) * radius, -hh, -std::sin(t1) * radius);
        pushTri(m, {0, -hh, 0}, {0, -1, 0}, {0.5f, 0.5f},
                b1, {0, -1, 0}, {0.5f + std::cos(t1) * 0.5f, 0.5f - std::sin(t1) * 0.5f},
                b0, {0, -1, 0}, {0.5f + std::cos(t0) * 0.5f, 0.5f - std::sin(t0) * 0.5f});
    }
    return m;
}

// High-polygon procedural twisted torus-knot sculpture (p=2, q=3)
MeshData createTorusKnotSculpture(float majorR, float minorR, float tubeR, int uSegs, int vSegs) {
    MeshData m;
    auto evalCenter = [&](float t) -> glm::vec3 {
        float ct = std::cos(2.0f * t), st = std::sin(2.0f * t);
        float c3 = std::cos(3.0f * t), s3 = std::sin(3.0f * t);
        return glm::vec3((majorR + minorR * c3) * ct,
                         minorR * s3,
                         (majorR + minorR * c3) * st);
    };

    auto evalPoint = [&](int iu, int iv, glm::vec3& p, glm::vec3& n, glm::vec2& uv) {
        float t = (float(iu) / uSegs) * glm::two_pi<float>();
        float phi = (float(iv) / vSegs) * glm::two_pi<float>();
        glm::vec3 c = evalCenter(t);
        glm::vec3 cNext = evalCenter(t + 0.002f);
        glm::vec3 T = glm::normalize(cNext - c);
        glm::vec3 up = std::abs(T.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        glm::vec3 B = glm::normalize(glm::cross(T, up));
        glm::vec3 N = glm::cross(B, T);
        n = glm::normalize(N * std::cos(phi) + B * std::sin(phi));
        p = c + n * tubeR;
        uv = glm::vec2(float(iu) / uSegs * 8.0f, float(iv) / vSegs * 2.0f);
    };

    for (int iu = 0; iu < uSegs; ++iu) {
        for (int iv = 0; iv < vSegs; ++iv) {
            glm::vec3 pa, pb, pc, pd, na, nb, nc, nd;
            glm::vec2 ua, ub, uc, ud;
            evalPoint(iu, iv, pa, na, ua);
            evalPoint(iu + 1, iv, pb, nb, ub);
            evalPoint(iu + 1, iv + 1, pc, nc, uc);
            evalPoint(iu, iv + 1, pd, nd, ud);
            pushTri(m, pa, na, ua, pb, nb, ub, pc, nc, uc);
            pushTri(m, pa, na, ua, pc, nc, uc, pd, nd, ud);
        }
    }
    return m;
}

bool loadOBJFile(const std::string& path, MeshData& out) {
    std::ifstream file(path);
    if (!file.is_open()) return false;

    std::vector<glm::vec3> pos;
    std::vector<glm::vec3> norms;
    std::vector<glm::vec2> uvs;
    struct VIdx { int p = -1, t = -1, n = -1; };
    std::vector<std::vector<VIdx>> faces;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "v") {
            glm::vec3 v;
            iss >> v.x >> v.y >> v.z;
            pos.push_back(v);
        } else if (tag == "vn") {
            glm::vec3 n;
            iss >> n.x >> n.y >> n.z;
            norms.push_back(glm::normalize(n));
        } else if (tag == "vt") {
            glm::vec2 uv;
            iss >> uv.x >> uv.y;
            uvs.push_back(uv);
        } else if (tag == "f") {
            std::vector<VIdx> poly;
            std::string tok;
            while (iss >> tok) {
                VIdx idx;
                size_t s1 = tok.find('/');
                if (s1 == std::string::npos) {
                    idx.p = std::stoi(tok) - 1;
                } else {
                    idx.p = std::stoi(tok.substr(0, s1)) - 1;
                    size_t s2 = tok.find('/', s1 + 1);
                    if (s2 == std::string::npos) {
                        if (s1 + 1 < tok.size()) idx.t = std::stoi(tok.substr(s1 + 1)) - 1;
                    } else {
                        if (s2 > s1 + 1) idx.t = std::stoi(tok.substr(s1 + 1, s2 - s1 - 1)) - 1;
                        if (s2 + 1 < tok.size()) idx.n = std::stoi(tok.substr(s2 + 1)) - 1;
                    }
                }
                if (idx.p < 0) idx.p += int(pos.size()) + 1;
                if (idx.t < 0 && !uvs.empty()) idx.t += int(uvs.size()) + 1;
                if (idx.n < 0 && !norms.empty()) idx.n += int(norms.size()) + 1;
                poly.push_back(idx);
            }
            if (poly.size() >= 3) faces.push_back(std::move(poly));
        }
    }

    if (pos.empty() || faces.empty()) return false;

    // Normalize bounding box to height ~ 1.4m resting on y = -0.5..+0.9 centered at origin
    glm::vec3 bMin(1e30f), bMax(-1e30f);
    for (const auto& p : pos) {
        bMin = glm::min(bMin, p);
        bMax = glm::max(bMax, p);
    }
    glm::vec3 ext = bMax - bMin;
    float maxDim = std::max({ext.x, ext.y, ext.z, 1e-4f});
    float scale = 1.45f / maxDim;
    glm::vec3 center = (bMin + bMax) * 0.5f;

    for (auto& p : pos) {
        p = (p - center) * scale;
        p.y -= (bMin.y - center.y) * scale; // Rest bottom at y = 0
    }

    for (const auto& poly : faces) {
        for (size_t k = 1; k + 1 < poly.size(); ++k) {
            const VIdx& a = poly[0];
            const VIdx& b = poly[k];
            const VIdx& c = poly[k + 1];
            glm::vec3 pa = pos[a.p], pb = pos[b.p], pc = pos[c.p];
            glm::vec3 faceN = glm::normalize(glm::cross(pb - pa, pc - pa));
            if (glm::length(faceN) < 1e-6f || std::isnan(faceN.x)) faceN = {0, 1, 0};

            glm::vec3 na = (a.n >= 0 && a.n < int(norms.size())) ? norms[a.n] : faceN;
            glm::vec3 nb = (b.n >= 0 && b.n < int(norms.size())) ? norms[b.n] : faceN;
            glm::vec3 nc = (c.n >= 0 && c.n < int(norms.size())) ? norms[c.n] : faceN;

            glm::vec2 ta = (a.t >= 0 && a.t < int(uvs.size())) ? uvs[a.t] : glm::vec2(pa.x, pa.y);
            glm::vec2 tb = (b.t >= 0 && b.t < int(uvs.size())) ? uvs[b.t] : glm::vec2(pb.x, pb.y);
            glm::vec2 tc = (c.t >= 0 && c.t < int(uvs.size())) ? uvs[c.t] : glm::vec2(pc.x, pc.y);

            pushTri(out, pa, na, ta, pb, nb, tb, pc, nc, tc);
        }
    }
    return out.triCount > 0;
}

} // namespace

GeometryCache::GeometryCache() {
    initMaterials();
    loadPreset(ScenePreset::HighPolySculpture);
}

void GeometryCache::initMaterials() {
    materials = {
        {0, "Matte White", {0.84f, 0.82f, 0.78f}, 0.88f, 0.0f, 0},
        {1, "Matte Red", {0.86f, 0.13f, 0.11f}, 0.86f, 0.0f, 1},
        {2, "Matte Green", {0.13f, 0.78f, 0.21f}, 0.86f, 0.0f, 2},
        {3, "Brushed Gold Metal", {0.95f, 0.88f, 0.74f}, 0.16f, 0.90f, 3},
        {4, "Framed Wooden Crate", {0.79f, 0.64f, 0.48f}, 0.72f, 0.05f, 7},
        {5, "Veined Marble Pillar", {0.76f, 0.81f, 0.88f}, 0.28f, 0.15f, 11},
    };
}

void GeometryCache::loadPreset(ScenePreset preset, const std::string& customObjPath) {
    objects.clear();

    int wallSegs = 10;
    int boxSegs = 4;
    int sphereLon = 18, sphereLat = 12;
    int pillarRad = 14, pillarH = 8;
    float fluteAmp = 0.0f;
    bool includeSculpture = false;
    int knotU = 160, knotV = 48;

    if (preset == ScenePreset::HighPolySculpture) {
        wallSegs = 16;
        boxSegs = 10;
        sphereLon = 56;
        sphereLat = 40;
        pillarRad = 48;
        pillarH = 28;
        fluteAmp = 0.06f;
        includeSculpture = true;
        knotU = 150;
        knotV = 44;
    } else if (preset == ScenePreset::UltraHighPoly) {
        wallSegs = 24;
        boxSegs = 16;
        sphereLon = 88;
        sphereLat = 60;
        pillarRad = 72;
        pillarH = 44;
        fluteAmp = 0.065f;
        includeSculpture = true;
        knotU = 220;
        knotV = 64;
    }

    const float roomSize = 4.0f;
    const float half = roomSize * 0.5f;

    auto addObj = [&](const std::string& name, uint32_t matId, MeshData&& mesh,
                      const glm::vec3& pos, float rotY, bool movable) {
        SceneObject obj;
        obj.id = uint32_t(objects.size());
        obj.name = name;
        obj.materialId = matId;
        obj.triCount = mesh.triCount;
        obj.localPositions = std::move(mesh.positions);
        obj.localNormals = std::move(mesh.normals);
        obj.localUVs = std::move(mesh.uvs);
        obj.position = pos;
        obj.rotationY = rotY;
        obj.movable = movable;
        obj.isDirty = true;
        objects.push_back(std::move(obj));
    };

    addObj("Left Red Wall", 1,
           createSubdividedQuad({-half, 0, -half}, {0, roomSize, 0}, {0, 0, roomSize}, wallSegs, wallSegs, 2.0f),
           {0, 0, 0}, 0.0f, false);
    addObj("Right Green Wall", 2,
           createSubdividedQuad({half, 0, -half}, {0, 0, roomSize}, {0, roomSize, 0}, wallSegs, wallSegs, 2.0f),
           {0, 0, 0}, 0.0f, false);
    addObj("Back White Wall", 0,
           createSubdividedQuad({-half, 0, -half}, {roomSize, 0, 0}, {0, roomSize, 0}, wallSegs, wallSegs, 2.0f),
           {0, 0, 0}, 0.0f, false);
    addObj("Floor White", 0,
           createSubdividedQuad({-half, 0, half}, {roomSize, 0, 0}, {0, 0, -roomSize}, wallSegs, wallSegs, 2.0f),
           {0, 0, 0}, 0.0f, false);
    addObj("Ceiling White", 0,
           createSubdividedQuad({-half, roomSize, -half}, {roomSize, 0, 0}, {0, 0, roomSize}, wallSegs, wallSegs, 2.0f),
           {0, 0, 0}, 0.0f, false);

    addObj("Glossy Metallic Sphere", 3,
           createSubdividedSphere(0.56f, sphereLon, sphereLat),
           {-1.28f, 0.56f, -1.24f}, 0.0f, false);

    if (preset == ScenePreset::CustomOBJ && !customObjPath.empty()) {
        MeshData customMesh;
        if (loadOBJFile(customObjPath, customMesh)) {
            addObj("Custom High-Poly OBJ", 3, std::move(customMesh), {0.0f, 0.0f, 0.25f}, 0.3f, true);
        } else {
            addObj("Movable Matte Box", 4, createSubdividedBox(0.92f, 1.0f, 0.92f, boxSegs),
                   {0.0f, 0.50f, 0.25f}, 0.30f, true);
        }
    } else {
        addObj("Movable Matte Box", 4, createSubdividedBox(0.92f, 1.0f, 0.92f, boxSegs),
               {0.0f, 0.50f, 0.25f}, 0.30f, true);
    }

    addObj("Semi-Glossy Pillar", 5,
           createFlutedPillar(0.40f, 2.45f, pillarRad, pillarH, fluteAmp),
           {1.36f, 1.225f, -1.32f}, 0.0f, false);

    if (includeSculpture) {
        addObj("High-Poly Torus-Knot", 3,
               createTorusKnotSculpture(0.42f, 0.16f, 0.12f, knotU, knotV),
               {0.0f, 1.68f, 0.25f}, 0.45f, false);
    }

    finalizeBuffers();
}

void GeometryCache::finalizeBuffers() {
    uint32_t start = 0;
    for (auto& obj : objects) {
        obj.startTri = start;
        start += obj.triCount;
    }

    triangleCount = start;
    worldCentroid.resize(3 * start);
    worldNormal.resize(3 * start);
    surfaceArea.resize(start);
    materialID.resize(start);
    objectID.resize(start);
    worldVertices.resize(9 * start);
    worldVertexNormals.resize(9 * start);
    worldUVs.resize(6 * start);

    for (const auto& obj : objects) {
        std::copy(obj.localUVs.begin(), obj.localUVs.end(), worldUVs.begin() + obj.startTri * 6);
        for (uint32_t t = obj.startTri; t < obj.startTri + obj.triCount; ++t) {
            materialID[t] = obj.materialId;
            objectID[t] = obj.id;
        }
    }
}

SceneObject* GeometryCache::getObject(const std::string& name) {
    for (auto& obj : objects) {
        if (obj.name == name) return &obj;
    }
    return nullptr;
}

bool GeometryCache::setObjectPositionXZ(const std::string& name, float x, float z) {
    SceneObject* obj = getObject(name);
    if (!obj) return false;
    if (obj->position.x == x && obj->position.z == z) return false;
    obj->position.x = x;
    obj->position.z = z;
    obj->isDirty = true;
    return true;
}

bool GeometryCache::hasDirtyObjects() const {
    for (const auto& obj : objects) {
        if (obj.isDirty) return true;
    }
    return false;
}

GeometryCache::Stage0Result GeometryCache::updateDirtyObjects() {
    Stage0Result res;
    if (!hasDirtyObjects()) {
        lastUpdatedObjects.clear();
        return res;
    }

    for (auto& obj : objects) {
        if (!obj.isDirty) continue;
        transformObjectSlice(obj);
        obj.isDirty = false;
        res.updatedObjects.push_back(obj.name);
    }

    stage0Runs += 1;
    lastUpdatedObjects = res.updatedObjects;
    res.ran = true;
    return res;
}

void GeometryCache::transformObjectSlice(const SceneObject& obj) {
    const float cosY = std::cos(obj.rotationY);
    const float sinY = std::sin(obj.rotationY);
    const float tx = obj.position.x, ty = obj.position.y, tz = obj.position.z;
    const float s = obj.scale;

    for (uint32_t localTri = 0; localTri < obj.triCount; ++localTri) {
        uint32_t tri = obj.startTri + localTri;
        uint32_t srcBase = localTri * 9;
        uint32_t dstBase = tri * 9;

        for (int v = 0; v < 3; ++v) {
            uint32_t si = srcBase + v * 3;
            uint32_t di = dstBase + v * 3;

            float lx = obj.localPositions[si] * s;
            float ly = obj.localPositions[si + 1] * s;
            float lz = obj.localPositions[si + 2] * s;

            worldVertices[di + 0] = lx * cosY + lz * sinY + tx;
            worldVertices[di + 1] = ly + ty;
            worldVertices[di + 2] = -lx * sinY + lz * cosY + tz;

            float nlx = obj.localNormals[si];
            float nly = obj.localNormals[si + 1];
            float nlz = obj.localNormals[si + 2];
            float wnx = nlx * cosY + nlz * sinY;
            float wny = nly;
            float wnz = -nlx * sinY + nlz * cosY;
            float wnLen = std::sqrt(wnx * wnx + wny * wny + wnz * wnz);
            if (wnLen > 1e-8f) {
                wnx /= wnLen; wny /= wnLen; wnz /= wnLen;
            }
            worldVertexNormals[di + 0] = wnx;
            worldVertexNormals[di + 1] = wny;
            worldVertexNormals[di + 2] = wnz;
        }

        float ax = worldVertices[dstBase + 0], ay = worldVertices[dstBase + 1], az = worldVertices[dstBase + 2];
        float bx = worldVertices[dstBase + 3], by = worldVertices[dstBase + 4], bz = worldVertices[dstBase + 5];
        float cx = worldVertices[dstBase + 6], cy = worldVertices[dstBase + 7], cz = worldVertices[dstBase + 8];

        uint32_t c3 = tri * 3;
        worldCentroid[c3 + 0] = (ax + bx + cx) / 3.0f;
        worldCentroid[c3 + 1] = (ay + by + cy) / 3.0f;
        worldCentroid[c3 + 2] = (az + bz + cz) / 3.0f;

        float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;
        float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        surfaceArea[tri] = 0.5f * len;
        if (len > 1e-12f) {
            float inv = 1.0f / len;
            worldNormal[c3 + 0] = nx * inv;
            worldNormal[c3 + 1] = ny * inv;
            worldNormal[c3 + 2] = nz * inv;
        } else {
            worldNormal[c3 + 0] = 0.0f;
            worldNormal[c3 + 1] = 1.0f;
            worldNormal[c3 + 2] = 0.0f;
        }
    }
}

} // namespace gi
