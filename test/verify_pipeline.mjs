import assert from 'node:assert/strict';
import { GeometryCache, MATERIALS } from '../geometryCache.js';
import { SceneBVH } from '../bvh.js';
import { BounceTreeSolver } from '../bounceTree.js';

function approxEqual(a, b, tol = 1e-4) {
  return Math.abs(a - b) <= tol;
}

const cache = new GeometryCache();
const bvh = new SceneBVH();
const solver = new BounceTreeSolver(cache.triangleCount);

console.log(`Total surfels/triangles: N = ${cache.triangleCount}`);

// 1. Verify Stage 0 initial run
const s0First = cache.updateDirtyObjects();
assert.equal(s0First.ran, true);
assert.equal(cache.stage0Runs, 1);
assert.equal(s0First.updatedObjects.length, cache.objects.length);

// Check that all objects now have isDirty === false
for (const obj of cache.objects) {
  assert.equal(obj.isDirty, false, `${obj.name} should be clean after Stage 0`);
}

// Verify wall normals face inward into the Cornell box
const checkWallNormal = (name, ex, ey, ez) => {
  const obj = cache.getObject(name);
  const b = obj.startTri * 3;
  assert.ok(approxEqual(cache.worldNormal[b], ex, 1e-3), `${name} nx`);
  assert.ok(approxEqual(cache.worldNormal[b + 1], ey, 1e-3), `${name} ny`);
  assert.ok(approxEqual(cache.worldNormal[b + 2], ez, 1e-3), `${name} nz`);
};
checkWallNormal('Left Red Wall', 1, 0, 0);
checkWallNormal('Right Green Wall', -1, 0, 0);
checkWallNormal('Back White Wall', 0, 0, 1);
checkWallNormal('Floor White', 0, 1, 0);
checkWallNormal('Ceiling White', 0, -1, 0);

// Calling Stage 0 again without dirty objects must NOT run
const s0Second = cache.updateDirtyObjects();
assert.equal(s0Second.ran, false);
assert.equal(cache.stage0Runs, 1);

// Build BVH
bvh.build(cache);
assert.equal(bvh.buildRuns, 1);

// 2. Verify Stage 1 with default lights and params
const lights = [
  { enabled: true, position: [-0.85, 3.35, 0.55], color: [1.0, 0.86, 0.68], intensity: 22.0 },
  { enabled: true, position: [0.45, 2.75, 0.85], color: [0.62, 0.8, 1.0], intensity: 11.0 },
];
const params = {
  maxBounces: 3,
  inputRejectionThreshold: 0.05,
  outgoingReachThreshold: 0.34,
};

const stats = solver.solve(cache, bvh, lights, params);
console.log('Default Stage 1 stats:', JSON.stringify(stats, null, 2));

assert.equal(solver.stage1Runs, 1);
assert.ok(stats.pinnedPerLevel[1] > 0, 'Should pin Level 1 surfaces');
assert.ok(stats.pinnedPerLevel[2] > 0, 'Should pin Level 2 surfaces');
assert.ok(stats.pinnedPerLevel[3] > 0, 'Should pin Level 3 surfaces');
assert.ok(stats.raysPrunedGate1 > 0, 'Gate 1 should prune weak hits');
assert.ok(stats.raysPrunedGate2 > 0, 'Gate 2 should prune weak outgoing rays');
assert.ok(stats.cyclesBlocked > 0, 'Ancestor guard should block cycles at level >= 3');
assert.ok(stats.lateIntegrations > 0, 'Later bounces should merge into earlier pinned nodes');

// Check cache invariants
const seenIDs = new Set();
for (let i = 0; i < cache.triangleCount; i++) {
  const node = solver.surfaceLightCache[i];
  assert.equal(node.surfaceID, i);
  assert.ok(!seenIDs.has(i));
  seenIDs.add(i);
  if (node.priorityLevel === 0) {
    assert.equal(node.incomingHits.length, 0);
    assert.equal(node.hasEmitted, false);
  } else {
    assert.ok(node.incomingHits.length >= 1);
    const minSourceLevel = Math.min(...node.incomingHits.map((h) => h.sourceLevel));
    assert.equal(node.priorityLevel, minSourceLevel, 'priorityLevel must stay pinned to earliest hit');
  }
}

// 3. Verify moving ONLY center box marks ONLY center box dirty in Stage 0
cache.setObjectPositionXZ('Movable Matte Box', 0.45, -0.15);
const s0Box = cache.updateDirtyObjects();
assert.equal(s0Box.ran, true);
assert.deepEqual(s0Box.updatedObjects, ['Movable Matte Box']);
assert.equal(cache.stage0Runs, 2);

// 4. Benchmark permissive thresholds (maxBounces = 4, lower thresholds)
bvh.build(cache);
const permStats = solver.solve(cache, bvh, lights, {
  maxBounces: 4,
  inputRejectionThreshold: 0.02,
  outgoingReachThreshold: 0.20,
});
console.log('Permissive (maxBounces=4) Stage 1 stats:', JSON.stringify(permStats, null, 2));
console.log('All pipeline assertions PASSED!');
