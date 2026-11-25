/**
 * Main Application Controller
 *
 * Orchestrates:
 * - Stage 0: GeometryCache (dirty-object only)
 * - BVH: Two-level SAH acceleration structure (rebuilds only dirty objects)
 * - Stage 1: BounceTreeSolver (dirty-light or dirty-object only)
 * - Stage 2: CameraRenderer (read-only every frame; OrbitControls never triggers Stage 0 or Stage 1)
 */

import { GeometryCache, MATERIALS, SPHERE_PRESETS, BOX_PRESETS } from './geometryCache.js';
import { SceneBVH } from './bvh.js';
import { BounceTreeSolver } from './bounceTree.js';
import { CameraRenderer, VIEW_MODES } from './cameraRenderer.js';

const DEFAULT_STATE = {
  maxBounces: 3,
  inputRejectionThreshold: 0.05,
  outgoingReachThreshold: 0.34,
  renderStep: 'all', // '1' | '2' | '3' | 'all'
  viewMode: VIEW_MODES.FINAL_COMBINED,
  showWireframe: false,
  usePBRTextures: true,
  spherePreset: 'brushed-gold',
  boxPreset: 'wooden-crate',
  boxPos: { x: 0.0, z: 0.25 },
  lights: [
    {
      enabled: true,
      position: [-0.85, 3.35, 0.55],
      color: [1.0, 0.86, 0.66],
      hex: '#ffdba8',
      intensity: 22.0,
    },
    {
      enabled: true,
      position: [0.45, 2.75, 0.85],
      color: [0.62, 0.8, 1.0],
      hex: '#9eccff',
      intensity: 11.0,
    },
  ],
};

function hexToLinearRGB(hex) {
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  const toLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  return [toLin(r), toLin(g), toLin(b)];
}

class BounceTreeApp {
  constructor() {
    this.state = structuredClone(DEFAULT_STATE);
    this.geometryCache = new GeometryCache();
    this.bvh = new SceneBVH();
    this.solver = new BounceTreeSolver(this.geometryCache.triangleCount);

    this.sceneLightingDirty = true;
    this._solveScheduled = false;
    this._pendingTriggerReason = 'Initial Load';
    this._lastStage0Delta = 0;
    this._lastStage1Delta = 0;
    this._selectedTriID = -1;

    const viewport = document.getElementById('viewport');
    this.renderer = new CameraRenderer(
      viewport,
      () => this._onCameraMove(),
      (lightIdx, pos) => this._onLightGizmoDrag(lightIdx, pos)
    );

    this._cacheDOM();
    this._bindEvents();
    this._syncUIFromState();

    // Execute initial Stage 0 -> BVH -> Stage 1 -> Stage 2 sync
    this._runPipeline('Initial Load');
    this._startRenderLoop();
  }

  _cacheDOM() {
    this.dom = {
      surfelCount: document.getElementById('surfel-count'),
      lastEventText: document.getElementById('last-event-text'),
      statStage0: document.getElementById('stat-stage0'),
      statStage1: document.getElementById('stat-stage1'),
      deltaStage0: document.getElementById('delta-stage0'),
      deltaStage1: document.getElementById('delta-stage1'),
      statGate1: document.getElementById('stat-gate1'),
      statGate2: document.getElementById('stat-gate2'),
      statCycles: document.getElementById('stat-cycles'),
      statLate: document.getElementById('stat-late'),
      statSolveMs: document.getElementById('stat-solve-ms'),
      pinnedCounts: document.getElementById('pinned-counts'),
      barL1: document.getElementById('bar-l1'),
      barL2: document.getElementById('bar-l2'),
      barL3: document.getElementById('bar-l3'),
      barL4: document.getElementById('bar-l4'),
      barL0: document.getElementById('bar-l0'),
      legendTitle: document.getElementById('legend-title'),
      legendBody: document.getElementById('legend-body'),
      inspectorBody: document.getElementById('inspector-body'),
      panel: document.getElementById('control-panel'),
      btnShowPanel: document.getElementById('btn-show-panel'),
      btnCollapse: document.getElementById('btn-collapse'),
      btnReset: document.getElementById('btn-reset'),
      viewModeButtons: [...document.querySelectorAll('.mode-btn')],
      stepButtons: [...document.querySelectorAll('.step-btn')],
      sliderRenderStep: document.getElementById('slider-render-step'),
      chkPBRTex: document.getElementById('chk-pbr-tex'),
      chkWireframe: document.getElementById('chk-wireframe'),
      sliderMaxBounces: document.getElementById('slider-max-bounces'),
      valMaxBounces: document.getElementById('val-max-bounces'),
      sliderGate1: document.getElementById('slider-gate1'),
      valGate1: document.getElementById('val-gate1'),
      sliderGate2: document.getElementById('slider-gate2'),
      valGate2: document.getElementById('val-gate2'),
      selectSphereMat: document.getElementById('select-sphere-mat'),
      selectBoxMat: document.getElementById('select-box-mat'),
      sliderBoxX: document.getElementById('slider-box-x'),
      valBoxX: document.getElementById('val-box-x'),
      sliderBoxZ: document.getElementById('slider-box-z'),
      valBoxZ: document.getElementById('val-box-z'),
      colorL1: document.getElementById('color-light1'),
      sliderL1Int: document.getElementById('slider-l1-int'),
      valL1Int: document.getElementById('val-l1-int'),
      sliderL1X: document.getElementById('slider-l1-x'),
      valL1X: document.getElementById('val-l1-x'),
      sliderL1Y: document.getElementById('slider-l1-y'),
      valL1Y: document.getElementById('val-l1-y'),
      sliderL1Z: document.getElementById('slider-l1-z'),
      valL1Z: document.getElementById('val-l1-z'),
      colorL2: document.getElementById('color-light2'),
      sliderL2Int: document.getElementById('slider-l2-int'),
      valL2Int: document.getElementById('val-l2-int'),
      sliderL2X: document.getElementById('slider-l2-x'),
      valL2X: document.getElementById('val-l2-x'),
      sliderL2Y: document.getElementById('slider-l2-y'),
      valL2Y: document.getElementById('val-l2-y'),
      sliderL2Z: document.getElementById('slider-l2-z'),
      valL2Z: document.getElementById('val-l2-z'),
      btnGizmo0: document.getElementById('btn-gizmo-0'),
      btnGizmo1: document.getElementById('btn-gizmo-1'),
    };
  }

  _bindEvents() {
    // View mode buttons (Stage 2 read-only)
    this.dom.viewModeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.state.viewMode = Number(btn.dataset.mode);
        this.renderer.setViewMode(this.state.viewMode);
        this.dom.viewModeButtons.forEach((b) => b.classList.toggle('active', b === btn));
        this._updateLegend();
        this._recordZeroStageEvent('View Mode Switch');
      });
    });

    // Priority Render Step controls (Stage 2 read-only)
    this.dom.stepButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const step = btn.dataset.step;
        this.state.renderStep = step;
        const numeric = step === 'all' ? this.state.maxBounces : Number(step);
        this.dom.sliderRenderStep.value = String(numeric);
        this._applyRenderStep();
        this._recordZeroStageEvent(`Priority Step (${step.toUpperCase()})`);
      });
    });

    this.dom.sliderRenderStep.addEventListener('input', () => {
      const val = Number(this.dom.sliderRenderStep.value);
      this.state.renderStep = val >= this.state.maxBounces ? 'all' : String(val);
      this._applyRenderStep();
      this._recordZeroStageEvent(`Priority Step (${this.state.renderStep.toUpperCase()})`);
    });

    this.dom.chkPBRTex.addEventListener('change', () => {
      this.state.usePBRTextures = this.dom.chkPBRTex.checked;
      this.renderer.setUsePBRTextures(this.state.usePBRTextures);
      this._recordZeroStageEvent(`PBR Maps ${this.state.usePBRTextures ? 'ON' : 'OFF'}`);
    });

    this.dom.chkWireframe.addEventListener('change', () => {
      this.state.showWireframe = this.dom.chkWireframe.checked;
      this.renderer.setWireframe(this.state.showWireframe);
    });

    // Algorithm sliders (Stage 1 only)
    this.dom.sliderMaxBounces.addEventListener('input', () => {
      this.state.maxBounces = Number(this.dom.sliderMaxBounces.value);
      this.dom.valMaxBounces.textContent = String(this.state.maxBounces);
      this._syncStepSliderBounds();
      this._scheduleStage1('Max Bounces Changed');
    });

    this.dom.sliderGate1.addEventListener('input', () => {
      this.state.inputRejectionThreshold = Number(this.dom.sliderGate1.value);
      this.dom.valGate1.textContent = this.state.inputRejectionThreshold.toFixed(3);
      this._scheduleStage1('Gate 1 Threshold Changed');
    });

    this.dom.sliderGate2.addEventListener('input', () => {
      this.state.outgoingReachThreshold = Number(this.dom.sliderGate2.value);
      this.dom.valGate2.textContent = this.state.outgoingReachThreshold.toFixed(3);
      this._scheduleStage1('Gate 2 Threshold Changed');
    });

    this.dom.selectSphereMat.addEventListener('change', () => {
      const key = this.dom.selectSphereMat.value;
      const preset = SPHERE_PRESETS[key];
      if (!preset) return;
      this.state.spherePreset = key;
      Object.assign(MATERIALS[3], preset);
      this._scheduleStage1(`Sphere Material: ${preset.name}`);
    });

    this.dom.selectBoxMat.addEventListener('change', () => {
      const key = this.dom.selectBoxMat.value;
      const preset = BOX_PRESETS[key];
      if (!preset) return;
      this.state.boxPreset = key;
      Object.assign(MATERIALS[4], preset);
      this._scheduleStage1(`Box Material: ${preset.name}`);
    });

    // Center Box X/Z (Marks ONLY Movable Matte Box dirty -> Stage 0 + Stage 1)
    const onBoxChange = () => {
      this.state.boxPos.x = Number(this.dom.sliderBoxX.value);
      this.state.boxPos.z = Number(this.dom.sliderBoxZ.value);
      this.dom.valBoxX.textContent = this.state.boxPos.x.toFixed(2);
      this.dom.valBoxZ.textContent = this.state.boxPos.z.toFixed(2);
      this.geometryCache.setObjectPositionXZ(
        'Movable Matte Box',
        this.state.boxPos.x,
        this.state.boxPos.z
      );
      this._scheduleStage1('Center Box Moved (Dirty Object)');
    };
    this.dom.sliderBoxX.addEventListener('input', onBoxChange);
    this.dom.sliderBoxZ.addEventListener('input', onBoxChange);

    // Light 1 & Light 2 controls (Stage 1 only, Stage 0 untouched)
    const bindLight = (idx, colorEl, intEl, intVal, xEl, xVal, yEl, yVal, zEl, zVal, label) => {
      const update = () => {
        const l = this.state.lights[idx];
        l.hex = colorEl.value;
        l.color = hexToLinearRGB(l.hex);
        l.intensity = Number(intEl.value);
        l.position[0] = Number(xEl.value);
        l.position[1] = Number(yEl.value);
        l.position[2] = Number(zEl.value);

        intVal.textContent = l.intensity.toFixed(1);
        xVal.textContent = l.position[0].toFixed(2);
        yVal.textContent = l.position[1].toFixed(2);
        zVal.textContent = l.position[2].toFixed(2);

        this.renderer.updateLightGizmos(this.state.lights);
        this._scheduleStage1(`${label} Modified`);
      };
      colorEl.addEventListener('input', update);
      intEl.addEventListener('input', update);
      xEl.addEventListener('input', update);
      yEl.addEventListener('input', update);
      zEl.addEventListener('input', update);
    };

    bindLight(
      0,
      this.dom.colorL1,
      this.dom.sliderL1Int,
      this.dom.valL1Int,
      this.dom.sliderL1X,
      this.dom.valL1X,
      this.dom.sliderL1Y,
      this.dom.valL1Y,
      this.dom.sliderL1Z,
      this.dom.valL1Z,
      'Light 1'
    );
    bindLight(
      1,
      this.dom.colorL2,
      this.dom.sliderL2Int,
      this.dom.valL2Int,
      this.dom.sliderL2X,
      this.dom.valL2X,
      this.dom.sliderL2Y,
      this.dom.valL2Y,
      this.dom.sliderL2Z,
      this.dom.valL2Z,
      'Light 2'
    );

    // Panel collapse / reset
    this.dom.btnCollapse.addEventListener('click', () => {
      this.dom.panel.classList.add('collapsed');
      this.dom.btnShowPanel.classList.remove('hidden');
      this.renderer.resize();
    });
    this.dom.btnShowPanel.addEventListener('click', () => {
      this.dom.panel.classList.remove('collapsed');
      this.dom.btnShowPanel.classList.add('hidden');
      this.renderer.resize();
    });

    this.dom.btnReset.addEventListener('click', () => {
      this.state = structuredClone(DEFAULT_STATE);
      Object.assign(MATERIALS[3], SPHERE_PRESETS[this.state.spherePreset]);
      Object.assign(MATERIALS[4], BOX_PRESETS[this.state.boxPreset]);
      this.geometryCache.setObjectPositionXZ(
        'Movable Matte Box',
        this.state.boxPos.x,
        this.state.boxPos.z
      );
      this._syncUIFromState();
      this._scheduleStage1('Scene Reset');
    });

    // 3D Light Gizmo toggle buttons
    const toggleLightGizmo = (idx) => {
      const next = this.renderer.activeLightGizmoIndex === idx ? -1 : idx;
      this.renderer.setActiveLightGizmo(next);
      this.dom.btnGizmo0.classList.toggle('active', next === 0);
      this.dom.btnGizmo1.classList.toggle('active', next === 1);
    };
    this.dom.btnGizmo0.addEventListener('click', () => toggleLightGizmo(0));
    this.dom.btnGizmo1.addEventListener('click', () => toggleLightGizmo(1));

    // Click-to-inspect surfel node OR select light gizmo for 3D drag
    const canvas = this.renderer.renderer.domElement;
    let pointerDownPos = null;
    canvas.addEventListener('pointerdown', (e) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    });
    canvas.addEventListener('pointerup', (e) => {
      if (!pointerDownPos) return;
      const moveDist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      pointerDownPos = null;
      if (moveDist > 5) return; // Ignore orbit/transform drag

      // Check if user clicked a Light orb first
      const lightHit = this.renderer.pickLightGizmo(e.clientX, e.clientY);
      if (lightHit >= 0) {
        this.renderer.setActiveLightGizmo(lightHit);
        this.dom.btnGizmo0.classList.toggle('active', lightHit === 0);
        this.dom.btnGizmo1.classList.toggle('active', lightHit === 1);
        return;
      }

      const triID = this.renderer.pickSurfel(e.clientX, e.clientY, this.bvh);
      this._selectedTriID = triID;
      this.renderer.setSelectedTriID(triID);
      this._updateInspector();
    });
  }

  _syncUIFromState() {
    this.dom.surfelCount.textContent = this.geometryCache.triangleCount.toLocaleString();
    this.dom.sliderMaxBounces.value = String(this.state.maxBounces);
    this.dom.valMaxBounces.textContent = String(this.state.maxBounces);
    this.dom.sliderGate1.value = String(this.state.inputRejectionThreshold);
    this.dom.valGate1.textContent = this.state.inputRejectionThreshold.toFixed(3);
    this.dom.sliderGate2.value = String(this.state.outgoingReachThreshold);
    this.dom.valGate2.textContent = this.state.outgoingReachThreshold.toFixed(3);

    this.dom.selectSphereMat.value = this.state.spherePreset;
    this.dom.selectBoxMat.value = this.state.boxPreset;
    this.dom.sliderBoxX.value = String(this.state.boxPos.x);
    this.dom.valBoxX.textContent = this.state.boxPos.x.toFixed(2);
    this.dom.sliderBoxZ.value = String(this.state.boxPos.z);
    this.dom.valBoxZ.textContent = this.state.boxPos.z.toFixed(2);

    const l1 = this.state.lights[0];
    this.dom.colorL1.value = l1.hex;
    this.dom.sliderL1Int.value = String(l1.intensity);
    this.dom.valL1Int.textContent = l1.intensity.toFixed(1);
    this.dom.sliderL1X.value = String(l1.position[0]);
    this.dom.valL1X.textContent = l1.position[0].toFixed(2);
    this.dom.sliderL1Y.value = String(l1.position[1]);
    this.dom.valL1Y.textContent = l1.position[1].toFixed(2);
    this.dom.sliderL1Z.value = String(l1.position[2]);
    this.dom.valL1Z.textContent = l1.position[2].toFixed(2);

    const l2 = this.state.lights[1];
    this.dom.colorL2.value = l2.hex;
    this.dom.sliderL2Int.value = String(l2.intensity);
    this.dom.valL2Int.textContent = l2.intensity.toFixed(1);
    this.dom.sliderL2X.value = String(l2.position[0]);
    this.dom.valL2X.textContent = l2.position[0].toFixed(2);
    this.dom.sliderL2Y.value = String(l2.position[1]);
    this.dom.valL2Y.textContent = l2.position[1].toFixed(2);
    this.dom.sliderL2Z.value = String(l2.position[2]);
    this.dom.valL2Z.textContent = l2.position[2].toFixed(2);

    this.dom.chkPBRTex.checked = this.state.usePBRTextures;
    this.renderer.setUsePBRTextures(this.state.usePBRTextures);
    this.dom.chkWireframe.checked = this.state.showWireframe;
    this.renderer.setWireframe(this.state.showWireframe);

    this.dom.viewModeButtons.forEach((b) =>
      b.classList.toggle('active', Number(b.dataset.mode) === this.state.viewMode)
    );
    this.renderer.setViewMode(this.state.viewMode);

    this._syncStepSliderBounds();
    this._updateLegend();
  }

  _syncStepSliderBounds() {
    this.dom.sliderRenderStep.max = String(this.state.maxBounces);
    const activeVal =
      this.state.renderStep === 'all'
        ? this.state.maxBounces
        : Math.min(Number(this.state.renderStep), this.state.maxBounces);
    this.dom.sliderRenderStep.value = String(activeVal);
    this._applyRenderStep();
  }

  _applyRenderStep() {
    const step = this.state.renderStep;
    const effective = step === 'all' ? this.state.maxBounces : Math.min(Number(step), this.state.maxBounces);
    this.renderer.setRenderMaxLevel(effective);
    this.dom.stepButtons.forEach((b) => {
      b.classList.toggle('active', b.dataset.step === step);
    });
  }

  _onCameraMove() {
    this._recordZeroStageEvent('Camera Orbit / Zoom');
  }

  _onLightGizmoDrag(idx, pos) {
    const l = this.state.lights[idx];
    if (!l) return;
    l.position[0] = pos[0];
    l.position[1] = pos[1];
    l.position[2] = pos[2];

    if (idx === 0) {
      this.dom.sliderL1X.value = pos[0].toFixed(2);
      this.dom.valL1X.textContent = pos[0].toFixed(2);
      this.dom.sliderL1Y.value = pos[1].toFixed(2);
      this.dom.valL1Y.textContent = pos[1].toFixed(2);
      this.dom.sliderL1Z.value = pos[2].toFixed(2);
      this.dom.valL1Z.textContent = pos[2].toFixed(2);
    } else {
      this.dom.sliderL2X.value = pos[0].toFixed(2);
      this.dom.valL2X.textContent = pos[0].toFixed(2);
      this.dom.sliderL2Y.value = pos[1].toFixed(2);
      this.dom.valL2Y.textContent = pos[1].toFixed(2);
      this.dom.sliderL2Z.value = pos[2].toFixed(2);
      this.dom.valL2Z.textContent = pos[2].toFixed(2);
    }

    this._scheduleStage1(`Light ${idx + 1} Dragged (3D Gizmo)`);
  }

  _recordZeroStageEvent(label) {
    this._lastStage0Delta = 0;
    this._lastStage1Delta = 0;
    this.dom.lastEventText.textContent = `${label} (+0 Stage 0, +0 Stage 1)`;
    this.dom.deltaStage0.textContent = '+0';
    this.dom.deltaStage1.textContent = '+0';
    this.dom.deltaStage0.classList.remove('active');
    this.dom.deltaStage1.classList.remove('active');
  }

  _scheduleStage1(reason) {
    this.sceneLightingDirty = true;
    this._pendingTriggerReason = reason;
    if (this._solveScheduled) return;
    this._solveScheduled = true;
    requestAnimationFrame(() => {
      this._solveScheduled = false;
      this._runPipeline(this._pendingTriggerReason);
    });
  }

  _runPipeline(reason) {
    // Stage 0: Dirty-object only
    const s0Result = this.geometryCache.updateDirtyObjects();
    const s0Delta = s0Result.ran ? 1 : 0;

    if (s0Result.ran) {
      this.bvh.build(this.geometryCache, s0Result.updatedObjects);
      this.sceneLightingDirty = true;
    }

    // Stage 1: Dirty-light or dirty-object only
    let s1Delta = 0;
    if (this.sceneLightingDirty) {
      this.solver.solve(this.geometryCache, this.bvh, this.state.lights, {
        maxBounces: this.state.maxBounces,
        inputRejectionThreshold: this.state.inputRejectionThreshold,
        outgoingReachThreshold: this.state.outgoingReachThreshold,
      });
      this.sceneLightingDirty = false;
      s1Delta = 1;

      // Upload Stage 1 cache to Stage 2 GPU textures & priority-ordered buffers
      this.renderer.syncFromCache(this.geometryCache, this.solver, this.state.lights);
    }

    this._lastStage0Delta = s0Delta;
    this._lastStage1Delta = s1Delta;
    this._updateTelemetry(reason, s0Delta, s1Delta);
    this._updateInspector();
  }

  _updateTelemetry(reason, s0Delta, s1Delta) {
    const st = this.solver.stats;
    this.dom.statStage0.textContent = String(this.geometryCache.stage0Runs);
    this.dom.statStage1.textContent = String(this.solver.stage1Runs);
    this.dom.deltaStage0.textContent = `+${s0Delta}`;
    this.dom.deltaStage1.textContent = `+${s1Delta}`;
    this.dom.deltaStage0.classList.toggle('active', s0Delta > 0);
    this.dom.deltaStage1.classList.toggle('active', s1Delta > 0);

    this.dom.lastEventText.textContent = `${reason} (+${s0Delta} Stage 0, +${s1Delta} Stage 1)`;

    this.dom.statGate1.textContent = st.raysPrunedGate1.toLocaleString();
    this.dom.statGate2.textContent = st.raysPrunedGate2.toLocaleString();
    this.dom.statCycles.textContent = st.cyclesBlocked.toLocaleString();
    this.dom.statLate.textContent = st.lateIntegrations.toLocaleString();
    this.dom.statSolveMs.textContent = `${st.solveTimeMs.toFixed(1)} ms`;

    const N = this.geometryCache.triangleCount || 1;
    const p = st.pinnedPerLevel;
    this.dom.barL1.style.width = `${(p[1] / N) * 100}%`;
    this.dom.barL2.style.width = `${(p[2] / N) * 100}%`;
    this.dom.barL3.style.width = `${(p[3] / N) * 100}%`;
    this.dom.barL4.style.width = `${(p[4] / N) * 100}%`;
    this.dom.barL0.style.width = `${(st.unlitCount / N) * 100}%`;

    this.dom.pinnedCounts.textContent = `L1: ${p[1]} · L2: ${p[2]} · L3: ${p[3]}${
      this.state.maxBounces >= 4 ? ` · L4: ${p[4]}` : ''
    } · Unlit: ${st.unlitCount}`;
  }

  _updateLegend() {
    const mode = this.state.viewMode;
    const item = (color, text) =>
      `<div class="legend-item"><span class="swatch" style="background:${color}"></span><span>${text}</span></div>`;

    if (mode === VIEW_MODES.FINAL_COMBINED) {
      this.dom.legendTitle.textContent = '1. Final Combined Shading';
      this.dom.legendBody.innerHTML =
        item('#e2e8f0', 'Cached Multi-Bounce Diffuse GI') +
        item('#ffdba8', 'View-Dependent Specular (outRays)') +
        item('#38bdf8', 'ACES Filmic + sRGB');
    } else if (mode === VIEW_MODES.PRIORITY_MAP) {
      this.dom.legendTitle.textContent = '2. Priority Level Color Map';
      this.dom.legendBody.innerHTML =
        item('#f5c542', 'Level 1 (Direct)') +
        item('#22d3ee', 'Level 2 (Bounce 1)') +
        item('#e845c9', 'Level 3 (Bounce 2)') +
        item('#a78bfa', 'Level 4') +
        item('#262930', 'Unlit / Filtered');
    } else if (mode === VIEW_MODES.MULTI_HIT_MERGE) {
      this.dom.legendTitle.textContent = '3. Multi-Hit Merge Map';
      this.dom.legendBody.innerHTML =
        item('#334155', '1 Hit (Single)') +
        item('#0ea5e9', '2–3 Same-Level Hits') +
        item('#10b981', '4+ Branch Merge') +
        item('#fb923c', 'Late Deeper-Level Merge');
    } else if (mode === VIEW_MODES.PRUNING_HEATMAP) {
      this.dom.legendTitle.textContent = '4. Gate 1 & Cycle Pruning Heatmap';
      this.dom.legendBody.innerHTML =
        item('#161b26', '0 Pruned') +
        item('#facc15', 'Gate 1 Pruned (Med)') +
        item('#ef4444', 'Gate 1 Pruned (High)') +
        item('#c084fc', 'Cycle Guard Blocked');
    } else {
      this.dom.legendTitle.textContent = '5. 3D Priority Tree Branches';
      this.dom.legendBody.innerHTML =
        item('#f5c542', 'Level 1 Rays') +
        item('#22d3ee', 'Level 2 Branches') +
        item('#e845c9', 'Level 3 Branches') +
        item('#a78bfa', 'Level 4 Branches');
    }
  }

  _updateInspector() {
    const id = this._selectedTriID;
    if (id < 0 || id >= this.geometryCache.triangleCount) {
      this.dom.inspectorBody.innerHTML = `<p class="muted">Click any triangle in the Cornell Box to inspect its pinned <code>SurfaceLightCache[i]</code> node.</p>`;
      return;
    }

    const node = this.solver.surfaceLightCache[id];
    const objId = this.geometryCache.objectID[id];
    const objName = this.geometryCache.objects[objId]?.name || 'Surface';
    const mat = MATERIALS[this.geometryCache.materialID[id]];
    const c = node.integratedColor;

    this.dom.inspectorBody.innerHTML = `
      <div class="inspector-kv">
        <span class="k">Surfel ID / Object</span><span class="v">#${id} · ${objName}</span>
        <span class="k">Material</span><span class="v">${mat.name} (r=${mat.roughness}, m=${mat.metallic})</span>
        <span class="k">Pinned Priority Level</span><span class="v">${node.priorityLevel || '0 (Unlit)'}</span>
        <span class="k">hasEmitted</span><span class="v">${node.hasEmitted}</span>
        <span class="k">incomingHits / Late</span><span class="v">${node.incomingHits.length} (${node.lateIntegrations} late)</span>
        <span class="k">cached outRays</span><span class="v">${node.outRays.length}</span>
        <span class="k">integratedColor</span><span class="v">[${c[0].toFixed(2)}, ${c[1].toFixed(2)}, ${c[2].toFixed(2)}]</span>
        <span class="k">Pruned (Gate1 / Gate2 / Cycle)</span><span class="v">${node.prunedGate1} / ${node.prunedGate2} / ${node.prunedCycles}</span>
      </div>
    `;
  }

  _startRenderLoop() {
    const tick = () => {
      requestAnimationFrame(tick);
      this.renderer.render();
    };
    requestAnimationFrame(tick);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__bounceTreeApp = new BounceTreeApp();
});
