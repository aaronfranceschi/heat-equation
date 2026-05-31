/**
 * 2D Heat Diffusion Demo — client application
 */

const CMAP = [
  [0.0, [10, 31, 77]],
  [0.08, [14, 79, 173]],
  [0.15, [8, 145, 178]],
  [0.22, [22, 163, 74]],
  [0.31, [202, 138, 4]],
  [0.375, [234, 88, 12]],
  [0.45, [220, 45, 18]],
  [0.625, [200, 32, 24]],
  [1.0, [185, 28, 28]],
];

const BG = [7, 20, 40];
/** Fixed colorbar and heatmap scale (°C). */
const COLORBAR_MAX = 160;

/** Demo-scale diffusivity presets (slider value = rate × 1000). */
const MATERIAL_PRESETS = [
  { id: "wood", label: "Wood (slow)", slider: 15 },
  { id: "concrete", label: "Concrete", slider: 35 },
  { id: "water", label: "Water", slider: 55 },
  { id: "steel", label: "Steel", slider: 100 },
  { id: "copper", label: "Copper (fast)", slider: 130 },
  { id: "custom", label: "Custom", slider: null },
];

const FIELDS = [
  {
    id: "grid-size",
    label: "Grid Resolution",
    icon: "grid",
    min: 20,
    max: 80,
    step: 10,
    value: 60,
    decimals: 0,
  },
  {
    id: "peak-temp",
    label: "Peak Temperature",
    icon: "thermo",
    min: 0,
    max: 160,
    step: 5,
    value: 100,
    decimals: 0,
  },
];

const ICONS = {
  grid: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></svg>',
  target: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/></svg>',
  thermo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 14.76V3.5a2 2 0 0 0-4 0v11.26a4 4 0 1 0 4 0z"/></svg>',
  wave: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12c2-3 4-3 6 0s4 3 6 0 4-3 6 0"/></svg>',
  ruler: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 8h18M6 8v4M10 8v2M14 8v4M18 8v2"/></svg>',
};

const state = {
  frames: [],
  times: [],
  totalTime: 0,
  nx: 0,
  ny: 0,
  frameIdx: 0,
  playing: false,
  timer: null,
  hasResult: false,
};

const els = {
  controlsRoot: document.getElementById("controls-root"),
  canvas: document.getElementById("heatmap"),
  btnRun: document.getElementById("btn-run"),
  timeline: document.getElementById("timeline"),
  timeReadout: document.getElementById("time-readout"),
  gridReadout: document.getElementById("grid-readout"),
  tempReadout: document.getElementById("temp-readout"),
  loading: document.getElementById("loading"),
  toast: document.getElementById("toast"),
};

const ctx = els.canvas.getContext("2d");

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/** Below this resolution, render sharp pixels so coarse grids look blocky without overlay lines. */
const PIXELATED_GRID_THRESHOLD = 80;
/** Match heat2d_solver.demo_config.GAUSSIAN_SIGMA */
const GAUSSIAN_SIGMA = 0.15;

/** Fixed color scale for heatmap (does not follow peak temperature slider). */
function colorScaleMax() {
  return COLORBAR_MAX;
}

function updateColorScale() {
  const tickTop = document.getElementById("tick-100");
  const tick75 = document.getElementById("tick-75");
  const tick50 = document.getElementById("tick-50");
  const tick25 = document.getElementById("tick-25");
  if (tickTop) tickTop.textContent = String(COLORBAR_MAX);
  if (tick75) tick75.textContent = String(Math.round(COLORBAR_MAX * 0.75));
  if (tick50) tick50.textContent = String(Math.round(COLORBAR_MAX * 0.5));
  if (tick25) tick25.textContent = String(Math.round(COLORBAR_MAX * 0.25));
}

function tempColor(value, vmax) {
  const t = Math.max(0, Math.min(1, value / vmax));
  for (let i = 0; i < CMAP.length - 1; i++) {
    const [t0, c0] = CMAP[i];
    const [t1, c1] = CMAP[i + 1];
    if (t >= t0 && t <= t1) {
      const u = (t - t0) / (t1 - t0);
      return [
        Math.round(lerp(c0[0], c1[0], u)),
        Math.round(lerp(c0[1], c1[1], u)),
        Math.round(lerp(c0[2], c1[2], u)),
      ];
    }
  }
  return CMAP[CMAP.length - 1][1];
}

function resizeCanvas() {
  const parent = els.canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const w = parent.clientWidth;
  const h = parent.clientHeight;
  els.canvas.width = Math.floor(w * dpr);
  els.canvas.height = Math.floor(h * dpr);
  els.canvas.style.width = `${w}px`;
  els.canvas.style.height = `${h}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function renderFrame(frame, nx, ny, vmax) {
  if (!frame?.length) return;
  resizeCanvas();
  const w = els.canvas.parentElement.clientWidth;
  const h = els.canvas.parentElement.clientHeight;

  const off = document.createElement("canvas");
  off.width = nx;
  off.height = ny;
  const octx = off.getContext("2d");
  const img = octx.createImageData(nx, ny);

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const rgb = tempColor(frame[i][ny - 1 - j], vmax);
      const p = (j * nx + i) * 4;
      img.data[p] = rgb[0];
      img.data[p + 1] = rgb[1];
      img.data[p + 2] = rgb[2];
      img.data[p + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  ctx.fillStyle = `rgb(${BG.join(",")})`;
  ctx.fillRect(0, 0, w, h);
  const pixelated = Math.max(nx, ny) <= PIXELATED_GRID_THRESHOLD;
  ctx.imageSmoothingEnabled = !pixelated;
  if (!pixelated) ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, w, h);
}

function updateGridReadout(nx, ny) {
  if (!els.gridReadout) return;
  state.nx = nx;
  state.ny = ny;
  const cells = nx * ny;
  els.gridReadout.textContent = `${nx} × ${ny} (${cells.toLocaleString()} cells)`;
}

function setSliderFill(slider) {
  const min = Number(slider.min);
  const max = Number(slider.max);
  const pct = ((Number(slider.value) - min) / (max - min)) * 100;
  slider.style.setProperty("--pct", `${pct}%`);
}

function fieldRow(field) {
  const display = field.display || ((v) => String(v));
  return `
    <div class="control-group">
      <label>${ICONS[field.icon]}${field.label}</label>
      ${field.hint ? `<p class="control-hint">${field.hint}</p>` : ""}
      <div class="control-row">
        <input type="range" id="${field.id}" class="control-slider" min="${field.min}" max="${field.max}" step="${field.step}" value="${field.value}" />
        <input type="text" id="${field.id}-num" class="num-box" value="${display(field.value)}" />
      </div>
    </div>`;
}

function buildControls() {
  let html = fieldRow(FIELDS[0]);

  html += `
    <div class="control-group">
      <label>${ICONS.target}Heat Source Position</label>
      <div class="axis-sliders-stacked">
        <div class="axis-slider-row">
          <span class="axis-label">X</span>
          <input type="range" id="heat-x" class="control-slider" min="0" max="1" step="0.01" value="0.5" />
        </div>
        <div class="axis-slider-row">
          <span class="axis-label">Y</span>
          <input type="range" id="heat-y" class="control-slider" min="0" max="1" step="0.01" value="0.5" />
        </div>
      </div>
    </div>`;

  html += fieldRow(FIELDS[1]);

  html += `
    <div class="control-group">
      <label>${ICONS.wave}Material / Diffusion Rate</label>
      <select id="material-preset" class="select-box">
        ${MATERIAL_PRESETS.map((p) => `<option value="${p.id}"${p.id === "steel" ? " selected" : ""}>${p.label}</option>`).join("")}
      </select>
      <div class="control-row">
        <input type="range" id="diffusion" class="control-slider" min="1" max="150" step="1" value="100" />
        <input type="text" id="diffusion-num" class="num-box" value="0.10" />
      </div>
    </div>`;

  html += `
    <div class="control-group">
      <label>${ICONS.ruler}Boundary Condition</label>
      <select id="boundary" class="select-box">
        <option>Fixed Temperature (Cold)</option>
        <option>Insulated Edges</option>
        <option>Periodic (Wrapping)</option>
      </select>
    </div>`;

  els.controlsRoot.innerHTML = html;
}

function bindField(sliderId, numId, { min, max, step, decimals, display, parse }) {
  const slider = document.getElementById(sliderId);
  const num = document.getElementById(numId);
  const fmt = display || ((v) => Number(v).toFixed(decimals ?? 0));

  const syncFromSlider = () => {
    num.value = fmt(slider.value);
    setSliderFill(slider);
    schedulePreview();
  };

  const syncFromNum = () => {
    let v = parse ? parse(num.value) : parseFloat(num.value);
    v = Math.max(min, Math.min(max, v));
    slider.value = v;
    num.value = fmt(v);
    setSliderFill(slider);
    schedulePreview();
  };

  slider.addEventListener("input", syncFromSlider);
  num.addEventListener("change", syncFromNum);
  setSliderFill(slider);
}

function diffusionRate() {
  return Number(document.getElementById("diffusion").value) / 1000;
}

function syncMaterialPresetFromSlider() {
  const slider = Number(document.getElementById("diffusion").value);
  const preset = MATERIAL_PRESETS.find((p) => p.slider === slider);
  document.getElementById("material-preset").value = preset?.id ?? "custom";
}

function bindHeatAxis(sliderId) {
  const slider = document.getElementById(sliderId);
  slider.addEventListener("input", () => {
    setSliderFill(slider);
    renderLocalPreview();
  });
  setSliderFill(slider);
}

function bindDiffusionControls() {
  const slider = document.getElementById("diffusion");
  const num = document.getElementById("diffusion-num");
  const preset = document.getElementById("material-preset");
  const fmt = (v) => (Number(v) / 1000).toFixed(2);

  const syncFromSlider = () => {
    num.value = fmt(slider.value);
    setSliderFill(slider);
    syncMaterialPresetFromSlider();
    schedulePreview();
  };

  const syncFromNum = () => {
    let v = Math.round(parseFloat(num.value) * 1000);
    v = Math.max(1, Math.min(150, v));
    slider.value = v;
    num.value = fmt(v);
    setSliderFill(slider);
    syncMaterialPresetFromSlider();
    schedulePreview();
  };

  preset.addEventListener("change", () => {
    const choice = MATERIAL_PRESETS.find((p) => p.id === preset.value);
    if (choice?.slider != null) {
      slider.value = choice.slider;
      num.value = fmt(choice.slider);
      setSliderFill(slider);
    }
    schedulePreview();
  });

  slider.addEventListener("input", syncFromSlider);
  num.addEventListener("change", syncFromNum);
  setSliderFill(slider);
}

function getParams() {
  return {
    grid_size: Number(document.getElementById("grid-size").value),
    heat_x: Number(document.getElementById("heat-x").value),
    heat_y: Number(document.getElementById("heat-y").value),
    peak_temperature: Number(document.getElementById("peak-temp").value),
    diffusion_rate: diffusionRate(),
    boundary: document.getElementById("boundary").value,
  };
}

function buildLocalGaussian(nx, ny) {
  const heatX = Number(document.getElementById("heat-x")?.value ?? 0.5);
  const heatY = Number(document.getElementById("heat-y")?.value ?? 0.5);
  const peak = Number(document.getElementById("peak-temp")?.value ?? 100);
  const width = 1.0;
  const height = 1.0;
  const sigma = GAUSSIAN_SIGMA * Math.min(width, height);
  const cx = heatX * width;
  const cy = heatY * height;
  const dx = nx > 1 ? width / (nx - 1) : width;
  const dy = ny > 1 ? height / (ny - 1) : height;
  const inv2sig2 = 1 / (2 * sigma * sigma);
  const frame = [];
  for (let i = 0; i < nx; i++) {
    const x = i * dx;
    const row = [];
    for (let j = 0; j < ny; j++) {
      const y = j * dy;
      const dist2 = (x - cx) ** 2 + (y - cy) ** 2;
      row.push(peak * Math.exp(-dist2 * inv2sig2));
    }
    frame.push(row);
  }
  return frame;
}

function renderLocalPreview() {
  stopPlay();
  state.hasResult = false;
  const nx = Number(document.getElementById("grid-size")?.value) || 60;
  const ny = nx;
  state.frames = [buildLocalGaussian(nx, ny)];
  state.times = [0];
  state.frameIdx = 0;
  updateGridReadout(nx, ny);
  showFrame(0);
}

function schedulePreview() {
  updateColorScale();
  renderLocalPreview();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(fetchPreviewMeta, 300);
}

async function fetchPreviewMeta() {
  try {
    const res = await fetch("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getParams()),
    });
    if (!res.ok) return;
    const data = await res.json();
    state.totalTime = data.total_time ?? 0;
    updateTimeReadout();
  } catch {
    /* offline */
  }
}

function framePeakTemp(frame) {
  if (!frame?.length) return 0;
  let max = 0;
  for (let i = 0; i < frame.length; i++) {
    for (let j = 0; j < frame[i].length; j++) {
      if (frame[i][j] > max) max = frame[i][j];
    }
  }
  return max;
}

function updateTempReadout() {
  if (!els.tempReadout) return;
  const peak = framePeakTemp(state.frames[state.frameIdx]);
  els.tempReadout.textContent = `Temperature ${peak.toFixed(1)}°C`;
}

function updateTimeReadout() {
  const total = state.hasResult
    ? (state.times.at(-1) ?? state.totalTime ?? 0)
    : (state.totalTime ?? 0);
  const current = state.times[state.frameIdx] ?? 0;
  els.timeReadout.textContent = `${current.toFixed(1)}/${total.toFixed(1)}s`;
}

function updatePlaybackReadout() {
  updateTimeReadout();
  updateTempReadout();
}

function updateTimeline() {
  const max = Math.max(0, state.frames.length - 1);
  els.timeline.max = max;
  els.timeline.value = state.frameIdx;
  const pct = max > 0 ? (state.frameIdx / max) * 100 : 0;
  els.timeline.style.setProperty("--pct", `${pct}%`);
  updatePlaybackReadout();
}

function showFrame(idx) {
  if (!state.frames.length) return;
  state.frameIdx = Math.max(0, Math.min(idx, state.frames.length - 1));
  const nx = state.frames[0].length;
  const ny = state.frames[0][0].length;
  renderFrame(state.frames[state.frameIdx], nx, ny, colorScaleMax());
  updateGridReadout(nx, ny);
  updateTimeline();
}

function stopPlay() {
  state.playing = false;
  if (state.timer) {
    clearTimeout(state.timer);
    state.timer = null;
  }
}

/** Slow-motion factor applied to real simulation timestamps during playback. */
const PLAYBACK_SLOWMO = 1.4;

function startPlay() {
  if (state.frames.length < 2) return;
  state.playing = true;

  const advance = () => {
    if (!state.playing || state.frameIdx >= state.frames.length - 1) {
      stopPlay();
      return;
    }
    const nextIdx = state.frameIdx + 1;
    const dtPhys = Math.max(1e-6, (state.times[nextIdx] ?? 0) - (state.times[state.frameIdx] ?? 0));
    const delayMs = Math.max(60, dtPhys * PLAYBACK_SLOWMO * 1000);
    state.timer = setTimeout(() => {
      showFrame(nextIdx);
      advance();
    }, delayMs);
  };

  advance();
}

function toast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.remove("hidden");
  setTimeout(() => els.toast.classList.add("hidden"), 3000);
}

function setLoading(on) {
  els.loading.classList.toggle("hidden", !on);
  els.btnRun.disabled = on;
}

let previewTimer = null;

async function fetchPreview() {
  renderLocalPreview();
  await fetchPreviewMeta();
}

async function runSimulation(options = {}) {
  const { silent = false } = options;
  stopPlay();
  if (!silent) setLoading(true);
  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getParams()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Simulation failed");
    state.frames = data.frames;
    state.times = data.times;
    state.hasResult = true;
    state.totalTime = data.total_time ?? state.times.at(-1) ?? 0;

    showFrame(0);
    if (!silent) {
      toast("Simulation complete");
      startPlay();
    }
  } catch (err) {
    if (!silent) toast(err.message || "Simulation failed");
  } finally {
    if (!silent) setLoading(false);
  }
}

function init() {
  buildControls();

  bindField("grid-size", "grid-size-num", { min: 20, max: 80, step: 10, decimals: 0 });
  bindHeatAxis("heat-x");
  bindHeatAxis("heat-y");
  bindField("peak-temp", "peak-temp-num", { min: 0, max: 160, step: 5, decimals: 0 });
  bindDiffusionControls();

  document.getElementById("boundary").addEventListener("change", schedulePreview);

  els.btnRun.addEventListener("click", runSimulation);
  els.timeline.addEventListener("input", () => {
    stopPlay();
    showFrame(Number(els.timeline.value));
  });

  window.addEventListener("resize", () => {
    if (state.frames.length) showFrame(state.frameIdx);
  });

  updateColorScale();
  fetchPreview();
}

init();
