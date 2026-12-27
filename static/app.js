/* SVD Reality Engine — Interactive Frontend Controller */

const state = {
  sessionId: "lab-" + Math.random().toString(36).slice(2, 10),
  sampleId: "architecture",
  meta: null,
  shape: { height: 192, width: 256, channels: 3, max_rank: 192 },
  mode: "complete", // complete | compress | layers
  tool: "brush", // none | brush | box
  view: "split", // damaged | split | reconstructed | error | original
  splitPos: 0.5,
  splitBase: "damaged", // damaged | original
  showMask: true,
  algorithm: "soft_impute",
  compressSource: "original",
  layerShowCumulative: true,
  layerAnimTimer: null,
  rank: 12,
  layerIndex: 1,

  // Images (data URLs)
  originalImg: "",
  damagedImg: "",
  reconstructedImg: "",
  errorMapImg: "",
  maskOverlayImg: "",
  layerSingleImg: "",
  layerCumImg: "",

  // Telemetry & spectra
  truthSpectrum: null,
  damagedSpectrum: null,
  tradeoffCurve: [],
  convergenceHistory: [],
  lastMetrics: null,
  lastObservedPct: 100,

  // Damage parameters
  damage: {
    keep_pct: 100,
    gaussian_noise: 0,
    salt_pepper: 0,
    scanlines: 0,
    cloud_blobs: 0,
    redaction_bars: 0,
    blocks: [],
    seed: 42,
  },

  // Drawing canvas state
  isDrawing: false,
  hasBrushMask: false,
  boxStart: null,
  lastDrawPt: null,

  // Streaming controller
  streamAbort: null,
  isStreaming: false,
  rankReqToken: 0,
  damageTimer: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2400) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), ms);
}

// ---------------------------------------------------------------------------
// Initialization & Sample Loading
// ---------------------------------------------------------------------------

function updateSliderFill(el) {
  if (!el) return;
  const min = Number(el.min || 0);
  const max = Number(el.max || 100);
  const val = Number(el.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  el.style.setProperty("--fill", `${Math.max(0, Math.min(100, pct)).toFixed(2)}%`);
}

function updateAllSliderFills() {
  document.querySelectorAll('input[type="range"]').forEach(updateSliderFill);
}

async function init() {
  bindUI();
  document.querySelectorAll('input[type="range"]').forEach((el) => {
    el.addEventListener("input", () => updateSliderFill(el));
    updateSliderFill(el);
  });
  await loadSampleCatalog();
  await loadSample("architecture", false);
  // Start with a subtle visual teaser: keep Brutalist Pavilion clean initially
  // and let user click "5% Reality" or paint right away!
  updateViewport();
  resizeDrawCanvas();
  updateAllSliderFills();
  window.addEventListener("resize", resizeDrawCanvas);
}

async function loadSampleCatalog() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  const bar = $("samplesBar");
  bar.innerHTML = "";
  for (const s of data.samples) {
    const btn = document.createElement("button");
    btn.className = "sample-card";
    btn.dataset.sampleId = s.id;
    btn.innerHTML = `
      <img class="sample-thumb" src="${s.thumbnail}" alt="${s.name}" />
      <div class="sample-meta">
        <div class="sample-name">${s.name}</div>
        <div class="sample-cat">${s.category}</div>
      </div>
    `;
    btn.addEventListener("click", () => loadSample(s.id, true));
    bar.appendChild(btn);
  }
}

async function loadSample(sampleId, notify = false) {
  cancelStream();
  stopLayerAnim();
  const res = await fetch("/api/load-sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.sessionId, sample_id: sampleId }),
  });
  const data = await res.json();
  applySessionPayload(data);
  if (notify) showToast(`Loaded ${data.meta.name}`);
}

function applySessionPayload(data) {
  state.sampleId = data.sample_id;
  state.meta = data.meta;
  state.shape = data.shape;
  state.originalImg = data.original_image;
  state.damagedImg = data.damaged_image;
  state.reconstructedImg = data.original_image;
  state.maskOverlayImg = data.mask_overlay;
  state.errorMapImg = "";
  state.truthSpectrum = data.truth_spectrum;
  state.damagedSpectrum = data.damaged_spectrum;
  state.tradeoffCurve = data.tradeoff_curve || [];
  state.lastObservedPct = 100;
  state.convergenceHistory = [];
  state.hasReconstructed = false;
  clearTimeout(state.damageTimer);

  // Reset damage UI
  state.damage = {
    keep_pct: 100,
    gaussian_noise: 0,
    salt_pepper: 0,
    scanlines: 0,
    cloud_blobs: 0,
    redaction_bars: 0,
    blocks: [],
    seed: 42,
  };
  clearBrushCanvas();
  syncDamageControls();

  // Set slider ranges
  const maxR = data.shape.max_rank;
  state.rank = Math.min(data.recommended_rank || 16, maxR);
  $("rankSlider").max = maxR;
  $("rankSlider").value = state.rank;
  $("solverRank").max = Math.min(80, maxR);
  $("solverRank").value = Math.min(state.rank + 4, Math.min(80, maxR));
  $("solverRankVal").textContent = $("solverRank").value;
  $("layerSlider").max = Math.min(80, maxR);
  $("layerSlider").value = 1;
  state.layerIndex = 1;

  // Highlight active sample card
  document.querySelectorAll(".sample-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.sampleId === data.sample_id);
  });

  $("sampleDescLine").textContent = data.meta.description || "";
  $("statusText").innerHTML = `Ready — <strong>${data.meta.name}</strong> (${data.shape.height}×${data.shape.width}×${data.shape.channels})`;
  $("iterTelemetry").textContent = `Rank ${state.rank} • Full observed • GD* = ${data.truth_spectrum.gavish_donoho.optimal_rank}`;
  $("rankScrubVal").textContent = `k = ${state.rank} / ${maxR}`;
  $("progressFill").style.width = "0%";
  state.lastMetrics = { psnr: 99.9, ssim: 1.0, rmse: 0.0, accuracy_pct: 100.0 };
  updateKPIs(state.lastMetrics, {
    observed_pct: 100.0,
    energy_pct: 100.0,
    rank: maxR,
  });

  // Update charts & rank comparison
  renderAllCharts();
  refreshMathTab();
  refreshCompareGrid();
  refreshMatrixEntries();
  updateAllSliderFills();
  if (state.mode === "compress") {
    fetchRank(state.rank);
  } else if (state.mode === "layers") {
    fetchEigenLayer(1);
  } else {
    updateViewport();
  }
  resizeDrawCanvas();
}

// ---------------------------------------------------------------------------
// Image Upload
// ---------------------------------------------------------------------------

async function handleUpload(file) {
  if (!file) return;
  cancelStream();
  stopLayerAnim();
  clearTimeout(state.damageTimer);
  // Rotate sessionId on every new upload so no warm container can ever serve a previous upload!
  state.sessionId = "lab-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now().toString(36);
  state.rankReqToken++;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("session_id", state.sessionId);
  fd.append("max_dim", "240");
  showToast("Decomposing uploaded image…");
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    showToast(err.detail || "Upload failed");
    return;
  }
  const data = await res.json();
  applySessionPayload(data);
  showToast(`Uploaded ${file.name} (${data.shape.width}×${data.shape.height})`);
}

// ---------------------------------------------------------------------------
// Viewport Rendering & Split Slider
// ---------------------------------------------------------------------------

function updateViewport() {
  const baseImg = $("baseImg");
  const splitTopWrap = $("splitTopWrap");
  const splitLeftImg = $("splitLeftImg");
  const maskImg = $("maskImg");
  const splitHandle = $("splitHandle");
  const badgeLeft = $("badgeLeft");
  const badgeRight = $("badgeRight");
  const badgeCenter = $("badgeCenter");

  const reconSrc =
    state.mode === "layers"
      ? state.layerShowCumulative
        ? state.layerCumImg || state.reconstructedImg || state.originalImg
        : state.layerSingleImg || state.originalImg
      : state.reconstructedImg || state.originalImg;

  const leftSrc = state.splitBase === "original" ? state.originalImg : state.damagedImg;
  const leftLabel = state.splitBase === "original" ? "Original Truth" : "Damaged Input";
  const rightLabel =
    state.mode === "layers"
      ? state.layerShowCumulative
        ? `Sum 1..${state.layerIndex}`
        : `Mode σ${state.layerIndex}`
      : state.mode === "compress"
      ? `Rank-${state.rank} SVD`
      : state.hasReconstructed
      ? "SVD Reconstructed"
      : "Original (click Reconstruct)";

  const showMaskHere =
    state.showMask &&
    state.lastObservedPct < 99.95 &&
    (state.view === "damaged" || (state.view === "split" && state.splitBase === "damaged"));

  maskImg.src = state.maskOverlayImg || "";
  maskImg.style.display = showMaskHere ? "block" : "none";

  // Keep mask clipped to left side when in split view
  if (state.view === "split" && showMaskHere) {
    maskImg.style.clipPath = `inset(0 ${(1 - state.splitPos) * 100}% 0 0)`;
  } else {
    maskImg.style.clipPath = "none";
  }

  if (state.view === "split") {
    baseImg.src = reconSrc;
    splitLeftImg.src = leftSrc;
    splitTopWrap.style.display = "block";
    splitTopWrap.style.clipPath = `inset(0 ${(1 - state.splitPos) * 100}% 0 0)`;
    splitHandle.classList.add("visible");
    splitHandle.style.left = `${state.splitPos * 100}%`;
    badgeLeft.classList.remove("hidden");
    badgeRight.classList.remove("hidden");
    badgeCenter.classList.add("hidden");
    badgeLeft.textContent = leftLabel;
    badgeRight.textContent = rightLabel;
  } else {
    splitTopWrap.style.display = "none";
    splitHandle.classList.remove("visible");
    badgeLeft.classList.add("hidden");
    badgeRight.classList.add("hidden");
    badgeCenter.classList.remove("hidden");

    if (state.view === "damaged") {
      baseImg.src = state.damagedImg;
      badgeCenter.textContent = `Damaged (${state.lastObservedPct.toFixed(1)}% kept)`;
    } else if (state.view === "original") {
      baseImg.src = state.originalImg;
      badgeCenter.textContent = "Original Ground Truth";
    } else if (state.view === "error") {
      baseImg.src = state.errorMapImg || state.reconstructedImg || state.originalImg;
      badgeCenter.textContent = "Absolute Error Heatmap (|Truth − Est|)";
    } else {
      baseImg.src = reconSrc;
      badgeCenter.textContent = rightLabel;
    }
  }

  // Brush canvas interactivity
  const canDraw = state.mode === "complete" && state.tool !== "none";
  $("drawCanvas").classList.toggle("active", canDraw);
  $("brushHint").classList.toggle("visible", canDraw);
  $("brushHint").textContent =
    state.tool === "brush"
      ? "Drag on image to erase pixels • Switch to Inspect to slide split view"
      : "Drag rectangle on image to cut out a section • Switch to Inspect to slide split view";
}

function getImageRectInViewport() {
  const vp = $("viewport").getBoundingClientRect();
  const iw = state.shape.width || 256;
  const ih = state.shape.height || 192;
  const scale = Math.min(vp.width / iw, vp.height / ih);
  const w = iw * scale;
  const h = ih * scale;
  const left = (vp.width - w) / 2;
  const top = (vp.height - h) / 2;
  return { left, top, w, h, vpW: vp.width, vpH: vp.height, scale };
}

function resizeDrawCanvas() {
  const canvas = $("drawCanvas");
  const iw = state.shape.width || 256;
  const ih = state.shape.height || 192;
  if (canvas.width !== iw || canvas.height !== ih) {
    canvas.width = iw;
    canvas.height = ih;
  }
}

function clearBrushCanvas() {
  const canvas = $("drawCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  state.hasBrushMask = false;
}

function eventToMatrixCoords(ev) {
  const vp = $("viewport").getBoundingClientRect();
  const rect = getImageRectInViewport();
  const px = ev.clientX - vp.left;
  const py = ev.clientY - vp.top;
  const x = ((px - rect.left) / rect.w) * state.shape.width;
  const y = ((py - rect.top) / rect.h) * state.shape.height;
  return {
    x: Math.max(0, Math.min(state.shape.width, x)),
    y: Math.max(0, Math.min(state.shape.height, y)),
    nx: Math.max(0, Math.min(1, (px - rect.left) / rect.w)),
    ny: Math.max(0, Math.min(1, (py - rect.top) / rect.h)),
  };
}

function drawBrushSegment(p0, p1) {
  const canvas = $("drawCanvas");
  const ctx = canvas.getContext("2d");
  const radius = Number($("brushSize").value) * (state.shape.width / 256);
  ctx.save();
  ctx.strokeStyle = "rgba(251, 113, 133, 0.85)";
  ctx.fillStyle = "rgba(251, 113, 133, 0.85)";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(2, radius);
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.stroke();
  ctx.restore();
  state.hasBrushMask = true;
}

// ---------------------------------------------------------------------------
// Damage API
// ---------------------------------------------------------------------------

function syncDamageControls() {
  $("keepPct").value = state.damage.keep_pct;
  $("keepPctVal").textContent = `${state.damage.keep_pct}%`;
  document.querySelectorAll("[data-keep]").forEach((c) => {
    c.classList.toggle("active", Number(c.dataset.keep) === Number(state.damage.keep_pct));
  });
  $("gaussNoise").value = Math.round(state.damage.gaussian_noise * 100);
  $("gaussVal").textContent = state.damage.gaussian_noise.toFixed(2);
  $("spNoise").value = Math.round(state.damage.salt_pepper * 100);
  $("spVal").textContent = `${Math.round(state.damage.salt_pepper * 100)}%`;
  $("structLossVal").textContent = `${state.damage.scanlines} / ${state.damage.cloud_blobs} / ${state.damage.redaction_bars}`;
  updateAllSliderFills();
}

function scheduleDamage(delay = 90) {
  clearTimeout(state.damageTimer);
  state.damageTimer = setTimeout(() => applyDamageNow(), delay);
}

async function applyDamageNow() {
  const canvas = $("drawCanvas");
  const customMaskPng = state.hasBrushMask ? canvas.toDataURL("image/png") : null;
  const reqSampleId = state.sampleId;

  const res = await fetch("/api/damage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      sample_id: reqSampleId,
      truth_image_png: reqSampleId === "upload" ? state.originalImg : null,
      keep_pct: Number(state.damage.keep_pct),
      gaussian_noise: Number(state.damage.gaussian_noise),
      salt_pepper: Number(state.damage.salt_pepper),
      scanlines: Number(state.damage.scanlines),
      cloud_blobs: Number(state.damage.cloud_blobs),
      redaction_bars: Number(state.damage.redaction_bars),
      blocks: state.damage.blocks,
      custom_mask_png: customMaskPng,
      seed: state.damage.seed,
    }),
  });
  if (!res.ok) {
    showToast("Could not apply damage — please retry");
    return null;
  }
  const data = await res.json();
  // Guard against a stale response arriving after the user switched datasets
  if (state.sampleId !== reqSampleId) return null;

  state.damagedImg = data.damaged_image;
  state.maskOverlayImg = data.mask_overlay;
  state.errorMapImg = data.error_map;
  state.lastObservedPct = data.observed_pct;
  state.damagedSpectrum = data.damaged_spectrum;
  state.lastMetrics = data.metrics;
  state.hasReconstructed = false;

  // Hide preview brush canvas once server maskOverlay renders the exact mask
  if (state.hasBrushMask) {
    canvas.style.opacity = "0";
  }

  const erasedPct = (100 - data.observed_pct).toFixed(1);
  $("iterTelemetry").textContent = `${data.observed_pct.toFixed(1)}% observed • ${erasedPct}% erased • Baseline PSNR ${data.metrics.psnr.toFixed(1)} dB`;

  if (state.mode === "compress" && state.compressSource === "damaged") {
    fetchRank(state.rank);
  } else {
    updateKPIs(data.metrics, { observed_pct: data.observed_pct });
    renderAllCharts();
    refreshMathTab();
    updateViewport();
  }
  return data;
}

// ---------------------------------------------------------------------------
// Real-Time Streaming Matrix Completion (SSE)
// ---------------------------------------------------------------------------

function cancelStream() {
  if (state.streamAbort) {
    state.streamAbort.abort();
    state.streamAbort = null;
  }
  state.isStreaming = false;
  $("viewport").classList.remove("streaming");
  const btn = $("reconstructBtn");
  btn.classList.remove("running");
  $("reconstructBtnText").textContent = "Reconstruct Reality";
}

async function runReconstruction() {
  if (state.isStreaming) {
    cancelStream();
    showToast("Reconstruction stopped");
    return;
  }
  stopLayerAnim();

  if (state.mode !== "complete") {
    setMode("complete");
  }

  const algo = state.algorithm;
  const rank = Number($("solverRank").value);
  const iterations = Number($("itersSlider").value);
  const noiseAware = state.damage.gaussian_noise > 0.025 || state.damage.salt_pepper > 0.02;

  state.isStreaming = true;
  state.convergenceHistory = [];
  state.streamAbort = new AbortController();
  $("viewport").classList.add("streaming");
  const btn = $("reconstructBtn");
  btn.classList.add("running");
  $("reconstructBtnText").textContent = "Stop Streaming";
  $("progressFill").style.width = "4%";
  $("statusText").innerHTML = `Running <strong>${algo === "soft_impute" ? "Soft-Impute SVT" : algo === "hard_impute" ? "Iterative Rank-k" : "Gavish-Donoho"}</strong>…`;

  try {
    const canvas = $("drawCanvas");
    const customMaskPng = state.hasBrushMask ? canvas.toDataURL("image/png") : null;
    const res = await fetch("/api/reconstruct-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.streamAbort.signal,
      body: JSON.stringify({
        session_id: state.sessionId,
        sample_id: state.sampleId,
        truth_image_png: state.sampleId === "upload" ? state.originalImg : null,
        damage_config: state.damage,
        custom_mask_png: customMaskPng,
        algorithm: algo,
        rank,
        iterations,
        noise_aware: noiseAware,
        shrinkage_scale: 1.0,
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const chunk of parts) {
        if (!chunk.startsWith("data: ")) continue;
        const payload = JSON.parse(chunk.slice(6));
        handleStreamFrame(payload);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      console.error(err);
      showToast("Reconstruction error");
    }
  } finally {
    cancelStream();
  }
}

function handleStreamFrame(frame) {
  state.reconstructedImg = frame.image;
  state.hasReconstructed = true;
  if (frame.error_map) state.errorMapImg = frame.error_map;
  state.lastMetrics = frame.metrics;

  const pct = (frame.iteration / frame.total_iterations) * 100;
  $("progressFill").style.width = `${pct.toFixed(1)}%`;
  const missStr = frame.metrics.missing_rmse !== undefined ? frame.metrics.missing_rmse.toFixed(3) : "—";
  $("iterTelemetry").textContent = `Iter ${frame.iteration}/${frame.total_iterations} • Rank ${frame.effective_rank} • τ ${frame.threshold} • Miss RMSE ${missStr}`;

  state.convergenceHistory.push({
    iter: frame.iteration,
    psnr: frame.metrics.psnr,
    miss_rmse: frame.metrics.missing_rmse !== undefined ? frame.metrics.missing_rmse : frame.metrics.rmse,
  });

  updateKPIs(frame.metrics, {
    observed_pct: frame.observed_fraction,
    rank: frame.effective_rank,
  });
  updateViewport();
  renderConvergenceChart();

  if (frame.done) {
    $("statusText").innerHTML = `Completed in <strong>${frame.iteration} iterations</strong> — PSNR <strong>${frame.metrics.psnr} dB</strong> (recovered from ${frame.observed_fraction}% observed)`;
    refreshMatrixEntries();
    showToast(`Reconstructed! PSNR ${frame.metrics.psnr} dB • SSIM ${frame.metrics.ssim}`);
  }
}

// ---------------------------------------------------------------------------
// Fast Rank-k Compression & Eigen-Layer Explorer
// ---------------------------------------------------------------------------

async function fetchRank(k) {
  const token = ++state.rankReqToken;
  const maxR = state.shape.max_rank || 192;
  k = Math.max(1, Math.min(k, maxR));
  state.rank = k;
  $("rankSlider").value = k;
  updateSliderFill($("rankSlider"));
  $("rankScrubVal").textContent = `k = ${k} / ${maxR}`;

  const reqSampleId = state.sampleId;
  const customMaskPng =
    state.compressSource === "damaged" && state.hasBrushMask
      ? $("drawCanvas").toDataURL("image/png")
      : null;

  const res = await fetch("/api/rank", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      sample_id: reqSampleId,
      truth_image_png: reqSampleId === "upload" ? state.originalImg : null,
      damage_config: state.compressSource === "damaged" ? state.damage : null,
      custom_mask_png: customMaskPng,
      k,
      source: state.compressSource,
    }),
  });
  const data = await res.json();
  if (token !== state.rankReqToken || state.sampleId !== reqSampleId) return;

  state.reconstructedImg = data.image;
  state.errorMapImg = data.error_map;
  state.lastMetrics = data.metrics;

  updateKPIs(data.metrics, {
    data_kept_pct: data.storage.data_kept_pct,
    compression_ratio: data.storage.compression_ratio,
    energy_pct: data.energy_pct,
    rank: data.rank,
    mode: "compress",
  });
  $("statusText").innerHTML = `Rank-<strong>${data.rank}</strong> SVD (${state.compressSource}) — <strong>${data.storage.compression_ratio}×</strong> compression, σₖ = ${data.sigma_k}`;
  $("iterTelemetry").textContent = `Stored ${data.storage.stored_params.toLocaleString()} / ${data.storage.original_params.toLocaleString()} values • Info lost ${(data.info_lost_pct).toFixed(2)}%`;

  updateViewport();
  renderAllCharts();
  refreshMathTab(data.storage, data.gavish_donoho);
}

async function fetchEigenLayer(idx) {
  state.layerIndex = idx;
  $("layerSlider").value = idx;
  updateSliderFill($("layerSlider"));
  const reqSampleId = state.sampleId;
  const res = await fetch("/api/eigen-layer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      sample_id: reqSampleId,
      truth_image_png: reqSampleId === "upload" ? state.originalImg : null,
      index: idx,
      source: "original",
    }),
  });
  const data = await res.json();
  if (state.sampleId !== reqSampleId) return;
  state.layerSingleImg = data.layer_image;
  state.layerCumImg = data.cumulative_image;
  state.reconstructedImg = data.cumulative_image;

  $("layerVal").textContent = `i = ${data.index} • σ = ${data.sigma} (${data.layer_energy_pct}% mode)`;
  updateKPIs(data.metrics, {
    energy_pct: data.cumulative_energy_pct,
    rank: data.index,
    data_kept_pct: ((data.index * (state.shape.height + state.shape.width + 1)) / (state.shape.height * state.shape.width)) * 100,
    mode: "compress",
  });
  $("statusText").innerHTML = `Eigen-layer <strong>σ${data.index}·u${data.index}·v${data.index}ᵀ</strong> — Cumulative energy <strong>${data.cumulative_energy_pct}%</strong>`;
  updateViewport();
  renderSpectrumChart();
  renderEnergyChart();
}

function toggleLayerAnim() {
  if (state.layerAnimTimer) {
    stopLayerAnim();
    return;
  }
  if (state.mode !== "layers") setMode("layers");
  state.layerShowCumulative = true;
  $("layerModeToggle").textContent = "Show: Cumulative";
  $("playLayersBtn").textContent = "❚❚ Pause";
  state.view = "reconstructed";
  syncViewTabs();
  let cur = 1;
  const maxStep = Math.min(40, state.shape.max_rank);
  const tick = async () => {
    await fetchEigenLayer(cur);
    cur += cur < 12 ? 1 : 2;
    if (cur > maxStep) {
      stopLayerAnim();
      showToast(`Rank-1 Build complete (1 → ${maxStep})`);
      return;
    }
    state.layerAnimTimer = setTimeout(tick, 140);
  };
  tick();
}

function stopLayerAnim() {
  if (state.layerAnimTimer) {
    clearTimeout(state.layerAnimTimer);
    state.layerAnimTimer = null;
  }
  $("playLayersBtn").textContent = "▶ Play Sum";
}

// ---------------------------------------------------------------------------
// KPIs, Compare Grid & Math Inspector
// ---------------------------------------------------------------------------

function updateKPIs(metrics, extra = {}) {
  if (!metrics) return;
  const psnrEl = $("kpiPsnr");
  psnrEl.textContent = `${metrics.psnr.toFixed(1)} dB`;
  psnrEl.className = "metric-v " + (metrics.psnr >= 28 ? "emerald" : metrics.psnr >= 20 ? "cyan" : metrics.psnr >= 14 ? "amber" : "coral");

  if (metrics.missing_psnr !== undefined && state.lastObservedPct < 99.9) {
    $("kpiMissPsnr").textContent = `Missing: ${metrics.missing_psnr.toFixed(1)} dB`;
  } else {
    $("kpiMissPsnr").textContent = `RMSE: ${metrics.rmse.toFixed(4)}`;
  }

  $("kpiSsim").textContent = metrics.ssim.toFixed(3);
  $("kpiAcc").textContent = `Accuracy: ${metrics.accuracy_pct.toFixed(1)}%`;

  if (extra.mode === "compress") {
    $("kpiDataLabel").textContent = "SVD Data Stored";
    $("kpiData").textContent = `${Number(extra.data_kept_pct).toFixed(1)}%`;
    $("kpiRatio").textContent = extra.compression_ratio ? `${extra.compression_ratio}× compressed` : "Low-rank factors";
  } else {
    $("kpiDataLabel").textContent = "Pixels Observed";
    const obs = extra.observed_pct !== undefined ? extra.observed_pct : state.lastObservedPct;
    $("kpiData").textContent = `${Number(obs).toFixed(1)}%`;
    $("kpiRatio").textContent = `${(100 - obs).toFixed(1)}% erased`;
  }

  const activeSpec =
    state.mode === "complete" ? state.truthSpectrum || getActiveSpectrum() : getActiveSpectrum();
  const r = extra.rank || state.rank;
  const en =
    extra.energy_pct !== undefined
      ? extra.energy_pct
      : activeSpec && activeSpec.cumulative_energy[Math.max(0, r - 1)] !== undefined
      ? activeSpec.cumulative_energy[Math.max(0, r - 1)]
      : 100;
  $("kpiEnergy").textContent = `${Number(en).toFixed(1)}%`;
  $("kpiRankSub").textContent = `Active rank: ${r}`;
}

function getActiveSpectrum() {
  if (state.mode === "compress" && state.compressSource === "damaged") {
    return state.damagedSpectrum || state.truthSpectrum;
  }
  if (state.mode === "complete" && (state.lastObservedPct < 99.9 || state.damage.gaussian_noise > 0.01)) {
    return state.damagedSpectrum || state.truthSpectrum;
  }
  return state.truthSpectrum;
}

async function refreshCompareGrid() {
  const src = state.mode === "compress" ? state.compressSource : "original";
  const reqSampleId = state.sampleId;
  const customMaskPng =
    src === "damaged" && state.hasBrushMask ? $("drawCanvas").toDataURL("image/png") : null;
  const res = await fetch("/api/compare-ranks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      sample_id: reqSampleId,
      truth_image_png: reqSampleId === "upload" ? state.originalImg : null,
      damage_config: src === "damaged" ? state.damage : null,
      custom_mask_png: customMaskPng,
      source: src,
    }),
  });
  const data = await res.json();
  if (state.sampleId !== reqSampleId) return;
  const grid = $("compareGrid");
  grid.innerHTML = "";
  for (const card of data.cards) {
    const el = document.createElement("div");
    el.className = "compare-card" + (card.rank === state.rank ? " active" : "");
    el.innerHTML = `
      <img src="${card.image}" alt="Rank ${card.rank}" />
      <div class="compare-meta">
        <span class="compare-rank">k = ${card.rank}</span>
        <span class="compare-psnr">${card.psnr.toFixed(1)} dB</span>
      </div>
      <div class="compare-sub">
        <span>${card.data_kept_pct}% data</span>
        <span>${card.energy_pct}% E</span>
      </div>
    `;
    el.addEventListener("click", () => {
      setMode("compress");
      fetchRank(card.rank);
      grid.querySelectorAll(".compare-card").forEach((c) => c.classList.remove("active"));
      el.classList.add("active");
    });
    grid.appendChild(el);
  }
}

function refreshMathTab(storageOverride = null, gdOverride = null) {
  const { height: h, width: w, channels: c } = state.shape;
  const k = state.rank;
  const raw = h * w * c;
  const stored = storageOverride ? storageOverride.stored_params : k * (h + w + 1) * c;
  const ratio = storageOverride ? storageOverride.compression_ratio : raw / Math.max(stored, 1);

  $("liveFormula").textContent = `A ≈ Uₖ · Σₖ · Vₖᵀ`;
  $("liveFormulaDim").textContent = `${h}×${w} ≈ (${h}×${k})(${k}×${k})(${k}×${w}) × ${c}ch`;
  $("mRaw").textContent = raw.toLocaleString();
  $("mStored").textContent = stored.toLocaleString();
  $("mRatio").textContent = `${ratio.toFixed(2)}×`;

  const spec = getActiveSpectrum();
  const gd = gdOverride || (spec ? spec.gavish_donoho : null);
  if (gd) {
    $("mGdK").textContent = gd.optimal_rank;
    $("mGdTau").textContent = Number(gd.threshold).toFixed(2);
    $("mBeta").textContent = Number(gd.beta).toFixed(3);
  }

  // Top-10 singular values table
  const tbody = $("sigmaTable").querySelector("tbody");
  tbody.innerHTML = "";
  if (spec && spec.top_10) {
    for (const row of spec.top_10) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>σ${row.index}</td><td>${row.sigma.toFixed(2)}</td><td>${row.energy_pct.toFixed(2)}%</td><td>${row.cum_energy_pct.toFixed(1)}%</td>`;
      tbody.appendChild(tr);
    }
  }
}

async function refreshMatrixEntries() {
  const reqSampleId = state.sampleId;
  const res = await fetch("/api/matrix-entries", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      sample_id: reqSampleId,
      truth_image_png: reqSampleId === "upload" ? state.originalImg : null,
    }),
  });
  const data = await res.json();
  if (state.sampleId !== reqSampleId) return;
  const tbody = $("entriesTable").querySelector("tbody");
  tbody.innerHTML = "";
  // Show up to 16 entries prioritizing missing ones first so the demo pops!
  const sorted = [...data.entries].sort((a, b) => Number(a.observed) - Number(b.observed)).slice(0, 16);
  for (const e of sorted) {
    const tr = document.createElement("tr");
    if (!e.observed) tr.className = "missing";
    const damStr = e.observed && e.damaged !== null ? e.damaged.toFixed(3) : "NaN";
    const recStr = e.recovered !== null ? e.recovered.toFixed(3) : "—";
    const errStr = e.abs_error !== null ? e.abs_error.toFixed(3) : "—";
    const errCls = e.abs_error !== null ? (e.abs_error < 0.06 ? "err-good" : "err-mid") : "";
    tr.innerHTML = `<td>(${e.row},${e.col})</td><td>${e.truth.toFixed(3)}</td><td class="dam-cell">${damStr}</td><td>${recStr}</td><td class="${errCls}">${errStr}</td>`;
    tbody.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------
// Crisp Custom Offline SVG Charts
// ---------------------------------------------------------------------------

function renderAllCharts() {
  renderSpectrumChart();
  renderEnergyChart();
  renderConvergenceChart();
  renderTradeoffChart();
}

function svgEmpty(svg, label) {
  svg.innerHTML = `<text x="160" y="62" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10.5">${label}</text>`;
}

function renderSpectrumChart() {
  const svg = $("spectrumChart");
  const spec = getActiveSpectrum();
  if (!spec || !spec.singular_values || !spec.singular_values.length) {
    svgEmpty(svg, "No spectrum yet");
    return;
  }
  const s = spec.singular_values.slice(0, 80);
  const logs = s.map((v) => Math.log10(Math.max(v, 1e-3)));
  const minY = Math.min(...logs);
  const maxY = Math.max(...logs) + 0.15;
  const W = 320, H = 118, padL = 32, padR = 10, padT = 10, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;

  const xOf = (i) => padL + (i / Math.max(s.length - 1, 1)) * pw;
  const yOf = (val) => padT + (1 - (val - minY) / Math.max(maxY - minY, 1e-5)) * ph;

  const pts = logs.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  const area = `${padL},${padT + ph} ${pts} ${xOf(logs.length - 1).toFixed(1)},${padT + ph}`;

  // Gavish-Donoho threshold line
  const tau = spec.gavish_donoho ? Math.log10(Math.max(spec.gavish_donoho.threshold, 1e-3)) : null;
  const tauY = tau !== null ? Math.max(padT, Math.min(padT + ph, yOf(tau))) : null;

  // Active rank marker
  const kIdx = Math.min(s.length - 1, Math.max(0, (state.mode === "layers" ? state.layerIndex : state.rank) - 1));
  const kx = xOf(kIdx);

  svg.innerHTML = `
    <defs>
      <linearGradient id="specGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#ffffff" stop-opacity="0.14"/>
        <stop offset="100%" stop-color="#ffffff" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
    <line x1="${padL}" y1="${padT + ph * 0.5}" x2="${W - padR}" y2="${padT + ph * 0.5}" stroke="rgba(255,255,255,0.06)" stroke-dasharray="2,3"/>
    <line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="rgba(255,255,255,0.14)"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ph}" stroke="rgba(255,255,255,0.14)"/>
    <polygon points="${area}" fill="url(#specGrad)"/>
    <polyline points="${pts}" fill="none" stroke="#f4f4f1" stroke-width="1.6" stroke-linejoin="round"/>
    ${tauY !== null ? `<line x1="${padL}" y1="${tauY.toFixed(1)}" x2="${W - padR}" y2="${tauY.toFixed(1)}" stroke="#6e6e76" stroke-width="1.1" stroke-dasharray="4,3"/>` : ""}
    <line x1="${kx.toFixed(1)}" y1="${padT}" x2="${kx.toFixed(1)}" y2="${padT + ph}" stroke="rgba(255,255,255,0.35)" stroke-width="1" stroke-dasharray="2,2"/>
    <circle cx="${kx.toFixed(1)}" cy="${yOf(logs[kIdx]).toFixed(1)}" r="3.2" fill="#ffffff" stroke="#0a0a0b" stroke-width="1.2"/>
    <text x="${padL - 4}" y="${padT + 7}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">${maxY.toFixed(1)}</text>
    <text x="${padL - 4}" y="${padT + ph}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">${minY.toFixed(1)}</text>
    <text x="${padL}" y="${H - 5}" fill="#5e5e65" font-family="monospace" font-size="8.5">1</text>
    <text x="${W / 2}" y="${H - 5}" text-anchor="middle" fill="#5e5e65" font-family="monospace" font-size="8.5">singular index i</text>
    <text x="${W - padR}" y="${H - 5}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">${s.length}</text>
  `;
}

function renderEnergyChart() {
  const svg = $("energyChart");
  const spec = getActiveSpectrum();
  if (!spec || !spec.cumulative_energy || !spec.cumulative_energy.length) {
    svgEmpty(svg, "No energy curve");
    return;
  }
  const ce = spec.cumulative_energy.slice(0, 80);
  const k90 = spec.cumulative_energy.findIndex((v) => v >= 90) + 1;
  $("energyElbowLegend").textContent = k90 > 0 ? `90% @ k=${k90}` : "Cumulative";

  const W = 320, H = 118, padL = 32, padR = 28, padT = 12, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;
  const xOf = (i) => padL + (i / Math.max(ce.length - 1, 1)) * pw;
  const yOf = (val) => padT + (1 - val / 100) * ph;

  const pts = ce.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  const kIdx = Math.min(ce.length - 1, Math.max(0, (state.mode === "layers" ? state.layerIndex : state.rank) - 1));
  const y90 = yOf(90);

  svg.innerHTML = `
    <line x1="${padL}" y1="${padT + ph * 0.5}" x2="${W - padR}" y2="${padT + ph * 0.5}" stroke="rgba(255,255,255,0.06)" stroke-dasharray="2,3"/>
    <line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="rgba(255,255,255,0.14)"/>
    <line x1="${padL}" y1="${y90.toFixed(1)}" x2="${W - padR}" y2="${y90.toFixed(1)}" stroke="rgba(255,255,255,0.28)" stroke-dasharray="3,3"/>
    <polyline points="${pts}" fill="none" stroke="#f4f4f1" stroke-width="1.7" stroke-linejoin="round"/>
    <circle cx="${xOf(kIdx).toFixed(1)}" cy="${yOf(ce[kIdx]).toFixed(1)}" r="3.4" fill="#ffffff" stroke="#0a0a0b" stroke-width="1.2"/>
    <text x="${padL - 4}" y="${padT + 5}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">100</text>
    <text x="${W - padR + 4}" y="${(y90 + 3).toFixed(1)}" text-anchor="start" fill="#98989f" font-family="monospace" font-size="8">90%</text>
    <text x="${padL - 4}" y="${padT + ph}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">0</text>
    <text x="${padL + pw / 2}" y="${H - 5}" text-anchor="middle" fill="#5e5e65" font-family="monospace" font-size="8.5">rank k</text>
  `;
}

function renderConvergenceChart() {
  const svg = $("convergenceChart");
  const hist = state.convergenceHistory;
  if (!hist || hist.length === 0) {
    svgEmpty(svg, "Run Reconstruct Reality to stream convergence");
    return;
  }
  const W = 320, H = 118, padL = 38, padR = 34, padT = 12, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;

  const maxIter = Math.max(hist[hist.length - 1].iter, 2);
  const psnrs = hist.map((p) => p.psnr);
  const rmses = hist.map((p) => p.miss_rmse);
  const minP = Math.max(0, Math.min(...psnrs) - 1);
  const maxP = Math.max(...psnrs) + 1.5;
  const maxE = Math.max(...rmses, 0.05) * 1.1;

  const xOf = (it) => padL + ((it - 1) / Math.max(maxIter - 1, 1)) * pw;
  const yP = (v) => padT + (1 - (v - minP) / Math.max(maxP - minP, 1e-4)) * ph;
  const yE = (v) => padT + (1 - v / Math.max(maxE, 1e-4)) * ph;

  const pPts = hist.map((h) => `${xOf(h.iter).toFixed(1)},${yP(h.psnr).toFixed(1)}`).join(" ");
  const ePts = hist.map((h) => `${xOf(h.iter).toFixed(1)},${yE(h.miss_rmse).toFixed(1)}`).join(" ");

  svg.innerHTML = `
    <line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="rgba(255,255,255,0.14)"/>
    <polyline points="${pPts}" fill="none" stroke="#f4f4f1" stroke-width="1.8" stroke-linejoin="round"/>
    <polyline points="${ePts}" fill="none" stroke="#cf636b" stroke-width="1.4" stroke-dasharray="3,2"/>
    <text x="${padL - 5}" y="${padT + 6}" text-anchor="end" fill="#f4f4f1" font-family="monospace" font-size="8">${maxP.toFixed(0)}dB</text>
    <text x="${padL - 5}" y="${padT + ph}" text-anchor="end" fill="#98989f" font-family="monospace" font-size="8">${minP.toFixed(0)}dB</text>
    <text x="${W - padR + 5}" y="${padT + 6}" fill="#cf636b" font-family="monospace" font-size="8">${maxE.toFixed(2)}</text>
    <text x="${W - padR + 5}" y="${padT + ph}" fill="#cf636b" font-family="monospace" font-size="8">0.00</text>
    <text x="${padL + pw / 2}" y="${H - 5}" text-anchor="middle" fill="#5e5e65" font-family="monospace" font-size="8.5">iteration t (1 → ${maxIter})</text>
  `;
}

function renderTradeoffChart() {
  const svg = $("tradeoffChart");
  const curve = state.tradeoffCurve;
  if (!curve || curve.length < 2) {
    svgEmpty(svg, "Trade-off curve loading…");
    return;
  }
  const W = 320, H = 118, padL = 32, padR = 10, padT = 10, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;
  const subset = curve.filter((c) => c.data_kept_pct <= 120);
  const maxX = Math.max(...subset.map((c) => c.data_kept_pct), 100);
  const minP = Math.min(...subset.map((c) => c.psnr));
  const maxP = Math.min(60, Math.max(...subset.map((c) => c.psnr)));

  const xOf = (x) => padL + (Math.min(x, maxX) / maxX) * pw;
  const yOf = (p) => padT + (1 - (Math.min(p, maxP) - minP) / Math.max(maxP - minP, 1)) * ph;

  const pts = subset.map((c) => `${xOf(c.data_kept_pct).toFixed(1)},${yOf(c.psnr).toFixed(1)}`).join(" ");
  const cur = subset.reduce((best, c) =>
    Math.abs(c.rank - state.rank) < Math.abs(best.rank - state.rank) ? c : best
  );

  svg.innerHTML = `
    <line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="rgba(255,255,255,0.14)"/>
    <polyline points="${pts}" fill="none" stroke="#d4d4d8" stroke-width="1.7" stroke-linejoin="round"/>
    <circle cx="${xOf(cur.data_kept_pct).toFixed(1)}" cy="${yOf(cur.psnr).toFixed(1)}" r="3.6" fill="#ffffff" stroke="#0a0a0b" stroke-width="1.2"/>
    <text x="${padL - 4}" y="${padT + 8}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">${maxP.toFixed(0)}dB</text>
    <text x="${padL - 4}" y="${padT + ph}" text-anchor="end" fill="#5e5e65" font-family="monospace" font-size="8.5">${minP.toFixed(0)}</text>
    <text x="${W / 2}" y="${H - 5}" text-anchor="middle" fill="#5e5e65" font-family="monospace" font-size="8.5">% of original data stored</text>
  `;
}

// ---------------------------------------------------------------------------
// Export Side-by-Side Comparison Poster (PNG)
// ---------------------------------------------------------------------------

async function exportComparisonSheet() {
  const loadImg = (src) =>
    new Promise((resolve) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.src = src;
    });

  const [orig, dam, rec] = await Promise.all([
    loadImg(state.originalImg),
    loadImg(state.damagedImg),
    loadImg(state.reconstructedImg || state.originalImg),
  ]);

  const c = document.createElement("canvas");
  c.width = 1260;
  c.height = 510;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#0a0a0b";
  ctx.fillRect(0, 0, c.width, c.height);

  // Header
  ctx.fillStyle = "#f4f4f1";
  ctx.font = "bold 22px system-ui, sans-serif";
  ctx.fillText("SVD REALITY ENGINE — RECONSTRUCTION REPORT", 36, 44);
  ctx.fillStyle = "#8e8e95";
  ctx.font = "13px monospace";
  ctx.fillText(
    `Dataset: ${state.meta ? state.meta.name : state.sampleId}  |  Matrix: ${state.shape.height}×${state.shape.width}×${state.shape.channels}  |  Mode: ${state.mode.toUpperCase()}`,
    36,
    68
  );

  const panels = [
    { img: orig, title: "ORIGINAL GROUND TRUTH", color: "#8e8e95" },
    { img: dam, title: `DAMAGED INPUT (${state.lastObservedPct.toFixed(1)}% OBS)`, color: "#cf636b" },
    { img: rec, title: "SVD RECONSTRUCTION", color: "#f4f4f1" },
  ];

  const pw = 376, ph = 282, gap = 30, startX = 36, startY = 98;
  panels.forEach((p, idx) => {
    const x = startX + idx * (pw + gap);
    ctx.strokeStyle = p.color;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x - 1, startY - 1, pw + 2, ph + 2);
    ctx.drawImage(p.img, x, startY, pw, ph);
    ctx.fillStyle = p.color;
    ctx.font = "bold 11.5px monospace";
    ctx.fillText(p.title, x, startY + ph + 22);
  });

  // Footer metrics banner
  const m = state.lastMetrics;
  ctx.fillStyle = "#111113";
  ctx.fillRect(36, 430, 1188, 52);
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.strokeRect(36, 430, 1188, 52);
  ctx.fillStyle = "#f4f4f1";
  ctx.font = "bold 15px monospace";
  const footer = m
    ? `PSNR: ${m.psnr.toFixed(2)} dB   |   SSIM: ${m.ssim.toFixed(4)}   |   Accuracy: ${m.accuracy_pct.toFixed(2)}%   |   Observed: ${state.lastObservedPct.toFixed(1)}%   |   Active Rank: ${state.rank}`
    : `Matrix dimensions: ${state.shape.height}×${state.shape.width}   |   SVD Factorized: A = U Σ Vᵀ`;
  ctx.fillText(footer, 58, 461);

  const link = document.createElement("a");
  link.download = `svd-reality-${state.sampleId}.png`;
  link.href = c.toDataURL("image/png");
  link.click();
  showToast("Downloaded comparison sheet PNG");
}

// ---------------------------------------------------------------------------
// Mode, View & Preset Helpers
// ---------------------------------------------------------------------------

function setMode(mode) {
  state.mode = mode;
  stopLayerAnim();
  document.querySelectorAll(".segmented .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  $("compressScrubber").classList.toggle("hidden", mode === "layers");
  $("layersScrubber").classList.toggle("hidden", mode !== "layers");

  if (mode === "compress") {
    state.tool = "none";
    syncToolButtons();
    fetchRank(state.rank);
  } else if (mode === "layers") {
    state.tool = "none";
    syncToolButtons();
    fetchEigenLayer(state.layerIndex);
  } else {
    updateViewport();
  }
}

function syncToolButtons() {
  document.querySelectorAll(".tool-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tool === state.tool);
  });
  $("brushSizeGroup").classList.toggle("hidden", state.tool !== "brush");
}

function syncViewTabs() {
  document.querySelectorAll(".view-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === state.view);
  });
}

async function runPreset(name) {
  cancelStream();
  stopLayerAnim();

  if (name === "5pct") {
    state.damage = { ...state.damage, keep_pct: 5, gaussian_noise: 0, salt_pepper: 0, scanlines: 0, cloud_blobs: 0, redaction_bars: 0, blocks: [] };
    state.algorithm = "soft_impute";
    $("solverRank").value = 18;
    $("solverRankVal").textContent = "18";
    $("itersSlider").value = 40;
    $("itersVal").textContent = "40";
    syncAlgoButtons();
    syncDamageControls();
    clearBrushCanvas();
    $("drawCanvas").style.opacity = "1";
    await applyDamageNow();
    state.view = "split";
    state.splitBase = "damaged";
    $("splitBaseSelect").value = "damaged";
    syncViewTabs();
    setMode("complete");
    await runReconstruction();
  } else if (name === "10pct") {
    state.damage = { ...state.damage, keep_pct: 10, gaussian_noise: 0, salt_pepper: 0, scanlines: 0, cloud_blobs: 0, redaction_bars: 0, blocks: [] };
    state.algorithm = "soft_impute";
    $("itersSlider").value = 34;
    $("itersVal").textContent = "34";
    syncAlgoButtons();
    syncDamageControls();
    clearBrushCanvas();
    await applyDamageNow();
    state.view = "split";
    syncViewTabs();
    setMode("complete");
    await runReconstruction();
  } else if (name === "sat") {
    await loadSample("satellite");
    state.damage = { ...state.damage, keep_pct: 100, gaussian_noise: 0.02, salt_pepper: 0, scanlines: 10, cloud_blobs: 5, redaction_bars: 0, blocks: [] };
    state.algorithm = "soft_impute";
    $("itersSlider").value = 36;
    $("itersVal").textContent = "36";
    syncAlgoButtons();
    syncDamageControls();
    await applyDamageNow();
    state.view = "split";
    syncViewTabs();
    await runReconstruction();
  } else if (name === "doc") {
    await loadSample("document");
    state.damage = { ...state.damage, keep_pct: 70, gaussian_noise: 0.04, salt_pepper: 0.01, scanlines: 0, cloud_blobs: 0, redaction_bars: 5, blocks: [] };
    state.algorithm = "soft_impute";
    $("itersSlider").value = 32;
    $("itersVal").textContent = "32";
    syncAlgoButtons();
    syncDamageControls();
    await applyDamageNow();
    state.view = "split";
    syncViewTabs();
    await runReconstruction();
  } else if (name === "noise") {
    await loadSample("deepfield");
    state.damage = { ...state.damage, keep_pct: 100, gaussian_noise: 0.24, salt_pepper: 0.02, scanlines: 0, cloud_blobs: 0, redaction_bars: 0, blocks: [] };
    state.algorithm = "auto_denoise";
    syncAlgoButtons();
    syncDamageControls();
    await applyDamageNow();
    state.view = "split";
    syncViewTabs();
    await runReconstruction();
  } else if (name === "build") {
    state.mode = "layers";
    setMode("layers");
    toggleLayerAnim();
  }
}

function syncAlgoButtons() {
  document.querySelectorAll(".algo-option").forEach((b) => {
    b.classList.toggle("active", b.dataset.algo === state.algorithm);
  });
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------

function bindUI() {
  // Showcase presets
  $("preset5pct").addEventListener("click", () => runPreset("5pct"));
  $("preset10pct").addEventListener("click", () => runPreset("10pct"));
  $("presetSat").addEventListener("click", () => runPreset("sat"));
  $("presetDoc").addEventListener("click", () => runPreset("doc"));
  $("presetNoise").addEventListener("click", () => runPreset("noise"));
  $("presetBuild").addEventListener("click", () => runPreset("build"));

  // Upload & export
  $("uploadInput").addEventListener("change", (e) => handleUpload(e.target.files[0]));
  $("exportBtn").addEventListener("click", exportComparisonSheet);

  // Mode buttons
  document.querySelectorAll(".segmented .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  // Draw tools
  document.querySelectorAll(".tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool;
      syncToolButtons();
      updateViewport();
    });
  });

  $("brushSize").addEventListener("input", (e) => {
    $("brushSizeVal").textContent = `${e.target.value} px`;
  });

  // Damage sliders
  $("keepPct").addEventListener("input", (e) => {
    state.damage.keep_pct = Number(e.target.value);
    syncDamageControls();
    scheduleDamage(80);
  });
  document.querySelectorAll("[data-keep]").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.damage.keep_pct = Number(chip.dataset.keep);
      syncDamageControls();
      applyDamageNow();
    });
  });
  $("gaussNoise").addEventListener("input", (e) => {
    state.damage.gaussian_noise = Number(e.target.value) / 100;
    syncDamageControls();
    scheduleDamage(90);
  });
  $("spNoise").addEventListener("input", (e) => {
    state.damage.salt_pepper = Number(e.target.value) / 100;
    syncDamageControls();
    scheduleDamage(90);
  });
  $("addScanBtn").addEventListener("click", () => {
    state.damage.scanlines = Math.min(30, state.damage.scanlines + 3);
    syncDamageControls();
    applyDamageNow();
  });
  $("addCloudBtn").addEventListener("click", () => {
    state.damage.cloud_blobs = Math.min(12, state.damage.cloud_blobs + 2);
    syncDamageControls();
    applyDamageNow();
  });
  $("addRedactBtn").addEventListener("click", () => {
    state.damage.redaction_bars = Math.min(12, state.damage.redaction_bars + 2);
    syncDamageControls();
    applyDamageNow();
  });
  $("resetDamageBtn").addEventListener("click", async () => {
    cancelStream();
    state.damage = { keep_pct: 100, gaussian_noise: 0, salt_pepper: 0, scanlines: 0, cloud_blobs: 0, redaction_bars: 0, blocks: [], seed: state.damage.seed + 1 };
    clearBrushCanvas();
    $("drawCanvas").style.opacity = "1";
    syncDamageControls();
    await applyDamageNow();
    state.reconstructedImg = state.originalImg;
    updateViewport();
    showToast("Reset damage");
  });

  // Algorithm buttons
  document.querySelectorAll(".algo-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.algorithm = btn.dataset.algo;
      syncAlgoButtons();
    });
  });
  $("solverRank").addEventListener("input", (e) => {
    $("solverRankVal").textContent = e.target.value;
  });
  $("itersSlider").addEventListener("input", (e) => {
    $("itersVal").textContent = e.target.value;
  });
  $("reconstructBtn").addEventListener("click", runReconstruction);

  // Viewport controls
  document.querySelectorAll(".view-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.view;
      syncViewTabs();
      updateViewport();
    });
  });
  $("splitBaseSelect").addEventListener("change", (e) => {
    state.splitBase = e.target.value;
    updateViewport();
  });
  $("showMaskToggle").addEventListener("change", (e) => {
    state.showMask = e.target.checked;
    updateViewport();
  });

  // Rank scrubber
  $("compressSource").addEventListener("change", (e) => {
    state.compressSource = e.target.value;
    fetchRank(state.rank);
    refreshCompareGrid();
  });
  $("rankSlider").addEventListener("input", (e) => {
    const k = Number(e.target.value);
    if (state.mode !== "compress") setMode("compress");
    fetchRank(k);
  });
  document.querySelectorAll("[data-rank]").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (state.mode !== "compress") setMode("compress");
      const k = chip.dataset.rank === "max" ? state.shape.max_rank : Number(chip.dataset.rank);
      fetchRank(k);
    });
  });
  $("gdJumpChip").addEventListener("click", () => {
    const spec = getActiveSpectrum();
    const kOpt = spec && spec.gavish_donoho ? spec.gavish_donoho.optimal_rank : 12;
    if (state.mode !== "compress") setMode("compress");
    fetchRank(kOpt);
    showToast(`Jumped to Gavish-Donoho optimal rank k* = ${kOpt}`);
  });

  // Eigen-layer controls
  $("layerSlider").addEventListener("input", (e) => {
    stopLayerAnim();
    fetchEigenLayer(Number(e.target.value));
  });
  $("playLayersBtn").addEventListener("click", toggleLayerAnim);
  $("layerModeToggle").addEventListener("click", () => {
    state.layerShowCumulative = !state.layerShowCumulative;
    $("layerModeToggle").textContent = state.layerShowCumulative ? "Show: Cumulative" : "Show: Single Mode";
    updateViewport();
  });

  // Right tabs
  document.querySelectorAll(".right-tabs .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".right-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-pane").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "compare") refreshCompareGrid();
      if (target === "math") {
        refreshMathTab();
        refreshMatrixEntries();
      }
    });
  });
  $("refreshCompareBtn").addEventListener("click", refreshCompareGrid);
  $("refreshMatrixBtn").addEventListener("click", refreshMatrixEntries);

  // Split-slider dragging
  let draggingSplit = false;
  const startSplit = (ev) => {
    if (state.view !== "split") return;
    draggingSplit = true;
    ev.preventDefault();
  };
  const moveSplit = (ev) => {
    if (!draggingSplit) return;
    const rect = $("viewport").getBoundingClientRect();
    const x = (ev.clientX - rect.left) / rect.width;
    state.splitPos = Math.max(0.02, Math.min(0.98, x));
    updateViewport();
  };
  $("splitHandle").addEventListener("pointerdown", startSplit);
  $("viewport").addEventListener("pointerdown", (ev) => {
    if (state.view === "split" && (state.tool === "none" || state.mode !== "complete")) {
      draggingSplit = true;
      moveSplit(ev);
    }
  });
  window.addEventListener("pointermove", moveSplit);
  window.addEventListener("pointerup", () => {
    draggingSplit = false;
  });

  // Brush & Box drawing on drawCanvas
  const dc = $("drawCanvas");
  let brushSnapshot = null;
  dc.addEventListener("pointerdown", (ev) => {
    if (state.mode !== "complete" || state.tool === "none") return;
    dc.style.opacity = "0.78";
    dc.setPointerCapture(ev.pointerId);
    const pt = eventToMatrixCoords(ev);
    state.isDrawing = true;
    if (state.tool === "brush") {
      state.lastDrawPt = pt;
      drawBrushSegment(pt, pt);
    } else if (state.tool === "box") {
      state.boxStart = pt;
      const ctx = dc.getContext("2d");
      brushSnapshot = ctx.getImageData(0, 0, dc.width, dc.height);
    }
  });
  dc.addEventListener("pointermove", (ev) => {
    if (!state.isDrawing) return;
    const pt = eventToMatrixCoords(ev);
    if (state.tool === "brush" && state.lastDrawPt) {
      drawBrushSegment(state.lastDrawPt, pt);
      state.lastDrawPt = pt;
    } else if (state.tool === "box" && state.boxStart) {
      const ctx = dc.getContext("2d");
      if (brushSnapshot) ctx.putImageData(brushSnapshot, 0, 0);
      const x = Math.min(state.boxStart.x, pt.x);
      const y = Math.min(state.boxStart.y, pt.y);
      const w = Math.abs(pt.x - state.boxStart.x);
      const h = Math.abs(pt.y - state.boxStart.y);
      ctx.fillStyle = "rgba(251, 113, 133, 0.35)";
      ctx.strokeStyle = "rgba(251, 113, 133, 0.95)";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
    }
  });
  dc.addEventListener("pointerup", (ev) => {
    if (!state.isDrawing) return;
    state.isDrawing = false;
    const pt = eventToMatrixCoords(ev);
    if (state.tool === "box" && state.boxStart) {
      const ctx = dc.getContext("2d");
      if (brushSnapshot) ctx.putImageData(brushSnapshot, 0, 0);
      brushSnapshot = null;
      const x = Math.min(state.boxStart.nx, pt.nx);
      const y = Math.min(state.boxStart.ny, pt.ny);
      const w = Math.abs(pt.nx - state.boxStart.nx);
      const h = Math.abs(pt.ny - state.boxStart.ny);
      if (w > 0.015 && h > 0.015) {
        state.damage.blocks.push({ x, y, w, h });
      }
      state.boxStart = null;
    }
    state.lastDrawPt = null;
    applyDamageNow();
  });
}

document.addEventListener("DOMContentLoaded", init);
