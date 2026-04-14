/* ============================================================
   app.js — Multi-Flavor Model Logging System
   SSE listener · Chart.js charts · UI state machine
   ============================================================ */

'use strict';



// ── Chart.js instances ──────────────────────────────────────
let barChart    = null;
let radarChart  = null;
let lossChart   = null;
let activeChart = 'bar';
let lossChartInProgress = null;

let eventSource = null;
let reconnectTimer = null;
let healthTimer = null;
let lastLossChartUpdate = 0;

const LOSS_CHART_THROTTLE_MS = 140;

const APP_STATUS = Object.freeze({
  IDLE: 'idle',
  TRAINING: 'training',
  READY: 'ready',
  ERROR: 'error',
  RESETTING: 'resetting',
});

const STORAGE_KEYS = Object.freeze({
  PARAMS: 'mfml.params',
  CHART_MODE: 'mfml.chartMode',
});

const TRAINING_PRESETS = Object.freeze({
  fast:     { n_estimators: 60,  max_depth: 8,  epochs: 20,  lr: 0.0025, hidden1: 48,  hidden2: 24 },
  balanced: { n_estimators: 120, max_depth: 12, epochs: 60,  lr: 0.0012, hidden1: 64,  hidden2: 32 },
  accurate: { n_estimators: 220, max_depth: 16, epochs: 120, lr: 0.0008, hidden1: 128, hidden2: 64 },
});

const PANEL_SEQUENCE = Object.freeze([
  'section-1',
  'section-2',
  'section-3',
  'section-4',
  'section-5',
]);

let activePanelId = 'section-1';

// ── State ───────────────────────────────────────────────────
const appState = {
  status:         APP_STATUS.IDLE,
  sklearnMetrics: null,
  pytorchMetrics: null,
  sklearnRunId:   null,
  pytorchRunId:   null,
  featureNames:   [],
  featureMin:     [],
  featureMax:     [],
  featureMean:    [],
  classNames:     [],
  lossHistory:    [],
  lastInference:  null,
  recentRuns:     [],
  artifactBundle: null,
  activeArtifactFlavor: 'sklearn',
};

// ── DOM helpers ─────────────────────────────────────────────
const $  = id => document.getElementById(id);
const el = (tag, cls, html) => {
  const e = document.createElement(tag);
  if (cls)  e.className   = cls;
  if (html) e.innerHTML   = html;
  return e;
};

const getErrorMessage = payload => {
  if (!payload) return 'Request failed';
  if (typeof payload.error === 'string') return payload.error;
  if (typeof payload.message === 'string') return payload.message;
  return 'Request failed';
};

async function apiRequest(url, options = {}, { suppressToast = false } = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    const message = `Network error: ${err.message}`;
    if (!suppressToast) toast(message, 'error');
    throw new Error(message);
  }

  let payload = {};
  const raw = await response.text();
  if (raw) {
    try {
      payload = JSON.parse(raw);
    } catch {
      payload = {};
    }
  }

  if (!response.ok || payload.success === false) {
    const message = getErrorMessage(payload) || `Request failed (${response.status})`;
    if (!suppressToast) toast(message, 'error');
    const err = new Error(message);
    err.status = response.status;
    err.payload = payload;
    throw err;
  }

  return payload.data ?? payload;
}

function setAppStatus(status) {
  appState.status = status;
}

function setConnectionBanner(message, persist = false) {
  const banner = $('connection-banner');
  const text = $('connection-banner-text');
  if (!banner || !text) return;
  text.textContent = message;
  banner.classList.remove('hidden');
  if (!persist) {
    setTimeout(() => banner.classList.add('hidden'), 2200);
  }
}

function hideConnectionBanner() {
  const banner = $('connection-banner');
  if (banner) banner.classList.add('hidden');
}

function resetCheckpoints() {
  ['cp-data', 'cp-sklearn', 'cp-pytorch', 'cp-complete'].forEach(id => {
    const node = $(id);
    if (node) node.classList.remove('done', 'current');
  });
  const dataCp = $('cp-data');
  if (dataCp) dataCp.classList.add('current');
}

function markCheckpoint(stage) {
  const order = ['cp-data', 'cp-sklearn', 'cp-pytorch', 'cp-complete'];
  const map = { data: 'cp-data', sklearn: 'cp-sklearn', pytorch: 'cp-pytorch', complete: 'cp-complete' };
  const current = map[stage];
  if (!current) return;

  let reachedCurrent = false;
  order.forEach(id => {
    const node = $(id);
    if (!node) return;
    node.classList.remove('current');
    if (!reachedCurrent) node.classList.add('done');
    if (id === current) {
      node.classList.add('current');
      reachedCurrent = true;
    }
  });

  animateCheckpointNode(current);
}

function hasAnime() {
  return typeof window !== 'undefined' && typeof window.anime === 'function';
}

function animateCheckpointNode(nodeId) {
  const node = $(nodeId);
  if (!node || !hasAnime()) return;
  window.anime.remove(node);
  window.anime({
    targets: node,
    scale: [1, 1.05, 1],
    duration: 460,
    easing: 'easeOutCubic',
  });
}

function animateCardEntry(cardNode) {
  if (!cardNode || !hasAnime()) return;
  window.anime.remove(cardNode);
  window.anime({
    targets: cardNode,
    opacity: [0, 1],
    translateY: [18, 0],
    rotate: [0, 0],
    duration: 520,
    easing: 'easeOutCubic',
  });
}

function animateInferenceBlocks() {
  if (!hasAnime()) return;
  window.anime({
    targets: '.result-model-block',
    opacity: [0, 1],
    translateX: [24, 0],
    delay: window.anime.stagger(60),
    duration: 460,
    easing: 'easeOutQuart',
  });
}

function animateMetricCards() {
  if (!hasAnime()) return;
  window.anime({
    targets: '.metric-compare-card',
    opacity: [0, 1],
    translateY: [16, 0],
    delay: window.anime.stagger(40),
    duration: 420,
    easing: 'easeOutCubic',
  });
}

function runPageEntranceAnimation() {
  if (!hasAnime()) return;

  window.anime.timeline({ easing: 'easeOutExpo' })
    .add({
      targets: '.header',
      opacity: [0, 1],
      translateY: [-14, 0],
      duration: 560,
    })
    .add({
      targets: '.maker-note',
      opacity: [0, 1],
      translateX: [-16, 0],
      duration: 460,
    }, '-=280')
    .add({
      targets: '.badge',
      opacity: [0, 1],
      scale: [0.9, 1],
      delay: window.anime.stagger(80),
      duration: 340,
    }, '-=280')
    .add({
      targets: '.feature-sidebar',
      opacity: [0, 1],
      translateX: [-18, 0],
      duration: 520,
    }, '-=260')
    .add({
      targets: '.section.panel-active:not(.locked)',
      opacity: [0, 1],
      translateY: [20, 0],
      duration: 560,
    }, '-=320');
}

function initHumanMotion() {
  runPageEntranceAnimation();

  if (!hasAnime()) return;

  document.querySelectorAll('.btn-primary, .btn-secondary').forEach(btn => {
    btn.addEventListener('mouseenter', () => {
      window.anime.remove(btn);
      window.anime({
        targets: btn,
        scale: 1,
        duration: 180,
        easing: 'easeOutQuad',
      });
    });
    btn.addEventListener('mouseleave', () => {
      window.anime.remove(btn);
      window.anime({
        targets: btn,
        scale: 1,
        duration: 180,
        easing: 'easeOutQuad',
      });
    });
    btn.addEventListener('click', () => {
      window.anime.remove(btn);
      window.anime({
        targets: btn,
        scale: 1,
        duration: 260,
        easing: 'easeOutCubic',
      });
    });
  });
}

// ── Toast ───────────────────────────────────────────────────
function toast(msg, type = 'info', duration = 3500) {
  const wrap = $('toast-wrap');
  const icons = { success: '✓', error: '✕', info: 'ℹ' };
  const t = el('div', `toast ${type}`, `<span>${icons[type]}</span> ${msg}`);
  wrap.appendChild(t);
  setTimeout(() => {
    t.style.animation = 'toastOut 0.3s ease forwards';
    setTimeout(() => t.remove(), 300);
  }, duration);
}

// ── Section lock / unlock ───────────────────────────────────
function unlock(sectionId) {
  const sec = $(sectionId);
  if (!sec) return;
  sec.classList.remove('locked');
  if (!hasAnime()) return;
  window.anime.remove(sec);
  window.anime({
    targets: sec,
    opacity: [0.45, 1],
    translateY: [16, 0],
    duration: 420,
    easing: 'easeOutCubic',
  });

  updateSidebarState();
}

function isSectionLocked(sectionId) {
  const section = $(sectionId);
  return !!section && section.classList.contains('locked');
}

function getAvailablePanels() {
  return PANEL_SEQUENCE.filter(id => id === 'section-1' || !isSectionLocked(id));
}

function applyPanelVisibility() {
  PANEL_SEQUENCE.forEach(id => {
    const section = $(id);
    if (!section) return;
    const isActive = id === activePanelId;
    section.classList.toggle('panel-active', isActive);
    section.classList.toggle('panel-hidden', !isActive);
  });
}

function updateSidebarState() {
  document.querySelectorAll('.sidebar-link').forEach(button => {
    const target = button.dataset.target;
    const locked = target !== 'section-1' && isSectionLocked(target);
    const active = target === activePanelId;

    button.classList.toggle('active', active);
    button.setAttribute('aria-disabled', String(locked));
    button.disabled = locked;

    if (active) {
      button.dataset.state = 'active';
    } else if (locked) {
      button.dataset.state = 'locked';
    } else {
      button.dataset.state = 'open';
    }
  });
}

function setActivePanel(sectionId, options = {}) {
  const { force = false, silent = false } = options;
  if (!PANEL_SEQUENCE.includes(sectionId)) return;

  if (!force && sectionId !== 'section-1' && isSectionLocked(sectionId)) {
    if (!silent) toast('Complete earlier steps before opening this panel.', 'info', 2200);
    return;
  }

  activePanelId = sectionId;
  applyPanelVisibility();
  updateSidebarState();

  const activeSection = $(activePanelId);
  if (activeSection && hasAnime()) {
    window.anime.remove(activeSection);
    window.anime({
      targets: activeSection,
      opacity: [0.82, 1],
      translateY: [14, 0],
      duration: 360,
      easing: 'easeOutCubic',
    });
  }
}

function stepPanel(offset) {
  const available = getAvailablePanels();
  if (!available.length) return;
  const currentIndex = Math.max(0, available.indexOf(activePanelId));
  const nextIndex = Math.max(0, Math.min(available.length - 1, currentIndex + offset));
  setActivePanel(available[nextIndex], { force: true, silent: true });
}

function registerSidebarNavigation() {
  document.querySelectorAll('.sidebar-link').forEach(button => {
    button.addEventListener('click', () => {
      setActivePanel(button.dataset.target || 'section-1');
    });
  });
}

// ── Slider value display ─────────────────────────────────────
function initSlider(sliderId, displayId) {
  const s = $(sliderId), d = $(displayId);
  if (!s || !d) return;
  d.textContent = s.value;
  s.addEventListener('input', () => {
    d.textContent = s.value;
    saveParamsToStorage();
    updateTrainingEstimate();
    updateParamHint();
  });
}

function getTrainingParams() {
  return {
    n_estimators: parseInt($('sl-n-estimators')?.value || '100', 10),
    max_depth: parseInt($('sl-max-depth')?.value || '0', 10),
    epochs: parseInt($('sl-epochs')?.value || '50', 10),
    lr: parseFloat($('sl-lr')?.value || '0.001'),
    hidden1: parseInt($('sl-hidden1')?.value || '64', 10),
    hidden2: parseInt($('sl-hidden2')?.value || '32', 10),
  };
}

function applyTrainingParams(params) {
  const pairs = [
    ['sl-n-estimators', 'dv-n-estimators', params.n_estimators],
    ['sl-max-depth', 'dv-max-depth', params.max_depth],
    ['sl-epochs', 'dv-epochs', params.epochs],
    ['sl-lr', 'dv-lr', params.lr],
    ['sl-hidden1', 'dv-hidden1', params.hidden1],
    ['sl-hidden2', 'dv-hidden2', params.hidden2],
  ];

  pairs.forEach(([sliderId, displayId, value]) => {
    const slider = $(sliderId);
    const display = $(displayId);
    if (!slider || !display || value === undefined || value === null) return;
    slider.value = String(value);
    display.textContent = slider.value;
  });

  saveParamsToStorage();
  updateTrainingEstimate();
  updateParamHint();
}

function saveParamsToStorage() {
  try {
    localStorage.setItem(STORAGE_KEYS.PARAMS, JSON.stringify(getTrainingParams()));
  } catch (_) { /* ignore storage errors */ }
}

function restoreParamsFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.PARAMS);
    if (!raw) return;
    const saved = JSON.parse(raw);
    applyTrainingParams(saved);
  } catch (_) { /* ignore storage errors */ }
}

function updateTrainingEstimate() {
  const p = getTrainingParams();
  const estimateNode = $('training-estimate');
  if (!estimateNode) return;
  const seconds = Math.max(
    4,
    Math.round((p.n_estimators / 20) + (p.epochs * 0.22) + ((p.hidden1 + p.hidden2) / 40))
  );
  estimateNode.textContent = `Estimated train time: ~${seconds}s`;
}

function updateParamHint() {
  const p = getTrainingParams();
  const hint = $('param-hint-text');
  if (!hint) return;

  if (p.epochs >= 110 || p.n_estimators >= 220) {
    hint.textContent = 'High quality config selected. Expect slower retraining.';
    return;
  }

  if (p.lr >= 0.006) {
    hint.textContent = 'Learning rate is aggressive. Convergence may be unstable.';
    return;
  }

  hint.textContent = 'Balanced setup for fast iteration and reliable comparisons.';
}

function setPreset(presetName) {
  const preset = TRAINING_PRESETS[presetName];
  if (!preset) return;
  applyTrainingParams(preset);
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.preset === presetName);
  });
  toast(`Applied ${presetName} preset`, 'info', 1800);
}

// ── Build feature sliders dynamically after data is ready ───
function buildFeatureSliders(names, mins, maxs, means) {
  const container = $('feature-sliders');
  container.innerHTML = '';
  appState.featureNames = names;
  appState.featureMin   = mins;
  appState.featureMax   = maxs;
  appState.featureMean  = means;

  names.forEach((name, i) => {
    const min  = parseFloat(mins[i].toFixed(4));
    const max  = parseFloat(maxs[i].toFixed(4));
    const mean = parseFloat(means[i].toFixed(4));
    const step = parseFloat(((max - min) / 200).toFixed(5)) || 0.0001;

    const row = el('div', 'feature-slider-row');
    row.innerHTML = `
      <span class="feature-name" title="${name}">${name}</span>
      <input type="range" id="fs-${i}" min="${min}" max="${max}" step="${step}" value="${mean}" class="feature-slider">
      <span class="boxed-value" id="fv-${i}">${mean}</span>
    `;
    container.appendChild(row);

    const slider = row.querySelector(`#fs-${i}`);
    const disp   = row.querySelector(`#fv-${i}`);
    slider.addEventListener('input', () => {
      disp.textContent = parseFloat(slider.value).toFixed(3);
    });
  });
}

// ── Read current slider values ──────────────────────────────
function getSliderValues() {
  return appState.featureNames.map((_, i) => {
    const s = $(`fs-${i}`);
    return s ? parseFloat(s.value) : appState.featureMean[i];
  });
}

// ── SSE: connect and listen ──────────────────────────────────
function connectSSE() {
  if (eventSource) {
    eventSource.close();
  }

  eventSource = new EventSource('/api/train/stream');
  setConnectionBanner('Connecting to live training stream…', true);

  eventSource.onopen = () => {
    setConnectionBanner('Live training stream connected', false);
  };

  eventSource.onmessage = e => {
    let msg;
    try { msg = JSON.parse(e.data); } catch { return; }
    handleEvent(msg);
    if (msg.type === 'complete' || msg.type === 'error') {
      eventSource.close();
      eventSource = null;
      hideConnectionBanner();
    }
  };

  eventSource.onerror = () => {
    setConnectionBanner('Live stream interrupted. Reconnecting…', true);
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }

    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }

    // reconnect only while training
    if (appState.status === APP_STATUS.TRAINING) {
      reconnectTimer = setTimeout(connectSSE, 1600);
    }
  };
}

// ── Event dispatcher ────────────────────────────────────────
function handleEvent(msg) {
  const { type, data } = msg;

  switch (type) {
    case 'ping': break;

    case 'checkpoint':
      if (data.stage) markCheckpoint(data.stage);
      break;

    case 'status':
      updateStatusBar(data.message);
      break;

    case 'data_ready':
      buildFeatureSliders(data.feature_names, data.feature_min, data.feature_max, data.feature_mean);
      appState.classNames = data.class_names;
      markCheckpoint('data');
      loadSamplePresets();
      break;

    case 'sklearn_done':
      showSklearnProgress(data);
      break;

    case 'sklearn_logged':
      appState.sklearnMetrics = data.metrics;
      appState.sklearnRunId   = data.run_id;
      showSklearnRunCard(data);
      markCheckpoint('sklearn');
      break;

    case 'pytorch_progress':
      updatePytorchProgress(data);
      break;

    case 'pytorch_done':
      appState.lossHistory = data.loss_history || [];
      break;

    case 'pytorch_logged':
      appState.pytorchMetrics = data.metrics;
      appState.pytorchRunId   = data.run_id;
      showPytorchRunCard(data);
      markCheckpoint('pytorch');
      break;

    case 'complete':
      setAppStatus(APP_STATUS.READY);
      markCheckpoint('complete');
      onTrainingComplete();
      break;

    case 'error':
      setAppStatus(APP_STATUS.ERROR);
      toast(`Error: ${data.message}`, 'error', 6000);
        updateStatusBar(`Error: ${data.message}`);
      $('train-btn').disabled = false;
        $('train-btn').innerHTML = 'Train Models';
      break;
  }
}

// ── Status bar ──────────────────────────────────────────────
function updateStatusBar(msg) {
  const bar = $('status-bar');
  bar.classList.add('visible');
  $('status-msg').textContent = msg;
}

// ── Sklearn progress card ───────────────────────────────────
function showSklearnProgress(metrics) {
  const card = $('sklearn-progress-card');
  card.classList.add('visible');
  $('sklearn-progress-fill').style.width  = '100%';
  $('sklearn-progress-label').textContent = 'Complete';
  $('sklearn-progress-pct').textContent   = '100%';
  $('sklearn-mini-metrics').innerHTML = `
    <span class="mini-metric">Acc: ${(metrics.accuracy * 100).toFixed(1)}%</span>
    <span class="mini-metric">F1: ${metrics.f1.toFixed(3)}</span>
    <span class="mini-metric">Time: ${metrics.train_time}s</span>
  `;
}

// ── PyTorch progress card ────────────────────────────────────
function updatePytorchProgress(data) {
  const card = $('pytorch-progress-card');
  card.classList.add('visible');

  $('pytorch-progress-fill').style.width    = `${data.pct}%`;
  $('pytorch-progress-label').textContent   = `Epoch ${data.epoch} / ${data.total}`;
  $('pytorch-progress-pct').textContent     = `${data.pct}%`;
  $('pytorch-loss-val').textContent         = data.loss;

  // live loss chart
  if (!lossChartInProgress) {
    const ctx = $('loss-chart-live').getContext('2d');
    lossChartInProgress = new Chart(ctx, {
      type: 'line',
      data: {
        labels:   [],
        datasets: [{
          data:            [],
          borderColor:     '#3b82f6',
          backgroundColor: 'rgba(59,130,246,0.1)',
          borderWidth:     2,
          pointRadius:     0,
          tension:         0.4,
          fill:            true,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation:   { duration: 0 },
        plugins:     { legend: { display: false } },
        scales: {
          x: { display: false },
          y: {
            grid:  { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#8899b4', font: { size: 10 } },
          },
        },
      },
    });
  }

  const now = Date.now();
  if (now - lastLossChartUpdate >= LOSS_CHART_THROTTLE_MS || data.epoch === data.total) {
    lossChartInProgress.data.labels.push(data.epoch);
    lossChartInProgress.data.datasets[0].data.push(data.loss);
    lossChartInProgress.update();
    lastLossChartUpdate = now;
  }
}

// ── Run cards (Step 2) ───────────────────────────────────────
function showSklearnRunCard({ run_id, metrics }) {
  const grid = $('run-cards-grid');
  const card = el('div', 'run-card sklearn-run');
  card.innerHTML = `
    <div class="run-card-header">
      <div>
        <span class="flavor-badge sklearn-badge">mlflow.sklearn</span>
      </div>
      <span class="logged-badge">Logged</span>
    </div>
    <div class="run-id">
      ID ${run_id.slice(0, 16)}…
      <button class="copy-btn" onclick="copyText('${run_id}')" title="Copy Run ID">⎘</button>
    </div>
    <div class="run-metrics">
      <div class="run-metric-item">
        <div class="run-metric-label">Accuracy</div>
        <div class="run-metric-value">${(metrics.accuracy*100).toFixed(2)}%</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">F1 Score</div>
        <div class="run-metric-value">${metrics.f1.toFixed(4)}</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">Log Loss</div>
        <div class="run-metric-value">${metrics.log_loss.toFixed(4)}</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">Train Time</div>
        <div class="run-metric-value">${metrics.train_time}s</div>
      </div>
    </div>`;
  grid.appendChild(card);
  animateCardEntry(card);
  unlock('section-2');
}

function showPytorchRunCard({ run_id, metrics }) {
  const grid = $('run-cards-grid');
  const card = el('div', 'run-card pytorch-run');
  card.innerHTML = `
    <div class="run-card-header">
      <div>
        <span class="flavor-badge pytorch-badge">mlflow.pytorch</span>
      </div>
      <span class="logged-badge">Logged</span>
    </div>
    <div class="run-id">
      ID ${run_id.slice(0, 16)}…
      <button class="copy-btn" onclick="copyText('${run_id}')" title="Copy Run ID">⎘</button>
    </div>
    <div class="run-metrics">
      <div class="run-metric-item">
        <div class="run-metric-label">Accuracy</div>
        <div class="run-metric-value">${(metrics.accuracy*100).toFixed(2)}%</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">F1 Score</div>
        <div class="run-metric-value">${metrics.f1.toFixed(4)}</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">Log Loss</div>
        <div class="run-metric-value">${metrics.log_loss.toFixed(4)}</div>
      </div>
      <div class="run-metric-item">
        <div class="run-metric-label">Train Time</div>
        <div class="run-metric-value">${metrics.train_time}s</div>
      </div>
    </div>`;
  grid.appendChild(card);
  animateCardEntry(card);
}

// ── Training complete → build Steps 3–5 ─────────────────────
function onTrainingComplete() {
  setAppStatus(APP_STATUS.READY);

  const btn = $('train-btn');
  btn.disabled  = false;
  btn.innerHTML = 'Retrain';

  $('reset-btn').classList.remove('hidden');
  updateStatusBar('Both models trained and logged to MLflow.');

  toast('Training complete! Models logged to MLflow.', 'success');

  buildCompareSection();
  buildFinalLossChart();
  applyChartModePreference();
  loadConfusionMatrices();
  unlock('section-3');
  unlock('section-4');
  unlock('section-5');

  // build YAML viewer for both flavors
  loadYaml('sklearn');
  loadYaml('pytorch');
  loadSamplePresets();
  loadRecentRuns();
  loadArtifacts(appState.activeArtifactFlavor || 'sklearn');
  setActivePanel('section-2', { force: true, silent: true });
}

// ── Step 3: Comparison charts ─────────────────────────────────
function buildCompareSection() {
  const sk = appState.sklearnMetrics;
  const pt = appState.pytorchMetrics;
  if (!sk || !pt) return;

  buildMetricCompareCards(sk, pt);
  updateRunSummary(sk, pt);
  buildBarChart(sk, pt);
  buildRadarChart(sk, pt);
}

function updateRunSummary(sk, pt) {
  const strip = $('run-summary-strip');
  if (!strip) return;

  const accWinner = (sk.accuracy >= pt.accuracy) ? 'sklearn' : 'pytorch';
  const speedWinner = (sk.train_time <= pt.train_time) ? 'sklearn' : 'pytorch';
  const lossWinner = (sk.log_loss <= pt.log_loss) ? 'sklearn' : 'pytorch';
  const accGap = Math.abs((sk.accuracy - pt.accuracy) * 100).toFixed(2);

  strip.innerHTML = `
    <div class="metric-badge">
      <span class="metric-badge-label">Performance Leader</span>
      <span class="metric-badge-value">${accWinner}</span>
    </div>
    <div class="metric-badge">
      <span class="metric-badge-label">Accuracy Gap</span>
      <span class="metric-badge-value">${accGap}%</span>
    </div>
    <div class="metric-badge">
      <span class="metric-badge-label">Speed Winner</span>
      <span class="metric-badge-value">${speedWinner}</span>
    </div>
    <div class="metric-badge">
      <span class="metric-badge-label">Loss Winner</span>
      <span class="metric-badge-value">${lossWinner}</span>
    </div>
  `;
  strip.classList.remove('hidden');
}

function buildMetricCompareCards(sk, pt) {
  const metrics = [
    { key: 'accuracy',   label: 'Accuracy',    fmt: v => (v*100).toFixed(2)+'%', higher: true },
    { key: 'f1',         label: 'F1 Score',    fmt: v => v.toFixed(4),            higher: true },
    { key: 'log_loss',   label: 'Log Loss',    fmt: v => v.toFixed(4),            higher: false },
    { key: 'train_time', label: 'Train Time',  fmt: v => v+'s',                   higher: false },
  ];

  const grid = $('metric-compare-grid');
  grid.innerHTML = '';

  metrics.forEach(m => {
    const skv = sk[m.key] ?? 0;
    const ptv = pt[m.key] ?? 0;
    const skWins = m.higher ? skv >= ptv : skv <= ptv;
    const maxV   = Math.max(skv, ptv) || 1;

    const card = el('div', 'metric-compare-card');
    const skTag = skWins ? 'lead' : '';
    const ptTag = !skWins ? 'lead' : '';
    card.innerHTML = `
      <div class="metric-compare-title">${m.label}</div>
      <div class="metric-compare-row">
        <div class="metric-compare-item">
          <span style="color:var(--blue-light);font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em">
            sklearn ${skTag ? '🏆' : ''}
          </span>
          <span class="boxed-value">
            ${m.fmt(skv)}
          </span>
        </div>
        <div class="metric-compare-bar bar-sklearn" style="width:${(skv/maxV*100).toFixed(1)}%"></div>
        <div class="metric-compare-item" style="margin-top:14px">
          <span style="color:#f87171;font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em">
            pytorch ${ptTag ? '🏆' : ''}
          </span>
          <span class="boxed-value">
            ${m.fmt(ptv)}
          </span>
        </div>
        <div class="metric-compare-bar bar-pytorch" style="width:${(ptv/maxV*100).toFixed(1)}%"></div>
      </div>`;
    grid.appendChild(card);
  });

  animateMetricCards();
}

function buildBarChart(sk, pt) {
  const ctx  = $('bar-chart').getContext('2d');
  const labels = ['Accuracy', 'F1 Score', 'Log Loss', 'Train Time (s)'];
  const skData = [sk.accuracy, sk.f1, sk.log_loss, sk.train_time];
  const ptData = [pt.accuracy, pt.f1, pt.log_loss, pt.train_time];

  if (barChart) barChart.destroy();
  barChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'sklearn (RF)',
          data:            skData,
          backgroundColor: 'rgba(79,142,247,0.7)',
          borderColor:     '#4f8ef7',
          borderWidth:     1,
          borderRadius:    6,
        },
        {
          label: 'pytorch (MLP)',
          data:            ptData,
          backgroundColor: 'rgba(248,113,113,0.7)',
          borderColor:     '#3b82f6',
          borderWidth:     1,
          borderRadius:    6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#8899b4', font: { size: 11 } } },
      },
      scales: {
        x: { ticks: { color: '#8899b4' }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#8899b4' }, grid: { color: 'rgba(255,255,255,0.04)' } },
      },
    },
  });
}

function buildRadarChart(sk, pt) {
  const ctx    = $('radar-chart').getContext('2d');
  const norm   = (v, max) => parseFloat((v / max * 100).toFixed(2));
  const maxA   = 1, maxF = 1, maxL = Math.max(sk.log_loss, pt.log_loss) || 1;
  const maxT   = Math.max(sk.train_time, pt.train_time) || 1;

  if (radarChart) radarChart.destroy();
  radarChart = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: ['Accuracy', 'F1 Score', 'Low Loss', 'Speed'],
      datasets: [
        {
          label: 'sklearn (RF)',
          data: [
            norm(sk.accuracy, maxA),
            norm(sk.f1, maxF),
            norm(maxL - sk.log_loss, maxL),
            norm(maxT - sk.train_time, maxT),
          ],
          borderColor:     '#4f8ef7',
          backgroundColor: 'rgba(79,142,247,0.15)',
          pointBackgroundColor: '#4f8ef7',
          borderWidth: 2,
        },
        {
          label: 'pytorch (MLP)',
          data: [
            norm(pt.accuracy, maxA),
            norm(pt.f1, maxF),
            norm(maxL - pt.log_loss, maxL),
            norm(maxT - pt.train_time, maxT),
          ],
          borderColor:     '#3b82f6',
          backgroundColor: 'rgba(248,113,113,0.12)',
          pointBackgroundColor: '#f87171',
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#8899b4', font: { size: 11 } } } },
      scales: {
        r: {
          grid:        { color: 'rgba(255,255,255,0.08)' },
          angleLines:  { color: 'rgba(255,255,255,0.08)' },
          ticks:       { display: false },
          pointLabels: { color: '#8899b4', font: { size: 11 } },
        },
      },
    },
  });
}

function buildFinalLossChart() {
  const history = appState.lossHistory;
  if (!history || history.length === 0) return;
  const ctx = $('loss-chart-final').getContext('2d');
  if (lossChart) lossChart.destroy();
  lossChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels:   history.map((_, i) => i + 1),
      datasets: [{
        label:           'Training Loss',
        data:            history,
        borderColor:     '#3b82f6',
        backgroundColor: 'rgba(59,130,246,0.1)',
        borderWidth:     2,
        pointRadius:     0,
        tension:         0.4,
        fill:            true,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#8899b4', font: { size: 11 } } } },
      scales: {
        x: {
          ticks: { color: '#8899b4', maxTicksLimit: 10 },
          grid:  { color: 'rgba(255,255,255,0.04)' },
          title: { display: true, text: 'Epoch', color: '#8899b4' },
        },
        y: {
          ticks: { color: '#8899b4' },
          grid:  { color: 'rgba(255,255,255,0.04)' },
          title: { display: true, text: 'Loss', color: '#8899b4' },
        },
      },
    },
  });
}

function toggleChart() {
  const barWrap   = $('bar-chart-wrap');
  const radarWrap = $('radar-chart-wrap');
  const btn       = $('toggle-chart-btn');
  if (activeChart === 'bar') {
    barWrap.classList.add('hidden');
    radarWrap.classList.remove('hidden');
    btn.textContent = 'Bar Chart';
    activeChart = 'radar';
  } else {
    radarWrap.classList.add('hidden');
    barWrap.classList.remove('hidden');
    btn.textContent = 'Radar Chart';
    activeChart = 'bar';
  }

  try {
    localStorage.setItem(STORAGE_KEYS.CHART_MODE, activeChart);
  } catch (_) { /* ignore storage errors */ }
}

function applyChartModePreference() {
  try {
    const saved = localStorage.getItem(STORAGE_KEYS.CHART_MODE);
    if (saved === 'bar' || saved === 'radar') {
      activeChart = saved;
    }
  } catch (_) { /* ignore storage errors */ }

  if (activeChart === 'radar') {
    const barWrap = $('bar-chart-wrap');
    const radarWrap = $('radar-chart-wrap');
    const btn = $('toggle-chart-btn');
    if (barWrap && radarWrap && btn) {
      barWrap.classList.add('hidden');
      radarWrap.classList.remove('hidden');
      btn.textContent = 'Bar Chart';
    }
  }
}

// ── Confusion matrices ───────────────────────────────────────
function loadConfusionMatrices() {
  ['sklearn', 'pytorch'].forEach(flavor => {
    apiRequest(`/api/confusion_matrix/${flavor}`, {}, { suppressToast: true })
      .then(d => {
        const img = $(`cm-${flavor}`);
        if (img && d.image) {
          img.src = `data:image/png;base64,${d.image}`;
          img.classList.remove('hidden');
        }
      })
      .catch(() => {
        const img = $(`cm-${flavor}`);
        if (img) img.classList.add('hidden');
      });
  });
}

// ── Step 4: Inference ────────────────────────────────────────
async function runInference() {
  if (appState.status !== APP_STATUS.READY) {
    toast('Train both models first, then run inference.', 'info');
    return;
  }

  const features = getSliderValues();
  if (!features.length) { toast('Feature sliders not initialized.', 'error'); return; }

  const btn = $('predict-btn');
  btn.disabled  = true;
  btn.innerHTML = '<span class="spinner"></span> Predicting…';

  try {
    const data = await apiRequest('/api/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ features }),
    });

    appState.lastInference = {
      timestamp: new Date().toISOString(),
      input_features: features,
      output: data,
    };

    renderInferenceResults(data);
    renderPredictionAnalysis(data);
  } catch (e) {
    toast('Inference failed: ' + e.message, 'error', 5000);
  } finally {
    btn.disabled  = false;
    btn.innerHTML = 'Run Predictions';
  }
}

function renderInferenceResults(data) {
  const panel = $('inference-results');
  panel.innerHTML = '';

  ['sklearn', 'pytorch'].forEach(flavor => {
    const r = data[flavor];
    const classNames = data.class_names;
    const isWinner   = r.pred === data.sklearn.pred && r.pred === data.pytorch.pred
      ? false
      : Math.max(...r.probs) >= Math.max(...(flavor === 'sklearn' ? data.pytorch.probs : data.sklearn.probs));

    const colors = { sklearn: '#4f8ef7', pytorch: '#f87171' };
    const labels = { sklearn: 'sklearn · RF', pytorch: 'pytorch · MLP' };

    const block = el('div', `result-model-block ${flavor}-block${isWinner ? ' winner' : ''}`);
    const barsHTML = classNames.map((c, i) => `
      <div class="conf-row">
        <span class="conf-class-name">${c}</span>
        <div class="conf-bar-wrap">
          <div class="conf-bar-fill" style="width:${(r.probs[i]*100).toFixed(1)}%;background:${colors[flavor]}"></div>
        </div>
        <span class="conf-pct">${(r.probs[i]*100).toFixed(1)}%</span>
      </div>`).join('');

    block.innerHTML = `
      <div class="result-header">
        <span class="result-label ${flavor}-label">${labels[flavor]}</span>
        <div class="result-class-badge">
          <span class="result-arrow">→</span>
          <span class="result-class-name">${r.label}</span>
          ${isWinner ? '<span class="confident-tag">Confidence Peak</span>' : ''}
        </div>
      </div>
      <div class="confidence-bars">${barsHTML}</div>`;

    panel.appendChild(block);
  });

  animateInferenceBlocks();
}

function renderPredictionAnalysis(data) {
  const box = $('prediction-analysis');
  if (!box || !data?.class_names) return;

  const sk = data.sklearn;
  const pt = data.pytorch;
  const disagree = sk.pred !== pt.pred;

  const rows = data.class_names.map((name, idx) => {
    const skp = sk.probs[idx] || 0;
    const ptp = pt.probs[idx] || 0;
    const delta = Math.abs(skp - ptp) * 100;
    const winner = skp === ptp ? 'tie' : (skp > ptp ? 'sklearn' : 'pytorch');

    return `
      <div class="analysis-row">
        <span>${name}</span>
        <span class="delta">Δ ${(delta).toFixed(2)}%</span>
        <span class="winner">${winner}</span>
      </div>`;
  }).join('');

  box.innerHTML = `
    <div class="analysis-title" style="margin-bottom:20px;font-size:1.1rem;font-weight:700">Confidence Analysis</div>
    <div class="analysis-row" style="background:rgba(59,130,246,0.05);border-color:rgba(59,130,246,0.1);margin-bottom:16px">
      <span>Consensus Mapping</span>
      <span class="delta" style="color:#fff">${disagree ? 'DISAGREE' : 'AGREE'}</span>
      <span class="winner" style="background:${disagree ? 'rgba(248,113,113,0.1)' : 'rgba(16,185,129,0.1)'};color:${disagree ? '#f87171' : '#10b981'};border-color:${disagree ? 'rgba(248,113,113,0.2)' : 'rgba(16,185,129,0.2)'}">
        ${disagree ? 'review' : 'stable'}
      </span>
    </div>
    <div style="display:flex;flex-direction:column;gap:4px">
      ${rows}
    </div>
  `;
}

function exportInference() {
  if (!appState.lastInference) {
    toast('Run inference first, then export.', 'info');
    return;
  }

  const blob = new Blob([JSON.stringify(appState.lastInference, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `inference-${Date.now()}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  toast('Inference JSON exported', 'success', 1800);
}

// ── Step 5: Flavor Explorer ──────────────────────────────────
const FLAVORS = [
  { id: 'sklearn',     token: 'SK', name: 'mlflow.sklearn',     desc: 'Scikit-learn estimators. Saves as pickle + conda env.', used: 'sklearn' },
  { id: 'pytorch',     token: 'PT', name: 'mlflow.pytorch',     desc: 'PyTorch nn.Module. Saves full model state dict.', used: 'pytorch' },
  { id: 'tensorflow',  token: 'TF', name: 'mlflow.tensorflow',  desc: 'Keras / TF SavedModel format with signatures.' },
  { id: 'xgboost',     token: 'XG', name: 'mlflow.xgboost',     desc: 'XGBoost boosters with native XGBoost JSON format.' },
  { id: 'lightgbm',    token: 'LG', name: 'mlflow.lightgbm',    desc: 'LightGBM models with feature importance logging.' },
  { id: 'onnx',        token: 'ON', name: 'mlflow.onnx',        desc: 'ONNX graph — interoperable across runtimes.' },
  { id: 'pyfunc',      token: 'PY', name: 'mlflow.pyfunc',      desc: 'Universal wrapper — any Python model as a flavor.' },
  { id: 'statsmodels', token: 'SM', name: 'mlflow.statsmodels', desc: 'Classical statistics: OLS, GLM, ARIMA and more.' },
];

function buildFlavorExplorer() {
  const grid = $('flavors-grid');
  FLAVORS.forEach(f => {
    const card = el('div', `flavor-card${f.used ? ' active-flavor active-' + f.used : ''}`);
    card.dataset.flavorId = f.id;
    card.innerHTML = `
      ${f.used ? `<span class="used-tag ${f.used}-tag">Used</span>` : ''}
      <div class="flavor-token">${f.token}</div>
      <div class="flavor-name">${f.name}</div>
      <div class="flavor-desc">${f.desc}</div>`;
    if (f.used) {
      card.addEventListener('click', () => loadYamlAndShow(f.id));
      card.title = 'Click to view MLmodel YAML';
    }
    grid.appendChild(card);
  });
}

async function loadYaml(flavor) {
  try {
    const d = await apiRequest(`/api/mlmodel_yaml/${flavor}`, {}, { suppressToast: true });
    const el2 = $(`yaml-${flavor}`);
    if (el2 && d.yaml) {
      el2.textContent = d.yaml;
    }
  } catch (_) { /* silently ignore if not ready */ }
}

async function loadYamlAndShow(flavor) {
  await loadYaml(flavor);
  const viewer = $('yaml-viewer');
  viewer.classList.remove('hidden');
  $('yaml-flavor-title').textContent = `MLmodel YAML — mlflow.${flavor}`;
  const content = $(`yaml-${flavor}`);
  $('yaml-display').textContent = content ? content.textContent : 'Not available yet (run training first).';
}

function closeYaml() {
  $('yaml-viewer').classList.add('hidden');
}

async function loadSamplePresets() {
  try {
    const data = await apiRequest('/api/samples?count=6', {}, { suppressToast: true });
    const row = $('sample-presets');
    if (!row) return;
    row.innerHTML = '';

    const samples = data.samples || [];
    if (!samples.length) {
      row.innerHTML = '<span class="sample-chip muted">No samples available</span>';
      return;
    }

    samples.forEach(sample => {
      const btn = el('button', 'sample-chip');
      btn.type = 'button';
      btn.textContent = `${sample.label} #${sample.sample_id}`;
      btn.addEventListener('click', () => applySamplePreset(sample));
      row.appendChild(btn);
    });
  } catch {
    const row = $('sample-presets');
    if (row) row.innerHTML = '<span class="sample-chip muted">Sample presets unavailable</span>';
  }
}

function applySamplePreset(sample) {
  if (!sample?.features || !Array.isArray(sample.features)) return;
  sample.features.forEach((value, i) => {
    const slider = $(`fs-${i}`);
    const valueNode = $(`fv-${i}`);
    if (!slider || !valueNode) return;
    slider.value = String(value);
    valueNode.textContent = parseFloat(slider.value).toFixed(3);
  });
  toast(`Loaded sample ${sample.sample_id} (${sample.label})`, 'info', 1500);
}

async function loadRecentRuns() {
  try {
    const data = await apiRequest('/api/runs/recent?limit=12', {}, { suppressToast: true });
    appState.recentRuns = data.runs || [];
    renderRecentRuns(appState.recentRuns);
    populateRunSelectors(appState.recentRuns);
  } catch {
    renderRecentRuns([]);
  }
}

function renderRecentRuns(runs) {
  const container = $('recent-runs-list');
  if (!container) return;
  container.innerHTML = '';

  if (!runs.length) {
    container.innerHTML = '<div class="history-run-card">No runs yet. Train models to populate this view.</div>';
    return;
  }

  runs.forEach(run => {
    const flavorRaw = (run.flavor || '').toLowerCase();
    const flavor = flavorRaw.includes('pytorch') ? 'pytorch' : 'sklearn';
    const m = run.metrics || {};
    const card = el('div', 'history-run-card');
    card.innerHTML = `
      <span class="history-run-flavor ${flavor}">${flavor}</span>
      <div class="history-run-meta">
        <span class="history-run-id">${run.run_id.slice(0, 16)}…</span>
        <span class="history-run-metrics">
          <span class="mini-metric-chip">acc ${(m.accuracy ?? 0).toFixed ? (m.accuracy ?? 0).toFixed(4) : m.accuracy}</span>
          <span class="mini-metric-chip">f1 ${(m.f1 ?? 0).toFixed ? (m.f1 ?? 0).toFixed(4) : m.f1}</span>
        </span>
      </div>
      <button class="copy-btn" title="Copy Run ID">⎘</button>
    `;
    const copyBtn = card.querySelector('.copy-btn');
    if (copyBtn) copyBtn.addEventListener('click', () => copyText(run.run_id));
    container.appendChild(card);
  });
}

function populateRunSelectors(runs) {
  const a = $('run-a-select');
  const b = $('run-b-select');
  if (!a || !b) return;

  const options = ['<option value="">Select run</option>'].concat(
    runs.map(run => `<option value="${run.run_id}">${run.run_name || 'run'} · ${run.run_id.slice(0, 10)}…</option>`)
  ).join('');

  a.innerHTML = options;
  b.innerHTML = options;

  if (runs.length > 1) {
    a.value = runs[0].run_id;
    b.value = runs[1].run_id;
  }
}

async function compareSelectedRuns() {
  const runA = $('run-a-select')?.value;
  const runB = $('run-b-select')?.value;
  const output = $('run-compare-output');

  if (!runA || !runB) {
    if (output) output.textContent = 'Select two runs to compare.';
    return;
  }

  if (runA === runB) {
    if (output) output.textContent = 'Choose two different runs for comparison.';
    return;
  }

  try {
    const data = await apiRequest('/api/runs/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id_a: runA, run_id_b: runB }),
    });

    const winner = data.winner === 'tie'
      ? 'Tie'
      : (data.winner === 'run_a' ? data.run_a.run_id : data.run_b.run_id);

    if (output) {
      output.innerHTML = `
        <div class="metric-badge" style="min-width:100%;background:rgba(16,185,129,0.05);border-color:rgba(16,185,129,0.1)">
          <span class="metric-badge-label">Comparison Result</span>
          <span class="metric-badge-value" style="font-size:1.4rem;color:#10b981">🏆 Run ${winner === 'Tie' ? 'Tie' : winner.slice(0,12) + '...'} Wins</span>
        </div>
        <div style="display:flex;gap:12px;margin-top:12px">
           <div class="mini-metric-chip" style="flex:1;text-align:center;padding:12px">Run A: ${data.score.run_a.toFixed(4)}</div>
           <div class="mini-metric-chip" style="flex:1;text-align:center;padding:12px">Run B: ${data.score.run_b.toFixed(4)}</div>
        </div>
      `;
    }
  } catch (err) {
    if (output) output.textContent = err.message;
  }
}

async function loadArtifacts(flavor) {
  appState.activeArtifactFlavor = flavor;
  const skBtn = $('artifact-sklearn-btn');
  const ptBtn = $('artifact-pytorch-btn');
  if (skBtn) skBtn.classList.toggle('active', flavor === 'sklearn');
  if (ptBtn) ptBtn.classList.toggle('active', flavor === 'pytorch');

  try {
    const data = await apiRequest(`/api/model_artifacts/${flavor}`, {}, { suppressToast: true });
    appState.artifactBundle = data.artifacts || null;
    renderArtifactPreview();
  } catch {
    appState.artifactBundle = null;
    renderArtifactPreview();
  }
}

function renderArtifactPreview() {
  const output = $('artifact-preview-content');
  const fileSelect = $('artifact-file-select');
  if (!output || !fileSelect) return;

  const fileName = fileSelect.value;
  if (!appState.artifactBundle) {
    output.textContent = 'Artifact preview unavailable. Train models first.';
    return;
  }

  const text = appState.artifactBundle[fileName];
  output.textContent = text || `${fileName} not available for this artifact.`;
}

async function pollHealth() {
  try {
    await apiRequest('/api/health', {}, { suppressToast: true });
    if (appState.status !== APP_STATUS.TRAINING) hideConnectionBanner();
  } catch {
    setConnectionBanner('Server health check failed. Retrying…', true);
  }
}

function startHealthPolling() {
  if (healthTimer) clearInterval(healthTimer);
  healthTimer = setInterval(pollHealth, 15000);
}

// ── Copy helper ──────────────────────────────────────────────
function copyText(text) {
  navigator.clipboard.writeText(text).then(() => toast('Copied to clipboard!', 'success', 2000));
}

// ── Train button handler ─────────────────────────────────────
async function startTraining() {
  if (appState.status === APP_STATUS.TRAINING) return;
  setAppStatus(APP_STATUS.TRAINING);
  resetCheckpoints();
  setActivePanel('section-1', { force: true, silent: true });

  // reset progress cards
  $('sklearn-progress-card').classList.remove('visible');
  $('pytorch-progress-card').classList.remove('visible');
  if (lossChartInProgress) { lossChartInProgress.destroy(); lossChartInProgress = null; }
  $('run-cards-grid').innerHTML = '';
  $('metric-compare-grid').innerHTML = '';
  $('run-summary-strip')?.classList.add('hidden');
  $('prediction-analysis').innerHTML = '';
  $('inference-results').innerHTML = `
    <div class="results-placeholder">
      <div class="placeholder-icon">MODEL</div>
      Run both models to see predictions here.
    </div>`;

  const btn = $('train-btn');
  btn.disabled  = true;
  btn.innerHTML = '<span class="spinner"></span> Training…';

  const params = getTrainingParams();
  saveParamsToStorage();

  // connect SSE first, then POST
  connectSSE();
  await new Promise(r => setTimeout(r, 200));

  try {
    await apiRequest('/api/train', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(params),
    });
  } catch (e) {
    toast('Failed to start training: ' + e.message, 'error');
    btn.disabled  = false;
    btn.innerHTML = 'Train Models';
    setAppStatus(APP_STATUS.IDLE);
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
  }
}

// ── Reset ────────────────────────────────────────────────────
async function resetAll() {
  setAppStatus(APP_STATUS.RESETTING);

  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }

  await apiRequest('/api/reset', { method: 'POST' }, { suppressToast: true });
  setAppStatus(APP_STATUS.IDLE);
  appState.sklearnMetrics = null;
  appState.pytorchMetrics = null;
  appState.lastInference = null;
  appState.artifactBundle = null;

  $('train-btn').disabled  = false;
  $('train-btn').innerHTML = 'Train Models';
  $('reset-btn').classList.add('hidden');
  $('status-bar').classList.remove('visible');
  $('sklearn-progress-card').classList.remove('visible');
  $('pytorch-progress-card').classList.remove('visible');
  $('run-cards-grid').innerHTML = '';
  $('metric-compare-grid').innerHTML = '';
  $('run-summary-strip')?.classList.add('hidden');
  $('prediction-analysis').innerHTML = '';
  $('run-compare-output').textContent = '';
  $('cm-sklearn').src = '';
  $('cm-pytorch').src = '';
  $('flavors-grid').innerHTML = '';
  $('yaml-viewer').classList.add('hidden');
  $('artifact-preview-content').textContent = 'Select a flavor to preview artifacts.';
  $('inference-results').innerHTML = `
    <div class="results-placeholder">
      <div class="placeholder-icon">MODEL</div>
      Run both models to see predictions here.
    </div>`;
  $('feature-sliders').innerHTML = `
    <div style="color:var(--text-dim);font-size:0.82rem;padding:20px 0;">
      Feature sliders will appear after training.
    </div>`;
  $('sample-presets').innerHTML = '<span class="sample-chip muted">Available after data is loaded</span>';

  if (barChart)  { barChart.destroy();  barChart  = null; }
  if (radarChart){ radarChart.destroy(); radarChart = null; }
  if (lossChart) { lossChart.destroy(); lossChart = null; }
  if (lossChartInProgress) { lossChartInProgress.destroy(); lossChartInProgress = null; }

  // re-lock sections
  ['section-2','section-3','section-4','section-5'].forEach(id => {
    const sec = $(id);
    if (sec) sec.classList.add('locked');
  });

  buildFlavorExplorer();
  resetCheckpoints();
  setActivePanel('section-1', { force: true, silent: true });
  toast('Reset complete. Ready to retrain.', 'info');
}

// ── Init ─────────────────────────────────────────────────────
function isTypingTarget(target) {
  if (!target) return false;
  const tag = (target.tagName || '').toLowerCase();
  return tag === 'input' || tag === 'textarea' || tag === 'select' || target.isContentEditable;
}

function registerKeyboardShortcuts() {
  document.addEventListener('keydown', event => {
    if (event.metaKey || event.ctrlKey || event.altKey || isTypingTarget(event.target)) return;

    const key = event.key.toLowerCase();
    if (key === 't') {
      event.preventDefault();
      startTraining();
    } else if (key === 'p') {
      event.preventDefault();
      runInference();
    } else if (key === 'r') {
      event.preventDefault();
      resetAll();
    } else if (key === 'c') {
      event.preventDefault();
      toggleChart();
    } else if (key === 'e') {
      event.preventDefault();
      exportInference();
    } else if (event.key === '[') {
      event.preventDefault();
      stepPanel(-1);
    } else if (event.key === ']') {
      event.preventDefault();
      stepPanel(1);
    }
  });
}

async function restoreExistingSession() {
  try {
    const statusPayload = await apiRequest('/api/status', {}, { suppressToast: true });
    const status = statusPayload.status;

    if (status === APP_STATUS.TRAINING) {
      setAppStatus(APP_STATUS.TRAINING);
      connectSSE();
      $('train-btn').disabled = true;
      $('train-btn').innerHTML = '<span class="spinner"></span> Training…';
      setActivePanel('section-1', { force: true, silent: true });
      return;
    }

    if (status !== APP_STATUS.READY) {
      setAppStatus(APP_STATUS.IDLE);
      setActivePanel('section-1', { force: true, silent: true });
      return;
    }

    const res = await apiRequest('/api/results', {}, { suppressToast: true });
    appState.sklearnMetrics = res.sklearn.metrics;
    appState.pytorchMetrics = res.pytorch.metrics;
    appState.sklearnRunId = res.sklearn.run_id;
    appState.pytorchRunId = res.pytorch.run_id;
    setAppStatus(APP_STATUS.READY);

    showSklearnRunCard({ run_id: res.sklearn.run_id, metrics: res.sklearn.metrics });
    showPytorchRunCard({ run_id: res.pytorch.run_id, metrics: res.pytorch.metrics });
    buildCompareSection();
    buildFinalLossChart();
    applyChartModePreference();
    loadConfusionMatrices();
    loadYaml('sklearn');
    loadYaml('pytorch');

    const fi = await apiRequest('/api/feature_info', {}, { suppressToast: true });
    buildFeatureSliders(fi.feature_names, fi.feature_min, fi.feature_max, fi.feature_mean);
    appState.classNames = fi.class_names;

    ['section-2', 'section-3', 'section-4', 'section-5'].forEach(unlock);
    setActivePanel('section-3', { force: true, silent: true });
    $('train-btn').innerHTML = 'Retrain';
    $('reset-btn').classList.remove('hidden');
    toast('Restored previous training session.', 'info');
  } catch {
    setAppStatus(APP_STATUS.IDLE);
    setActivePanel('section-1', { force: true, silent: true });
  }
}

document.addEventListener('DOMContentLoaded', () => {

// --- Premium Chart.js Defaults ---
Chart.defaults.color = '#71717a';
Chart.defaults.font.family = "'JetBrains Mono', monospace";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(9, 9, 11, 0.9)';
Chart.defaults.plugins.tooltip.titleColor = '#fafafa';
Chart.defaults.plugins.tooltip.bodyColor = '#a1a1aa';
Chart.defaults.plugins.tooltip.borderColor = 'rgba(255, 255, 255, 0.1)';
Chart.defaults.plugins.tooltip.borderWidth = 1;
Chart.defaults.plugins.tooltip.cornerRadius = 6;
Chart.defaults.plugins.tooltip.padding = 10;
Chart.defaults.elements.bar.borderRadius = 4;
Chart.defaults.elements.line.tension = 0.4; // smooth curves
Chart.defaults.elements.line.borderWidth = 2;
Chart.defaults.elements.point.radius = 0;
Chart.defaults.elements.point.hoverRadius = 6;
Chart.defaults.scale.grid.color = 'rgba(255, 255, 255, 0.03)';
Chart.defaults.scale.grid.borderColor = 'transparent';
// ----------------------------------

  [
    ['sl-n-estimators', 'dv-n-estimators'],
    ['sl-max-depth', 'dv-max-depth'],
    ['sl-epochs', 'dv-epochs'],
    ['sl-lr', 'dv-lr'],
    ['sl-hidden1', 'dv-hidden1'],
    ['sl-hidden2', 'dv-hidden2'],
  ].forEach(([s, d]) => initSlider(s, d));

  restoreParamsFromStorage();
  updateTrainingEstimate();
  updateParamHint();
  resetCheckpoints();
  registerSidebarNavigation();
  setActivePanel('section-1', { force: true, silent: true });

  $('train-btn').addEventListener('click', startTraining);
  $('reset-btn').addEventListener('click', resetAll);
  $('predict-btn').addEventListener('click', runInference);
  $('toggle-chart-btn').addEventListener('click', toggleChart);
  $('close-yaml-btn').addEventListener('click', closeYaml);
  $('compare-runs-btn').addEventListener('click', compareSelectedRuns);
  $('artifact-file-select').addEventListener('change', renderArtifactPreview);
  $('artifact-sklearn-btn').addEventListener('click', () => loadArtifacts('sklearn'));
  $('artifact-pytorch-btn').addEventListener('click', () => loadArtifacts('pytorch'));
  $('export-inference-btn').addEventListener('click', exportInference);

  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => setPreset(btn.dataset.preset));
  });

  buildFlavorExplorer();
  updateSidebarState();
  applyChartModePreference();
  registerKeyboardShortcuts();
  initHumanMotion();
  startHealthPolling();
  pollHealth();

  loadRecentRuns();
  loadSamplePresets();
  loadArtifacts('sklearn');
  apiRequest('/api/feature_info', {}, { suppressToast: true })
    .then(fi => {
      buildFeatureSliders(fi.feature_names, fi.feature_min, fi.feature_max, fi.feature_mean);
      appState.classNames = fi.class_names || [];
    })
    .catch(() => { /* ignore before training */ });
  restoreExistingSession();
  updateStatusBar('System Idle');
});


// Responsive header on scroll
window.addEventListener('scroll', () => {
  const header = document.querySelector('.header');
  if (window.scrollY > 20) {
    header.classList.add('scrolled');
  } else {
    header.classList.remove('scrolled');
  }
});
