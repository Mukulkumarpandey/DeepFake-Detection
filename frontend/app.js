/* ══════════════════════════════════════════════════════
   DeepSentinel — app.js
   Full frontend logic: tabs, file upload, detection,
   webcam, history, waveform, confidence animation
   ══════════════════════════════════════════════════════ */

const API = '';   // same origin — FastAPI serves both

/* ── Tab Navigation ──────────────────────────────────── */
const tabMap = {
  video:   { nav: 'navVideo',   panel: 'tabVideo'   },
  audio:   { nav: 'navAudio',   panel: 'tabAudio'   },
  webcam:  { nav: 'navWebcam',  panel: 'tabWebcam'  },
  history: { nav: 'navHistory', panel: 'tabHistory' },
};

function switchTab(name) {
  Object.entries(tabMap).forEach(([key, { nav, panel }]) => {
    const isActive = key === name;
    document.getElementById(nav).classList.toggle('active', isActive);
    document.getElementById(panel).classList.toggle('active', isActive);
    document.getElementById(panel).classList.toggle('hidden', !isActive);
  });
  if (name === 'history') loadHistory();
}

document.querySelectorAll('.nav-link').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    switchTab(link.dataset.tab);
  });
});

/* ── Ethical Banner ──────────────────────────────────── */
document.getElementById('closeBanner').addEventListener('click', () => {
  document.getElementById('ethicalBanner').classList.add('hidden');
});

/* ── Toast Notifications ─────────────────────────────── */
function showToast(msg, type = 'info') {
  const c = document.getElementById('toastContainer');
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => t.remove(), 3200);
}

/* ── Loading Overlay ─────────────────────────────────── */
function showLoading(title = 'Analysing…', sub = 'This may take a few seconds') {
  document.getElementById('loadingTitle').textContent = title;
  document.getElementById('loadingSub').textContent = sub;
  document.getElementById('loadingOverlay').classList.remove('hidden');
}
function hideLoading() {
  document.getElementById('loadingOverlay').classList.add('hidden');
}

/* ── File Size Formatter ─────────────────────────────── */
function fmtSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

/* ── Drop Zone Setup ─────────────────────────────────── */
function setupDropZone({ zoneId, inputId, previewId, nameId, sizeId, clearId, detectId, onFile }) {
  const zone    = document.getElementById(zoneId);
  const input   = document.getElementById(inputId);
  const preview = document.getElementById(previewId);
  const nameEl  = document.getElementById(nameId);
  const sizeEl  = document.getElementById(sizeId);
  const clearBtn  = document.getElementById(clearId);
  const detectBtn = document.getElementById(detectId);

  let selectedFile = null;

  function setFile(file) {
    selectedFile = file;
    nameEl.textContent = file.name;
    sizeEl.textContent = fmtSize(file.size);
    preview.classList.remove('hidden');
    detectBtn.disabled = false;
    if (onFile) onFile(file);
  }

  function clearFile() {
    selectedFile = null;
    input.value = '';
    preview.classList.add('hidden');
    detectBtn.disabled = true;
    if (onFile) onFile(null);
  }

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') input.click(); });
  input.addEventListener('change', () => { if (input.files[0]) setFile(input.files[0]); });

  zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', ()  => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  clearBtn.addEventListener('click', clearFile);

  return { getFile: () => selectedFile };
}

/* ─── Confidence Bar ─────────────────────────────────── */
function renderResult({ rootId, prediction, confidence, metaItems }) {
  const root = document.getElementById(rootId);
  const cls  = prediction.toLowerCase();
  const icon = prediction === 'FAKE' ? '🚨' : '✅';

  root.innerHTML = `
    <div class="result-verdict ${cls}">
      <div class="verdict-icon">${icon}</div>
      <div>
        <div class="verdict-label ${cls}">${prediction}</div>
        <div class="verdict-sub">AI deepfake analysis complete</div>
      </div>
    </div>
    <div class="confidence-section">
      <div class="confidence-label">
        <span>Confidence</span>
        <span class="confidence-pct" style="color:var(${prediction === 'FAKE' ? '--c-red' : '--c-green'})">${confidence.toFixed(1)}%</span>
      </div>
      <div class="conf-bar-track">
        <div class="conf-bar-fill ${cls}" id="confBar" style="width:0%"></div>
      </div>
    </div>
    <div class="meta-grid">
      ${metaItems.map(([k, v]) => `
        <div class="meta-item">
          <div class="meta-key">${k}</div>
          <div class="meta-val">${v}</div>
        </div>`).join('')}
    </div>
  `;

  // Animate bar after DOM insert
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      const bar = root.querySelector('#confBar');
      if (bar) bar.style.width = `${confidence}%`;
    });
  });
}

/* ══ VIDEO DETECTION ════════════════════════════════════ */
const { getFile: getVideoFile } = setupDropZone({
  zoneId: 'videoDropZone', inputId: 'videoFileInput',
  previewId: 'videoFilePreview', nameId: 'videoFileName', sizeId: 'videoFileSize',
  clearId: 'videoClearBtn', detectId: 'videoDetectBtn',
  onFile: () => {
    document.getElementById('videoResultCard').classList.add('hidden');
    document.getElementById('videoFramesCard').classList.add('hidden');
  }
});

document.getElementById('videoDetectBtn').addEventListener('click', async () => {
  const file = getVideoFile();
  if (!file) return;

  showLoading('Analysing video…', 'Extracting frames and detecting faces…');
  const fd = new FormData();
  fd.append('file', file);

  try {
    const res = await fetch(`${API}/detect-video`, { method: 'POST', body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || 'Server error');
    const data = await res.json();

    // Render result card
    document.getElementById('videoResultCard').classList.remove('hidden');
    renderResult({
      rootId: 'videoResultContent',
      prediction: data.prediction,
      confidence: data.confidence,
      metaItems: [
        ['Processing Time', `${data.processing_time}s`],
        ['Frames Analysed', data.stats?.total_frames_sampled ?? '—'],
        ['Faces Detected',  data.stats?.total_faces_detected ?? '—'],
        ['Fake Frames',     data.stats?.fake_frames ?? '—'],
      ]
    });

    // Render suspicious frames
    const susp = data.suspicious_frames || [];
    if (susp.length) {
      document.getElementById('videoFramesCard').classList.remove('hidden');
      const grid = document.getElementById('framesGrid');
      grid.innerHTML = susp.map(f => `
        <div class="frame-thumb">
          <img src="data:image/jpeg;base64,${f.thumbnail_b64}" alt="Suspicious frame at ${f.timestamp}s" loading="lazy"/>
          <div class="frame-thumb-info">
            <span>${f.timestamp}s</span>
            <span>${f.confidence}%</span>
          </div>
        </div>
      `).join('');
    }

    // Copy JSON button
    document.getElementById('videoShareBtn').onclick = () => {
      navigator.clipboard.writeText(JSON.stringify(data, null, 2));
      showToast('Result copied to clipboard!', 'success');
    };

    const label = data.prediction === 'FAKE' ? '🚨 FAKE detected!' : '✅ Looks REAL';
    showToast(label, data.prediction === 'FAKE' ? 'error' : 'success');

  } catch (err) {
    showToast(`Error: ${err.message}`, 'error');
  } finally {
    hideLoading();
  }
});

/* ══ AUDIO DETECTION ════════════════════════════════════ */
const { getFile: getAudioFile } = setupDropZone({
  zoneId: 'audioDropZone', inputId: 'audioFileInput',
  previewId: 'audioFilePreview', nameId: 'audioFileName', sizeId: 'audioFileSize',
  clearId: 'audioClearBtn', detectId: 'audioDetectBtn',
  onFile: (file) => {
    document.getElementById('audioResultCard').classList.add('hidden');
    document.getElementById('audioSegmentsCard').classList.add('hidden');
    if (file) drawWaveformPlaceholder();
    else document.getElementById('waveformCanvas').classList.add('hidden');
  }
});

function drawWaveformPlaceholder() {
  const canvas = document.getElementById('waveformCanvas');
  canvas.classList.remove('hidden');
  canvas.width = canvas.offsetWidth || 600;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Animated placeholder bars
  const bars = 80;
  const barW = W / bars;
  for (let i = 0; i < bars; i++) {
    const h = 10 + Math.random() * (H - 15);
    const x = i * barW;
    const gradient = ctx.createLinearGradient(0, 0, 0, H);
    gradient.addColorStop(0, 'rgba(124,58,237,0.8)');
    gradient.addColorStop(1, 'rgba(37,99,235,0.3)');
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.roundRect(x + 1, (H - h) / 2, barW - 2, h, 2);
    ctx.fill();
  }
}

document.getElementById('audioDetectBtn').addEventListener('click', async () => {
  const file = getAudioFile();
  if (!file) return;

  showLoading('Analysing audio…', 'Extracting MFCC features and running model…');
  const fd = new FormData();
  fd.append('file', file);

  try {
    const res = await fetch(`${API}/detect-audio`, { method: 'POST', body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || 'Server error');
    const data = await res.json();

    document.getElementById('audioResultCard').classList.remove('hidden');
    renderResult({
      rootId: 'audioResultContent',
      prediction: data.prediction,
      confidence: data.confidence,
      metaItems: [
        ['Processing Time', `${data.processing_time}s`],
        ['Duration',        `${data.audio_info?.duration_seconds ?? '—'}s`],
        ['Segments',        data.audio_info?.total_segments ?? '—'],
        ['Fake Segments',   data.stats?.fake_segments ?? '—'],
      ]
    });

    // Render segments
    const segs = data.segment_results || [];
    if (segs.length) {
      document.getElementById('audioSegmentsCard').classList.remove('hidden');
      document.getElementById('segmentsList').innerHTML = segs.map(s => `
        <div class="segment-row ${s.prediction.toLowerCase()}">
          <span class="seg-time">${s.start_time}s – ${s.end_time}s</span>
          <span class="seg-label ${s.prediction.toLowerCase()}">${s.prediction}</span>
          <div class="seg-bar">
            <div class="seg-bar-fill ${s.prediction.toLowerCase()}" style="width:${s.confidence}%"></div>
          </div>
          <span class="seg-pct">${s.confidence}%</span>
        </div>
      `).join('');
    }

    document.getElementById('audioShareBtn').onclick = () => {
      navigator.clipboard.writeText(JSON.stringify(data, null, 2));
      showToast('Result copied!', 'success');
    };

    showToast(
      data.prediction === 'FAKE' ? '🚨 Synthetic voice detected!' : '✅ Voice appears REAL',
      data.prediction === 'FAKE' ? 'error' : 'success'
    );

  } catch (err) {
    showToast(`Error: ${err.message}`, 'error');
  } finally {
    hideLoading();
  }
});

/* ══ WEBCAM ══════════════════════════════════════════════ */
let webcamStream = null;
let webcamTimer  = null;
let liveStats    = { frames: 0, fake: 0, real: 0, confs: [] };

const videoEl     = document.getElementById('webcamVideo');
const canvasEl    = document.getElementById('webcamCanvas');
const overlayEl   = document.getElementById('webcamOverlay');
const liveBadge   = document.getElementById('liveBadge');
const liveOverlay = document.getElementById('liveResultOverlay');
const liveLabel   = document.getElementById('liveLabel');
const liveConf    = document.getElementById('liveConfidence');
const startBtn    = document.getElementById('startCamBtn');
const stopBtn     = document.getElementById('stopCamBtn');
const intervalSlider = document.getElementById('intervalSlider');
const intervalVal    = document.getElementById('intervalValue');

intervalSlider.addEventListener('input', () => {
  intervalVal.textContent = `${intervalSlider.value}s`;
  if (webcamTimer) restartWebcamLoop();
});

startBtn.addEventListener('click', async () => {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    videoEl.srcObject = webcamStream;
    overlayEl.classList.add('hidden');
    liveBadge.classList.remove('hidden');
    liveOverlay.classList.remove('hidden');
    startBtn.classList.add('hidden');
    stopBtn.classList.remove('hidden');
    liveStats = { frames: 0, fake: 0, real: 0, confs: [] };
    updateLiveStats();
    startWebcamLoop();
  } catch (err) {
    showToast('Camera access denied or unavailable.', 'error');
  }
});

stopBtn.addEventListener('click', stopWebcam);

function stopWebcam() {
  clearInterval(webcamTimer);
  webcamTimer = null;
  if (webcamStream) { webcamStream.getTracks().forEach(t => t.stop()); webcamStream = null; }
  videoEl.srcObject = null;
  overlayEl.classList.remove('hidden');
  liveBadge.classList.add('hidden');
  liveOverlay.classList.add('hidden');
  startBtn.classList.remove('hidden');
  stopBtn.classList.add('hidden');
}

function startWebcamLoop() {
  const interval = parseInt(intervalSlider.value, 10) * 1000;
  webcamTimer = setInterval(captureAndDetect, interval);
  captureAndDetect();   // immediate first scan
}

function restartWebcamLoop() {
  clearInterval(webcamTimer);
  startWebcamLoop();
}

async function captureAndDetect() {
  if (!webcamStream) return;
  canvasEl.width  = videoEl.videoWidth  || 640;
  canvasEl.height = videoEl.videoHeight || 480;
  const ctx = canvasEl.getContext('2d');
  ctx.drawImage(videoEl, 0, 0);

  canvasEl.toBlob(async (blob) => {
    if (!blob) return;
    const fd = new FormData();
    fd.append('file', blob, 'frame.jpg');
    try {
      const res = await fetch(`${API}/detect-video`, { method: 'POST', body: fd });
      if (!res.ok) return;
      const data = await res.json();

      const pred = data.prediction;
      const conf = data.confidence;
      liveLabel.textContent = pred;
      liveLabel.style.color = pred === 'FAKE' ? 'var(--c-red)' : 'var(--c-green)';
      liveConf.textContent  = `${conf.toFixed(1)}%`;

      liveStats.frames++;
      liveStats.confs.push(conf);
      if (pred === 'FAKE') liveStats.fake++; else liveStats.real++;
      updateLiveStats();
      addLiveHistoryItem(pred, conf);
    } catch (_) { /* silent */ }
  }, 'image/jpeg', 0.8);
}

function updateLiveStats() {
  document.getElementById('statFrames').textContent = liveStats.frames;
  document.getElementById('statFake').textContent   = liveStats.fake;
  document.getElementById('statReal').textContent   = liveStats.real;
  const avg = liveStats.confs.length
    ? (liveStats.confs.reduce((a, b) => a + b, 0) / liveStats.confs.length).toFixed(1) + '%'
    : '—';
  document.getElementById('statConfidence').textContent = avg;
}

function addLiveHistoryItem(pred, conf) {
  const list = document.getElementById('liveHistory');
  const div  = document.createElement('div');
  div.className = `live-history-item ${pred.toLowerCase()}`;
  const ts = new Date().toLocaleTimeString();
  div.innerHTML = `<span>${pred}</span><span>${conf.toFixed(1)}%</span><span>${ts}</span>`;
  list.prepend(div);
  // Keep only last 20
  while (list.children.length > 20) list.lastChild.remove();
}

/* ══ HISTORY ═════════════════════════════════════════════ */
async function loadHistory() {
  const filter  = document.getElementById('historyFilter').value;
  const url     = `${API}/history?limit=100${filter ? `&media_type=${filter}` : ''}`;
  const tbody   = document.getElementById('historyTableBody');
  tbody.innerHTML = '<tr><td colspan="8" class="table-empty">Loading…</td></tr>';

  try {
    const [histRes, statsRes] = await Promise.all([
      fetch(url), fetch(`${API}/stats`)
    ]);

    const { records } = await histRes.json();
    const stats = await statsRes.json();

    // Stats row
    document.getElementById('historyStatsRow').innerHTML = `
      <span class="h-stat">Total: <strong>${stats.total ?? 0}</strong></span>
      <span class="h-stat">FAKE: <strong style="color:var(--c-red)">${stats.fake_count ?? 0}</strong></span>
      <span class="h-stat">REAL: <strong style="color:var(--c-green)">${stats.real_count ?? 0}</strong></span>
      <span class="h-stat">Avg Confidence: <strong>${stats.avg_confidence ? (stats.avg_confidence * 100).toFixed(1) + '%' : '—'}</strong></span>
      <span class="h-stat">Avg Time: <strong>${stats.avg_processing_time ? stats.avg_processing_time.toFixed(2) + 's' : '—'}</strong></span>
    `;

    if (!records.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="table-empty">No history yet. Run a detection!</td></tr>';
      return;
    }

    tbody.innerHTML = records.map(r => {
      const date = new Date(r.timestamp * 1000).toLocaleString();
      return `
        <tr>
          <td>#${r.id}</td>
          <td><span class="tag tag-${r.media_type}">${r.media_type.toUpperCase()}</span></td>
          <td title="${r.filename}">${truncate(r.filename, 28)}</td>
          <td><span class="tag tag-${r.prediction.toLowerCase()}">${r.prediction}</span></td>
          <td>${(r.confidence * 100).toFixed(1)}%</td>
          <td>${r.processing_time.toFixed(2)}s</td>
          <td>${date}</td>
          <td>
            <button class="btn-danger" style="padding:4px 10px;font-size:0.75rem"
              onclick="deleteRecord(${r.id})">🗑</button>
          </td>
        </tr>`;
    }).join('');

  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="table-empty">Failed to load history.</td></tr>`;
  }
}

async function deleteRecord(id) {
  if (!confirm(`Delete record #${id}?`)) return;
  await fetch(`${API}/history/${id}`, { method: 'DELETE' });
  loadHistory();
  showToast('Record deleted.', 'success');
}

document.getElementById('refreshHistoryBtn').addEventListener('click', loadHistory);
document.getElementById('historyFilter').addEventListener('change', loadHistory);

document.getElementById('clearHistoryBtn').addEventListener('click', async () => {
  if (!confirm('Clear ALL detection history?')) return;
  await fetch(`${API}/history`, { method: 'DELETE' });
  loadHistory();
  showToast('History cleared.', 'success');
});

function truncate(str, n) {
  return str.length > n ? str.slice(0, n) + '…' : str;
}

/* ── Polyfill roundRect for older browsers ────────────── */
if (!CanvasRenderingContext2D.prototype.roundRect) {
  CanvasRenderingContext2D.prototype.roundRect = function(x, y, w, h, r) {
    this.beginPath();
    this.moveTo(x + r, y);
    this.lineTo(x + w - r, y);
    this.quadraticCurveTo(x + w, y, x + w, y + r);
    this.lineTo(x + w, y + h - r);
    this.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    this.lineTo(x + r, y + h);
    this.quadraticCurveTo(x, y + h, x, y + h - r);
    this.lineTo(x, y + r);
    this.quadraticCurveTo(x, y, x + r, y);
    this.closePath();
  };
}

/* ── Init ─────────────────────────────────────────────── */
switchTab('video');
