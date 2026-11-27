'use strict';
// Manga Sanitizer v13.0 — single-file build (drop-in replacement for the v12 script.js).
(() => {
  const VERSION = 'v13.0';
  const $ = (id) => document.getElementById(id);

  // ───────────────────────── Logging (batched + capped, avoids O(n²) textContent growth) ─────────────────────────
  const LOG_MAX = 600;
  const logLines = [($('log') && $('log').textContent) || ''];
  let logQueued = false;
  function flushLog() {
    logQueued = false;
    const el = $('log'); if (!el) return;
    if (logLines.length > LOG_MAX) logLines.splice(0, logLines.length - LOG_MAX);
    el.textContent = logLines.join('\n');
    el.scrollTop = el.scrollHeight;
  }
  function log(m) {
    logLines.push(String(m));
    if (logLines.length > LOG_MAX * 2) logLines.splice(0, logLines.length - LOG_MAX);
    if (!logQueued) { logQueued = true; (window.requestAnimationFrame || setTimeout)(flushLog); }
  }
  const setPhase = (t, s) => { $('phaseText').textContent = t; if (s !== undefined) $('speedText').textContent = s; };

  // ───────────────────────── Cooperative scheduling ─────────────────────────
  // Yield only when the time budget is spent (setTimeout(0) per step costs ≥4 ms each once nested).
  const yieldNow = (typeof scheduler !== 'undefined' && typeof scheduler.yield === 'function')
    ? () => scheduler.yield()
    : (() => {
      const ch = new MessageChannel(), q = [];
      ch.port1.onmessage = () => { const r = q.shift(); if (r) r(); };
      return () => new Promise((r) => { q.push(r); ch.port2.postMessage(0); });
    })();
  let lastYield = performance.now();
  async function maybeYield(budgetMs = 12) {
    if (performance.now() - lastYield >= budgetMs) { await yieldNow(); lastYield = performance.now(); }
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  function withTimeout(p, ms, what) {
    let t; return Promise.race([p, new Promise((_, rej) => { t = setTimeout(() => rej(new Error(`${what} timed out after ${ms / 1000}s`)), ms); })])
      .finally(() => clearTimeout(t));
  }

  // ───────────────────────── Constants ─────────────────────────
  const IN = 224;                      // model input size
  const WORK_MAX = 1400;               // working resolution for scanning/censoring
  const MAX_VAULT_BYTES = 350 * 1048576;
  const MAX_IMAGE_PIXELS = 25_000_000;
  const CELL_FACTOR = 0.65;            // zone threshold = page threshold × this
  const JPEG_Q = 0.9;
  const CRISP_FILTER = 'contrast(1.18) brightness(1.02)';
  const CANVAS_FILTER_OK = typeof CanvasRenderingContext2D !== 'undefined' && 'filter' in CanvasRenderingContext2D.prototype;
  // NSFWJS MobileNetV2 classes: 0 Drawing, 1 Hentai, 2 Neutral, 3 Porn, 4 Sexy
  const FLAG_CLASSES = [1, 3, 4];
  const LOCAL_MODEL_URL = 'model/model.json';
  const MODEL_URLS = [
    'https://cdn.jsdelivr.net/gh/infinitered/nsfwjs@v4.4.0/models/mobilenet_v2/model.json',
    'https://raw.githubusercontent.com/infinitered/nsfwjs/v4.4.0/models/mobilenet_v2/model.json',
    'https://cdn.jsdelivr.net/gh/infinitered/nsfwjs@master/models/mobilenet_v2/model.json',
    'https://raw.githubusercontent.com/infinitered/nsfwjs/master/models/mobilenet_v2/model.json'
  ];
  // Full page, two halves each way, four corners, and center (overlapping 55% windows).
  const OVERLAP_WINDOWS = [
    { x: 0, y: 0, w: 1, h: 1 }, { x: 0, y: 0, w: 1, h: 0.55 }, { x: 0, y: 0.45, w: 1, h: 0.55 },
    { x: 0, y: 0, w: 0.55, h: 1 }, { x: 0.45, y: 0, w: 0.55, h: 1 },
    { x: 0, y: 0, w: 0.55, h: 0.55 }, { x: 0.45, y: 0, w: 0.55, h: 0.55 },
    { x: 0, y: 0.45, w: 0.55, h: 0.55 }, { x: 0.45, y: 0.45, w: 0.55, h: 0.55 }, { x: 0.2, y: 0.2, w: 0.6, h: 0.6 }
  ];
  const SAMPLE_OFFSETS = Array.from({ length: 1024 }, (_, i) => i * 196);
  const MIME_EXT = { 'image/jpeg': '.jpg', 'image/png': '.png', 'image/webp': '.webp', 'image/gif': '.gif', 'image/bmp': '.bmp', 'image/avif': '.avif' };
  const IMG_EXT_RE = /\.(jpe?g|png|webp|gif|bmp|avif)$/i;
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

  // ───────────────────────── State ─────────────────────────
  const S = { model: null, neural: false, zipReady: false, scanning: false, importing: false, testing: false, stop: false, paused: false, gen: 0 };
  let vault = [];                 // { id, name, size, hash, blob }
  let bundles = {};               // bIdx -> bundle state
  let latestManifest = 'Run a scan first.';
  let importSeq = 0;

  // ───────────────────────── Object URL tracking ─────────────────────────
  const liveUrls = new Set();
  function makeUrl(blob) { const u = URL.createObjectURL(blob); liveUrls.add(u); return u; }
  function revokeUrl(u) { if (u && liveUrls.delete(u)) URL.revokeObjectURL(u); }
  function revokeAllUrls() { liveUrls.forEach((u) => URL.revokeObjectURL(u)); liveUrls.clear(); }

  // ───────────────────────── Canvases ─────────────────────────
  const mkCanvas = (w = 1, h = 1) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
  const pageC = mkCanvas(), outC = mkCanvas(), overlayC = mkCanvas(), pixC = mkCanvas(8, 8);
  const fullC = mkCanvas(), stampC = mkCanvas(), stitchC = mkCanvas(), batchC = mkCanvas(IN, IN);
  const pageCtx = pageC.getContext('2d'), outCtx = outC.getContext('2d'), overlayCtx = overlayC.getContext('2d');
  const pixCtx = pixC.getContext('2d'), fullCtx = fullC.getContext('2d'), stampCtx = stampC.getContext('2d'), stitchCtx = stitchC.getContext('2d');
  const prevCtx = $('previewCanvas').getContext('2d');
  let batchCtx = null; // created lazily once we know whether CPU readback (heuristic) is needed
  const getBatchCtx = () => batchCtx || (batchCtx = batchC.getContext('2d', { willReadFrequently: !S.neural }));

  // ───────────────────────── Small helpers ─────────────────────────
  function splitName(name) { const d = name.lastIndexOf('.'); return d > 0 ? [name.slice(0, d), name.slice(d)] : [name, '']; }
  function uniqueName(name, used) {
    const [stem, ext] = splitName(name); let cand = name, n = 2;
    while (used.has(cand)) cand = `${stem}_${n++}${ext}`;
    used.add(cand); return cand;
  }
  const safeFile = (s) => s.replace(/[^a-zA-Z0-9._-]/g, '_');
  const guessType = (name) => { const e = (splitName(name)[1] || '').toLowerCase(); return e === '.png' ? 'image/png' : e === '.webp' ? 'image/webp' : e === '.gif' ? 'image/gif' : 'image/jpeg'; };
  const extFor = (blob, fallbackName) => MIME_EXT[blob.type] || splitName(fallbackName)[1] || '.jpg';
  const xmlEsc = (s) => String(s).replace(/[<>&'"]/g, (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', "'": '&apos;', '"': '&quot;' }[c]));
  const closeBmp = (b) => { if (b && typeof b.close === 'function') b.close(); };
  const fmtMB = (b) => (b / 1048576).toFixed(b >= 10485760 ? 1 : 2);

  // ───────────────────────── Saving files ─────────────────────────
  // In a normal browser the link's href + download attribute save the file. Inside the Claude artifact
  // viewer, direct downloads are blocked, so the click goes through its "downloads" save prompt instead.
  const inClaudeViewer = () => Boolean(window.claude && typeof window.claude.use === 'function');
  const viewerName = (name) => name.replace(/\.cbz$/i, '.zip'); // .cbz isn't on the viewer's allowed list
  function wireSave(a, getBlob, getName) {
    a.addEventListener('click', async (e) => {
      if (!inClaudeViewer()) return;
      e.preventDefault();
      const blob = getBlob(); if (!blob) return;
      let dl = null;
      try { dl = await window.claude.use('downloads'); } catch (err) { dl = null; }
      if (!dl) { log('⚠️ Saving files is not available in this view. Open the page in a full browser tab to download.'); return; }
      const name = viewerName(getName());
      try { await dl.save({ filename: name, data: blob }); log(`💾 Saved ${name}`); }
      catch (err) {
        const code = err && err.code;
        if (code === 'declined') return;
        if (code === 'host_unavailable') log('⚠️ This app cannot save files. Open the page in a browser or on a computer to download.');
        else if (code === 'rate_limited') log('⏳ A save prompt is already open. Finish it, then try again.');
        else log(`⚠️ Could not save ${name}: ${(err && (err.message || code)) || 'unknown error'}`);
      }
    });
  }

  function drawContain(ctx, src, sw, sh, dx, dy, dw, dh, bg = '#000') {
    ctx.fillStyle = bg; ctx.fillRect(dx, dy, dw, dh);
    const s = Math.min(dw / Math.max(1, sw), dh / Math.max(1, sh));
    const rw = Math.round(sw * s), rh = Math.round(sh * s);
    ctx.drawImage(src, 0, 0, sw, sh, dx + Math.floor((dw - rw) / 2), dy + Math.floor((dh - rh) / 2), rw, rh);
  }

  async function toJpeg(canvas, q = JPEG_Q) {
    const b = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', q)); // pixels are snapshotted synchronously
    if (!b) throw new Error('Canvas toBlob() returned null (canvas too large or out of memory)');
    return b;
  }

  async function decodeBlob(blob, name) {
    if (typeof createImageBitmap === 'function') {
      try { return await createImageBitmap(blob); } catch (e) { /* fall through to <img> */ }
    }
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image(); img.decoding = 'async'; img.src = url;
      await img.decode();
      if (!img.naturalWidth) throw new Error('empty');
      return img;
    } catch (e) { throw new Error(`Corrupt or unsupported image: ${name}`); }
    finally { URL.revokeObjectURL(url); }
  }
  const dims = (b) => [b.naturalWidth || b.width, b.naturalHeight || b.height];

  // ───────────────────────── Hashing (native SHA-256; FNV fallback + byte compare) ─────────────────────────
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  async function hashBuffer(buf) {
    if (subtle) {
      try {
        const d = new Uint8Array(await subtle.digest('SHA-256', buf));
        let hex = ''; for (let i = 0; i < d.length; i++) hex += d[i].toString(16).padStart(2, '0');
        return 'sha256:' + hex;
      } catch (e) { /* insecure context etc. */ }
    }
    const u8 = new Uint8Array(buf); let h = 2166136261;
    for (let start = 0; start < u8.length; start += 1 << 20) {
      const end = Math.min(start + (1 << 20), u8.length);
      for (let i = start; i < end; i++) { h ^= u8[i]; h = Math.imul(h, 16777619); }
      await maybeYield();
    }
    return `fnv:${u8.length}_${h >>> 0}`;
  }
  async function blobEqualsBuffer(blob, buf) {
    if (blob.size !== buf.byteLength) return false;
    const a = new Uint8Array(await blob.arrayBuffer()), b = new Uint8Array(buf);
    for (let i = 0; i < a.length; i++) { if (a[i] !== b[i]) return false; if ((i & 0xfffff) === 0) await maybeYield(); }
    return true;
  }

  // ───────────────────────── UI state ─────────────────────────
  const LOCKABLE = ['imgPicker', 'clearVaultBtn', 'runTestsBtn', 'layoutSelect', 'bundleSelect', 'modeSelect', 'formatSelect',
    'threshSlider', 'exportTitleInput', 'regionScanCheck', 'crispTextCheck', 'stampPageCheck', 'fallbackOverrideCheck'];
  function setControlsLocked(locked) {
    S.scanning = locked;
    LOCKABLE.forEach((id) => { const el = $(id); if (el) el.disabled = locked; });
    $('pauseBtn').style.display = locked ? 'block' : 'none';
    $('stopBtn').style.display = locked ? 'block' : 'none';
    if (!locked) { S.paused = false; $('pauseBtn').textContent = '⏸️ Pause'; }
    updateScanBtnState();
  }
  function updateScanBtnState() {
    const btn = $('startBtn');
    const detectorOk = S.neural || $('fallbackOverrideCheck').checked;
    btn.disabled = !(!S.scanning && !S.importing && !S.testing && vault.length > 0 && S.zipReady && detectorOk);
    if (!S.zipReady) btn.textContent = '❌ Scanning Disabled (fflate ZIP Library Missing)';
    else if (!detectorOk) btn.textContent = '🔒 Scanning Locked (Neural AI Offline — See Warning Above)';
    else if (S.importing) btn.textContent = '⏳ Importing pages…';
    else if (S.scanning) btn.textContent = '🔍 Scanning…';
    else btn.textContent = vault.length ? `🚀 Start Verified Scan (${vault.length} pages)` : '🚀 Start Verified Scan (Add pages first)';
  }
  $('fallbackOverrideCheck').addEventListener('change', updateScanBtnState);

  // Safe DOM rendering (no innerHTML with user filenames).
  const VAULT_SHOW = 50;
  function renderVaultUI() {
    const totalB = vault.reduce((s, x) => s + x.size, 0);
    $('vaultTitle').textContent = `🗄️ Vault: ${vault.length} page(s) (${(totalB / 1048576).toFixed(1)} / 350 MB)`;
    $('vaultBar').style.width = Math.min(100, (totalB / MAX_VAULT_BYTES) * 100).toFixed(1) + '%';
    const listEl = $('vaultFileList'); listEl.textContent = '';
    if (!vault.length) { listEl.textContent = 'No pages loaded yet.'; updateScanBtnState(); return; }
    const frag = document.createDocumentFragment();
    vault.slice(0, VAULT_SHOW).forEach((v, i) => {
      const row = document.createElement('div'); row.className = 'file-item';
      const span = document.createElement('span'); span.textContent = `#${i + 1} ${v.name} (${(v.size / 1024).toFixed(0)}KB)`;
      const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'btn-sm'; btn.textContent = '❌';
      btn.setAttribute('aria-label', `Remove ${v.name}`);
      btn.addEventListener('click', () => { if (!S.scanning && !S.importing) { vault = vault.filter((x) => x.id !== v.id); renderVaultUI(); } });
      row.append(span, btn); frag.appendChild(row);
    });
    if (vault.length > VAULT_SHOW) {
      const more = document.createElement('div'); more.style.marginTop = '4px';
      more.textContent = `…and ${vault.length - VAULT_SHOW} more page(s).`; frag.appendChild(more);
    }
    listEl.appendChild(frag);
    updateScanBtnState();
  }

  function resetResultsUI(msg) {
    S.gen++; bundles = {}; revokeAllUrls();
    $('progressFill').style.width = '0%';
    $('downloadContainer').textContent = '';
    $('galleryContainer').textContent = msg || '';
    $('flaggedList').textContent = msg || '';
    ['flaggedCount', 'sheetCount', 'statClean', 'statFlag', 'statSaved'].forEach((id) => { $(id).textContent = '0'; });
    $('statSpeed').textContent = '0.0/s';
    latestManifest = 'Run a scan first.';
  }

  $('clearVaultBtn').addEventListener('click', () => {
    if (S.scanning || S.importing) return;
    vault = []; resetResultsUI('Cleared.');
    log('🗑️ Cleared vault and released all temporary image URLs.'); renderVaultUI();
  });

  // ───────────────────────── Import ─────────────────────────
  const looksLikeImage = (f) => (f.type && f.type.startsWith('image/')) || IMG_EXT_RE.test(f.name);

  $('imgPicker').addEventListener('change', async (e) => {
    const inp = e.target, files = Array.from(inp.files || []);
    inp.value = '';
    if (!files.length || S.importing || S.scanning) return;
    S.importing = true; updateScanBtnState();
    const byHash = new Map();
    vault.forEach((v) => { if (!byHash.has(v.hash)) byHash.set(v.hash, []); byHash.get(v.hash).push(v); });
    let curBytes = vault.reduce((s, x) => s + x.size, 0), add = 0, dup = 0, fail = 0;
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        setPhase(`📥 Importing ${i + 1}/${files.length}`, f.name);
        try {
          if (!f.size) throw new Error('0 bytes');
          if (!looksLikeImage(f)) throw new Error('not an image file');
          if (curBytes + f.size > MAX_VAULT_BYTES) { fail++; log(`⚠️ 350 MB vault limit reached; skipped ${f.name}`); continue; }
          const buf = await f.arrayBuffer();
          const hash = await hashBuffer(buf), matches = byHash.get(hash) || [];
          let isDup = false;
          if (matches.length) {
            if (hash.startsWith('sha256:')) isDup = true;
            else for (const m of matches) { if (await blobEqualsBuffer(m.blob, buf)) { isDup = true; break; } }
          }
          if (isDup) { dup++; log(`⏭️ Content-duplicate skipped: ${f.name}`); continue; }
          // Decoding is deferred to the scan; the bytes live in browser Blob storage, not the JS heap.
          const item = { id: `p_${Date.now().toString(36)}_${++importSeq}`, name: f.name, size: buf.byteLength, hash, blob: new Blob([buf], { type: f.type || guessType(f.name) }) };
          if (!byHash.has(hash)) byHash.set(hash, []);
          byHash.get(hash).push(item);
          vault.push(item); curBytes += item.size; add++;
        } catch (err) { fail++; log(`❌ Rejected ${f.name}: ${err.message}`); }
        finally { $('vaultBar').style.width = Math.round(((i + 1) / files.length) * 100) + '%'; await maybeYield(); }
      }
    } finally {
      S.importing = false;
      vault.sort((a, b) => collator.compare(a.name, b.name));
      renderVaultUI();
      const msg = `📌 Import: +${add} added | ${dup} duplicate | ${fail} rejected (Total: ${vault.length})`;
      $('pickerStatus').textContent = msg; setPhase(msg, 'Ready to scan.'); log(msg);
    }
  });

  // ───────────────────────── Detector (batched inference) ─────────────────────────
  function ensureBatch(n) { if (batchC.height < n * IN) batchC.height = n * IN; return getBatchCtx(); }
  function drawSlot(ctx, slot, src, sx, sy, sw, sh) {
    const y = slot * IN; sw = Math.max(1, sw); sh = Math.max(1, sh);
    ctx.fillStyle = '#000'; ctx.fillRect(0, y, IN, IN);
    const s = Math.min(IN / sw, IN / sh), rw = Math.max(1, Math.round(sw * s)), rh = Math.max(1, Math.round(sh * s));
    ctx.drawImage(src, sx, sy, sw, sh, (IN - rw) >> 1, y + ((IN - rh) >> 1), rw, rh);
  }
  // Scores slots 0..n-1 of the batch canvas in ONE forward pass. Returns Float32Array of flag scores.
  async function scoreSlots(n) {
    if (S.neural && S.model) {
      const out = tf.tidy(() => {
        let px = tf.browser.fromPixels(batchC);
        if (batchC.height !== n * IN) px = px.slice([0, 0, 0], [n * IN, IN, 3]);
        const x = px.reshape([n, IN, IN, 3]).toFloat().div(255);
        return S.model.predict(x).gather(FLAG_CLASSES, 1).sum(1);
      });
      try { return await out.data(); } finally { out.dispose(); }
    }
    const ctx = getBatchCtx(), res = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const d = ctx.getImageData(0, k * IN, IN, IN).data; let hits = 0;
      for (const i of SAMPLE_OFFSETS) if (d[i] > 95 && d[i + 1] > 40 && d[i] > d[i + 1] + 15) hits++;
      res[k] = hits / SAMPLE_OFFSETS.length;
    }
    return res;
  }

  // Draw a decoded page once at working resolution; all crops are taken from this smaller canvas.
  function preparePage(bmp) {
    const [ow, oh] = dims(bmp), s = Math.min(1, WORK_MAX / Math.max(ow, oh));
    const w = Math.max(1, Math.round(ow * s)), h = Math.max(1, Math.round(oh * s));
    pageC.width = w; pageC.height = h;
    pageCtx.imageSmoothingQuality = 'high';
    pageCtx.drawImage(bmp, 0, 0, w, h);
    return { w, h };
  }

  async function evalPage(w, h, multi) {
    const wins = multi ? OVERLAP_WINDOWS : OVERLAP_WINDOWS.slice(0, 1);
    const ctx = ensureBatch(wins.length);
    wins.forEach((win, i) => drawSlot(ctx, i, pageC, win.x * w, win.y * h, win.w * w, win.h * h));
    drawContain(prevCtx, pageC, w, h, 0, 0, prevCtx.canvas.width, prevCtx.canvas.height);
    const sc = await scoreSlots(wins.length);
    let max = 0; for (let i = 0; i < sc.length; i++) if (sc[i] > max) max = sc[i];
    return max;
  }

  function gridCells(w, h) {
    const bw = Math.floor(w / 4), bh = Math.floor(h / 4), padX = Math.round(bw * 0.12), padY = Math.round(bh * 0.12), cells = [];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
      const x = c * bw, y = r * bh, cw = c === 3 ? w - x : bw, ch = r === 3 ? h - y : bh;
      const px = Math.max(0, x - padX), py = Math.max(0, y - padY);
      cells.push({ px, py, pw: Math.min(w - px, cw + padX * 2), ph: Math.min(h - py, ch + padY * 2) });
    }
    return cells;
  }

  function applyCensor(ctx, mode, b) {
    if (mode === 'censor_blur') {
      const pw = Math.max(2, Math.min(32, Math.round(b.pw / 12))), ph = Math.max(2, Math.min(32, Math.round(b.ph / 12)));
      pixC.width = pw; pixC.height = ph;
      pixCtx.drawImage(pageC, b.px, b.py, b.pw, b.ph, 0, 0, pw, ph);
      ctx.imageSmoothingEnabled = false; ctx.drawImage(pixC, 0, 0, pw, ph, b.px, b.py, b.pw, b.ph); ctx.imageSmoothingEnabled = true;
    } else if (mode === 'censor_mist') {
      ctx.fillStyle = '#ffffff'; ctx.fillRect(b.px, b.py, b.pw, b.ph);
      ctx.strokeStyle = '#cccccc'; ctx.lineWidth = 2; ctx.strokeRect(b.px + 2, b.py + 2, b.pw - 4, b.ph - 4);
    } else {
      ctx.fillStyle = '#000000'; ctx.fillRect(b.px, b.py, b.pw, b.ph);
    }
  }

  // 16-zone censor. All zones are scored on the untouched page in a single batch, then censored.
  async function censorPage(w, h, thresh, mode, crisp) {
    const cells = gridCells(w, h), ctx = ensureBatch(cells.length);
    cells.forEach((c, i) => drawSlot(ctx, i, pageC, c.px, c.py, c.pw, c.ph));
    const scores = await scoreSlots(cells.length);
    const hits = cells.filter((_, i) => scores[i] >= thresh * CELL_FACTOR);
    // A flagged page with no confident zone gets a full-page censor rather than a guessed patch.
    const boxes = hits.length ? hits : [{ px: 0, py: 0, pw: w, ph: h }];

    outC.width = w; outC.height = h;
    if (crisp && CANVAS_FILTER_OK) outCtx.filter = CRISP_FILTER;
    outCtx.drawImage(pageC, 0, 0); outCtx.filter = 'none';
    boxes.forEach((b) => applyCensor(outCtx, mode, b));

    overlayC.width = w; overlayC.height = h;
    overlayCtx.drawImage(outC, 0, 0);
    overlayCtx.strokeStyle = '#ff1744'; overlayCtx.lineWidth = Math.max(3, Math.round(Math.min(w, h) / 250));
    boxes.forEach((b) => overlayCtx.strokeRect(b.px, b.py, b.pw, b.ph));

    const [censoredBlob, previewBlob] = await Promise.all([toJpeg(outC), toJpeg(overlayC, 0.8)]);
    return { censoredBlob, previewBlob, hitCount: hits.length };
  }

  async function crispFullRes(bmp) {
    const [w, h] = dims(bmp);
    fullC.width = w; fullC.height = h;
    fullCtx.filter = CRISP_FILTER; fullCtx.drawImage(bmp, 0, 0); fullCtx.filter = 'none';
    const b = await toJpeg(fullC);
    fullC.width = 1; fullC.height = 1; // release the large backing store
    return b;
  }

  // ───────────────────────── Live flagged inspector ─────────────────────────
  const STATUS_LABEL = {
    quarantined: ['🚫 Status: Quarantined (Excluded)', '#ffab00'],
    censored: ['⬛ Status: Censored Included', '#00e676'],
    restored_raw: ['⚠️ Status: UNVERIFIED ORIGINAL Included', '#ff5252']
  };
  function addLiveCensorCard(bIdx, rec, gen) {
    const container = $('flaggedList');
    if (!container.querySelector('.c-card')) container.textContent = '';
    const card = document.createElement('div'); card.className = 'c-card';
    const imgEl = document.createElement('img');
    imgEl.loading = 'lazy'; imgEl.decoding = 'async'; imgEl.alt = rec.name;
    imgEl.src = makeUrl(rec.previewBlob);
    imgEl.addEventListener('click', () => card.classList.toggle('zoomed'));

    const titleEl = document.createElement('div'); titleEl.style.fontWeight = 'bold'; titleEl.style.marginTop = '4px';
    titleEl.textContent = `[${rec.scorePct}% | ${rec.hitCount ? rec.hitCount + ' zone(s)' : 'full-page'}] ${rec.name}`;
    const stateEl = document.createElement('div'); stateEl.style.fontSize = '0.68rem';
    const btns = {};
    const refresh = () => {
      const [t, c] = STATUS_LABEL[rec.status]; stateEl.textContent = t; stateEl.style.color = c;
      Object.entries(btns).forEach(([k, b]) => { b.setAttribute('aria-pressed', String(k === rec.status)); b.style.outline = k === rec.status ? '2px solid #fff' : 'none'; });
    };
    const row = document.createElement('div'); row.className = 'c-actions';
    let armedRaw = null;
    [['quarantined', '🚫 Remove', '#b71c1c'], ['censored', '⬛ Keep Censored', '#1b5e20'], ['restored_raw', '⚠️ Raw Original', '#4a148c']].forEach(([status, label, bg]) => {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.style.background = bg;
      b.addEventListener('click', () => {
        if (gen !== S.gen || rec.status === status) return;
        if (status === 'restored_raw') {
          // In-page two-tap confirmation (browser confirm() dialogs are blocked in some embedded viewers).
          if (armedRaw !== b) {
            armedRaw = b; b.textContent = '⚠️ Tap again: include UNCENSORED';
            setTimeout(() => { if (armedRaw === b) { armedRaw = null; b.textContent = label; } }, 4000);
            return;
          }
          armedRaw = null; b.textContent = label;
          log(`⚠️ Uncensored original restored for ${rec.name}: export will be marked UNVERIFIED.`);
        }
        rec.status = status; refresh();
        const st = bundles[bIdx];
        if (st && st.built) queueBuild(bIdx); // bundles not yet built pick up the change when they finish
      });
      btns[status] = b; row.appendChild(b);
    });
    refresh();
    card.append(imgEl, titleEl, stateEl, row);
    container.appendChild(card);
  }

  // ───────────────────────── Layout / export ─────────────────────────
  function stampLabel(ctx, x, y, text, scale) {
    const pad = Math.round(6 * scale), fs = Math.round(15 * scale);
    ctx.font = `bold ${fs}px sans-serif`;
    const tw = Math.ceil(ctx.measureText(text).width);
    ctx.fillStyle = '#00e676'; ctx.fillRect(x, y, tw + pad * 2, fs + pad * 2);
    ctx.fillStyle = '#000'; ctx.textBaseline = 'middle'; ctx.fillText(text, x + pad, y + pad + fs / 2 + 1);
    ctx.textBaseline = 'alphabetic';
  }
  async function stampSingle(blob, name, num) {
    const bmp = await decodeBlob(blob, name);
    try {
      const [w, h] = dims(bmp);
      stampC.width = w; stampC.height = h; stampCtx.drawImage(bmp, 0, 0);
      const sc = Math.max(1, Math.min(w, h) / 700);
      stampLabel(stampCtx, Math.round(8 * sc), Math.round(8 * sc), `PAGE #${num}`, sc);
      return await toJpeg(stampC);
    } finally { closeBmp(bmp); stampC.width = 1; stampC.height = 1; }
  }

  // Returns [{ name, blob }]. Re-uses cached renders when a page's status/number is unchanged.
  async function buildLayout(pages, st) {
    const fresh = new Map(), out = [], used = new Set(), cache = st.cache || new Map();
    if (st.layout === 'single') {
      for (let i = 0; i < pages.length; i++) {
        const p = pages[i], num = i + 1;
        let blob = p.activeBlob;
        if (st.stamp) {
          const key = `${p.uid}|${p.status}|${num}`;
          blob = cache.get(key) || await stampSingle(p.activeBlob, p.name, num);
          fresh.set(key, blob);
        }
        const stem = splitName(p.safeName)[0];
        out.push({ name: uniqueName(`Page_${String(num).padStart(4, '0')}_${stem}${extFor(blob, p.safeName)}`, used), blob });
        await maybeYield();
      }
    } else {
      const cols = st.layout === 'grid9' ? 3 : st.layout === 'grid4' ? 2 : 1;
      const rows = st.layout === 'grid9' ? 3 : st.layout === 'grid4' ? 2 : 3;
      const per = cols * rows, cellW = 700, cellH = 990, count = Math.ceil(pages.length / per);
      for (let s = 0; s < count; s++) {
        const chunk = pages.slice(s * per, (s + 1) * per);
        const key = `${st.layout}|${st.stamp}|${s}|` + chunk.map((p) => `${p.uid}:${p.status}`).join(',');
        let blob = cache.get(key);
        if (!blob) {
          stitchC.width = cols * cellW; stitchC.height = (st.layout === 'strip3' ? chunk.length : rows) * cellH;
          stitchCtx.fillStyle = '#0b0b12'; stitchCtx.fillRect(0, 0, stitchC.width, stitchC.height);
          stitchCtx.imageSmoothingQuality = 'high';
          for (let k = 0; k < chunk.length; k++) {
            const p = chunk[k], bmp = await decodeBlob(p.activeBlob, p.name);
            try {
              const [bw, bh] = dims(bmp), dx = (k % cols) * cellW, dy = Math.floor(k / cols) * cellH;
              drawContain(stitchCtx, bmp, bw, bh, dx + 4, dy + 4, cellW - 8, cellH - 8, '#000');
              if (st.stamp) stampLabel(stitchCtx, dx + 8, dy + 8, `PAGE #${s * per + k + 1}`, 1);
            } finally { closeBmp(bmp); }
            await maybeYield();
          }
          blob = await toJpeg(stitchC);
        }
        fresh.set(key, blob);
        out.push({ name: uniqueName(`Sheet_${String(s + 1).padStart(3, '0')}.jpg`, used), blob });
      }
    }
    st.cache = fresh;
    return out;
  }

  // Streaming ZIP (stored, since JPEG/PNG are already compressed): low peak memory, UI stays responsive.
  async function zipEntries(entries, mime) {
    const chunks = []; let ok, fail;
    const finished = new Promise((r, j) => { ok = r; fail = j; });
    const zip = new fflate.Zip((err, dat, final) => { if (err) { fail(err); return; } chunks.push(dat); if (final) ok(); });
    const mtime = new Date();
    for (const e of entries) {
      const bytes = e.bytes || new Uint8Array(await e.blob.arrayBuffer());
      const f = new fflate.ZipPassThrough(e.name); f.mtime = mtime;
      zip.add(f); f.push(bytes, true);
      await maybeYield();
    }
    zip.end();
    await finished;
    return new Blob(chunks, { type: mime });
  }

  function comicInfoXml(st, pageCount) {
    return `<?xml version="1.0" encoding="utf-8"?>\n<ComicInfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema">\n` +
      `  <Title>${xmlEsc(st.title)}</Title>\n  <PageCount>${pageCount}</PageCount>\n` +
      `  <Notes>${xmlEsc(`Processed by Manga Sanitizer ${VERSION}. Automated scan — human review required.`)}</Notes>\n</ComicInfo>\n`;
  }

  let buildChain = Promise.resolve();
  const pendingBuilds = new Set();
  function queueBuild(bIdx) {
    if (pendingBuilds.has(bIdx)) return buildChain;
    pendingBuilds.add(bIdx);
    const gen = S.gen;
    buildChain = buildChain.then(async () => {
      pendingBuilds.delete(bIdx);
      if (gen !== S.gen) return;
      try { await buildBundle(bIdx, gen); }
      catch (err) { log(`❌ Could not build export ${bIdx + 1}: ${err.message}`); const st = bundles[bIdx]; if (st) st.btnEl.textContent = `❌ Export failed: ${err.message}`; }
    });
    return buildChain;
  }
  const runExclusive = (fn) => (buildChain = buildChain.then(fn, fn));

  function updateTotals() {
    const total = Object.values(bundles).reduce((s, b) => s + (b.sheetCount || 0), 0);
    $('statSaved').textContent = String(total); $('sheetCount').textContent = String(total);
    latestManifest = Object.values(bundles).filter((b) => b.manifest).map((b) => b.manifest).join('\n\n') || 'Run a scan first.';
  }

  function renderBundleGallery(st, sheets) {
    st.urls.forEach(revokeUrl); st.urls = [];
    const gallery = $('galleryContainer');
    if (!st.galleryEl) {
      if (!gallery.querySelector('.c-card')) gallery.textContent = '';
      st.galleryEl = document.createElement('div'); st.galleryEl.style.display = 'contents';
      gallery.appendChild(st.galleryEl);
    }
    const frag = document.createDocumentFragment();
    sheets.forEach(({ name, blob }) => {
      const u = makeUrl(blob); st.urls.push(u);
      const card = document.createElement('div'); card.className = 'c-card';
      const img = document.createElement('img'); img.loading = 'lazy'; img.decoding = 'async'; img.src = u; img.alt = name;
      img.addEventListener('click', () => card.classList.toggle('zoomed'));
      const lbl = document.createElement('div'); lbl.textContent = `${st.title}: ${name}`; lbl.style.margin = '4px 0';
      const a = document.createElement('a'); a.href = u; a.download = name; a.className = 'dl-btn'; a.textContent = '⬇️ Save Image'; a.style.padding = '5px';
      wireSave(a, () => blob, () => name);
      card.append(img, lbl, a); frag.appendChild(card);
    });
    st.galleryEl.textContent = ''; st.galleryEl.appendChild(frag);
  }

  async function buildBundle(bIdx, gen) {
    const st = bundles[bIdx]; if (!st) return;
    const stale = () => gen !== S.gen || bundles[bIdx] !== st;
    st.btnEl.removeAttribute('href'); st.btnEl.setAttribute('aria-disabled', 'true'); st.btnEl.textContent = `⏳ Building ${st.title}.${st.ext}…`;

    const included = [], removed = [], censored = [], raw = [], errors = [];
    st.records.forEach((r) => {
      const tag = `${r.name} (${r.scorePct}%)`;
      if (r.status === 'clean') included.push({ ...r, activeBlob: r.cleanBlob });
      else if (r.status === 'censored') { included.push({ ...r, activeBlob: r.censoredBlob }); censored.push(tag); }
      else if (r.status === 'restored_raw') { included.push({ ...r, activeBlob: r.rawBlob }); raw.push(tag); }
      else if (r.status === 'error') errors.push(`${r.name} (${r.reason})`);
      else removed.push(tag);
    });

    const sheets = await buildLayout(included, st);
    if (stale()) return;
    const header = raw.length ? '⚠️ WARNING: CONTAINS RESTORED UNVERIFIED ORIGINAL PAGES' : 'EXPERIMENTAL AUTOMATED SCAN — HUMAN REVIEW REQUIRED';
    st.manifest = [
      `EXPORT MANIFEST: ${st.title}.${st.ext} [${header}]`,
      `Generated: ${new Date().toISOString()} by Manga Sanitizer ${VERSION}`,
      `Detector: ${st.detector}`,
      `Settings: threshold ${Math.round(st.thresh * 100)}% | zone threshold ${Math.round(st.thresh * CELL_FACTOR * 100)}% | default action ${st.mode} | multi-window ${st.multi ? 'on' : 'off'} | layout ${st.layout}`,
      `Included Pages: ${included.length} (Page #1 to Page #${included.length}) across ${sheets.length} image file(s)`,
      `Quarantined/Removed (${removed.length}): ${removed.join(', ') || 'None'}`,
      `Censored Included (${censored.length}): ${censored.join(', ') || 'None'}`,
      `Unverified Originals Restored (${raw.length}): ${raw.join(', ') || 'None'}`,
      `Excluded — Processing Errors (${errors.length}): ${errors.join(', ') || 'None'}`
    ].join('\n');

    const entries = sheets.slice();
    if (st.ext === 'cbz') entries.push({ name: 'ComicInfo.xml', bytes: new TextEncoder().encode(comicInfoXml(st, sheets.length)) });
    entries.push({ name: '_REVIEW_MANIFEST.txt', bytes: new TextEncoder().encode(st.manifest) });
    const zipBlob = await zipEntries(entries, st.ext === 'cbz' ? 'application/vnd.comicbook+zip' : 'application/zip');
    if (stale()) return;

    st.zipBlob = zipBlob;
    revokeUrl(st.zipUrl); st.zipUrl = makeUrl(zipBlob);
    st.btnEl.href = st.zipUrl; st.btnEl.download = `${st.title}.${st.ext}`; st.btnEl.removeAttribute('aria-disabled');
    st.btnEl.textContent = `⬇️ Download ${st.title}.${st.ext} (${fmtMB(zipBlob.size)} MB | ${included.length} pgs${raw.length ? ' | ⚠️ UNVERIFIED' : ''})` +
      (inClaudeViewer() && st.ext === 'cbz' ? ' — saves as .zip, rename to .cbz if needed' : '');
    if (st.shareEl) st.shareEl.style.display = 'block';
    st.sheetCount = sheets.length;
    renderBundleGallery(st, sheets);
    st.built = true;
    updateTotals();
  }

  function createBundle(bIdx, records, cfg, partial) {
    const title = (cfg.bCount === 1 ? cfg.baseTitle : `${cfg.baseTitle}_Bundle_${bIdx + 1}`) + (partial ? '_PARTIAL' : '');
    const btnEl = document.createElement('a'); btnEl.className = 'dl-btn';
    $('downloadContainer').appendChild(btnEl);
    wireSave(btnEl, () => bundles[bIdx] && bundles[bIdx].zipBlob, () => `${title}.${cfg.ext}`);
    const st = { idx: bIdx, title, ext: cfg.ext, layout: cfg.layout, stamp: cfg.stamp, thresh: cfg.thresh, mode: cfg.mode, multi: cfg.multi,
      detector: cfg.detector, records, built: false, cache: new Map(), urls: [], zipUrl: null, zipBlob: null, btnEl, shareEl: null, galleryEl: null, sheetCount: 0, manifest: '' };
    if (!inClaudeViewer() && navigator.canShare && navigator.share) {
      try {
        if (navigator.canShare({ files: [new File([''], 'probe.zip', { type: 'application/zip' })] })) {
          const sh = document.createElement('button'); sh.type = 'button'; sh.className = 'share-btn'; sh.style.display = 'none';
          sh.textContent = `📤 Share ${title}.${cfg.ext}`;
          sh.addEventListener('click', async () => {
            if (!st.zipBlob) return;
            try { await navigator.share({ files: [new File([st.zipBlob], `${st.title}.${st.ext}`, { type: st.zipBlob.type })], title: st.title }); }
            catch (e) { if (e.name !== 'AbortError') log(`⚠️ Share failed: ${e.message}`); }
          });
          st.shareEl = sh; $('downloadContainer').appendChild(sh);
        }
      } catch (e) { /* sharing unsupported */ }
    }
    bundles[bIdx] = st;
    return st;
  }

  // ───────────────────────── Scan ─────────────────────────
  async function waitPaused() { while (S.paused && !S.stop) await sleep(150); }

  async function runScan() {
    const items = vault.slice();
    const cfg = {
      mode: $('modeSelect').value, ext: $('formatSelect').value, layout: $('layoutSelect').value,
      thresh: parseInt($('threshSlider').value, 10) / 100, bSize: parseInt($('bundleSelect').value, 10),
      multi: $('regionScanCheck').checked, crisp: $('crispTextCheck').checked, stamp: $('stampPageCheck').checked,
      baseTitle: safeFile(($('exportTitleInput').value || 'Sanitized_Manga').trim()).replace(/\./g, '_') || 'Sanitized_Manga',
      detector: S.neural ? `NSFWJS MobileNetV2 neural classifier (tfjs ${tf.getBackend()} backend)` : 'EXPERIMENTAL COLOR HEURISTIC (not reliable content detection)'
    };
    cfg.bCount = Math.ceil(items.length / cfg.bSize);
    if (cfg.crisp && !CANVAS_FILTER_OK) log('⚠️ This browser does not support canvas filters — Contrast Boost will have no effect.');
    const crisp = cfg.crisp && CANVAS_FILTER_OK;
    const gen = S.gen, t0 = performance.now();
    let clean = 0, flag = 0, done = 0, curB = -1, recs = null;

    const decodeSafe = (it) => decodeBlob(it.blob, it.name).then((b) => ({ b }), (e) => ({ e }));
    let next = items.length ? decodeSafe(items[0]) : null;   // decode of page i+1 overlaps inference on page i

    try {
      for (let i = 0; i < items.length; i++) {
        await waitPaused(); if (S.stop) break;
        const bIdx = Math.floor(i / cfg.bSize);
        if (bIdx !== curB) { curB = bIdx; recs = []; }
        const item = items[i];
        const res = await next; next = i + 1 < items.length ? decodeSafe(items[i + 1]) : null;
        const bmp = res.b;
        try {
          if (res.e) throw res.e;
          const [ow, oh] = dims(bmp);
          if (!ow || !oh) throw new Error('Image has zero dimensions');
          if (ow * oh > MAX_IMAGE_PIXELS) throw new Error(`Image is ${(ow * oh / 1e6).toFixed(1)} MP, over the 25-megapixel safety limit`);
          const { w, h } = preparePage(bmp);
          const sc = await evalPage(w, h, cfg.multi), sp = Math.round(sc * 100);
          const safeName = safeFile(item.name);
          if (sc < cfg.thresh) {
            const cleanBlob = crisp ? await crispFullRes(bmp) : item.blob;
            recs.push({ uid: item.id, name: item.name, safeName, scorePct: sp, status: 'clean', cleanBlob });
            clean++; $('statClean').textContent = String(clean);
          } else {
            flag++; $('statFlag').textContent = String(flag); $('flaggedCount').textContent = String(flag);
            const { censoredBlob, previewBlob, hitCount } = await censorPage(w, h, cfg.thresh, cfg.mode, crisp);
            const rec = { uid: item.id, name: item.name, safeName, scorePct: sp, hitCount, status: cfg.mode === 'quarantine' ? 'quarantined' : 'censored', rawBlob: item.blob, censoredBlob, previewBlob };
            recs.push(rec); addLiveCensorCard(bIdx, rec, gen);
            log(`👁️ Flagged [${sp}% | ${hitCount ? hitCount + ' zone(s)' : 'full-page'}]: ${item.name} → ${rec.status}`);
          }
        } catch (err) {
          recs.push({ uid: item.id, name: item.name, safeName: safeFile(item.name), scorePct: 0, status: 'error', reason: err.message });
          log(`❌ Excluded ${item.name}: ${err.message}`);
        } finally { closeBmp(bmp); }

        done++;
        const secs = Math.max(0.1, (performance.now() - t0) / 1000), rate = done / secs, eta = (items.length - done) / Math.max(rate, 1e-6);
        $('progressFill').style.width = ((done / items.length) * 100).toFixed(1) + '%';
        $('statSpeed').textContent = `${rate.toFixed(1)}/s`;
        setPhase(`🔍 Scanned ${done}/${items.length}: ${item.name}`, `Clean: ${clean} | Flagged: ${flag} | ETA ${eta < 1 ? '<1' : Math.round(eta)}s`);

        if ((i + 1) % cfg.bSize === 0 || i + 1 === items.length) {
          createBundle(bIdx, recs, cfg, false); recs = null;
          await queueBuild(bIdx);
        }
        await maybeYield();
      }
      if (S.stop && recs && recs.length) { createBundle(curB, recs, cfg, true); await queueBuild(curB); }
      const msg = S.stop ? '⏹️ Stopped Early (Partial Export)' : '✅ Scan Complete — Review Censored Images Below!';
      setPhase(msg, `Clean: ${clean} | Flagged: ${flag} | ${((performance.now() - t0) / 1000).toFixed(1)}s total`);
      log(`${msg} Clean ${clean}, flagged ${flag}, ${done} processed in ${((performance.now() - t0) / 1000).toFixed(1)}s.`);
    } finally {
      if (next) next.then((r) => closeBmp(r.b));
    }
  }

  $('startBtn').addEventListener('click', async () => {
    if (!vault.length || !S.zipReady || S.scanning || S.importing || S.testing) return;
    S.stop = false; S.paused = false;
    resetResultsUI('');
    setControlsLocked(true);
    try { await runScan(); }
    catch (e) { log(`❌ Fatal scan error: ${e.message}`); setPhase('❌ Scan failed', e.message); }
    finally { setControlsLocked(false); }
  });

  $('threshSlider').addEventListener('input', (e) => { $('threshVal').textContent = e.target.value + '%'; });
  $('pauseBtn').addEventListener('click', () => { S.paused = !S.paused; $('pauseBtn').textContent = S.paused ? '▶️ Resume' : '⏸️ Pause'; if (S.paused) setPhase('⏸️ Paused'); });
  $('stopBtn').addEventListener('click', () => { S.stop = true; S.paused = false; log('🛑 Stopping early…'); });
  $('copyPromptBtn').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(latestManifest); $('pickerStatus').textContent = '📋 Manifest copied!'; }
    catch (e) { log(latestManifest); $('pickerStatus').textContent = '📋 Clipboard blocked — manifest printed to the console log below.'; }
  });
  window.addEventListener('beforeunload', (e) => { if (S.scanning || S.importing) { e.preventDefault(); e.returnValue = ''; } });

  // ───────────────────────── Self-test ─────────────────────────
  async function runSelfTest() {
    log('\n🧪 === RUNNING 6-STAGE ISOLATED VERIFICATION SUITE ===');
    const c = mkCanvas(320, 480), ctx = c.getContext('2d'); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 320, 480);
    const cleanBlob = await toJpeg(c);
    const bmp1 = await decodeBlob(cleanBlob, 'Clean.jpg'); let bmpCen = null;
    try {
      const [w0, h0] = dims(bmp1);
      if (w0 !== 320 || h0 !== 480) throw new Error(`Decode returned ${w0}x${h0}`);
      log(`✅ [1/6] Clean decode & aspect ratio (${w0}x${h0})`);
      const { w, h } = preparePage(bmp1);
      const res = await censorPage(w, h, 0, 'censor_black', false); // threshold 0 ⇒ every zone must be censored
      bmpCen = await decodeBlob(res.censoredBlob, 'Censored.jpg');
      const pc = mkCanvas(1, 1), pctx = pc.getContext('2d', { willReadFrequently: true });
      for (const [fx, fy] of [[0.5, 0.5], [0.05, 0.05], [0.95, 0.95]]) {
        pctx.drawImage(bmpCen, Math.floor(dims(bmpCen)[0] * fx), Math.floor(dims(bmpCen)[1] * fy), 1, 1, 0, 0, 1, 1);
        const px = pctx.getImageData(0, 0, 1, 1).data;
        if (px[0] > 8 || px[1] > 8 || px[2] > 8) throw new Error(`Censor pixel check failed at ${fx},${fy} (RGB ${px[0]},${px[1]},${px[2]})`);
      }
      log(`✅ [2/6] Censor pixel overwrite verified (center + corners black, ${res.hitCount}/16 zones)`);
    } finally { closeBmp(bmp1); closeBmp(bmpCen); }

    let corruptCaught = false;
    try { await decodeBlob(new Blob([new Uint8Array([1, 2, 3, 4, 5])]), 'corrupt.jpg'); } catch (e) { corruptCaught = true; }
    if (!corruptCaught) throw new Error('Corrupt image was not rejected');
    log('✅ [3/6] Corrupt image rejection verified');

    const buf = await cleanBlob.arrayBuffer();
    const h1 = await hashBuffer(buf), h2 = await hashBuffer(buf.slice(0));
    if (h1 !== h2) throw new Error('Hash mismatch');
    const testSpan = document.createElement('span'); testSpan.textContent = '<script>alert("xss")<\/script>"\'&.jpg';
    if (testSpan.innerHTML.includes('<script>')) throw new Error('XSS escaping failed');
    if (safeFile('../../evil<>.jpg').includes('/')) throw new Error('Filename sanitizing failed');
    log(`✅ [4/6] Hostile filename escaping & content hash verified (${h1.split(':')[0]})`);

    const sheets = await buildLayout([{ uid: 't', name: 't.jpg', safeName: 't.jpg', status: 'clean', activeBlob: cleanBlob }], { layout: 'grid4', stamp: true, cache: new Map() });
    const zipBlob = await zipEntries(sheets, 'application/zip');
    const unz = fflate.unzipSync(new Uint8Array(await zipBlob.arrayBuffer()));
    const sheet = unz['Sheet_001.jpg'];
    if (!sheet || sheet[0] !== 0xFF || sheet[1] !== 0xD8) throw new Error('ZIP round-trip unpack failed');
    log(`✅ [5/6] 2x2 letterboxed grid & streaming ZIP round-trip verified (${sheet.length} bytes)`);

    if (S.neural) {
      const bctx = ensureBatch(2);
      drawSlot(bctx, 0, c, 0, 0, 320, 480); drawSlot(bctx, 1, c, 0, 0, 160, 240);
      const sc = await scoreSlots(2);
      if (!(sc.length === 2 && [...sc].every((v) => Number.isFinite(v) && v >= 0 && v <= 1.001))) throw new Error('Neural batch output invalid');
      log(`✅ [6/6] Neural model online — batched inference OK (${tf.getBackend()}; blank page score ${(sc[0] * 100).toFixed(1)}%)`);
    } else log('✅ [6/6] Detector state: offline (fail-safe lock active)');
  }

  $('runTestsBtn').addEventListener('click', () => {
    if (S.scanning || S.importing || S.testing) return;
    S.testing = true; updateScanBtnState();
    $('testBadge').textContent = '⏳ Testing…'; $('testBadge').className = 'badge warn';
    runExclusive(async () => {
      const t0 = performance.now();
      try {
        await runSelfTest();
        $('testBadge').textContent = '✅ 6/6 Tests Passed'; $('testBadge').className = 'badge ok';
        log(`🧪 All tests passed in ${(performance.now() - t0).toFixed(0)} ms.`);
      } catch (e) { $('testBadge').textContent = '❌ Test Failed'; $('testBadge').className = 'badge err'; log('❌ Test failure: ' + e.message); }
      finally { S.testing = false; updateScanBtnState(); }
    });
  });

  // ───────────────────────── Boot ─────────────────────────
  (async function boot() {
    $('jsBadge').textContent = `✅ ${VERSION} Active`; $('jsBadge').className = 'badge ok';
    S.zipReady = Boolean(window.fflate && fflate.Zip && fflate.ZipPassThrough && fflate.unzipSync);
    if (!S.zipReady) log('❌ fflate ZIP library failed to load — exports disabled.');
    renderVaultUI();
    if (window.tf) {
      try { tf.enableProdMode(); } catch (e) {}
      try { await tf.ready(); } catch (e) { try { await tf.setBackend('cpu'); await tf.ready(); } catch (e2) {} }
      // A copy of the model published next to the page is tried first (needed where outside fetches are blocked).
      for (const u of [LOCAL_MODEL_URL, ...MODEL_URLS]) {
        if (u === LOCAL_MODEL_URL && location.protocol === 'file:') continue;
        try {
          const m = await withTimeout(tf.loadLayersModel(u), 45000, 'Model download');
          const t = tf.tidy(() => m.predict(tf.zeros([1, IN, IN, 3])));
          const v = await t.data(); t.dispose();
          if (v.length !== 5) throw new Error(`unexpected model output size ${v.length}`);
          S.model = m; S.neural = true;
          $('modelStatus').textContent = `✅ Neural AI: Online (${tf.getBackend()})`; $('modelStatus').className = 'badge ok';
          log(`✅ ${VERSION} ready — model loaded from ${u === LOCAL_MODEL_URL ? 'this page' : new URL(u).host} on the ${tf.getBackend()} backend.`);
          // Warm the batch shapes used by scanning so the first page isn't slow.
          for (const n of [OVERLAP_WINDOWS.length, 16]) { const w = tf.tidy(() => m.predict(tf.zeros([n, IN, IN, 3]))); await w.data(); w.dispose(); }
          break;
        } catch (e) { if (u !== LOCAL_MODEL_URL) log(`⚠️ Model source failed (${new URL(u).host}): ${e.message}`); }
      }
    } else log('❌ TensorFlow.js failed to load.');
    if (!S.neural) {
      $('modelStatus').textContent = '❌ Neural AI: Offline'; $('modelStatus').className = 'badge err';
      $('fallbackBanner').style.display = 'block';
    }
    renderVaultUI();
  })();
})();
