'use strict';
// Manga Sanitizer v14 — anime-specific detector (YOLOv8, deepghs/anime_censor_detection v1.0_n, MIT),
// box-level censoring, a full review viewer with box editing, and on-demand export.
(() => {
  const VERSION = 'v14.0';
  const $ = (id) => document.getElementById(id);
  const qs = (s, r = document) => r.querySelector(s);

  // ───────────────────────── Log & toast ─────────────────────────
  const LOG_MAX = 500, logLines = [];
  let logQueued = false;
  function log(m) {
    logLines.push(String(m));
    if (logLines.length > LOG_MAX * 2) logLines.splice(0, logLines.length - LOG_MAX);
    if (!logQueued) {
      logQueued = true;
      requestAnimationFrame(() => {
        logQueued = false;
        if (logLines.length > LOG_MAX) logLines.splice(0, logLines.length - LOG_MAX);
        const el = $('log'); el.textContent = `Manga Sanitizer ${VERSION} console.\n` + logLines.join('\n'); el.scrollTop = el.scrollHeight;
      });
    }
  }
  let toastTimer = 0;
  function toast(msg, ms = 2600) {
    const t = $('toast'); t.textContent = msg; t.classList.add('show');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), ms);
  }

  // ───────────────────────── Scheduling ─────────────────────────
  const yieldNow = (typeof scheduler !== 'undefined' && typeof scheduler.yield === 'function')
    ? () => scheduler.yield()
    : (() => { const ch = new MessageChannel(), q = []; ch.port1.onmessage = () => { const r = q.shift(); if (r) r(); }; return () => new Promise((r) => { q.push(r); ch.port2.postMessage(0); }); })();
  let lastYield = performance.now();
  async function maybeYield(budget = 10) { if (performance.now() - lastYield >= budget) { await yieldNow(); lastYield = performance.now(); } }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));

  // ───────────────────────── Constants ─────────────────────────
  const CLASS_LABELS = ['Nipples', 'Penis', 'Vulva'];
  const DETECTOR_LOCAL = 'detector/censor_detect_v1.0_n.wasm'; // ONNX model bytes (named .wasm so the artifact host will serve it)
  const DETECTOR_REMOTE = 'https://huggingface.co/deepghs/anime_censor_detection/resolve/main/censor_detect_v1.0_n/model.onnx';
  const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  const ORT_WASM_LOCAL = 'ort/ort-wasm-simd-threaded.wasm';
  const INFER_MAX = 640, ALIGN = 32;
  const MIN_KEEP = 0.10;        // detections kept for review (switched on only when ≥ sensitivity)
  const MAYBE_FACTOR = 0.5;     // "Maybe" tab: something between 50% and 100% of the sensitivity
  const BOX_PAD = 0.14;         // cover a little beyond the detected box
  const MAX_VAULT_BYTES = 600 * 1048576;
  const MAX_IMAGE_PIXELS = 40_000_000;
  const VIEW_MAX = 2600;        // viewer decodes big pages at most this size
  const THUMB_W = 360;
  const JPEG_Q = 0.92;
  const IMG_EXT_RE = /\.(jpe?g|png|webp|gif|bmp|avif)$/i;
  const MIME_EXT = { 'image/jpeg': '.jpg', 'image/png': '.png', 'image/webp': '.webp', 'image/gif': '.gif' };
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

  // ───────────────────────── State ─────────────────────────
  const S = { session: null, inName: '', outName: '', engine: '', ready: false, importing: false, scanning: false, building: false,
    stop: false, paused: false, gen: 0, filter: 'flagged', scanned: false, exportBuilt: false, exportStale: false };
  let vault = [];        // { id, name, size, hash, blob }
  let records = [];      // scan results, one per page
  let importSeq = 0, boxSeq = 0;
  const thumbUrls = new Map();   // record id -> object URL
  const vaultThumbUrls = new Map();

  const mk = (w = 1, h = 1) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
  const inC = mk(), inCtx = inC.getContext('2d', { willReadFrequently: true });
  const workC = mk(), workCtx = workC.getContext('2d');
  const pixC = mk(8, 8), pixCtx = pixC.getContext('2d');
  const stitchC = mk(), stitchCtx = stitchC.getContext('2d');
  const prevCtx = $('previewCanvas').getContext('2d');

  // ───────────────────────── Helpers ─────────────────────────
  function splitName(n) { const d = n.lastIndexOf('.'); return d > 0 ? [n.slice(0, d), n.slice(d)] : [n, '']; }
  const safeFile = (s) => s.replace(/[^a-zA-Z0-9._-]/g, '_');
  function uniqueName(name, used) { const [stem, ext] = splitName(name); let c = name, n = 2; while (used.has(c)) c = `${stem}_${n++}${ext}`; used.add(c); return c; }
  const closeBmp = (b) => { if (b && typeof b.close === 'function') b.close(); };
  const fmtMB = (b) => (b / 1048576).toFixed(b >= 10485760 ? 1 : 2);
  const pct = (v) => `${Math.round(v * 100)}%`;
  const guessType = (n) => { const e = splitName(n)[1].toLowerCase(); return e === '.png' ? 'image/png' : e === '.webp' ? 'image/webp' : e === '.gif' ? 'image/gif' : 'image/jpeg'; };
  const xmlEsc = (s) => String(s).replace(/[<>&'"]/g, (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', "'": '&apos;', '"': '&quot;' }[c]));

  async function toJpeg(canvas, q = JPEG_Q) {
    const b = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', q));
    if (!b) throw new Error('Could not encode image (out of memory?)');
    return b;
  }
  async function decodeBlob(blob, opts) {
    if (typeof createImageBitmap === 'function') {
      try { return opts ? await createImageBitmap(blob, opts) : await createImageBitmap(blob); } catch (e) { /* fall back */ }
    }
    const url = URL.createObjectURL(blob);
    try { const img = new Image(); img.src = url; await img.decode(); if (!img.naturalWidth) throw new Error('empty'); return img; }
    catch (e) { throw new Error('Corrupt or unsupported image'); }
    finally { URL.revokeObjectURL(url); }
  }
  const dims = (b) => [b.naturalWidth || b.width, b.naturalHeight || b.height];
  // Decode scaled to fit maxSide (fast path keeps memory low for thumbnails / the viewer).
  async function decodeFit(blob, w, h, maxSide) {
    const s = Math.min(1, maxSide / Math.max(w, h));
    if (s >= 1) return decodeBlob(blob);
    return decodeBlob(blob, { resizeWidth: Math.max(1, Math.round(w * s)), resizeHeight: Math.max(1, Math.round(h * s)), resizeQuality: 'high' });
  }
  function loadScript(src) {
    return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error(`Could not load ${src}`)); document.head.appendChild(s); });
  }

  // ───────────────────────── Saving files ─────────────────────────
  const inClaudeViewer = () => Boolean(window.claude && typeof window.claude.use === 'function');
  async function saveFile(blob, name) {
    if (inClaudeViewer()) {
      let dl = null; try { dl = await window.claude.use('downloads'); } catch (e) { dl = null; }
      if (!dl) { toast('Saving is not available here. Open the page in a full browser tab.'); return false; }
      const fname = name.replace(/\.cbz$/i, '.zip');
      try { await dl.save({ filename: fname, data: blob }); toast(`Saved ${fname}`); return true; }
      catch (err) {
        const code = err && err.code;
        if (code === 'declined') return false;
        if (code === 'host_unavailable') toast('This app cannot save files. Open the page in a browser or on a computer.', 4000);
        else if (code === 'rate_limited') toast('A save prompt is already open. Finish it first.');
        else toast(`Could not save: ${(err && (err.message || code)) || 'unknown error'}`, 4000);
        return false;
      }
    }
    const u = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(u), 60000);
    toast(`Downloading ${name}`);
    return true;
  }

  // ───────────────────────── Settings (live) ─────────────────────────
  function settings() {
    return {
      classes: [0, 1, 2].filter((i) => $('cls' + i).checked),
      mode: qs('input[name="mode"]:checked').value,
      thresh: Number($('threshSlider').value) / 100,
      deep: $('deepScanCheck').checked
    };
  }
  function threshHint(v) { return v <= 18 ? 'Catches more, more false alarms' : v <= 34 ? 'Balanced (recommended)' : 'Fewer false alarms, may miss some'; }

  // ───────────────────────── Detector ─────────────────────────
  async function fetchWithProgress(url, onProgress) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const total = Number(r.headers.get('content-length')) || 0;
    if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
    const out = new Uint8Array(total), reader = r.body.getReader(); let got = 0;
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      if (got + value.length > out.length) { // content-length was compressed size; fall back to growing buffer
        const chunks = [out.subarray(0, got), value]; got += value.length;
        for (;;) { const n = await reader.read(); if (n.done) break; chunks.push(n.value); got += n.value.length; }
        const all = new Uint8Array(got); let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; } return all;
      }
      out.set(value, got); got += value.length; onProgress(got / total);
    }
    return got === total ? out : out.subarray(0, got);
  }
  async function urlAvailable(url) {
    try { const r = await fetch(url, { method: 'HEAD' }); if (r.ok) return true; } catch (e) { /* try GET */ }
    try { const ctl = new AbortController(), r = await fetch(url, { signal: ctl.signal }); const ok = r.ok; ctl.abort(); return ok; } catch (e) { return false; }
  }

  function setEngine(state, text) {
    const chip = $('engineChip'); chip.className = `chip chip-${state}`; $('engineText').textContent = text;
  }

  async function initDetector() {
    if (!window.ort) throw new Error('ONNX Runtime did not load (check your connection).');
    const httpPage = location.protocol === 'http:' || location.protocol === 'https:';
    const localWasm = httpPage && await urlAvailable(ORT_WASM_LOCAL);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = localWasm ? { mjs: ORT_CDN + 'ort-wasm-simd-threaded.mjs', wasm: new URL(ORT_WASM_LOCAL, location.href).href } : ORT_CDN;

    let bytes = null;
    const sources = (httpPage ? [DETECTOR_LOCAL] : []).concat(DETECTOR_REMOTE);
    for (const src of sources) {
      try {
        bytes = await fetchWithProgress(src, (p) => setEngine('wait', `Downloading detector… ${Math.round(p * 100)}%`));
        log(`Detector model loaded from ${src === DETECTOR_LOCAL ? 'this page' : new URL(src).host} (${fmtMB(bytes.length)} MB).`);
        break;
      } catch (e) { if (src !== DETECTOR_LOCAL) log(`Detector download failed (${src}): ${e.message}`); }
    }
    if (!bytes) throw new Error('Could not download the detector model.');
    setEngine('wait', 'Starting detector…');

    const tryCreate = async (eps) => {
      const s = await ort.InferenceSession.create(bytes.slice(), { executionProviders: eps, graphOptimizationLevel: 'all' });
      const inName = s.inputNames[0], outName = s.outputNames[0];
      const probe = new ort.Tensor('float32', new Float32Array(3 * 64 * 64), [1, 3, 64, 64]);
      const out = (await s.run({ [inName]: probe }))[outName];
      if (out.dims.length !== 3 || out.dims[1] !== 7) throw new Error(`unexpected output shape [${out.dims}]`);
      return { s, inName, outName };
    };
    let res = null;
    try { res = await tryCreate(['wasm']); S.engine = `WebAssembly${localWasm ? '' : ' (CDN)'}`; }
    catch (e) {
      log(`WebAssembly engine failed: ${e.message}. Trying WebGL…`);
      await loadScript(ORT_CDN + 'ort.webgl.min.js');
      res = await tryCreate(['webgl']); S.engine = 'WebGL';
    }
    S.session = res.s; S.inName = res.inName; S.outName = res.outName; S.ready = true;
    setEngine('ok', 'Anime detector ready');
    log(`Detector ready on ${S.engine}. Classes: ${CLASS_LABELS.join(', ')}.`);
  }

  // Run the detector on one region of a page. Returns boxes in page pixel coordinates.
  async function detectRegion(src, rx, ry, rw, rh) {
    const r = Math.min(1, INFER_MAX / Math.max(rw, rh));
    const nw = Math.max(ALIGN, Math.ceil((rw * r) / ALIGN) * ALIGN), nh = Math.max(ALIGN, Math.ceil((rh * r) / ALIGN) * ALIGN);
    inC.width = nw; inC.height = nh;
    inCtx.imageSmoothingQuality = 'high';
    inCtx.drawImage(src, rx, ry, rw, rh, 0, 0, nw, nh);
    const d = inCtx.getImageData(0, 0, nw, nh).data, n = nw * nh, f = new Float32Array(3 * n);
    for (let i = 0, p = 0; i < n; i++, p += 4) { f[i] = d[p] / 255; f[n + i] = d[p + 1] / 255; f[2 * n + i] = d[p + 2] / 255; }
    const t = new ort.Tensor('float32', f, [1, 3, nh, nw]);
    const out = (await S.session.run({ [S.inName]: t }))[S.outName];
    const res = decodeYolo(out.data, out.dims[1], out.dims[2], rx, ry, rw / nw, rh / nh);
    if (out.dispose) out.dispose();
    return res;
  }
  // YOLOv8 head: [4 + C, N] channel-major (cx, cy, w, h, class scores...).
  function decodeYolo(data, C, N, ox, oy, sx, sy) {
    const res = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bs = 0;
      for (let c = 4; c < C; c++) { const v = data[c * N + i]; if (v > bs) { bs = v; best = c - 4; } }
      if (bs < MIN_KEEP) continue;
      const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
      res.push({ cls: best, score: bs, x: ox + (cx - w / 2) * sx, y: oy + (cy - h / 2) * sy, w: w * sx, h: h * sy });
    }
    return res;
  }
  function overlap(a, b) {
    const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)), iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    const inter = ix * iy, aa = a.w * a.h, ba = b.w * b.h;
    return { iou: inter / Math.max(1e-6, aa + ba - inter), cover: inter / Math.max(1e-6, Math.min(aa, ba)) };
  }
  function mergeBoxes(dets) {
    dets.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of dets) {
      if (!keep.some((k) => { if (k.cls !== d.cls) return false; const o = overlap(k, d); return o.iou > 0.45 || o.cover > 0.75; })) keep.push(d);
    }
    return keep;
  }
  function positions(len, size, step) { if (size >= len) return [0]; const a = []; for (let p = 0; ; p += step) { if (p + size >= len) { a.push(len - size); break; } a.push(p); } return a; }
  function pageRegions(w, h, deep) {
    const regs = [{ x: 0, y: 0, w, h }];
    const long = Math.max(w, h), short = Math.min(w, h), tall = long / short >= 2.2;
    if (!tall && (!deep || long <= 900)) return regs;
    const size = Math.round(short * (tall && !deep ? 1 : 0.6)), step = Math.round(size * 0.75);
    for (const y of positions(h, size, step)) for (const x of positions(w, size, step)) regs.push({ x, y, w: Math.min(size, w), h: Math.min(size, h) });
    return regs.slice(0, 48);
  }
  async function detectPage(bmp, w, h, deep) {
    let all = [];
    for (const r of pageRegions(w, h, deep)) { all = all.concat(await detectRegion(bmp, r.x, r.y, r.w, r.h)); await maybeYield(); }
    return mergeBoxes(all).map((d) => ({ id: ++boxSeq, cls: d.cls, score: d.score, x: d.x, y: d.y, w: d.w, h: d.h, manual: false, user: null }));
  }

  // ───────────────────────── Page status ─────────────────────────
  function boxOn(b, st) { return b.user != null ? b.user : (st.classes.includes(b.cls) && b.score >= st.thresh); }
  const activeBoxes = (rec, st) => rec.boxes.filter((b) => boxOn(b, st));
  function statusOf(rec, st) {
    if (rec.error) return 'error';
    if (rec.decision === 'remove') return 'removed';
    if (rec.decision === 'original') return 'original';
    if (activeBoxes(rec, st).length) return st.mode === 'remove' ? 'removed' : 'covered';
    return 'clean';
  }
  const isMaybe = (rec, st) => statusOf(rec, st) === 'clean' && rec.boxes.some((b) => b.user == null && !b.manual && st.classes.includes(b.cls) && b.score >= st.thresh * MAYBE_FACTOR);
  function inFilter(rec, st, f) {
    const s = statusOf(rec, st);
    if (f === 'flagged') return s === 'covered' || s === 'original';
    if (f === 'removed') return s === 'removed';
    if (f === 'maybe') return isMaybe(rec, st);
    return true;
  }
  function renderSig(rec, st) {
    const s = statusOf(rec, st);
    if (s !== 'covered') return s;
    return st.mode + ':' + activeBoxes(rec, st).map((b) => `${b.id}`).join(',');
  }
  function describe(rec, st) {
    const s = statusOf(rec, st);
    if (s === 'error') return rec.error;
    const on = activeBoxes(rec, st);
    if (on.length) {
      const parts = {}; on.forEach((b) => { const k = b.manual ? 'Your box' : CLASS_LABELS[b.cls]; parts[k] = Math.max(parts[k] || 0, b.manual ? 1 : b.score); });
      return Object.entries(parts).map(([k, v]) => k === 'Your box' ? k : `${k} ${pct(v)}`).join(' · ');
    }
    const top = rec.boxes.filter((b) => st.classes.includes(b.cls) && !b.manual).sort((a, b) => b.score - a.score)[0];
    return top ? `Best guess: ${CLASS_LABELS[top.cls]} ${pct(top.score)}` : 'Nothing found';
  }
  const PILL = { covered: ['covered', 'Covered'], removed: ['removed', 'Removed'], original: ['original', 'Original kept'], clean: ['clean', 'Clean'], error: ['error', 'Error'] };

  // ───────────────────────── Censor rendering ─────────────────────────
  function padded(b, W, H) {
    const px = Math.max(4, b.w * BOX_PAD), py = Math.max(4, b.h * BOX_PAD);
    const x = Math.max(0, b.x - px), y = Math.max(0, b.y - py);
    return { x, y, w: Math.min(W, b.x + b.w + px) - x, h: Math.min(H, b.y + b.h + py) - y };
  }
  // Draws page (src, which may be a scaled decode) into ctx at k output-px per page-px, then covers boxes.
  function renderPage(ctx, src, W, H, k, boxes, mode) {
    const [sw] = dims(src), ss = sw / W;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, 0, 0, W * k, H * k);
    for (const b0 of boxes) {
      const b = padded(b0, W, H), dx = b.x * k, dy = b.y * k, dw = b.w * k, dh = b.h * k;
      if (mode === 'mosaic') {
        const cell = Math.max(6, Math.min(dw, dh) / 7);
        const cw = Math.max(2, Math.ceil(dw / cell)), ch = Math.max(2, Math.ceil(dh / cell));
        pixC.width = cw; pixC.height = ch;
        pixCtx.drawImage(src, b.x * ss, b.y * ss, b.w * ss, b.h * ss, 0, 0, cw, ch);
        ctx.imageSmoothingEnabled = false; ctx.drawImage(pixC, 0, 0, cw, ch, dx, dy, dw, dh); ctx.imageSmoothingEnabled = true;
      } else {
        ctx.fillStyle = mode === 'white' ? '#ffffff' : '#000000';
        ctx.fillRect(dx, dy, dw, dh);
        if (mode === 'white') { ctx.strokeStyle = '#111'; ctx.lineWidth = Math.max(1, 1.5 * k); ctx.strokeRect(dx, dy, dw, dh); }
      }
    }
  }
  async function renderThumb(rec, st, bmp) {
    const own = !bmp;
    if (own) bmp = await decodeFit(rec.blob, rec.w, rec.h, THUMB_W * 1.5);
    try {
      const k = THUMB_W / rec.w, c = mk(THUMB_W, Math.max(1, Math.round(rec.h * k))), ctx = c.getContext('2d');
      const s = statusOf(rec, st);
      renderPage(ctx, bmp, rec.w, rec.h, k, s === 'covered' || s === 'removed' ? activeBoxes(rec, st) : [], st.mode === 'remove' ? 'black' : st.mode);
      if (s === 'removed') { ctx.fillStyle = 'rgba(10,10,14,.62)'; ctx.fillRect(0, 0, c.width, c.height); }
      const blob = await toJpeg(c, 0.8);
      const old = thumbUrls.get(rec.id); if (old) URL.revokeObjectURL(old);
      thumbUrls.set(rec.id, URL.createObjectURL(blob));
      rec.thumbSig = renderSig(rec, st);
    } finally { if (own) closeBmp(bmp); }
  }

  // ───────────────────────── Hashing ─────────────────────────
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  async function hashBuffer(buf) {
    if (subtle) { try { const d = new Uint8Array(await subtle.digest('SHA-256', buf)); let h = ''; for (const x of d) h += x.toString(16).padStart(2, '0'); return 'sha256:' + h; } catch (e) {} }
    const u8 = new Uint8Array(buf); let h = 2166136261;
    for (let i = 0; i < u8.length; i++) { h ^= u8[i]; h = Math.imul(h, 16777619); if ((i & 0xfffff) === 0) await maybeYield(); }
    return `fnv:${u8.length}_${h >>> 0}`;
  }
  async function blobEquals(blob, buf) {
    if (blob.size !== buf.byteLength) return false;
    const a = new Uint8Array(await blob.arrayBuffer()), b = new Uint8Array(buf);
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  // ───────────────────────── Pages (vault) ─────────────────────────
  const thumbObserver = 'IntersectionObserver' in window ? new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) { thumbObserver.unobserve(e.target); loadVaultThumb(e.target); } });
  }, { root: $('vaultGrid'), rootMargin: '200px' }) : null;
  async function loadVaultThumb(img) {
    const item = vault.find((v) => v.id === img.dataset.id); if (!item) return;
    try {
      let url = vaultThumbUrls.get(item.id);
      if (!url) {
        const bmp = await decodeBlob(item.blob, { resizeWidth: 128, resizeQuality: 'medium' });
        const [w, h] = dims(bmp), c = mk(128, Math.max(1, Math.round(h * 128 / w)));
        c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height); closeBmp(bmp);
        url = URL.createObjectURL(await toJpeg(c, 0.7)); vaultThumbUrls.set(item.id, url);
      }
      img.onload = () => img.classList.add('ready'); img.src = url;
    } catch (e) { img.alt = 'Unreadable'; }
  }
  const VAULT_SHOW = 120;
  function renderVault() {
    const total = vault.reduce((s, v) => s + v.size, 0);
    $('vaultSummary').textContent = vault.length ? `${vault.length} page${vault.length === 1 ? '' : 's'} · ${fmtMB(total)} MB` : 'No pages yet';
    $('clearVaultBtn').disabled = !vault.length || S.scanning || S.importing;
    const grid = $('vaultGrid'); grid.textContent = '';
    const frag = document.createDocumentFragment();
    vault.slice(0, VAULT_SHOW).forEach((v, i) => {
      const t = document.createElement('div'); t.className = 'vthumb'; t.title = v.name;
      const img = document.createElement('img'); img.alt = v.name; img.dataset.id = v.id; img.decoding = 'async';
      const num = document.createElement('span'); num.className = 'num'; num.textContent = String(i + 1);
      const x = document.createElement('button'); x.type = 'button'; x.className = 'x'; x.textContent = '×'; x.setAttribute('aria-label', `Remove ${v.name}`);
      x.addEventListener('click', (e) => { e.preventDefault(); if (S.scanning || S.importing) return; vault = vault.filter((y) => y.id !== v.id); const u = vaultThumbUrls.get(v.id); if (u) { URL.revokeObjectURL(u); vaultThumbUrls.delete(v.id); } renderVault(); });
      t.append(img, num, x); frag.appendChild(t);
      if (thumbObserver) thumbObserver.observe(img); else loadVaultThumb(img);
    });
    if (vault.length > VAULT_SHOW) { const m = document.createElement('div'); m.className = 'more-tile'; m.textContent = `+${vault.length - VAULT_SHOW} more`; frag.appendChild(m); }
    grid.appendChild(frag);
    updateStartBtn();
  }
  function updateStartBtn() {
    const b = $('startBtn'), st = settings();
    let label, ok = false;
    if (!S.ready) label = S.engine === 'failed' ? 'Detector unavailable' : 'Loading detector…';
    else if (S.importing) label = 'Adding pages…';
    else if (S.scanning) label = 'Scanning…';
    else if (!vault.length) label = 'Add pages to start';
    else if (!st.classes.length) label = 'Pick at least one thing to detect';
    else { label = `${S.scanned ? 'Scan again' : 'Scan'} ${vault.length} page${vault.length === 1 ? '' : 's'}`; ok = true; }
    b.textContent = label; b.disabled = !ok;
  }

  async function importFiles(files) {
    files = files.filter((f) => (f.type && f.type.startsWith('image/')) || IMG_EXT_RE.test(f.name));
    if (!files.length) { toast('Those files are not images.'); return; }
    if (S.importing || S.scanning) return;
    S.importing = true; updateStartBtn(); $('dropZone').classList.add('disabled');
    $('importBar').hidden = false; $('importFill').style.width = '0%';
    const byHash = new Map(); vault.forEach((v) => { if (!byHash.has(v.hash)) byHash.set(v.hash, []); byHash.get(v.hash).push(v); });
    let bytes = vault.reduce((s, v) => s + v.size, 0), add = 0, dup = 0, fail = 0;
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        try {
          if (!f.size) throw new Error('empty file');
          if (bytes + f.size > MAX_VAULT_BYTES) { fail++; log(`Skipped ${f.name}: over the ${MAX_VAULT_BYTES / 1048576} MB limit.`); continue; }
          const buf = await f.arrayBuffer(), hash = await hashBuffer(buf), matches = byHash.get(hash) || [];
          let isDup = false;
          if (matches.length) { if (hash.startsWith('sha256:')) isDup = true; else for (const m of matches) if (await blobEquals(m.blob, buf)) { isDup = true; break; } }
          if (isDup) { dup++; log(`Skipped duplicate: ${f.name}`); continue; }
          const item = { id: `p${++importSeq}`, name: f.name, size: buf.byteLength, hash, blob: new Blob([buf], { type: f.type || guessType(f.name) }) };
          if (!byHash.has(hash)) byHash.set(hash, []); byHash.get(hash).push(item);
          vault.push(item); bytes += item.size; add++;
        } catch (e) { fail++; log(`Could not add ${f.name}: ${e.message}`); }
        finally { $('importFill').style.width = `${Math.round(((i + 1) / files.length) * 100)}%`; await maybeYield(); }
      }
    } finally {
      S.importing = false; $('dropZone').classList.remove('disabled');
      vault.sort((a, b) => collator.compare(a.name, b.name));
      renderVault();
      setTimeout(() => { $('importBar').hidden = true; }, 400);
      const parts = [`Added ${add} page${add === 1 ? '' : 's'}`]; if (dup) parts.push(`${dup} duplicate${dup === 1 ? '' : 's'} skipped`); if (fail) parts.push(`${fail} failed`);
      toast(parts.join(' · ')); log(parts.join(' · '));
    }
  }
  $('imgPicker').addEventListener('change', (e) => { const files = Array.from(e.target.files || []); e.target.value = ''; importFiles(files); });
  const dz = $('dropZone');
  ['dragenter', 'dragover'].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
  dz.addEventListener('drop', (e) => importFiles(Array.from((e.dataTransfer && e.dataTransfer.files) || [])));
  $('clearVaultBtn').addEventListener('click', () => {
    if (S.scanning || S.importing) return;
    vault = []; vaultThumbUrls.forEach((u) => URL.revokeObjectURL(u)); vaultThumbUrls.clear();
    resetResults(); renderVault(); toast('Cleared all pages');
  });

  // ───────────────────────── Scan ─────────────────────────
  function resetResults() {
    S.gen++; records = []; S.scanned = false; S.exportBuilt = false; S.exportStale = false;
    thumbUrls.forEach((u) => URL.revokeObjectURL(u)); thumbUrls.clear();
    $('reviewGrid').textContent = ''; $('downloadList').textContent = '';
    $('reviewPanel').hidden = true; $('exportPanel').hidden = true; $('scanPanel').hidden = true;
    $('copyManifestBtn').disabled = true;
  }
  async function waitPaused() { while (S.paused && !S.stop) await sleep(120); }

  async function runScan() {
    const items = vault.slice(), st0 = settings(), gen = S.gen, t0 = performance.now();
    $('scanPanel').hidden = false; $('reviewPanel').hidden = false;
    $('scanTitle').textContent = 'Scanning'; $('pauseBtn').hidden = false; $('stopBtn').hidden = false; $('pauseBtn').textContent = 'Pause';
    setFilter('flagged', true);
    let done = 0, flagged = 0;
    const decodeSafe = (it) => decodeBlob(it.blob).then((b) => ({ b }), (e) => ({ e }));
    let next = items.length ? decodeSafe(items[0]) : null;
    try {
      for (let i = 0; i < items.length; i++) {
        await waitPaused(); if (S.stop || gen !== S.gen) break;
        const item = items[i], res = await next;
        next = i + 1 < items.length ? decodeSafe(items[i + 1]) : null;
        const rec = { id: item.id, name: item.name, safeName: safeFile(item.name), blob: item.blob, w: 0, h: 0, boxes: [], decision: 'auto', error: null, outCache: new Map() };
        $('scanName').textContent = item.name;
        const bmp = res.b;
        try {
          if (res.e) throw res.e;
          const [w, h] = dims(bmp); rec.w = w; rec.h = h;
          if (!w || !h) throw new Error('Image has no size');
          if (w * h > MAX_IMAGE_PIXELS) throw new Error(`Too large (${(w * h / 1e6).toFixed(0)} MP, limit 40 MP)`);
          drawPreview(bmp, w, h);
          rec.boxes = await detectPage(bmp, w, h, st0.deep);
          await renderThumb(rec, settings(), bmp);
        } catch (err) { rec.error = err.message || String(err); log(`Excluded ${item.name}: ${rec.error}`); }
        finally { closeBmp(bmp); }
        if (gen !== S.gen) break;
        records.push(rec); done++;
        const st = settings(); if (statusOf(rec, st) === 'covered' || statusOf(rec, st) === 'removed') flagged++;
        if (rec.boxes.length) log(`${item.name}: ${rec.boxes.filter((b) => b.score >= st.thresh).length} detection(s) ≥ ${pct(st.thresh)} — ${describe(rec, st)}`);
        const secs = (performance.now() - t0) / 1000, rate = done / Math.max(secs, 0.1), left = (items.length - done) / Math.max(rate, 1e-6);
        $('progressFill').style.width = `${(done / items.length) * 100}%`;
        $('statDone').textContent = `${done}/${items.length}`; $('statFlag').textContent = String(flagged);
        $('statSpeed').textContent = rate >= 1 ? `${rate.toFixed(1)}/s` : `${(1 / rate).toFixed(1)}s/pg`;
        $('statEta').textContent = left < 1 ? '<1s' : left < 90 ? `${Math.round(left)}s` : `${Math.round(left / 60)}m`;
        appendCardIfVisible(rec); updateCounts();
      }
    } finally { if (next) next.then((r) => closeBmp(r.b)); }
    if (gen !== S.gen) return;
    S.scanned = true;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    $('scanTitle').textContent = S.stop ? `Stopped after ${done} pages` : `Scan complete · ${done} pages in ${secs}s`;
    $('scanName').textContent = flagged ? `${flagged} page${flagged === 1 ? '' : 's'} covered. Check them in Review below.` : 'Nothing explicit found. Check the Maybe tab if anything is listed there.';
    $('pauseBtn').hidden = true; $('stopBtn').hidden = true;
    $('exportPanel').hidden = false;
    const st = settings(), counts = countAll(st);
    setFilter(counts.flagged ? 'flagged' : counts.removed ? 'removed' : counts.maybe ? 'maybe' : 'all', true);
    toast(S.stop ? `Stopped. ${done} pages scanned.` : `Done: ${flagged} of ${done} pages covered.`);
    log(`Scan finished: ${done} pages, ${flagged} flagged, ${secs}s.`);
  }
  function drawPreview(bmp, w, h) {
    const c = prevCtx.canvas, s = Math.min(c.width / w, c.height / h);
    prevCtx.fillStyle = '#000'; prevCtx.fillRect(0, 0, c.width, c.height);
    prevCtx.drawImage(bmp, (c.width - w * s) / 2, (c.height - h * s) / 2, w * s, h * s);
  }

  $('startBtn').addEventListener('click', async () => {
    if (!S.ready || !vault.length || S.scanning || S.importing) return;
    resetResults();
    S.stop = false; S.paused = false; S.scanning = true;
    $('deepScanCheck').disabled = true; renderVault();
    try { await runScan(); }
    catch (e) { log(`Scan failed: ${e.message}`); toast(`Scan failed: ${e.message}`, 5000); }
    finally { S.scanning = false; $('deepScanCheck').disabled = false; renderVault(); }
  });
  $('pauseBtn').addEventListener('click', () => { S.paused = !S.paused; $('pauseBtn').textContent = S.paused ? 'Resume' : 'Pause'; $('scanTitle').textContent = S.paused ? 'Paused' : 'Scanning'; });
  $('stopBtn').addEventListener('click', () => { S.stop = true; S.paused = false; toast('Stopping after this page…'); });

  // ───────────────────────── Review grid ─────────────────────────
  function countAll(st) {
    const c = { flagged: 0, maybe: 0, removed: 0, all: records.length };
    records.forEach((r) => { if (inFilter(r, st, 'flagged')) c.flagged++; if (inFilter(r, st, 'removed')) c.removed++; if (isMaybe(r, st)) c.maybe++; });
    return c;
  }
  function updateCounts() {
    const c = countAll(settings());
    $('cntFlagged').textContent = c.flagged; $('cntMaybe').textContent = c.maybe; $('cntRemoved').textContent = c.removed; $('cntAll').textContent = c.all;
    const empty = !$('reviewGrid').children.length;
    $('reviewEmpty').hidden = !empty;
    if (empty) $('reviewEmpty').textContent = { flagged: S.scanning ? 'Covered pages will appear here as they are found.' : 'No pages needed covering at this sensitivity.', maybe: 'No borderline pages.', removed: 'No pages are being removed.', all: 'No pages scanned yet.' }[S.filter];
  }
  function makeCard(rec, st) {
    const s = statusOf(rec, st), card = document.createElement('button');
    card.type = 'button'; card.className = 'rcard'; card.dataset.id = rec.id;
    const box = document.createElement('div'); box.className = 'rimg';
    const img = document.createElement('img'); img.alt = rec.name; img.decoding = 'async'; img.loading = 'lazy';
    const u = thumbUrls.get(rec.id);
    if (u) { img.src = u; box.appendChild(img); }
    else { const n = document.createElement('span'); n.className = 'noimg'; n.textContent = rec.error ? 'Could not read this file' : 'Preparing…'; box.appendChild(n); }
    const meta = document.createElement('div'); meta.className = 'rmeta';
    const pill = document.createElement('span'); const [pc, pt] = isMaybe(rec, st) ? ['maybe', 'Maybe'] : PILL[s]; pill.className = `pill ${pc}`; pill.textContent = pt;
    const name = document.createElement('span'); name.className = 'rname'; name.textContent = rec.name;
    const why = document.createElement('span'); why.className = 'why'; why.textContent = describe(rec, st);
    meta.append(pill, name, why); card.append(box, meta);
    card.addEventListener('click', () => openViewer(rec.id));
    return card;
  }
  function appendCardIfVisible(rec) {
    const st = settings(); if (!inFilter(rec, st, S.filter)) return;
    $('reviewGrid').appendChild(makeCard(rec, st));
  }
  function renderGrid() {
    const st = settings(), grid = $('reviewGrid'), frag = document.createDocumentFragment();
    records.filter((r) => inFilter(r, st, S.filter)).forEach((r) => frag.appendChild(makeCard(r, st)));
    grid.textContent = ''; grid.appendChild(frag); updateCounts();
  }
  function setFilter(f, silent) {
    S.filter = f;
    document.querySelectorAll('.tab').forEach((t) => t.setAttribute('aria-selected', String(t.dataset.filter === f)));
    if (!silent || records.length) renderGrid(); else updateCounts();
  }
  document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => setFilter(t.dataset.filter)));

  // Re-render thumbnails whose covered look changed (after a settings change or an edit).
  let refreshRunning = false, refreshAgain = false;
  async function refreshThumbs() {
    if (refreshRunning) { refreshAgain = true; return; }
    refreshRunning = true;
    try {
      do {
        refreshAgain = false;
        const st = settings(), gen = S.gen;
        for (const r of records) {
          if (gen !== S.gen) return;
          if (!r.error && r.thumbSig !== renderSig(r, st)) {
            await renderThumb(r, st);
            const card = qs(`.rcard[data-id="${r.id}"] img`, $('reviewGrid')); if (card) card.src = thumbUrls.get(r.id);
          }
          await maybeYield();
        }
      } while (refreshAgain);
    } finally { refreshRunning = false; }
  }
  function onSettingsChanged(heavy) {
    updateStartBtn();
    if (!records.length) return;
    renderGrid(); markExportStale();
    if (heavy) refreshThumbs();
  }
  $('threshSlider').addEventListener('input', (e) => { $('threshVal').textContent = `${e.target.value}%`; $('threshHint').textContent = threshHint(Number(e.target.value)); if (records.length) { updateCounts(); } });
  $('threshSlider').addEventListener('change', () => onSettingsChanged(true));
  [0, 1, 2].forEach((i) => $('cls' + i).addEventListener('change', () => onSettingsChanged(true)));
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener('change', () => onSettingsChanged(true)));

  // ───────────────────────── Viewer ─────────────────────────
  const V = { open: false, list: [], idx: 0, rec: null, bmp: null, bmpFor: null, view: 'censored', undo: [], drag: null, k: 1, ox: 0, oy: 0, changed: false, armed: false, loadToken: 0 };
  const vCanvas = $('vCanvas'), vCtx = vCanvas.getContext('2d');

  function openViewer(id) {
    const st = settings();
    V.list = records.filter((r) => inFilter(r, st, S.filter) && !r.error).map((r) => r.id);
    if (!V.list.includes(id)) V.list = [id];
    V.idx = V.list.indexOf(id); V.open = true;
    $('viewer').hidden = false; document.body.style.overflow = 'hidden';
    loadViewerPage();
  }
  function closeViewer() {
    commitViewerChanges();
    V.open = false; $('viewer').hidden = true; document.body.style.overflow = '';
    closeBmp(V.bmp); V.bmp = null; V.bmpFor = null;
    renderGrid();
  }
  function commitViewerChanges() {
    if (!V.changed || !V.rec) return;
    V.changed = false; V.rec.thumbSig = null; markExportStale(); refreshThumbs();
  }
  async function loadViewerPage() {
    commitViewerChanges();
    const rec = records.find((r) => r.id === V.list[V.idx]); if (!rec) return closeViewer();
    V.rec = rec; V.undo = []; V.armed = false; $('vUndo').disabled = true;
    $('vTitle').textContent = rec.name;
    $('vPrev').disabled = V.idx <= 0; $('vNext').disabled = V.idx >= V.list.length - 1;
    syncDecision();
    const token = ++V.loadToken;
    if (V.bmpFor !== rec.id) {
      $('vLoading').hidden = false;
      const bmp = await decodeFit(rec.blob, rec.w, rec.h, VIEW_MAX).catch(() => null);
      if (token !== V.loadToken || !V.open) { closeBmp(bmp); return; }
      closeBmp(V.bmp); V.bmp = bmp; V.bmpFor = rec.id; $('vLoading').hidden = true;
    }
    drawViewer();
  }
  function syncDecision() {
    const rec = V.rec, st = settings();
    document.querySelectorAll('input[name="vdecide"]').forEach((r) => { r.checked = r.value === rec.decision; });
    $('vOrigLabel').textContent = 'Keep original'; $('vOrigLabel').classList.remove('armed');
    const s = statusOf(rec, st);
    $('vSub').textContent = `${V.idx + 1} of ${V.list.length} · ${PILL[s][1]} · ${describe(rec, st)}`;
  }
  function drawViewer() {
    const rec = V.rec, bmp = V.bmp; if (!rec || !bmp) return;
    const stage = $('vStage'), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const availW = stage.clientWidth - 16, availH = stage.clientHeight - 16;
    const fit = Math.min(availW / rec.w, availH / rec.h);
    const cssW = Math.max(1, Math.floor(rec.w * fit)), cssH = Math.max(1, Math.floor(rec.h * fit));
    vCanvas.style.width = `${cssW}px`; vCanvas.style.height = `${cssH}px`;
    vCanvas.width = Math.round(cssW * dpr); vCanvas.height = Math.round(cssH * dpr);
    V.k = vCanvas.width / rec.w;
    const st = settings(), on = activeBoxes(rec, st), decided = rec.decision;
    const cover = V.view === 'censored' && decided !== 'original' && decided !== 'remove';
    renderPage(vCtx, bmp, rec.w, rec.h, V.k, cover ? on : [], st.mode === 'remove' ? 'black' : st.mode);
    if (decided === 'remove' || (V.view === 'censored' && statusOf(rec, st) === 'removed')) {
      vCtx.fillStyle = 'rgba(8,8,12,.55)'; vCtx.fillRect(0, 0, vCanvas.width, vCanvas.height);
      label(vCtx, 'This page will be removed', vCanvas.width / 2, vCanvas.height / 2, true);
    }
    // Box outlines: solid = will be covered, dashed = found but switched off.
    const lw = Math.max(2, 2 * dpr), fs = Math.round(12 * dpr);
    for (const b of visibleBoxes(rec, st)) {
      const isOn = boxOn(b, st), p = padded(b, rec.w, rec.h);
      vCtx.save();
      vCtx.lineWidth = lw; vCtx.strokeStyle = isOn ? '#ffb84d' : 'rgba(235,232,226,.75)';
      vCtx.setLineDash(isOn ? [] : [6 * dpr, 5 * dpr]);
      vCtx.strokeRect(p.x * V.k, p.y * V.k, p.w * V.k, p.h * V.k);
      vCtx.restore();
      const txt = `${b.manual ? 'Your box' : CLASS_LABELS[b.cls]}${b.manual ? '' : ' ' + pct(b.score)}${isOn ? '' : ' · off'}`;
      vCtx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
      const tw = vCtx.measureText(txt).width + 10 * dpr, th = fs + 8 * dpr;
      let lx = p.x * V.k, ly = p.y * V.k - th; if (ly < 0) ly = p.y * V.k;
      lx = Math.min(lx, vCanvas.width - tw);
      vCtx.fillStyle = isOn ? '#ffb84d' : 'rgba(20,22,28,.85)'; vCtx.fillRect(lx, ly, tw, th);
      vCtx.fillStyle = isOn ? '#1a1205' : '#ebe8e2'; vCtx.textBaseline = 'middle'; vCtx.fillText(txt, lx + 5 * dpr, ly + th / 2);
    }
    if (V.drag && V.drag.drawing) {
      const d = V.drag, x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1);
      vCtx.save(); vCtx.strokeStyle = '#6fa8ff'; vCtx.lineWidth = lw; vCtx.setLineDash([5 * dpr, 4 * dpr]);
      vCtx.fillStyle = 'rgba(111,168,255,.15)';
      vCtx.fillRect(x * V.k, y * V.k, Math.abs(d.x1 - d.x0) * V.k, Math.abs(d.y1 - d.y0) * V.k);
      vCtx.strokeRect(x * V.k, y * V.k, Math.abs(d.x1 - d.x0) * V.k, Math.abs(d.y1 - d.y0) * V.k); vCtx.restore();
    }
  }
  function label(ctx, text, x, y, center) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.font = `700 ${Math.round(16 * dpr)}px "Space Grotesk", system-ui, sans-serif`; ctx.fillStyle = '#ebe8e2';
    ctx.textAlign = center ? 'center' : 'left'; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y); ctx.textAlign = 'left';
  }
  // Show everything that is on, plus switched-off finds that are at least half the sensitivity (worth a look).
  function visibleBoxes(rec, st) {
    return rec.boxes.filter((b) => boxOn(b, st) || b.manual || b.user === false || (st.classes.includes(b.cls) && b.score >= st.thresh * MAYBE_FACTOR));
  }
  function pagePoint(e) {
    const r = vCanvas.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * V.rec.w, y: ((e.clientY - r.top) / r.height) * V.rec.h };
  }
  function pushUndo() { V.undo.push({ boxes: V.rec.boxes.map((b) => ({ ...b })), decision: V.rec.decision }); if (V.undo.length > 50) V.undo.shift(); $('vUndo').disabled = false; V.changed = true; }
  vCanvas.addEventListener('pointerdown', (e) => {
    if (!V.rec || !V.bmp) return;
    vCanvas.setPointerCapture(e.pointerId);
    const p = pagePoint(e); V.drag = { id: e.pointerId, x0: p.x, y0: p.y, x1: p.x, y1: p.y, sx: e.clientX, sy: e.clientY, drawing: false };
  });
  vCanvas.addEventListener('pointermove', (e) => {
    const d = V.drag; if (!d || d.id !== e.pointerId) return;
    if (!d.drawing && Math.hypot(e.clientX - d.sx, e.clientY - d.sy) > 8) d.drawing = true;
    if (d.drawing) { const p = pagePoint(e); d.x1 = Math.max(0, Math.min(V.rec.w, p.x)); d.y1 = Math.max(0, Math.min(V.rec.h, p.y)); drawViewer(); }
  });
  function endDrag(e, cancelled) {
    const d = V.drag; if (!d || d.id !== e.pointerId) return; V.drag = null;
    if (cancelled) { drawViewer(); return; }
    const rec = V.rec, st = settings();
    if (d.drawing) {
      const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
      if (w * V.k > 10 && h * V.k > 10) {
        pushUndo();
        rec.boxes.push({ id: ++boxSeq, cls: -1, score: 1, x: Math.min(d.x0, d.x1), y: Math.min(d.y0, d.y1), w, h, manual: true, user: true });
        if (rec.decision !== 'auto') rec.decision = 'auto';
        toast('Box added');
      }
    } else {
      // Tap: toggle the smallest box under the finger.
      const hits = visibleBoxes(rec, st).filter((b) => { const p = padded(b, rec.w, rec.h); return d.x0 >= p.x && d.x0 <= p.x + p.w && d.y0 >= p.y && d.y0 <= p.y + p.h; })
        .sort((a, b) => a.w * a.h - b.w * b.h);
      if (hits.length) {
        pushUndo();
        const b = hits[0], nowOn = !boxOn(b, st);
        if (b.manual && !nowOn) rec.boxes = rec.boxes.filter((x) => x !== b); else b.user = nowOn;
        toast(b.manual && !nowOn ? 'Box deleted' : nowOn ? 'Box switched on' : 'Box switched off', 1400);
      }
    }
    syncDecision(); drawViewer();
  }
  vCanvas.addEventListener('pointerup', (e) => endDrag(e, false));
  vCanvas.addEventListener('pointercancel', (e) => endDrag(e, true));
  $('vUndo').addEventListener('click', () => {
    const s = V.undo.pop(); if (!s) return;
    V.rec.boxes = s.boxes; V.rec.decision = s.decision; V.changed = true;
    $('vUndo').disabled = !V.undo.length; syncDecision(); drawViewer();
  });
  document.querySelectorAll('input[name="vview"]').forEach((r) => r.addEventListener('change', () => { V.view = r.value; drawViewer(); }));
  document.querySelectorAll('input[name="vdecide"]').forEach((r) => {
    r.addEventListener('click', (e) => {
      if (r.value === 'original' && V.rec.decision !== 'original' && !V.armed) {
        // Two-tap confirm: keeping the uncensored original is a deliberate choice.
        e.preventDefault(); V.armed = true;
        $('vOrigLabel').textContent = 'Tap again to keep uncovered'; $('vOrigLabel').classList.add('armed');
        setTimeout(() => { if (V.armed) { V.armed = false; syncDecision(); } }, 3500);
      }
    });
    r.addEventListener('change', () => {
      if (!r.checked) return;
      pushUndo(); V.armed = false; V.rec.decision = r.value;
      toast({ auto: 'Page will be covered', remove: 'Page will be removed from the export', original: 'Original kept: this page will NOT be covered' }[r.value], 2000);
      syncDecision(); drawViewer();
    });
  });
  const go = (d) => { const n = V.idx + d; if (n < 0 || n >= V.list.length) return; V.idx = n; loadViewerPage(); };
  $('vPrev').addEventListener('click', () => go(-1));
  $('vNext').addEventListener('click', () => go(1));
  $('vClose').addEventListener('click', closeViewer);
  document.addEventListener('keydown', (e) => {
    if (!V.open) return;
    if (e.key === 'Escape') closeViewer();
    else if (e.key === 'ArrowLeft') go(-1);
    else if (e.key === 'ArrowRight') go(1);
    else if (e.key.toLowerCase() === 'o') { V.view = V.view === 'censored' ? 'original' : 'censored'; qs(`input[name="vview"][value="${V.view}"]`).checked = true; drawViewer(); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); $('vUndo').click(); }
  });
  if ('ResizeObserver' in window) new ResizeObserver(() => { if (V.open) drawViewer(); }).observe($('vStage'));
  else window.addEventListener('resize', () => { if (V.open) drawViewer(); });

  // ───────────────────────── Export ─────────────────────────
  function markExportStale() {
    if (!S.exportBuilt) return;
    S.exportStale = true;
    document.querySelectorAll('#downloadList .btn.dl').forEach((b) => b.classList.add('stale'));
    if (!$('staleNote')) { const n = document.createElement('div'); n.id = 'staleNote'; n.className = 'dl-note'; n.textContent = 'You changed things since this export was built. Build again to include them.'; $('downloadList').prepend(n); }
    $('buildBtn').textContent = 'Update export';
  }
  function stampLabel(ctx, x, y, text, scale) {
    const pad = Math.round(6 * scale), fs = Math.round(15 * scale);
    ctx.font = `700 ${fs}px Inter, system-ui, sans-serif`;
    const tw = Math.ceil(ctx.measureText(text).width);
    ctx.fillStyle = 'rgba(255,255,255,.92)'; ctx.fillRect(x, y, tw + pad * 2, fs + pad * 2);
    ctx.fillStyle = '#111'; ctx.textBaseline = 'middle'; ctx.fillText(text, x + pad, y + pad + fs / 2 + 1); ctx.textBaseline = 'alphabetic';
  }
  // Full-resolution output for one page (cached per look + page number).
  async function renderOutput(rec, st, stamp, num) {
    const s = statusOf(rec, st), key = `${renderSig(rec, st)}|${stamp ? num : 0}`;
    if (rec.outCache.has(key)) return rec.outCache.get(key);
    let blob;
    if (s !== 'covered' && !stamp) blob = rec.blob;
    else {
      const bmp = await decodeBlob(rec.blob);
      try {
        workC.width = rec.w; workC.height = rec.h;
        renderPage(workCtx, bmp, rec.w, rec.h, 1, s === 'covered' ? activeBoxes(rec, st) : [], st.mode);
        if (stamp) { const sc = Math.max(1, Math.min(rec.w, rec.h) / 700); stampLabel(workCtx, Math.round(10 * sc), Math.round(10 * sc), String(num), sc); }
        blob = await toJpeg(workC);
      } finally { closeBmp(bmp); workC.width = 1; workC.height = 1; }
    }
    rec.outCache.clear(); rec.outCache.set(key, blob);
    return blob;
  }
  async function layoutSheets(pages, layout, stamp, firstNum, onStep) {
    const out = [], used = new Set();
    if (layout === 'single') {
      for (let i = 0; i < pages.length; i++) {
        const { rec, blob } = pages[i], ext = MIME_EXT[blob.type] || splitName(rec.safeName)[1] || '.jpg';
        out.push({ name: uniqueName(`${String(firstNum + i).padStart(4, '0')}_${splitName(rec.safeName)[0]}${ext}`, used), blob }); onStep();
      }
      return out;
    }
    const cols = layout === 'grid9' ? 3 : layout === 'grid4' ? 2 : 1, rows = layout === 'grid9' ? 3 : layout === 'grid4' ? 2 : 3;
    const per = cols * rows, cw = 700, ch = 990;
    for (let s = 0; s * per < pages.length; s++) {
      const chunk = pages.slice(s * per, (s + 1) * per);
      stitchC.width = cols * cw; stitchC.height = (layout === 'strip3' ? chunk.length : rows) * ch;
      stitchCtx.fillStyle = '#111'; stitchCtx.fillRect(0, 0, stitchC.width, stitchC.height); stitchCtx.imageSmoothingQuality = 'high';
      for (let k = 0; k < chunk.length; k++) {
        const bmp = await decodeBlob(chunk[k].blob);
        try {
          const [bw, bh] = dims(bmp), dx = (k % cols) * cw, dy = Math.floor(k / cols) * ch, sc = Math.min((cw - 8) / bw, (ch - 8) / bh);
          stitchCtx.drawImage(bmp, dx + 4 + ((cw - 8) - bw * sc) / 2, dy + 4 + ((ch - 8) - bh * sc) / 2, bw * sc, bh * sc);
          if (stamp) stampLabel(stitchCtx, dx + 8, dy + 8, String(firstNum + s * per + k), 1);
        } finally { closeBmp(bmp); }
        onStep(); await maybeYield();
      }
      out.push({ name: uniqueName(`Sheet_${String(s + 1).padStart(3, '0')}.jpg`, used), blob: await toJpeg(stitchC) });
    }
    return out;
  }
  async function zipEntries(entries) {
    const chunks = []; let ok, fail; const fin = new Promise((r, j) => { ok = r; fail = j; });
    const zip = new fflate.Zip((err, dat, final) => { if (err) { fail(err); return; } chunks.push(dat); if (final) ok(); });
    const mtime = new Date();
    for (const e of entries) {
      const bytes = e.bytes || new Uint8Array(await e.blob.arrayBuffer());
      const f = new fflate.ZipPassThrough(e.name); f.mtime = mtime; zip.add(f); f.push(bytes, true);
      await maybeYield();
    }
    zip.end(); await fin;
    return new Blob(chunks, { type: 'application/zip' });
  }
  function reportText(st, title, ext) {
    const lines = [
      `MANGA SANITIZER REPORT — ${title}.${ext}`,
      `Made with Manga Sanitizer ${VERSION} on ${new Date().toISOString()}`,
      `Detector: deepghs anime_censor_detection v1.0_n (${S.engine}) · sensitivity ${pct(st.thresh)} · deep scan ${$('deepScanCheck').checked ? 'on' : 'off'}`,
      `Detecting: ${st.classes.map((i) => CLASS_LABELS[i]).join(', ') || 'nothing'} · cover style: ${st.mode}`,
      'Automatic detection can miss things. Review before sharing.', ''
    ];
    const groups = { covered: [], original: [], removed: [], clean: [], error: [] };
    records.forEach((r) => groups[statusOf(r, st)].push(r));
    const line = (r) => `  ${r.name} — ${describe(r, st)}`;
    lines.push(`Covered (${groups.covered.length}):`, ...groups.covered.map(line));
    lines.push(`Kept uncovered by choice (${groups.original.length}):`, ...groups.original.map(line));
    lines.push(`Removed (${groups.removed.length}):`, ...groups.removed.map(line));
    lines.push(`Clean (${groups.clean.length})`);
    lines.push(`Could not read (${groups.error.length}):`, ...groups.error.map((r) => `  ${r.name} — ${r.error}`));
    return lines.join('\n');
  }
  let latestReport = '';
  $('buildBtn').addEventListener('click', async () => {
    if (S.building || S.scanning || !records.length) return;
    S.building = true; $('buildBtn').disabled = true; $('buildBar').hidden = false; $('buildFill').style.width = '0%';
    const st = settings(), stamp = $('stampPageCheck').checked, layout = $('layoutSelect').value, ext = $('formatSelect').value;
    const title = safeFile(($('exportTitleInput').value || 'Sanitized_Manga').trim()).replace(/\./g, '_') || 'Sanitized_Manga';
    const included = records.filter((r) => ['covered', 'clean', 'original'].includes(statusOf(r, st)));
    const per = Number($('bundleSelect').value) || Math.max(1, included.length);
    if (!included.length) { toast('Every page is removed — nothing to export.'); S.building = false; $('buildBtn').disabled = false; $('buildBar').hidden = true; return; }
    const total = included.length * 2; let step = 0;
    const tick = () => { step++; $('buildFill').style.width = `${(step / total) * 100}%`; };
    try {
      const pages = [];
      for (let i = 0; i < included.length; i++) { pages.push({ rec: included[i], blob: await renderOutput(included[i], st, stamp && layout === 'single', i + 1) }); tick(); await maybeYield(); }
      latestReport = reportText(st, title, ext);
      const packs = Math.ceil(pages.length / per), list = $('downloadList');
      list.textContent = '';
      for (let p = 0; p < packs; p++) {
        const chunk = pages.slice(p * per, (p + 1) * per), name = packs === 1 ? title : `${title}_Part${p + 1}`;
        const sheets = await layoutSheets(chunk, layout, stamp, p * per + 1, tick);
        const entries = sheets.slice();
        if (ext === 'cbz') entries.push({ name: 'ComicInfo.xml', bytes: new TextEncoder().encode(`<?xml version="1.0" encoding="utf-8"?>\n<ComicInfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema">\n  <Title>${xmlEsc(name)}</Title>\n  <PageCount>${sheets.length}</PageCount>\n  <Notes>${xmlEsc('Processed by Manga Sanitizer ' + VERSION + '. Automated detection, reviewed by the owner.')}</Notes>\n</ComicInfo>\n`) });
        entries.push({ name: '_REPORT.txt', bytes: new TextEncoder().encode(latestReport) });
        const zip = await zipEntries(entries), fname = `${name}.${ext}`;
        const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'btn dl';
        const left = document.createElement('span'); left.textContent = `Download ${fname}`;
        const right = document.createElement('span'); right.className = 'meta'; right.textContent = `${chunk.length} pages · ${fmtMB(zip.size)} MB`;
        btn.append(left, right); btn.addEventListener('click', () => saveFile(zip, fname));
        list.appendChild(btn);
      }
      if (inClaudeViewer() && ext === 'cbz') { const n = document.createElement('div'); n.className = 'meta'; n.textContent = 'In this viewer CBZ files save with a .zip ending. Rename to .cbz if your reader needs it.'; list.appendChild(n); }
      S.exportBuilt = true; S.exportStale = false; $('buildBtn').textContent = 'Build again'; $('copyManifestBtn').disabled = false;
      toast(packs === 1 ? 'Export ready' : `${packs} packs ready`);
      log(`Built ${packs} pack(s): ${included.length} pages.`);
    } catch (e) { toast(`Export failed: ${e.message}`, 5000); log(`Export failed: ${e.message}`); }
    finally { S.building = false; $('buildBtn').disabled = false; setTimeout(() => { $('buildBar').hidden = true; }, 500); }
  });
  ['layoutSelect', 'formatSelect', 'bundleSelect', 'stampPageCheck', 'exportTitleInput'].forEach((id) => $(id).addEventListener('change', markExportStale));
  $('copyManifestBtn').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(latestReport); toast('Report copied'); }
    catch (e) { log(latestReport); toast('Copy blocked — the report is in the technical log.'); }
  });
  window.addEventListener('beforeunload', (e) => { if (S.scanning || S.building) { e.preventDefault(); e.returnValue = ''; } });

  // ───────────────────────── Self-test ─────────────────────────
  async function selfTest() {
    const c = mk(320, 480), ctx = c.getContext('2d'); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 320, 480);
    const blob = await toJpeg(c), bmp = await decodeBlob(blob);
    try {
      const out = mk(320, 480), octx = out.getContext('2d', { willReadFrequently: true });
      renderPage(octx, bmp, 320, 480, 1, [{ x: 100, y: 100, w: 80, h: 80 }], 'black');
      const px = octx.getImageData(140, 140, 1, 1).data, edge = octx.getImageData(10, 10, 1, 1).data;
      if (px[0] > 5 || edge[0] < 240) throw new Error('cover rendering');
      log('✓ 1/5 Cover drawn exactly inside the box, rest of page untouched');
    } finally { closeBmp(bmp); }
    let caught = false; try { await decodeBlob(new Blob([new Uint8Array([1, 2, 3])])); } catch (e) { caught = true; }
    if (!caught) throw new Error('corrupt image accepted'); log('✓ 2/5 Corrupt image rejected');
    const buf = await blob.arrayBuffer(); if (await hashBuffer(buf) !== await hashBuffer(buf.slice(0))) throw new Error('hash'); log('✓ 3/5 Duplicate fingerprint stable');
    const z = await zipEntries([{ name: 'a.jpg', blob }]), un = fflate.unzipSync(new Uint8Array(await z.arrayBuffer()));
    if (!un['a.jpg'] || un['a.jpg'][0] !== 0xFF) throw new Error('zip'); log('✓ 4/5 ZIP round trip');
    // Box mapping: a fake detection at the centre of a 640×448 input must land at the centre of a 1280×896 page region.
    const N = 2, C = 7, data = new Float32Array(C * N); data[0] = 320; data[N] = 224; data[2 * N] = 64; data[3 * N] = 32; data[4 * N] = 0.9;
    const m = decodeYolo(data, C, N, 100, 50, 2, 2)[0];
    if (!m || Math.abs(m.x - (100 + 288 * 2)) > 0.01 || Math.abs(m.w - 128) > 0.01 || m.cls !== 0) throw new Error('box mapping');
    if (S.ready) {
      const blank = mk(448, 640); blank.getContext('2d').fillStyle = '#fff'; blank.getContext('2d').fillRect(0, 0, 448, 640);
      const d = await detectRegion(blank, 0, 0, 448, 640);
      log(`✓ 5/5 Box mapping correct; detector on a blank page: ${d.filter((x) => x.score >= 0.28).length} finds (expected 0)`);
    } else log('✓ 5/5 Box mapping correct (detector not loaded)');
  }
  $('runTestsBtn').addEventListener('click', async () => {
    if (S.scanning || S.building) return;
    $('testBadge').textContent = 'Running…';
    try { await selfTest(); $('testBadge').textContent = 'All 5 checks passed'; }
    catch (e) { $('testBadge').textContent = `Failed: ${e.message}`; log(`Self-test failed: ${e.message}`); }
  });

  // ───────────────────────── Boot ─────────────────────────
  renderVault();
  if (!window.fflate || !fflate.Zip) { log('ZIP library failed to load; export will not work.'); }
  initDetector().then(() => updateStartBtn()).catch((e) => {
    S.engine = 'failed'; setEngine('err', 'Detector failed to load');
    log(`Detector failed: ${e.message}`); toast(`Detector failed to load: ${e.message}`, 6000); updateStartBtn();
  });
})();
