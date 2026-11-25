// Phone/browser client for "Option B": reads the Pi's MJPEG stream, runs MediaPipe Hands + Pose (Tasks Vision, wasm), the ported
// feature code + motion router and the two classifiers (LiteRT.js), shows the Bangla word, plays the pre-recorded audio and POSTs each
// confirmed word to the Pi (/word) for the OLED and, if the Pi has a speaker, for its audio (the phone then mutes itself). The motion router is the time-based router2.js (limits in seconds, so it works at any frame
// rate); recognizer.js is the notebook's own router, kept for comparison.
//
// URL options:  ?router=old   use the notebook's per-frame router instead of the time-based one (default: time-based)
//               ?gpu=1        use the phone GPU for MediaPipe (falls back to CPU if it cannot start; the stats line says which)
//               ?workers=0    run both detectors in the page instead of two parallel Web Workers (default: workers on)
//               ?poseEvery=2  run Pose only on every 2nd frame and hold its last value in between (default 1 = every frame)
//               ?trace=1&autostart=1  test helpers
import {loadLiteRt, loadAndCompile, Tensor} from '@litertjs/core';
import {FilesetResolver} from '@mediapipe/tasks-vision';
import {Recognizer} from './recognizer.js';
import {Router2, TUNED} from './router2.js';
import {makeHands, makePose, compactHands, compactPose, slotsFrom} from './detect_common.js';

const CFG = {
  litertWasm: '/wasm/litert/', mediapipeWasm: '/wasm/mediapipe', handTask: '/models/hand_landmarker.task', poseTask: '/models/pose_landmarker_lite.task',
  staticModel: '/models/static_mlp_dynamic_range_fixedbatch.tflite', dynamicModel: '/models/dynamic_transformer_distilled_dynamic_range_fixedbatch.tflite',
  worker: '/detector_worker.js', staticN: 45,
};
const params = new URLSearchParams(location.search);
const wantDelegate = params.get('gpu') === '1' ? 'GPU' : 'CPU';
const useWorkers = params.get('workers') !== '0' && typeof Worker !== 'undefined';
const poseEvery = Math.max(1, parseInt(params.get('poseEvery') || '1', 10) || 1);
const routerKind = params.get('router') === 'old' ? 'old' : 'new';
const TRACE = params.get('trace') === '1';
const $ = (id) => document.getElementById(id);
window.__events = []; window.__trace = [];
window.__app = {processed: 0, received: 0, dropped: 0, gaps: 0, ready: false, error: null, state: '', delegate: '', workers: useWorkers, poseEvery, router: routerKind, msHands: 0, msPose: 0, msFrame: 0};

let running = false, ctrl = null, audioEl = null, history = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const setStatus = (s) => { $('status').textContent = s; };

async function runModel(model, data, shape) {
  const t = new Tensor(data, shape);
  const res = await model.run(t);
  const out = await res[0].moveTo('wasm');
  const probs = Array.from(out.toTypedArray());           // copy before anything is released
  try { t.delete(); } catch (e) { /* already released */ }
  for (const r of res) { try { r.delete(); } catch (e) { /* moved */ } }
  return probs;
}

// ---- a detector living in a worker: call({...}) returns a promise of the worker's reply ----
function spawnWorker() {
  const w = new Worker(CFG.worker), pending = new Map();
  let next = 1;
  w.onmessage = (e) => { const p = pending.get(e.data.id); if (p) { pending.delete(e.data.id); e.data.ok ? p.res(e.data) : p.rej(new Error(e.data.message)); } };
  w.onerror = (e) => { for (const p of pending.values()) p.rej(new Error('worker error: ' + (e.message || 'unknown'))); pending.clear(); };
  return {call: (msg, transfer) => new Promise((res, rej) => { const id = next++; pending.set(id, {res, rej}); w.postMessage({...msg, id}, transfer || []); }), terminate: () => w.terminate()};
}

async function loadEverything() {
  setStatus('loading the recognition engine (first start downloads about 40 MB from the Pi)...');
  await loadLiteRt(CFG.litertWasm);
  const [sModel, dModel] = await Promise.all([loadAndCompile(CFG.staticModel, {accelerator: 'wasm'}), loadAndCompile(CFG.dynamicModel, {accelerator: 'wasm'})]);
  const j = async (u) => (await fetch(u)).json();
  const [sl, sb, dl, db] = await Promise.all([j('/meta/static_index_to_label.json'), j('/meta/static_index_to_bangla.json'),
                                              j('/meta/dynamic_index_to_label.json'), j('/meta/dynamic_index_to_bangla.json')]);
  let det = null, mode = 'inline';
  if (useWorkers) {
    try {
      const hw = spawnWorker(), pw = spawnWorker();
      const [hr, pr] = await Promise.all([hw.call({type: 'init', kind: 'hands', delegate: wantDelegate, wasm: CFG.mediapipeWasm, model: CFG.handTask}),
                                          pw.call({type: 'init', kind: 'pose', delegate: wantDelegate, wasm: CFG.mediapipeWasm, model: CFG.poseTask})]);
      det = {hw, pw, delegate: hr.delegate === pr.delegate ? hr.delegate : `hands ${hr.delegate} / pose ${pr.delegate}`}; mode = 'workers';
    } catch (e) { console.warn('workers unavailable, running in the page instead:', e); det = null; }
  }
  if (!det) {
    const fileset = await FilesetResolver.forVisionTasks(CFG.mediapipeWasm);
    const h = await makeHands(fileset, wantDelegate, CFG.handTask), p = await makePose(fileset, wantDelegate, CFG.poseTask);
    det = {hands: h.landmarker, pose: p.landmarker, delegate: h.delegate === p.delegate ? h.delegate : `hands ${h.delegate} / pose ${p.delegate}`};
  }
  window.__app.delegate = det.delegate; window.__app.mode = mode;
  return {sModel, dModel, det, mode, sl, sb, dl, db};
}

// ---- MJPEG reader: parts are "--frame\r\n<headers>\r\n\r\n<jpeg>\r\n" with Content-Length, X-Timestamp-us, X-Seq ----
function findSeq(buf, seq, from = 0) {
  outer: for (let i = from; i <= buf.length - seq.length; i++) { for (let k = 0; k < seq.length; k++) if (buf[i + k] !== seq[k]) continue outer; return i; }
  return -1;
}
async function* readStream(url, signal) {
  const resp = await fetch(url, {signal, cache: 'no-store'});
  if (!resp.ok) throw new Error('stream HTTP ' + resp.status);
  const reader = resp.body.getReader(), dec = new TextDecoder(), CRLF2 = [13, 10, 13, 10];
  let buf = new Uint8Array(0);
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return;
    const nb = new Uint8Array(buf.length + value.length); nb.set(buf); nb.set(value, buf.length); buf = nb;
    for (;;) {
      const he = findSeq(buf, CRLF2);
      if (he < 0) break;
      const head = dec.decode(buf.subarray(0, he));
      const m = /Content-Length:\s*(\d+)/i.exec(head);
      if (!m) { buf = buf.slice(he + 4); continue; }
      const len = parseInt(m[1], 10), need = he + 4 + len + 2;
      if (buf.length < need) break;
      const ts = parseInt(/X-Timestamp-us:\s*(\d+)/i.exec(head)?.[1] ?? '0', 10), seq = parseInt(/X-Seq:\s*(\d+)/i.exec(head)?.[1] ?? '0', 10);
      const jpeg = buf.slice(he + 4, he + 4 + len);
      buf = buf.slice(need);
      yield {jpeg, ts, seq};
    }
  }
}

function playAudio(n, volume) {
  if ($('mute').checked) return;
  try {
    if (audioEl) { audioEl.pause(); }
    audioEl = new Audio('/audio/' + String(n).padStart(3, '0') + '.wav');
    audioEl.volume = volume;
    audioEl.play().catch(() => { $('audiohint').hidden = false; });
  } catch (e) { $('audiohint').hidden = false; }
}

function announce(kind, idx, conf, ctx, n, t) {
  const labels = kind === 'static' ? ctx.sl : ctx.dl, bangla = kind === 'static' ? ctx.sb : ctx.db;
  const label = labels[String(idx)] ?? '?', bn = bangla[String(idx)] ?? '?';
  $('word').textContent = bn; $('roman').textContent = `${label}  (${kind}, ${Math.round(conf * 100)}%)`;
  history.push(bn); if (history.length > 8) history.shift(); $('history').textContent = history.join('  ');
  const clip = kind === 'static' ? idx : CFG.staticN + idx;                      // audio/NNN.wav: static 0..44, dynamic 45..89
  playAudio(clip, parseFloat($('volume').value));
  fetch('/word', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({label, bangla: bn.replace('‑', '-'), kind, conf, idx, audio: clip})}).catch(() => {});
  window.__events.push({kind, idx, conf, n, t, label});
}

async function start() {
  if (running) return;
  running = true; $('start').disabled = true; $('stop').disabled = false; $('audiohint').hidden = true;
  window.__app.error = null;
  // When the Pi plays the words on its own speaker (--speaker), mute this phone so the word is not heard twice; untick "mute" to hear it here too.
  fetch('/status').then((r) => r.json()).then((s) => { if (s.speaker) { $('mute').checked = true; $('pispeaker').hidden = false; } }).catch(() => {});
  try {
    const ctx = await loadEverything();
    const call = (m, shape) => async (data) => runModel(m, data, shape);
    const recArgs = {
      classifyStatic: call(ctx.sModel, [1, 63]), classifyDynamic: call(ctx.dModel, [1, 122, 152]),
      staticNames: ctx.sb, dynamicNames: ctx.db,
    };
    const rec = routerKind === 'old' ? new Recognizer(recArgs) : new Router2({...recArgs, params: TUNED});
    window.__app.ready = true; window.__app.rec = rec;
    ctrl = new AbortController();
    let lastSeq = null, latest = null, wake = null, firstTs = null, lastMs = -1, t0 = performance.now(), emaMs = 0, emaH = 0, emaP = 0, recvCount = 0, procCount = 0, lastPose = null;
    const ema = (old, x) => (old ? old * 0.9 + x * 0.1 : x);
    const pump = (async () => {                       // stream -> newest frame slot (older unprocessed frames are dropped and counted)
      while (running) {
        try {
          setStatus('connecting to the Pi stream...');
          for await (const f of readStream('/stream', ctrl.signal)) {
            recvCount++; window.__app.received = recvCount;
            if (lastSeq !== null && f.seq !== lastSeq + 1) window.__app.gaps += f.seq - lastSeq - 1;     // frames the Pi skipped for this client
            lastSeq = f.seq;
            if (latest) window.__app.dropped++;
            latest = f; if (wake) { wake(); wake = null; }
            if (!running) return;
          }
        } catch (e) { if (!running) return; setStatus('stream lost, retrying...'); await sleep(1000); }
      }
    })();
    const stats = setInterval(() => {
      const s = (performance.now() - t0) / 1000, fps = procCount / Math.max(s, 1e-6);
      $('stats').textContent = `receiving ${(recvCount / Math.max(s, 1e-6)).toFixed(1)} fps | processing ${fps.toFixed(1)} fps (${emaMs.toFixed(0)} ms/frame; hands ${emaH.toFixed(0)}, pose ${emaP.toFixed(0)}) | ` +
        `${ctx.mode}, MediaPipe on ${window.__app.delegate}${poseEvery > 1 ? ', pose every ' + poseEvery : ''} | ${routerKind} router | dropped ${window.__app.dropped} | state ${rec.state}`;
      $('slow').hidden = !(procCount > 60 && fps < 24);
    }, 500);
    setStatus('running: show a sign to the camera');
    while (running) {
      if (!latest) { await new Promise((r) => { wake = r; setTimeout(r, 1000); }); continue; }
      const f = latest; latest = null;
      const tp = performance.now();
      if (firstTs === null) firstTs = f.ts;
      const ms = Math.max(lastMs + 1, Math.round(f.ts / 1000)); lastMs = ms;      // MediaPipe needs strictly increasing timestamps
      const doPose = procCount % poseEvery === 0;
      let hc, th = 0, tpose = 0;
      if (ctx.mode === 'workers') {
        const a = f.jpeg.buffer, b = doPose ? f.jpeg.slice().buffer : null;          // each worker gets its own copy and decodes it itself
        const [hr, pr] = await Promise.all([ctx.det.hw.call({type: 'frame', jpeg: a, ts: ms}, [a]), doPose ? ctx.det.pw.call({type: 'frame', jpeg: b, ts: ms}, [b]) : Promise.resolve(null)]);
        hc = hr.result; th = hr.ms; if (pr) { lastPose = pr.result; tpose = pr.ms; }
      } else {
        const bmp = await createImageBitmap(new Blob([f.jpeg], {type: 'image/jpeg'}));
        const a0 = performance.now(); hc = compactHands(ctx.det.hands.detectForVideo(bmp, ms)); th = performance.now() - a0;
        if (doPose) { const b0 = performance.now(); lastPose = compactPose(ctx.det.pose.detectForVideo(bmp, ms)); tpose = performance.now() - b0; }
        bmp.close();
      }
      const {right, left, pose} = slotsFrom(hc, lastPose);
      const t = (f.ts - firstTs) / 1e6;
      if (TRACE) window.__trace.push({seq: f.seq, t, right, left, pose});
      for (const ev of await rec.process(right, left, pose, t)) announce(ev[0], ev[1], ev[2], ctx, ev[3], t);
      procCount++; window.__app.processed = procCount; window.__app.state = rec.state;
      emaH = ema(emaH, th); if (doPose) emaP = ema(emaP, tpose);
      emaMs = ema(emaMs, performance.now() - tp);
      Object.assign(window.__app, {msHands: emaH, msPose: emaP, msFrame: emaMs});
    }
    clearInterval(stats); await pump;
  } catch (e) {
    window.__app.error = String(e && e.stack || e); setStatus('error: ' + (e && e.message || e)); console.error(e);
  } finally {
    running = false; $('start').disabled = false; $('stop').disabled = true;
  }
}

function stop() { running = false; if (ctrl) ctrl.abort(); setStatus('stopped'); }

$('start').addEventListener('click', start);
$('stop').addEventListener('click', stop);
if (params.get('autostart') === '1') start();
