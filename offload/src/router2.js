// JavaScript port of router2.py: the time-based motion router (every limit in seconds or image-widths per second, so it behaves the same at
// 30, 15 or 6 frames/s). Pure logic: no DOM, no MediaPipe, no model runtime; the two classifiers are injected. Compared against the Python
// reference by tests/parity_router2.mjs on identical landmark traces. Parameter names are the Python names (snake_case) so one JSON describes both.
//
// Frame input and events are the same as recognizer.js (right / left = 63 numbers, pose = 24, t = seconds; events [kind, idx, conf, frameNumber]).
// TUNED is the configuration found on the laptop (tests/router_search.py + router_refine.py) and checked on held-out clips (tests/router_final_eval.py).
import {buildStaticFeature, buildDynamicFeatureSequence, motionReferencePoint} from './recognizer.js';

export const DEFAULTS = {
  speed_window: 0.27, v_on: 0.30, v_off: 0.30, t_stop: 0.20, t_gone: 1.0, t_start: 0.0, pre_roll: 0.0, source: 'hands_wrists', scale_ref: 0.0, scale_tau: 1.0,
  min_duration: 0.35, min_frames: 5, presence_min: 0.5, straight_max: 1.6, min_path: 0.0, max_buffer: 5.0, dyn_floor: 0.4, margin_min: 0.0,
  static_cons_max: 0.0, dup_window: 0.0, keep_empty_frames: true, resample: true,
  settle: 0.3, static_floor: 0.5, static_hold: 0.167, static_min_frames: 6,
};
export const TUNED = {
  v_on: 0.30, v_off: 0.10, t_stop: 0.45, t_start: 0.07, pre_roll: 0.4, min_duration: 0.6, presence_min: 0.15, straight_max: 0.0, min_path: 0.0,
  dyn_floor: 0.7, margin_min: 0.15, speed_window: 0.17, source: 'hands_wrists', static_cons_max: 0.7, dup_window: 3.0, scale_ref: 0.30,
};
const LOG_MAX = 200;

const anyNonZero = (a) => { for (let i = 0; i < a.length; i++) if (a[i] !== 0) return true; return false; };
const centroid = (h) => { let sx = 0, sy = 0; for (let i = 0; i < 21; i++) { sx += h[3 * i]; sy += h[3 * i + 1]; } return [sx / 21, sy / 21]; };
const dist = (a, b) => { const dx = a[0] - b[0], dy = a[1] - b[1]; return Math.sqrt(dx * dx + dy * dy); };
const mean = (xs) => { let s = 0; for (const x of xs) s += x; return s / xs.length; };
const argmax = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
const ZEROS63 = new Array(63).fill(0);

// frames: [{right, left, pose, rm, lm, t}] -> frames on a uniform grid with step dt starting at the first frame's time (see router2.resample_frames)
export function resampleFrames(frames, dt = 1 / 30) {
  const n0 = frames.length;
  if (n0 === 1) return [frames[0]];
  const ts = frames.map((f) => f.t), out = [];
  const n = Math.floor((ts[n0 - 1] - ts[0]) / dt + 1e-9) + 1;
  let j = 0;
  for (let k = 0; k < n; k++) {
    const tg = ts[0] + k * dt;
    while (j + 1 < n0 - 1 && ts[j + 1] <= tg + 1e-9) j++;
    const a = frames[j], b = frames[Math.min(j + 1, n0 - 1)];
    const span = ts[Math.min(j + 1, n0 - 1)] - ts[j];
    const w = span <= 0 ? 0.0 : Math.min(Math.max((tg - ts[j]) / span, 0.0), 1.0);
    if (w < 1e-6) { out.push(a); continue; }
    if (w > 1 - 1e-6) { out.push(b); continue; }
    const hand = (slot, mk) => {
      if (a[mk] && b[mk]) return [Array.from(a[slot], (v, i) => (1 - w) * v + w * b[slot][i]), 1.0];
      const near = w < 0.5 ? a : b;
      return near[mk] ? [near[slot], near[mk]] : [ZEROS63, 0.0];
    };
    const [r, rm] = hand('right', 'rm'), [l, lm] = hand('left', 'lm');
    const pose = (anyNonZero(a.pose) && anyNonZero(b.pose)) ? Array.from(a.pose, (v, i) => (1 - w) * v + w * b.pose[i]) : (w < 0.5 ? a.pose : b.pose);
    out.push({right: r, left: l, pose, rm, lm});
  }
  return out;
}

export class Router2 {
  // classifyStatic(Float32Array[63]) and classifyDynamic(Float32Array[122*152]) return (or resolve to) an array of 45 probabilities.
  constructor({classifyStatic, classifyDynamic, staticNames = {}, dynamicNames = {}, params = TUNED}) {
    const bad = Object.keys(params).filter((k) => !(k in DEFAULTS));
    if (bad.length) throw new Error('unknown router parameter(s): ' + bad.sort().join(', '));
    this.p = {...DEFAULTS, ...params};
    Object.assign(this, {classifyStatic, classifyDynamic, staticNames, dynamicNames});
    this.n = 0; this.log = [];
    this.prev = null; this.speeds = []; this.sw = null; this.swT = null;
    this.collecting = false; this.buf = []; this.startT = null; this.stillSince = null; this.lastHandT = null; this.aboveSince = null;
    this.ring = [];
    this.settleUntil = -1e9; this.runIdx = null; this.runStart = null; this.runCount = 0;
    this.currentWord = ''; this.state = 'IDLE'; this.lastDyn = {idx: null, t: -1e9}; this.status = '';
  }

  // ---------- motion ----------
  _sources(right, left, pose) {
    const src = {}, s = this.p.source;
    if (s === 'hands' || s === 'hands_wrists') {
      if (anyNonZero(right)) src.hR = centroid(right);
      if (anyNonZero(left)) src.hL = centroid(left);
    }
    if (s === 'wrists' || s === 'hands_wrists') {
      if (pose[19] >= 0.5) src.wL = [pose[16], pose[17]];
      if (pose[23] >= 0.5) src.wR = [pose[20], pose[21]];
    }
    return src;
  }

  // image-widths per second between this frame and the previous one, or null when no source is available in both frames
  _speed(right, left, pose, t) {
    if (this.p.source === 'orig') {
      const ref = motionReferencePoint(right, left, pose), prev = this.prev;
      this.prev = {t, ref};
      if (!prev || t <= prev.t) return null;
      return dist(ref, prev.ref) / (t - prev.t);
    }
    const src = this._sources(right, left, pose), prev = this.prev;
    this.prev = {t, src};
    if (!prev || t <= prev.t) return null;
    const dt = t - prev.t;
    for (const group of [['hR', 'hL'], ['wL', 'wR']]) {                 // hands first; wrists only when no hand is in both frames
      const d = [];
      for (const k of group) if (k in src && k in prev.src) d.push(dist(src[k], prev.src[k]) / dt);
      if (d.length) return mean(d);
    }
    return null;
  }

  // speed multiplier that makes the limits independent of the signer's apparent size (needs both shoulders; 1.0 until they have been seen)
  _scale(pose, t) {
    const p = this.p;
    if (p.scale_ref <= 0) return 1.0;
    if (pose[3] >= 0.5 && pose[7] >= 0.5) {
      const w = Math.sqrt((pose[0] - pose[4]) ** 2 + (pose[1] - pose[5]) ** 2);
      if (w > 1e-3) {
        if (this.sw === null) this.sw = w;
        else this.sw += (1.0 - Math.exp(-Math.max(t - this.swT, 0.0) / p.scale_tau)) * (w - this.sw);
        this.swT = t;
      }
    }
    if (this.sw === null) return 1.0;
    return Math.min(Math.max(p.scale_ref / this.sw, 0.5), 3.0);
  }

  _smoothed(t, sp) {
    if (sp !== null) this.speeds.push([t, sp]);
    while (this.speeds.length && t - this.speeds[0][0] > this.p.speed_window) this.speeds.shift();
    return this.speeds.length ? mean(this.speeds.map((s) => s[1])) : null;
  }

  // ---------- main ----------
  async process(right, left, pose, t) {
    const p = this.p; this.n++;
    const events = [];
    const rm = anyNonZero(right) ? 1 : 0, lm = anyNonZero(left) ? 1 : 0;
    const k = this._scale(pose, t), sp = this._speed(right, left, pose, t);
    const sm = this._smoothed(t, sp === null ? null : sp * k);
    const frame = {right: Float64Array.from(right), left: Float64Array.from(left), pose: Float64Array.from(pose), rm, lm, t};
    if (rm || lm) this.lastHandT = t;

    if (this.collecting) {
      this.buf.push(frame);
      if (sm !== null && sm < p.v_off) { if (this.stillSince === null) this.stillSince = t; }
      else if (sm !== null) this.stillSince = null;
      const gone = this.lastHandT !== null && t - this.lastHandT >= p.t_gone;
      if ((this.stillSince !== null && t - this.stillSince >= p.t_stop) || gone || t - this.startT > p.max_buffer) {
        for (const e of await this._resolve(t)) events.push(e);
        this.collecting = false; this.settleUntil = t + p.settle; this.runIdx = null; this.runCount = 0;
        this.ring = []; this.state = 'SETTLING';
      } else this.state = 'SIGNING';
      return events;
    }

    // idle: keep a short ring of recent frames for the pre-roll
    this.ring.push(frame);
    while (this.ring.length && t - this.ring[0].t > Math.max(p.pre_roll, 1e-9)) this.ring.shift();
    if (sm !== null && sm > p.v_on) { if (this.aboveSince === null) this.aboveSince = t; } else this.aboveSince = null;
    if (this.aboveSince !== null && t - this.aboveSince >= p.t_start) {
      this.collecting = true; this.stillSince = null; this.aboveSince = null;
      this.buf = this.ring.filter((f) => t - f.t <= p.pre_roll + 1e-9);
      if (!this.buf.length || this.buf[this.buf.length - 1] !== frame) this.buf.push(frame);
      this.startT = this.buf[0].t; this.runIdx = null; this.runCount = 0; this.state = 'SIGNING';
      return events;
    }
    if (t < this.settleUntil) { this.state = 'SETTLING'; this.runIdx = null; this.runCount = 0; return events; }
    this.state = 'IDLE';
    const feat = buildStaticFeature(right, left);
    if (!feat) { this.runIdx = null; this.runCount = 0; return events; }
    const probs = await this.classifyStatic(feat), idx = argmax(probs);
    if (probs[idx] >= p.static_floor) {
      if (idx === this.runIdx) this.runCount++;
      else { this.runIdx = idx; this.runStart = t; this.runCount = 1; }
      if (this.runCount >= p.static_min_frames && t - this.runStart >= p.static_hold) {
        const word = this.staticNames[idx] ?? '?';
        if (word !== this.currentWord) { this.currentWord = word; events.push(['static', idx, probs[idx], this.n]); }
      }
    }
    return events;
  }

  // ---------- a finished buffer ----------
  async _resolve(t) {
    const p = this.p, buf = this.buf, events = [];
    const entry = {frame_end: this.n, t_start: buf[0].t, t_end: t, n: buf.length, outcome: null, idx: null, conf: null};
    this.log.push(entry); if (this.log.length > LOG_MAX) this.log.shift();
    const hands = buf.filter((f) => f.rm || f.lm);
    const duration = buf[buf.length - 1].t - buf[0].t;
    const presence = hands.length / Math.max(buf.length, 1);
    const pts = hands.map((f) => { const cs = [f.right, f.left].filter(anyNonZero).map(centroid); return [mean(cs.map((c) => c[0])), mean(cs.map((c) => c[1]))]; });
    let path = 0; for (let i = 1; i < pts.length; i++) path += dist(pts[i], pts[i - 1]);
    const end = pts.length > 1 ? dist(pts[pts.length - 1], pts[0]) : 0.0;
    const straight = (pts.length < 3 || end < 1e-6) ? 999.0 : path / end;
    Object.assign(entry, {presence, straightness: straight, path, duration});
    if (duration < p.min_duration || buf.length < p.min_frames) { entry.outcome = this.status = 'too_short'; return events; }
    if (presence < p.presence_min) { entry.outcome = this.status = 'low_presence'; return events; }
    if (path < p.min_path) { entry.outcome = this.status = 'too_still'; return events; }
    if (straight < p.straight_max) { entry.outcome = this.status = 'approach'; return events; }
    if (p.static_cons_max > 0) {                                        // a hand moving into ONE static pose is not a dynamic sign
      const tops = [], confs = [];
      for (const f of hands) { const pr = await this.classifyStatic(buildStaticFeature(f.right, f.left)); const k = argmax(pr); tops.push(k); confs.push(pr[k]); }
      const count = new Map(); for (const k of tops) count.set(k, (count.get(k) || 0) + 1);
      let modal = null; for (const [k, c] of count) if (modal === null || c > count.get(modal) || (c === count.get(modal) && k < modal)) modal = k;
      const cons = tops.length ? count.get(modal) / tops.length * mean(confs.filter((_, i) => tops[i] === modal)) : 0;
      entry.static_cons = cons;
      if (cons >= p.static_cons_max) { entry.outcome = this.status = 'static_pose'; return events; }
    }
    const use = p.keep_empty_frames ? buf : hands;
    const seqIn = p.resample ? resampleFrames(use, 1 / 30) : use;
    const probs = await this.classifyDynamic(buildDynamicFeatureSequence(seqIn));
    const idx = argmax(probs), conf = probs[idx];
    let second = -Infinity; for (let i = 0; i < probs.length; i++) if (i !== idx && probs[i] > second) second = probs[i];
    const margin = conf - second;
    entry.idx = idx; entry.conf = conf;
    if (conf >= p.dyn_floor && margin >= p.margin_min) {
      if (p.dup_window > 0 && this.lastDyn.idx === idx && t - this.lastDyn.t < p.dup_window) {
        entry.outcome = this.status = 'duplicate'; this.lastDyn = {idx, t}; return events;
      }
      this.currentWord = this.dynamicNames[idx] ?? '?'; entry.outcome = this.status = 'announced'; this.lastDyn = {idx, t};
      events.push(['dynamic', idx, conf, this.n]);
    } else entry.outcome = this.status = 'rejected';
    return events;
  }
}
