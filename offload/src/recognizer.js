// JavaScript port of ref_recognizer.py (the live app's features + motion router from 05_Fusion_Live_Test_v7.ipynb).
// Pure logic: no DOM, no MediaPipe, no model runtime. The two classifiers are injected. Compared against the Python reference by
// tests/parity_router.mjs on identical landmark traces.
//
// Frame input: right, left = 63 numbers each (21 x [x,y,z]; all zeros when that hand is not detected), pose = 24 numbers
// (6 x [x,y,z,visibility] for pose landmarks 11..16; zeros when no pose), t = seconds.
// 'right' means what the LEGACY mp.solutions.Hands calls "Right". MediaPipe Tasks reports the OPPOSITE label for the same hand:
// put the Tasks 'Left' hand in `right` and the Tasks 'Right' hand in `left`.

export const C = {
  MOTION_WINDOW: 8, MOTION_THRESHOLD: 0.010, STATIC_CONFIRM_FRAMES: 6, DYNAMIC_MIN_FRAMES: 5, DYNAMIC_MIN_DURATION_SEC: 0.35,
  STOP_CONFIRM_FRAMES: 6, DYNAMIC_MAX_BUFFER: 150, POST_DYNAMIC_SETTLE_SEC: 0.3, STATIC_CONF_FLOOR: 0.5, DYNAMIC_CONF_FLOOR: 0.4,
  HAND_PRESENCE_MIN_FRACTION: 0.5, STRAIGHTNESS_MAX: 1.6, DYNAMIC_MAX_LEN: 122,
};

const f32 = Math.fround;
const anyNonZero = (a) => { for (let i = 0; i < a.length; i++) if (a[i] !== 0) return true; return false; };

// ---------- feature functions (Cell 2 / 4) ----------
// numpy float32 arithmetic is emulated with Math.fround where the Python code works on float32 arrays
function normalizeHand(hand63, single) {
  if (!anyNonZero(hand63)) return Array.from(hand63);
  const r = single ? f32 : (x) => x;
  const out = new Array(63), w0 = hand63[0], w1 = hand63[1], w2 = hand63[2];
  for (let i = 0; i < 21; i++) { out[3 * i] = r(hand63[3 * i] - w0); out[3 * i + 1] = r(hand63[3 * i + 1] - w1); out[3 * i + 2] = r(hand63[3 * i + 2] - w2); }
  let palm = r(Math.sqrt(r(r(out[27] * out[27]) + r(out[28] * out[28])) + r(out[29] * out[29])));      // norm of landmark 9 after the wrist shift
  if (palm < 1e-6) palm = 1.0;
  for (let i = 0; i < 63; i++) out[i] = r(out[i] / palm);
  return out;
}

function normalizePose(pose24, single) {
  const r = single ? f32 : (x) => x;
  const c = Array.from(pose24);                                    // 6 x [x,y,z,v]
  const mid = [0, 1, 2].map((k) => r((c[k] + c[4 + k]) / 2));
  let sw = r(Math.sqrt(r(r((c[4] - c[0]) ** 2) + r((c[5] - c[1]) ** 2)) + r((c[6] - c[2]) ** 2)));
  if (sw < 1e-6) sw = 1.0;
  for (let i = 0; i < 6; i++) for (let k = 0; k < 3; k++) c[4 * i + k] = r(r(c[4 * i + k] - mid[k]) / sw);
  return c;
}

// np.interp on one column with clamping at both ends (= linear inside gaps, nearest value at the edges)
function interpColumn(vals, valid) {
  const n = vals.length, out = new Array(n);
  let j = 0;
  for (let x = 0; x < n; x++) {
    if (x <= valid[0]) { out[x] = vals[valid[0]]; continue; }
    if (x >= valid[valid.length - 1]) { out[x] = vals[valid[valid.length - 1]]; continue; }
    while (valid[j + 1] < x) j++;
    if (valid[j] === x) { out[x] = vals[x]; continue; }
    const x0 = valid[j], x1 = valid[j + 1], y0 = vals[x0], y1 = vals[x1];
    out[x] = (y1 - y0) / (x1 - x0) * (x - x0) + y0;
  }
  return out;
}

function interpolateGaps(rows, mask) {                              // rows: [n][D] float32-valued; mask: [n] 0/1
  const n = mask.length; let s = 0; for (const m of mask) s += m;
  if (s === 0 || s === n) return rows.map((r) => r.slice());
  const valid = []; for (let i = 0; i < n; i++) if (mask[i] !== 0) valid.push(i);
  const D = rows[0].length, out = rows.map(() => new Array(D));
  for (let d = 0; d < D; d++) {
    const col = interpColumn(rows.map((r) => r[d]), valid);
    for (let i = 0; i < n; i++) out[i][d] = f32(col[i]);
  }
  return out;
}

export function buildStaticFeature(right, left) {
  const chosen = anyNonZero(right) ? right : (anyNonZero(left) ? left : null);
  if (!chosen) return null;
  return Float32Array.from(normalizeHand(chosen, false));
}

export function buildDynamicFeatureSequence(buf) {                  // buf: [{right,left,pose,rm,lm}] -> Float32Array(122*152)
  const rawR = buf.map((f) => Array.from(f.right, f32)), rawL = buf.map((f) => Array.from(f.left, f32)), rawP = buf.map((f) => Array.from(f.pose, f32));
  const rm = buf.map((f) => f.rm), lm = buf.map((f) => f.lm);
  const rI = interpolateGaps(rawR, rm), lI = interpolateGaps(rawL, lm);
  const L = C.DYNAMIC_MAX_LEN, out = new Float32Array(L * 152), n = Math.min(buf.length, L);
  for (let i = 0; i < n; i++) {
    const row = out.subarray(i * 152, (i + 1) * 152);
    row.set(normalizeHand(rI[i], true), 0);
    row.set(normalizeHand(lI[i], true), 63);
    row.set(normalizePose(rawP[i], true), 126);
    row[150] = rm[i]; row[151] = lm[i];
  }
  return out;
}

// ---------- router helpers (Cell 6) ----------
export function motionReferencePoint(right, left, pose) {
  const pts = [];
  for (const h of [right, left]) {
    if (anyNonZero(h)) { let sx = 0, sy = 0; for (let i = 0; i < 21; i++) { sx += h[3 * i]; sy += h[3 * i + 1]; } pts.push([sx / 21, sy / 21]); }
  }
  if (pts.length) { let sx = 0, sy = 0; for (const p of pts) { sx += p[0]; sy += p[1]; } return [sx / pts.length, sy / pts.length]; }
  return [(pose[16] + pose[20]) / 2, (pose[17] + pose[21]) / 2];
}

export function trajectoryStraightness(buffer) {
  const pts = buffer.map((f) => motionReferencePoint(f.right, f.left, f.pose));
  if (pts.length < 3) return 999.0;
  let path = 0;
  for (let i = 1; i < pts.length; i++) path += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  const end = Math.hypot(pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1]);
  if (end < 1e-6) return 999.0;
  return path / end;
}

export function motionScore(hist) {
  if (hist.length < 2) return 0.0;
  let s = 0;
  for (let i = 1; i < hist.length; i++) s += Math.hypot(hist[i][0] - hist[i - 1][0], hist[i][1] - hist[i - 1][1]);
  return s / (hist.length - 1);
}

// ---------- the state machine of run_live_app() (Cell 7) ----------
export class Recognizer {
  // classifyStatic(Float32Array[63]) and classifyDynamic(Float32Array[122*152]) return (or resolve to) an array of 45 probabilities.
  // staticNames / dynamicNames: {idx: bangla text}; a word counts as NEW when its Bangla TEXT differs from the last confirmed one.
  constructor({classifyStatic, classifyDynamic, staticNames = {}, dynamicNames = {}}) {
    Object.assign(this, {classifyStatic, classifyDynamic, staticNames, dynamicNames});
    this.hist = []; this.buffer = []; this.bufferStart = null; this.pendingStop = 0; this.settleUntil = 0.0;
    this.vote = []; this.currentWord = ''; this.n = 0; this.state = 'STILL'; this.status = '';
  }

  async process(right, left, pose, t) {
    this.n++;
    const events = [];
    const rm = anyNonZero(right) ? 1 : 0, lm = anyNonZero(left) ? 1 : 0;
    this.hist.push(motionReferencePoint(right, left, pose));
    if (this.hist.length > C.MOTION_WINDOW) this.hist.shift();
    const moving = motionScore(this.hist) > C.MOTION_THRESHOLD;
    const inProgress = this.buffer.length > 0;
    const frame = {right: Float64Array.from(right), left: Float64Array.from(left), pose: Float64Array.from(pose), rm, lm};

    if (moving) {
      this.pendingStop = 0;
      if (this.bufferStart === null) this.bufferStart = t;
      if (rm > 0 || lm > 0) { this.buffer.push(frame); if (this.buffer.length > C.DYNAMIC_MAX_BUFFER) this.buffer.shift(); }
      this.vote = []; this.status = ''; this.state = 'MOVING';
    } else if (inProgress) {
      this.pendingStop++;
      if (rm > 0 || lm > 0) this.buffer.push(frame);
      this.vote = [];
      if (this.pendingStop < C.STOP_CONFIRM_FRAMES) {
        this.state = 'FINISHING SIGN';
      } else {
        const duration = this.bufferStart !== null ? t - this.bufferStart : 0.0;
        if (duration < C.DYNAMIC_MIN_DURATION_SEC || this.buffer.length < C.DYNAMIC_MIN_FRAMES) {
          this.status = 'dynamic buffer too short';
        } else {
          let present = 0; for (const f of this.buffer) if (f.rm > 0 || f.lm > 0) present++;
          const handPresence = present / this.buffer.length, straight = trajectoryStraightness(this.buffer);
          if (handPresence < C.HAND_PRESENCE_MIN_FRACTION) this.status = 'discarded: low hand presence';
          else if (straight < C.STRAIGHTNESS_MAX) this.status = 'approach-motion discarded';
          else {
            const probs = await this.classifyDynamic(buildDynamicFeatureSequence(this.buffer));
            let idx = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[idx]) idx = i;
            if (probs[idx] >= C.DYNAMIC_CONF_FLOOR) {
              this.currentWord = this.dynamicNames[idx] ?? '?'; this.status = 'dynamic confirmed';
              events.push(['dynamic', idx, probs[idx], this.n]);
            } else this.status = 'dynamic rejected';
          }
        }
        this.buffer = []; this.bufferStart = null; this.pendingStop = 0; this.settleUntil = t + C.POST_DYNAMIC_SETTLE_SEC;
        this.vote = []; this.state = 'STILL';
      }
    } else if (t < this.settleUntil) {
      this.state = 'SETTLING'; this.vote = [];
    } else {
      this.state = 'STILL';
      const feat = buildStaticFeature(right, left);
      if (feat) {
        const probs = await this.classifyStatic(feat);
        let idx = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[idx]) idx = i;
        if (probs[idx] >= C.STATIC_CONF_FLOOR) {
          this.vote.push(idx); if (this.vote.length > C.STATIC_CONFIRM_FRAMES) this.vote.shift();
          if (this.vote.length === C.STATIC_CONFIRM_FRAMES && new Set(this.vote).size === 1) {
            const word = this.staticNames[idx] ?? '?';
            if (word !== this.currentWord) { this.currentWord = word; events.push(['static', idx, probs[idx], this.n]); }
          }
        }
      }
    }
    return events;
  }
}
