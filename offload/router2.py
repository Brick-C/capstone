"""Time-based motion router ("router2"): the same job as the notebook's router (ref_recognizer.Recognizer), with every limit expressed in seconds or in
image-widths per second, so it behaves the same at 30, 15 or 6 frames/s.

Differences from the notebook router (each one is a parameter, so it can be switched off and measured on its own):
  * speed (image-widths/second) instead of displacement per frame; windows and dwell times in seconds
  * start/stop hysteresis (v_on > v_off) and a stop dwell (t_stop) instead of "6 still frames"
  * motion measured per SOURCE: a hand centroid is only compared with the same hand's centroid in the previous frame (the notebook compares a hand
    centroid with a wrist midpoint whenever the hand flickers in or out, which creates a false jump); pose wrists are the fallback source
  * pre-roll: frames shortly before the trigger are kept, so the start of a sign is not cut
  * keep_empty_frames: frames where no hand was detected stay in the buffer (the notebook drops them, which squeezes the sequence in time and
    leaves almost no masked gaps; the model was trained on complete clips with masked, interpolated gaps)
  * resample: the buffer is resampled to the 30 fps grid the model was trained on before the features are built
Hand slots, frame input and events are as in ref_recognizer.py. Pure numpy; no models inside (classifiers are injected)."""
from collections import deque
import numpy as np
import ref_recognizer as R

DEFAULTS = dict(
    # ---- motion ----
    speed_window=0.27,      # s   (notebook: 8 frames at 30 fps)
    v_on=0.30,              # image widths / s that starts a sign   (notebook: 0.010 per frame at 30 fps)
    v_off=0.30,             # image widths / s below which the hands count as still (== v_on: no hysteresis, as in the notebook)
    t_stop=0.20,            # s of stillness that ends a sign       (notebook: 6 frames)
    t_gone=1.0,             # s without any hand that ends a sign
    t_start=0.0,            # s the speed must stay above v_on before a sign starts
    pre_roll=0.0,           # s of earlier frames added to the start of a sign
    source='hands_wrists',  # 'orig' (notebook's reference point), 'hands', 'wrists', 'hands_wrists'
    scale_ref=0.0,          # shoulder width (picture widths) the speeds are calibrated for: speeds are multiplied by scale_ref / (measured shoulder width), so the
                            #   limits do not depend on how big the signer looks (camera lens, distance). 0 = off (speeds in picture widths per second)
    scale_tau=1.0,          # s, smoothing time of the measured shoulder width
    # ---- accepting a buffer as a sign ----
    min_duration=0.35, min_frames=5, presence_min=0.5, straight_max=1.6, min_path=0.0, max_buffer=5.0,
    dyn_floor=0.4, margin_min=0.0,
    static_cons_max=0.0,    # reject a buffer whose hand frames are read as ONE static sign (share x mean confidence >= this): a hand moving into a static pose. 0 = off
    dup_window=0.0,         # s during which the same dynamic word is not announced again (0 = off)
    keep_empty_frames=True, resample=True,
    # ---- static signs ----
    settle=0.3, static_floor=0.5, static_hold=0.167, static_min_frames=6,
)

# The configuration found by random search + coordinate refinement on the val + train clips and the synthetic idle / approach streams
# (tests/router_search.py, tests/router_refine.py); the test clips were not used. scale_ref was added afterwards and chosen on the val + train
# clips only (tests/ and Router_Retune.md). Held-out result: tests/router_final_eval.py.
TUNED = dict(v_on=0.30, v_off=0.10, t_stop=0.45, t_start=0.07, pre_roll=0.4, min_duration=0.6, presence_min=0.15, straight_max=0.0, min_path=0.0,
             dyn_floor=0.7, margin_min=0.15, speed_window=0.17, source='hands_wrists', static_cons_max=0.7, dup_window=3.0, scale_ref=0.30)

W_L, W_R = slice(16, 18), slice(20, 22)       # pose24: left / right wrist x,y   (visibility at 19 / 23)


def _centroid(h):
    return h.reshape(21, 3)[:, :2].mean(axis=0)


def resample_frames(frames, dt=1.0 / 30.0):
    """frames: [(right, left, pose, rm, lm, t)] -> same tuples (without t) on a uniform grid with step dt starting at the first frame's time.
    Hands: both neighbours detected -> linear blend; otherwise the nearest frame decides (detected -> its landmarks, missing -> mask 0).
    Pose: linear blend when both neighbours have one, else nearest. A frame that falls exactly on the grid is copied unchanged."""
    ts = np.array([f[5] for f in frames]); out = []
    if len(frames) == 1:
        return [frames[0][:5]]
    n = int(np.floor((ts[-1] - ts[0]) / dt + 1e-9)) + 1
    j = 0
    for k in range(n):
        tg = ts[0] + k * dt
        while j + 1 < len(ts) - 1 and ts[j + 1] <= tg + 1e-9:
            j += 1
        a, b = frames[j], frames[min(j + 1, len(frames) - 1)]
        span = ts[min(j + 1, len(ts) - 1)] - ts[j]
        w = 0.0 if span <= 0 else float(np.clip((tg - ts[j]) / span, 0.0, 1.0))
        if w < 1e-6:
            out.append(a[:5]); continue
        if w > 1 - 1e-6:
            out.append(b[:5]); continue
        res = []
        for slot, mi in ((0, 3), (1, 4)):
            if a[mi] and b[mi]:
                res.append(((1 - w) * a[slot] + w * b[slot], 1.0))
            else:
                near = a if w < 0.5 else b
                res.append((near[slot], near[mi]) if near[mi] else (np.zeros(63), 0.0))
        pa, pb = a[2], b[2]
        pose = (1 - w) * pa + w * pb if (np.any(pa) and np.any(pb)) else (pa if w < 0.5 else pb)
        out.append((res[0][0], res[1][0], pose, res[0][1], res[1][1]))
    return out


class Router2:
    def __init__(self, classify_static, classify_dynamic, static_names=None, dynamic_names=None, **params):
        self.p = {**DEFAULTS, **params}
        bad = set(params) - set(DEFAULTS)
        if bad:
            raise ValueError(f'unknown router parameter(s): {sorted(bad)}')
        self.classify_static, self.classify_dynamic = classify_static, classify_dynamic
        self.static_names, self.dynamic_names = static_names or {}, dynamic_names or {}
        self.n = 0; self.log = []
        self.prev = None; self.speeds = deque()                   # (t, speed) samples
        self.sw = None; self.sw_t = None                          # smoothed shoulder width and the time of its last update
        self.collecting = False; self.buf = []; self.start_t = None; self.still_since = None; self.last_hand_t = None; self.above_since = None
        self.ring = deque()                                       # recent frames while idle (for the pre-roll)
        self.settle_until = -1e9; self.run_idx = None; self.run_start = None; self.run_count = 0
        self.current_word = ''; self.state = 'IDLE'; self.last_dyn = (None, -1e9)

    # ---------- motion ----------
    def _sources(self, right, left, pose):
        p = self.p; src = {}
        if p['source'] in ('hands', 'hands_wrists'):
            if np.any(right): src['hR'] = _centroid(right)
            if np.any(left): src['hL'] = _centroid(left)
        if p['source'] in ('wrists', 'hands_wrists'):
            if pose[19] >= 0.5: src['wL'] = pose[W_L]
            if pose[23] >= 0.5: src['wR'] = pose[W_R]
        return src

    def _speed(self, right, left, pose, t):
        """image-widths per second between this frame and the previous one, or None when no source is available in both frames"""
        if self.p['source'] == 'orig':
            ref = R.motion_reference_point(np.asarray(right), np.asarray(left), np.asarray(pose))
            prev, self.prev = self.prev, (t, ref)
            if prev is None or t <= prev[0]:
                return None
            return float(np.linalg.norm(ref - prev[1]) / (t - prev[0]))
        src = self._sources(right, left, pose)
        prev, self.prev = self.prev, (t, src)
        if prev is None or t <= prev[0]:
            return None
        dt = t - prev[0]
        for group in (('hR', 'hL'), ('wL', 'wR')):                # hands first; wrists only when no hand is in both frames
            d = [np.linalg.norm(src[k] - prev[1][k]) / dt for k in group if k in src and k in prev[1]]
            if d:
                return float(np.mean(d))
        return None

    def _scale(self, pose, t):
        """speed multiplier that makes the limits independent of the signer's apparent size (needs both shoulders; 1.0 until they have been seen)"""
        p = self.p
        if p['scale_ref'] <= 0:
            return 1.0
        if pose[3] >= 0.5 and pose[7] >= 0.5:
            w = float(np.sqrt((pose[0] - pose[4]) ** 2 + (pose[1] - pose[5]) ** 2))
            if w > 1e-3:
                if self.sw is None:
                    self.sw = w
                else:
                    self.sw += (1.0 - np.exp(-max(t - self.sw_t, 0.0) / p['scale_tau'])) * (w - self.sw)
                self.sw_t = t
        if self.sw is None:
            return 1.0
        return float(min(max(p['scale_ref'] / self.sw, 0.5), 3.0))

    def _smoothed(self, t, sp):
        if sp is not None:
            self.speeds.append((t, sp))
        while self.speeds and t - self.speeds[0][0] > self.p['speed_window']:
            self.speeds.popleft()
        return float(np.mean([s for _, s in self.speeds])) if self.speeds else None

    # ---------- main ----------
    def process(self, right, left, pose, t):
        p = self.p; self.n += 1; events = []
        right, left, pose = np.asarray(right, np.float64), np.asarray(left, np.float64), np.asarray(pose, np.float64)
        rm, lm = 1.0 if np.any(right) else 0.0, 1.0 if np.any(left) else 0.0
        k = self._scale(pose, t); sp = self._speed(right, left, pose, t)
        sm = self._smoothed(t, None if sp is None else sp * k)
        frame = (right, left, pose, rm, lm, t)
        if rm or lm:
            self.last_hand_t = t

        if self.collecting:
            self.buf.append(frame)
            still = sm is not None and sm < p['v_off']
            if still:
                self.still_since = t if self.still_since is None else self.still_since
            elif sm is not None:
                self.still_since = None
            gone = self.last_hand_t is not None and t - self.last_hand_t >= p['t_gone']
            if (self.still_since is not None and t - self.still_since >= p['t_stop']) or gone or t - self.start_t > p['max_buffer']:
                events += self._resolve(t)
                self.collecting = False; self.settle_until = t + p['settle']; self.run_idx = None; self.run_count = 0
                self.ring.clear(); self.state = 'SETTLING'
            else:
                self.state = 'SIGNING'
            return events

        # idle: keep a short ring of recent frames for the pre-roll
        self.ring.append(frame)
        while self.ring and t - self.ring[0][5] > max(p['pre_roll'], 1e-9):
            self.ring.popleft()
        if sm is not None and sm > p['v_on']:
            self.above_since = t if self.above_since is None else self.above_since
        else:
            self.above_since = None
        if self.above_since is not None and t - self.above_since >= p['t_start']:
            self.collecting = True; self.still_since = None; self.above_since = None
            self.buf = [f for f in self.ring if t - f[5] <= p['pre_roll'] + 1e-9] + ([] if self.ring and self.ring[-1] is frame else [frame])
            if not self.buf or self.buf[-1] is not frame:
                self.buf.append(frame)
            self.start_t = self.buf[0][5]; self.run_idx = None; self.run_count = 0; self.state = 'SIGNING'
            return events
        if t < self.settle_until:
            self.state = 'SETTLING'; self.run_idx = None; self.run_count = 0
            return events
        self.state = 'IDLE'
        feat = R.build_static_feature(right, left)
        if feat is None:
            self.run_idx = None; self.run_count = 0
            return events
        probs = self.classify_static(feat[np.newaxis, ...]); idx = int(np.argmax(probs))
        if probs[idx] >= p['static_floor']:
            if idx == self.run_idx:
                self.run_count += 1
            else:
                self.run_idx, self.run_start, self.run_count = idx, t, 1
            if self.run_count >= p['static_min_frames'] and t - self.run_start >= p['static_hold']:
                word = self.static_names.get(idx, '?')
                if word != self.current_word:
                    self.current_word = word; events.append(('static', idx, float(probs[idx]), self.n))
        return events

    # ---------- a finished buffer ----------
    def _resolve(self, t):
        p = self.p; buf = self.buf; events = []
        entry = {'frame_end': self.n, 't_start': buf[0][5], 't_end': t, 'n': len(buf), 'outcome': None, 'idx': None, 'conf': None}
        self.log.append(entry)
        hands = [f for f in buf if f[3] or f[4]]
        duration = buf[-1][5] - buf[0][5]
        presence = len(hands) / max(len(buf), 1)
        pts = [np.mean([_centroid(h) for h in (f[0], f[1]) if np.any(h)], axis=0) for f in hands]
        path = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))) if len(pts) > 1 else 0.0
        end = float(np.linalg.norm(pts[-1] - pts[0])) if len(pts) > 1 else 0.0
        straight = 999.0 if (len(pts) < 3 or end < 1e-6) else path / end
        entry.update(presence=float(presence), straightness=float(straight), path=path, duration=duration)
        if duration < p['min_duration'] or len(buf) < p['min_frames']:
            entry['outcome'] = 'too_short'; return events
        if presence < p['presence_min']:
            entry['outcome'] = 'low_presence'; return events
        if path < p['min_path']:
            entry['outcome'] = 'too_still'; return events
        if straight < p['straight_max']:
            entry['outcome'] = 'approach'; return events
        if p['static_cons_max'] > 0:
            tops, confs = [], []
            for f in hands:
                pr = self.classify_static(R.build_static_feature(f[0], f[1])[np.newaxis, ...]); tops.append(int(np.argmax(pr))); confs.append(float(pr.max()))
            modal = min(set(tops), key=lambda k: (-tops.count(k), k))      # most frequent; a tie goes to the lower index (a tie caps the share at 0.5, below any usable limit)
            cons = tops.count(modal) / len(tops) * float(np.mean([c for t_, c in zip(tops, confs) if t_ == modal]))
            entry['static_cons'] = cons
            if cons >= p['static_cons_max']:
                entry['outcome'] = 'static_pose'; return events
        use = buf if p['keep_empty_frames'] else hands
        seq_in = resample_frames(use, 1.0 / 30.0) if p['resample'] else [f[:5] for f in use]
        probs = self.classify_dynamic(R.build_dynamic_feature_sequence(seq_in))
        order = np.argsort(probs)[::-1]; idx = int(order[0]); conf = float(probs[idx]); margin = conf - float(probs[order[1]])
        entry['idx'], entry['conf'] = idx, conf
        if conf >= p['dyn_floor'] and margin >= p['margin_min']:
            if p['dup_window'] > 0 and self.last_dyn[0] == idx and t - self.last_dyn[1] < p['dup_window']:
                entry['outcome'] = 'duplicate'; self.last_dyn = (idx, t); return events
            self.current_word = self.dynamic_names.get(idx, '?'); entry['outcome'] = 'announced'; self.last_dyn = (idx, t)
            events.append(('dynamic', idx, conf, self.n))
        else:
            entry['outcome'] = 'rejected'
        return events
