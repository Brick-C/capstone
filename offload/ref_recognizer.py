"""Reference recognizer: the live app's feature code and motion router from 05_Fusion_Live_Test_v7.ipynb (Cells 2, 4 and 6-7),
written as a pure class that takes ONE frame of landmarks at a time plus that frame's time in seconds. No camera, no MediaPipe, no model
files here: the two classifiers are passed in. It exists to (a) define exactly what the phone/browser client must compute and
(b) be compared line by line with the JavaScript port (tests/parity_router.*).

Frame input:  right, left = 63 floats each (21 x [x,y,z], zeros when that hand is not detected), pose = 24 floats
              (6 x [x,y,z,visibility] for landmarks 11..16, zeros when no pose), t = seconds.
Hand slots:   'right' = what the LEGACY mp.solutions.Hands reports as "Right". The newer MediaPipe Tasks API reports the OPPOSITE
              label for the same hand, so a Tasks-based client must put Tasks 'Left' into the right slot (measured: 970 of 978 hands).
Events:       ('static',  idx, confidence, frame_number) / ('dynamic', idx, confidence, frame_number) when a word is confirmed.
"""
from collections import deque
import numpy as np

# --- tunable routing constants, copied from the notebook (Cell 6) ---
MOTION_WINDOW = 8
MOTION_THRESHOLD = 0.010
STATIC_CONFIRM_FRAMES = 6
DYNAMIC_MIN_FRAMES = 5
DYNAMIC_MIN_DURATION_SEC = 0.35
STOP_CONFIRM_FRAMES = 6
DYNAMIC_MAX_BUFFER = 150
POST_DYNAMIC_SETTLE_SEC = 0.3
STATIC_CONF_FLOOR = 0.5
DYNAMIC_CONF_FLOOR = 0.4
HAND_PRESENCE_MIN_FRACTION = 0.5
STRAIGHTNESS_MAX = 1.6
DYNAMIC_MAX_LEN = 122


# --- feature functions, verbatim from the notebook (Cell 2 / 4); interpolate_gaps uses numpy instead of pandas (bit-identical) ---
def normalize_hand(hand_63):
    if not np.any(hand_63):
        return hand_63
    coords = hand_63.reshape(21, 3).copy()
    wrist = coords[0].copy()
    coords = coords - wrist
    palm_size = np.linalg.norm(coords[9])
    if palm_size < 1e-6:
        palm_size = 1.0
    coords = coords / palm_size
    return coords.flatten()


def normalize_pose(pose_24):
    coords = pose_24.reshape(6, 4).copy()
    left_shoulder, right_shoulder = coords[0, :3], coords[1, :3]
    mid = (left_shoulder + right_shoulder) / 2
    shoulder_width = np.linalg.norm(right_shoulder - left_shoulder)
    if shoulder_width < 1e-6:
        shoulder_width = 1.0
    coords[:, :3] = (coords[:, :3] - mid) / shoulder_width
    return coords.flatten()


def interpolate_gaps(landmarks, mask):
    n_frames = len(mask)
    if mask.sum() == 0 or mask.sum() == n_frames:
        return landmarks.copy()
    valid = np.flatnonzero(mask != 0)
    x = np.arange(n_frames)
    out = np.empty(landmarks.shape, dtype=np.float64)
    for j in range(landmarks.shape[1]):
        out[:, j] = np.interp(x, valid, landmarks[valid, j])
    return out.astype(np.float32)


def build_static_feature(right, left):
    chosen = right if np.any(right) else (left if np.any(left) else None)
    if chosen is None:
        return None
    return normalize_hand(chosen).astype(np.float32)


def build_dynamic_feature_sequence(frame_buffer):
    right_raw = np.array([f[0] for f in frame_buffer], dtype=np.float32)
    left_raw = np.array([f[1] for f in frame_buffer], dtype=np.float32)
    pose_raw = np.array([f[2] for f in frame_buffer], dtype=np.float32)
    right_mask = np.array([f[3] for f in frame_buffer], dtype=np.float32)
    left_mask = np.array([f[4] for f in frame_buffer], dtype=np.float32)
    right_interp = interpolate_gaps(right_raw, right_mask)
    left_interp = interpolate_gaps(left_raw, left_mask)
    right_norm = np.array([normalize_hand(f) for f in right_interp], dtype=np.float32)
    left_norm = np.array([normalize_hand(f) for f in left_interp], dtype=np.float32)
    pose_norm = np.array([normalize_pose(f) for f in pose_raw], dtype=np.float32)
    features = np.concatenate([right_norm, left_norm, pose_norm, right_mask.reshape(-1, 1), left_mask.reshape(-1, 1)],
                              axis=1).astype(np.float32)
    out = np.zeros((DYNAMIC_MAX_LEN, 152), dtype=np.float32)
    trimmed = features[:DYNAMIC_MAX_LEN]
    out[:len(trimmed), :] = trimmed
    return out[np.newaxis, ...]


# --- router helpers, verbatim from Cell 6 ---
def motion_reference_point(right_raw, left_raw, pose_raw):
    points = []
    if np.any(right_raw):
        points.append(right_raw.reshape(21, 3)[:, :2].mean(axis=0))
    if np.any(left_raw):
        points.append(left_raw.reshape(21, 3)[:, :2].mean(axis=0))
    if points:
        return np.mean(points, axis=0)
    lwrist = pose_raw[16:18]
    rwrist = pose_raw[20:22]
    return (lwrist + rwrist) / 2


def trajectory_straightness(buffer):
    pts = [motion_reference_point(right, left, pose) for (right, left, pose, rm, lm) in buffer]
    pts = np.array(pts)
    if len(pts) < 3:
        return 999.0
    path_length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    endpoint_dist = np.linalg.norm(pts[-1] - pts[0])
    if endpoint_dist < 1e-6:
        return 999.0
    return path_length / endpoint_dist


def motion_score(position_history):
    if len(position_history) < 2:
        return 0.0
    arr = np.array(position_history)
    deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    return float(np.mean(deltas))


class Recognizer:
    """The state machine of run_live_app() (Cell 7), driven by supplied frame times instead of time.time()."""

    def __init__(self, classify_static, classify_dynamic, static_names=None, dynamic_names=None):
        # *_names: index (int) -> Bangla text. The notebook decides "is this a NEW word?" by comparing the Bangla TEXT of the last
        # confirmed word (current_word), so two different signs with the same text count as the same word.
        self.classify_static, self.classify_dynamic = classify_static, classify_dynamic
        self.static_names, self.dynamic_names = static_names or {}, dynamic_names or {}
        self.position_history = deque(maxlen=MOTION_WINDOW)
        self.dynamic_buffer, self.buffer_start_time, self.pending_stop, self.settle_until = [], None, 0, 0.0
        self.static_vote = deque(maxlen=STATIC_CONFIRM_FRAMES)
        self.current_word = ''            # Bangla text of the last confirmed word (static or dynamic)
        self.n = 0
        self.log = []                     # one dict per resolved dynamic buffer (diagnostics only; does not influence any decision)
        self.state = 'STILL'
        self.status = ''

    def process(self, right, left, pose, t):
        """Returns a list of events for this frame (usually empty)."""
        self.n += 1
        events = []
        right, left, pose = np.asarray(right, dtype=np.float64), np.asarray(left, dtype=np.float64), np.asarray(pose, dtype=np.float64)
        r_mask = 1.0 if np.any(right) else 0.0
        l_mask = 1.0 if np.any(left) else 0.0
        self.position_history.append(motion_reference_point(right, left, pose))
        score = motion_score(self.position_history)
        moving_raw = score > MOTION_THRESHOLD
        buffer_in_progress = len(self.dynamic_buffer) > 0

        if moving_raw:
            self.pending_stop = 0
            if self.buffer_start_time is None:
                self.buffer_start_time = t
            if r_mask > 0 or l_mask > 0:
                self.dynamic_buffer.append((right, left, pose, r_mask, l_mask))
                if len(self.dynamic_buffer) > DYNAMIC_MAX_BUFFER:
                    self.dynamic_buffer.pop(0)
            self.static_vote.clear()
            self.status = ''
            self.state = 'MOVING'
        elif buffer_in_progress:
            self.pending_stop += 1
            if r_mask > 0 or l_mask > 0:
                self.dynamic_buffer.append((right, left, pose, r_mask, l_mask))
            self.static_vote.clear()
            if self.pending_stop < STOP_CONFIRM_FRAMES:
                self.state = 'FINISHING SIGN'
            else:
                duration = t - self.buffer_start_time if self.buffer_start_time is not None else 0.0
                entry = {'frame_end': self.n, 't_start': self.buffer_start_time, 't_end': t, 'n': len(self.dynamic_buffer), 'outcome': None, 'idx': None, 'conf': None}
                self.log.append(entry)
                if duration < DYNAMIC_MIN_DURATION_SEC or len(self.dynamic_buffer) < DYNAMIC_MIN_FRAMES:
                    self.status = 'dynamic buffer too short'; entry['outcome'] = 'too_short'
                else:
                    hand_presence = np.mean([f[3] > 0 or f[4] > 0 for f in self.dynamic_buffer])
                    straightness = trajectory_straightness(self.dynamic_buffer)
                    entry['presence'], entry['straightness'] = float(hand_presence), float(straightness)
                    if hand_presence < HAND_PRESENCE_MIN_FRACTION:
                        self.status = 'discarded: low hand presence'; entry['outcome'] = 'low_presence'
                    elif straightness < STRAIGHTNESS_MAX:
                        self.status = 'approach-motion discarded'; entry['outcome'] = 'approach'
                    else:
                        seq = build_dynamic_feature_sequence(self.dynamic_buffer)
                        probs = self.classify_dynamic(seq)
                        idx = int(np.argmax(probs))
                        if probs[idx] >= DYNAMIC_CONF_FLOOR:
                            self.current_word = self.dynamic_names.get(idx, '?')
                            self.status = 'dynamic confirmed'
                            events.append(('dynamic', idx, float(probs[idx]), self.n))
                            entry['outcome'], entry['idx'], entry['conf'] = 'announced', idx, float(probs[idx])
                        else:
                            self.status = 'dynamic rejected'; entry['outcome'], entry['idx'], entry['conf'] = 'rejected', idx, float(probs[idx])
                self.dynamic_buffer = []
                self.buffer_start_time = None
                self.pending_stop = 0
                self.settle_until = t + POST_DYNAMIC_SETTLE_SEC
                self.static_vote.clear()
                self.state = 'STILL'
        else:
            if t < self.settle_until:
                self.state = 'SETTLING'
                self.static_vote.clear()
            else:
                self.state = 'STILL'
                feat = build_static_feature(right, left)
                if feat is not None:
                    probs = self.classify_static(feat[np.newaxis, ...])
                    idx = int(np.argmax(probs))
                    if probs[idx] >= STATIC_CONF_FLOOR:
                        self.static_vote.append(idx)
                        if len(self.static_vote) == STATIC_CONFIRM_FRAMES and len(set(self.static_vote)) == 1:
                            confirmed = self.static_names.get(idx, '?')
                            if confirmed != self.current_word:
                                self.current_word = confirmed
                                events.append(('static', idx, float(probs[idx]), self.n))
        return events
