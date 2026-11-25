#!/usr/bin/env python3
"""Live STATIC-sign demo for the Pi: camera -> Hands -> static MLP (int8) -> top-3 labels, printed every frame.
Hands only (no Pose, no pandas, dynamic model NOT loaded) so it uses the least memory. At ~2 frames/s this is
fine for static signs, because one frame is enough for the static model.

  python live_static_demo.py --af auto-once --rotate180            # live camera, Ctrl+C to stop
  python live_static_demo.py --image some.jpg                       # one image instead of the camera (laptop test)
  python live_static_demo.py --image-dir datasets/static_raw2 --per-class 3   # accuracy smoke test on files

Feature code (extract_hands_lr / normalize_hand / build_static_feature) and quantize/dequantize are copied VERBATIM from
05_Fusion_Live_Test_v7.ipynb Cell 1 / Cell 2 / Cell 4. Frame preparation is the live app's: flip -> resize to width 480 -> BGR2RGB
(--no-flip skips the mirror flip, to test whether the unflipped frame matches training better)."""
import argparse, json, sys, time, types
from collections import deque
from pathlib import Path


def patch_xnnpack_threads(n):
    """MediaPipe's python solutions leave the XNNPACK thread count unset (= 1 thread). Set it on every CPU InferenceCalculator.
    Models, pre/post-processing and thresholds are untouched; on the Pi the landmarks were bit-identical (max diff 0.0) and
    3 threads was ~2.1x faster than the default (see bench_threads.py)."""
    from mediapipe.python import solution_base as sb
    from mediapipe.calculators.tensor import inference_calculator_pb2 as ic
    orig = sb.SolutionBase._modify_calculator_options

    def wrapped(self, cfg, params):
        orig(self, cfg, params)
        for node in cfg.node:
            if node.calculator in ('InferenceCalculatorCpu', 'InferenceCalculator'):
                node.options.Extensions[ic.InferenceCalculatorOptions.ext].delegate.xnnpack.num_threads = n
    sb.SolutionBase._modify_calculator_options = wrapped


class OledScreen:
    """128x64 SSD1306 OLED on I2C (4 pins: GND, VCC 3.3 V, SDA = GPIO2 / pin 3, SCL = GPIO3 / pin 5).
    Big line = the last CONFIRMED word; small line + bar = the current best guess and its confidence.
    Only redraws when something changed (an I2C redraw costs ~0.1 s at the default 100 kHz bus speed).
    Install: pip install luma.oled   (pure-python wheels). device= lets tests inject a fake display."""
    FONTS = ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'arialbd.ttf')

    def __init__(self, addr=0x3C, rotate=0, device=None):
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw, self.ImageFont = Image, ImageDraw, ImageFont
        if device is None:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306
            device = ssd1306(i2c(port=1, address=addr), width=128, height=64, rotate=rotate)
        self.dev, self._last, self._fonts = device, None, {}
        self.bangla_path = None

    def enable_bangla(self, font_path):
        """Bangla needs Pillow's complex-text shaping (raqm); without it conjunct letters fall apart. Returns (ok, reason)."""
        from PIL import features
        if not features.check('raqm'):
            return False, 'this Pillow has no raqm text shaping, Bangla would render wrongly'
        try:
            self.ImageFont.truetype(str(font_path), 20, layout_engine=self.ImageFont.Layout.RAQM)
        except OSError as e:
            return False, f'font not usable: {e}'
        self.bangla_path = str(font_path)
        return True, ''

    def _bfont(self, size):
        key = ('bn', size)
        if key not in self._fonts:
            self._fonts[key] = self.ImageFont.truetype(self.bangla_path, size, layout_engine=self.ImageFont.Layout.RAQM)
        return self._fonts[key]

    def _font(self, size):
        if size not in self._fonts:
            for path in self.FONTS:
                try:
                    self._fonts[size] = self.ImageFont.truetype(path, size); break
                except OSError:
                    continue
            else:
                try:
                    self._fonts[size] = self.ImageFont.load_default(size=size)      # scalable fallback (Pillow >= 10.1)
                except TypeError:
                    self._fonts[size] = self.ImageFont.load_default()
        return self._fonts[size]

    def _fit(self, draw, text, max_w, sizes, factory=None):
        factory = factory or self._font
        for size in sizes:
            f = factory(size)
            if draw.textlength(text, font=f) <= max_w:
                return f
        return factory(sizes[-1])

    def show(self, big, small='', conf=0.0, bangla=None):
        """big = romanized text; bangla = the same word in Bangla (used instead of big when Bangla is enabled)."""
        use_bn = bool(bangla and self.bangla_path)
        key = (bangla if use_bn else big, small, int(round(conf * 20)))
        if key == self._last:
            return
        self._last = key
        img = self.Image.new('1', (128, 64), 0)
        d = self.ImageDraw.Draw(img)
        if use_bn:
            fb = self._fit(d, bangla, 124, (30, 26, 22, 20, 18, 16, 14), self._bfont)
            x0, y0, x1, y1 = d.textbbox((0, 0), bangla, font=fb)
            d.text(((128 - (x1 - x0)) / 2 - x0, max(0, (41 - (y1 - y0)) // 2 - y0)), bangla, font=fb, fill=1)
        else:
            fb = self._fit(d, big, 124, (28, 24, 20, 17, 14, 12, 10))
            w = d.textlength(big, font=fb)
            d.text(((128 - w) / 2, 2), big, font=fb, fill=1)
        if small:
            fs = self._fit(d, small, 124, (13, 11, 9))
            d.text((2, 43), small, font=fs, fill=1)
        if conf > 0:
            d.rectangle((1, 59, 126, 62), outline=1)
            d.rectangle((1, 59, 1 + int(125 * min(conf, 1.0)), 62), fill=1)
        self.dev.display(img)


class Speaker:
    """Plays the pre-recorded word clips (audio/NNN.wav, NNN = the static class index = union index) through aplay, without
    blocking the camera loop. A new word is skipped while the previous clip is still playing. volume scales the samples
    (1.0 = unchanged); start low with a tiny speaker. Needs an amplifier: the Pi Zero 2 W has no audio output of its own."""

    def __init__(self, audio_dir='audio', device='default', volume=0.5):
        self.dir, self.device, self.volume = Path(audio_dir), device, volume
        self.proc, self.tmp, self.warned = None, None, False

    def _scaled(self, path):
        import os, tempfile, wave
        import numpy as np
        with wave.open(str(path)) as w:
            params, raw = w.getparams(), w.readframes(w.getnframes())
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) * self.volume
        fd, name = tempfile.mkstemp(suffix='.wav')
        os.close(fd)
        with wave.open(name, 'wb') as o:
            o.setparams(params)
            o.writeframes(np.clip(np.round(x), -32768, 32767).astype(np.int16).tobytes())
        return name

    def say(self, idx):
        import os, subprocess
        if self.proc is not None and self.proc.poll() is None:
            return False                                              # still talking: skip, never overlap
        if self.tmp:
            try:
                os.remove(self.tmp)
            except OSError:
                pass
            self.tmp = None
        path = self.dir / f'{int(idx):03d}.wav'
        try:
            if not path.exists():
                raise FileNotFoundError(path)
            play = path
            if self.volume != 1.0:
                self.tmp = play = self._scaled(path)
            self.proc = subprocess.Popen(['aplay', '-q', '-D', self.device, str(play)],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:                                        # audio must never take the recogniser down
            if not self.warned:
                print(f'audio not playing ({type(e).__name__}: {e})')
                self.warned = True
            return False


def sysmem():
    """Process and system memory in MiB from /proc (Linux). Empty dict elsewhere (e.g. on a Windows laptop)."""
    out = {}
    try:
        for line in open('/proc/self/status'):
            if line.startswith(('VmRSS', 'VmHWM')):
                out[line.split(':')[0]] = int(line.split()[1]) / 1024
        for line in open('/proc/meminfo'):
            if line.startswith(('MemAvailable', 'SwapTotal', 'SwapFree')):
                out[line.split(':')[0]] = int(line.split()[1]) / 1024
    except OSError:
        pass
    return out


def vcgencmd(*args):
    import subprocess
    try:
        return subprocess.check_output(['vcgencmd', *args], text=True, timeout=5).strip()
    except Exception:
        return None


class MemWatch:
    """Tracks peak process memory and the LOWEST system-wide available memory seen so far (polled every frame, printed every
    `every` seconds), so a long run shows how much margin is really left. every=0 keeps the numbers but prints nothing."""

    def __init__(self, every=10.0, clock=time.perf_counter):
        self.every, self.clock = every, clock
        self.t0 = self.t_last = clock()
        self.min_avail, self.peak = float('inf'), 0.0
        self.last = {}

    def poll(self):
        m = sysmem()
        self.last = m
        if 'MemAvailable' in m:
            self.min_avail = min(self.min_avail, m['MemAvailable'])
        self.peak = max(self.peak, m.get('VmHWM', 0.0))
        if self.every and self.clock() - self.t_last >= self.every:
            self.t_last = self.clock()
            print(self.line(), flush=True)

    def line(self):
        m = self.last
        if not m:
            return 'mem: not available on this system'
        swap_used = m.get('SwapTotal', 0) - m.get('SwapFree', 0)
        return (f"mem  t={self.clock() - self.t0:6.0f}s  rss {m.get('VmRSS', float('nan')):5.0f}  peak {self.peak:5.0f}  "
                f"available {m.get('MemAvailable', float('nan')):5.0f}  lowest {self.min_avail:5.0f}  swap used {swap_used:4.0f} MiB  "
                f"{vcgencmd('measure_temp') or ''} {vcgencmd('get_throttled') or ''}")

    def summary(self):
        if not self.last:
            return 'memory: not available on this system'
        return (f"memory: peak process {self.peak:.0f} MiB, lowest system-available {self.min_avail:.0f} MiB, "
                f"{vcgencmd('measure_temp') or 'temp n/a'}, {vcgencmd('get_throttled') or 'throttle n/a'}")


def run_drill(words, repeats, seconds, skip, countdown, get_frame, classify_fn, top3_fn, idx_to_label, idx_to_bangla,
              floor=0.5, confirm=3, log=print, clock=time.perf_counter, sleep=time.sleep, watch=None, show=None):
    """Scored drill: for each word (repeated), ask for the sign, let the user get into position (countdown + `skip` seconds ignored),
    then score every frame for `seconds`. Reports, per attempt and in total:
      frame top-1  = share of frames (with a hand) whose best guess is the requested word
      confirmed    = the requested word reached `confirm` agreeing frames at >= floor (what the live demo would announce)
      wrong confirm= some OTHER word was confirmed during the attempt
    Nothing here changes the recogniser; it only scores what it says."""
    label_to_idx = {v: int(k) for k, v in idx_to_label.items()}
    bad = [w for w in words if w not in label_to_idx]
    if bad:
        raise ValueError(f'unknown word(s): {bad}. Use the names in static_index_to_label.json')
    attempts, total = [], len(words) * repeats
    for rep in range(repeats):
        for w in words:
            target, n_att = label_to_idx[w], len(attempts) + 1
            log(f'--- attempt {n_att}/{total}: show  {w}  [{idx_to_bangla.get(str(target), "?")}]', flush=True)
            if show:
                show(w, target)
            for c in range(countdown, 0, -1):
                log(f'    {c} ...', flush=True)
                sleep(1)
            t0, frames, vote, confirmed = clock(), [], deque(maxlen=confirm), []
            wrong_top1 = {}
            while clock() - t0 < seconds:
                frame = get_frame()
                p = classify_fn(frame)
                if watch:
                    watch.poll()
                if clock() - t0 < skip:
                    continue
                if p is None:
                    frames.append(None)
                    vote.clear()
                    continue
                i, pr = top3_fn(p)[0]
                frames.append((i, pr))
                if i != target:
                    wrong_top1[idx_to_label.get(str(i), '?')] = wrong_top1.get(idx_to_label.get(str(i), '?'), 0) + 1
                vote.append(i if pr >= floor else -1)
                if len(vote) == confirm and len(set(vote)) == 1 and vote[0] != -1 and (not confirmed or confirmed[-1] != i):
                    confirmed.append(i)
            seen = [f for f in frames if f is not None]
            hits = sum(1 for i, _ in seen if i == target)
            att = {'word': w, 'frames': len(frames), 'no_hand_frames': len(frames) - len(seen), 'top1_hits': hits,
                   'top1_rate': (hits / len(seen)) if seen else None,
                   'confirmed_words': [idx_to_label.get(str(i), '?') for i in confirmed],
                   'target_confirmed': target in confirmed,
                   'wrong_confirmed': [idx_to_label.get(str(i), '?') for i in confirmed if i != target],
                   'wrong_top1_counts': wrong_top1}
            attempts.append(att)
            rate = 'n/a' if att['top1_rate'] is None else f"{att['top1_rate']:.0%}"
            log(f"    frames {att['frames']} (no hand {att['no_hand_frames']}), top-1 on target {rate}, "
                f"confirmed target: {'YES' if att['target_confirmed'] else 'no'}"
                + (f", WRONG confirmed: {att['wrong_confirmed']}" if att['wrong_confirmed'] else ''), flush=True)
    seen_total = sum(a_['frames'] - a_['no_hand_frames'] for a_ in attempts)
    hits_total = sum(a_['top1_hits'] for a_ in attempts)
    res = {'words': list(words), 'repeats': repeats, 'seconds': seconds, 'skip': skip, 'floor': floor, 'confirm': confirm, 'attempts': attempts,
           'frame_top1': (hits_total / seen_total) if seen_total else None,
           'attempts_target_confirmed': sum(a_['target_confirmed'] for a_ in attempts), 'attempts_total': len(attempts),
           'wrong_confirmations': sum(len(a_['wrong_confirmed']) for a_ in attempts),
           'no_hand_frames': sum(a_['no_hand_frames'] for a_ in attempts), 'frames': sum(a_['frames'] for a_ in attempts)}
    log('')
    log(f"{'word':16s} {'attempts':>8s} {'confirmed':>9s} {'frame top-1':>12s}  most common wrong guesses")
    for w in words:
        sub = [a_ for a_ in attempts if a_['word'] == w]
        seen_w = sum(a_['frames'] - a_['no_hand_frames'] for a_ in sub)
        conf_w = sum(a_['target_confirmed'] for a_ in sub)
        r_w = (sum(a_['top1_hits'] for a_ in sub) / seen_w) if seen_w else None
        wrong = {}
        for a_ in sub:
            for k, v in a_['wrong_top1_counts'].items():
                wrong[k] = wrong.get(k, 0) + v
        top_wrong = ', '.join(f'{k} {v}' for k, v in sorted(wrong.items(), key=lambda kv: -kv[1])[:3])
        log(f"{w:16s} {len(sub):8d} {conf_w:4d}/{len(sub):<4d} {('n/a' if r_w is None else format(r_w, '.0%')):>12s}  {top_wrong}")
    ft = 'n/a' if res['frame_top1'] is None else f"{res['frame_top1']:.1%}"
    log(f"TOTAL: frame top-1 {ft} over {seen_total} frames with a hand (no-hand frames: {res['no_hand_frames']} of {res['frames']}); "
        f"target confirmed in {res['attempts_target_confirmed']}/{res['attempts_total']} attempts; wrong confirmations: {res['wrong_confirmations']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/static_mlp_int8.tflite')
    ap.add_argument('--meta', default='metadata', help='folder with static_index_to_label.json and static_index_to_bangla.json')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--af', choices=['continuous', 'manual', 'auto-once'], default='auto-once')
    ap.add_argument('--lens', type=float, default=1.0)
    ap.add_argument('--rotate180', action='store_true')
    ap.add_argument('--no-flip', action='store_true')
    ap.add_argument('--confirm', type=int, default=3, help='same top-1 this many frames in a row = CONFIRMED (the notebook uses 6)')
    ap.add_argument('--floor', type=float, default=0.5, help='confidence floor, same as STATIC_CONF_FLOOR')
    ap.add_argument('--seconds', type=float, default=120, help='0 = run until stopped (for the finished device)')
    ap.add_argument('--image', default=None)
    ap.add_argument('--image-dir', default=None, help='folder of per-class sub-folders; prints top-1 accuracy')
    ap.add_argument('--per-class', type=int, default=3)
    ap.add_argument('--save-last', default=None, help='save the last processed frame here (needs cv2)')
    ap.add_argument('--oled', action='store_true', help='show the result on a 128x64 SSD1306 I2C OLED (falls back to terminal-only if it cannot be opened)')
    ap.add_argument('--oled-addr', default='0x3C', help='I2C address of the OLED (check with: i2cdetect -y 1)')
    ap.add_argument('--oled-rotate', type=int, default=0, choices=[0, 1, 2, 3], help='2 = upside down')
    ap.add_argument('--oled-bangla', action='store_true', help='show the word in Bangla on the OLED (needs Pillow raqm + the Bangla font); falls back to romanized')
    ap.add_argument('--bangla-font', default='fonts/NotoSansBengali-Regular.ttf')
    ap.add_argument('--speak', action='store_true', help='play the pre-recorded Bangla clip when a word is confirmed (needs an amplifier + speaker)')
    ap.add_argument('--audio-dir', default='audio')
    ap.add_argument('--audio-device', default='default', help='ALSA device for aplay, e.g. plughw:CARD=sndrpihifiberry,DEV=0 (see: aplay -L)')
    ap.add_argument('--volume', type=float, default=0.5, help='software volume 0..1 (clips are scaled before playing); start low')
    ap.add_argument('--mem-every', type=float, default=10.0, help='print memory (peak process, lowest system-available, temperature, throttling) every N seconds; 0 = only the summary at the end')
    ap.add_argument('--drill', action='store_true', help='scored drill: asks for each word in turn and scores what the recogniser says (see --drill-words)')
    ap.add_argument('--drill-words', default='opekhha_koro,kharap,klanto,khaoa,kaan,tupi,ghori', help='comma-separated names from static_index_to_label.json')
    ap.add_argument('--drill-repeats', type=int, default=3)
    ap.add_argument('--drill-seconds', type=float, default=7.0, help='length of each attempt')
    ap.add_argument('--drill-skip', type=float, default=2.0, help='ignore the first N seconds of each attempt (time to get the hand into position)')
    ap.add_argument('--drill-countdown', type=int, default=3)
    ap.add_argument('--threads', type=int, default=3, help='XNNPACK threads for MediaPipe (0 = MediaPipe default of 1)')
    a = ap.parse_args()

    screen = None
    if a.oled:
        try:
            screen = OledScreen(int(a.oled_addr, 0), a.oled_rotate)
            screen.show('Loading...', 'please wait')
            if a.oled_bangla:
                ok, why = screen.enable_bangla(a.bangla_font)
                print('OLED Bangla enabled' if ok else f'OLED Bangla not available ({why}); showing romanized text')
        except Exception as e:                                   # no display / I2C off / driver missing: keep running headless
            print(f'OLED not available ({type(e).__name__}: {e}); continuing without it')

    import numpy as np
    import cv2
    for _n in ('matplotlib', 'matplotlib.pyplot'):                       # mediapipe only needs it for plotting helpers
        sys.modules[_n] = types.ModuleType(_n)
    import mediapipe as mp
    if a.threads > 0:
        patch_xnnpack_threads(a.threads)
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter

    meta = Path(a.meta)
    idx_to_label = json.loads((meta / 'static_index_to_label.json').read_text(encoding='utf-8'))
    idx_to_bangla = json.loads((meta / 'static_index_to_bangla.json').read_text(encoding='utf-8'))
    bangla_oled = {k: v.replace(chr(0x2011), '-') for k, v in idx_to_bangla.items()}      # U+2011 is missing from Noto Sans Bengali
    speaker = Speaker(a.audio_dir, a.audio_device, a.volume) if a.speak else None

    it = Interpreter(model_path=a.model); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    # ---- verbatim from the notebook ----
    def quantize_input(sample, input_detail):
        if input_detail['dtype'] == np.int8:
            scale, zero_point = input_detail['quantization']
            return np.clip(np.round(sample / scale + zero_point), -128, 127).astype(np.int8)
        return sample.astype(input_detail['dtype'])

    def dequantize_output(raw, output_detail):
        if output_detail['dtype'] == np.int8:
            scale, zero_point = output_detail['quantization']
            return (raw.astype(np.float32) - zero_point) * scale
        return raw

    def predict_tflite(interpreter, input_detail, output_detail, x):
        interpreter.set_tensor(input_detail['index'], quantize_input(x, input_detail))
        interpreter.invoke()
        return dequantize_output(interpreter.get_tensor(output_detail['index']), output_detail)[0]

    def extract_hands_lr(hands_results):
        right, left = np.zeros(63), np.zeros(63)
        if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
            for lm, handedness in zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness):
                label = handedness.classification[0].label
                coords = np.array([[p.x, p.y, p.z] for p in lm.landmark]).flatten()
                if label == 'Right':
                    right = coords
                else:
                    left = coords
        return right, left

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

    def build_static_feature(hands_result):
        right, left = extract_hands_lr(hands_result)
        chosen = right if np.any(right) else (left if np.any(left) else None)
        if chosen is None:
            return None
        return normalize_hand(chosen).astype(np.float32)
    # ---- end verbatim ----

    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.4, min_tracking_confidence=0.5)

    def classify(bgr):
        """Live-app preparation + static model. Returns (feature_found, probs or None)."""
        if not a.no_flip:
            bgr = cv2.flip(bgr, 1)
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
        feat = build_static_feature(hands.process(rgb))
        if feat is None:
            return None
        return predict_tflite(it, inp, out, feat[np.newaxis, ...])

    def top3(p):
        order = np.argsort(p)[::-1][:3]
        return [(int(i), float(p[i])) for i in order]

    def fmt(i):
        return f"{idx_to_label.get(str(i), '?')} [{idx_to_bangla.get(str(i), '?')}]"

    # ---- files (laptop smoke test): note these are STILL IMAGES, so use a fresh Hands per image ----
    if a.image or a.image_dir:
        files = []
        if a.image:
            files = [(Path(a.image), None)]
        else:
            for d in sorted(p for p in Path(a.image_dir).iterdir() if p.is_dir()):
                imgs = sorted(f for f in d.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
                files += [(f, d.name) for f in imgs[:a.per_class]]
        ok = tot = nohand = 0
        for f, truth in files:
            hands.reset() if hasattr(hands, 'reset') else None
            im = cv2.imread(str(f))
            p = classify(im)
            if p is None:
                nohand += 1; tot += 1
                print(f'{f.name:24s} truth={truth}  NO HAND'); continue
            (i, pr), = top3(p)[:1]
            hit = truth is not None and idx_to_label.get(str(i)) == truth
            ok += int(hit); tot += 1
            print(f'{f.name:24s} truth={truth}  top1={idx_to_label.get(str(i))} {pr:.2f} {"OK" if hit else ""}')
        if a.image_dir:
            print(f'top-1 {ok}/{tot} = {ok / max(tot, 1):.2f}  (no-hand {nohand})')
        return

    # ---- live camera ----
    from picamera2 import Picamera2
    from libcamera import controls, Transform
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'},
                                                 controls={'FrameRate': a.fps},
                                                 transform=Transform(hflip=a.rotate180, vflip=a.rotate180)))
    cam.start()
    if a.af == 'continuous':
        cam.set_controls({'AfMode': controls.AfModeEnum.Continuous})
    elif a.af == 'auto-once':
        pw, ph = cam.camera_properties['PixelArraySize']
        cam.set_controls({'AfMode': controls.AfModeEnum.Auto, 'AfMetering': controls.AfMeteringEnum.Windows,
                          'AfWindows': [(pw // 3, ph // 4, pw // 3, ph // 2)]})
        print('autofocus cycle succeeded:', cam.autofocus_cycle())
    else:
        cam.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': a.lens})
    time.sleep(1.0)
    if a.drill:
        print('drill mode: follow the prompts; each attempt is scored\n')
    else:
        print(f'running {a.seconds:.0f} s -- show a STATIC sign, hold it still. Ctrl+C to stop.\n')
    if screen:
        screen.show('Ready', 'show a sign')

    vote = deque(maxlen=a.confirm)
    t_start, n, last_conf, big_word, big_bn, spoken = time.perf_counter(), 0, None, '', None, None
    watch = MemWatch(a.mem_every)
    drill_result = None
    try:
        if a.drill:
            def show_prompt(word, idx):
                if screen:
                    screen.show(word, 'show this sign', 0, bangla_oled.get(str(idx)))
            drill_result = run_drill([w.strip() for w in a.drill_words.split(',') if w.strip()], a.drill_repeats, a.drill_seconds, a.drill_skip,
                                     a.drill_countdown, lambda: cam.capture_array('main'), classify, top3, idx_to_label, idx_to_bangla,
                                     a.floor, a.confirm, watch=watch, show=show_prompt)
        while not a.drill and (a.seconds <= 0 or time.perf_counter() - t_start < a.seconds):
            frame = cam.capture_array('main')                 # BGR-ordered, already rotated by the ISP
            t0 = time.perf_counter()
            p = classify(frame)
            dt = (time.perf_counter() - t0) * 1000
            n += 1
            watch.poll()
            if p is None:
                vote.clear()
                print(f'{time.perf_counter() - t_start:6.1f}s  no hand            ({dt:4.0f} ms)')
                if screen:
                    screen.show(big_word or 'Show a sign', 'no hand', 0, big_bn)
            else:
                t3 = top3(p)
                i, pr = t3[0]
                vote.append(i if pr >= a.floor else -1)
                confirmed = len(vote) == a.confirm and len(set(vote)) == 1 and vote[0] != -1
                tag = f'  >>> CONFIRMED: {fmt(i)}' if confirmed and i != last_conf else ''
                if confirmed:
                    last_conf = i
                    big_word = idx_to_label.get(str(i), '?')
                    big_bn = bangla_oled.get(str(i))
                    if speaker and i != spoken:
                        speaker.say(i)
                        spoken = i
                if screen:
                    screen.show(big_word or 'Show a sign', f"{idx_to_label.get(str(i))} {int(pr * 100)}%" + ('' if pr >= a.floor else ' ?'), pr, big_bn)
                print(f'{time.perf_counter() - t_start:6.1f}s  ' + ' | '.join(f'{idx_to_label.get(str(j))} {q:.2f}' for j, q in t3)
                      + f'  ({dt:4.0f} ms){tag}')
            if a.save_last:
                cv2.imwrite(a.save_last, frame[:, :, :3])
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop(); cam.close()
        if screen:
            screen.show('Stopped', '')
    print(chr(10) + (f'drill finished in {time.perf_counter() - t_start:.0f} s' if a.drill else f'{n} frames in {time.perf_counter() - t_start:.1f} s'))
    watch.poll()
    print(watch.summary())
    if drill_result is not None:
        import datetime
        fn = 'drill_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.json'
        Path(fn).write_text(json.dumps(drill_result, indent=2), encoding='utf-8')
        print('saved', fn)


if __name__ == '__main__':
    main()
