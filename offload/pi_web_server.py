#!/usr/bin/env python3
"""Pi side of 'Option B': the Pi only captures video and serves a web page; the PHONE's browser does the recognition.

  - GET  /stream        MJPEG over HTTP, one JPEG per part, each with its capture time (X-Timestamp-us) and a sequence number
  - GET  /              the web client (index.html + app.js + wasm + models + audio + fonts), served from --root
  - POST /word          JSON {label, bangla, kind, conf, idx, audio} sent by the phone when it confirms a word -> shown on the OLED,
                        and, with --speaker, `audio` (the clip number, 0..89) is played on the Pi's speaker
  - GET  /status        JSON with capture/encode rate, clients, last word, temperature, speaker on/off

  python3 pi_web_server.py --root web_dist --rotate180 --oled --oled-bangla            # on the Pi, with the camera
  python3 pi_web_server.py --root web_dist --rotate180 --oled --oled-bangla --speaker plughw:CARD=sndrpisimple,DEV=0   # + the amplifier and speaker
  python3 pi_web_server.py --root web_dist --source-dir frames --fps 30 --speed 0.25   # dev/test: play prepared .jpg/.png frames, no camera

Capture uses the same picamera2 settings as the rest of this project (RGB888 arrays are BGR-ordered, ISP rotation, one autofocus run).
When the Pi is shut down (power button, `sudo shutdown`) or restarted, the OLED shows "Shutting down" / "Restarting" and keeps showing it.
The Pi does no MediaPipe work here: it captures, JPEG-encodes once per frame and sends that same JPEG to every connected client."""
import argparse, glob, json, os, shutil, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'pi_scripts'))

TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm',
         '.tflite': 'application/octet-stream', '.task': 'application/octet-stream', '.wav': 'audio/wav', '.ttf': 'font/ttf', '.css': 'text/css',
         '.jpg': 'image/jpeg', '.png': 'image/png', '.ico': 'image/x-icon', '.map': 'application/json'}


class FrameHub:
    """One capture thread writes the newest JPEG; every client thread waits for a newer one (slow clients simply skip frames)."""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq, self.jpeg, self.ts_us = 0, None, 0
        self.captured = self.encoded_bytes = 0
        self.t0 = time.time()
        self.clients = 0
        self.done = False

    def publish(self, jpeg, ts_us):
        with self.cond:
            self.seq += 1
            self.jpeg, self.ts_us = jpeg, ts_us
            self.captured += 1
            self.encoded_bytes += len(jpeg)
            self.cond.notify_all()

    def wait_newer(self, last_seq, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last_seq or self.done, timeout=timeout)
            return self.seq, self.jpeg, self.ts_us


class State:
    last_word = None
    words_received = 0
    screen = None
    screen_lock = threading.Lock()
    speaker = None
    speaker_lock = threading.Lock()
    words_spoken = 0
    stopping = False                                        # set once the server is on its way out: late words must not overwrite the goodbye message
    stop_signal = None                                      # the signal number that stopped the server, None for Ctrl-C / normal exit


class Stop(BaseException):
    """Raised by the SIGTERM / SIGHUP handler inside serve_forever() so that main()'s cleanup runs (a bare SIGTERM would kill Python without it)."""


def on_stop_signal(signum, frame):
    """Only the FIRST signal raises: a shutdown can deliver SIGTERM and then SIGHUP, and a second exception inside the cleanup would cut it short."""
    if State.stop_signal is None:
        State.stop_signal = signum
        raise Stop


def install_stop_handlers():
    """SIGTERM (systemd stopping the session or a service, `kill`) and SIGHUP (the SSH terminal went away). Only possible from the main thread."""
    import signal
    if threading.current_thread() is not threading.main_thread():
        return []
    done = []
    for name in ('SIGTERM', 'SIGHUP'):                      # SIGHUP does not exist on Windows
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, on_stop_signal); done.append(name)
            except (ValueError, OSError):
                pass
    return done


def system_stopping():
    """What the whole Pi is doing when this process is told to stop: 'poweroff' (power key / `shutdown -h` / `halt`), 'reboot', 'stopping' (shutting
    down, kind unknown) or None (only this program is being stopped). systemd lists the shutdown job as soon as the request has been handled."""
    import re, subprocess

    def run(*args):
        try:
            return subprocess.run(['systemctl', *args], capture_output=True, text=True, timeout=2).stdout
        except Exception:
            return ''
    jobs = run('list-jobs', '--no-legend')
    if re.search(r'(?<![\w.@-])(?:systemd-)?(?:poweroff|halt)\.(?:target|service)\b', jobs):
        return 'poweroff'
    if re.search(r'(?<![\w.@-])(?:systemd-)?(?:reboot|kexec)\.(?:target|service)\b', jobs):
        return 'reboot'
    return 'stopping' if run('is-system-running').strip() == 'stopping' else None


GOODBYE = {'poweroff': ('Shutting down', 'wait for LED off'), 'reboot': ('Restarting', 'please wait'), 'stopping': ('System stopping', 'please wait')}


def say_goodbye(kind):
    """Last thing on the OLED. A shutdown message stays on the panel after the program exits (luma would otherwise switch the display off and
    clear it from an atexit hook, so the message would never be seen); Ctrl-C or a closed terminal keep the old behaviour."""
    if State.screen is None:
        return
    State.stopping = True
    big, small = GOODBYE.get(kind, ('Stopped', ''))
    State.screen_lock.acquire(timeout=1.0)                  # wait for a draw in progress; deliberately never released, so no late word can draw over this
    try:
        State.screen.show(big, small)
        if kind in GOODBYE:
            State.screen.dev.persist = True
    except Exception as e:
        print(f'OLED goodbye failed ({type(e).__name__}: {e})', flush=True)


def make_speaker(audio_dir, device, volume):
    """The project's Speaker (aplay + software volume), except that a new word cuts off the clip still playing. The phone announces a
    static word during many dynamic signs; skipping the real word because it arrived while that clip played would be worse."""
    from live_static_demo import Speaker

    class LatestWins(Speaker):
        def say(self, idx):
            p = self.proc
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    p.kill()
                    try:
                        p.wait(timeout=1.0)
                    except Exception:
                        pass
            return super().say(idx)

    return LatestWins(audio_dir, device, volume)


def make_handler(hub, root, args):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *a):
            if args.verbose:
                sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % a))

        def _send(self, code, body=b'', ctype='application/json', extra=None):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            if not (extra and 'Cache-Control' in extra):
                self.send_header('Cache-Control', 'no-store')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/stream':
                return self._stream()
            if path == '/status':
                up = time.time() - hub.t0
                temp = None
                try:
                    temp = open('/sys/class/thermal/thermal_zone0/temp').read().strip()
                    temp = int(temp) / 1000.0
                except Exception:
                    pass
                body = json.dumps({'uptime_s': round(up, 1), 'frames': hub.captured, 'capture_fps': round(hub.captured / max(up, 1e-6), 2),
                                   'mean_jpeg_kb': round(hub.encoded_bytes / max(hub.captured, 1) / 1024, 1), 'clients': hub.clients,
                                   'last_word': State.last_word, 'words_received': State.words_received, 'cpu_temp_c': temp,
                                   'speaker': State.speaker is not None, 'words_spoken': State.words_spoken}).encode()
                return self._send(200, body)
            rel = path.lstrip('/') or 'index.html'
            f = (root / rel).resolve()
            if root.resolve() not in f.parents and f != root.resolve():
                return self._send(403, b'{"error":"forbidden"}')
            if f.is_dir():
                f = f / 'index.html'
            if not f.is_file():
                return self._send(404, b'{"error":"not found"}')
            st = f.stat()
            etag = f'"{st.st_size:x}-{int(st.st_mtime):x}"'
            ctype = TYPES.get(f.suffix.lower(), 'application/octet-stream')
            common = {'ETag': etag, 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-cache'}      # no-cache = revalidate, so unchanged files cost a 304 only
            if self.headers.get('If-None-Match') == etag:
                return self._send(304, b'', ctype, common)
            data = f.read_bytes()
            rng = self.headers.get('Range')
            if rng and rng.startswith('bytes=') and ',' not in rng:                              # iPhones need byte ranges to play audio
                try:
                    a_, b_ = rng[6:].split('-', 1)
                    start = int(a_) if a_ else max(0, len(data) - int(b_))
                    end = min(int(b_), len(data) - 1) if (a_ and b_) else len(data) - 1
                    if start > end or start >= len(data):
                        raise ValueError
                    return self._send(206, data[start:end + 1], ctype, {**common, 'Content-Range': f'bytes {start}-{end}/{len(data)}'})
                except ValueError:
                    return self._send(416, b'', ctype, {'Content-Range': f'bytes */{len(data)}'})
            self._send(200, data, ctype, common)

        do_HEAD = do_GET

        def do_POST(self):
            if self.path.split('?', 1)[0] != '/word':
                return self._send(404, b'{"error":"not found"}')
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if n <= 0 or n > 4096:
                    return self._send(400, b'{"error":"bad length"}')
                msg = json.loads(self.rfile.read(n).decode('utf-8'))
                label = str(msg.get('label', ''))[:40]
                bangla = str(msg.get('bangla', ''))[:60] or None
                kind = 'dynamic' if msg.get('kind') == 'dynamic' else 'static'
                conf = max(0.0, min(1.0, float(msg.get('conf', 0.0))))
            except Exception:
                return self._send(400, b'{"error":"bad json"}')
            State.last_word = {'label': label, 'bangla': bangla, 'kind': kind, 'conf': conf, 'at': time.time()}
            State.words_received += 1
            try:
                print(f'word from phone: {kind} {label} {bangla or ""} {conf:.2f}', flush=True)
            except UnicodeError:                            # a console that cannot show Bangla must not break the request
                print(f'word from phone: {kind} {label} {conf:.2f}', flush=True)
            if State.screen is not None and not State.stopping:
                try:
                    with State.screen_lock:
                        State.screen.show(label, f'{kind} {int(conf * 100)}%', conf, bangla)
                except Exception as e:                      # a display problem must never break the recogniser link
                    print(f'OLED update failed ({type(e).__name__}: {e})', flush=True)
            clip = msg.get('audio')
            if State.speaker is not None and isinstance(clip, int) and not isinstance(clip, bool) and 0 <= clip < 1000:
                try:
                    with State.speaker_lock:
                        State.words_spoken += State.speaker.say(clip)
                except Exception as e:                      # a speaker problem must never break the recogniser link
                    print(f'speaker failed ({type(e).__name__}: {e})', flush=True)
            return self._send(200, b'{"ok":true}')

        def _stream(self):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            hub.clients += 1
            last = 0
            try:
                while not hub.done:
                    seq, jpeg, ts = hub.wait_newer(last)
                    if jpeg is None or seq == last:
                        if hub.done:
                            break
                        continue
                    last = seq
                    head = (f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\nX-Timestamp-us: {ts}\r\nX-Seq: {seq}\r\n\r\n').encode()
                    self.wfile.write(head + jpeg + b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                hub.clients -= 1
                self.close_connection = True

    return Handler


def run_camera(hub, a):
    import cv2
    from picamera2 import Picamera2
    from libcamera import controls, Transform
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'}, controls={'FrameRate': a.fps},
                                                 transform=Transform(hflip=a.rotate180, vflip=a.rotate180)))
    cam.start()
    if a.af == 'auto-once':
        pw, ph = cam.camera_properties['PixelArraySize']
        cam.set_controls({'AfMode': controls.AfModeEnum.Auto, 'AfMetering': controls.AfMeteringEnum.Windows, 'AfWindows': [(pw // 3, ph // 4, pw // 3, ph // 2)]})
        for attempt in range(1, 4):                      # autofocus needs something with detail in the middle of the picture: stand in front of the camera
            ok_af = cam.autofocus_cycle()
            print(f'autofocus cycle {attempt}/3 succeeded: {ok_af}', flush=True)
            if ok_af:
                break
            time.sleep(1.5)
    elif a.af == 'continuous':
        cam.set_controls({'AfMode': controls.AfModeEnum.Continuous})
    else:
        cam.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': a.lens})
    time.sleep(1.0)
    q = [int(cv2.IMWRITE_JPEG_QUALITY), a.quality]
    try:
        while not hub.done:
            arrays, meta = cam.capture_arrays(['main'])
            ok, buf = cv2.imencode('.jpg', arrays[0][:, :, :3], q)        # the array is BGR-ordered, which is what imencode expects
            if ok:
                hub.publish(buf.tobytes(), int(meta['SensorTimestamp'] // 1000))
    finally:
        cam.stop(); cam.close()


def run_source_dir(hub, a):
    """Dev/test source: play prepared frames. .jpg files are served byte-for-byte (so a test can feed the identical bytes to a Python
    reference); other formats are JPEG-encoded. Timestamps follow --fps (as if captured at that rate); --speed < 1 delivers them slower."""
    import cv2
    files = sorted(glob.glob(os.path.join(a.source_dir, '*.jpg')) + glob.glob(os.path.join(a.source_dir, '*.png')))
    if not files:
        sys.exit(f'no frames in {a.source_dir}')
    q = [int(cv2.IMWRITE_JPEG_QUALITY), a.quality]
    period = 1.0 / (a.fps * a.speed)
    # wait for the first client so a test does not miss the start
    t_wait = time.time()
    while hub.clients == 0 and time.time() - t_wait < a.wait_client and not hub.done:
        time.sleep(0.05)
    nxt = time.time()
    k = 0
    while not hub.done:
        for f in files:
            if hub.done:
                break
            data = open(f, 'rb').read() if f.endswith('.jpg') else cv2.imencode('.jpg', cv2.imread(f), q)[1].tobytes()
            hub.publish(data, int(k * 1e6 / a.fps))
            k += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))
        if a.once:
            time.sleep(1.0)
            hub.done = True
            with hub.cond:
                hub.cond.notify_all()


def get_ip():
    """First IPv4 address of this machine (what the phone must type), '' if none."""
    import re, socket, subprocess
    try:
        out = subprocess.check_output(['hostname', '-I'], text=True, timeout=3).split()
        for tok in out:
            if re.fullmatch(r'\d+\.\d+\.\d+\.\d+', tok):
                return tok
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        return '' if ip.startswith('127.') else ip
    except Exception:
        return ''


def show_address(port, ip):
    State.screen.show('Open on phone', f'{ip}:{port}' if ip else 'no network address yet')


def watch_address(hub, port, shown, period=5.0, get=None):
    """Keep the phone address on the OLED right until the first word arrives. When the Pi starts on its own (boot), the Wi-Fi or the Pi's own
    hotspot can come up AFTER this program, and a phone-hotspot address can change. Redraws only when the address changed."""
    get = get or get_ip
    while not hub.done and not State.stopping:
        time.sleep(period)
        ip = get()
        if ip == shown:
            continue
        shown = ip
        print(f'address now {ip or "none"}', flush=True)
        if State.screen is None:
            continue
        try:
            with State.screen_lock:
                if State.last_word is None and not State.stopping:      # checked under the lock: a word that just arrived keeps the screen
                    show_address(port, ip)
        except Exception as e:
            print(f'OLED update failed ({type(e).__name__}: {e})', flush=True)


def run_guarded(hub, target):
    """A camera that cannot be opened (not connected, busy, bad cable) would only end its thread silently and the server would go on with no
    pictures. Say so on the OLED and EXIT with an error: the boot service restarts a program that exits, a program that merely idles is never fixed."""
    try:
        target()
    except Exception as e:
        print(f'camera/source failed ({type(e).__name__}: {e})', flush=True)
        if hub.done or State.stopping:                      # the server is already on its way out: nothing to restart
            return
        if State.screen is not None:
            try:
                State.screen_lock.acquire(timeout=1.0)      # never released: the process ends right here
                State.screen.show('Camera error', 'restarting')
            except Exception:
                pass
        sys.stdout.flush()
        os._exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='web_dist', help='folder served at / (the built web client)')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=360)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--quality', type=int, default=80, help='JPEG quality 1-100')
    ap.add_argument('--rotate180', action='store_true')
    ap.add_argument('--af', choices=['auto-once', 'continuous', 'manual'], default='auto-once')
    ap.add_argument('--lens', type=float, default=1.0)
    ap.add_argument('--oled', action='store_true', help='show words posted by the phone on the 128x64 SSD1306 OLED')
    ap.add_argument('--oled-addr', default='0x3C')
    ap.add_argument('--oled-rotate', type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument('--oled-bangla', action='store_true')
    ap.add_argument('--bangla-font', default=None, help='default: <root>/fonts/NotoSansBengali-Regular.ttf')
    ap.add_argument('--speaker', default=None, metavar='DEVICE', help="play each word's clip on the Pi's speaker through this ALSA device, e.g. plughw:CARD=sndrpisimple,DEV=0 (find it with: aplay -l); the phone page then mutes itself")
    ap.add_argument('--audio-dir', default=None, help='folder with the 000.wav .. 089.wav clips (default: <root>/audio)')
    ap.add_argument('--volume', type=float, default=0.3, help='software volume 0..1 for the Pi speaker (clips are scaled before playing); start low, the speaker is 0.5 W')
    ap.add_argument('--source-dir', default=None, help='dev/test: play prepared frames instead of the camera')
    ap.add_argument('--speed', type=float, default=1.0, help='dev/test: delivery speed factor for --source-dir (timestamps unchanged)')
    ap.add_argument('--once', action='store_true', help='dev/test: play --source-dir once, then stop')
    ap.add_argument('--wait-client', type=float, default=30.0, help='dev/test: wait this long for the first client before playing')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f'--root {root} does not exist')
    if a.oled:
        try:
            from live_static_demo import OledScreen
            State.screen = OledScreen(int(a.oled_addr, 0), a.oled_rotate)
            State.screen.show('Ready', 'waiting for phone')
            if a.oled_bangla:
                ok, why = State.screen.enable_bangla(a.bangla_font or str(root / 'fonts' / 'NotoSansBengali-Regular.ttf'))
                print('OLED Bangla enabled' if ok else f'OLED Bangla not available ({why}); showing romanized text', flush=True)
        except Exception as e:
            print(f'OLED not available ({type(e).__name__}: {e}); continuing without it', flush=True)
            State.screen = None
    if a.speaker:
        if not 0 < a.volume <= 1:
            sys.exit('--volume must be between 0 and 1')
        clips = Path(a.audio_dir) if a.audio_dir else root / 'audio'
        n_clips = len(list(clips.glob('[0-9][0-9][0-9].wav'))) if clips.is_dir() else 0
        if not n_clips:
            sys.exit(f'no NNN.wav clips in {clips} (use --audio-dir)')
        if shutil.which('aplay') is None:
            print('speaker not available (aplay not found: sudo apt install alsa-utils); continuing without it', flush=True)
        else:
            try:
                State.speaker = make_speaker(clips, a.speaker, a.volume)
                print(f'speaker on: {n_clips} clips from {clips}, device {a.speaker}, volume {a.volume}', flush=True)
            except Exception as e:
                print(f'speaker not available ({type(e).__name__}: {e}); continuing without it', flush=True)

    hub = FrameHub()
    target = (lambda: run_source_dir(hub, a)) if a.source_dir else (lambda: run_camera(hub, a))
    threading.Thread(target=run_guarded, args=(hub, target), daemon=True).start()
    srv = ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(hub, root, a))
    srv.daemon_threads = True
    ip = get_ip()
    print(f'serving {root} on port {a.port}; open http://{ip or "<this-device-ip>"}:{a.port}/ on the phone', flush=True)
    if State.screen is not None:
        try:
            with State.screen_lock:                         # the camera thread may fail at any moment and also draws (see run_guarded)
                show_address(a.port, ip)
        except Exception:
            pass
        threading.Thread(target=watch_address, args=(hub, a.port, ip), daemon=True).start()
    try:
        install_stop_handlers()                             # inside the try: a signal right after installing still reaches the cleanup
        srv.serve_forever()
    except (KeyboardInterrupt, Stop):
        pass
    finally:
        kind = system_stopping() if State.stop_signal is not None else None
        if State.stop_signal is not None:
            print(f'stop signal {State.stop_signal} received; system: {kind or "keeps running"}', flush=True)
        say_goodbye(kind)
        hub.done = True
        with hub.cond:
            hub.cond.notify_all()
        if State.speaker is not None:                     # stop a clip that is still playing and remove the scaled temp copy
            try:
                p = State.speaker.proc
                if p is not None and p.poll() is None:
                    p.terminate()
                if State.speaker.tmp:
                    os.remove(State.speaker.tmp)
            except Exception:
                pass


if __name__ == '__main__':
    main()
