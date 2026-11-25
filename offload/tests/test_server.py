"""Unit/integration tests for pi_web_server.py: static files, ETag/304, byte ranges, path traversal, POST /word (incl. the OLED call path with a
fake display), /status, and the MJPEG stream format (headers, byte-exact JPEGs, increasing timestamps)."""
import http.client, json, re, sys, tempfile, threading, time, types, shutil
from http.server import ThreadingHTTPServer
import numpy as np, cv2
from pathlib import Path

HERE = Path(__file__).resolve().parent; OFF = HERE.parent
sys.path.insert(0, str(OFF)); sys.path.insert(0, str(OFF.parent / 'pi_scripts'))
import pi_web_server as S
from live_static_demo import OledScreen

fails = []
def check(c, msg):
    if not c: fails.append(msg)

tmp = Path(tempfile.mkdtemp()); root = tmp / 'root'; (root / 'audio').mkdir(parents=True); (root / 'fonts').mkdir()
(root / 'index.html').write_text('<html>hi</html>'); (root / 'audio' / '000.wav').write_bytes(bytes(range(256)) * 4)
(root / 'secret_outside.txt').write_text('x')                      # inside root on purpose; the real "outside" file is the server source
shutil.copy('C:/Projects/copy-capstone/fonts/NotoSansBengali-Regular.ttf', root / 'fonts' / 'NotoSansBengali-Regular.ttf')
frames = tmp / 'frames'; frames.mkdir()
for i in range(6):
    cv2.imwrite(str(frames / f'f{i:03d}.jpg'), np.full((36, 64, 3), 40 * i, np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 80])

args = types.SimpleNamespace(fps=30, speed=1.0, once=False, quality=80, wait_client=0.0, source_dir=str(frames), verbose=False)
hub = S.FrameHub(); threading.Thread(target=S.run_source_dir, args=(hub, args), daemon=True).start()
fake_frames = []
class Fake:
    def display(self, img): assert img.size == (128, 64); fake_frames.append(img.copy())
S.State.screen = OledScreen(device=Fake()); ok, why = S.State.screen.enable_bangla(str(root / 'fonts' / 'NotoSansBengali-Regular.ttf')); check(ok, f'bangla {why}')
srv = ThreadingHTTPServer(('127.0.0.1', 8891), S.make_handler(hub, root, args)); srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start(); time.sleep(0.4)


def req(method, path, body=None, headers=None):
    c = http.client.HTTPConnection('127.0.0.1', 8891, timeout=10); c.request(method, path, body=body, headers=headers or {}); r = c.getresponse(); d = r.read(); h = dict(r.getheaders()); c.close(); return r.status, h, d


st, h, d = req('GET', '/'); check(st == 200 and d == b'<html>hi</html>' and h['Content-Type'].startswith('text/html'), f'index {st}')
etag = h['ETag']; st, _, d = req('GET', '/', headers={'If-None-Match': etag}); check(st == 304 and d == b'', f'304 {st}')
st, h, d = req('GET', '/audio/000.wav', headers={'Range': 'bytes=0-9'}); check(st == 206 and d == bytes(range(10)) and h['Content-Range'] == 'bytes 0-9/1024', f'range {st} {h.get("Content-Range")}')
st, h, d = req('GET', '/audio/000.wav', headers={'Range': 'bytes=-5'}); check(st == 206 and len(d) == 5 and d == (bytes(range(256)) * 4)[-5:], 'suffix range')
st, h, d = req('GET', '/audio/000.wav', headers={'Range': 'bytes=5000-6000'}); check(st == 416, f'bad range {st}')
st, h, d = req('GET', '/audio/000.wav'); check(st == 200 and len(d) == 1024 and h['Content-Type'] == 'audio/wav' and h['Accept-Ranges'] == 'bytes', 'full wav')
for bad in ('/../pi_web_server.py', '/%2e%2e/pi_web_server.py', '/..%5cpi_web_server.py', '/audio/../../pi_web_server.py', '/nonexistent.txt'):
    st, _, d = req('GET', bad); check(st in (403, 404) and b'def main' not in d, f'traversal {bad} -> {st}')

good = json.dumps({'label': 'opekhha_koro', 'bangla': 'অপেক্ষা করো', 'kind': 'static', 'conf': 0.97, 'idx': 0}).encode()
n0 = len(fake_frames); st, _, d = req('POST', '/word', good, {'Content-Type': 'application/json'})
check(st == 200 and json.loads(d) == {'ok': True}, f'post {st}'); check(len(fake_frames) == n0 + 1, 'OLED was not updated')
img = np.array(fake_frames[-1].convert('L')) > 0; check(img[:40].sum() > 300 and img[58:63].sum() > 100, 'OLED picture looks empty (word or confidence bar missing)')
check(S.State.last_word['label'] == 'opekhha_koro' and S.State.last_word['kind'] == 'static' and abs(S.State.last_word['conf'] - 0.97) < 1e-9, 'state')
st, _, _ = req('POST', '/word', json.dumps({'label': 'x' * 500, 'kind': 'evil', 'conf': 9}).encode()); check(st == 200 and len(S.State.last_word['label']) == 40 and S.State.last_word['kind'] == 'static' and S.State.last_word['conf'] == 1.0, 'sanitising')
st, _, _ = req('POST', '/word', b'not json'); check(st == 400, f'bad json {st}')
st, _, _ = req('POST', '/word', b'{"a":"' + b'x' * 5000 + b'"}'); check(st == 400, f'oversize {st}')
st, _, _ = req('POST', '/other', good); check(st == 404, f'post path {st}')

st, h, d = req('GET', '/status'); js = json.loads(d); check(st == 200 and {'uptime_s', 'frames', 'capture_fps', 'clients', 'last_word', 'words_received'} <= set(js) and js['words_received'] == 2, f'status {js}')

# ---- MJPEG stream: parse 5 parts, byte-exact, timestamps 1e6/30 apart, increasing seq ----
c = http.client.HTTPConnection('127.0.0.1', 8891, timeout=10); c.request('GET', '/stream'); r = c.getresponse()
check(r.status == 200 and 'multipart/x-mixed-replace' in r.getheader('Content-Type'), 'stream headers')
buf = b''; parts = []
t0 = time.time()
while len(parts) < 5 and time.time() - t0 < 10:
    buf += r.read1(65536)
    while True:
        he = buf.find(b'\r\n\r\n')
        if he < 0: break
        head = buf[:he].decode()
        n = int(re.search(r'Content-Length: (\d+)', head).group(1))
        if len(buf) < he + 4 + n + 2: break
        parts.append((head, buf[he + 4:he + 4 + n])); buf = buf[he + 4 + n + 2:]
c.close()
src = {open(f, 'rb').read() for f in frames.glob('*.jpg')}
check(len(parts) == 5 and all(b in src for _, b in parts), 'stream JPEG bytes differ from the source frames')
ts = [int(re.search(r'X-Timestamp-us: (\d+)', h_).group(1)) for h_, _ in parts]; sq = [int(re.search(r'X-Seq: (\d+)', h_).group(1)) for h_, _ in parts]
check(all(b > a for a, b in zip(ts, ts[1:])), f'timestamps not increasing {ts}')
steps = {(b - a) for a, b in zip(ts, ts[1:])}; check(all(s_ % 33333 in (0, 1, 33332) or abs(s_ / 33333.3 - round(s_ / 33333.3)) < 0.01 for s_ in steps), f'timestamp steps {steps}')
check(all(b > a for a, b in zip(sq, sq[1:])), f'seq {sq}')
print('stream: parts', len(parts), '| timestamps (us)', ts, '| seq', sq)
hub.done = True
print('server tests:', 'ALL PASS' if not fails else f'{len(fails)} FAIL')
for f in fails: print('  FAIL:', f)
shutil.rmtree(tmp, ignore_errors=True)
