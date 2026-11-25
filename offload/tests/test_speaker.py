"""Pi speaker path of pi_web_server.py, on the laptop with a stand-in for aplay (the real server, the real Speaker class, the real clips):
POST /word {audio: N} -> aplay gets the right device and a copy of NNN.wav scaled by --volume; a new word cuts off the one still playing;
bad or missing `audio` plays nothing and never breaks the request; /status reports the speaker; the command-line checks.
  python test_speaker.py        (needs numpy; the Pi is not needed)"""
import http.client, json, subprocess, sys, tempfile, threading, time, types, wave
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OFF = HERE.parent
sys.path.insert(0, str(OFF)); sys.path.insert(0, str(OFF.parent / 'pi_scripts'))
import pi_web_server as S

fails = []
def check(c, msg):
    if not c: fails.append(msg); print('FAIL:', msg, file=sys.__stdout__)

root = OFF / 'web_dist'
CLIPS = root / 'audio'
DEVICE = 'plughw:CARD=test,DEV=0'

def clip(n):
    with wave.open(str(CLIPS / f'{n:03d}.wav')) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

class FakeProc:
    """What aplay would be: remembers the arguments and the samples of the file it was told to play; alive until it is terminated."""
    def __init__(self, args):
        self.args = args; self.alive = True; self.terminated = False
        with wave.open(args[-1]) as w:
            self.samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16); self.rate = w.getframerate(); self.channels = w.getnchannels()
        self.path = args[-1]
    def poll(self): return None if self.alive else 0
    def terminate(self): self.terminated = True; self.alive = False
    def kill(self): self.alive = False
    def wait(self, timeout=None): return 0

procs, fail_popen = [], [False]
def fake_popen(args, **kw):
    if fail_popen[0]: raise FileNotFoundError('aplay')
    p = FakeProc(args); procs.append(p); return p
REAL_POPEN = subprocess.Popen
subprocess.Popen = fake_popen

hub = S.FrameHub()
srv = ThreadingHTTPServer(('127.0.0.1', 8893), S.make_handler(hub, root, types.SimpleNamespace(verbose=False))); srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start(); time.sleep(0.3)

def post(body):
    c = http.client.HTTPConnection('127.0.0.1', 8893, timeout=10)
    c.request('POST', '/word', json.dumps(body).encode(), {'Content-Type': 'application/json'}); r = c.getresponse(); d = r.read(); c.close(); return r.status, d

def status():
    c = http.client.HTTPConnection('127.0.0.1', 8893, timeout=10); c.request('GET', '/status'); r = c.getresponse(); d = json.loads(r.read()); c.close(); return d

word = lambda **kw: {'label': 'x', 'bangla': 'x', 'kind': 'static', 'conf': 0.9, 'idx': 0, **kw}

# 1. no speaker configured: nothing is played, /status says so
st, d = post(word(audio=3)); check(st == 200 and json.loads(d) == {'ok': True} and not procs, f'no speaker: {st} {len(procs)} players')
s = status(); check(s['speaker'] is False and s['words_spoken'] == 0, f'status without speaker {s}')

# 2. speaker on
VOL = 0.3
S.State.speaker = S.make_speaker(CLIPS, DEVICE, VOL)
s = status(); check(s['speaker'] is True and s['words_spoken'] == 0, f'status with speaker {s}')

st, d = post(word(audio=12)); check(st == 200 and json.loads(d) == {'ok': True}, f'post {st} {d}')
check(len(procs) == 1, f'one player started, got {len(procs)}')
p = procs[0]
check(p.args[:4] == ['aplay', '-q', '-D', DEVICE], f'aplay arguments {p.args}')
want = np.clip(np.round(clip(12).astype(np.float32) * VOL), -32768, 32767).astype(np.int16)
check(np.array_equal(p.samples, want), 'the played copy is not clip 012 scaled by the volume')
check(p.rate == 44100 and p.channels == 1 and len(p.samples) == len(clip(12)), f'format {p.rate} {p.channels} {len(p.samples)}')
check(abs(int(np.abs(p.samples).max()) - VOL * int(np.abs(clip(12)).max())) <= 1, 'peak is not volume x original peak')
check(status()['words_spoken'] == 1, 'words_spoken after one word')

# 3. a new word while the clip is playing cuts it off (latest wins) and plays the NEW clip; the old temporary copy is removed
old_path = p.path
st, _ = post(word(kind='dynamic', idx=14, audio=59)); check(st == 200, f'second post {st}')
check(len(procs) == 2 and procs[0].terminated and procs[1].alive, f'latest wins: {len(procs)} players, first terminated {procs[0].terminated}')
want = np.clip(np.round(clip(59).astype(np.float32) * VOL), -32768, 32767).astype(np.int16)
check(np.array_equal(procs[1].samples, want), 'second player did not get clip 059')
check(not Path(old_path).exists(), 'the first temporary copy was not removed')
check(status()['words_spoken'] == 2, 'words_spoken after two words')

# 4. after a clip has finished, the next word starts without cutting anything
procs[1].alive = False
st, _ = post(word(audio=0)); check(st == 200 and len(procs) == 3 and not procs[1].terminated, f'after a finished clip: {len(procs)} players, finished one terminated {procs[1].terminated}')

# 5. missing / invalid `audio` plays nothing and the request still succeeds
n = len(procs); procs[-1].alive = False
for bad in (None, True, False, -1, 1000, 7.5, '7', [7], {'a': 1}):
    body = word();
    if bad is not None: body['audio'] = bad
    st, _ = post(body); check(st == 200, f'invalid audio {bad!r} -> {st}')
check(len(procs) == n, f'invalid audio started {len(procs) - n} players')
n = len(procs); st, _ = post(word(audio=95)); check(st == 200 and len(procs) == n, 'a clip number without a file must play nothing (95 has no wav)')

# 6. aplay missing / failing: the request still succeeds and the server logs once
fail_popen[0] = True; n = len(procs); s0 = status()['words_spoken']
st, _ = post(word(audio=5)); check(st == 200 and len(procs) == n and status()['words_spoken'] == s0, 'aplay failure must not break the request or count as spoken')
fail_popen[0] = False

# 7. an unexpected error inside the speaker is caught too
real_say = S.State.speaker.say
def boom(idx): raise RuntimeError('boom')
S.State.speaker.say = boom
st, d = post(word(audio=5)); check(st == 200 and json.loads(d) == {'ok': True}, 'a speaker exception must not break the request')
S.State.speaker.say = real_say

# 8. many words at once (several phones, or a burst): no error, exactly one player alive at the end, every request answered
procs[-1].alive = False; n = len(procs); codes = []
def one(k): codes.append(post(word(audio=k % 90))[0])
ts = [threading.Thread(target=one, args=(k,)) for k in range(12)]
for t in ts: t.start()
for t in ts: t.join()
alive = [q for q in procs[n:] if q.alive]
check(codes == [200] * 12 and len(procs) - n == 12 and len(alive) == 1, f'burst: codes {codes}, started {len(procs) - n}, alive {len(alive)}')

# 9. every clip 0..89 plays the file of the same number (the page sends static idx 0..44 and 45 + dynamic idx)
bad_map = []
for k in range(90):
    if procs and procs[-1].alive: procs[-1].alive = False
    post(word(audio=k)); want = np.clip(np.round(clip(k).astype(np.float32) * VOL), -32768, 32767).astype(np.int16)
    if not np.array_equal(procs[-1].samples, want): bad_map.append(k)
check(not bad_map, f'clips that did not map to their own file: {bad_map}')

# 10. volume 1.0 plays the original file itself (no scaled copy)
S.State.speaker = S.make_speaker(CLIPS, DEVICE, 1.0); procs[-1].alive = False
post(word(audio=29)); check(procs[-1].args[-1] == str(CLIPS / '029.wav') and np.array_equal(procs[-1].samples, clip(29)), 'volume 1.0 should play the original file')

# 11. the command line, through the real main(): defaults (clips in <root>/audio, volume 0.3), refusals, and what happens when aplay is missing
import contextlib, io, shutil
empty = tempfile.mkdtemp(); out = tempfile.mkdtemp()
def cli(extra, timeout=6.0, port=8894):
    """Run pi_web_server.py for a few seconds as a separate process; return (exit code or None if it kept serving, its output)."""
    cmd = [sys.executable, '-u', str(OFF / 'pi_web_server.py'), '--root', str(root), '--source-dir', empty, '--port', str(port)] + extra
    pr = REAL_POPEN(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    try:
        o, _ = pr.communicate(timeout=timeout); return pr.returncode, o
    except subprocess.TimeoutExpired:
        pr.kill(); o, _ = pr.communicate(); return None, o

rc, o = cli(['--speaker', 'x', '--volume', '2']); check(rc not in (0, None) and 'between 0 and 1' in o, f'volume 2 must be refused: {rc} {o[-200:]}')
rc, o = cli(['--speaker', 'x', '--volume', '0']); check(rc not in (0, None) and 'between 0 and 1' in o, f'volume 0 must be refused: {rc} {o[-200:]}')
rc, o = cli(['--speaker', 'x', '--audio-dir', out]); check(rc not in (0, None) and 'no NNN.wav' in o, f'empty clip folder must be refused: {rc} {o[-200:]}')
if shutil.which('aplay') is None:
    rc, o = cli(['--speaker', 'x']); check(rc is None and 'aplay not found' in o and 'serving' in o, f'without aplay the server must warn and keep serving: {rc} {o[-300:]}')

# the same main() in this process with aplay "found": the startup line, the defaults, and a word through the real HTTP path
S.State.speaker = None; S.State.words_spoken = 0; procs.clear()          # State is shared by the test server above and main() below
S.shutil.which = lambda name: '/usr/bin/' + name
sys.argv = ['pi_web_server.py', '--root', str(root), '--source-dir', empty, '--port', '8895', '--speaker', DEVICE]
buf = io.StringIO()
def serve():
    with contextlib.redirect_stdout(buf):
        S.main()
threading.Thread(target=serve, daemon=True).start()
for _ in range(50):
    if 'serving' in buf.getvalue(): break
    time.sleep(0.1)
line = [l for l in buf.getvalue().splitlines() if l.startswith('speaker on')]
check(len(line) == 1 and '90 clips' in line[0] and DEVICE in line[0] and 'volume 0.3' in line[0], f'startup line {line} / {buf.getvalue()[-300:]}')
c = http.client.HTTPConnection('127.0.0.1', 8895, timeout=10)
c.request('POST', '/word', json.dumps(word(audio=44)).encode(), {'Content-Type': 'application/json'}); r = c.getresponse(); r.read(); c.close()
want = np.clip(np.round(clip(44).astype(np.float32) * 0.3), -32768, 32767).astype(np.int16)
check(r.status == 200 and len(procs) == 1 and procs[0].args[3] == DEVICE and np.array_equal(procs[0].samples, want), 'word through main(): player/arguments/volume')
c = http.client.HTTPConnection('127.0.0.1', 8895, timeout=10); c.request('GET', '/status'); js = json.loads(c.getresponse().read()); c.close()
check(js['speaker'] is True and js['words_spoken'] == 1, f'status from main(): {js}')

hub.done = True
print(f'speaker tests: {len(procs)} fake players in the last section,', 'ALL PASS' if not fails else f'{len(fails)} FAIL', file=sys.__stdout__)
shutil.rmtree(empty, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)
sys.exit(1 if fails else 0)
