"""What pi_web_server.py needs to run on its own from boot (no SSH), on the laptop with a stand-in OLED:
  - the OLED address line follows the network: Wi-Fi / hotspot that comes up after the program started, an address that changes, never over a word;
  - a camera that cannot be opened ends the program with exit code 1 and "Camera error" on the OLED (so the boot service restarts it);
  - the boot service file (deploy/bdsl-server.service) only uses options and paths that exist.
  python test_boot.py        (the Pi is not needed)"""
import configparser, json, re, subprocess, sys, tempfile, textwrap, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; OFF = HERE.parent
sys.path.insert(0, str(OFF)); sys.path.insert(0, str(OFF.parent / 'pi_scripts'))
import pi_web_server as S

fails = []
def check(c, msg):
    if not c: fails.append(msg); print('FAIL:', msg)

class Screen:
    def __init__(self): self.shown = []
    def show(self, big, small='', conf=0.0, bangla=None): self.shown.append((big, small))

def fresh(screen=True):
    S.State.screen = Screen() if screen else None; S.State.last_word = None; S.State.stopping = False; S.State.screen_lock = threading.Lock()
    return S.FrameHub()

# 1. watch_address: follows the address, draws only on a change, never over a word, ends with the server
hub = fresh(); seq = iter(['', '10.42.0.1', '10.42.0.1', '10.42.0.1', '192.168.0.9']); last = ['']
def get():
    last[0] = next(seq, last[0]); return last[0]
t = threading.Thread(target=S.watch_address, args=(hub, 8080, ''), kwargs={'period': 0.05, 'get': get}, daemon=True); t.start()
time.sleep(0.6); hub.done = True; t.join(2)
check(not t.is_alive(), 'watch_address did not end when the server did')
check(S.State.screen.shown == [('Open on phone', '10.42.0.1:8080'), ('Open on phone', '192.168.0.9:8080')], f'address redraws {S.State.screen.shown}')

hub = fresh(); S.State.last_word = {'label': 'x'}; seq = iter(['10.42.0.1']); last = ['']
t = threading.Thread(target=S.watch_address, args=(hub, 8080, ''), kwargs={'period': 0.05, 'get': get}, daemon=True); t.start()
time.sleep(0.3); hub.done = True; t.join(2)
check(S.State.screen.shown == [], f'a word was on the screen and was overdrawn: {S.State.screen.shown}')

hub = fresh(); seq = iter(['1.2.3.4']); last = ['']                      # the address goes away again: the line says so
t = threading.Thread(target=S.watch_address, args=(hub, 8080, '1.2.3.4'), kwargs={'period': 0.05, 'get': lambda: ''}, daemon=True); t.start()
time.sleep(0.3); hub.done = True; t.join(2)
check(S.State.screen.shown == [('Open on phone', 'no network address yet')], f'address lost: {S.State.screen.shown}')

hub = fresh(); S.State.stopping = True                                    # goodbye already shown: no more drawing, and the thread ends
t = threading.Thread(target=S.watch_address, args=(hub, 8080, ''), kwargs={'period': 0.05, 'get': lambda: '9.9.9.9'}, daemon=True); t.start(); t.join(2)
check(not t.is_alive() and S.State.screen.shown == [], 'watch_address must stay quiet once the server is stopping')

hub = fresh(screen=False); seq = iter(['5.5.5.5']); last = ['']          # no OLED at all: no crash
t = threading.Thread(target=S.watch_address, args=(hub, 8080, ''), kwargs={'period': 0.05, 'get': get}, daemon=True); t.start()
time.sleep(0.3); hub.done = True; t.join(2); check(not t.is_alive(), 'watch_address without a screen')

hub = fresh()                                                             # a display error is reported, the loop goes on
class Bad(Screen):
    def show(self, *a, **k): raise OSError('i2c gone')
S.State.screen = Bad(); seq = iter(['6.6.6.6', '7.7.7.7']); last = ['']
t = threading.Thread(target=S.watch_address, args=(hub, 8080, ''), kwargs={'period': 0.05, 'get': get}, daemon=True); t.start()
time.sleep(0.4); alive = t.is_alive(); hub.done = True; t.join(2); check(alive, 'a failing display must not end watch_address')

# 2. run_guarded in this process: a normal return and a stop in progress never exit; a failure while the server runs does (tested in a driver below)
hub = fresh(); S.run_guarded(hub, lambda: None); check(S.State.screen.shown == [], 'normal return drew something')
hub = fresh(); hub.done = True
real_exit = S.os._exit; S.os._exit = lambda c: (_ for _ in ()).throw(AssertionError('exit during shutdown'))
try:
    def boom(): raise RuntimeError('camera closed while stopping')
    S.run_guarded(hub, boom); check(S.State.screen.shown == [], 'drew while the server was stopping')
finally:
    S.os._exit = real_exit

# 3. real main() in its own process
DRIVER = textwrap.dedent('''
    import sys, types, signal, threading, json, http.client, time
    sys.path.insert(0, {off!r})
    import pi_web_server as S
    class Dev: persist = False
    class FakeScreen:
        def __init__(self, addr, rotate): self.dev = Dev()
        def show(self, big, small='', conf=0.0, bangla=None): print('SHOW', json.dumps([big, small]), flush=True)
        def enable_bangla(self, p): return False, 'test'
    mod = types.ModuleType('live_static_demo'); mod.OledScreen = FakeScreen; sys.modules['live_static_demo'] = mod
    S.system_stopping = lambda: None
    sys.argv = ['pi_web_server.py', '--root', {root!r}, '--source-dir', {empty!r}, '--port', '{port}', '--oled']
    {body}
    S.main()
    print('MAIN RETURNED', flush=True)
''')
root = OFF / 'web_dist'; empty = tempfile.mkdtemp()
def run_driver(body, port):
    src = DRIVER.format(off=str(OFF), root=str(root), empty=empty, port=port, body=textwrap.dedent(body).strip())
    f = Path(tempfile.mkdtemp()) / 'driver.py'; f.write_text(src, encoding='utf-8')
    try:
        pr = subprocess.run([sys.executable, '-u', str(f)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=20)
    except subprocess.TimeoutExpired as e:                    # the program neither exited nor stopped: report it as a failure, not a crash
        out = (e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
        return None, [json.loads(l[5:]) for l in out.splitlines() if l.startswith('SHOW ')], out + '\n(timed out after 20 s)'
    shows = [json.loads(l[5:]) for l in pr.stdout.splitlines() if l.startswith('SHOW ')]
    return pr.returncode, shows, pr.stdout + pr.stderr

# 3a. the camera cannot be opened
rc, shows, out = run_driver('''
    def no_camera(hub, a): raise RuntimeError('Failed to acquire camera')
    S.run_camera = no_camera
    S.get_ip = lambda: '10.42.0.1'
    S.sys.argv = [x for x in S.sys.argv if x not in ('--source-dir', {empty!r})]
'''.replace('{empty!r}', repr(empty)), 8921)
check(rc == 1, f'camera failure: exit code {rc}, want 1: {out[-300:]}')
check(shows and shows[-1] == ['Camera error', 'restarting'], f'camera failure: last OLED message {shows[-1:] }')
check('camera/source failed (RuntimeError: Failed to acquire camera)' in out and 'MAIN RETURNED' not in out, f'camera failure log: {out[-300:]}')
check(['Ready', 'waiting for phone'] in shows, f'camera failure: the OLED never said Ready: {shows}')

# 3b. network arrives late, address changes, then a word, then another change; the word must stay
rc, shows, out = run_driver('''
    state = {{'phase': 0}}
    def fake_ip():
        return {{0: '', 1: '10.42.0.1', 2: '192.168.0.5'}}[state['phase']]
    S.get_ip = fake_ip
    orig = S.watch_address
    S.watch_address = lambda hub, port, shown, **k: orig(hub, port, shown, period=0.1)
    def script():
        time.sleep(1.0); state['phase'] = 1
        time.sleep(1.0)
        c = http.client.HTTPConnection('127.0.0.1', {port}, timeout=10)
        c.request('POST', '/word', json.dumps({{'label': 'hello', 'kind': 'static', 'conf': 0.9, 'idx': 0}}).encode()); c.getresponse().read(); c.close()
        state['phase'] = 2
        time.sleep(1.0); signal.raise_signal(signal.SIGTERM)
    threading.Thread(target=script, daemon=True).start()
'''.replace('{port}', '8923').replace('{{', '{').replace('}}', '}'), 8923)
want = [['Ready', 'waiting for phone'], ['Open on phone', 'no network address yet'], ['Open on phone', '10.42.0.1:8923'], ['hello', 'static 90%'], ['Stopped', '']]
check(rc == 0 and shows == want, f'late network: exit {rc}, OLED {shows}, want {want}: {out[-300:]}')

# 4. the boot service file
unit_path = OFF / 'deploy' / 'bdsl-server.service'
check(unit_path.is_file(), 'deploy/bdsl-server.service is missing')
if unit_path.is_file():
    raw = unit_path.read_text(encoding='utf-8')
    check('\r' not in raw, 'CR in the unit file (systemd on the Pi wants LF)')
    cp = configparser.ConfigParser(strict=False, interpolation=None); cp.optionxform = str; cp.read_string(raw)
    check({'Unit', 'Service', 'Install'} <= set(cp.sections()), f'sections {cp.sections()}')
    svc = dict(cp['Service']) if 'Service' in cp else {}
    ex = svc.get('ExecStart', '')
    check(ex.startswith('/home/hanaf1bro/bdsl-env/bin/python -u pi_web_server.py '), f'ExecStart {ex!r}')
    h = subprocess.run([sys.executable, str(OFF / 'pi_web_server.py'), '--help'], capture_output=True, text=True, encoding='utf-8').stdout
    opts = re.findall(r'--[a-z0-9-]+', ex)
    check(opts and all(o in h for o in opts), f'unknown options in ExecStart: {[o for o in opts if o not in h]}')
    check('--oled' in opts and '--rotate180' in opts, 'ExecStart must enable the OLED and the 180 degree camera flip')
    check('--speaker' not in opts, 'the speaker is parked: it must not be in the service')
    check(svc.get('WorkingDirectory') == '/home/hanaf1bro/bdsl' and svc.get('User') == 'hanaf1bro', f'user/directory {svc.get("WorkingDirectory")} {svc.get("User")}')
    check(svc.get('Restart') == 'on-failure' and 'multi-user.target' in dict(cp['Install']).get('WantedBy', ''), 'restart / install target')
    check('network-online.target' in dict(cp['Unit']).get('After', ''), 'must start after the network is up')
    check(all(not l.startswith(' ') for l in raw.splitlines()), 'indented line in the unit file (continuation lines are not used here)')

import shutil; shutil.rmtree(empty, ignore_errors=True)
print('boot tests:', 'ALL PASS' if not fails else f'{len(fails)} FAIL')
sys.exit(1 if fails else 0)
