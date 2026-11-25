"""What pi_web_server.py does when the Pi is shut down (power button -> systemd -> SIGTERM / SIGHUP), on the laptop with a stand-in OLED:
  - the stop signal ends serve_forever() and the cleanup runs (OLED message, exit code 0), also with the real main() in its own process;
  - the OLED says "Shutting down" / "Restarting" / "System stopping" only when systemd says the whole system is stopping, otherwise "Stopped";
  - a shutdown message is marked to stay on the panel (luma would otherwise blank it at exit); a late word cannot overwrite it;
  - a second signal during the cleanup does not cut the cleanup short.
  python test_shutdown.py        (the Pi is not needed; real SIGHUP does not exist on Windows, so there it is only tested through the handler)"""
import json, subprocess, sys, tempfile, textwrap, threading, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent; OFF = HERE.parent
sys.path.insert(0, str(OFF)); sys.path.insert(0, str(OFF.parent / 'pi_scripts'))
import pi_web_server as S

fails = []
def check(c, msg):
    if not c: fails.append(msg); print('FAIL:', msg)

# 1. system_stopping(): what systemd says -> the kind of stop
real_run = subprocess.run
def with_systemctl(jobs, running, boom=False):
    def fake(cmd, **kw):
        if boom: raise FileNotFoundError('systemctl')
        out = jobs if cmd[1] == 'list-jobs' else running
        return types.SimpleNamespace(stdout=out, returncode=0)
    subprocess.run = fake
cases = [
    ('poweroff.target', '147 poweroff.target start waiting\n148 systemd-poweroff.service start waiting\n', 'running\n', 'poweroff'),
    ('halt.target', '5 halt.target start running\n', 'stopping\n', 'poweroff'),
    ('systemd-halt.service only', '9 systemd-halt.service start running\n', 'stopping\n', 'poweroff'),
    ('reboot.target', '321 reboot.target start waiting\n322 systemd-reboot.service start waiting\n', 'stopping\n', 'reboot'),
    ('kexec', '3 systemd-kexec.service start waiting\n', 'stopping\n', 'reboot'),
    ('no job but stopping', '', 'stopping\n', 'stopping'),
    ('nothing happening', '', 'running\n', None),
    ('degraded system, no jobs', 'No jobs running.\n', 'degraded\n', None),
    ('look-alike services', '7 my-poweroff.service start waiting\n8 foo-reboot.service start waiting\n9 halting.service start waiting\n', 'running\n', None),
    ('other jobs only', '41 apt-daily.timer start waiting\n', 'running\n', None),
]
try:
    for name, jobs, running, want in cases:
        with_systemctl(jobs, running); got = S.system_stopping(); check(got == want, f'system_stopping {name}: got {got!r}, want {want!r}')
    with_systemctl('', '', boom=True); check(S.system_stopping() is None, 'systemctl missing/failing must give None')
    def slow(cmd, **kw): raise subprocess.TimeoutExpired(cmd, 2)
    subprocess.run = slow; check(S.system_stopping() is None, 'systemctl timing out must give None')
finally:
    subprocess.run = real_run

# 2. the handler: the first signal raises Stop, a second one during the cleanup does not
S.State.stop_signal = None
try:
    S.on_stop_signal(15, None); check(False, 'first signal did not raise')
except S.Stop:
    pass
check(S.State.stop_signal == 15, 'signal number not remembered')
try:
    S.on_stop_signal(1, None)
except BaseException as e:
    check(False, f'second signal raised {e!r}')
check(S.State.stop_signal == 15, 'second signal replaced the first')
check(not issubclass(S.Stop, Exception), 'Stop must not be caught by `except Exception` handlers in the request threads')
S.State.stop_signal = None

# 3. handlers only from the main thread (tests and servers started in threads must not crash)
res = []
t = threading.Thread(target=lambda: res.append(S.install_stop_handlers())); t.start(); t.join()
check(res == [[]], f'in a thread: {res}')
import signal
old = signal.getsignal(signal.SIGTERM)
try:
    got = S.install_stop_handlers()
    check('SIGTERM' in got and signal.getsignal(signal.SIGTERM) is S.on_stop_signal, f'main thread: {got}')
    if hasattr(signal, 'SIGHUP'): check('SIGHUP' in got and signal.getsignal(signal.SIGHUP) is S.on_stop_signal, 'SIGHUP not handled')
finally:
    signal.signal(signal.SIGTERM, old)

# 4. the real main() as its own process, with a stand-in OLED, a real SIGTERM-style signal and a chosen answer from "systemd"
DRIVER = textwrap.dedent('''
    import sys, types, signal, threading, json, http.client, time
    sys.path.insert(0, {off!r})
    import pi_web_server as S
    calls = []
    class Dev: persist = False
    class FakeScreen:
        def __init__(self, addr, rotate): self.dev = Dev()
        def show(self, big, small='', conf=0.0, bangla=None): calls.append([big, small])
        def enable_bangla(self, p): return False, 'test'
    mod = types.ModuleType('live_static_demo'); mod.OledScreen = FakeScreen; sys.modules['live_static_demo'] = mod
    S.system_stopping = lambda: {kind!r}
    sys.argv = ['pi_web_server.py', '--root', {root!r}, '--source-dir', {empty!r}, '--port', '{port}', '--oled']
    def fire():
        c = http.client.HTTPConnection('127.0.0.1', {port}, timeout=10)
        c.request('POST', '/word', json.dumps({{'label': 'hello', 'kind': 'static', 'conf': 0.9, 'idx': 0}}).encode()); c.getresponse().read(); c.close()
        time.sleep(0.2); signal.raise_signal(signal.SIGTERM)
    threading.Timer(2.0, fire).start()
    S.main()
    print('CALLS', json.dumps(calls)); print('PERSIST', S.State.screen.dev.persist, 'STOPPING', S.State.stopping, 'SIGNAL', S.State.stop_signal)
    # a word arriving after the goodbye (a request thread that was already running) must not draw over it
    srv = S.ThreadingHTTPServer(('127.0.0.1', {port2}), S.make_handler(S.FrameHub(), S.Path({root!r}), types.SimpleNamespace(verbose=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start(); time.sleep(0.3)
    c = http.client.HTTPConnection('127.0.0.1', {port2}, timeout=10)
    c.request('POST', '/word', json.dumps({{'label': 'late', 'kind': 'static', 'conf': 0.9, 'idx': 0}}).encode()); r = c.getresponse(); r.read(); c.close()
    print('LATE', r.status, json.dumps(calls[-1]), len(calls))
''')
root = OFF / 'web_dist'; empty = tempfile.mkdtemp()
def run_driver(kind, port, port2):
    src = DRIVER.format(off=str(OFF), kind=kind, root=str(root), empty=empty, port=port, port2=port2)
    f = Path(tempfile.mkdtemp()) / 'driver.py'; f.write_text(src, encoding='utf-8')
    pr = subprocess.run([sys.executable, '-u', str(f)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
    return pr.returncode, pr.stdout + pr.stderr
for kind, port, want, persist in (('poweroff', 8911, ['Shutting down', 'wait for LED off'], True), ('reboot', 8913, ['Restarting', 'please wait'], True),
                                  ('stopping', 8915, ['System stopping', 'please wait'], True), (None, 8917, ['Stopped', ''], False)):
    rc, out = run_driver(kind, port, port + 1)
    check(rc == 0, f'[{kind}] exit code {rc}: {out[-400:]}')
    m = {l.split(' ', 1)[0]: l.split(' ', 1)[1] for l in out.splitlines() if l.startswith(('CALLS', 'PERSIST', 'LATE'))}
    calls = json.loads(m['CALLS']) if 'CALLS' in m else None
    check(calls is not None and ['hello', 'static 90%'] in calls, f'[{kind}] the word before the signal was not shown: {calls}')
    check(calls is not None and calls[-1] == want, f'[{kind}] last OLED message {calls[-1] if calls else None}, want {want}')
    check(m.get('PERSIST', '').startswith(f'{persist} STOPPING True SIGNAL'), f'[{kind}] persist/stopping: {m.get("PERSIST")}')
    late = m.get('LATE', '').split(' ', 1)
    check(len(late) == 2 and late[0] == '200' and json.loads(late[1].rsplit(' ', 1)[0]) == want and late[1].endswith(f' {len(calls)}'), f'[{kind}] a late word changed the screen or failed: {m.get("LATE")}')
    check(('stop signal' in out) and (('keeps running' in out) == (kind is None)), f'[{kind}] log line missing: {out[-300:]}')

# 5. Ctrl-C style stop (no signal): unchanged behaviour, message "Stopped", display not kept
S.State.screen = types.SimpleNamespace(dev=types.SimpleNamespace(persist=False), shown=[]); S.State.screen.show = lambda b, s='': S.State.screen.shown.append((b, s))
S.State.stop_signal = None; S.State.stopping = False; S.say_goodbye(None)
check(S.State.screen.shown == [('Stopped', '')] and S.State.screen.dev.persist is False, f'plain stop: {S.State.screen.shown} persist {S.State.screen.dev.persist}')
# no OLED configured: nothing happens
S.State.screen = None; S.State.stopping = False; S.say_goodbye('poweroff'); check(S.State.stopping is False, 'say_goodbye without a screen must do nothing')
# a display that fails must not raise out of the cleanup
class Broken:
    dev = types.SimpleNamespace(persist=False)
    def show(self, *a, **k): raise OSError('i2c gone')
S.State.screen = Broken(); S.State.stopping = False
try: S.say_goodbye('poweroff')
except BaseException as e: check(False, f'a broken display raised {e!r}')
# the lock is held by a draw that never ends: the goodbye still goes out after the 1 s wait
S.State.screen = types.SimpleNamespace(dev=types.SimpleNamespace(persist=False), shown=[]); S.State.screen.show = lambda b, s='': S.State.screen.shown.append((b, s))
S.State.stopping = False; S.State.screen_lock = threading.Lock(); S.State.screen_lock.acquire(); t0 = time.time(); S.say_goodbye('poweroff'); dt = time.time() - t0
check(S.State.screen.shown == [('Shutting down', 'wait for LED off')] and 0.9 < dt < 3, f'blocked lock: {S.State.screen.shown} after {dt:.1f}s')

import shutil; shutil.rmtree(empty, ignore_errors=True)
print('shutdown tests:', 'ALL PASS' if not fails else f'{len(fails)} FAIL')
sys.exit(1 if fails else 0)
