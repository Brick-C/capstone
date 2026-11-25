"""Opens /stream directly in headless Chrome (what 'open http://<pi-ip>:8080/stream in a laptop browser' does) and checks that real frames are painted."""
import subprocess, sys, time, os, numpy as np, cv2
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__)); OFF = os.path.dirname(HERE); frames = os.path.join(HERE, '_e2e', 't0')
srv = subprocess.Popen([sys.executable, '-u', os.path.join(OFF, 'pi_web_server.py'), '--root', os.path.join(OFF, 'web_dist'), '--source-dir', frames, '--fps', '30', '--port', '8895', '--wait-client', '20'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
try:
    with sync_playwright() as p:
        br = p.chromium.launch(channel='chrome', headless=True); pg = br.new_page(viewport={'width': 700, 'height': 420})
        try: pg.goto('http://127.0.0.1:8895/stream', wait_until='commit')
        except Exception as e: print('goto:', str(e)[:80])
        time.sleep(2.0); shots = []
        for _ in range(8):
            shots.append(cv2.imdecode(np.frombuffer(pg.screenshot(), np.uint8), cv2.IMREAD_COLOR)); time.sleep(0.4)
        d = [float(np.abs(x.astype(int) - y.astype(int)).mean()) for x, y in zip(shots, shots[1:])]
        a = shots[0]
        print('mean brightness', round(float(a.mean()), 1), '| mean abs difference between consecutive screenshots (0.4 s apart):', [round(x, 2) for x in d], '| video moving:', bool(max(d) > 0.5))
        cv2.imwrite(os.path.join(HERE, '_e2e', 'stream_view.png'), a); br.close()
finally:
    srv.terminate()
