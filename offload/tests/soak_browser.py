"""Does the page get slower or bigger over time? Streams a looping clip into the real page in headless Chrome for several minutes and samples
the page's own per-frame time, frames processed, and the total memory of all Chrome processes (psutil).

  python soak_browser.py <minutes> [query]        e.g.  python soak_browser.py 5 workers=1
"""
import os, subprocess, sys, time
import psutil
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__)); OFF = os.path.dirname(HERE); frames = os.path.join(HERE, '_e2e', 't0')
MIN = float(sys.argv[1]); QUERY = sys.argv[2] if len(sys.argv) > 2 else ''
if not os.path.isdir(frames): sys.exit('run e2e_browser.py once first (it writes the frames)')
srv = subprocess.Popen([sys.executable, '-u', os.path.join(OFF, 'pi_web_server.py'), '--root', os.path.join(OFF, 'web_dist'), '--source-dir', frames, '--fps', '30',
                        '--speed', '0.25', '--port', '8896', '--wait-client', '60'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
try:
    with sync_playwright() as p:
        br = p.chromium.launch(channel='chrome', headless=True); pg = br.new_page(); pg.set_default_timeout(120000)
        pg.goto(f'http://127.0.0.1:8896/?{QUERY}'); pg.click('#start'); pg.wait_for_function('window.__app.ready === true')
        # all chrome processes that exist now belong to this test (the machine may also run the user's own Chrome: only count those started in the last 10 minutes)
        t_test = time.time()
        def chrome_rss():
            tot = 0
            for q in psutil.process_iter(['name', 'create_time', 'memory_info']):
                try:
                    if q.info['name'] and 'chrome' in q.info['name'].lower() and q.info['create_time'] > t_test - 120: tot += q.info['memory_info'].rss
                except Exception: pass
            return tot / 2**20
        print(f"{'min':>5} {'processed':>9} {'ms/frame':>9} {'hands':>6} {'pose':>5} {'chrome MiB':>11} {'events':>7}", flush=True)
        t0 = time.time(); nxt = 0
        while time.time() - t0 < MIN * 60:
            time.sleep(max(0, nxt - (time.time() - t0))); nxt += 30
            a = pg.evaluate('({p: window.__app.processed, ms: window.__app.msFrame, h: window.__app.msHands, po: window.__app.msPose, e: window.__events.length, err: window.__app.error})')
            print(f"{(time.time() - t0) / 60:5.1f} {a['p']:9d} {a['ms']:9.1f} {a['h']:6.1f} {a['po']:5.1f} {chrome_rss():11.0f} {a['e']:7d}" + (f"  ERROR {a['err'][:80]}" if a['err'] else ''), flush=True)
        br.close()
finally:
    srv.terminate()
