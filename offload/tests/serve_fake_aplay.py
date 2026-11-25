"""Test stand-in for the Pi's speaker: runs pi_web_server.py exactly as given on the command line, but `aplay` is replaced by a logger.
Every clip the server would play is appended (file name only) to the file named by the environment variable FAKE_APLAY_LOG.
Used by e2e_browser.py --pi-speaker (run it with --volume 1.0, so the file played is the original NNN.wav and not a scaled temporary copy)."""
import os, runpy, shutil, subprocess, sys

LOG = os.environ['FAKE_APLAY_LOG']
OFF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_popen, _which = subprocess.Popen, shutil.which


class Done:
    """An aplay that has already finished."""
    def poll(self): return 0
    def terminate(self): pass
    def kill(self): pass
    def wait(self, timeout=None): return 0


def popen(args, *a, **kw):
    if args and args[0] == 'aplay':
        with open(LOG, 'a') as f:
            f.write(os.path.basename(args[-1]) + '\n')
        return Done()
    return _popen(args, *a, **kw)


subprocess.Popen = popen
shutil.which = lambda name, *a, **kw: '/usr/bin/aplay' if name == 'aplay' else _which(name, *a, **kw)
sys.argv[0] = os.path.join(OFF, 'pi_web_server.py')
runpy.run_path(sys.argv[0], run_name='__main__')
