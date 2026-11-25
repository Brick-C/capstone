#!/usr/bin/env python3
"""Speaker check for the Pi + MAX98357A amplifier + small speaker. Plays a few of the pre-recorded word clips, QUIETLY by default.
Do NOT use `speaker-test` (it plays a full-scale tone, far above a 0.5 W speaker's rating); these word clips average about -22 dBFS.

  python speaker_test.py --device plughw:CARD=sndrpihifiberry,DEV=0                 # 3 clips at volume 0.3
  python speaker_test.py --device plughw:CARD=sndrpihifiberry,DEV=0 --volume 0.6    # raise it step by step

Find the exact device name with:  aplay -l   (look for a card with 'hifiberry' in it) and  aplay -L | grep -i hifiberry"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_static_demo import Speaker

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='default')
ap.add_argument('--audio-dir', default='audio')
ap.add_argument('--volume', type=float, default=0.3)
ap.add_argument('--ids', type=int, nargs='*', default=[0, 12, 29], help='clip numbers (static class indexes): 0 opekhha_koro, 12 ota(sheta), 29 ghori')
a = ap.parse_args()
if not 0 < a.volume <= 1:
    sys.exit('--volume must be between 0 and 1')
sp = Speaker(a.audio_dir, a.device, a.volume)
for i in a.ids:
    print(f'playing clip {i:03d} at volume {a.volume} on {a.device} ...', flush=True)
    if not sp.say(i):
        sys.exit('could not start playback (see the message above); check aplay -l and the device name')
    sp.proc.wait()
    print(f'   aplay finished with exit code {sp.proc.returncode} (0 = ok)', flush=True)
    time.sleep(0.5)
