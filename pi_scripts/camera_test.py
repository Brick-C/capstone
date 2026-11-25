#!/usr/bin/env python3
"""Camera check for the Pi Zero 2W + Camera Module 3 (IMX708) using picamera2.
Prints: configured size/format, real frames/s, colour order of the array, autofocus state, memory.

  python3 camera_test.py                          # continuous autofocus, 1280x720, 10 s
  python3 camera_test.py --af manual --lens 3.0   # fixed focus at 1/3.0 m = about 33 cm
  python3 camera_test.py --save frame.jpg         # also save one frame (needs cv2 in the interpreter you use)

Format note (picamera2 naming): 'RGB888' gives an array whose channel order is B, G, R -- the same as cv2.VideoCapture,
which is what the live app's 'flip -> resize -> BGR2RGB' preparation expects. Check it yourself: hold something strongly red
in front of the lens; for a BGR-ordered array the channel-2 mean must be the largest."""
import argparse, time


def mem():
    out = {}
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(('VmRSS', 'VmHWM')):
                out[line.split(':')[0]] = int(line.split()[1]) / 1024
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable'):
                out['MemAvailable'] = int(line.split()[1]) / 1024
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--seconds', type=float, default=10)
    ap.add_argument('--af', choices=['continuous', 'manual', 'auto-once'], default='continuous')
    ap.add_argument('--lens', type=float, default=3.0, help='manual focus in dioptres (1 / distance in metres); 0 = infinity')
    ap.add_argument('--save', default=None)
    ap.add_argument('--rotate180', action='store_true', help='camera mounted upside down: hflip + vflip done by the ISP (no CPU cost)')
    a = ap.parse_args()

    print('before import        ', {k: round(v, 1) for k, v in mem().items()})
    import numpy as np
    from picamera2 import Picamera2
    from libcamera import controls, Transform
    print('after import         ', {k: round(v, 1) for k, v in mem().items()})

    cam = Picamera2()
    cfg = cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'},
                                         controls={'FrameRate': a.fps},
                                         transform=Transform(hflip=a.rotate180, vflip=a.rotate180))
    cam.configure(cfg)
    cam.start()
    if a.af == 'continuous':
        cam.set_controls({'AfMode': controls.AfModeEnum.Continuous})
    elif a.af == 'auto-once':                            # one autofocus run on the CENTRE of the frame (where you stand), then hold it
        pw, ph = cam.camera_properties['PixelArraySize']
        cam.set_controls({'AfMode': controls.AfModeEnum.Auto, 'AfMetering': controls.AfMeteringEnum.Windows,
                          'AfWindows': [(pw // 3, ph // 4, pw // 3, ph // 2)]})
        print('autofocus cycle succeeded:', cam.autofocus_cycle())
    else:
        cam.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': a.lens})
    print('configured main      ', cam.camera_configuration()['main'])
    print('sensor mode          ', cam.camera_configuration().get('sensor'))
    time.sleep(1.5)                                      # let exposure / autofocus settle

    n, t0, last = 0, time.perf_counter(), None
    while time.perf_counter() - t0 < a.seconds:
        last = cam.capture_array('main')                 # blocks until the next frame
        n += 1
    dt = time.perf_counter() - t0
    meta = cam.capture_metadata()
    print('after capture loop   ', {k: round(v, 1) for k, v in mem().items()})
    print(f'frames {n} in {dt:.1f} s = {n / dt:.1f} fps | array {last.shape} {last.dtype}')
    means = last.reshape(-1, last.shape[-1]).mean(axis=0)
    print('channel means [0,1,2]', np.round(means[:3], 1), '(for BGR order, a red object makes index 2 the largest)')
    print('AfState / LensPosition / ExposureTime(us):', meta.get('AfState'), meta.get('LensPosition'), meta.get('ExposureTime'))
    if a.save:
        import cv2
        cv2.imwrite(a.save, last[:, :, :3])             # BGR array -> correct colours in the JPEG
        print('saved', a.save)
    cam.stop(); cam.close()
