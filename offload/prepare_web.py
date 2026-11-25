"""Builds web_dist/ : everything the Pi has to serve to the phone (page, bundled client, wasm runtimes, models, labels, audio, font).
Run on the laptop (needs Node.js and internet for the first run), then copy web_dist/ to the Pi.

  python prepare_web.py --project C:/Projects/copy-capstone --out web_dist

What goes into web_dist/models:
  - hand_landmarker.task and pose_landmarker_lite.task, downloaded from Google's model storage (the same four networks as the legacy
    Hands / Pose-lite models; checked bit-identical on random inputs)
  - static_mlp_dynamic_range_fixedbatch.tflite and dynamic_transformer_distilled_dynamic_range_fixedbatch.tflite: COPIES of your two
    dynamic_range models in which only the 4-byte 'dynamic batch' markers (-1 -> 1) are changed, because the browser runtime cannot
    load a dynamic batch dimension. Weights and operations are untouched; outputs are bit-identical to the originals in Python.
    (The int8 models cannot be used in the browser: LiteRT.js has no int8 tensors, and tfjs-tflite gives different outputs on the
    transformer.) Your original files are only read, never modified."""
import argparse, os, shutil, struct, subprocess, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {'hand_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
         'pose_landmarker_lite.task': 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'}


def run(cmd, cwd):
    print('>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, shell=(os.name == 'nt'))


def fix_batch(src, dst):
    """Copy of a .tflite with every shape_signature entry of -1 replaced by the tensor's real size (only those 4-byte values change)."""
    from tflite.Model import Model
    buf = bytearray(Path(src).read_bytes())
    m = Model.GetRootAsModel(buf, 0)
    n = 0
    for si in range(m.SubgraphsLength()):
        sg = m.Subgraphs(si)
        for ti in range(sg.TensorsLength()):
            t = sg.Tensors(ti)
            if not t.ShapeSignatureLength():
                continue
            start = t._tab.Vector(t._tab.Offset(18))                   # Tensor.shape_signature
            for k in range(t.ShapeSignatureLength()):
                if struct.unpack_from('<i', buf, start + 4 * k)[0] < 0:
                    struct.pack_into('<i', buf, start + 4 * k, t.Shape(k)); n += 1
    Path(dst).write_bytes(bytes(buf))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True, help='folder with models/tflite, metadata, audio, fonts (copy-capstone)')
    ap.add_argument('--out', default=str(HERE / 'web_dist'))
    ap.add_argument('--skip-npm', action='store_true')
    a = ap.parse_args()
    project, out = Path(a.project), Path(a.out)
    for sub in ('models', 'meta', 'audio', 'fonts', 'wasm/mediapipe', 'wasm/litert'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if not a.skip_npm:
        run(['npm', 'install', '--no-audit', '--no-fund'], HERE)
    run(['npx', 'esbuild', 'src/app.js', '--bundle', '--format=esm', '--minify', f'--outfile={out / "app.js"}'], HERE)
    run(['npx', 'esbuild', 'src/detector_worker.js', '--bundle', '--format=iife', '--minify', f'--outfile={out / "detector_worker.js"}'], HERE)   # classic worker: MediaPipe loads its wasm loader with importScripts
    shutil.copy(HERE / 'web' / 'index.html', out / 'index.html')

    nm = HERE / 'node_modules'
    for f in ('vision_wasm_internal.js', 'vision_wasm_internal.wasm', 'vision_wasm_nosimd_internal.js', 'vision_wasm_nosimd_internal.wasm'):
        shutil.copy(nm / '@mediapipe/tasks-vision/wasm' / f, out / 'wasm/mediapipe' / f)
    for f in ('litert_wasm_internal.js', 'litert_wasm_internal.wasm', 'litert_wasm_compat_internal.js', 'litert_wasm_compat_internal.wasm'):
        shutil.copy(nm / '@litertjs/core/wasm' / f, out / 'wasm/litert' / f)

    cache = HERE / 'assets'; cache.mkdir(exist_ok=True)
    for name, url in TASKS.items():
        if not (cache / name).exists():
            print('downloading', url, flush=True); urllib.request.urlretrieve(url, cache / name)
        shutil.copy(cache / name, out / 'models' / name)
    tfl = project / 'models' / 'tflite'
    for name in ('static_mlp_dynamic_range', 'dynamic_transformer_distilled_dynamic_range'):
        n = fix_batch(tfl / f'{name}.tflite', out / 'models' / f'{name}_fixedbatch.tflite')
        print(f'{name}: {n} batch markers fixed')
    for f in ('static_index_to_label', 'static_index_to_bangla', 'dynamic_index_to_label', 'dynamic_index_to_bangla'):
        shutil.copy(project / 'metadata' / f'{f}.json', out / 'meta' / f'{f}.json')
    for f in sorted((project / 'audio').glob('*.wav')):
        shutil.copy(f, out / 'audio' / f.name)
    shutil.copy(project / 'fonts' / 'NotoSansBengali-Regular.ttf', out / 'fonts' / 'NotoSansBengali-Regular.ttf')
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6
    print(f'done: {out} ({size:.0f} MB, {sum(1 for p in out.rglob("*") if p.is_file())} files)')


if __name__ == '__main__':
    main()
