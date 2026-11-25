#!/usr/bin/env python3
"""Latency of the four candidate .tflite files on THIS machine.
Random same-shape input: dense TFLite kernels do the same work whatever the values are,
so this isolates the interpreter cost (MediaPipe is measured separately by bench_pipeline.py)."""
import argparse, json, platform, subprocess, time
import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # last-resort fallback only (see the plan)
    from tflite_runtime.interpreter import Interpreter

MODELS = ['static_mlp_int8', 'static_mlp_dynamic_range',
          'dynamic_transformer_distilled_int8', 'dynamic_transformer_distilled_dynamic_range']


def vcgencmd(*args):
    try:
        return subprocess.check_output(['vcgencmd', *args], text=True, timeout=5).strip()
    except Exception:
        return None                     # not a Pi (e.g. dev laptop) -- fine


def board_state():
    return {'temp': vcgencmd('measure_temp'), 'throttled': vcgencmd('get_throttled'),
            'arm_clock': vcgencmd('measure_clock', 'arm')}


def random_input(detail, rng):
    if detail['dtype'] == np.int8:
        return rng.integers(-128, 128, size=detail['shape'], dtype=np.int8)
    return rng.standard_normal(detail['shape']).astype(detail['dtype'])


def bench(path, threads, runs, warmup, rng):
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x = random_input(i, rng)
    it.set_tensor(i['index'], x)
    t0 = time.perf_counter(); it.invoke(); first_ms = (time.perf_counter() - t0) * 1000
    for _ in range(warmup):
        it.set_tensor(i['index'], x); it.invoke()
    lat = []
    for _ in range(runs):
        t0 = time.perf_counter()
        it.set_tensor(i['index'], x); it.invoke(); it.get_tensor(o['index'])
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    return {'first_invoke_ms': first_ms, 'mean_ms': lat.mean(), 'p50_ms': np.percentile(lat, 50),
            'p95_ms': np.percentile(lat, 95), 'p99_ms': np.percentile(lat, 99),
            'std_ms': lat.std(), 'min_ms': lat.min(), 'max_ms': lat.max()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models-dir', default='models')
    ap.add_argument('--runs', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4])
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    out = {'host': platform.node(), 'machine': platform.machine(), 'before': board_state(), 'results': []}
    print(f"{'model':<46}{'thr':>4}{'first':>9}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}   (ms)")
    for name in MODELS:
        for t in a.threads:
            r = bench(f'{a.models_dir}/{name}.tflite', t, a.runs, a.warmup, rng)
            out['results'].append({'model': name, 'threads': t, **r})
            print(f"{name:<46}{t:>4}{r['first_invoke_ms']:>9.2f}{r['mean_ms']:>9.2f}"
                  f"{r['p50_ms']:>9.2f}{r['p95_ms']:>9.2f}{r['p99_ms']:>9.2f}")
    out['after'] = board_state()
    fn = f"bench_models_{platform.node()}.json"
    json.dump(out, open(fn, 'w'), indent=2, default=float)
    print('board state before:', out['before']); print('board state after :', out['after']); print('saved', fn)
