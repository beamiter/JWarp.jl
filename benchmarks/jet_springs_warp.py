"""NVIDIA Warp reference for jet_springs.jl. Pass --cuda for the first CUDA device."""

import argparse
import statistics
import time
from typing import Any

import numpy as np
import warp as wp

SLOTS = (wp.vec3, wp.vec3)
DIRECTIONAL = wp.JetSpace(SLOTS, width=1)
GRADIENT = wp.JetSpace(SLOTS)
HESSIAN = wp.JetSpace2(SLOTS)


@wp.func
def spring_energy(x: Any, y: Any):
    extension = wp.length(x - y) - 1.125
    return 1.25 * extension * extension


@wp.kernel(enable_backward=False)
def directional(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array2d[float]):
    i = wp.tid()
    x, y = DIRECTIONAL.directional(a[i], b[i], wp.vec3(0.5, -0.25, 1.0), wp.vec3(-0.25, 0.25, 0.5))
    f = spring_energy(x, y)
    out[i, 0] = f.value
    out[i, 1] = f.grad[0]


@wp.kernel(enable_backward=False)
def gradient(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array2d[float]):
    i = wp.tid()
    x, y = GRADIENT.seed(a[i], b[i])
    f = spring_energy(x, y)
    out[i, 0] = f.value
    for j in range(6):
        out[i, 1 + j] = f.grad[j]


@wp.kernel(enable_backward=False)
def hessian(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array2d[float]):
    i = wp.tid()
    x, y = HESSIAN.seed(a[i], b[i])
    f = spring_energy(x, y)
    out[i, 0] = f.value
    for j in range(6):
        out[i, 1 + j] = f.grad[j]
        for k in range(6):
            out[i, 7 + 6 * j + k] = f.hess[j, k]


def spring_error(out, x, y):
    delta = x - y
    r = np.linalg.norm(delta, axis=1)
    unit = delta / r[:, None]
    g = (2.5 * (r - 1.125))[:, None] * unit
    ref = np.empty_like(out, dtype=np.float64)
    ref[:, 0] = 1.25 * (r - 1.125) ** 2
    if out.shape[1] == 2:
        ref[:, 1] = g @ np.array([0.75, -0.5, 0.5])
    else:
        ref[:, 1:4], ref[:, 4:7] = g, -g
        if out.shape[1] == 43:
            a = (1.125 / r)[:, None, None]
            h = 2.5 * ((1.0 - a) * np.eye(3) + a * unit[:, :, None] * unit[:, None, :])
            blocks = ref[:, 7:].reshape(-1, 6, 6)
            blocks[:, :3, :3] = blocks[:, 3:, 3:] = h
            blocks[:, :3, 3:] = blocks[:, 3:, :3] = -h
    return np.max(np.abs(out - ref))


def benchmark_springs(device, count, repeats):
    i = np.arange(count)
    x = np.column_stack(((13 * i + 3) % 113 - 56, (17 * i + 7) % 127 - 63, (5 * i + 1) % 103 - 51)) / 128
    y = x + np.column_stack((19 * i % 97 + 96, (7 * i + 11) % 109 - 54, (23 * i + 13) % 101 - 50)) / 128
    inputs = [wp.array(p, dtype=wp.vec3, device=device) for p in (x, y)]
    print(f"backend={device}  springs={count}  repeats={repeats}")
    for kernel, name, rows in ((directional, "directional", 2), (gradient, "gradient", 7), (hessian, "Hessian", 43)):
        out = wp.empty((count, rows), dtype=float, device=device)

        def step():
            wp.launch(kernel, count, inputs=inputs, outputs=[out], device=device, block_dim=128)

        for _ in range(2):
            step()
            wp.synchronize_device(device)
        samples = []
        for _ in range(7):
            start = time.perf_counter()
            for _ in range(repeats):
                step()
            wp.synchronize_device(device)
            samples.append(1.0e6 * (time.perf_counter() - start) / repeats)
        print(f"{name:19s}median_us={statistics.median(samples):.2f}")
        error = spring_error(out.numpy(), x, y)
        print(f"  max_abs_error={error}", flush=True)
        assert error < 1.0e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    wp.init()
    backend = wp.get_device("cuda:0" if args.cuda else "cpu")
    benchmark_springs(backend, 1024, 128)
    benchmark_springs(backend, 65536, 16)
