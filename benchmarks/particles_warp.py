"""NVIDIA Warp reference workload matching particles_cuda.jl."""

import argparse
import statistics
import tempfile
import time

import numpy as np
import warp as wp

SAMPLES = 7
H = 1.0 / 1024
DEVICE = "cuda:0"


@wp.kernel
def step_aos(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()
    u = v[i] + a[i] * dt
    v[i] = u
    x[i] = x[i] + u * dt


@wp.kernel
def step_soa(
    x: wp.array(dtype=float),
    y: wp.array(dtype=float),
    z: wp.array(dtype=float),
    vx: wp.array(dtype=float),
    vy: wp.array(dtype=float),
    vz: wp.array(dtype=float),
    ax: wp.array(dtype=float),
    ay: wp.array(dtype=float),
    az: wp.array(dtype=float),
    dt: float,
):
    i = wp.tid()
    u = vx[i] + ax[i] * dt
    w = vy[i] + ay[i] * dt
    r = vz[i] + az[i] * dt
    vx[i] = u
    vy[i] = w
    vz[i] = r
    x[i] = x[i] + u * dt
    y[i] = y[i] + w * dt
    z[i] = z[i] + r * dt


def measure(layout):
    if layout == "aos":
        kernel = step_aos
        args = [
            wp.full(COUNT, wp.vec3(*v), dtype=wp.vec3, device=DEVICE)
            for v in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)]
        ]
    else:
        kernel = step_soa
        args = [
            wp.full(COUNT, value, dtype=float, device=DEVICE)
            for value in (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
        ]
    args.append(H)
    wp.synchronize_device(DEVICE)
    start = time.perf_counter()
    wp.launch(kernel, COUNT, inputs=args, device=DEVICE, block_dim=256)
    wp.synchronize_device(DEVICE)
    first = time.perf_counter() - start
    times = []
    for _ in range(SAMPLES):
        start = time.perf_counter()
        for _ in range(STEPS):
            wp.launch(kernel, COUNT, inputs=args, device=DEVICE, block_dim=256)
        wp.synchronize_device(DEVICE)
        times.append(time.perf_counter() - start)
    steps = 1 + SAMPLES * STEPS
    if layout == "aos":
        x, v = (a[0:1].numpy()[0] for a in args[:2])
    else:
        x = [a[0:1].numpy()[0] for a in args[:3]]
        v = [a[0:1].numpy()[0] for a in args[3:6]]
    np.testing.assert_array_equal(x, [steps * H, -steps * (steps + 1) * H**2 / 2, 0.0])
    np.testing.assert_array_equal(v, [1.0, -steps * H, 0.0])
    median = statistics.median(times)
    rate = COUNT * STEPS / median
    print(
        f"{layout}   first_ms={first * 1e3:.3f}   warm_us_per_step={median * 1e6 / STEPS:.3f}"
        f"   Gupdates/s={rate / 1e9:.3f}   logical_GB/s={60 * rate / 1e9:.1f}"
    )


def main():
    wp.init()
    print(f"warp-lang {wp.__version__}   {wp.get_device(DEVICE).name}")
    print(f"{COUNT} particles, {SAMPLES} batches of {STEPS} steps")
    measure("aos")
    measure("soa")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="measure queued launches on 16 particles")
    parser.add_argument("--fresh-cache", action="store_true", help="use an empty temporary kernel cache")
    options = parser.parse_args()
    COUNT, STEPS = (16, 512) if options.small else (2**22, 64)
    if options.fresh_cache:
        with tempfile.TemporaryDirectory() as cache:
            wp.config.kernel_cache_dir = cache
            main()
    else:
        main()
