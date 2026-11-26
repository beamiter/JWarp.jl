"""Compare JWarp and NVIDIA Warp 1.19.0 semi-implicit Euler on CPU."""
import argparse
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import warp as wp


@wp.kernel
def step32(p: wp.array(dtype=wp.vec3f), v: wp.array(dtype=wp.vec3f),
           a: wp.array(dtype=wp.vec3f), dt: wp.float32):
    i = wp.tid()
    next_v = v[i] + a[i] * dt
    v[i] = next_v
    p[i] = p[i] + next_v * dt


@wp.kernel
def step64(p: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
           a: wp.array(dtype=wp.vec3d), dt: wp.float64):
    i = wp.tid()
    next_v = v[i] + a[i] * dt
    v[i] = next_v
    p[i] = p[i] + next_v * dt


def oracle(values, steps, dt):
    # Independent closed form for constant acceleration.
    p, v, a = np.split(values.astype(np.float64), 3, axis=1)
    return np.hstack((p + steps * dt * v + (steps * (steps + 1) / 2) * dt**2 * a,
                      v + steps * dt * a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia", default="julia")
    args = parser.parse_args()
    if wp.__version__ != "1.19.0":
        raise SystemExit(f"Expected NVIDIA Warp 1.19.0, got {wp.__version__}")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        wp.config.kernel_cache_dir = str(Path(d) / "warp-cache")
        wp.init()
        source = Path(d) / "particles.csv"
        for dtype, jdtype, wptype, kernel, tol in (
            (np.float32, "Float32", wp.vec3f, step32, 2e-6),
            (np.float64, "Float64", wp.vec3d, step64, 1e-13),
        ):
            for n, steps, dt in ((0, 1, 0.125), (1, 1, 0.125), (257, 5, 0.1)):
                dt = dtype(dt)
                indices = np.arange(n * 9, dtype=np.int64).reshape(n, 9)
                values = ((indices * 7 % 23 - 11) / 13).astype(dtype)
                np.savetxt(source, values, delimiter=",", fmt="%.17g")
                julia = subprocess.run(
                    [args.julia, "--startup-file=no", f"--project={root}",
                     str(root / "validation/warp_cpu.jl"), str(source), jdtype,
                     str(steps), str(dt)],
                    capture_output=True, text=True, timeout=180,
                )
                if julia.returncode:
                    raise RuntimeError(julia.stderr)
                actual = (np.loadtxt(io.StringIO(julia.stdout), delimiter=",", ndmin=2)
                          if julia.stdout.strip() else np.empty((0, 6)))
                p, v, a = [wp.array(np.ascontiguousarray(cols), dtype=wptype, device="cpu")
                           for cols in np.split(values, 3, axis=1)]
                if n:
                    for _ in range(steps):
                        wp.launch(kernel, dim=n, inputs=[p, v, a, float(dt)], device="cpu")
                wp.synchronize_device("cpu")
                reference = np.hstack((p.numpy(), v.numpy()))
                expected = oracle(values, steps, float(dt))
                for observed, target in ((actual, reference), (actual, expected),
                                         (reference, expected)):
                    assert observed.shape == target.shape == (n, 6)
                    assert np.isfinite(observed).all()
                    np.testing.assert_allclose(observed, target, rtol=tol, atol=tol)
                print(f"{jdtype}: {n} particles, {steps} steps, CPU matched")

if __name__ == "__main__":
    main()
