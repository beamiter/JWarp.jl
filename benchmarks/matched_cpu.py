"""Time resident particle integration under pinned Warp on a single CPU."""
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import warp as wp

# Reuse the exact validated reference kernels.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from warp_cpu import step32, step64  # noqa: E402

SAMPLES = 15


def measure(n, repeats, dtype, label, vector, kernel):
    dt = 1 / 64
    initial_p = np.array([1, -2, 3], dtype=dtype)
    initial_v = np.array([2, -1, 0], dtype=dtype)
    acceleration = np.array([1, 2, -1], dtype=dtype)
    p, v, a = [wp.array(np.tile(x, (n, 1)), dtype=vector, device="cpu")
               for x in (initial_p, initial_v, acceleration)]
    args = [p, v, a, dt]
    with redirect_stdout(sys.stderr):
        wp.launch(kernel, dim=n, inputs=args, device="cpu")
    p_view, v_view = p.numpy(), v.numpy()  # CPU arrays expose shared storage.
    expected_p = (initial_p + initial_v * (repeats * dt)
                  + acceleration * (repeats * (repeats + 1) / 2 * dt * dt))
    expected_v = initial_v + acceleration * (repeats * dt)
    elapsed = []
    for _ in range(SAMPLES):
        p_view[:] = initial_p
        v_view[:] = initial_v
        start = perf_counter_ns()
        for _ in range(repeats):
            wp.launch(kernel, dim=n, inputs=args, device="cpu")
        wp.synchronize_device("cpu")
        elapsed.append((perf_counter_ns() - start) / (1000 * repeats))
        if not (np.all(p_view == expected_p) and np.all(v_view == expected_v)):
            raise RuntimeError("incorrect result")
    print(f"{label},{n},{repeats},{SAMPLES},{median(elapsed)},"
          f"{min(elapsed)},{max(elapsed)}")


def main():
    if wp.__version__ != "1.19.0":
        raise SystemExit(f"Expected NVIDIA Warp 1.19.0, got {wp.__version__}")
    wp.config.quiet = True
    with tempfile.TemporaryDirectory() as cache:
        wp.config.kernel_cache_dir = cache
        with redirect_stdout(sys.stderr):
            wp.init()
        print(f"# Warp {wp.__version__}, NumPy {np.__version__}, device=cpu")
        print("dtype,particles,steps_per_sample,samples,median_us,min_us,max_us")
        for args in ((np.float32, "Float32", wp.vec3f, step32),
                     (np.float64, "Float64", wp.vec3d, step64)):
            for n, repeats in ((255, 128), (256, 128), (257, 128),
                               (65536, 8), (1000000, 3)):
                measure(n, repeats, *args)


if __name__ == "__main__":
    main()
