"""Regenerate the committed JWarp fixtures using Warp 1.19.0 CPU kernels."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import tempfile

import numpy as np
import warp as wp


@wp.kernel
def contacts(a: wp.array(dtype=wp.vec3f), b: wp.array(dtype=wp.vec3f),
             radii: wp.array(dtype=wp.vec2f), distance: wp.array(dtype=wp.float32),
             normal: wp.array(dtype=wp.vec3f)):
    i = wp.tid()
    delta = b[i] - a[i]
    length = wp.length(delta)
    distance[i] = length - radii[i][0] - radii[i][1]
    if length == 0.0:
        normal[i] = wp.vec3f(1.0, 0.0, 0.0)
    else:
        normal[i] = delta / length


@wp.kernel
def rectangular(output: wp.array2d(dtype=wp.int32)):
    row, col = wp.tid()
    output[row, col] = 100 * (row + 1) + col + 1


def write_fixture(path, records):
    with path.open("w", encoding="ascii", newline="") as f:
        f.write("# NVIDIA Warp 1.19.0 CPU; regenerate with validation/generate_warp_fixtures.py\n")
        csv.writer(f, lineterminator="\n").writerows(records)


def generate(target):
    # Dyadic inputs make the analytic controls exact in Float32.
    # Include overlap (+Y), swapped overlap (-Y), unequal radii separated
    # along +Z, and the explicitly chosen coincident convention.
    values = np.array([
        [0, 0, 0, 0, 0.25, 0, 0.25, 0.25],
        [0, 0.25, 0, 0, 0, 0, 0.25, 0.25],
        [1, 2, 3, 1, 2, 4, 0.125, 0.25],
        [0, 0, 0, 0, 0, 0, 0.125, 0.25],
    ], dtype=np.float32)
    a, b, radii = [
        wp.array(np.ascontiguousarray(values[:, section]), dtype=dtype, device="cpu")
        for section, dtype in ((slice(0, 3), wp.vec3f), (slice(3, 6), wp.vec3f),
                               (slice(6, 8), wp.vec2f))
    ]
    distance = wp.empty(4, dtype=wp.float32, device="cpu")
    normal = wp.empty(4, dtype=wp.vec3f, device="cpu")
    wp.launch(contacts, dim=4, inputs=[a, b, radii, distance, normal], device="cpu")
    wp.synchronize_device("cpu")
    actual = np.column_stack((distance.numpy(), normal.numpy()))
    np.testing.assert_array_equal(actual, [
        [-0.25, 0, 1, 0], [-0.25, 0, -1, 0], [0.625, 0, 0, 1], [-0.375, 1, 0, 0],
    ])
    write_fixture(target / "warp_cpu_contacts.csv", np.column_stack((values, actual)))

    shape = wp.empty((3, 5), dtype=wp.int32, device="cpu")
    wp.launch(rectangular, dim=(3, 5), inputs=[shape], device="cpu")
    wp.synchronize_device("cpu")
    shape = shape.numpy()
    np.testing.assert_array_equal(shape, 100 * np.arange(1, 4)[:, None] + np.arange(1, 6))
    write_fixture(target / "warp_cpu_shape.csv", [
        (row + 1, col + 1, int(shape[row, col])) for row, col in np.ndindex(3, 5)
    ])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "test/fixtures")
    args = parser.parse_args()
    if wp.__version__ != "1.19.0":
        raise SystemExit(f"Expected Warp 1.19.0, got {wp.__version__}")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        wp.config.kernel_cache_dir = cache
        wp.init()
        generate(args.output)
