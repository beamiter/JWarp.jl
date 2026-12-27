"""Reference for sparse_batches.jl. Pass --cuda for the first CUDA device."""

import argparse
import statistics
import time

import numpy as np
import warp as wp
from warp import sparse
from warp.optim.linear import KrylovSolve


def sample_batch(step, device, name, reps):
    step()
    wp.synchronize_device(device)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(reps):
            step()
        wp.synchronize_device(device)
        times.append(1.0e6 * (time.perf_counter() - start) / reps)
    print(f"{name:19s}median_us={statistics.median(times):.2f}")


def sparse_batches(device, n, nrhs, repeats):
    i, j = np.arange(n), np.arange(nrhs)[:, None]
    exact = (((37 * i + 19 * j + 3 * i * j) % 127 - 63) / 64).astype(np.float32)
    rhs = 4 * exact
    rhs[:, 1:] -= exact[:, :-1]
    rhs[:, :-1] -= exact[:, 1:]
    idx = np.arange(n, dtype=np.int32)
    rows = wp.array(np.concatenate((idx, idx[1:], idx[:-1])), device=device)
    cols = wp.array(np.concatenate((idx, idx[:-1], idx[1:])), device=device)
    vals = np.concatenate((np.full(n, 4), np.full(2 * n - 2, -1))).astype(np.float32)
    a = sparse.bsr_from_triplets(n, n, rows, cols, wp.array(vals, device=device))
    x, b = wp.array(exact, device=device), wp.array(rhs, device=device)
    out = wp.empty_like(b)
    print(f"backend={device}  rows={n}  nrhs={nrhs}  repeats={repeats}")
    for algorithm in ("auto", "columns", "loop"):
        if algorithm == "columns" and not device.is_cuda:
            continue
        def product(algorithm=algorithm):
            sparse.bsr_mv(a, x, out, algorithm=algorithm)
        sample_batch(product, device, f"bsr_mv {algorithm}", repeats)
        np.testing.assert_array_equal(out.numpy(), rhs)
    solver = KrylovSolve(a, nrhs=nrhs, method="cg", tol=1.0e-5, maxiter=32, residual="fresh")
    sample_batch(lambda: solver.solve(b, out), device, "KrylovSolve cg", repeats)
    assert np.all(solver.converged.numpy()) and solver.stats.numpy()[2] == 0
    assert np.max(np.abs(out.numpy() - exact)) < 1.0e-4
    print("maximum relative residual =", np.max(solver.relative_residual.numpy()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    wp.init()
    backend = wp.get_device("cuda:0" if args.cuda else "cpu")
    sparse_batches(backend, 63, 2, 128)
    sparse_batches(backend, 1025, 64, 16)
    sparse_batches(backend, 32769, 4, 8)
