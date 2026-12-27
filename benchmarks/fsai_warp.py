"""Matched reference for fsai.jl. Pass --cuda for the first CUDA device."""

import argparse

import numpy as np
import warp as wp
from warp import sparse
from warp.optim.linear import FSAI, KrylovSolve

from sparse_batches_warp import sample_batch


def benchmark(device, n, width):
    i = np.arange(n, dtype=np.int32)
    rows = wp.array(np.concatenate((i, i[1:], i[:-1])), device=device)
    cols = wp.array(np.concatenate((i, i[:-1], i[1:])), device=device)
    values = np.concatenate((np.full(n, 17), np.full(2 * n - 2, -8))).astype(np.float32)
    a = sparse.bsr_from_triplets(n, n, rows, cols, wp.array(values, device=device))
    opts = dict(max_row_size=width, kap_tolerance=0.0, reuse_pattern=True)
    print(f"backend={device}  rows={n}  max_row_size={width}")
    sample_batch(lambda: FSAI(a, **opts), device, "build", 1)
    m = FSAI(a, **opts)
    updated = a.values.numpy().copy()
    updated[0 : 3 * n - 2 : 3] = 18
    a.values.assign(updated)
    sample_batch(m.update, device, "checked refit", 4)
    assert not np.any(m.update_status.numpy())
    nnz = int(m.G.offsets.numpy()[n])
    assert nnz == n * width - width * (width - 1) // 2

    exact = ((37 * i % 127 - 63) / 64).astype(np.float32)
    rhs = 18 * exact
    rhs[1:] -= 8 * exact[:-1]
    rhs[:-1] -= 8 * exact[1:]
    b = wp.array(rhs, device=device)
    out = wp.empty_like(b)
    sparse.bsr_mv(a, wp.array(exact, device=device), out)
    np.testing.assert_array_equal(out.numpy(), rhs)
    sample_batch(lambda: m.matvec(b, out, out, 1, 0), device, "apply", 16)
    print(f"factor entries={nnz}  max applied magnitude={np.max(np.abs(out.numpy()))}")
    for name, inverse in (("cg", None), ("cg with FSAI", m)):
        plan = KrylovSolve(a, method="cg", M=inverse, tol=1.0e-5, maxiter=96, residual="fresh")
        sample_batch(lambda: plan.solve(b, out), device, name, 4)
        assert plan.converged.numpy()[0] and plan.stats.numpy()[2] == 0
        assert np.max(np.abs(out.numpy() - exact)) < 5.0e-4
        print("  relative residual=", plan.relative_residual.numpy()[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    wp.init()
    target = wp.get_device("cuda:0" if args.cuda else "cpu")
    with wp.ScopedDevice(target):
        benchmark(target, 1023, 8)
        benchmark(target, 4095, 12)
