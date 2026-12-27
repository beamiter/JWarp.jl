"""Batched sparse operators on the tridiagonal test matrix."""

import numpy as np
import warp as wp
from warp import sparse
from warp.optim.linear import KrylovSolve


def sparse_batch_results(folder, device, matrix, angles):
    data = angles.numpy()
    shifts = (0, 3, 5, 11, 17)
    batch = np.stack([np.roll(data, j) for j in shifts])
    solve_results(folder, device, matrix, batch)
    x = wp.array(batch, device=device, requires_grad=True)
    y = wp.array(batch[::-1].copy(), device=device, requires_grad=True)
    seed = wp.array(np.roll(batch, 1, axis=1), device=device)
    matrix.values.requires_grad = True
    tape = wp.Tape()
    with tape:
        sparse.bsr_mv(matrix, x, y, alpha=0.75, beta=-0.5)
    tape.backward(grads={y: seed})
    for name, result in (
        ("batch_mv", y),
        ("batch_mv_dx", x.grad),
        ("batch_mv_dy", y.grad),
        ("batch_mv_dA", matrix.values.grad),
    ):
        result.numpy().tofile(folder / name)


def solve_results(folder, device, matrix, batch):
    rhs = wp.array(batch, device=device)
    out = wp.empty_like(rhs)
    solutions, relative = [], []
    for method in ("cg", "cr", "bicgstab", "gmres"):
        solver = KrylovSolve(
            matrix, nrhs=len(batch), method=method, residual="fresh",
            tol=2.0e-6, maxiter=64, restart=8 if method == "gmres" else None,
        )
        for warm in (False, True):
            if warm:
                sparse.bsr_scale(matrix, 2.0)
            solver.solve(rhs, out, x0=out if warm else None)
            assert np.all(solver.converged.numpy() == 1), solver.relative_residual.numpy()
            solutions.append(out.numpy().copy())
            relative.append(solver.relative_residual.numpy().copy())
        sparse.bsr_scale(matrix, 0.5)
    np.stack(relative).tofile(folder / "solve_relative")
    np.stack(solutions).tofile(folder / "solve_batch")
