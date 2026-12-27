"""A user-defined periodic diffusion operator with no assembled matrix."""

import numpy as np
import warp as wp
from warp.optim.linear import KrylovSolve, LinearOperator


@wp.kernel
def _diffusion_mv(
    x: wp.array[float],
    y: wp.array[float],
    z: wp.array[float],
    d: wp.array[float],
    alpha: float,
    beta: float,
):
    i = wp.tid()
    n = d.shape[0]
    v = d[i] * x[i] - (x[(i + n - 1) % n] + x[(i + 1) % n])
    if beta != 0.0:
        v = alpha * v + beta * y[i]
    else:
        v = alpha * v
    z[i] = v


def operator_results(folder, device, angles):
    data = angles.numpy()
    n = len(data)
    diagonal = np.float32(4) + (np.arange(n, dtype=np.float32) % 8) * np.float32(0.125)
    d = wp.array(diagonal, device=device)

    def matvec(x, y, z, alpha, beta):
        wp.launch(_diffusion_mv, n, inputs=[x, y, z, d, alpha, beta], device=device)

    op = LinearOperator((n, n), wp.float32, device, matvec=matvec)
    m = wp.array(1 / diagonal, device=device)
    rhs = wp.array(np.stack([np.roll(data, j) for j in (0, 1, 25)]), device=device)
    out = wp.empty_like(rhs)
    solver = KrylovSolve(op, method="cg", nrhs=3, M=m, tol=2.0e-6, residual="fresh", maxiter=64)
    solver.solve(rhs, out)
    assert np.all(solver.converged.numpy() == 1), solver.relative_residual.numpy()
    cold = solver.relative_residual.numpy().copy()
    first = out.numpy().copy()
    d.assign(diagonal + 1)
    solver.solve(rhs, out, x0=out)
    assert np.all(solver.converged.numpy() == 1), solver.relative_residual.numpy()
    np.stack([cold, solver.relative_residual.numpy()]).tofile(folder / "operator_relative")
    np.stack([first, out.numpy()]).tofile(folder / "operator_solve")
