"""FSAI support selection, coefficient refitting and preconditioned solves."""

import numpy as np
import warp as wp
from warp import sparse
from warp.optim.linear import FSAI, cg, cr


def _operator(device, dtype, block, changed):
    i, j = np.indices((42, 42))
    distance = np.abs(i - j)
    values = np.where(distance == 1, -1.0 - (i + j) % 3 / 16, 0.0)
    values[distance == 4] = 7 / 16
    values -= (distance == 9) * (3 / 16 + (i + j) % 5 / 128)
    if changed:
        values *= 0.25 + (i + j) % 7 / 16
    values += np.diag((5.0 + (7 * i[:, 0]) % 13 / 8) + (1.25 if changed else 0))
    r, c = np.nonzero(values)
    a = sparse.bsr_from_triplets(
        42, 42, wp.array(r, dtype=int, device=device), wp.array(c, dtype=int, device=device),
        wp.array(values[r, c], dtype=dtype, device=device),
    )
    return sparse.bsr_copy(a, block_shape=(3, 3)) if block else a


def fsai_results(folder, device):
    pattern, factors, products, solutions = [], [], [], []
    for dtype, block in ((wp.float32, False), (wp.float64, True)):
        a = _operator(device, dtype, block, False)
        m = FSAI(
            a, max_row_size=6, max_step_size=2, kap_tolerance=1.0e-4,
            reuse_pattern=True, factor_dtype=wp.float32,
        )
        data = (np.arange(42) * 11 % 31 - 15) / 16
        b = wp.array(data.reshape(-1, 3) if block else data,
                     dtype=wp.vec3d if block else dtype, device=device)
        x = wp.empty_like(b)
        for changed in (False, True):
            if changed:
                a = _operator(device, dtype, block, True)
                m.update(a)
            offsets = m.G.offsets.numpy()
            rows = np.repeat(np.arange(42), np.diff(offsets))
            cols = m.G.columns.numpy()[: len(rows)]
            mask = np.zeros((42, 42), np.int32)
            g = np.zeros((42, 42), np.float32)
            mask[rows, cols] = 1
            g[rows, cols] = m.G.values.numpy()[: len(rows)]
            pattern.append(mask.T)
            factors.append(g.T)
            m.matvec(b, x, x, 1, 0)
            products.append(x.numpy().astype(np.float32).ravel())
            with wp.ScopedDevice(device):
                for solve in (cg, cr):
                    x.zero_()
                    _, residual, tol = solve(a, b, x, M=m, tol=1.0e-6, atol=0.0, maxiter=40)
                    assert np.isfinite(residual) and residual <= tol, (residual, tol)
                    solutions.append(x.numpy().astype(np.float32).ravel())
    np.stack(pattern).tofile(folder / "fsai_pattern")
    np.stack(factors).tofile(folder / "fsai_factors")
    np.stack(products).tofile(folder / "fsai_products")
    np.stack(solutions).tofile(folder / "fsai_solutions")
