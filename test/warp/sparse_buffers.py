"""Changing incidence matrices assembled from overlapping contributions."""

import numpy as np
import warp as wp
from warp import sparse


def sparse_buffer_results(folder, device):
    n = 67
    edge = np.arange(2 * n, dtype=np.int32)
    a = sparse.bsr_zeros(2 * n, n, wp.float32, device=device, row_capacity=2)
    at = sparse.bsr_zeros(n, 2 * n, wp.float32, device=device, row_capacity=4)
    loads, forces, direct, derivatives, numbers = [], [], [], [], []
    for braces in (0, 23, 67, 45):
        start = edge % n
        end = (start + np.where(edge < n, 1, 5 + braces % 17)) % n
        weight = (1 + edge % 5).astype(np.float32) / 4
        rows = np.repeat(edge, 3)
        cols = np.column_stack((start, end, start)).astype(np.int32).ravel()
        values = np.column_stack((weight / 4, -weight, 3 * weight / 4)).ravel()
        row = wp.array(rows, dtype=int, device=device)
        col = wp.array(cols, dtype=int, device=device)
        v = wp.array(values, device=device, requires_grad=True)
        count = wp.array([3 * (n + braces)], dtype=int, device=device)
        x = wp.array(((edge[:n] * 11 % 31 - 15) / 16).astype(np.float32), device=device)
        y = wp.zeros(2 * n, device=device, requires_grad=True)
        f = wp.zeros(n, device=device, requires_grad=True)
        a.values.requires_grad = True
        at.values.requires_grad = True
        tape = wp.Tape()
        with tape:
            sparse.bsr_set_from_triplets(
                a, row, col, v, count=count, prune_numerical_zeros=False, topology="padded"
            )
            sparse.bsr_set_transpose(at, a, topology="padded")
            sparse.bsr_mv(a, x, y)
            sparse.bsr_mv(at, y, f)
        tape.backward(grads={f: x})
        # Compare active entries, independent of the two capacity layouts.
        numbers.append([a.row_counts.numpy().sum(), at.row_counts.numpy().sum()])
        loads.append(y.numpy().copy())
        forces.append(f.numpy().copy())
        f_direct = wp.empty_like(f, requires_grad=False)
        sparse.bsr_mv(a, y, f_direct, transpose=True)
        direct.append(f_direct.numpy().copy())
        derivatives.append(v.grad.numpy().copy())
        tape.zero()
    np.asarray(numbers, dtype=np.int32).tofile(folder / "incidence_counts")
    np.stack(loads).tofile(folder / "incidence_loads")
    np.stack(forces).tofile(folder / "incidence_forces")
    np.stack(direct).tofile(folder / "incidence_direct")
    np.stack(derivatives).tofile(folder / "incidence_derivatives")
