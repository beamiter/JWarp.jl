"""Convert rectangular sparse blocks, their precision, and a fixed mask."""

import numpy as np
import warp as wp
from warp import sparse


def sparse_reblock_results(folder, device):
    n = 36
    i = np.arange(n, dtype=np.int32)
    rows = np.repeat(i, 4)
    cols = np.column_stack((i, (i + 1) % n, (7 * i + 9) % n, (13 * i + 2) % n)).ravel()
    values = ((np.arange(4 * n) % 17 - 8) / 8).astype(np.float32)
    a = sparse.bsr_from_triplets(
        n, n, wp.array(rows, device=device), wp.array(cols, device=device),
        wp.array(values, device=device), prune_numerical_zeros=False,
    )
    a.values.requires_grad = True
    tape = wp.Tape()
    with tape:
        packed = sparse.bsr_copy(a, block_shape=(2, 3), scalar_type=wp.float64)
        vertical = sparse.bsr_copy(packed, block_shape=(6, 1))
        expanded = sparse.bsr_copy(vertical, block_shape=(1, 1), scalar_type=wp.float32)

    seed = ((np.arange(len(expanded.values)) % 11 - 5) / 4).astype(np.float32)
    tape.backward(grads={expanded.values: wp.array(seed, device=device)})
    a.values.grad.numpy()[:int(a.offsets.numpy()[a.nrow])].tofile(folder / "reblock_grad")

    identity = sparse.bsr_from_triplets(
        n, n, wp.array(i, device=device), wp.array(i, device=device),
        wp.ones(n, dtype=float, device=device),
    )
    sparse.bsr_assign(identity, packed, topology="masked")
    identity.values.numpy()[:n].tofile(folder / "reblock_diagonal")
    prod = sparse.bsr_mm(a, a)
    total = sparse.bsr_axpy(prod, sparse.bsr_copy(a), alpha=2.0, beta=-3.0)

    def store(name, m):
        # A compact assignment that merges rows may retain a larger
        # offsets allocation. Only the logical prefix belongs to the matrix.
        offsets = m.offsets.numpy()[:m.nrow + 1]
        nnz = int(offsets[-1])
        np.concatenate((offsets, m.columns.numpy()[:nnz])).astype(np.int32).tofile(folder / (name + "_indices"))
        m.values.numpy()[:nnz].tofile(folder / name)

    store("reblock_23", packed)
    store("reblock_61", vertical)
    store("reblock_11", expanded)
    store("reblock_combined", total)
