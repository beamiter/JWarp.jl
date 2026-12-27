"""Compare packed factorizations, pivot choices and multiple right-hand sides."""

import numpy as np
import warp as wp


@wp.kernel
def factor_tiles(
    a: wp.array3d[float],
    s: wp.array3d[float],
    h: wp.array3d[float],
    lu: wp.array3d[float],
    ld: wp.array3d[float],
    chol: wp.array3d[float],
    rows: wp.array2d[int],
    swaps: wp.array2d[int],
    lu_info: wp.array2d[int],
    ld_info: wp.array2d[int],
):
    b = wp.tid()
    u, r, i = wp.tile_lu(wp.tile_load(a[b], shape=(4, 4)))
    d, p, j = wp.tile_ldlt(wp.tile_load(s[b], shape=(4, 4)), fill_mode="upper")
    l = wp.tile_cholesky(wp.tile_load(h[b], shape=(4, 4)))
    wp.tile_store(lu[b], u)
    wp.tile_store(ld[b], d)
    wp.tile_store(chol[b], l)
    wp.tile_store(rows[b], r)
    wp.tile_store(swaps[b], p)
    wp.tile_store(lu_info[b], i)
    wp.tile_store(ld_info[b], j)


@wp.kernel(enable_backward=False)
def solve_tiles(
    f: wp.array3d[float],
    rhs: wp.array3d[float],
    shifts: wp.array2d[float],
    lower: wp.array3d[float],
    upper: wp.array3d[float],
    spd: wp.array3d[float],
    diagonal: wp.array3d[float],
):
    b = wp.tid()
    l = wp.tile_load(f[b], shape=(4, 4))
    y = wp.tile_load(rhs[b], shape=(4, 2))
    wp.tile_store(diagonal[b], wp.tile_diag_add(wp.tile_transpose(l), wp.tile_load(shifts[b], shape=4)))
    wp.tile_store(lower[b], wp.tile_lower_solve(l, y))
    wp.tile_store(upper[b], wp.tile_upper_solve(wp.tile_transpose(l), y))
    wp.tile_store(spd[b], wp.tile_cholesky_solve(l, y))


def tile_factor_results(folder, device):
    # Exact dyadic inputs. The first symmetric matrix uses two consecutive
    # 2x2 pivots with the same target. Other tiles require ordered row swaps.
    a = np.array(
        [
            [[0, 0, 0, 4], [0, 0, 3, 0], [0, 2, 0, 0], [5, 0, 0, 0]],
            [[0, 1.5, 0, 2], [2, 0, 1, 1], [4, 0, 5, -2], [0, 2, 1, -1]],
            [[0, 1, 3, 0], [1, 0, 0, 2], [5, 1, 0, 2], [1, 2, -1, 0.25]],
            [[4, 1, -2, 0.25], [7, 1, 0, -1], [0, 2, 3, 1], [1, 0.5, 1.5, -4]],
        ],
        dtype=np.float32,
    )
    at = a.transpose(0, 2, 1)
    matrices = (a, a + at, a @ at + 2 * np.eye(4, dtype=np.float32))
    inputs = [wp.array(x, device=device, requires_grad=True) for x in matrices]
    packed = [wp.empty_like(x, requires_grad=True) for x in inputs]
    pivots = [wp.empty((len(a), 4), dtype=int, device=device) for _ in range(2)]
    info = [wp.empty((len(a), 1), dtype=int, device=device) for _ in range(2)]
    seed = (np.arange(a.size).reshape(a.shape) % 17 - 8).astype(np.float32) / 8
    tape = wp.Tape()
    with tape:
        wp.launch_tiled(
            factor_tiles, dim=len(a), inputs=inputs, outputs=packed + pivots + info, block_dim=32, device=device
        )
    tape.backward(grads={f: wp.array(seed, device=device) for f in packed})

    rhs = wp.array(seed[:, :, :2].copy(), device=device)
    shifts = wp.array(seed[:, :, 0].copy(), device=device)
    solutions = [wp.empty_like(rhs) for _ in range(3)]
    diagonal = wp.empty_like(inputs[0])
    wp.launch_tiled(
        solve_tiles, dim=len(a), inputs=[packed[-1], rhs, shifts], outputs=solutions + [diagonal],
        block_dim=32, device=device,
    )

    for name, tiles in (
        ("tile_packed", packed),
        ("tile_factor_grad", [x.grad for x in inputs]),
        ("tile_solutions", solutions),
        ("tile_diagonal", [diagonal]),
    ):
        np.concatenate([t.numpy() for t in tiles]).transpose(0, 2, 1).tofile(folder / name)
    swaps = np.concatenate([p.numpy() for p in pivots])
    # Warp's nonnegative pivots start at zero. Its paired negative pivots
    # already have the desired one-based magnitude.
    np.where(swaps < 0, swaps, swaps + 1).tofile(folder / "tile_pivots")
    np.concatenate([i.numpy() for i in info]).tofile(folder / "tile_info")
