"""Reference for tile_factors.jl. Pass --cuda for CUDA and --native to disable cuSOLVERDx."""

import argparse
import statistics
import time

import numpy as np
import warp as wp


def time_tile(kernel, device, name, args, block, repeats):
    def step():
        wp.launch_tiled(kernel, dim=args[0].shape[0], inputs=args, block_dim=block, device=device)

    step()
    wp.synchronize_device(device)
    if options.graph:
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(32):
                step()

        def issue():
            wp.capture_launch(capture.graph)

        group = 32
    else:
        issue = step
        group = 1
    issue()
    wp.synchronize_device(device)
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(repeats // group):
            issue()
        wp.synchronize_device(device)
        samples.append((time.perf_counter() - start) * 1.0e6 / repeats)
    print(f"{name:21s}median_us={statistics.median(samples):.2f}", flush=True)


def check_packed(a, f, swaps, symmetric):
    n = len(swaps)
    l = np.tril(f, -1) + np.eye(n, dtype=f.dtype)
    r = np.diag(np.diag(f)) if symmetric else np.triu(f)
    perm = np.arange(n)
    k = 0
    while k < n:
        p = swaps[k]
        if p < 0:
            assert symmetric and swaps[k + 1] == p
            r[k + 1, k] = r[k, k + 1] = l[k + 1, k]
            l[k + 1, k] = 0
            k, p = k + 1, -p - 1
        perm[k], perm[p] = perm[p], perm[k]
        k += 1
    if symmetric:
        assert np.max(np.abs(a[perm][:, perm] - l @ r @ l.T)) < 1e-5
    else:
        assert np.max(np.abs(a[perm] - l @ r)) < 1e-5


def make_factor(n, symmetric):
    @wp.kernel(module="unique", enable_backward=False)
    def factor(a: wp.array3d[float], f: wp.array3d[float], p: wp.array2d[int], info: wp.array2d[int]):
        b = wp.tid()
        x = wp.tile_load(a[b], shape=(n, n))
        if wp.static(symmetric):
            y, swaps, status = wp.tile_ldlt(x)
        else:
            y, swaps, status = wp.tile_lu(x)
        wp.tile_store(f[b], y)
        wp.tile_store(p[b], swaps)
        wp.tile_store(info[b], status)

    return factor


def benchmark_tiles(device, n, count, repeats):
    @wp.kernel(module="unique", enable_backward=False)
    def cholesky(a: wp.array3d[float], f: wp.array3d[float]):
        b = wp.tid()
        wp.tile_store(f[b], wp.tile_cholesky(wp.tile_load(a[b], shape=(n, n))))

    @wp.kernel(module="unique", enable_backward=False)
    def solve(f: wp.array3d[float], y: wp.array3d[float], x: wp.array3d[float]):
        b = wp.tid()
        l = wp.tile_load(f[b], shape=(n, n))
        rhs = wp.tile_load(y[b], shape=(n, 2))
        wp.tile_store(x[b], wp.tile_cholesky_solve(l, rhs))

    i, j, b = np.arange(n)[None, :, None], np.arange(n), np.arange(count)[:, None, None]
    z = ((((37 * i + 19 * j + 3 * i * j + 11 * b) % 127) - 63) / (64 * n)).astype(np.float32)
    rhs = (z[:, :, :2] * n).copy()
    eye = np.eye(n, dtype=np.float32)
    h = z + z.transpose(0, 2, 1) + 4 * eye
    s = z + z.transpose(0, 2, 1) + 4 * eye[::-1]
    a = h[:, ::-1, :].copy()
    positive = wp.array(h, device=device)
    f = wp.empty_like(positive)
    p = wp.empty((count, n), dtype=int, device=device)
    info = wp.empty((count, 1), dtype=int, device=device)
    y = wp.array(rhs, device=device)
    x = wp.empty_like(y)
    sample = [0, count // 2 - 1, count - 1]
    block = 32 if n <= 8 else 128
    print(f"backend={device}  n={n}  batch={count}  repeats={repeats}")
    for name, target, symmetric in (("tile_lu", a, False), ("tile_ldlt", s, True)):
        kernel = make_factor(n, symmetric)
        time_tile(kernel, device, name, [wp.array(target, device=device), f, p, info], block, repeats)
        assert np.all(info.numpy() == 0)
        packed, swaps = f.numpy(), p.numpy()
        for k in sample:
            check_packed(target[k], packed[k], swaps[k], symmetric)
    time_tile(cholesky, device, "tile_cholesky", [positive, f], block, repeats)
    time_tile(solve, device, "tile_cholesky_solve", [f, y, x], block, repeats)
    factors, result = f.numpy(), x.numpy()
    for k in sample:
        assert np.max(np.abs(h[k] - factors[k] @ factors[k].T)) < 1e-5
        assert np.max(np.abs(rhs[k] - h[k] @ result[k])) < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--graph", action="store_true", help="use graphs of 32 captured CUDA launches")
    parser.add_argument("--native", action="store_true", help="disable cuSOLVERDx on CUDA")
    options = parser.parse_args()
    if options.graph and not options.cuda:
        parser.error("--graph requires --cuda")
    wp.config.enable_mathdx_solver = not options.native
    wp.init()
    dev = wp.get_device("cuda:0" if options.cuda else "cpu")
    print(f"graph={options.graph}  enable_mathdx_solver={wp.config.enable_mathdx_solver}")
    for size, batches in ((4, 8192), (8, 4096), (16, 1024), (32, 256), (64, 64)):
        benchmark_tiles(dev, size, batches, 128 if options.cuda else 8)
