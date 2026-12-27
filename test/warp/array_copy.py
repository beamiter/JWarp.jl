"""Warp's actual copy adjoint on overlapping windows of strided columns."""

import numpy as np
import warp as wp


def copy_view_results(folder, device, n):
    def matrix(width, period, denominator, active=False):
        data = np.arange(n * width).reshape(n, width)
        data = ((data % period - period // 2) / denominator).astype(np.float32)
        return wp.array(data, dtype=wp.float32, device=device, requires_grad=active)

    src = matrix(3, 97, 16, True)
    dest = matrix(4, 61, 8, True)
    tape = wp.Tape()
    with tape:
        wp.copy(dest[:, 2], src[:, 1], dest_offset=3, src_offset=1, count=n - 7)
        wp.copy(dest[:, 2], src[:, 0], dest_offset=5, src_offset=2, count=n - 10)
        wp.copy(dest[:, 0], src[:, 1])
    tape.backward(grads={src: matrix(3, 19, 8), dest: matrix(4, 31, 4)})
    np.column_stack((dest.numpy(), src.grad.numpy(), dest.grad.numpy())).tofile(folder / "copy_views")
