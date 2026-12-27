"""Damped roots and constrained projection using NVIDIA Warp's local jets."""

from typing import Any

import warp as wp

FIRST = wp.JetSpace(wp.vec2)
SECOND = wp.JetSpace2(wp.vec2)
SCALAR = wp.JetSpace(1)


@wp.func
def contour(x: Any):
    radius2 = wp.length_sq(x)
    return radius2 + x[1] * x[1] + 0.25 * x[0] * x[1] + 0.125 * radius2 * radius2 - 1.0


@wp.func
def residual(z: wp.vec3, p: wp.vec2):
    x = wp.vec2(z[0], z[1])
    f = contour(FIRST.seed(x))
    delta = x - p + z[2] * f.grad
    return wp.vec3(delta[0], delta[1], f.value)


@wp.func
def system(z: wp.vec3):
    f = contour(SECOND.seed(wp.vec2(z[0], z[1])))
    return wp.mat33(
        1.0 + z[2] * f.hess[0, 0], z[2] * f.hess[0, 1], f.grad[0],
        z[2] * f.hess[1, 0], 1.0 + z[2] * f.hess[1, 1], f.grad[1],
        f.grad[0], f.grad[1], 0.0,
    )


@wp.kernel(enable_backward=False)
def solve(
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    angles: wp.array[float],
    steps: int,
    attempts: int,
    out: wp.array2d[float],
):
    i = wp.tid()
    x = points[i]
    v = directions[i]
    p = wp.vec2(1.125 + 0.5 * x[0], 0.125 + 0.5 * angles[i])
    z = wp.vec3(p[0], p[1], 0.0)
    for k in range(steps):
        error = residual(z, p)
        norm = wp.length(error)
        if norm <= 1.0e-6:
            break
        correction = wp.inverse(system(z)) * error
        alpha = float(1.0)
        for j in range(attempts):
            trial = z - alpha * correction
            n = wp.length(residual(trial, p))
            if n <= 1.0e-6 or n <= (1.0 - 1.0e-4 * alpha) * norm:
                z = trial
                break
            alpha *= 0.5

    inverse = wp.inverse(system(z))
    d = inverse * wp.vec3(v[0], v[1], 0.0)
    g = wp.transpose(inverse) * wp.vec3(v[2], x[2], 0.0)
    out[i, 0] = z[0]
    out[i, 1] = z[1]
    out[i, 2] = z[2]
    out[i, 3] = wp.length(residual(z, p))
    out[i, 4] = d[0]
    out[i, 5] = d[1]
    out[i, 6] = g[0]
    out[i, 7] = g[1]

    # This starting point needs backtracking before Newton converges.
    a = 1.0 + 0.25 * x[2]
    t = float(0.1)
    for k in range(steps):
        u = SCALAR.seed(t)
        f = u * u * u - a
        if wp.abs(f.value) <= 1.0e-6:
            break
        step = f.value / f.grad[0]
        scale = float(1.0)
        for j in range(attempts):
            y = t - scale * step
            e = wp.abs(y * y * y - a)
            if e <= 1.0e-6 or e <= (1.0 - 1.0e-4 * scale) * wp.abs(f.value):
                t = y
                break
            scale *= 0.5
    out[i, 8] = t
    out[i, 9] = 1.0 / (3.0 * t * t)


def newton_results(folder, device, points, directions, angles):
    table = wp.empty((len(points), 10), dtype=float, device=device)
    wp.launch(solve, len(points), inputs=[points, directions, angles, 20, 13], outputs=[table], device=device)
    table.numpy().tofile(folder / "newton")
