"""Forward derivatives and Hessians computed inside NVIDIA Warp kernels."""

import warp as wp

SCALARS = wp.JetSpace2(2)
ROTATION = wp.JetSpace2(wp.vec3)
QUATERNION = wp.JetSpace(wp.quat)
MATRIX = wp.JetSpace(wp.mat22)
SPECTRUM = wp.JetSpace(wp.mat33, width=1)
DIRECTIONS = wp.JetSpace((wp.vec3, wp.float32), width=2)


@wp.kernel(enable_backward=False)
def evaluate_jets(
    points: wp.array[wp.vec3],
    vectors: wp.array[wp.vec3],
    angles: wp.array[float],
    out: wp.array2d[float],
):
    i = wp.tid()
    p = points[i]
    v = vectors[i]
    angle = angles[i]

    x, y = SCALARS.seed(1.0 + 0.25 * p[0], 0.5 + 0.125 * angle)
    f = wp.sin(x * y) + wp.exp(-y * y) + wp.pow(x, y) + wp.atan2(y, x) + wp.log(x) - wp.sqrt(1.0 + x * y)
    out[i, 0] = f.value
    for r in range(2):
        out[i, 1 + r] = f.grad[r]
        for c in range(2):
            out[i, 3 + 2 * r + c] = f.hess[r, c]

    # Two independent perturbations of a point and a scalar.
    u, t = DIRECTIONS.directional(p, angle, v, 0.25, wp.vec3(1.0, 0.0, 0.0), -0.5)
    d = (1.0 + 0.125 * t * t) * wp.log(1.0 + wp.length_sq(u - v)) + wp.sin(t) * wp.dot(v, u)
    out[i, 7] = d.value
    out[i, 8] = d.grad[0]
    out[i, 9] = d.grad[1]

    w = 0.5 * v
    if i == 0:
        w = wp.vec3()
    elif i == 1:
        w = wp.vec3(0.001, -0.002, 0.003)
    q = ROTATION.exp_map(ROTATION.seed(w))
    e = 0.5 * wp.length_sq(wp.quat_rotate(q, p) - v)
    out[i, 10] = e.value
    for r in range(3):
        out[i, 11 + r] = e.grad[r]
        for c in range(3):
            out[i, 14 + 3 * r + c] = e.hess[r, c]

    # Leave the components independent to probe the off-sphere extension.
    q4 = QUATERNION.seed(wp.quat(0.25 * v, 1.0 + 0.125 * angle))
    cost = wp.dot(wp.quat_rotate(q4, p), v) + wp.dot(wp.quat_rotate_inv(q4, v), p + v)
    out[i, 23] = cost.value
    for j in range(4):
        out[i, 24 + j] = cost.grad[j]

    m = MATRIX.seed(wp.mat22(2.0 + p[0], v[1], v[0], 2.0 + p[2]))
    a = wp.trace(wp.inverse(m)) + wp.determinant(m) + m[0, 1] * m[1, 1]
    out[i, 28] = a.value
    for j in range(4):
        out[i, 29 + j] = a.grad[j]

    # Include the origin, equal operands and both clamp endpoints.
    s, b = SCALARS.seed(float(i % 3 - 1), float((i // 3) % 3 - 1))
    edge = wp.abs(s) + wp.max(s, b) - 2.0 * wp.min(s, b) + wp.clamp(s, -1.0, 1.0) + wp.sign(b) + wp.atan2(s, b)
    out[i, 33] = edge.value
    for r in range(2):
        out[i, 34 + r] = edge.grad[r]
        for c in range(2):
            out[i, 36 + 2 * r + c] = edge.hess[r, c]

    # Polar rotation, including an exact repeated singular value.
    a2 = wp.mat22(2.0 + 0.125 * p[0], 0.125 * v[0], 0.125 * v[1], 1.25)
    if i == 0:
        a2 = wp.identity(n=2, dtype=float)
    u2, _s2, v2 = wp.svd2(MATRIX.seed(a2))
    polar = (u2 * wp.transpose(v2))[1, 0]
    out[i, 40] = polar.value
    for j in range(4):
        out[i, 41 + j] = polar.grad[j]

    # Recombine the factors so that vector sign and ordering are immaterial.
    a3 = wp.mat33(
        2.0 + 0.125 * p[0], 0.125 * v[0], 0.125 * p[2],
        0.125 * v[1], 1.25, 0.125 * p[1],
        0.0, 0.125 * v[2], -0.75,
    )
    matrix = SPECTRUM.directional(a3, wp.outer(p, v))
    u3, s3, v3 = wp.svd3(matrix)
    cube = wp.cw_mul(s3, wp.cw_mul(s3, s3))
    singular = 0.125 * (u3 * wp.diag(cube) * wp.transpose(v3))[0, 1]
    basis, spectrum = wp.eig3(matrix + wp.transpose(matrix))
    eigen = 0.125 * (basis * wp.diag(wp.cw_mul(spectrum, spectrum)) * wp.transpose(basis))[1, 2]
    out[i, 45] = singular.value
    out[i, 46] = singular.grad[0]
    out[i, 47] = eigen.value
    out[i, 48] = eigen.grad[0]


def jet_results(folder, device, points, vectors, angles):
    table = wp.empty((len(points), 49), dtype=float, device=device)
    wp.launch(evaluate_jets, len(points), inputs=[points, vectors, angles], outputs=[table], device=device)
    table.numpy().tofile(folder / "jets")
