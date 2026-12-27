"""Oriented shell with a cavity and changing world scales."""

import numpy as np
import warp as wp


def _winding_shell():
    vertices = []
    triangles = []
    for radius in (1.0, 0.375):
        for axis in range(3):
            for side in (-1, 1):
                start = len(vertices)
                for j in range(-4, 5):
                    for i in range(-4, 5):
                        vertices.append(radius * np.roll([side, i / 4, j / 4], axis))
                for j in range(8):
                    for i in range(8):
                        a = start + i + 9 * j
                        for tri in ((a, a + 1, a + 10), (a, a + 10, a + 9)):
                            triangles.append(tri if (side > 0) == (radius == 1) else tri[::-1])
    return np.array(vertices, dtype=np.float32), np.array(triangles, dtype=np.int32).ravel()


@wp.kernel
def _winding_queries(
    mesh: wp.uint64,
    probes: wp.array(dtype=wp.vec3),
    scale: float,
    signs: wp.array2d(dtype=int),
    distances: wp.array(dtype=float),
):
    i = wp.tid()
    p = (1.5 * scale) * probes[i]
    a = wp.mesh_query_point_sign_winding_number(mesh, p, 8.0 * scale, 2.0, 0.5)
    b = wp.mesh_query_point_sign_winding_number(mesh, p, 8.0 * scale, 5.0, 0.35)
    signs[i, 0] = int(a.sign)
    signs[i, 1] = int(b.sign)
    q = wp.mesh_eval_position(mesh, a.face, a.u, a.v)
    distances[i] = a.sign * wp.length(q - p) / scale


def winding_results(folder, device, probes):
    points, triangles = _winding_shell()
    vertices = wp.array(points.copy(), dtype=wp.vec3, device=device)
    indices = wp.array(triangles, dtype=int, device=device)
    mesh = wp.Mesh(points=vertices, indices=indices, support_winding_number=True)
    signs = wp.empty((len(probes), 2), dtype=int, device=device)
    distances = wp.empty(len(probes), dtype=float, device=device)
    all_signs = []
    all_distances = []
    for scale in (1.0, 0.0625, 128.0):
        if scale != 1.0:
            shape = np.array([0.75, 1.25, 1.0], dtype=np.float32)
            offset = np.array([0.125, -0.0625, 0.25], dtype=np.float32)
            vertices.assign(scale * (points * shape + offset))
            mesh.refit()
        wp.launch(_winding_queries, len(probes), inputs=[mesh.id, probes, scale],
                  outputs=[signs, distances], device=device)
        all_signs.append(signs.numpy().copy())
        all_distances.append(distances.numpy().copy())
    np.stack(all_signs).tofile(folder / "winding_signs")
    np.stack(all_distances).tofile(folder / "winding_distances")
