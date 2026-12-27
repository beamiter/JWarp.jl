"""Surface Nets and Marching Cubes geometry and weighted vertex adjoints."""

import numpy as np
import warp as wp
import warp.geometry

_LOWER = (-1.5, 0.25, 3.0)
_UPPER = (2.0, 7.0, 4.5)


def _fields():
    # A nonuniform grid with a smooth open surface and shifted threshold.
    i, j, k = np.indices((8, 10, 7))
    smooth = ((4 * i - 4) ** 2 + (3 * j - 13) ** 2 + (4 * k - 13) ** 2 - 91) / 64
    yield "open", smooth, "triangle"

    # All 256 corner sign patterns in interior cells, including checkerboards.
    i, j, k = np.indices((25, 25, 13))
    x, y, z = (np.divmod(axis - 1, 3) for axis in (i, j, k))
    mask = x[0] + 8 * y[0] + 64 * z[0]
    corner = x[1] + 2 * y[1] + 4 * z[1]
    active = (x[1] < 2) & (y[1] < 2) & (z[1] < 2)
    inside = active & ((mask >> corner) & 1 != 0)
    amplitude = ((5 * i + 13 * j + 11 * k) % 17 + 5) / 16
    yield "cases", np.where(inside, -amplitude, amplitude), "quad"


def _mc_contours(verts, ids, shape, lower=_LOWER, upper=_UPPER):
    # No sample equals the threshold in these fixtures. Triangle centroids
    # are strictly inside their source cells. Cancel opposite directed edges
    # within each cell to compare its oriented contours across triangulations.
    dims = np.array(shape) - 1
    grid = (verts - lower) * dims / (np.array(upper) - lower)
    triangles = ids.reshape(-1, 3)
    coords = np.floor(grid[triangles].mean(axis=1)).astype(int)
    cells = np.ravel_multi_index(coords.T, dims, order="F")
    counts = np.bincount(cells, minlength=np.prod(dims))
    boundary = set()
    for cell, (a, b, c) in zip(cells + 1, triangles + 1):
        for i, j in ((a, b), (b, c), (c, a)):
            assert (cell, i, j) not in boundary
            if (cell, j, i) in boundary:
                boundary.remove((cell, j, i))
            else:
                boundary.add((cell, i, j))
    return counts.astype(np.int32), np.array(sorted(boundary), dtype=np.int32)


def _extract(folder, device, name, data, method, **kwargs):
    field = wp.array(data.astype(np.float32), device=device, requires_grad=True)
    with wp.Tape() as tape:
        vertices, indices = method.extract(
            field, threshold=0.125, lower=_LOWER, upper=_UPPER, **kwargs
        )

    verts, ids = vertices.numpy(), indices.numpy()
    order = np.arange(len(verts))
    if method is wp.geometry.IsoSurfaceMarchingCubes:
        counts, contours = _mc_contours(verts, ids, data.shape)
        counts.tofile(folder / (name + "_counts"))
        contours.tofile(folder / (name + "_contours"))
    else:
        if kwargs["topology"] == "quad":
            # Multiple sheets in one cell may have different local IDs.
            # Number vertices by their first appearance, retaining face order.
            unique, first = np.unique(ids, return_index=True)
            np.testing.assert_array_equal(unique, order)
            order = np.argsort(first)
            ids = np.argsort(order)[ids]
        (ids + 1).astype(np.int32).tofile(folder / (name + "_indices"))

    verts[order].tofile(folder / (name + "_verts"))
    p = np.arange(len(verts))
    weights = np.empty_like(verts)
    weights[order] = np.column_stack((p % 7 - 3, p % 11 - 5, p % 13 - 6)) / 8
    tape.backward(grads={vertices: wp.array(weights, dtype=wp.vec3, device=device)})
    field.grad.numpy().ravel(order="F").tofile(folder / (name + "_grad"))


def isosurface_results(folder, device):
    for name, data, topology in _fields():
        _extract(folder, device, "net_" + name, data, wp.geometry.IsoSurfaceNets, topology=topology)
        _extract(folder, device, "mc_" + name, data, wp.geometry.IsoSurfaceMarchingCubes)
    _sparse_results(folder, device)


@wp.kernel
def _sample_ball(points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    out[i] = wp.length(points[i] - wp.vec3(0.125, 0.125, 0.1875)) - 0.59375


def _save_sparse(folder, device, name, field, tape, verts, ids, shape, lower, upper):
    points = verts.numpy()
    counts, contours = _mc_contours(points, ids.numpy(), shape, lower, upper)
    points.tofile(folder / (name + "_verts"))
    counts.tofile(folder / (name + "_counts"))
    contours.tofile(folder / (name + "_contours"))
    p = np.arange(len(points))
    weights = np.column_stack((p % 7 - 3, p % 11 - 5, p % 13 - 6)).astype(np.float32) / 8
    tape.backward(grads={verts: wp.array(weights, dtype=wp.vec3, device=device)})
    field.grad.numpy().ravel(order="F").tofile(folder / (name + "_grad"))


def _sparse_results(folder, device):
    # Reversed input order exercises ownership of duplicated corners. A
    # nonintegral level in squared-distance units avoids threshold ties.
    shape = (9, 9, 7)
    lower = (-3.0, -1.5, 0.5)
    upper = (1.0, 2.5, 3.5)
    origin = (-1.0, 0.5, 2.0)
    cells = np.indices((8, 8, 6)).reshape(3, -1).T - (4, 4, 3)
    corners = np.array(wp.geometry.IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS)
    i, j, k = (cells[:, None, :] + corners).transpose(2, 0, 1)
    data = ((4 * i - 1) ** 2 + (3 * j + 2) ** 2 + (5 * k - 2) ** 2 - 121.5) / 64
    active = (data.min(axis=1) < 0.125) & (data.max(axis=1) >= 0.125)
    occupied = wp.array(cells[active][::-1].astype(np.int32), dtype=wp.vec3i, device=device)
    values = wp.array(data[active][::-1].astype(np.float32), device=device, requires_grad=True)
    with wp.Tape() as tape:
        verts, indices = wp.geometry.sparse_marching_cubes_from_cells(
            occupied, values, origin=origin, cell_width=0.5, threshold=0.125, device=device
        )
    _save_sparse(folder, device, "mc_explicit", values, tape, verts, indices, shape, lower, upper)

    samples = []

    def evaluate(points):
        values = wp.empty(len(points), dtype=wp.float32, device=device, requires_grad=True)
        # Keep the sampled corner values as the differentiation inputs.
        wp.launch(_sample_ball, len(points), inputs=[points], outputs=[values], device=device, record_tape=False)
        samples.append(values)
        return values

    leaves, width = wp.geometry.lipschitz_octree(evaluate, (-1, -1, -1), 2.0, 4, device=device)
    leaves.numpy().astype(np.int32).tofile(folder / "octree_cells")
    np.array([width], dtype=np.float32).tofile(folder / "octree_width")
    shape = (17, 11, 11)
    lower = (-1.0, -0.625, -1.25)
    upper = (1.0, 0.625, 1.25)
    with wp.Tape() as tape:
        verts, indices, stats = wp.geometry.sparse_marching_cubes(
            evaluate, *shape, lower=lower, upper=upper, return_stats=True, device=device
        )
    _save_sparse(folder, device, "mc_octree", samples[-1], tape, verts, indices, shape, lower, upper)
    keys = ("leaf_cells", "unique_corners", "field_evaluations", "resolution", "culled_cells")
    np.array([stats[k] for k in keys], dtype=np.int32).tofile(folder / "mc_octree_stats")
