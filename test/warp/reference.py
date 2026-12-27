"""Produce reference arrays using the installed NVIDIA Warp Python API.

Julia writes the inputs into a private temporary directory. The flat files
use native float32/int32 values with each point's components consecutive.
"""

import argparse
from pathlib import Path

import numpy as np
import warp as wp
from kinematics import articulation_results
from winding import winding_results
from textures import texture_results
from sparse_batches import sparse_batch_results
from sparse_buffers import sparse_buffer_results
from sparse_reblock import sparse_reblock_results
from fsai import fsai_results
from isosurface import isosurface_results
from jets import jet_results
from newton import newton_results
from tile_factors import tile_factor_results
from fem_quadratic import fem_quadratic_results
from volumes import sparse_volume_results
from volume_transfer import volume_transfer_results
from volume_workspace import volume_workspace_results
from array_copy import copy_view_results
from linear_operator import operator_results
from warp import fem, optim, sparse, utils
from warp import geometry as geom


@wp.kernel
def poses(
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    angle: wp.array(dtype=float),
    out: wp.array2d(dtype=float),
):
    i = wp.tid()
    u = a[i]
    v = b[i]
    q = wp.quat_from_axis_angle(wp.normalize(v), angle[i])
    r = wp.quat_rpy(u[0], u[1], u[2])
    s = wp.quat_slerp(r, q, 0.4)
    t = wp.transform(v, q)
    rotated = wp.quat_rotate(q, u)
    inv = wp.quat_rotate_inv(q, u)
    point = wp.transform_point(t, u)
    translated = wp.transform_point(wp.transform_inverse(t), u)
    interp = wp.quat_rotate(s, v)
    via_matrix = wp.quat_to_matrix(q) * u
    twist = wp.spatial_cross(wp.spatial_vector(u, v), wp.spatial_vector(v, rotated))
    top = wp.spatial_top(twist)
    bottom = wp.spatial_bottom(twist)
    for k in range(3):
        out[i, k] = rotated[k]
        out[i, 3 + k] = inv[k]
        out[i, 6 + k] = point[k]
        out[i, 9 + k] = translated[k]
        out[i, 12 + k] = interp[k]
        out[i, 15 + k] = via_matrix[k]
        out[i, 18 + k] = top[k]
        out[i, 21 + k] = bottom[k]
    out[i, 24] = wp.dot(u, v)
    out[i, 25] = wp.length(u)
    m = wp.quat_to_matrix(q) * wp.diag(wp.vec3(2.5, 1.25, -0.75)) * wp.quat_to_matrix(r)
    _left, sigma, _right = wp.svd3(m)
    orthogonal, upper = wp.qr3(m)
    reconstructed = orthogonal * upper * u
    for k in range(3):
        out[i, 26 + k] = sigma[k]
        out[i, 29 + k] = reconstructed[k]
    motion = wp.spatial_vector(u, v)
    force = wp.spatial_vector(v, rotated)
    mapped_motion = wp.transform_twist(t, motion)
    mapped_force = wp.transform_wrench(t, force)
    dual = wp.spatial_cross_dual(motion, force)
    for k in range(6):
        out[i, 32 + k] = mapped_motion[k]
        out[i, 38 + k] = mapped_force[k]
        out[i, 44 + k] = dual[k]
    velocity = wp.velocity_at_point(motion, rotated)
    aligned = wp.quat_rotate(wp.quat_between_vectors(u, v), u)
    euler = wp.quat_to_euler(wp.quat_from_euler(u, 2, 0, 1), 2, 0, 1)
    for k in range(3):
        out[i, 50 + k] = velocity[k]
        out[i, 53 + k] = aligned[k]
        out[i, 56 + k] = euler[k]
    out[i, 59] = wp.spatial_dot(motion, force)
    out[i, 60] = wp.quat_twist_angle_signed(wp.normalize(u), q)


@wp.kernel
def draws(
    cdf: wp.array(dtype=float), words: wp.array2d(dtype=wp.uint32), samples: wp.array2d(dtype=float)
):
    i = wp.tid()
    rng = wp.rand_init(123, i)
    words[i, 0] = wp.randu(rng)
    words[i, 1] = wp.uint32(wp.randi(rng))
    words[i, 2] = wp.uint32(7 + wp.randi(rng, -7, 9))
    samples[i, 0] = wp.randf(rng)
    samples[i, 1] = wp.randf(rng, -0.75, 4.25)
    samples[i, 2] = wp.randn(rng)
    tri = wp.sample_triangle(rng)
    disk = wp.sample_unit_disk(rng)
    surf = wp.sample_unit_sphere_surface(rng)
    ball = wp.sample_unit_sphere(rng)
    hemi = wp.sample_unit_hemisphere(rng)
    cube = wp.sample_unit_cube(rng)
    square = wp.sample_unit_square(rng)
    ring = wp.sample_unit_ring(rng)
    cap = wp.sample_unit_hemisphere_surface(rng)
    words[i, 3] = wp.uint32(wp.sample_cdf(rng, cdf) + 1)
    words[i, 4] = wp.randu(rng, wp.uint32(5), wp.uint32(91))
    for k in range(2):
        samples[i, 3 + k] = tri[k]
        samples[i, 5 + k] = disk[k]
        samples[i, 19 + k] = square[k]
        samples[i, 21 + k] = ring[k]
    for k in range(3):
        samples[i, 7 + k] = surf[k]
        samples[i, 10 + k] = ball[k]
        samples[i, 13 + k] = hemi[k]
        samples[i, 16 + k] = cube[k]
        samples[i, 23 + k] = cap[k]


@wp.kernel
def query(
    mesh: wp.uint64,
    grid: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    out: wp.array2d(dtype=float),
):
    i = wp.tid()
    p = points[i]
    near = wp.mesh_query_point(mesh, p, 10.0)
    if near.result:
        closest = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
        out[i, 0] = near.sign
        for k in range(3):
            out[i, 1 + k] = closest[k]
    ray = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], 2.0), wp.vec3(0.0, 0.0, -1.5), 10.0)
    if ray.result:
        out[i, 4] = float(ray.face + 1)
        out[i, 5] = ray.t
        out[i, 6] = ray.u
        out[i, 7] = ray.v
        out[i, 8] = ray.sign
        for k in range(3):
            out[i, 9 + k] = ray.normal[k]
    count = wp.int32(0)
    for j in wp.hash_grid_query(grid, p, 0.25):
        if j != i and wp.length(points[j] - p) <= 0.25:
            count += 1
    out[i, 12] = float(count)
    parity = wp.mesh_query_point_sign_parity(mesh, p, 10.0, 5)
    normal = wp.mesh_query_point_sign_normal(mesh, p, 10.0)
    winding = wp.mesh_query_point_sign_winding_number(mesh, p, 10.0)
    out[i, 13] = parity.sign
    out[i, 14] = normal.sign
    out[i, 15] = winding.sign
    far = wp.mesh_query_furthest_point_no_sign(mesh, p, 0.0)
    vertex = wp.mesh_eval_position(mesh, far.face, far.u, far.v)
    for k in range(3):
        out[i, 16 + k] = vertex[k]
    hits = wp.mesh_query_ray_count_intersections(mesh, p, wp.vec3(0.13, 0.2, 0.7))
    out[i, 19] = float(hits)


@wp.kernel
def grouped_queries(
    mesh: wp.uint64,
    tree: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    out: wp.array2d(dtype=int),
    depth: wp.array(dtype=float),
):
    i = wp.tid()
    group = i % 3
    p = points[i]
    root = wp.mesh_get_group_root(mesh, group)
    out[i, 0] = int(root != -1)
    if root != -1:
        o = wp.vec3(p[0], p[1], 3.0)
        d = wp.vec3(0.0, 0.0, -1.0)
        hit = wp.mesh_query_ray(mesh, o, d, 10.0, root)
        if hit.result:
            out[i, 1] = hit.face + 1
            depth[i] = hit.t
        out[i, 2] = wp.mesh_query_ray_count_intersections(mesh, o, d, root)
        out[i, 3] = int(wp.mesh_query_ray_anyhit(mesh, o, d, 2.25, root))
    boxroot = wp.bvh_get_group_root(tree, group)
    out[i, 4] = int(boxroot != -1)
    if boxroot != -1:
        query = wp.bvh_query_aabb(tree, p - wp.vec3(0.8), p + wp.vec3(0.8), boxroot)
        item = wp.int32(0)
        mask = wp.int32(0)
        while wp.bvh_query_next(query, item):
            mask = mask | (1 << item)
        out[i, 5] = mask


def group_results(folder, device, points, vertices, indices):
    labels = wp.array(np.tile(np.array([0, 1], np.int32), 4), device=device)
    p = vertices.numpy()
    faces = indices.numpy().reshape(-1, 3)
    nodes = wp.array(np.concatenate((p, 2 * p)), dtype=wp.vec3, device=device)
    ids = wp.array(np.stack((faces, faces + 4), axis=1).ravel(), device=device)
    mesh = wp.Mesh(points=nodes, indices=ids, groups=labels)
    tree = wp.Bvh(lowers=nodes, uppers=nodes, groups=labels)
    grouped = wp.zeros((len(points), 6), dtype=int, device=device)
    depth = wp.zeros(len(points), dtype=float, device=device)
    wp.launch(
        grouped_queries,
        len(points),
        inputs=[mesh.id, tree.id, points],
        outputs=[grouped, depth],
        device=device,
    )
    grouped.numpy().tofile(folder / "grouped")
    depth.numpy().tofile(folder / "group_depth")


@wp.kernel
def projections(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
    distances: wp.array(dtype=float),
    depth: wp.array(dtype=float),
    uv: wp.array(dtype=wp.vec2),
    normals: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = points[i]
    q = wp.mesh_query_point(mesh, p, 10.0)
    if q.result:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        distances[i] = q.sign * wp.length(p - closest)
    h = wp.mesh_query_ray(mesh, origins[i], directions[i], 10.0)
    if h.result:
        depth[i] = h.t
        uv[i] = wp.vec2(h.u, h.v)
        normals[i] = h.normal


@wp.kernel
def sample_field(volume: wp.uint64, v: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=float)):
    i = wp.tid()
    p = v[i] * 5.0 + wp.vec3(3.5)
    if i == 0:
        p = wp.vec3(-0.5, 2.0, 3.0)
    if i == 1:
        p = wp.vec3(0.5, 2.0, 3.0)
    grad = wp.vec3()
    value = wp.volume_sample_grad_f(volume, p, wp.Volume.LINEAR, grad)
    nearest = wp.volume_sample_f(volume, p, wp.Volume.CLOSEST)
    world = wp.volume_index_to_world(volume, p)
    index = wp.volume_world_to_index(volume, world)
    direction = wp.volume_index_to_world_dir(volume, p)
    out[i, 0] = value
    out[i, 1] = nearest
    out[i, 2] = wp.volume_lookup_f(volume, i % 8, (i // 8) % 8, 2)
    for k in range(3):
        out[i, 3 + k] = grad[k]
        out[i, 6 + k] = world[k]
        out[i, 9 + k] = index[k]
        out[i, 12 + k] = direction[k]


@wp.kernel
def advance(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    x1: wp.array(dtype=wp.vec3),
    v1: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    vel = v[i] + 0.125 * a[i]
    x1[i] = x[i] + 0.125 * vel
    v1[i] = vel


@wp.kernel
def total_energy(x: wp.array(dtype=wp.vec3), loss: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(loss, 0, 0.5 * wp.dot(x[i], x[i]))


@wp.kernel
def gather_selected(data: wp.indexedarray[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = data[i]


@wp.kernel
def accumulate_selected(
    data: wp.array[float], src: wp.array[int], dst: wp.array[int], out: wp.array[float]
):
    i = wp.tid()
    wp.atomic_add(out, dst[i], data[src[i]])


def array_results(folder, device, angles):
    n = len(angles)
    ids = np.arange(1, n + 1, dtype=np.int32)
    first = wp.array((13 * ids + 1) % 83, device=device)
    second = wp.array((5 * ids + 2) % 31, device=device)
    selected = wp.empty_like(angles)
    view = wp.indexedarray1d(angles, [first])
    wp.launch(gather_selected, n, inputs=[view], outputs=[selected], device=device)
    selected.numpy().tofile(folder / "selected")
    data = wp.clone(angles, requires_grad=True)
    scattered = wp.zeros(31, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(
            accumulate_selected, n, inputs=[data, first, second], outputs=[scattered], device=device
        )
    seed = wp.array((3 * np.arange(1, 32) % 7 - 3).astype(np.float32), device=device)
    tape.backward(grads={scattered: seed})
    scattered.numpy().tofile(folder / "scattered")
    data.grad.numpy().tofile(folder / "dindexed")
    keys = (47 * ids + 13) % 19 - 9
    data = wp.array(keys, device=device)
    prefix = wp.empty_like(data)
    columns = []
    for inclusive in (True, False):
        utils.array_scan(data, prefix, inclusive=inclusive)
        columns.append(prefix.numpy().copy())
    offsets = wp.array(np.array([0, 31, 114, n], dtype=np.int32), device=device)
    for segmented in (True, False):
        k = wp.array(np.tile(keys, 2), device=device)
        v = wp.array(np.tile(ids, 2), device=device)
        if segmented:
            utils.segmented_sort_pairs(k, v, n, offsets)
        else:
            utils.radix_sort_pairs(k, v, n)
        columns.extend((k[:n].numpy().copy(), v[:n].numpy().copy()))
    values, counts = wp.zeros_like(data), wp.zeros_like(data)
    runs = utils.runlength_encode(k[:n], values, counts)
    columns.extend((values.numpy()[:runs], counts.numpy()[:runs], np.array([runs], dtype=np.int32)))
    np.concatenate(columns).tofile(folder / "array_ops")
    np.array([utils.array_sum(angles), utils.array_inner(angles, angles)], dtype=np.float32).tofile(
        folder / "reductions"
    )


@wp.kernel
def intersection_table(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    accel: wp.array(dtype=wp.vec3),
    result: wp.array2d(dtype=wp.int32),
):
    i = wp.tid()
    a, b, c = wp.vec3(0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)
    lo, hi = wp.vec3(-0.25, 0.0, -0.125), wp.vec3(0.25, 0.25, 0.5)
    mask = wp.vec3(1.0, 1.0, 0.0 if i % 5 == 0 else 1.0)
    p = wp.cw_mul(x[i], mask)
    q = wp.cw_mul(v[i], mask)
    r = wp.cw_mul(accel[i], mask)
    result[i, 0] = wp.int32(geom.intersect_aabb_aabb(wp.min(p, q), wp.max(p, q), lo, hi))
    result[i, 1] = wp.int32(geom.intersect_seg_aabb(p, q, lo, hi))
    result[i, 2] = wp.int32(geom.intersect_tri_aabb(p, q, r, lo, hi))
    result[i, 3] = wp.int32(geom.intersect_seg_tri(p, q, a, b, c))
    result[i, 4] = wp.int32(geom.intersect_tri_tri(a, b, c, p, q, r))
    result[i, 5] = wp.int32(
        geom.intersect_tri_tri_self(a, b, c, a, p, q, wp.vec3i(1, 2, 3), wp.vec3i(1, 4, 5))
    )
    result[i, 6] = wp.int32(
        geom.intersect_tri_tri_self(a, b, c, a, b, p, wp.vec3i(1, 2, 3), wp.vec3i(1, 2, 4))
    )
    w = wp.vec3(0.25, 0.25, wp.float32(i % 7 - 3) * 1.0e-6)
    result[i, 7] = wp.int32(geom.intersect_seg_tri(w, w, a, b, c))
    result[i, 8] = wp.int32(geom.intersect_seg_tri(w, w, a, b, c, 1.0e-6))


@fem.integrand
def reaction_diffusion(s: fem.Sample, u: fem.Field, v: fem.Field):
    return 1.25 * wp.dot(fem.grad(u, s), fem.grad(v, s)) + 0.75 * u(s) * v(s)


@fem.integrand
def anisotropic_diffusion(s: fem.Sample, u: fem.Field, v: fem.Field):
    tensor = wp.mat33(2.0, 0.25, -0.5, 0.5, 1.0, 0.0, 0.0, -0.25, 3.0)
    return wp.dot(fem.grad(v, s), tensor * fem.grad(u, s))


@fem.integrand
def boundary_mass(s: fem.Sample, u: fem.Field, v: fem.Field):
    return u(s) * v(s)


def fem_results(folder, device, nodes):
    cases = (
        (fem.Trimesh3D, "triangles", 3, "triangle_form", "edge_mass", "triangle_tensor"),
        (fem.Tetmesh, "tetrahedra", 4, "tetrahedron_form", "face_mass", "tetrahedron_tensor"),
    )
    with wp.ScopedDevice(device):
        basis = [wp.array(e, device=device) for e in np.eye(len(nodes), dtype=np.float32)]
        for geometry, filename, width, interior, boundary, tensor in cases:
            ids = np.fromfile(folder / filename, dtype=np.int32).reshape(-1, width)
            mesh = geometry(wp.array(ids, dtype=wp.int32, device=device), nodes)
            space = fem.make_polynomial_space(mesh, degree=1)
            for name, domain, form in (
                (interior, fem.Cells(mesh), reaction_diffusion),
                (boundary, fem.BoundarySides(mesh), boundary_mass),
                (tensor, fem.Cells(mesh), anisotropic_diffusion),
            ):
                fields = {
                    "v": fem.make_test(space=space, domain=domain, device=device),
                    "u": fem.make_trial(space=space, domain=domain),
                }
                matrix = fem.integrate(form, fields=fields, device=device)
                columns = [sparse.bsr_mv(matrix, e).numpy() for e in basis]
                np.stack(columns).tofile(folder / name)


def generate(folder, device):
    wp.init()
    print(f"Reference warp-lang {wp.__version__} on {device}")

    def load(name, width, dtype, grad=False):
        data = np.fromfile(folder / name, dtype=np.float32)
        if width > 1:
            data = data.reshape(-1, width)
        return wp.array(data, dtype=dtype, device=device, requires_grad=grad)

    def save(name, value):
        value.numpy().tofile(folder / name)

    x0 = load("x", 3, wp.vec3, True)
    v0 = load("v", 3, wp.vec3, True)
    acc = load("a", 3, wp.vec3, True)
    angles = load("angles", 1, wp.float32)
    n = len(x0)
    pose = wp.empty((n, 61), dtype=wp.float32, device=device)
    wp.launch(poses, n, inputs=[x0, v0, angles], outputs=[pose], device=device)
    save("poses", pose)
    words = wp.empty((n, 5), dtype=wp.uint32, device=device)
    samples = wp.empty((n, 26), dtype=wp.float32, device=device)
    cdf = wp.array([0.1, 0.3, 0.9, 1.0], dtype=wp.float32, device=device)
    wp.launch(draws, n, inputs=[cdf], outputs=[words, samples], device=device)
    save("words", words)
    save("samples", samples)

    vertices = load("vertices", 3, wp.vec3)
    indices = wp.array(np.fromfile(folder / "indices", dtype=np.int32), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=vertices, indices=indices, support_winding_number=True)
    grid = wp.HashGrid(8, 8, 8, device=device)
    grid.build(x0, 0.25)
    geometry = wp.zeros((n, 20), dtype=wp.float32, device=device)
    wp.launch(query, n, inputs=[mesh.id, grid.id, x0], outputs=[geometry], device=device)
    save("geometry", geometry)
    intersections = wp.empty((n, 9), dtype=wp.int32, device=device)
    wp.launch(
        intersection_table,
        n,
        inputs=[x0, v0, load("a", 3, wp.vec3)],
        outputs=[intersections],
        device=device,
    )
    save("intersections", intersections)
    group_results(folder, device, x0, vertices, indices)
    winding_results(folder, device, v0)
    array_results(folder, device, angles)

    i, j, k = np.indices((8, 8, 8))
    data = (8 * i + 4 * j - 16 * k + 2 * i * j - j * k).astype(np.float32) / 32.0
    field = wp.Volume.load_from_numpy(
        data, min_world=(1.0, -0.75, 2.0), voxel_size=(0.5, 0.75, 1.25), bg_value=-2.0, device=device
    )
    volume = wp.empty((n, 15), dtype=wp.float32, device=device)
    wp.launch(sample_field, n, inputs=[field.id, v0], outputs=[volume], device=device)
    save("volume", volume)
    sparse_volume_results(folder, device, acc)
    volume_transfer_results(folder, device)
    volume_workspace_results(folder, device)
    isosurface_results(folder, device)
    articulation_results(folder, device, x0, v0, acc, angles)
    jet_results(folder, device, x0, v0, angles)
    newton_results(folder, device, x0, v0, angles)
    copy_view_results(folder, device, n)
    operator_results(folder, device, angles)
    tile_factor_results(folder, device)

    p = load("x", 3, wp.vec3, True)
    start = x0.numpy().copy()
    start[:, 2] = 2.0
    dirs = v0.numpy() * 0.125
    dirs[:, 2] = -1.5
    origins = wp.array(start, dtype=wp.vec3, device=device, requires_grad=True)
    directions = wp.array(dirs, dtype=wp.vec3, device=device, requires_grad=True)
    distances = wp.full(n, 10.0, device=device, requires_grad=True)
    depth = wp.full(n, 10.0, device=device, requires_grad=True)
    uv = wp.zeros(n, dtype=wp.vec2, device=device, requires_grad=True)
    normals = wp.zeros(n, dtype=wp.vec3, device=device, requires_grad=True)
    trace = wp.Tape()
    with trace:
        wp.launch(
            projections,
            n,
            inputs=[mesh.id, p, origins, directions],
            outputs=[distances, depth, uv, normals],
            device=device,
        )
    trace.backward(
        grads={
            distances: wp.ones_like(distances, requires_grad=False),
            depth: wp.full(n, 0.75, device=device),
            uv: wp.full(n, wp.vec2(0.125, -0.5), dtype=wp.vec2, device=device),
        }
    )
    for name, value in (
        ("distances", distances),
        ("depth", depth),
        ("uv", uv),
        ("normals", normals),
        ("dpoints", p.grad),
        ("dorigins", origins.grad),
        ("ddirs", directions.grad),
    ):
        save(name, value)

    idx = np.arange(n, dtype=np.int32)
    rows = wp.array(np.concatenate((idx, idx[1:], idx[:-1])), device=device)
    cols = wp.array(np.concatenate((idx, idx[:-1], idx[1:])), device=device)
    vals = np.concatenate((np.full(n, 4), np.full(2 * n - 2, -1))).astype(np.float32)
    a = sparse.bsr_from_triplets(n, n, rows, cols, wp.array(vals, device=device))
    save("sparse_mv", sparse.bsr_mv(a, angles))
    save("sparse_mm_mv", sparse.bsr_mv(sparse.bsr_mm(a, a), angles))
    sparse_batch_results(folder, device, a, angles)
    sparse_buffer_results(folder, device)
    sparse_reblock_results(folder, device)
    fsai_results(folder, device)
    fem_results(folder, device, load("nodes", 3, wp.vec3))
    fem_quadratic_results(folder, device)
    texture_results(
        folder, device, load("texcoords", 3, wp.vec3, True), load("levels", 1, wp.float32, True)
    )

    for name in ("adam", "sgd"):
        params = wp.clone(angles)
        if name == "adam":
            solver = optim.Adam([params], lr=0.01)
        else:
            solver = optim.SGD([params], lr=0.01, momentum=0.8, weight_decay=0.05, nesterov=True)
        for i in range(7):
            solver.step([angles if i % 2 == 0 else samples[:, 0].contiguous()])
        save(name, params)

    # Use distinct buffers in the reference implementation so it never needs
    # to recover a primal overwritten by an in-place integration step.
    x, v = x0, v0
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        for _ in range(5):
            x1 = wp.empty_like(x, requires_grad=True)
            v1 = wp.empty_like(v, requires_grad=True)
            wp.launch(advance, n, inputs=[x, v, acc], outputs=[x1, v1], device=device)
            x, v = x1, v1
        wp.launch(total_energy, n, inputs=[x], outputs=[loss], device=device)
    tape.backward(loss=loss)
    for name, value in (
        ("x_final", x),
        ("v_final", v),
        ("loss", loss),
        ("dx", x0.grad),
        ("dv", v0.grad),
        ("da", acc.grad),
    ):
        save(name, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("device", choices=["cpu", "cuda:0"])
    args = parser.parse_args()
    generate(args.folder, args.device)
