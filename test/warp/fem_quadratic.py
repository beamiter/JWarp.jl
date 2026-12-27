"""Continuous P2 forms on a folded surface and a pair of tetrahedra."""

import itertools

import numpy as np
import warp as wp
from warp import fem, sparse


@fem.integrand
def quadratic_diffusion(s: fem.Sample, u: fem.Field, v: fem.Field, tensor: wp.mat33, mass: float):
    return wp.dot(fem.grad(v, s), tensor * fem.grad(u, s)) + mass * v(s) * u(s)


@fem.integrand
def quadratic_mass(s: fem.Sample, u: fem.Field, v: fem.Field):
    return v(s) * u(s)


@fem.integrand
def quadratic_energy(s: fem.Sample, u: fem.Field):
    g = fem.grad(u, s)
    return 1.25 * wp.dot(g, g) + 0.75 * u(s) * u(s)


def canonical_nodes(space, points, cells):
    # Match the two global numbering conventions by positions. The test
    # geometries have distinct vertices and distinct edge midpoints.
    edges = sorted({tuple(sorted(e)) for c in cells for e in itertools.combinations(c, 2)})
    mids = np.stack([(points[a] + points[b]) * 0.5 for a, b in edges])
    expected = np.concatenate((points, mids))
    actual = space.node_positions().numpy()
    dist = np.linalg.norm(expected[:, None, :] - actual[None, :, :], axis=2)
    order = np.argmin(dist, axis=1)
    assert len(np.unique(order)) == space.node_count() == len(expected)
    np.testing.assert_allclose(actual[order], expected, atol=1e-6, rtol=0.0)
    return order, actual[order]


def quadratic_case(folder, device, geometry, prefix, vertices, cells):
    points = np.array(vertices, dtype=np.float32)
    positions = wp.array(points, dtype=wp.vec3, device=device, requires_grad=True)
    mesh = geometry(wp.array(cells, dtype=wp.int32, device=device), positions)
    space = fem.make_polynomial_space(mesh, degree=2)
    order, nodes = canonical_nodes(space, points, cells)
    nodes.tofile(folder / (prefix + "_nodes"))
    domain = fem.Cells(mesh)
    isotropic = wp.mat33(1.25, 0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.0, 1.25)
    tensor = wp.mat33(2.0, 0.25, -0.5, 0.5, 1.0, 0.0, 0.0, -0.25, 3.0)
    basis = [wp.array(e, device=device) for e in np.eye(len(order), dtype=np.float32)[order]]
    forms = []
    for region, integrand, params in (
        (domain, quadratic_diffusion, {"tensor": isotropic, "mass": 0.75}),
        (domain, quadratic_diffusion, {"tensor": tensor, "mass": 0.0}),
        (domain, quadratic_mass, {}),
        (fem.BoundarySides(mesh), quadratic_mass, {}),
    ):
        matrix = fem.integrate(
            integrand,
            quadrature=fem.RegularQuadrature(domain=region, order=4),
            fields={
                "v": fem.make_test(space=space, domain=region, device=device),
                "u": fem.make_trial(space=space, domain=region),
            },
            values=params,
            device=device,
        )
        forms.append(np.stack([sparse.bsr_mv(matrix, e).numpy()[order] for e in basis]))
    np.stack(forms).tofile(folder / (prefix + "_forms"))

    field = space.make_field()
    values = np.empty(len(order), dtype=np.float32)
    values[order] = ((7 * np.arange(len(order)) + 3) % 17 - 8) / 16
    field.dof_values = wp.array(values, device=device, requires_grad=True)
    result = wp.empty(1, dtype=wp.float32, device=device, requires_grad=True)
    with wp.Tape() as tape:
        fem.integrate(
            quadratic_energy,
            quadrature=fem.RegularQuadrature(domain=domain, order=4),
            fields={"u": field},
            output=result,
            device=device,
        )
    tape.backward(loss=result)
    result.numpy().tofile(folder / (prefix + "_energy"))
    field.dof_values.grad.numpy()[order].tofile(folder / (prefix + "_dofs"))
    positions.grad.numpy().tofile(folder / (prefix + "_shape"))


def fem_quadratic_results(folder, device):
    with wp.ScopedDevice(device):
        base = [[0, 0, 0], [1, 0, 0.25], [0, 1, 0.125]]
        quadratic_case(
            folder, device, fem.Trimesh3D, "p2_tri",
            base + [[1, 1, -0.125]], [[0, 1, 2], [2, 1, 3]],
        )
        quadratic_case(
            folder, device, fem.Tetmesh, "p2_tet",
            base + [[0.125, 0.25, 1], [0.25, 0.25, -0.75]], [[0, 1, 2, 3], [0, 2, 1, 4]],
        )
