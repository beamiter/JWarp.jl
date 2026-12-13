"""A direct tree traversal to check the sparse Julia Jacobian and its adjoint."""

import numpy as np
import warp as wp


@wp.kernel
def origin_twists(
    parent: wp.array[int],
    starts: wp.array[int],
    axes: wp.array[wp.spatial_vector],
    rates: wp.array[float],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    j = int(i)
    total = wp.spatial_vector()
    while j >= 0:
        for k in range(starts[j], starts[j + 1]):
            total += rates[k] * axes[k]
        j = parent[j]
    out[i] = total


@wp.kernel
def link_velocities(
    twists: wp.array[wp.spatial_vector],
    centers: wp.array[wp.vec3],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = wp.spatial_vector(wp.spatial_top(twists[i]), wp.velocity_at_point(twists[i], centers[i]))


def articulation_results(folder, device, points, angular, linear, rates):
    # Four links per independent scene. Link 1 is fixed to 0, link 2 has
    # two axes and link 3 is a child of link 2.
    count = len(points) // 4
    n = 4 * count
    parent = np.array([[-1, j, j, j + 2] for j in range(0, n, 4)], dtype=np.int32).ravel()
    starts = np.zeros(n + 1, dtype=np.int32)
    starts[1:] = np.cumsum(np.tile([1, 0, 2, 1], count))
    x, w, v = (a.numpy()[:n].copy() for a in (points, angular, linear))
    axes = wp.array(np.hstack((w, v)), dtype=wp.spatial_vector, device=device, requires_grad=True)
    p = wp.array(x, dtype=wp.vec3, device=device, requires_grad=True)
    q = wp.array(rates.numpy()[:n].copy(), dtype=float, device=device, requires_grad=True)
    # Keep the accumulated twist available to the point-velocity adjoint.
    # Warp 1.20.1 does not replay the dynamic loop's local sum in reverse.
    origin = wp.empty(n, dtype=wp.spatial_vector, device=device, requires_grad=True)
    twists = wp.empty_like(origin, requires_grad=True)
    inputs = [wp.array(parent, device=device), wp.array(starts, device=device), axes, q]
    tape = wp.Tape()
    with tape:
        wp.launch(origin_twists, n, inputs=inputs, outputs=[origin], device=device)
        wp.launch(link_velocities, n, inputs=[origin, p], outputs=[twists], device=device)
    wrenches = wp.array(np.hstack((v, x)), dtype=wp.spatial_vector, device=device)
    tape.backward(grads={twists: wrenches})
    # d(force · (omega × center))/dcenter = force × omega.
    np.testing.assert_allclose(p.grad.numpy(), np.cross(x, origin.numpy()[:, :3]), atol=2e-5, rtol=2e-5)
    for name, array in (
        ("link_velocities", twists),
        ("joint_forces", q.grad),
        ("daxes", axes.grad),
        ("dcenters", p.grad),
    ):
        array.numpy().tofile(folder / name)
