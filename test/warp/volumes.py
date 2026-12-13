"""External scalar fields on a sparse volume with holes and mixed signs."""

import numpy as np
import warp as wp


@wp.kernel
def sparse_sample(
    volume: wp.uint64,
    points: wp.array[wp.vec3],
    values: wp.array[float],
    background: wp.array[float],
    out: wp.array[float],
    gradients: wp.array[wp.vec3],
):
    i = wp.tid()
    g = wp.vec3()
    out[i] = wp.volume_sample_grad_index(volume, points[i], wp.Volume.LINEAR, values, background[0], g)
    gradients[i] = g


def sparse_volume_results(folder, device, positions):
    # Allocate from world points too. Include negative half ties and a mask.
    ties = np.array([(i - 3.5, 4 * i, 0) for i in range(8)], dtype=np.float32)
    world = np.concatenate((positions.numpy(), ties))
    origin = np.array((0.5, -1.0, 0.0), dtype=np.float32)
    step = np.array((0.5, 1.0, 2.0), dtype=np.float32)
    mask = wp.array(np.arange(len(world), dtype=np.int32) % 4, device=device)
    active = wp.Volume.allocate_by_voxels(
        wp.array(world * step + origin, dtype=wp.vec3, device=device),
        voxel_size=tuple(step),
        translation=tuple(origin),
        point_mask=mask,
        device=device,
    )
    cells = active.get_voxels().numpy().reshape(-1, 3)
    cells[np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))].tofile(folder / "active_voxels")
    axis = range(-2, 3)
    coords = [(x, y, z) for x in axis for y in axis for z in axis if (x + y + z) % 3]
    raw = np.array(coords[::-1] + coords[:19], dtype=np.int32)
    points = wp.array(raw, dtype=wp.vec3i, device=device)
    volume = wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device)
    xyz = volume.get_voxels().numpy().reshape(-1, 3)
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    np.testing.assert_array_equal(xyz[order], coords)
    x, y, z = xyz.T
    data = ((x * y * z + 4 * x - 2 * y + z) / 8.0).astype(np.float32)
    field = wp.array(data, device=device, requires_grad=True)
    bg = wp.full(1, 0.125, device=device, requires_grad=True)
    p = wp.array(positions.numpy() * 1.75, dtype=wp.vec3, device=device, requires_grad=True)
    n = len(p)
    samples = wp.empty(n, dtype=wp.float32, device=device, requires_grad=True)
    gradients = wp.empty(n, dtype=wp.vec3, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(
            sparse_sample,
            n,
            inputs=[volume.id, p, field, bg],
            outputs=[samples, gradients],
            device=device,
        )
    tape.backward(
        grads={
            samples: wp.full(n, 0.25, device=device),
            gradients: wp.full(n, wp.vec3(0.25, -0.375, 0.5), dtype=wp.vec3, device=device),
        }
    )
    samples.numpy().tofile(folder / "fields")
    gradients.numpy().tofile(folder / "field_gradients")
    p.grad.numpy().tofile(folder / "dfield_points")
    field.grad.numpy()[order].tofile(folder / "dfield")
    bg.grad.numpy().tofile(folder / "dbackground")
