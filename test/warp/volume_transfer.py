"""Exact integer voxel transfers on a payload volume and an index volume."""

import numpy as np
import warp as wp


@wp.kernel
def write_payload(volume: wp.uint64, sites: wp.array[wp.vec3i], values: wp.array[float]):
    i = wp.tid()
    p = sites[i]
    wp.volume_store_f(volume, p[0], p[1], p[2], values[i])


@wp.kernel
def read_payload(volume: wp.uint64, sites: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    p = sites[i]
    out[i] = wp.volume_lookup_f(volume, p[0], p[1], p[2])


@wp.kernel
def add_external(
    volume: wp.uint64,
    sites: wp.array[wp.vec3i],
    values: wp.array[float],
    data: wp.array[float],
    background: wp.array[float],
):
    i = wp.tid()
    p = sites[i]
    slot = wp.volume_lookup_index(volume, p[0], p[1], p[2])
    if slot >= 0:
        wp.atomic_add(data, slot, values[i])
    else:
        wp.atomic_add(background, 0, values[i])


@wp.kernel
def read_external(
    volume: wp.uint64,
    sites: wp.array[wp.vec3i],
    data: wp.array[float],
    background: wp.array[float],
    out: wp.array[float],
):
    i = wp.tid()
    p = sites[i]
    slot = wp.volume_lookup_index(volume, p[0], p[1], p[2])
    if slot >= 0:
        out[i] = data[slot]
    else:
        out[i] = background[0]


def volume_transfer_results(folder, device):
    def sites(coords):
        return wp.array(np.asarray(coords, dtype=np.int32), dtype=wp.vec3i, device=device)

    axis = range(8)
    block = [(x, y, z) for x in axis for y in axis for z in axis]
    x, y, z = np.indices((8, 8, 8))
    initial = ((3 * x + 5 * y - 7 * z) / 32).astype(np.float32)
    payload = wp.Volume.load_from_numpy(initial, bg_value=-1.25, device=device)
    # Native stores cover unique active sites. The repeated-site last-writer
    # rule is a JWarp extension tested independently in the portable suite.
    writes = sites([(x, y, z) for x, y, z in block if (x + 2 * y - 3 * z) % 5 == 0])
    values = wp.array(((np.arange(len(writes)) % 13 - 6) / 8).astype(np.float32), device=device)
    wp.launch(write_payload, len(writes), inputs=[payload.id, writes, values], device=device)
    probes = sites(block + [(-1, 0, 0), (0, 8, 7), (123, -1, 0)])
    out = wp.empty(len(probes), dtype=wp.float32, device=device)
    wp.launch(read_payload, len(probes), inputs=[payload.id, probes], outputs=[out], device=device)
    out.numpy().tofile(folder / "payload_transfer")

    axis = range(-2, 3)
    box = [(x, y, z) for x in axis for y in axis for z in axis]
    active = [(x, y, z) for x, y, z in box if (x - y + z) % 4]
    volume = wp.Volume.allocate_by_voxels(sites(active), voxel_size=1.0, device=device)
    xyz = volume.get_voxels().numpy().reshape(-1, 3)
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    np.testing.assert_array_equal(xyz[order], active)
    x, y, z = xyz.T
    data = wp.array(((x * y - z) / 8).astype(np.float32), device=device, requires_grad=True)
    background = wp.full(1, -0.75, device=device, requires_grad=True)
    queries = sites(box + box[::-3] + [(0, 0, 0), (4097, -4, 17)])
    n = len(queries)
    increments = wp.array(((np.arange(n) % 11 - 5) / 8).astype(np.float32), device=device, requires_grad=True)
    samples = wp.empty(n, dtype=wp.float32, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(
            add_external,
            n,
            inputs=[volume.id, queries, increments],
            outputs=[data, background],
            device=device,
        )
        wp.launch(
            read_external,
            n,
            inputs=[volume.id, queries, data, background],
            outputs=[samples],
            device=device,
        )
    seed = wp.array(((np.arange(n) % 17 - 8) / 4).astype(np.float32), device=device)
    tape.backward(grads={samples: seed})
    samples.numpy().tofile(folder / "voxel_transfer")
    increments.grad.numpy().tofile(folder / "dvoxel_increments")
    data.grad.numpy()[order].tofile(folder / "dvoxel_payload")
    background.grad.numpy().tofile(folder / "dvoxel_background")
