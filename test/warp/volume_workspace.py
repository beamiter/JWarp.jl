"""Live sparse volume rebuilds, tile allocation and status flags."""

import numpy as np
import warp as wp

from volume_transfer import read_payload, write_payload


@wp.kernel
def lookup_labels(
    volume: wp.uint64,
    points: wp.array[wp.vec3i],
    labels: wp.array[wp.int32],
    out: wp.array[wp.int32],
):
    i = wp.tid()
    p = points[i]
    slot = wp.volume_lookup_index(volume, p[0], p[1], p[2])
    if slot >= 0:
        out[i] = labels[slot]
    else:
        out[i] = 0


def _ordered(points, active_count):
    # Warp's rebuildable output buffers are capacity-sized. Their inactive
    # suffix is unspecified and must be excluded before canonical sorting.
    xyz = points.numpy().reshape(-1, 3)[:active_count]
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    return xyz[order], order


def volume_workspace_results(folder, device):
    def sites(coords):
        return wp.array(np.asarray(coords, dtype=np.int32), dtype=wp.vec3i, device=device)

    raw = [
        (
            (i % 5 - 2) * 4096 + ((i // 5) % 4) * 128 + ((i // 20) % 2) * 8 + i % 3,
            ((i // 40) % 2 - 1) * 128 + i % 7,
            ((i // 80) % 2 - 1) * 8 + i % 5,
        )
        for i in range(449)
    ]
    coordinates = raw + raw[::3][::-1]
    points = sites(coordinates)
    mask = wp.array(np.arange(len(points), dtype=np.int32) % 4, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)
    initial = sites([(1, 2, 3)])
    grid = wp.Volume.allocate_by_voxels(
        initial,
        voxel_size=1.0,
        device=device,
        status=status,
        max_active_voxels=512,
        max_leaf_nodes=192,
        max_lower_nodes=96,
        max_upper_nodes=24,
    )
    grid.rebuild(points, status=status, point_mask=mask)
    assert int(status.numpy()[0]) == wp.Volume.REBUILD_SUCCESS
    counts = grid.get_active_stats()
    xyz, order = _ordered(grid.get_voxels(), counts.voxel_count)
    xyz.tofile(folder / "rebuilt_voxels")
    _ordered(grid.get_tiles(), counts.leaf_node_count)[0].tofile(folder / "rebuilt_leaves")
    # Canonicalize storage order by assigning a label to each spatial site.
    labels = np.zeros(len(xyz), dtype=np.int32)
    labels[order] = np.arange(1, len(xyz) + 1, dtype=np.int32)
    out = wp.empty(len(points), dtype=wp.int32, device=device)
    wp.launch(
        lookup_labels,
        len(points),
        inputs=[grid.id, points, wp.array(labels, device=device)],
        outputs=[out],
        device=device,
    )
    out.numpy().tofile(folder / "rebuilt_slots")
    info = grid.get_rebuild_info()
    stats = list(counts) + [
        info.max_voxel_count,
        info.max_leaf_node_count,
        info.max_lower_node_count,
        info.max_upper_node_count,
    ]

    origin, spacing = (1.0, -2.0, 0.25), (0.5, 2.0, 0.25)
    offsets = [-8.5, -8.25, -0.5, 7.25, 7.5, 15.5]
    coords = np.array([(x, 16 * i + 0.125, 0.25) for i, x in enumerate(offsets)], dtype=np.float32)
    world = wp.array(coords * spacing + origin, dtype=wp.vec3, device=device)
    volume = wp.Volume.allocate_by_tiles(
        world,
        voxel_size=spacing,
        translation=origin,
        bg_value=2.5,
        max_tiles=8,
        device=device,
        status=status,
    )
    assert int(status.numpy()[0]) == wp.Volume.REBUILD_SUCCESS
    counts = volume.get_active_stats()
    nodes = _ordered(volume.get_voxels(), counts.voxel_count)[0]
    nodes.tofile(folder / "rebuilt_tile_nodes")
    origins = _ordered(volume.get_tiles(), counts.leaf_node_count)[0]
    origins.tofile(folder / "rebuilt_tiles")
    stats.extend(counts)
    np.asarray(stats, dtype=np.int32).tofile(folder / "rebuilt_stats")
    addresses = sites(origins)
    writes = wp.array(np.arange(len(addresses), dtype=np.float32), device=device)
    values = wp.empty_like(writes)
    wp.launch(write_payload, len(writes), inputs=[volume.id, addresses, writes], device=device)
    wp.launch(read_payload, len(writes), inputs=[volume.id, addresses], outputs=[values], device=device)
    before = values.numpy().copy()
    volume.rebuild(world, status=status)
    wp.launch(read_payload, len(writes), inputs=[volume.id, addresses], outputs=[values], device=device)
    np.concatenate((before, values.numpy())).tofile(folder / "rebuilt_payloads")

    small = wp.Volume.allocate_by_voxels(
        initial,
        voxel_size=1.0,
        device=device,
        max_active_voxels=2,
        max_leaf_nodes=1,
        max_lower_nodes=1,
        max_upper_nodes=1,
    )
    flags = []
    for coords in (
        [(1, 2, 3), (3, 3, 3), (4, 5, 6)],
        [(0, 0, 0), (8, 0, 0)],
        [(0, 0, 0), (128, 0, 0)],
        [(0, 0, 0), (4096, 0, 0), (8192, 0, 0)],
        [(1, 2, 3)],
    ):
        small.rebuild(sites(coords), status=status)
        flags.append(int(status.numpy()[0]))
    np.asarray(flags, dtype=np.int32).tofile(folder / "rebuilt_flags")
