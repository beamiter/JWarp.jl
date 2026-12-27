# Rebuildable sparse volumes

A `VolumeWorkspace` reserves space for changing sparse volume topology.
Use a workspace for moving point clouds, simulation grids or batched
CUDA graph replay. [Integer transfers](VOLUME_TRANSFERS.md) and continuous
sampling read the current topology directly. A static `IndexVolume` is
sufficient if the set of occupied voxels stays fixed.

## Build and update

```julia
using JWarp

sites = [(0,0,0), (1,0,0), (0,0,0), (9,0,0)]
grid = VolumeWorkspace(sites; max_active_voxels=3)
@assert only(grid.status) == VOLUME_REBUILD_SUCCESS
@assert volume_voxel_count(grid) == 3
@assert volume_capacity(grid) == 3

field = volume_field(grid; background=Float32[-2])
batch_volume_store!(field, sites, Float32[1,2,3,4])
@assert volume_lookup(field, 0,0,0) == 3
saved = volume_snapshot(field)

mask = Int32[1,0,1,0]
rebuild!(grid, sites; point_mask=mask, field)
@assert volume_voxel_count(field) == 1
@assert volume_lookup(field, 0,0,0) == -2
@assert volume_lookup(saved, 0,0,0) == 3
```

Supply integer triples in index space or Vec3 samples in world space.
An N by 3 matrix is valid for both formats. World points use the inverse
affine transform and round to the nearest voxel center. Exact half ties
activate the greater index on each axis. A zero mask entry skips its
point, including validation. A host integer or one-element integer array
passed as `count` limits the active input prefix. The number of rows must
fit `max_points`, which defaults to the initial input length.

The topology is shared. `volume_field(grid, data)` attaches a vector
of length `volume_capacity(grid)`. A successful rebuild can change the
coordinate at any storage slot. Pass `field` to reset its entire payload
to the current background on success. Other attached vectors retain
their old values. Refill them in the new storage order as needed.

`volume_voxels(grid)` returns active coordinates in payload order,
grouped by upper block, lower block, tile and local xyz. `volume_snapshot`
creates an independent static grid or field in lexicographic xyz order.
A snapshot also copies any trainable background array. Both allocating
queries read an active count on the host.

## Allocate by tile

```julia
tiles = VolumeWorkspace([(-1,0,0), (0,0,0), (7,0,0)]; kind=:tiles)
@assert volume_tile_count(tiles) == 2
@assert volume_voxel_count(tiles) == 1024
@assert sort(volume_tiles(tiles)) == [(-8,0,0), (0,0,0)]

static = volume_by_tiles([(0,0,0), (7,0,0)]; background=1f0)
@assert volume_voxel_count(static) == 512
@assert volume_lookup(static, 7,7,7) == 1
```

Tile mode activates all 512 voxels in every touched 8 by 8 by 8 tile.
Coordinates are aligned down to multiples of eight, including for
negative indices. `volume_by_tiles` builds an exactly sized static field.
Pass `background=nothing` for a static `IndexVolume`. The workspace stores
a single directory entry per tile until a payload is attached.

## Capacity and status

`volume_rebuild_info(grid)` reports capacities. In voxel mode, set
`max_active_voxels` and `max_leaf_nodes`. In tile mode, set `max_tiles`.
Both accept `max_lower_nodes` and `max_upper_nodes`. The lower and upper
blocks span 128 and 4096 voxels per axis. The workspace uses sorted
integer keys and prefix sums. It implements these geometric counts
without allocating a NanoVDB tree.

A build returns the workspace and updates `grid.status[1]`. Zero means
success. Multiple failure flags can be set together.

| Flag | Value | Meaning |
| --- | ---: | --- |
| `VOLUME_REBUILD_LEAF_CAPACITY_EXCEEDED` | 1 | Too many occupied tiles |
| `VOLUME_REBUILD_LOWER_CAPACITY_EXCEEDED` | 2 | Too many lower blocks |
| `VOLUME_REBUILD_UPPER_CAPACITY_EXCEEDED` | 4 | Too many upper blocks |
| `VOLUME_REBUILD_VOXEL_CAPACITY_EXCEEDED` | 8 | Too many active voxels |
| `VOLUME_REBUILD_INVALID_INPUT` | 16 | An active coordinate is invalid or a device count is out of bounds |

A failed build preserves the last successful topology and any attached
payload. A failed initial build leaves an empty grid. For capacity
failures, `grid.required` holds the requested counts in voxel, leaf,
lower and upper order. The host query `volume_active_stats(grid)` reports
the active counts. Coordinates and active counts must fit signed Int32.
A malformed array shape or incompatible backend raises an exception
before the build.

## Replay and derivatives

For CUDA graphs, allocate and warm up outside capture. Reuse the same
buffers with tape recording off. `volume_voxels!(out, grid)` and
`volume_tiles!(out, grid)` write only the active prefix of a capacity-sized
vector of `NTuple{3,Int32}`. Inspect status on the device before consuming
a new topology or read it after replay. In a kernel, `volume_voxel_count`,
`volume_tile_count` and `volume_lookup_index` follow the latest build.
Use raw sites with a live field and reserve a `VolumeStoreWorkspace` for
graph-safe deterministic overwrites. A fixed `VolumeLookupPlan` requires
a static topology. Serialize calls sharing a workspace.

The built-in tape treats the activation decisions and topology as
discrete. Sampling saves the directory needed for its stencil, so a later
rebuild cannot change its derivatives. Integer transfers save their
resolved addresses. With a field supplied to `rebuild!`, the derivative
of a successful reset passes every slot's sensitivity to a trainable
one-element background. A failed reset leaves sensitivities unchanged.
Use [sparse Marching Cubes](SPARSE_ISOSURFACE.md#extract-a-volume) to
differentiate vertex positions on a live scalar field.

The [Warp fixtures](../test/warp/volume_workspace.py) compare occupied
coordinates, coordinate-to-payload associations, tile origins, node counts,
status flags and payload resets. The [CUDA tests](../test/volume_workspace_cuda.jl)
cover changing masks, invalid counts, capacity failure and recovery.
