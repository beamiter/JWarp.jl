# Integer voxel transfers

Use integer sites to read, overwrite or accumulate values in a dense or
sparse [volume](COMPATIBILITY.md#volumes). Each site is an index-space
voxel coordinate. Integer lookup preserves distinct coordinates beyond
the exact range of Float32. Use `batch_volume_sample!` for interpolation
or for derivatives with respect to continuous query positions.

## Gather and update

```julia
using JWarp

layout = IndexVolume([(-1,0,0), (0,0,0), (1,0,0)])
data = Float32[1,2,3]
background = Float32[-2]
field = volume_field(layout, data; background)
sites = [(-1,0,0), (7,0,0), (-1,0,0), (0,0,0)]
out = similar(data, length(sites))
batch_volume_lookup!(out, field, sites)
@assert out == Float32[1,-2,1,2]

plan = VolumeLookupPlan(layout, sites)
@assert plan.indices == [1,0,1,2]
@assert plan.last == [false,false,true,true]
```

Supply a vector of integer triples or a matrix with three columns.
For a fixed query list, a `VolumeLookupPlan` resolves the sites to
one-based storage slots and uses zero for missing voxels. Its `last`
mask marks only the last query for each active voxel. Repeated sites,
out-of-bounds coordinates and empty batches are valid. Coordinates
outside the signed Int32 range always miss.

| Operation | Repeated active site | Missing site |
| --- | --- | --- |
| `batch_volume_lookup!(out, field, sites)` | Read for every query | Read the background |
| `batch_volume_store!(field, sites, values)` | Last input row wins | Ignore |
| `batch_volume_add!(field, sites, values)` | Sum all contributions | Ignore by default |

An add with `accumulate_background=true` sums missing contributions into
a mutable one-element background array. This makes the add the transpose
of lookup on the combined payload and background. Atomic addition allows
different floating point summation orders. Neither update allocates new
voxels.

## Differentiate a sequence of transfers

```julia
x = Float32[5,7,9,11]
y = Float32[1,2,3,4]
tape = Tape()
record!(tape) do
    batch_volume_store!(field, plan, x)
    batch_volume_add!(field, plan, y; accumulate_background=true)
    batch_volume_lookup!(out, field, plan)
end
@assert out == Float32[13,0,13,15]
backward!(tape, out; seed=1.0f0)
@assert gradient(tape, x) == Float32[0,0,2,1]
@assert gradient(tape, y) == Float32[2,1,2,1]
@assert gradient(tape, background) == Float32[1]
dy = jvp(tape, out, x => 1.0f0, y => 2.0f0, background => 3.0f0)
@assert dy == Float32[5,5,5,3]
```

The payload and transfer vectors must have matching element types.
Float32, Float64, Vec3f and Vec3d support the built-in tape and JVP.
Int32 supports primal transfers only. A by-value background is constant.
An overwrite routes derivatives only to the last writer and clears the
derivative of the old value in that voxel. Additions pass derivatives to
every contributor and the old voxel value.

The lookup addresses are discrete. A tape saves one integer slot per
raw query and a Boolean mask for raw stores. Query coordinates can
change after recording. Prepared operations reuse the plan without an
extra mapping snapshot. Keep its arrays and the volume topology unchanged
throughout use and differentiation.

## Storage, streams and replay

Build a plan from either an `IndexVolume` or a `Volume`. Sparse fields
created by `volume_field` can reuse a plan for their shared index array.
Dense fields need identical dimensions and integer index origins. The
world-space origin and basis do not affect integer indexing. Sorting for
last-writer selection uses scratch space proportional to the query count.

Use arrays on the same backend. A write destination must be disjoint
from all other input and output buffers, including the query list and
any lookup plan. Recorded operations require independent dense arrays.
The methods accept `workgroupsize`, `stream` and `sync` keywords.

For CUDA graph replay, prepare the lookup plan and warm up the calls
outside capture. Leave tape recording off. All three methods can use a
prepared plan in a graph. Lookup and add can also use raw queries that
change between replays. For changing store sites, allocate scratch once.

```julia
workspace = VolumeStoreWorkspace(sites)
batch_volume_store!(field, sites, x; workspace)
@assert data == Float32[9,11,3]
```

The scratch records the number of sites and their backend. A store can
receive new coordinates each time, including on a field attached to a
[`VolumeWorkspace`](VOLUME_WORKSPACES.md). Such live fields require raw sites. A tape saves the
resolved slots and last-writer flags before the next store can overwrite
the scratch. The [CUDA test](../test/volume_transfer_cuda.jl) covers both
fixed and moving sites.

The [Warp checks](../test/warp/volume_transfer.py) use native payload
reads and stores at unique active coordinates, plus indexed external
fields for repeated reads, atomic additions and derivatives. Deterministic
last-writer selection is a JWarp extension. See the [portable tests](../test/volume_transfer.jl)
for overlap checks, inactive voxels, duplicate writes and forward replay.
[Sparse Marching Cubes](SPARSE_ISOSURFACE.md#extract-a-volume) applies
these lookups to each unique corner of a selected region.
