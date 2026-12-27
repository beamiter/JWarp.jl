# Sparse Marching Cubes

Sparse extraction produces triangles from selected cells of an integer
lattice. It uses the same winding and [triangulation](ISOSURFACE.md#marching-cubes)
as dense Marching Cubes. Supply a list of cell coordinates and samples,
extract a sparse volume or let an octree find candidate cells by querying
a callable field in batches.
The [sphere example](../examples/sparse_marching_cubes.jl) reports field
evaluation counts and differentiates a radius measurement.

## Supply occupied cells

A cell at `(i,j,k)` spans from that minimum corner to `(i+1,j+1,k+1)`.
The world position of lattice node `(0,0,0)` is `origin`. A scalar
`cell_width` or three spacings scale the axes. For a general affine
transform, provide `basis` in place of `cell_width`.

```julia
using JWarp

cells = [(1, 0, 0), (0, 0, 0)]
offsets = ((0,0,0), (1,0,0), (1,1,0), (0,1,0),
           (0,0,1), (1,0,1), (1,1,1), (0,1,1))
values = Float32[c[2]+d[2]-0.25 for c in cells, d in offsets]
verts, indices = sparse_marching_cubes_from_cells(cells, values)
@assert length(verts) == 6 && length(indices) == 12
@assert all(p -> p.y == 0.25f0, verts)
```

The cells can be a vector of integer triples or a matrix with three
columns. The Float32 or Float64 sample matrix has one row per cell and
eight columns in the offset order above, following Warp's convention.
Two cells sharing an edge share the vertex on that edge. Without a cell
on the other side of a face, an open surface can end there. Omit a
crossing cell and its triangles will be missing.

Coordinates may be negative and widely separated. Every corner coordinate
must fit Int32. Cell rows must be unique, and the total number of corner
occurrences must fit Int32. The storage requirement depends on the number
of cells and their corners. A large gap between cells needs no extra
storage.

## Reuse a sparse lattice

```julia
grid = SparseCellGrid(cells; precision=Float32)
nodes = volume_voxels(grid.corners)
samples = Float32[p[2]-0.25 for p in nodes]
@assert length(nodes) == 12
@assert samples[grid.corner_indices] == values

field = volume_field(grid.corners, samples)
@assert volume_lookup(field, 1, 0, 0) == -0.25f0
result = sparse_marching_cubes_from_cells(grid, samples)
@assert result.verts == verts && result.indices == indices
```

A `SparseCellGrid` retains one [`IndexVolume`](COMPATIBILITY.md#volumes)
of unique nodes and a cell-to-corner map. Volumes treat each lattice node
as a voxel center. Marching Cubes treats that same node as a cell corner.
No half-cell translation is needed to exchange the samples. Passing the
prepared grid again reuses the map and rebuilds the surface, allowing
sign changes.

With repeated samples in a cell matrix, all occurrences of a shared corner
should agree. The first supplying row determines both the interpolated
position and its derivative. Use a vector in `grid.corners` storage order
for one independent variable per node.

```julia
tape = Tape()
points, ids = sparse_marching_cubes_from_cells(grid, samples; tape)
backward!(tape, points; seed=Vec3f(0, 1, 0))
@assert array_sum(gradient(tape, samples)) == -6
motion = jvp(tape, points, samples => 1.0f0)
@assert motion == fill(Vec3f(0, -1, 0), 6)
```

The input and output share a backend. The one-shot method can also copy
host cell coordinates to a device sample matrix's backend. For repeated
device calls, build the grid from device coordinates. Construction sorts
corner occurrences and reads a count on the host. Extraction reads the
output sizes on the host. Keep the topology arrays unchanged.

## Extract a volume

The eight cells surrounding one negative voxel in a positive background
give an octahedron. Each of its six vertices lies halfway between that
voxel and a neighbor.

```julia
voxel = Volume([(0,0,0)], Float32[-1]; background=Float32[1])
octa = sparse_marching_cubes(voxel)
@assert length(octa.verts) == 6 && length(octa.indices) == 24
@assert all(p -> norm(p) == 0.5f0, octa.verts)

incident = SparseCellGrid(voxel)
tape = Tape()
points, ids = sparse_marching_cubes_from_cells(incident, voxel; tape)
backward!(tape, points; seed=points)
@assert gradient(tape, voxel.data) == Float32[-0.75]
@assert gradient(tape, voxel.background) == Float32[-0.75]
```

For a sparse volume, the default search covers each cell touching an
active voxel once, with a one-node halo at the active bounds. The halo
must fit in signed Int32 coordinates. A dense volume uses the finite
extent of its samples as in [dense Marching Cubes](ISOSURFACE.md#marching-cubes).
Pass explicit cells or a prepared grid to select a smaller region in
either representation. The grid and volume must have matching precision,
origin and basis. Reflections reverse the triangle winding so normals
continue to point toward increasing field values.

The [integer lookup](VOLUME_TRANSFERS.md) at each unique corner propagates
derivatives to stored values and a one-element background array. All
missing entries share that one background parameter. A background passed
by value remains constant.

A field on a [rebuildable grid](VOLUME_WORKSPACES.md) uses its current
active coordinates. Passing the field directly rebuilds the incident
cell set. A prepared `SparseCellGrid` always selects the same cells,
even when the active voxel set changes.

## Search an implicit field

```julia
sphere(points) = norm.(points) .- 0.56f0
lower, upper = Vec3f(-1), Vec3f(1)
sparse = sparse_marching_cubes(sphere, 33, 33, 33;
    lower, upper, return_stats=true)
@assert sparse.stats.field_evaluations < 33^3

leaves, width = lipschitz_octree(sphere, lower, 2, 5)
@assert width == 0.0625f0
@assert length(leaves) == sparse.stats.leaf_cells
```

The callback receives a vector of Vec3 points and returns one finite
scalar per point, with matching backend and precision. The default
prototype is a CPU Float32 vector. Pass an existing scalar or Vec3
array as `prototype` to select its backend and precision. The prototype's
values are unused.

For a signed distance field use the default `lipschitz_bound=1`. More
generally choose a bound `L` such that `abs(f(x)-f(y)) ≤ L*norm(x-y)`
throughout the root. A cell of side lengths `h` can contain a crossing
only if the center value lies within `L*norm(h)/2` of the threshold.
Each surviving cell is split into eight children until the requested
resolution is reached. An underestimated bound can omit crossings.

The grid counts and bounds of `sparse_marching_cubes` have the same meaning
as for [dense extraction](ISOSURFACE.md#extract-once). The internal root
starts at `lower`. For each axis it covers as many cells as the largest
requested cell count rounded up to a power of two. This preserves
anisotropic spacing. Center evaluations can extend beyond `upper`. The
final pass removes out-of-bounds leaves before sampling the unique corners.
With `return_stats=true`, the result also reports the internal resolution,
requested cell counts, culled and retained leaf counts, unique corners
and total point evaluations.

For a cubic search without extraction, `lipschitz_octree` returns the
integer minimum corners of retained leaves and their common width. The
root width and maximum depth give `cell_width = root_width / 2^max_depth`.
Depth is limited to 30 by signed coordinates. Both searches read counts
on the host at each level.

## Derivatives and validation

The octree search uses discrete classification and does not record its
center queries on the ambient tape. The final corner batch runs with the
requested tape. A callback using differentiable JWarp operations can
propagate derivatives further to the field's parameters. Custom kernels
can also stop the tape at the final samples, as in the
[sphere example](../examples/sparse_marching_cubes.jl). Derivatives hold
the selected cells, node classifications, thresholds and coordinate
transform fixed.

The [live Warp checks](../test/warp/isosurface.py) compare vertices,
per-cell triangle counts, directed contours and corner adjoints. They also
compare leaf ordering, cell width and octree diagnostics. The
[portable suite](../test/isosurface_sparse.jl) checks against dense
extraction, finite differences and a volume sampling callback.
