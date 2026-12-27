# Extracting a surface from a scalar field

JWarp extracts the level set of a dense 3D scalar field on CPU or CUDA.
The [sphere example](../examples/isosurface.jl) integrates over each
extracted triangle mesh and computes the change in area with radius.
Run `julia --project=. examples/isosurface.jl`, or add `--cuda` in an
environment with CUDA.jl.

| Method | One vertex per | Output | Boundary behavior |
| --- | --- | --- | --- |
| `surface_nets` | Connected sheet in a cell | Triangles or quads | Stops at the last contributing sheet |
| `marching_cubes` | Crossing grid edge | Triangles | Reaches the grid boundary |
| [`sparse_marching_cubes`](SPARSE_ISOSURFACE.md) | Crossing edge in selected cells | Triangles | Reaches the selected cells' boundary |

Use the [sparse methods](SPARSE_ISOSURFACE.md) for a list of occupied
cells or a callable field with a known Lipschitz bound.

## Extract once

```julia
using JWarp

grid = -1.0f0:0.5f0:1.0f0
field = [norm(Vec3f(x, y, z))-0.6f0 for x in grid, y in grid, z in grid]
box = (; lower=Vec3f(-1), upper=Vec3f(1))

verts, ids = surface_nets(field; box...)
mesh = Mesh(verts, ids)
@assert length(mesh) == 60

quads = surface_nets(field; box..., topology=:quad)
@assert length(quads.verts) == 32
@assert size(reshape(quads.indices, 4, :)) == (4, 30)

cubes = marching_cubes(field; box...)
@assert length(cubes.verts) == 30
@assert length(Mesh(cubes.verts, cubes.indices)) == 56
```

The input and outputs share a backend. On a GPU, move the field onto the
device before extracting. Float32 and Float64 are supported. Each axis
needs at least two samples. Samples and threshold must be finite.
For a grid of size `(nx, ny, nz)`, `field[1,1,1]` is at `lower` (default
zero) and `field[nx,ny,nz]` is at `upper` (default `(nx-1, ny-1, nz-1)`).
Use increasing bounds. A dense scalar [`Volume`](COMPATIBILITY.md#volumes)
can be passed directly to use its index origin and affine transform.

The return value has fields `verts` and `indices`. The latter contains flat,
one-based Int32 indices. Each group of three is a triangle, or each group
of four a quad with `topology=:quad` in Surface Nets. For negative-inside
signed distance fields, the winding faces outwards. A reflected volume
transform reverses the winding to preserve the physical orientation.
If no faces are produced, both returned arrays are empty.

## Geometry and topology

A sample is inside if `value < threshold`, with default threshold zero.
A tie lies outside. An edge between different classifications yields a
linearly interpolated crossing. At an exact tie, several crossings can
land on the same grid node. This can produce coincident vertices and
zero-area triangles. Use a threshold away from sample values if your
downstream computation requires nondegenerate faces.

Both methods generate their cases from cube connectivity during package
precompilation. Each cube face with two cut edges joins the two crossings.
On checkerboard faces each pair around an outside corner forms an arc.
These arcs form oriented loops in the cell.

### Surface Nets

Each connected sheet in a cell gets a vertex at the average of its
crossings. One cell can have as many as four sheets. Each crossing edge
with four incident cells produces a quad connecting the corresponding
sheets. The two triangles for a quad `(a,b,c,d)` use `(a,b,c)` and
`(a,c,d)`.

Two cells that each have just one checkerboard face in common and fewer
than four inside corners both switch to pairing around the inside corners.
This keeps two separate passes of a surface from sharing a single mesh edge.

A boundary edge with fewer than four cells produces no face. A sheet
whose crossings all lie on boundary edges produces no vertex. A retained
sheet uses **all** its crossings for interpolation. This permits an open
surface to stop short of the grid boundary and keeps every vertex in use.

### Marching Cubes

All cells incident to the same crossing edge share its vertex. Each cell
retains the original face pairing and triangulates its loops separately.
To avoid a diagonal shared with a neighboring cell, interior diagonals
may only connect crossings that lie on different cube faces. The chosen
triangulation minimizes the sum of squared diagonal lengths using the
edge midpoints of a unit cube. These decisions depend only on the signs.

The cell contours and triangle counts agree with Warp in the live checks
below. The interior diagonals and triangle order can differ. On a
nonplanar loop, changing a diagonal changes the surface inside the cell
and can affect area, volume, normals and their derivatives.

## Reuse a topology

```julia
plan = IsoSurfaceNets(field; box...)
moved = similar(field, Vec3f, length(plan))
surface_nets!(moved, plan, field; threshold=0.01f0)
mesh = Mesh(moved, plan.indices)

status = similar(field, Int32, 1)
surface_nets!(moved, plan, field; threshold=0.02f0, check=status)
@assert only(Array(status)) == 1
refit!(mesh)

mc = IsoSurfaceMarchingCubes(field; box...)
points, indices = marching_cubes(mc, field)
marching_cubes!(points, mc, field; threshold=0.01f0)
@assert indices === mc.indices
```

Each constructor classifies the field and builds connectivity on its
backend. A prefix sum of point and face counts makes the output
deterministic. The host reads three Int32 values to check the input and
allocate the final arrays. Grid node indices and the scanned output
counts must fit Int32. The packed scan additionally limits Surface Nets
to `typemax(UInt32) ÷ 4` cells and Marching Cubes to
`typemax(UInt32) ÷ 3` nodes and `typemax(UInt32) ÷ 5` cells. A plan retains
one byte per node, a compact description of each vertex and its index
array. Preserve these buffers throughout reuse.

A plan fixes the grid transform, topology and classification of every
node. Passing the plan to either extractor allocates fresh positions and
shares its index vector. Use the corresponding method ending in `!` to
write a preallocated vector. When updating a mesh with shared vertices,
call `refit!(mesh)` before the next query. Build a new plan and mesh if
the signs change.

- The default `check=true` checks all nodes and raises an error before
  modifying the destination if a classification changed or a sample
  became nonfinite. It reads a scalar on the host.
- A one-element Int32 vector passed as `check` to an in-place method
  receives one on success or zero on failure. Failure preserves the
  previous positions. This allows device code to check success without
  a host synchronization.
- Choose `check=false` only when the caller can guarantee the same
  classifications and finite values. This path visits only active vertices.

Both asynchronous in-place paths support CUDA graph replay after warming
up outside capture. Keep tape recording disabled and use the same
allocations and stream for capture and replay.
See the [graph test](../test/isosurface_cuda.jl).

## Rebuild changing topology in fixed buffers

Choose `IsoSurfaceWorkspace` when samples may cross the level between
frames. Pass the desired method type and a prototype field, along with
the largest vertex and face counts you want to accommodate. Count actual
triangles or quads for `max_faces`. The workspace reserves all output and
classification buffers, including partial sums for the CUDA prefix scan.
Creating it leaves the first extraction to the caller.

```julia
workspace = IsoSurfaceWorkspace(IsoSurfaceMarchingCubes, field;
    box..., max_vertices=30, max_faces=56)
level = fill!(similar(field, 1), 0.0f0)
marching_cubes!(workspace, field; threshold=level)
@assert Array(workspace.counts) == [1, 30, 56]
active = surface_result(workspace)
@assert length(active.indices) == 3*56

fill!(level, 0.2f0)
marching_cubes!(workspace, field; threshold=level)
status, points_needed, faces_needed = Array(workspace.counts)
@assert status == -1 && points_needed > 30 && faces_needed > 56

net_workspace = IsoSurfaceWorkspace(IsoSurfaceNets, field;
    box..., topology=:quad, max_vertices=64, max_faces=64)
surface_nets!(net_workspace, field)
@assert Array(net_workspace.counts) == [1, 32, 30]
```

The in-place call returns the workspace and performs no host readback.
Its `counts` vector contains three Int64 values on the same backend as
the input.

| First value | Meaning | Next two values |
| --- | --- | --- |
| `1` | Success | Active vertex and face counts |
| `0` | Nonfinite sample or device threshold | Both zero |
| `-1` | Insufficient capacity | Required vertex and face counts |
| `-2` | No extraction yet | Unused |

On failure, both output arrays retain their previous contents. A kernel
can inspect the status and use the counts directly. For a checked host
readback, `surface_result(workspace)` raises an error on failure and
returns views of the active prefixes on success. A later successful
extraction overwrites them. Copy them to keep a frame. Unused vertex
positions are zero after success. Ignore all indices beyond the active
prefix.

For CUDA graph replay, warm up the in-place call with the same allocations
outside capture and leave tape recording disabled. Use a one-element
threshold vector matching the field precision and backend to change
the level between replays. Read counts
outside capture or consume them in a kernel. The [CUDA tests](../test/isosurface_cuda.jl)
exercise changing surfaces, empty output, overflow and recovery. Each
concurrent update needs its own workspace.

## Differentiate at fixed topology

```julia
tape = Tape()
surface_nets!(moved, plan, field; tape)
backward!(tape, moved; seed=moved)
dx = gradient(tape, field)
velocity = jvp(tape, moved, field => -1.0f0)
@assert isapprox(-array_sum(dx), array_inner(moved, velocity); rtol=1e-5)
```

For endpoint values `a` and `b`, a crossing is at fraction
`t = (threshold-a)/(b-a)`. Its directional derivative for a constant
threshold is `-((1-t)*da+t*db)/(b-a)`. The tape averages those motions
over each Surface Nets sheet and applies the linear part of the coordinate
transform for both methods. The reverse pass accumulates contributions
to shared nodes with scalar atomics. Small differences in summation
order are possible. Snapshots store one copy of the input field or
only the active samples, whichever uses less space. The latter requires
eight samples per Surface Nets vertex or two per Marching Cubes vertex.

A workspace tape records `workspace.verts` at its full capacity. Seed this
dense vector when running `backward!` or use it as the output of `jvp`.
Inactive vertices have zero derivative after success. A failed extraction
preserves the previous positions and their derivatives. Each recorded
update saves its descriptors, counts and any device threshold, so a later
update may change topology without changing earlier derivatives.

Face indices, classification, the threshold and the coordinate transform
are constants. At an exact threshold the derivative follows the selected
outside classification. A perturbation that changes a sign can change
the number of vertices or faces, so finite differences should stay within
one classification. To differentiate a common level shift, subtract it
from the field and use a direction of minus one at every node.

## Comparison with Warp

The [live Warp checks](../test/warp/isosurface.py) compare positions and
field gradients of a weighted sum for an open surface and all 256 cube
sign patterns. Both implementations traverse cells in x, y, z order with
z varying fastest.

- Surface Nets compares oriented indices in face order. A cell containing
  multiple sheets can assign them different local vertex IDs. For that
  fixture, both sides number vertices by first reference.
- Marching Cubes compares vertex order, triangle count in each cell and
  oriented cell contours. Oppositely directed triangle edges cancel
  within each cell before the contour comparison. This leaves interior
  diagonals and triangle order unconstrained.

[Portable tests](../test/isosurface.jl) also check edge incidence,
winding and Euler characteristics on closed surfaces, agreement with
finite differences, exact ties and behavior at the domain boundary.
