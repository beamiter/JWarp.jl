# Porting a Warp workload to Julia

JWarp implements a growing subset of the functionality documented in
[NVIDIA Warp](https://nvidia.github.io/warp/stable/). Its APIs are Julia
functions, Julia arrays and [KernelAbstractions kernels](https://juliagpu.github.io/KernelAbstractions.jl/).
Names shared with Warp are useful search terms. Differences in representation,
execution and edge cases are part of the interface. Use the
[live comparisons](../test/warp/compare.jl) to see which operations are
checked against Python Warp.

## Execution

| Warp concept | JWarp equivalent | Porting detail |
| --- | --- | --- |
| `@wp.kernel`, `@wp.func` | `@kernel function ...`, ordinary type-stable Julia functions | Device code must be compilable by its Julia backend. |
| `wp.tid()` | `@index(Global, Linear)` or `@index(Global, NTuple)` | Indices start at 1. Subtract 1 when a numerical formula uses the zero-based ID. |
| `wp.launch(..., dim=..., inputs=..., outputs=...)` | `launch!(kernel; dim, inputs=(...), outputs=(...))` | Arguments follow the kernel signature. Returns the outputs as a tuple. A single argument needs a trailing comma in its tuple. |
| `wp.Launch` | `Launch(kernel; dim, inputs, outputs)` or `launch!(kernel; ..., record_cmd=true)` | Prepare without executing. Use `set_params!` for a new dimension or argument tuple and `set_param!` for one argument. Replay with `launch!(cmd)`. |
| `@wp.struct` | A Julia `struct` followed by `@kernel_struct TypeName` | The macro generates field-wise device adaptation, storage inspection and tape support. Plain immutable isbits structs can be passed by value without registration. |
| Explicit output-first signature | `launch!(kernel, dest, args...; ndrange, workgroupsize)` | Returns dest. Default range is its total length. Set the range when writing a reduction or a multidimensional result. |
| Device arrays | `Array`, `CUDA.CuArray`, other compatible backend arrays | Use Julia's `zeros`, `fill`, `similar`, `copyto!`, views and explicit transfers. The CUDA extension checks the current context. |
| Streams and graphs | `stream=s`, `sync=true`, native `CUDA.capture`, `CUDA.instantiate`, `CUDA.launch` | Warm up the exact specialization and keep captured arrays alive. For explicit stream arguments, use the same stream for the graph capture. See [stream tests](../test/streams.jl). See [graph tests](../test/cuda.jl). |
| Atomic updates | `atomic_add!`, `atomic_sub!`, `atomic_min!`, `atomic_max!` | The return value is the previous value. Use a one-based linear index. Operation and type support depend on hardware. |
| Cooperative kernels | `@localmem`, `@private`, `@groupsize`, `@synchronize`, `tile_matmul!` | The tiled multiply supports 2D matrices and (rows, cols, batch) arrays. It uses workgroup memory. Warp's full tile compiler and tensor-core code generation are outside this subset. |
| Dense tile algebra | `tile_lu`, `tile_ldlt`, `tile_cholesky`, matching solves and `tile_diag_add` | [Array routines](TILE_FACTORS.md) factor up to 64 rows with the batch dimension last. Inside kernels use static matrices and packed vectors for an individual system. |
| `wp.Tape`, optimizers | `record!`, `backward!`, `jvp`, `gradient`, `Adam`, `SGD` | Read [the differentiation guide](AD.md) before porting mutations or reductions. Use [`tape_view`](TAPE_VIEWS.md) to retain the parent of an array slice. |

An empty domain skips the kernel. Default launches are asynchronous where
the backend supports it. Every argument with managed storage must be on the
same backend. JWarp inspects arrays, tuples, named tuples, registered structs
and its own composite arguments. Unregistered struct storage and synchronization
between streams remain the caller's responsibility. The launcher cannot infer the memory access
pattern of arbitrary kernels. Built-in parallel writers check lengths,
overlap and gather views where appropriate. Backend alias analysis can
conservatively reject some disjoint views.

The following command binds a struct containing both separate coordinates
and packed velocities. Use type parameters for array fields so their device
views can have different types. The constructor should accept all fields
in order, preserving the original storage.

```julia
using JWarp

struct Particles{X,V}
    position::X
    velocity::V
end
@kernel_struct Particles

@kernel function move!(particles, dt)
    i = @index(Global, Linear)
    @inbounds particles.position[i] += particles.velocity[i] * dt
end

x = Vec3SoA(fill(Vec3f(0), 5))
state = Particles(x, fill(Vec3f(2, 0, 0), 5))
cmd = Launch(move!; dim=5, inputs=(state, 0.25f0))
launch!(cmd)
set_param!(cmd, 2, 0.5f0)
set_params!(cmd; dim=2)
launch!(cmd)
@assert x.x == Float32[1.5, 1.5, 0.5, 0.5, 0.5]
```

Command indices are one-based, counting all inputs before outputs.
Updates preserve the launch rank, argument types and backend. Compilation
may still occur on first execution. Supply `sync`, `stream` and `tape`
when executing the command. A tape or CUDA graph records the arguments
at execution time. Later command changes affect only future launches.
Keep the original arrays alive when replaying a CUDA graph.

### Views and indexed arrays

Use [`tape_view`](TAPE_VIEWS.md) to keep a slice tied to its parent on
either backend. `array_copy!(dest, src; dest_offset, src_offset, count)`
copies in Julia linear order. Offsets start at one. `count=0` means the
entire source length. Use distinct parent arrays on the same backend.

Use `IndexPlan` and `IndexedArray` for the read side of `wp.indexedarray`.
Supply one selection per axis. The result shares data with its parent and
can be passed directly to a kernel. Use `:` for an unchanged axis.
Construct the plan on the same backend as the data.

```julia
using JWarp

x = Float32[2, 4, 8]
plan = IndexPlan(3, Int32[2, 0, 2, 1]; index_base=0)
v = IndexedArray(x, plan)
x[3] = 10
y = similar(v)
array_gather!(y, v)
@assert y == Float32[10, 2, 10, 4]

z = zeros(Float32, 3)
array_scatter_add!(z, y, plan)
@assert z == Float32[2, 4, 20]
```

A plan copies its indices, validates the bounds, and stores a stable sorting
permutation. Device construction synchronizes for validation. Build plans
outside a CUDA capture. Gathering and scattering with an existing plan
require no device readback. The scatter gives each destination one writer
and adds contributions in Julia's column-major input order. For repeated
indices this can give a different rounding order from unordered atomics.
`clear=true` resets even the unselected outputs. Keep the plan fixed during
tape replay. The [radius fit](../examples/fit_radii.jl) uses repeated
indices to combine contributions from multiple contacts.

## Math, layouts and random streams

- [Local differentiation](JETS.md) uses `JetSpace` and `JetSpace2`.
  `jet_seed` gives independent variables. `jet_directional` accepts custom
  tangent directions. Both run inside kernels without an external AD package.
  [Local Newton solves](NEWTON.md) use the same derivatives for roots
  and constrained projections.

- `Vec2f`, `Vec3f`, `Vec4f`, `Quatf`, `Transformf` and `SpatialVectorf`
  are packed Float32 values. Replace the final f with d for Float64. Prefer
  explicit element types inside kernels. Single-value vector constructors
  broadcast the scalar. Zero-argument vector and quaternion constructors give
  zeros. `Transformf()` gives the identity transform. Use `one(Quatf)` for
  the identity quaternion and `zero(Transformf)` for all-zero storage.
- A vector of `Vec3f` stores xyz triples. `Vec3SoA(x,y,z)` shares disjoint
  component arrays. `Vec3SoA(points)` and `aos(soa)` copy on the original
  backend. `Array(soa)` returns a packed host copy.
- Julia arrays are **column-major**. For a list of rows use
  `matrix_from_rows(r1,r2,r3)`. The scalar constructor of `Mat33f` consumes
  columns. `dot`, `cross`, `norm`, `normalize`, `det`, `tr` and `inv` use
  Julia conventions. Use `diag(vector)` to build a diagonal static matrix.
  `svd3` returns two rotations and a signed last singular value.
  `svd2` returns nonnegative singular values. `eig3` requires symmetric input.
  Eigenvectors and singular vectors can vary in sign or basis.
- Quaternions store (x,y,z,w). Use unit quaternions and radians. The
  rightmost factor acts first. Euler axis codes stay 0,1,2 for x,y,z.
  `quat_from_euler` reads angles by axis, reusing a component for repeated
  axes. `quat_to_euler` places the final angle of a repeated-axis sequence
  in the unused component. At a singularity it chooses zero final angle.
  `transform_decompose` assumes no shear and assigns reflections to x scale.
  Spatial vectors store angular before linear components. Use
  `velocity_at_point(twist, offset)` for the velocity at an offset.
  `quat_between_vectors` accepts non-unit directions. It returns identity
  for a zero direction and picks a perpendicular half-turn axis for exactly
  opposite directions. Do not rely on identical axis choices across libraries.
- Construct a local `rng = rand_init(seed, i-1)` inside each worker.
  `randu`, `randi`, `randf`, `randn` and the shape samplers advance it.
  `sample_cdf` returns one-based indices and zero for empty input. Exact
  integer draws and distribution tests are in [test/random.jl](../test/random.jl).

### Articulated velocities and forces

`SpatialJacobianPlan(parents, dofs)` describes a forest of links and
numbers velocity coordinates consecutively in link order. A parent of 0
means a root. For zero-based arrays set `index_base=0` and use −1 for roots.
A link may have zero, one or several velocity coordinates. Its Jacobian row
includes its own columns and all ancestor columns. Topology construction
runs once on the host. A plan uses the storage backend of `parents`.

Supply one angular-first motion vector per velocity coordinate in a
common frame. For a revolute joint about unit axis ω through position
r, use `SpatialVector(ω, cross(r, ω))`. For a prismatic joint along d,
use `SpatialVector(zero(d), d)`. These vectors represent twists measured
at the common origin.

- `J = spatial_jacobian(plan, motions; points)` evaluates each twist at the
  link's reference point. Omit `points` to use the common origin. Reuse
  the pattern and storage with `spatial_jacobian!(J, plan, motions; points)`.
- `J * rates` yields spatial velocities and `bsr_transposed(J) * loads`
  yields generalized forces. Express wrenches about the same points.
- `spatial_inertia(m, offset, inertia)` uses the offset from a reference
  point to the center of mass and the rotational inertia about the center
  in the same orientation. `spatial_mass(J, inertias)` projects the link
  inertias into a joint-space matrix of 1×1 blocks.

The [two-link example](../examples/articulation.jl) computes accelerations
at rest under a tip load. It checks a separate closed-form solution and
a finite difference with respect to the force. These operations assume
world-space axes and positions are already available.

## Geometry

| Operation | Representation and behavior |
| --- | --- |
| Analytic distance | Sphere, plane, box and capsule SDFs. A plane uses a unit normal. Sphere and capsule gradients at a zero offset are zero. Coincident sphere contact normals use +x. Interior box ties prefer x, then y, then z. |
| Rays | Sphere, plane, AABB and triangle queries use `origin + t*direction`. A zero direction misses. A primitive miss has `hit=false` and infinite t. Triangle and mesh limits are exclusive. |
| Closed intersections | `intersect_aabb_aabb`, `intersect_seg_aabb`, `intersect_tri_aabb`, `intersect_seg_tri`, `intersect_tri_tri`, `intersect_tri_tri_self`. Endpoints, coplanar overlap and tangency count. |
| `BVH` | Build from closed boxes or vectors of lower and upper bounds. The default uses median partitioning on CPU and Morton ordering on the device. Both use stackless traversal and bottom-up refit. AABB, ray and sphere iterators yield original one-based item IDs. |
| `Mesh` | Pass a vector of points and face triples, consecutive flat indices, or a 3×N matrix. For Warp topology pass `index_base=0`. The converted topology is copied. Positions and optional velocities are shared and must retain their lengths. Call `refit!(mesh)` after moving vertices or `rebuild!(mesh)` to also reorder the hierarchy. |
| Mesh hits | Check `result` before using `face`. Face 0 denotes a miss. Weights of a,b,c are u,v,1−u−v. The lowest face wins exact ties. `mesh_get_point` takes a flat face-vertex slot. Mesh box and sphere queries return broad-phase candidates. |
| Batched rays | `batch_mesh_rays!` accepts a destination of `MeshQueryRay` records or a vector of floating point ray parameters. The latter can write `uv` and `normals`, is differentiable and uses `max_t` as the miss value. |
| Mesh distances | `mesh_query_point_no_sign` skips collapsed faces. The cutoff is strict. `mesh_query_point` uses first-hit face orientation votes along +x,+y,+z for a closed mesh with outward winding. Negative sign means inside. `batch_mesh_distances!` returns the cutoff on a miss. |
| Alternative signs | `mesh_query_point_sign_parity` uses deterministic perturbed rays. `mesh_query_point_sign_normal` uses an angle-weighted pseudo-normal. `mesh_query_point_sign_winding_number` uses oriented solid angles with optional [hierarchical acceleration](#mesh-signs-and-winding-numbers). Surface signs can be ambiguous. |
| `HashGrid` | Build with points, positive cell width and optional Int32 group labels. Queries iterate candidates in cells touching a search box. Apply an exact distance test for spherical neighborhoods. `count_neighbors!` uses a closed radius and excludes self by default. Call `rebuild!` after moving points. The grid retains its size. |
| `Volume` | Dense 3D arrays share storage. Sparse integer triples and values are sorted and copied. Coordinate (0,0,0) maps to data[1,1,1] by default. Voxel coordinates denote centers. Missing voxels return background. `volume_store!` updates existing values only. This storage does not read or write NanoVDB files. |
| `IsoSurfaceNets` and `IsoSurfaceMarchingCubes` | `surface_nets` extracts triangles or quads. `marching_cubes` produces triangles with edge vertices. Use a [prepared topology or workspace](ISOSURFACE.md) for graph capture. Different triangulations can share the same oriented contours. |
| Sparse isosurfaces | Extract from ordered corner samples with `sparse_marching_cubes_from_cells`, or sample a callable field in batches with `sparse_marching_cubes`. [Sparse cells and octree](SPARSE_ISOSURFACE.md) |

For volume interpolation `VOLUME_CLOSEST` rounds ties away from zero.
`VOLUME_LINEAR` interpolates eight voxels, including background at
the boundary. Integer volumes support nearest sampling only. Scalar gradients
are column vectors. A vector-valued Jacobian stores the three partial
derivatives in its columns. `volume_sample_world_grad` accounts for the
inverse basis. Mutable arrays underlying meshes, BVHs, volumes, grids, sparse
matrices and spaces must retain their size and topology.

Use `builder=:morton` or `builder=:median` on a mesh or BVH to override
the default. The median builder stages the boxes on the host. The Morton
builder computes bounding boxes, sorts 30-bit centroid codes with the item
ID as a tiebreaker, and fills a complete binary tree on the array backend.
Validation and ungrouped bounds require reductions. Refit avoids the sort
and assumes valid new geometry. A large deformation can degrade traversal
performance until the hierarchy is rebuilt.

### Rebuilding spatial indices in a CUDA graph

Construct a `BVHRebuildWorkspace` for a mesh or tree and warm up
`rebuild!(mesh, work; check=false)` or
`rebuild!(tree, work, boxes; check=false)` before capture. The workspace
uses Morton ordering. Its device reductions and sorting scratch allow
replay with changing positions. It preserves grouping, face IDs and
optional winding moments. Use distinct scratch for concurrent streams.

The default `check=true` reads a count and throws on invalid bounds. With
`check=false`, inspect `Array(work.status)[1]` after replay. A nonzero
value counts invalid primitives. The hierarchy retains its previous
bounds and moments. Restore or correct any nonfinite input vertices before
using that mesh, since the mesh shares the caller's point array.

For hash grids use `scratch = HashGridWorkspace(grid)` and
`rebuild!(grid, scratch, points)`. Nonfinite points are excluded from
queries. The [graph checks](../test/spatial_workspace_cuda.jl) update
both types of spatial indices without reading a count during capture.

### Independent scenes in one BVH

Supply `groups=labels` to `BVH` or `Mesh`, one integer label per item or
face. Labels must fit Int32. Both builders keep each label in a consecutive
range of the depth-first leaf order. Refit and rebuild preserve labels and
original IDs. Each group's Morton codes use its own bounding box. This
preserves local spatial resolution even when scenes are far apart. The
tree caches the label permutation across rebuilds. Omit the query selector
to search the whole tree.

Inside a kernel use `bvh_get_group_root(tree, label)` or
`mesh_get_group_root(mesh, label)`. The result is an opaque selector, valid
for this tree. Pass it as the final argument after the normal arguments,
e.g. `mesh_query_ray(mesh, origin, dir, max_t, root)` or
`bvh_query_aabb(tree, lo, hi, root)`. As in Warp, a missing group returns
**−1**, which selects the global tree if passed to a query. Check the
result before using it when the group can be absent.

For `batch_mesh_points!`, `batch_mesh_distances!` and both versions of
`batch_mesh_rays!`, pass `groups=label` or `groups=labels` directly.
Here a missing label returns a miss and has zero derivatives. The grouped
point, sign and distance routines extend the root argument to queries
that do not expose it in the Warp 1.20.1 Python API.

```julia
using JWarp

u, v, w = Vec3f(1,0,0), Vec3f(0,1,0), Vec3f(0,0,1)
mesh = Mesh([Vec3f(0),u,v,w,u+w,v+w], [(1,2,3),(4,5,6)]; groups=[7,3])
origins = fill(Vec3f(0.25,0.25,2), 3)
depths = zeros(Float32,3)
batch_mesh_rays!(depths, mesh, origins, fill(-w,3); groups=[7,3,9], max_t=10)
@assert depths == [2,1,10]
```

### Mesh signs and winding numbers

`batch_mesh_points!` and `batch_mesh_distances!` accept the same sign
options. Distance derivatives hold the selected face and sign fixed.
The [shell example](../examples/shell_classification.jl) extracts a
nested surface, moves it and checks translation invariance of the gradients.

| `signed` | Scalar query | Optional keywords |
| --- | --- | --- |
| `false` | `mesh_query_point_no_sign` | Unsigned distance |
| `true` | `mesh_query_point` | Majority vote of first-hit orientations along the positive coordinate axes |
| `:parity` | `mesh_query_point_sign_parity` | `n_sample=1`, `perturbation_scale=0.1`. All triangle hits count, including shared edges. |
| `:normal` | `mesh_query_point_sign_normal` | `epsilon=0.001` times the mean edge length of the closest face |
| `:winding` | `mesh_query_point_sign_winding_number` | `accuracy=2`, `threshold=0.5` |

`mesh_winding_number(mesh, p)` sums the signed solid angles divided by
4π. The value is approximately one inside an outward-oriented closed
surface and zero outside. A reversed inner surface cancels the outer
contribution in a cavity. The sign query classifies values strictly
greater than the threshold as inside. The winding number is singular on
the surface, and an open surface generally gives fractional values.

`Mesh(points, faces; support_winding_number=true)` stores 21 scalars per
internal node for a second-order expansion. Leaves are evaluated directly.
An internal node is eligible only when its whole subtree belongs to the
requested group and its box center is farther than `accuracy` times the
radius of its enclosing sphere. Higher accuracy expands more subtrees.
For classification, a truncation estimate near the threshold triggers
a second pass with twice the accuracy and, if still ambiguous, a direct
sum. This estimate covers expansion error in exact arithmetic. Floating
point rounding and surface singularities still apply. The approximation
can differ from Warp near a threshold because the hierarchies can differ.

Use `mesh_winding_number(mesh, p; accuracy=Inf)` for a direct sum even
when moments are available. Without `support_winding_number=true`, JWarp
always uses the direct sum for these queries. Call `refit!(mesh)` after
moving points. It updates both bounds and moments in existing storage
and supports CUDA graph capture. `rebuild!(mesh)` also reorders the leaves.

```julia
using JWarp

u, v, w = Vec3f(1,0,0), Vec3f(0,1,0), Vec3f(0,0,1)
faces = [(1,3,2), (1,2,4), (1,4,3), (2,3,4)]
m = Mesh([Vec3f(0),u,v,w], faces; support_winding_number=true)
p = [Vec3f(0.125), Vec3f(2)]
d = zeros(Float32, length(p))
batch_mesh_distances!(d, m, p; signed=:winding, accuracy=4)
@assert d[1] < 0 < d[2]
@assert isapprox(mesh_winding_number(m, p[1]; accuracy=Inf), 1)
```

### Mesh intersections

The [geometry predicates](https://nvidia.github.io/warp/stable/project/changelog.html)
can be used directly inside kernels. Use finite Float32 or Float64 points in
a common coordinate system and ordered box bounds. The plane tolerance in
the segment–triangle and triangle–triangle tests defaults to `1e-6` in
Float64. A value is snapped to zero only when its absolute value is strictly
below the tolerance. The plane uses an unnormalized normal, so the tolerance
has units of length cubed. It does not inflate the projected edges.
Floating point predicates can be unreliable near degeneracy.

`mesh_intersections(m)` returns one pair per self-intersection. Adjacency
uses shared vertex IDs, so faces that meet only along a common edge or at a
common vertex are excluded. Duplicate faces and overlapping faces on the
same side of their common edge still count. `mesh_intersections(m, other)`
treats different meshes as independent. Use `within_groups=true` to match
face labels in independent scenes. Mesh queries require overlapping AABBs
before testing triangles and default to zero plane tolerance. Faces
classified as collapsed by the mesh are skipped.

The [moving probe example](../examples/mesh_intersections.jl) compares a
preallocated count with the pairs returned after each refit. Both passes
traverse the BVH on the array backend. The allocating variant reads a
single total to size its result. These discrete selections have no tape rule.

## Volumes

For changing voxel sets, [`VolumeWorkspace`](VOLUME_WORKSPACES.md)
reserves storage for point or tile allocation. `rebuild!` writes device
status and active counts. Warp can return capacity-sized coordinate
arrays. Compare just the active entries after sorting by coordinates.
JWarp's `volume_voxels(workspace)` returns the active prefix in tree
order. Use `volume_snapshot` to keep a static copy across rebuilds.

For repeated integer lookups on a static field, build a
[`VolumeLookupPlan`](VOLUME_TRANSFERS.md). For a rebuildable field,
pass the sites directly. Preallocate a `VolumeStoreWorkspace` for
deterministic overwrites during graph capture.
`batch_volume_lookup!` reads a background value at missing sites.
`batch_volume_store!` uses the last matching update, while
`batch_volume_add!` accumulates repeated contributions. Both skip missing
sites by default. Pass `accumulate_background=true` to the addition to
update the one-element background array for missing sites.
`sparse_marching_cubes(volume)` can [extract a surface](SPARSE_ISOSURFACE.md#extract-a-volume)
from a scalar sparse volume.

An `IndexVolume` corresponds to the active voxels of an index grid from
`wp.Volume.allocate_by_voxels`. It stores signed Int32 coordinate triples
and an affine transform. Attach as many independent scalar or vector
fields as needed with `volume_field`.

```julia
using JWarp

coords = [(1, 0, 0), (0, 0, 0), (1, 0, 0)]
grid = IndexVolume(coords; voxel_size=0.5)
@assert volume_voxels(grid) == [(0, 0, 0), (1, 0, 0)]
values = Float32[2, 6]
bg = Float32[0]
density = volume_field(grid, values; background=bg)
velocity = volume_field(grid, Vec3f[Vec3f(1,0,0), Vec3f(0,1,0)])
x = [Vec3f(0.125, 0, 0)]
y, g = zeros(Float32, 1), zeros(Vec3f, 1)
tape = Tape()
batch_volume_sample!(y, density, x; world=true, gradients=g, tape)
@assert only(y) == 3 && only(g).x == 8
backward!(tape, y)
@assert gradient(tape, values) == Float32[0.75, 0.25]
@assert volume_sample_world(velocity, only(x)) == Vec3f(0.75, 0.25, 0)
```

- Integer triples are index coordinates. Vectors of `Vec3` positions are
  world coordinates. A zero in `point_mask` excludes an input before
  deduplication. At exactly −0.5, world-point activation selects 0 while
  `VOLUME_CLOSEST` sampling selects −1. The two tie rules were checked
  separately with Warp 1.20.1.
- `volume_voxels(v)` returns a copy in storage order. Static sparse grids
  sort lexicographically by (x, y, z). Dense data follows Julia column
  order. Match coordinates when exchanging fields since Warp can assign
  different storage indices. `volume_lookup_index` returns zero for a missing
  voxel and a one-based index for an active voxel. `volume_lookup` returns
  the value or the background.
- `Volume(coords, values)` requires unique coordinates and copies the
  values in sorted order. `IndexVolume(coords)` merges duplicates and
  `volume_field(grid, values)` shares the value array. Device construction
  sorts device coordinates and reads back one scalar to validate and size
  the result. Construct outside graph capture.
- In kernels, `volume_sample_index` and `volume_sample_grad_index` accept an
  external vector and a background value. The latter returns the value and
  gradient together. For batched derivatives see [the AD guide](AD.md).
  A static grid uses binary search over sparse coordinates. To change
  topology in place use `VolumeWorkspace`. Native NanoVDB file exchange
  remains unsupported.

## Textures

The [Warp texture API](https://nvidia.github.io/warp/stable/user_guide/runtime.html#textures)
maps to `Texture1D`, `Texture2D` and `Texture3D`. JWarp uses portable
software interpolation on both backends. Constructor data is copied onto
the same backend. Update an existing texture with `texture_copy!`.
There is no native CUDA texture handle or writable CUDA surface.

- Use Julia arrays in (width, height, depth) order with one scalar or
  packed tuple per texel. For a NumPy image in (height, width, channels)
  order, store the channels of pixel (y,x) together at Julia index
  `[x+1,y+1]`. One, two and four channels are supported. Floating point
  pairs and quadruples can use `Vec2` and `Vec4`.
- `texture_sample(t, p; lod, dtype)` uses a scalar, Vec2 or Vec3 coordinate.
  The default is normalized. The first texel center is at 0.5 divided by the
  axis size. Set `normalized_coords=false` for centers at 0.5, 1.5, etc.
  The default output matches the stored channel count, with Float32
  components. A requested `dtype` truncates channels or appends zeros.
- `TEXTURE_CLAMP` extends the edges. `TEXTURE_BORDER` uses zero outside
  the image. `TEXTURE_WRAP` repeats, and `TEXTURE_MIRROR` reflects.
  Supply a single mode or a tuple to `address_mode`. Unnormalized wrap
  and mirror modes use clamp on CUDA, matching Warp on this device.
- Use `num_mip_levels=0` for the whole pyramid. The default is one
  level. Level zero is the original image. Adjacent pairs are averaged
  along each nonsingleton dimension, discarding the last entry in an
  odd-length dimension. Integer texels round to nearest with ties to even.
  Choose `filter_mode` for spatial interpolation and `mip_filter_mode`
  for blending levels. Both default to `TEXTURE_LINEAR`, except for
  32-bit integer channels which require `TEXTURE_CLOSEST`.
- Float16 and Float32 channels are read as floats. Signed and unsigned
  8- and 16-bit integers are normalized to [−1,1] and [0,1] respectively.
  Int32 and UInt32 convert directly to Float32 and can lose low bits.

```julia
using JWarp

tex = Texture2D(Float32[0 2; 1 3]; num_mip_levels=0)
value, grad, dlod = texture_sample_grad(tex, Vec2f(0.5,0.5); lod=0.25f0)
@assert value == 1.5f0
@assert grad == Vec2f(1.5,3)
@assert dlod == 0
```

See the [camera example](../examples/fit_camera.jl) for ray queries and
coordinate derivatives. CUDA hardware filtering in Warp can give different
results from the software interpolator, especially for fractional levels.
The [comparison procedure](VALIDATION.md#compare-with-nvidia-warp) measures this difference.

## Sparse systems and finite elements

- `array_sum` and `array_inner` return host values. Their mutating forms
  reduce dimensions that are singleton or absent in the output and stay on
  the device. `array_scan!` accepts inclusive and exclusive prefixes and
  supports exact in-place operation. `lower_bound` searches a one-based,
  half-open range. `sort_pairs!` uses the backend sort permutation.
  `segmented_sort_pairs!` accepts one-based starts and a final length+1,
  validating offsets on the host. `runlength_encode!` writes a one-element
  count vector and two arrays long enough for the worst case.
- `bsr_from_triplets` combines duplicates in input order. It accepts zero-based
  input with `index_base=0`. CSR offsets, columns and storage positions are
  one-based Int32. Sizes refer to block rows and columns. Use scalar Float32
  or Float64, or static blocks with each dimension in 1, 2, 3, 4 or 6.
  Width-one sides use scalars, width-six sides use spatial vectors. For
  changing values at fixed coordinates, create a `BSRAssemblyPlan`, build
  the initial matrix with `bsr_from_triplets(plan, values)`, then call
  `bsr_assemble!(matrix, plan, new_values)`. Plan indices and values must
  use the same backend.
- [Changing topology](SPARSE.md#changing-sparsity-during-replay) uses `BSRBuffer`
  and `BSRTripletWorkspace`. `bsr_set_from_triplets!` and `bsr_set_transpose!`
  reserve a total block capacity. Warp's padded format assigns capacity
  per row. `bsr_compress` copies active storage into a new compact matrix.
- [`bsr_copy` and `bsr_assign!`](SPARSE.md#converting-blocks-and-rebuilding-products)
  convert block shape and precision. Passing a `BSRPatternWorkspace` to
  `bsr_assign!`, `bsr_axpy!` or `bsr_mm!` rebuilds the destination pattern
  in existing storage. Omit it for a fixed destination mask.
- `bsr_mv!` and `mul!` write a vector or a matrix with one vector per
  **column**. The output must be disjoint from the inputs. Use
  `bsr_scale!` to change the stored coefficients in place. `transpose=true`
  on `bsr_mv!` uses atomics. Supply `work_buffer` for exact in-place operation.
  `bsr_axpy`, `bsr_mm` and the arithmetic
  operators create new matrices. With device indices, triplet grouping,
  transposition and symbolic sums and products run on the device. Reading
  the output block count to allocate storage synchronizes with the host.
  With host indices and device values the plan is constructed on the CPU
  and transferred to the device. The values stay on the device. The
  fixed-pattern `bsr_axpy!` and `bsr_mm!` only update the supplied
  pattern. Missing entries remain absent. A missing block lookup returns zero.
- `cg!(x, A, b; M, tol, atol, maxiter)` expects a symmetric positive definite
  system. M applies an inverse preconditioner. Operators can be matrices or
  functions writing `op!(out, input)`. Inspect the returned status. Scalar
  reductions synchronize execution. Convergence is checked with a recomputed
  residual. Reuse `CGWorkspace(x)` for repeated solves. Both `cg!` and
  `cr!` accept a positive `restart` interval to periodically recompute the
  residual and reset the search directions.
- `cr!` accepts symmetric operators. `bicgstab!` and restarted `gmres!` also
  handle nonsymmetric problems with a fixed right inverse preconditioner.
  GMRES keeps the Krylov basis on the backend and updates the projected
  system on the host. `solve_spd!` provides a differentiable solve for
  one or several loads when the matrix is symmetric positive definite
  and stored as BSR.
- `KrylovSolve(A; nrhs, method=:cg)` prepares workspace and device
  diagnostics for repeated solves. Use `solve!(X, plan, B; x0)`
  for the equivalent of Warp's `plan.solve(B, X, x0)`. Right-hand
  sides advance independently. Use `with_nrhs(plan, k)` to reuse workspace
  for a shorter batch with its own diagnostics. See the [solver guide](SPARSE.md)
  for mixed precision, graph capture, stopping criteria and limitations.
- [`LinearOperator`](SPARSE.md#matrix-free-solves) wraps a dense matrix or
  diagonal vector. Port a custom Warp `matvec(x, y, z, alpha, beta)` by
  writing a function that computes one row of `A*x`. JWarp handles scaling,
  accumulation and the loop over right-hand sides.
- [`FSAI`](SPARSE.md#factorized-sparse-approximate-inverses) accepts compact
  symmetric positive definite systems with Float32 or Float64 entries.
  Construct with `reuse_pattern=true` to refit with `fsai_update!`.
  With `defer_pattern=true` the first successful update selects the supports.
  Later updates retain them. Optional compression to Float32 and CUDA
  graph replay are supported.
- `P1Space` covers scalar, continuous, piecewise linear nodal functions on
  segments, triangles in 3D and tetrahedra. `fem_assemble` combines mass
  and stiffness. Diffusion can be a scalar, a world-space `Mat33`, or a
  vector of either type with one value per cell. For a tensor K the entry
  in row i and column j integrates `dot(grad_i, K * grad_j)`. Nonsymmetric
  tensors can produce nonsymmetric systems. Use an appropriate solver.
  `fem_dirichlet!` eliminates prescribed degrees of freedom
  symmetrically. Exact zero-measure cells contribute zero. Use valid,
  well-conditioned cells. A tape differentiates assembly, boundary data
  and field gradients at fixed topology. The [Poisson example](../examples/fem_poisson.jl)
  measures error under refinement.
- [`P2Space`](FEM_QUADRATIC.md) adds one field degree of freedom per
  distinct edge. The geometry remains affine. `fem_node_positions`,
  `fem_value!` and `fem_gradient!` expose nodal coordinates and samples.
  Assembly supports quadratic basis functions on segments, triangles and
  tetrahedra. Both P1 and P2 use explicit forms. A general variational
  form compiler is outside this API.

With device points and cell tuples, connectivity and the matrix pattern
are built on the device. Host-supplied cells are indexed on the host for
P1. P2 constructs its edge numbering and topology on the points' backend.
For triangles and tetrahedra, `fem_boundary_mask(space)` marks the nodes of edges or faces incident
to exactly one cell, including P2 edge midpoints. `fem_boundary(space)` builds a space on those facets
with the same global node numbering. Interior nodes remain present with
zero contribution. Each cell needs distinct vertex IDs for these operations.
The facet orientation follows the parent orientation.

For example, solve a scalar diffusion problem on a square with the Robin
condition `∂u/∂n + u = 3` on all four sides. The boundary integral of the
product of two basis functions contributes the matrix B and the load is B
times the constant field 3. The exact solution is constant.

```julia
using JWarp

points = [Vec3d(0), Vec3d(1,0,0), Vec3d(1,1,0), Vec3d(0,1,0), Vec3d(0.5,0.5,0)]
space = P1Space(points, [(1,2,5), (2,3,5), (3,4,5), (4,1,5)])
K = fem_assemble(space)
B = fem_assemble(fem_boundary(space); diffusion=0, mass=1)
u = zeros(length(points))
rhs = B * fill(3.0, length(u))
@assert cg!(u, K + B, rhs; tol=1e-12).converged
@assert u ≈ fill(3.0, length(u))
```
