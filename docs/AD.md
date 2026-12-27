# Differentiating a computation

A `Tape` records JWarp launches in the current Julia task. It holds references
to the original arrays and the information needed for replay. A backward pass
produces gradients with respect to the **initial** contents of each array.
This convention allows a simulation to overwrite its position and velocity
at every step.

For derivatives of a small local expression inside a kernel, seed its inputs
with [jets](JETS.md). `JetSpace` propagates first derivatives and
`JetSpace2` also propagates second derivatives. A kernel can read a Hessian
and apply a Newton step in the same launch. See [localization](../examples/jet_localization.jl).
For [converged local roots](NEWTON.md) use `newton_jvp` or `newton_vjp`
to differentiate the equation at the solution.

## A trajectory in place

Import Enzyme in an environment containing both packages. See the
[installation commands](../README.md#optional-cuda-and-enzyme-tests).

```julia
using JWarp
import Enzyme

@kernel function energy!(e, x)
    i = @index(Global, Linear)
    @inbounds e[i] = 0.5f0 * dot(x[i], x[i])
end

x = fill(Vec3f(0), 64)
v = fill(Vec3f(2, 0, 0), 64)
a = fill(Vec3f(0, -1, 0), 64)
e, loss = zeros(Float32, 64), zeros(Float32, 1)
tape = Tape(checkpoint_interval=4)
record!(tape) do
    for _ in 1:8
        integrate_particles!(x, v, a, 0.125f0)
    end
    launch!(energy!, e, x)
    array_sum!(loss, e)
end

backward!(tape, loss)
@assert gradient(tape, v) ≈ x
direction = Vec3f(1, 0, 0)
@assert only(jvp(tape, loss, v => direction)) ≈ 128f0
```

Here the elapsed time is one, so the endpoint changes by the initial
velocity perturbation. The derivative of half the squared position is the
final position. Only the custom energy kernel needs Enzyme here. The
example uses a direction shared across all 64 particles.
The [velocity fitting example](../examples/fit_velocity.jl) optimizes a
separate initial velocity for each particle.

## Replay and seeds

- `record!(tape) do ... end` appends to the tape. A single supported operation
  can also be recorded by passing `tape=tape`. Nested recording scopes raise an error.
- `backward!(tape, loss)` seeds a one-element scalar array with one. Supply
  `seed=value` for elementwise broadcasting or a seed array with matching
  shape, type and backend. For several outputs, use
  `backward!(tape, y => dy, z => dz)`. The resulting gradients add contributions
  from all seeded outputs.
- `gradient(tape, x)` returns a buffer on the original backend. If the first use
  of x overwrote its entire contents, its initial gradient will typically be
  zero. An output seed is consumed by that overwrite.
- `jvp(tape, y, x => dx, v => dv)` returns the tangent of final y in the
  specified input direction. Unspecified input directions start at zero.
- Repeating `backward!` replaces gradients unless `accumulate=true`.
  `zero_grad!` fills existing buffers with zeros. `reset!` drops all recorded
  launches, snapshots and gradients. Reuse a tape across optimization steps
  by resetting it before each new forward computation.
- Replay leaves the final primal arrays and the supplied seeds intact.
  Calling a host function, assigning array elements, or broadcasting directly
  inside the scope does not create tape entries. Make state changes through
  recorded operations. Do not resize recorded arrays or mutate them from
  another task. Keep topology fixed except where a rule explicitly saves
  it. For overlapping selections across operations use [views](TAPE_VIEWS.md).
  Use a single CUDA stream for recording and replay, or explicitly order the
  streams before reading or reusing their buffers.
- `record!(tape; stream=s) do ... end` selects a CUDA stream for the whole
  recording scope. Use `backward!(tape, loss; stream=s, sync=true)` to run
  all seed copies and derivative kernels on s and wait for completion.
  `jvp` and `zero_grad!` accept the same execution options. Scoping a replay
  to a stream or requesting synchronization requires all recorded arrays
  to use one backend.

## What has a derivative

| Operation | Differentiable arguments | Boundaries |
| --- | --- | --- |
| `integrate_particles!` | Initial positions, velocities and accelerations | Semi-implicit Euler with constant time step. No state snapshots. |
| `batch_sphere_contacts!` | Centers and radii, including shared radii | Both separation and normal outputs are differentiable away from coincident centers. |
| `launch!` | Dense Float32 and Float64 arrays, packed vectors, quaternions and static matrices with these components, and `Vec3SoA` | Requires Enzyme. Only deterministic, independent per-index work is supported. Integer arrays and immutable by-value arguments are constant. |
| `spatial_jacobian`, `spatial_jacobian!` | Motion vectors and reference points | Fixed forest. No state copies for a Jacobian at the common origin. |
| `spatial_mass` | Jacobian values and link inertias | Uses tape rules for sparse products, transpose and block diagonal assembly. |
| `array_sum!` | Input array | Broadcasts the output adjoint along reduced dimensions. Use this form to keep a loss on the device. |
| `array_inner!` | Both arrays | The same array can be used twice for a squared norm. |
| `array_gather!`, `array_scatter_add!` | Source array, plus the old scatter destination unless `clear=true` | Fixed index plans, with repeated indices accumulated in input order. |
| [`array_copy!`](TAPE_VIEWS.md) | Source window and untouched destination entries | One-based offsets, `count=0` for the full source length. Use disjoint parents with matching isbits elements on one backend. Reverse mode adds to the source and clears the old destination gradient inside the window. |
| `array_scan!` | Input, including an in-place scan | Reverse uses the corresponding suffix sum. |
| `tile_matmul!` | Both input matrices and the initial output, including batches | Float32 and Float64. The initial output's gradient is scaled by beta. |
| [Tile factorizations and solves](TILE_FACTORS.md) | Input matrix or packed factor, and right-hand sides | Fixed LU or LDLᵀ pivots. Symmetric factors differentiate the selected triangle. |
| `tile_diag_add`, `tile_diag_add!` | Matrix and diagonal vector | Shared diagonals accumulate contributions from all batch members. |
| [Surface Nets and Marching Cubes](ISOSURFACE.md) | Scalar field samples contributing to the output vertices | Crossing edges and connectivity are fixed for the derivative of each extraction. A workspace can change topology between extractions. Threshold and coordinate bounds are constant. |
| [Sparse Marching Cubes](SPARSE_ISOSURFACE.md) | Corner values or a field on the shared lattice | Fixed occupied cells and crossings. A shared node accumulates derivatives from incident edges. |
| `bsr_mv!`, `bsr_scale!` | `A.values`, input vectors and initial output | Fixed sparsity. Batches accumulate matrix adjoints across right-hand sides. Shared columns accumulate input adjoints with scalar atomics. Scaling factors are constant. |
| `bsr_from_triplets`, `bsr_assemble!`, `bsr_diag`, `bsr_get_diag`, `bsr_transposed` | Input values | Fixed triplet groups. Every duplicate receives the adjoint of the sum. Explicitly dropped zero groups have zero derivatives. |
| [Changing sparse buffers](SPARSE.md#changing-sparsity-during-replay) | Active input values to `bsr_set_from_triplets!`, `bsr_set_transpose!` and `bsr_compress` | Checked updates save the groups selected at each call. Integer connectivity and counts remain constant during differentiation. |
| `bsr_copy`, `bsr_assign!` | Source blocks contributing to the selected destination pattern | Precision changes cast adjoints back to the source type. `structure_only=true` produces zero derivatives. |
| `bsr_axpy!`, `bsr_mm!` and allocating counterparts | Both matrix value arrays, plus the initial product destination when beta is nonzero | Replay retains each buffer's pattern at recording time. Shared operands are allowed. Product adjoints accumulate with scalar atomics. |
| `batch_mesh_distances!` | Query points and `mesh.points` | Fixed selected face and sign. Zero derivative at an exact surface point or a miss. Shared vertices use scalar atomics. |
| `batch_mesh_rays!` with floating point output | Origins, directions and `mesh.points` | Ray parameter, optional barycentric weights and face normals. Fixed selected face. Misses have zero derivatives. |
| `batch_volume_sample!` | Query points, `volume.data` and an optional one-element background array | Value and spatial gradient outputs. Fixed topology and transform. Nearest sampling has zero position derivative. Linear interpolation uses the positive-side derivative at knots. |
| [Integer volume transfers](VOLUME_TRANSFERS.md) | Voxel values, updates and optional background | Each call records its resolved addresses. A store differentiates the last writer to each voxel. An addition differentiates all contributions, including missing sites when accumulating into the background. |
| [`rebuild!(grid, points; field)`](VOLUME_WORKSPACES.md#replay-and-derivatives) | Field payload and optional trainable background | On success a reset passes every slot's sensitivity to the background. On failure it preserves the original adjoints. Samples recorded before a rebuild retain their original stencil. |
| `batch_texture_sample!` | Sampling coordinates and a vector of mip levels | Texture values and scalar levels are constant. Linear filtering uses the right-hand derivative at knots. Closest filtering gives zero derivative in that variable. |
| `fem_assemble`, `fem_assemble!` | Positions, per-cell scalar or tensor diffusion, and mass arrays | Consistent or lumped P1 and [P2](FEM_QUADRATIC.md) mass. Topology and coefficients passed by value are constant. |
| `fem_node_positions!`, `fem_value!` | Vertex positions for nodes, field values for interpolation | Each midpoint splits its adjoint equally between its endpoints. Barycentric sample positions are constant. |
| `fem_dirichlet!` | Initial matrix values, right hand side and prescribed array | Fixed boundary mask. A scalar prescription is constant. |
| `fem_gradient!` | Nodal field and positions | Includes rotation of the tangent plane for embedded triangles. |
| `solve_spd!` | BSR values and one or more right-hand sides | Implicit derivative of a converged symmetric positive definite system. |
| `mul!(y, op, x, alpha, beta)`, `op*x` for `LinearOperator` | Dense or diagonal coefficients, input and original output | Sums coefficient gradients across columns. Custom row callbacks and prepared solves cannot be recorded. |

Only differentiation of user-defined kernels via `launch!` requires Enzyme.
All the built-in rules above work without it. Floating point atomic additions
can differ by a few rounding units between runs. For general kernels, pass
each active parent array once per launch. [`tape_view`](TAPE_VIEWS.md)
retains the parent of a regular slice, including on CUDA. Different
operations may use overlapping slices. Do not record
shared-memory barriers, cross-worker reads of active inputs, or custom atomic
updates. Passing composite objects such as a mesh directly through a user
kernel is outside the current Enzyme path. Use the supported batch operation.

For general kernels, arrays may be nested in tuples, named tuples and
immutable structs declared with [`@kernel_struct`](COMPATIBILITY.md#execution).
Differentiation tracks their dense array fields. For example, use
`gradient(tape, state.velocity)` to read a field's adjoint. For a
`Vec3SoA` called x, `gradient(tape, x)` shares its component arrays with
`gradient(tape, x.x)`, `gradient(tape, x.y)` and `gradient(tape, x.z)`.
A component can be accessed separately in another launch in the same
recording, including in a checkpoint segment. Seeding both x and one of
its components in the same pass is an error. Built-in rules can also use
`Vec3SoA` for vectors of 3D points or values, provided the three components
have separate dense parents. The [layout tests](../test/soa_ad.jl) cover reductions,
scans, mesh and volume queries, sparse multiplication, implicit solves and
finite elements. Some operations pack a temporary array on the same backend.

At coincident sphere centers the contact normal is singular. JWarp returns
the positive x-axis in the forward pass and chooses zero derivatives with
respect to center coordinates for both outputs. Separation still has
derivative −1 for each radius. The [radius fitting example](../examples/fit_radii.jl)
recovers unknown radii from tangency constraints without Enzyme.
Choose test points away from coincidences, nearest-face ties and grazing hits
when comparing a derivative to a centered finite difference. The tape does
not differentiate CG iterations, discrete topology selection, optimizer
updates or arbitrary Julia host code.

## Differentiating a sampled gradient

Use `gradients=g` with `batch_volume_sample!` to record the spatial
derivatives of the field as a second output. Each entry is a `Vec3` for a
scalar field or a `Mat33` for a vector field. In the latter case each row
is the derivative of one output component. Set `world=true` to express
both positions and derivatives in world coordinates.

A reverse seed on `g` differentiates through the trilinear interpolant.
Within a cell the second derivative has three independent mixed partials
and a zero diagonal in index coordinates. The tape saves the mixed
partials only when this second output is requested. Gradients with respect
to a one-element background array sum the contributions from all missing
voxels. Pass a scalar or packed vector instead to keep the background
constant. See [shared topology](COMPATIBILITY.md#volumes) and [the numerical
checks](../test/volume_gradients.jl).

## Differentiating a ray query

Pass a floating point depth vector to `batch_mesh_rays!` and optionally
specify `uv=coords` and `normals=normals`. For a selected face the hit obeys
`origin + t*direction = u*a + v*b + (1-u-v)*c`. Differentiating this equation
gives changes in t, u and v. The face normal follows the vertex winding and
its derivative comes from the two orthogonality constraints. A miss writes
the cutoff to depth and zero to the other outputs. The version that writes
discrete `MeshQueryRay` objects has no tape rule.

The [ray derivative checks](../test/mesh_rays.jl) compare tangents to
central differences of a dense three-by-three solve and verify that
adjoints from multiple rays add at shared vertices. Visibility changes
and grazing rays can make the local derivative unsuitable for optimization.
With a grouped mesh, face selection and sign classification use only the
requested group. Labels are discrete constants. The adjoints of shared
vertices still accumulate into the original position array.

The [camera calibration example](../examples/fit_camera.jl) feeds hit
coordinates to a texture lookup. An image residual supplies the reverse
seed. Summing ray origin adjoints gives the gradient of a common camera
offset. Two forward directions provide the Gauss–Newton matrix. The tape
saves the texture partials used at each query, so replacing texture data
after a recorded sample leaves its recorded derivatives unchanged.

## Differentiating a linear system

For `A*x = b`, `solve_spd!` computes x with CG. A forward direction solves
`A*dx = db - dA*x`. A reverse seed g gives `A*λ = g`, and the contributions
to b and the stored coefficients of A are λ and `-λ*x'`. Repeated symmetric
coefficients count as separate stored entries. If one parameter controls both,
add both partials. The initial output is overwritten and has zero derivative.
The same tolerances apply during replay. A failed solve raises an error, and
the gradient accuracy depends on the conditioning of A. The
[inverse source example](../examples/fit_source.jl) combines a fixed finite
element operator, this rule and SGD without Enzyme.

For several loads, pass a matrix with one RHS per column. The same
equations apply to all columns at once. The matrix product `-λ*x'` sums
the contributions from every load into each stored block. The
[diffusion example](../examples/batched_diffusion.jl) checks that sum
against the analytic derivative of four heat equation modes.
Prepared `solve!` and FSAI operations run outside the tape. To
differentiate a solve, use `solve_spd!` with a symmetric positive
definite BSR matrix. Pass `jacobi=true` for diagonal preconditioning.

## Differentiating a finite element model

The [two-material example](../examples/fit_material.jl) records a parameter
map, local stiffness assembly, boundary elimination and a solve. It uses
two forward directions for a Gauss–Newton matrix and one backward pass for
the least-squares gradient. Pass per-cell arrays to differentiate material
coefficients. Use `gradient(tape, points)` with the original vertex array
to obtain geometry derivatives for P1 and P2. Cells must keep their connectivity and remain
well-conditioned. Exactly collapsed cells contribute zero.

When coordinates move, both cell measure and gradients of basis functions
change. With fixed field and material values, a uniform translation
preserves the assembled forms and field gradients. The coordinates
returned by `fem_node_positions!` move with the geometry. For segments and
embedded triangles the spatial gradient rotates with the tangent space.
An exterior boundary space shares the same position arrays as its parent
space, so their geometry derivatives accumulate together. The [finite element
tests](../test/fem_ad.jl) check these terms against a separate dense
implementation using edge Gram matrices.

An array of `Mat33{T}` values represents a world-space diffusion tensor per
cell. Its gradient contains all nine partial derivatives. When the input is
constrained to be symmetric, add both off-diagonal partials for each tied
parameter. Moving a segment or triangle can rotate its tangent directions
relative to the material axes. The [tensor checks](../test/fem_tensor.jl)
perturb every vertex coordinate and tensor entry separately, including
components normal to the surface.

## Memory and recomputation

With the default interval of 1, each ordinary launch saves a copy of every
dense array argument before executing. For interval k, the first use of an
array within each group of k entries saves its initial value. Replay
reconstructs that group's intermediate values on private copies. Forward
replay advances a single working state. Reverse replay reconstructs the
intermediate states of one segment and reuses their storage across segments
when type and shape match. Built-in
derivative rules form boundaries and keep their own saved data. They do
not require replaying a user kernel through the internals of a reduction,
BVH traversal or sparse multiply.

`tape_bytes(tape)` counts saved array payloads. Peak memory also includes
live arrays, adjoints, transient replay states and compiler workspaces.
A larger checkpoint interval can increase temporary memory and replay time.
For 16 alternating overwrites of two arrays, interval 4 stores four pairs
of arrays compared with 16 pairs at interval 1. The
[checkpoint tests](../test/enzyme_checkpoints.jl) cover changing array
sizes and types, partial updates, mutable integer counters, multiple outputs
and repeated passes. See the [measured memory use](VALIDATION.md#trajectory-memory)
for a longer example.

## Optimizers

`Adam(params; lr, betas, eps)` and
`SGD(params; lr, momentum, dampening, weight_decay, nesterov)` accept a
single parameter array or a tuple of arrays. Call `step!(opt, tape)` after
a backward pass if these exact parameters were recorded, or pass gradient
arrays directly. The parameter arrays should still hold the values to be
updated. If the forward pass overwrote them, keep an independent copy of the
starting parameters. `reset!(opt)` clears moments and the host step counter.
A captured CUDA graph cannot advance this host counter on each replay.
