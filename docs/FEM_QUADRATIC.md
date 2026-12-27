# Quadratic finite elements

`P2Space` represents a continuous scalar field with one unknown at each
vertex and one at each edge midpoint. The geometry is affine on every
cell. This lets a quadratic field follow a moving mesh while retaining a
single coordinate array for its vertices.

| Cells | Local vertices | Local edge midpoints | Local unknowns |
| --- | ---: | ---: | ---: |
| Straight segments in 3D | 2 | 1 | 3 |
| Flat triangles in 3D | 3 | 3 | 6 |
| Tetrahedra | 4 | 6 | 10 |

Use Float32 or Float64 positions and matching scalar field precision.
Arrays use one-based indexing. Pass tuples of vertex IDs and set
`index_base=0` when the IDs start at zero. A `Mesh` or an existing
`P1Space` can also provide the geometry.

## Nodes and boundaries

```julia
using JWarp

points = [Vec3d(0), Vec3d(1, 0, 0), Vec3d(1, 1, 0), Vec3d(0, 1, 0)]
cells = [(1, 2, 3), (1, 3, 4)]
space = P2Space(points, cells)
nodes = fem_node_positions(space)
@assert length(space) == 2
@assert fem_dof_count(space) == 9
@assert space.edges == [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]
@assert space.cells == [(1, 2, 3, 5, 6, 8), (1, 3, 4, 6, 7, 9)]
@assert findall(!, fem_boundary_mask(space)) == [6]
```

All vertex IDs come first. The remaining nodes follow the sorted list
of distinct endpoint pairs in `space.edges`. Within each cell, edge
order follows pairs of **local** vertex numbers, so reversing or
rotating a cell leaves the global midpoint IDs unchanged. In the example
both triangles refer to the same midpoint on the diagonal, node 6.

`fem_boundary(space)` extracts exterior facets of triangles and tetrahedra
with the same global IDs and full matrix dimensions as the parent. Thus a
boundary mass matrix can be added directly to a volume matrix. The trace
retains isolated interior nodes. A boundary mask marks every node that
appears on an exterior facet. An edge can have two boundary endpoints and
still carry an interior midpoint, as the square diagonal does.

The underlying `space.geometry` is a `P1Space`. Its points share storage
with the input. After moving the points, call `fem_node_positions!(nodes,
space)` to refresh a separate node array and `fem_assemble!` to refresh
an existing matrix. Connectivity, incidence lists and sparse row patterns
remain fixed. Build a new space if the mesh connectivity changes.

For CUDA, place both input arrays on the device to build the topology
there. Sorting, edge deduplication and incidence construction run on the
array backend. Reading counts for allocation and checking input indices
can synchronize construction. Build the space before repeated assembly
or CUDA graph capture.

## Sampling the field

The sample uses one barycentric coordinate per geometry vertex. Use a
tuple or static vector in the cell's local vertex order. The default is
the centroid. Batch operations use the same reference sample in every
cell. Coordinates must be finite and sum to one. Negative coordinates
extrapolate the polynomial.

```julia
field = [p.x^2 + p.y^2 for p in nodes]
coords = (0.5, 0.25, 0.25)
values = fem_value!(zeros(2), space, field; barycentric=coords)
grads = fem_gradient!(similar(points, 2), space, field; barycentric=coords)
@assert values ≈ [0.3125, 0.3125]
@assert grads ≈ [Vec3d(1, 0.5, 0), Vec3d(0.5, 1, 0)]
```

Inside a kernel use `fem_node_position(space, node)`,
`fem_value(space, field, cell, coords)` and
`fem_gradient(space, field, cell, coords)`. This allows each cell to
choose its own sample. `fem_cell_geometry(space, cell, coords)` returns
the measure and all local P2 basis gradients. World gradients on embedded
segments and triangles are tangent to their cells. The field value and
gradient operations also accept a `P1Space`.

## Assembly

The local basis consists of vertex functions `λᵢ(2λᵢ−1)` and edge functions
`4λᵢλⱼ`. Here λ denotes the barycentric coordinates of the linear geometry.
`fem_assemble(space; diffusion=K, mass=ρ)` integrates
`dot(grad(φᵢ), K * grad(φⱼ)) + ρ * φᵢ * φⱼ` exactly for cellwise constant
coefficients. The implementation uses simplex moments through degree
four. It accepts a scalar or a world-space `Mat33` for K, and a scalar
for ρ. Either may also be a vector of values indexed by cell.

Use `diffusion=0, mass=1` for the consistent mass matrix. The
`lumped=true` option places the mass row sums on the diagonal. On a
triangle the three vertex weights are zero. On a tetrahedron each
vertex weight is **negative**, equal to −1/20 of the cell mass. Choose
consistent mass when positivity matters. Collapsed cells contribute
zero to the assembled matrix. Isolated nodes also require constraints
if a solve would otherwise have empty rows.

## Differentiation

A [Tape](AD.md) differentiates matrix assembly with respect to the
vertex positions and coefficient arrays. It also differentiates
`fem_dirichlet!` with a fixed mask and `solve_spd!` at fixed sparsity.
Use the SPD solver for symmetric positive definite systems.

```julia
tape = Tape()
k = ones(length(space))
a = fem_assemble(space; diffusion=k, mass=0.25, tape)
y = bsr_mv!(similar(field), a, field; tape)
loss = array_inner!(zeros(1), field, y; tape)
backward!(tape, loss)
@assert gradient(tape, field) ≈ 2y
@assert norm(sum(gradient(tape, points))) < 1e-12
@assert only(jvp(tape, loss, k=>ones(2))) ≈ sum(gradient(tape, k))
```

The example keeps nodal field values fixed while moving the geometry.
A rigid translation leaves the energy unchanged. To propagate through
a field built from positions, record `fem_node_positions` and the field
calculation on the same tape. Each midpoint sends half its adjoint to
each endpoint. Sampling keeps barycentric coordinates fixed.
`fem_value!` depends only on the field. `fem_gradient!` also depends on
the moving geometry, including the rotation of the tangent space.
Collapsed cells have zero gradient and zero shape derivative.

## Verification

Run the [Poisson example](../examples/fem_quadratic.jl) with

```bash
julia --project=. examples/fem_quadratic.jl
```

Append `--cuda` in a [CUDA environment](../README.md#optional-cuda-and-enzyme-tests).
The example solves −Δu = 2π² sin(πx) sin(πy) on the unit square with
zero boundary values. It forms the load by multiplying the consistent
mass matrix by the nodal source values. A tensor product of four-point
Gauss rules mapped to each triangle measures the L² error of the field
and the H¹ seminorm of the error against the analytic solution.

The CPU and CUDA runs on Julia 1.12.6 with Float64 agreed to the digits
shown. The errors decrease at roughly third order for the field and
second order for its gradient. Each reported order is the base-two
logarithm of the error ratio between successive meshes.

| Cells per axis | Nodes | CG steps | L² error | Order | H¹ seminorm error | Order |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 81 | 8 | 4.7821e−3 | — | 1.2946e−1 | — |
| 8 | 289 | 27 | 5.6495e−4 | 3.081 | 3.3388e−2 | 1.955 |
| 16 | 1,089 | 62 | 6.9293e−5 | 3.027 | 8.4192e−3 | 1.988 |
| 32 | 4,225 | 119 | 8.6180e−6 | 3.007 | 2.1095e−3 | 1.997 |

The [portable tests](../test/fem_quadratic.jl) also check nonzero
Dirichlet data, a shared interior edge in a tetrahedral mesh, geometry
updates, and derivatives through assembly and a solve. A
[dense reference](../test/fem_quadratic_reference.jl) constructs the
basis by polynomial interpolation and checks the matrix entries using
quadrature. The [live Warp comparison](../test/warp/fem_quadratic.py)
uses [Warp polynomial spaces](https://github.com/NVIDIA/warp/blob/v1.20.1/warp/_src/fem/space/__init__.py)
of degree two. It matches node positions, assembled forms, integrated
energy and derivatives with respect to both nodal values and geometry
after aligning the two global numbering conventions.
