# JWarp.jl

JWarp is an independent Julia toolkit for writing CPU and GPU kernels, querying
geometry, and differentiating numerical computations. The long-term goal is
functional coverage of [NVIDIA Warp](https://nvidia.github.io/warp/stable/) in
Julia. Porting a Warp program still requires changes to its source. JWarp is
unaffiliated with NVIDIA and uses its own implementations on top of
[KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/).

## Run locally

Use Julia 1.10 or later. From a checkout run

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. examples/mesh_queries.jl
julia --project=. examples/fit_radii.jl
julia --project=. examples/fem_poisson.jl
julia --project=. examples/batched_diffusion.jl
julia --project=. examples/jet_localization.jl
julia --project=. examples/spring_network.jl
```

To use this checkout from a different Julia environment, run
`using Pkg; Pkg.develop(path="/path/to/JWarp.jl")` there. The CPU package
has no Python, CUDA or Enzyme dependency.

## Write a kernel

```julia
using JWarp

@kernel function advance!(x, velocity, dt, next)
    i = @index(Global, Linear)
    @inbounds next[i] = x[i] + velocity[i] * dt
end

x = fill(Vec3f(0), 1025)
velocity = fill(Vec3f(1, 0, 0), length(x))
next = similar(x)
launch!(advance!; dim=length(x), inputs=(x, velocity, 0.25f0),
        outputs=(next,), sync=true)
@assert first(next) == Vec3f(0.25, 0, 0)
```

Kernel indices, mesh face IDs and sparse storage indices start at **one**.
The keyword form passes inputs first and returns the output tuple. For kernels
written with the destination first, use `launch!(kernel, dest, args...)` and
the default range is `length(dest)`. A multidimensional range works with
`@index(Global, NTuple)`. The first array selects the backend. On CUDA,
keep arrays on the current device and use `sync=true` when the host must wait.
For repeated work, `Launch` prepares a reusable command. Register an
immutable struct with `@kernel_struct` to pass related arrays together.
See the [porting examples](docs/COMPATIBILITY.md#execution).

## Query geometry and differentiate a loss

```julia
using JWarp

mesh = Mesh([Vec3f(0), Vec3f(1,0,0), Vec3f(0,1,0)], [(1,2,3)])
p = [Vec3f(0.25, 0.25, 2)]
distances = zeros(Float32, length(p))
loss = zeros(Float32, 1)
tape = Tape()
record!(tape) do
    batch_mesh_distances!(distances, mesh, p; signed=false)
    array_sum!(loss, distances)
end
backward!(tape, loss)
@assert only(loss) == 2f0
@assert only(gradient(tape, p)) == Vec3f(0,0,1)
@assert sum(gradient(tape, mesh.points)) == Vec3f(0,0,-1)
```

Particle integration, sphere contacts, mesh distances and rays, volume
and texture sampling, isosurface vertices, indexed transfers, reductions,
scans, matrix products, dense tile factorizations, P1 and P2 finite elements and
SPD solves have built-in forward and reverse rules. Use `JetSpace` and
`JetSpace2` inside kernels to compute local gradients and Hessians.
Import Enzyme to differentiate user-defined independent per-index kernels. Gradients
refer to the start of the recording. See the [differentiation guide](docs/AD.md)
for replay, checkpointing and limitations.

## Find a starting point

| Task | Entry points | Example |
| --- | --- | --- |
| Step particles and evaluate contacts | `Vec3SoA`, `integrate_particles!`, `batch_sphere_contacts!` | [Particles](examples/particles_cpu.jl), [contacts](examples/contact_cpu.jl) |
| Work with rotations and motion | `Quatf`, `Transformf`, `SpatialVectorf`, `transform_twist` | [Pose tests](test/math.jl) |
| Compute derivatives inside a kernel | `JetSpace`, `JetSpace2`, `jet_seed`, `jet_directional` | [Newton localization](examples/jet_localization.jl), [jets](docs/JETS.md) |
| Find a root or project onto a level set | `local_newton`, `project_level_set`, `newton_jvp`, `newton_vjp` | [Implicit projection](examples/implicit_projection.jl), [local solves](docs/NEWTON.md) |
| Compute link velocities and generalized forces | `SpatialJacobianPlan`, `spatial_jacobian`, `spatial_inertia`, `spatial_mass` | [Two-link mechanism](examples/articulation.jl) |
| Raycast and find nearest surfaces | `BVH`, `Mesh`, `refit!`, `mesh_query_point`, `mesh_query_ray` | [Mesh queries](examples/mesh_queries.jl) |
| Rebuild spatial indices during CUDA graph replay | `BVHRebuildWorkspace`, `HashGridWorkspace`, `rebuild!` | [Spatial workspaces](docs/COMPATIBILITY.md#rebuilding-spatial-indices-in-a-cuda-graph) |
| Classify points in a hollow solid | `mesh_winding_number`, `batch_mesh_distances!` with `signed=:winding` | [Moving shell](examples/shell_classification.jl), [sign choices](docs/COMPATIBILITY.md#mesh-signs-and-winding-numbers) |
| Find touching or overlapping mesh faces | `intersect_tri_tri`, `mesh_intersections`, `count_mesh_intersections!` | [Moving probe](examples/mesh_intersections.jl) |
| Find particle neighbors | `HashGrid`, `hash_grid_query`, `rebuild!`, `count_neighbors!` | [Neighbors](examples/neighbors.jl) |
| Sample fields on a dense or sparse grid | `Volume`, `IndexVolume`, `volume_field`, `volume_sample_world_grad`, `batch_volume_sample!` | [Shared topology](docs/COMPATIBILITY.md#volumes) |
| Gather and update integer voxel sites | `VolumeLookupPlan`, `batch_volume_lookup!`, `batch_volume_store!`, `batch_volume_add!` | [Integer transfers](docs/VOLUME_TRANSFERS.md) |
| Rebuild a sparse grid from moving points | `VolumeWorkspace`, `rebuild!`, `volume_snapshot` | [Voxel and tile allocation](docs/VOLUME_WORKSPACES.md) |
| Extract a surface from a scalar field | `surface_nets`, `marching_cubes`, `IsoSurfaceWorkspace` | [Isosurfaces](examples/isosurface.jl), [topology and gradients](docs/ISOSURFACE.md) |
| Sample only cells near a level set | `SparseCellGrid`, `lipschitz_octree`, `sparse_marching_cubes` | [Adaptive extraction](examples/sparse_marching_cubes.jl), [sparse cells](docs/SPARSE_ISOSURFACE.md) |
| Filter texture data | `Texture1D`, `Texture2D`, `Texture3D`, `texture_sample_grad`, `batch_texture_sample!` | [Camera calibration](examples/fit_camera.jl) |
| Gather or accumulate at repeated indices | `IndexPlan`, `IndexedArray`, `array_gather!`, `array_scatter_add!` | [Recover sphere radii](examples/fit_radii.jl) |
| Differentiate overlapping slices across operations | `tape_view`, `array_copy!`, `gradient`, `jvp` | [Views and storage](docs/TAPE_VIEWS.md) |
| Process arrays | `array_sum!`, `array_inner!`, `array_scan!`, `sort_pairs!`, `runlength_encode!` | [Array tests](test/arrays.jl) |
| Factor small matrices or multiply batches | `svd2`, `svd3`, `eig3`, `qr3`, `tile_matmul!` | [Factorization tests](test/factorizations.jl), [tiles](test/tiles.jl) |
| Solve batches of dense systems | `tile_lu`, `tile_ldlt`, `tile_cholesky`, `tile_lower_solve`, `tile_upper_solve` | [Coupled gears](examples/tile_gears.jl), [factorization guide](docs/TILE_FACTORS.md) |
| Assemble and solve systems | `bsr_from_triplets`, `bsr_mm`, `cg!`, `cr!`, `bicgstab!`, `gmres!`, `P1Space` | [Finite differences](examples/poisson.jl), [finite elements](examples/fem_poisson.jl) |
| Use quadratic finite elements | `P2Space`, `fem_node_positions`, `fem_assemble`, `fem_gradient!` | [Quadratic fields](examples/fem_quadratic.jl), [guide](docs/FEM_QUADRATIC.md) |
| Reuse one system for several right-hand sides | `bsr_mv!`, `bsr_scale!`, `KrylovSolve`, `solve!`, `solve_spd!` | [Heat equation](examples/batched_diffusion.jl), [solver guide](docs/SPARSE.md) |
| Solve a stencil without assembling a matrix | `LinearOperator`, `KrylovSolve` | [Matrix-free solves](docs/SPARSE.md#matrix-free-solves) |
| Update a sparse system on the device | `BSRBuffer`, `BSRTripletWorkspace`, `bsr_set_from_triplets!`, `bsr_set_transpose!` | [Spring network](examples/spring_network.jl) |
| Change sparse block shapes and precisions | `bsr_copy`, `bsr_assign!`, `BSRPatternWorkspace` | [Block conversion and products](docs/SPARSE.md#converting-blocks-and-rebuilding-products) |
| Precondition positive definite systems | `FSAI`, `fsai_apply!`, `fsai_update!` | [Reaction–diffusion](examples/fsai.jl) |
| Fit parameters | `Tape`, `backward!`, `jvp`, `solve_spd!`, `Adam`, `SGD` | [Material coefficients](examples/fit_material.jl), [source](examples/fit_source.jl), [velocity](examples/fit_velocity.jl) |
| Generate thread-local samples | `rand_init`, `randf`, `sample_triangle`, `sample_unit_sphere` | [Sampling tests](test/random.jl) |

## Optional CUDA and Enzyme tests

On Linux or macOS a disposable Julia project keeps optional packages out of
the repository's Project.toml. The CUDA commands require an NVIDIA GPU and
compatible driver. Omit CUDA and `--cuda` for CPU differentiation.

```bash
envdir=$(mktemp -d)
julia --project="$envdir" -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add(["CUDA","Enzyme"])'
julia --project="$envdir" test/cuda.jl
julia --project="$envdir" test/enzyme.jl --cuda
julia --project="$envdir" examples/fit_velocity.jl --cuda
```

See [validation](docs/VALIDATION.md) for live Python Warp comparisons,
timing methodology and tested versions. See [compatibility](docs/COMPATIBILITY.md)
for API mappings and [the roadmap](docs/ROADMAP.md) for gaps. The current
scope is kernels, geometry and numerics. Full simulation engines and robot
models sit above this layer.

## License

[MIT](LICENSE)
