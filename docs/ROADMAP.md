# Roadmap toward Warp workload compatibility

The goal is to port real [Warp](https://nvidia.github.io/warp/stable/)
workloads to Julia with predictable semantics and measured performance.
Use the [porting guide](COMPATIBILITY.md) for supported operations and the
[validation notes](VALIDATION.md) for reproducible checks. A passing example
covers its documented inputs. It does not imply full module or ABI compatibility.

## Implemented here

| Area | Working subset | Verification |
| --- | --- | --- |
| Kernel runtime | Multidimensional launches, reusable commands, nested arguments, AoS and SoA, scalar atomics, optional CUDA streams and native graph capture | [Portable suite](../test/portable.jl), [CUDA tests](../test/cuda.jl) |
| Math | Small vectors and matrices, QR, signed SVD, symmetric eigensystems, quaternions, Euler sequences, rigid poses, twists, wrenches, articulated Jacobians and mass matrices | [Decompositions](../test/factorizations.jl), [rotations](../test/math.jl) |
| Geometry | Analytic primitives, stackless BVH traversal, triangle mesh projection, ray hits, sign methods, mesh intersections, hash grids, dense and sparse affine volumes with shared topology | [Exhaustive mesh checks](../test/mesh_queries.jl), [hash grids](../test/hashgrid.jl), [volumes](../test/volume.jl) |
| Textures | Software sampling in one to three dimensions, integer normalization, addressing modes, mip levels and derivatives | [Sampling tests](../test/texture.jl), [camera calibration](../examples/fit_camera.jl) |
| Numerics | Scalar CSR and BSR operations, iterative solves, reductions, scans, pair sorting, local-memory matrix products, anisotropic P1 cell and boundary assembly | [Krylov tests](../test/krylov.jl), [array utilities](../test/arrays.jl), [Poisson refinement](../examples/fem_poisson.jl) |
| Differentiation | Mutable trajectories with checkpointing, reverse products and forward directions, explicit rules for repeated indexing, spatial and numerical operations, SGD and Adam | [Enzyme tests](../test/enzyme.jl), [implicit solve](../test/implicit.jl), [source fitting](../examples/fit_source.jl) |
| Local derivatives | Gradients and Hessians in kernels, nonlinear root finding and implicit projection | [Jets](JETS.md), [Newton solves](NEWTON.md) |
| Moving geometry | Per-group Morton ordering, hierarchical winding numbers and reusable spatial indices | [Winding tests](../test/mesh_winding.jl), [spatial rebuilds](../test/spatial_workspace.jl) |
| Sparse volumes and surfaces | Hierarchical voxel and tile rebuilds, integer transfers, Surface Nets and dense or sparse Marching Cubes | [Volumes](VOLUME_WORKSPACES.md), [isosurfaces](ISOSURFACE.md), [adaptive sampling](SPARSE_ISOSURFACE.md) |
| Repeated linear solves | Multi-column Krylov methods, matrix-free rows, adaptive sparse inverse factors, changing sparse structure and block conversion | [Solver guide](SPARSE.md), [spring network](../examples/spring_network.jl) |
| Elements and small systems | P2 simplices, local and batched factorizations, triangular and factored solves | [Quadratic convergence](FEM_QUADRATIC.md), [tile solves](TILE_FACTORS.md) |
| Views | Parent gradients across strided operations and partial copies | [View rules](TAPE_VIEWS.md), [Warp copy comparison](../test/warp/array_copy.jl) |

## Priorities for the next iterations

1. **Compatibility and continuous testing.** Expand the [live Warp comparisons](../test/warp/)
   with real application traces, multiple mesh scales and boundary cases.
   Add CPU regression CI across supported Julia versions and a separate CUDA
   runner. Include tests on two devices and smoke tests for AMDGPU and Metal.
   Track compilation, CUDA pool peaks, small launches and synchronized
   throughput across releases using the [benchmarks](../benchmarks/).
2. **Scale changing topologies.** Measure large, uneven groups and
   frequently changing sparse patterns. Track query accuracy, node visits,
   temporary storage and rebuild time independently. Extend graph-safe
   sparse products to accumulate into changing output patterns.
3. **Differentiation coverage.** Extend gradients to multiple slices of
   one parent in a single launch, custom matrix-free operators and
   cross-worker dependencies. Add more gradient comparisons at multiple
   precisions and document conventions at nonsmooth features. Evaluate
   checkpoint policies for workloads with changing buffer sizes.
4. **Kernel and data interoperability.** Extend tile operations and tensor-core
   paths. Add stream and event interoperability with other Julia GPU libraries,
   array exchange, and file interchange for native Warp geometry and volume
   assets. Develop examples for interoperating with external kernels.
5. **Spatial computing and FEM.** Extend spatial operators to
   moving joint frames and add broader collision queries, curved finite
   elements, mixed P1/P2 spaces and variational forms. Require convergence
   tests under mesh refinement and independent reference solutions.

## Acceptance criteria

- Keep the CPU installation functional without optional GPU or AD packages.
- Check every portable operation using shared CPU and GPU test cases where
  hardware is available. Preserve the v0.1 regression fixtures.
- Test invalid inputs, degeneracies and partial workgroups. State which inputs
  are assumed valid inside device code and which are checked by the host.
- Verify derivative claims with independent formulas or numerical differences.
  Compare directional derivatives with adjoints and test repeated replay.
- Compare matching workloads with recorded versions, precision, dimensions,
  memory layout, warm-up and synchronization. Separate first-launch costs.

## Scope of downstream simulation

JWarp provides kernel, geometry and numerical building blocks. Higher-level
projects can compose them into forward and inverse kinematics, contact pair
assembly, constrained solvers and G1 motion validation. Robot models, a full
physics engine and asset-specific tests belong in that downstream layer.
