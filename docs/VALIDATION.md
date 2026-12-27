# Validation and reproducibility

The package runs independently of Python. The optional comparison suite
uses an installed [NVIDIA Warp](https://nvidia.github.io/warp/stable/)
as a reference for selected inputs. Matching these workloads establishes
neither source compatibility nor agreement on all floating point edge cases.

## Run the suites

Start at the repository root. The default tests use only the CPU package.

```bash
julia -t4 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

For the optional suites, create a separate environment. Omit CUDA and
the CUDA commands on a CPU-only machine. KernelAbstractions is included
explicitly here so the benchmark can report its version.

```bash
envdir=$(mktemp -d)
julia --project="$envdir" -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add(["CUDA","Enzyme","KernelAbstractions"])'
julia -t4 --project="$envdir" test/cuda.jl
julia -t4 --project="$envdir" test/enzyme.jl --cuda
julia -t4 --project="$envdir" examples/fit_material.jl --cuda
```

The [portable tests](../test/portable.jl) run the same cases on the CPU
and on CUDA, with scalar GPU indexing disabled. They include exhaustive
triangle queries, small-matrix factorizations against Julia linear algebra,
residual checks for sparse solves, and central differences and adjoint
identities for operator derivatives. [Additional CUDA checks](../test/cuda.jl)
cover streams, invalid storage combinations and CUDA graph replay of
integration, spatial rebuilds, isosurface extraction, voxel transfers,
volume rebuilding, dense factorizations, sparse assembly and solves. The
multi-device check runs only when multiple GPUs are present.

On memory-constrained machines, [split.jl](../test/split.jl) runs each
[test group](../test/suites.jl) in a separate process, freeing compiled
code between groups. With no group names it includes the backend-specific
tests (`extras`) and every portable group. Pass group names to repeat only
those checks. The regular entry points still run the full suite by default.

```bash
julia --project=. -t4 --check-bounds=yes test/split.jl
julia --project="$envdir" -t4 test/split.jl --cuda
julia --project=. -t4 test/split.jl geometry sparse
```

[Run the documentation examples](../test/documentation.jl) to check the
README and the Julia code blocks in the guides. Blocks in a guide share
definitions. Each guide starts with a fresh module. By default this skips
the Enzyme guide. Include it with `--ad` in the optional environment.

```bash
julia --project=. -t4 test/documentation.jl
julia --project=. -t4 test/documentation.jl docs/SPARSE.md
julia --project="$envdir" -t4 test/documentation.jl --ad
```

## Compare with NVIDIA Warp

The following POSIX shell commands use a separate Python environment.
Use Python 3.11 for the recorded setup. Point PYTHON at an existing
interpreter with the same packages to skip the installation step.

```bash
python3 -m venv "$envdir/py"
export PYTHON="$envdir/py/bin/python"
"$PYTHON" -m pip install warp-lang==1.20.1 numpy==2.4.6
julia -t4 --project=. test/warp/compare.jl
julia -t4 --project="$envdir" test/warp/compare.jl --ad
julia -t4 --project="$envdir" test/warp/compare.jl --ad --cuda
```

[Julia](../test/warp/compare.jl) generates the shared set of 257 Float32
samples using `Random.Xoshiro(12345)`. Both sides read the same values.
Additional cases, including factorizations, P2 elements and FSAI,
construct matching fixed inputs in each language. The
[Python reference](../test/warp/reference.py) writes typed arrays to a
private temporary directory. Each row of the Python tables corresponds
to one column of the Julia tables. The mesh indices are zero-based on
disk and converted by the JWarp constructor. The tests compare the
following operations on each backend.

| Workload | Comparison |
| --- | --- |
| Rotations and motion | Vector products, rigid transforms, quaternion interpolation, Euler conversion, signed singular values, QR reconstruction, twists, wrenches and point velocities |
| [Local derivatives](../test/warp/jets.jl) | Values, gradients, Hessians and directional derivatives for scalar functions, the rotation exponential map, quaternions, 2×2 and 3×3 matrices. Include zero rotations, nonsmooth branch choices, spectral derivatives and a polar factor with repeated singular values. |
| [Implicit projection](../test/warp/newton.jl) | Local roots, closest points on an implicit contour, and directional and reverse derivatives at the solution. |
| [Dense factorizations](../test/warp/tile_factors.jl) | Compare packed LU, LDLᵀ and Cholesky factors and their adjoints on four 4×4 inputs each. Check LU and LDLᵀ pivots and status exactly. Compare diagonal shifts and triangular and Cholesky solutions for two loads. |
| Articulated motion | [Direct tree traversal](../test/warp/kinematics.py) compared with the Julia sparse Jacobian in 64 scenes with four links each. Test link velocities, generalized forces and adjoints of axes and reference points. |
| Random streams | Five integer results and 26 scalar sample components per worker, including a CDF draw, normal draw and surface and volume samples |
| Geometry | Tetrahedron projections, ray hits and normals, four inside/outside methods, farthest vertices, intersection counts and exact neighborhoods after hash-grid filtering |
| Intersections | Nine boolean decisions per worker, including segment and triangle contact, coplanar cases, shared vertex and edge IDs, and both precisions of the plane tolerance. |
| Grouped geometry | Interleaved faces of two overlapping tetrahedra. Check availability of roots, ray hits, triangle IDs, distances, intersection counts and box membership, including a missing label. |
| [Winding signs](../test/warp/winding.jl) | A shell of 1,536 triangles with a reversed inner surface. Compare two sign thresholds and scaled signed distances on 257 probes, including two deformed meshes after refitting. |
| Geometry derivatives | Signed distance gradient at the query point, and derivatives of a weighted combination of ray parameter and barycentric coordinates with respect to origins and directions |
| Volumes | Exact voxel and nearest-neighbor lookups including half ties, trilinear interpolation and spatial gradients, and index/world transforms for an anisotropic 8×8×8 grid |
| Sparse fields | Active coordinates from masked world points. For a second grid with repeated coordinates and holes, match field values, spatial gradients and adjoints of query positions, per-voxel data and the shared background. [Warp reference](../test/warp/volumes.py) |
| [Integer transfers](../test/warp/volume_transfer.jl) | Compare exact sparse lookups, writes, repeated additions and adjoints at integer voxel sites. |
| [Volume rebuilds](../test/warp/volume_workspace.jl) | Compare active coordinates, lookup labels, tile payload reset, hierarchy counts and overflow flags across topology changes. |
| [Strided copies](../test/warp/array_copy.jl) | Compare overlapping writes into a strided destination and both parent-array gradients. |
| [Matrix-free solves](../test/warp/linear_operator.jl) | Compare three simultaneous solutions of a periodic diffusion stencil and check the reported residuals, then warm start after a diagonal change. |
| Textures | A floating point line, a two-channel UInt8 image and a 3D scalar field. All use multiple mip levels. Compare sampled values and weighted derivatives with respect to shared positions and level of detail. |
| Arrays and sparse algebra | Inclusive and exclusive scans, stable pair and segment sorting, indexed gathers, repeated scatter sums and their input gradients, run-length encoding, sum and inner product, tridiagonal matrix and squared-matrix products |
| [Batched systems](../test/warp/sparse_batches.jl) | Five right-hand sides of a shared tridiagonal matrix. Check the product and gradients of input, initial output and stored coefficients. Compare solutions and check the reported residuals from CG, CR, BiCGSTAB and restarted GMRES before and after scaling the matrix. The second solve warm starts from the first. |
| [Changing sparse topology](../test/warp/sparse_buffers.jl) | Assemble a rectangular incidence matrix and its transpose for four connection sets. Check active block counts, products, direct transposed products and the derivatives of the original triplet weights. |
| [Sparse block conversion](../test/warp/sparse_reblock.jl) | Repack a scalar 36×36 system into 2×3, 6×1 and scalar blocks. Compare structure, mixed-precision values, masked assignment, source adjoints and the combined sparse product and sum. |
| [Factorized sparse inverse](../test/warp/fsai.jl) | Check selected columns exactly for a 42×42 system before and after refitting. Compare factors, products, CG and CR solutions in Float32. Test scalar Float32 storage and Float64 3×3 blocks with Float32 factors. |
| [Isosurfaces](../test/warp/isosurface.jl) | Compare an open field and all 256 cube sign masks. Check vertex positions and field adjoints. Compare oriented Surface Nets faces and per-cell Marching Cubes triangle counts and oriented boundaries. Interior diagonals may differ. |
| [Sparse isosurfaces](SPARSE_ISOSURFACE.md) | Compare occupied cells in reversed order, shared vertices, oriented contours and corner adjoints. Check octree ordering, cell widths and evaluation counts including padded regions. |
| Finite elements | All entries of six P1 matrices on an embedded triangle mesh and two tetrahedra. Both implementations apply reaction–diffusion, anisotropic stiffness and boundary mass matrices to every coordinate vector. |
| [Quadratic elements](../test/warp/fem_quadratic.jl) | Compare P2 node positions, assembled forms, energies and derivatives of the field and the geometry on triangles and tetrahedra. |
| Optimizers | Seven steps of Adam and Nesterov SGD on alternating inputs |
| Particle trajectory | Five semi-implicit steps and a scalar sum of squared lengths divided by two. With `--ad`, compare gradients of initial positions, velocities and accelerations. JWarp records in-place updates with checkpoint interval two. The reference uses separate buffers per step. |

Integer arrays, discrete geometry results and the first uniform draw
must agree exactly. Ray orientation is checked by sign and by value since
Warp's floating point result can be a few ulps from ±1. By default,
floating point comparisons use Julia's elementwise `isapprox` with absolute and relative
tolerances of 2×10⁻⁵. A vector element is compared by Euclidean norm.
The summed energy can have a larger absolute difference because the
reduction order varies. Its relative error is checked by the same rule.

For the batched and matrix-free systems, check that both solvers report
convergence on every column. They can stop at different iterations.
For each of the 40 tridiagonal and six periodic solutions per implementation,
evaluate `‖Ax-b‖₂/‖b‖₂` in Float64 on the host using the stencil directly.
Each reported relative residual must be between zero and 2×10⁻⁶ and
agree with this independent calculation within 5×10⁻⁸. This allowance
accounts for rounding in the Float32 matrix products on these inputs.

The [texture comparison](../test/warp/textures.jl) uses positions in
multiples of 1/64 and levels in multiples of 1/4. The
[Warp reference](../test/warp/textures.py) also samples the same inputs
on the CPU during a CUDA run. This measures the difference between
Warp's software and hardware interpolation. Each JWarp value must match
the software sample within the standard tolerance. Each component's
difference from Warp CUDA must stay within the measured CPU–CUDA difference
plus 2×10⁻⁵. A separate check caps that measured difference at 1/128 on
this particular fixture. Both coordinate and level derivatives are compared
directly against the selected backend with the standard tolerance.

With `--ad` and the versions listed in [local results](#local-results),
the live comparison passed 145 checks on CPU and 147 on CUDA. The extra
CUDA checks cover hardware texture filtering. Selected maximum absolute
differences from Warp on the same backend are shown below. The measured
errors depend on these inputs and the order of floating point operations.

| Output | CPU | CUDA |
| --- | ---: | ---: |
| Strided window copies and both parent gradients | 0 | 0 |
| Batched Krylov solutions, all four methods | 1.55×10⁻⁶ | 1.58×10⁻⁶ |
| Periodic matrix-free solutions | 0 | 1.19×10⁻⁷ |
| Local jet table | 1.61×10⁻⁶ | 1.91×10⁻⁶ |
| P2 triangle forms | 1.91×10⁻⁶ | 1.43×10⁻⁶ |
| P2 tetrahedron forms | 2.38×10⁻⁷ | 2.38×10⁻⁷ |

The maximum CUDA texture difference was 0.0039062523. The measured
Warp CPU–CUDA difference was 0.00390625. JWarp CUDA differed from
Warp CPU by at most 5.96×10⁻⁸ on those samples.

## Geometry benchmarks

```bash
julia --project=. -t4 benchmarks/grouped_bvh.jl
julia --project=. -t4 benchmarks/mesh_winding.jl
julia --project="$envdir" -t4 benchmarks/grouped_bvh.jl --cuda
julia --project="$envdir" -t4 benchmarks/mesh_winding.jl --cuda
```

[Grouped BVHs](../benchmarks/grouped_bvh.jl) compare scene-wide and
per-group Morton normalization and repeat the latter with reusable scratch
storage. Each builder answers 1,024 point queries
and checks hit counts and sums of original item IDs against exhaustive
search. The script counts visited nodes separately on the host. It reports
rebuild and traversal times for overlapping groups, widely spaced groups
and many small groups.

For the seeded scenes in this script, the CPU and CUDA builds gave the
same mean visits per point query. The two per-group paths also agreed
with each other. These are counts of tree nodes, independent of timing.

| Groups | Boxes per group | Center spacing | Global normalization | Per-group normalization |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,049 | 0 | 66.68 | 66.76 |
| 8 | 2,049 | 8,192 | 997.15 | 55.24 |
| 512 | 33 | 128 | 19.58 | 14.72 |

With widely separated groups the global bounds leave little resolution
for ordering boxes inside a group. Overlapping groups already use most
of the available range, so their visit counts changed very little.

[Winding queries](../benchmarks/mesh_winding.jl) compare the direct sum
and two opening distances on a triangulated sphere. The script reports
the extra refit cost, storage, maximum absolute error and the time for
1,025 queries near and far from the surface. The signed distance row
also includes closest-face traversal and threshold refinement. Both
scripts warm up each path, take the median of seven synchronized batches
and report Julia host allocations for one warmed call.

## Sparse solver benchmarks

```bash
julia --project="$envdir" -t4 benchmarks/sparse_batches.jl --cuda
"$PYTHON" -B benchmarks/sparse_batches_warp.py --cuda
julia --project="$envdir" -t4 benchmarks/fsai.jl --cuda
"$PYTHON" -B benchmarks/fsai_warp.py --cuda
```

Omit `--cuda` to use the CPU. Run each command separately on an idle
machine. These scripts warm up each operation and report the median
time per call across seven batches with a synchronization at the end of
each batch. Julia also reports the bytes allocated on the host by a
warmed call. Package loading and compilation are excluded.

The [batch benchmark](../benchmarks/sparse_batches.jl) checks every
product against a three-point stencil before measuring CG with a
recomputed residual. It uses 63 rows with two loads, 1,025 rows with
64 loads and 32,769 rows with four loads. Warp's `columns` strategy
is exercised on CUDA only. The scheduled iteration counts can differ,
so both [implementations](../benchmarks/sparse_batches_warp.py) check
the solution and the residual independently.

The [FSAI benchmark](../benchmarks/fsai.jl) and its
[Warp counterpart](../benchmarks/fsai_warp.py) use Float32 tridiagonal
systems with off-diagonal entries −8. Time the initial pattern search
and factor construction at diagonal 17. Shift the diagonal to 18 and
time checked refits, application to one vector, and CG with and without
the factor. The cases have 1,023 and 4,095 rows with support limits of
8 and 12 entries per row. Both versions verify the factor count, the
matrix product, convergence and the solution against a known vector.
Account for setup and refit costs when deciding how many solves justify
using a preconditioner.

## GPU particle benchmark

Use the environments above. Keep the GPU free of unrelated workloads
and run the scripts serially.

```bash
julia -t4 --project="$envdir" benchmarks/particles_cuda.jl
"$PYTHON" benchmarks/particles_warp.py
"$PYTHON" benchmarks/particles_warp.py --fresh-cache
julia -t4 --project="$envdir" benchmarks/particles_cuda.jl --small
"$PYTHON" benchmarks/particles_warp.py --small
```

Both [JWarp](../benchmarks/particles_cuda.jl) and
[Warp](../benchmarks/particles_warp.py) use Float32, blocks of 256,
an identical initial state, and a time step of 1/1024. The array of
structures (AoS) stores packed xyz triples. The structure of arrays
(SoA) stores the three coordinates separately. Each script checks the
final position and velocity of the first particle against the known
solution. The reported logical bandwidth counts 60 bytes per update,
comprising three triple reads and two triple writes. Cache behavior and
actual memory transactions can differ.

Each process times a synchronized first launch after allocation. That
time excludes interpreter startup, imports and array creation. Julia
may compile specializations on first use. Warp can load a previously
compiled kernel module. The SoA measurement follows AoS in both scripts
and can reuse compilation. Use `--fresh-cache` to give Warp a private
empty kernel cache without clearing the normal cache.

Steady-state timing is the median of seven batches with synchronization
at the batch boundary, divided by steps per batch. The default case
uses 4,194,304 particles and 64 steps per batch. The small case uses
16 particles and 512 steps, so it measures the rate of queued launches
including host overhead. It does not measure isolated device latency.

## Local results

Tests ran on Linux x86-64 using an Intel Core Ultra 7 270K Plus and
one NVIDIA GeForce RTX 5080 (sm_120, 16 GB). Driver 595.71.05,
Julia 1.12.6, KernelAbstractions 0.9.42, CUDA.jl 6.2.2 with CUDA runtime
13.3, Enzyme 0.13.199, CPython 3.11.15 and Warp 1.20.1 with toolkit
13.4. The CPU package was also tested on Julia 1.10.11. Multi-GPU,
AMDGPU and Metal behavior was not verified on this host.

On Julia 1.12.6 the 11 portable groups and the backend-specific checks
passed with the following counts. Each group is counted once, including
when run in a separate process. The CPU runs enabled bounds checking.

| Backend | Portable checks | Backend-specific checks | Total |
| --- | ---: | ---: | ---: |
| CPU | 32,866 | 1,001 | 33,867 |
| CUDA | 32,855 | 600 | 33,455 |

The separate Enzyme suite passed 512 checks across both backends.
The [documentation runner](../test/documentation.jl) executed 44 Julia
examples with `--ad`. These counts exclude the [live Warp comparisons](#compare-with-nvidia-warp).

In the matched large runs below, each row reports the median of three
separate process runs. The range shows all three steady-state batch
medians. Warp used its populated kernel cache. A preliminary run under
unrelated GPU load showed substantial variation and was excluded.

| Implementation | Layout | First launch (ms) | Warm step (µs) | Range (µs) |
| --- | --- | ---: | ---: | ---: |
| JWarp | AoS | 1062.868 | 305.660 | 304.542–306.596 |
| Warp | AoS | 2.390 | 303.299 | 302.881–303.622 |
| JWarp | SoA | 531.198 | 304.916 | 303.932–304.985 |
| Warp | SoA | 0.453 | 301.944 | 301.893–302.238 |

This is one streaming kernel on one GPU. The results provide a baseline
for tracking throughput and first-use costs. They say little about
irregular mesh traversal, sparse construction, solver convergence or
gradient replay.

## Short launches

The [launch benchmark](../benchmarks/launch.jl) times 16 particles with
the general kernel API, a prepared command and the validated integration
wrapper. Each timing is the median of 11 batches of 1024 steps, including
one synchronization per batch. A separate warmed call reports Julia host
allocations. In one four-thread CPU run on the system above all six
paths reported zero host bytes after warm-up. The three AoS times were
135, 123 and 148 ns per step in the order above. SoA took 199, 179 and
246 ns. Run it on the target machine before choosing a launch path.

```bash
julia -t4 --project=. benchmarks/launch.jl
julia -t4 --project="$envdir" benchmarks/launch.jl --cuda
```

## Trajectory memory

The [checkpoint benchmark](../benchmarks/checkpoints.jl) integrates 32,768
particles with Float32 positions, velocities and accelerations in place for
64 steps, then takes a squared norm. It checks final positions, all three
initial-state gradients and a directional derivative of the loss against
the closed form. The script warms up at the full problem size before
recording results. It compares a user-defined Euler kernel differentiated
by Enzyme at five checkpoint intervals with the built-in derivative of
`integrate_particles!` for the same update.

```bash
julia -t4 --project="$envdir" benchmarks/checkpoints.jl
julia -t4 --project="$envdir" benchmarks/checkpoints.jl --cuda
```

On the RTX 5080, the following numbers were reproduced in two independent
process runs. The saved payload comes from `tape_bytes` and includes the
position snapshot for the inner product. The peak is the increase in the
process's CUDA memory pool high-water mark over its live usage immediately
before recording. It covers recording, reverse replay and a forward direction,
with the gradients from the reverse pass still live. The benchmark resets
the high-water counter in its own process. It excludes already allocated
primal arrays, memory reserved but unused by the pool, and allocations
outside the pool. CPU allocation totals printed by the script measure
cumulative Julia allocations per stage.

| Checkpoint interval | Saved payload (MiB) | CUDA pool peak growth (MiB) |
| ---: | ---: | ---: |
| 1 | 72.375 | 77.125 |
| 4 | 18.375 | 26.500 |
| 8 | 9.375 | 22.000 |
| 16 | 4.875 | 26.500 |
| 64 | 1.500 | 77.125 |
| Built-in Euler rule | 0.375 | 2.875 |

The analytic Euler rule needs no per-step state. Its only saved array
comes from the final inner product. For the user-defined kernel, interval
8 used the least memory among the tested intervals. At interval 64 almost all intermediate states have to be
reconstructed at once during the reverse pass. An earlier implementation
that allocated fresh state on each launch reached 299.875 MiB at interval 8
under the same measurement. The current implementation reuses private
storage across segments and advances a single primal state in forward mode.
The best interval depends on the number, sizes and reuse of the arrays.
