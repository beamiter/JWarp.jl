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
cover streams, graph capture of integration and sparse reassembly with
changing input values, and invalid storage combinations. The
multi-device check runs only when multiple GPUs are present.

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

[Julia](../test/warp/compare.jl) generates 257 Float32 inputs using
`Random.Xoshiro(12345)`. Both sides read the same values. The
[Python reference](../test/warp/reference.py) writes typed arrays to a
private temporary directory. Each row of the Python tables corresponds
to one column of the Julia tables. The mesh indices are zero-based on
disk and converted by the JWarp constructor. The tests compare the
following operations on each backend.

| Workload | Comparison |
| --- | --- |
| Rotations and motion | Vector products, rigid transforms, quaternion interpolation, Euler conversion, signed singular values, QR reconstruction, twists, wrenches and point velocities |
| Articulated motion | [Direct tree traversal](../test/warp/kinematics.py) compared with the Julia sparse Jacobian in 64 scenes with four links each. Test link velocities, generalized forces and adjoints of axes and reference points. |
| Random streams | Five integer results and 26 scalar sample components per worker, including a CDF draw, normal draw and surface and volume samples |
| Geometry | Tetrahedron projections, ray hits and normals, four inside/outside methods, farthest vertices, intersection counts and exact neighborhoods after hash-grid filtering |
| Intersections | Nine boolean decisions per worker, including segment and triangle contact, coplanar cases, shared vertex and edge IDs, and both precisions of the plane tolerance. |
| Grouped geometry | Interleaved faces of two overlapping tetrahedra. Check availability of roots, ray hits, triangle IDs, distances, intersection counts and box membership, including a missing label. |
| Geometry derivatives | Signed distance gradient at the query point, and derivatives of a weighted combination of ray parameter and barycentric coordinates with respect to origins and directions |
| Volumes | Exact voxel and nearest-neighbor lookups including half ties, trilinear interpolation and spatial gradients, and index/world transforms for an anisotropic 8×8×8 grid |
| Sparse fields | Active coordinates from masked world points. For a second grid with repeated coordinates and holes, match field values, spatial gradients and adjoints of query positions, per-voxel data and the shared background. [Warp reference](../test/warp/volumes.py) |
| Textures | A floating point line, a two-channel UInt8 image and a 3D scalar field. All use multiple mip levels. Compare sampled values and weighted derivatives with respect to shared positions and level of detail. |
| Arrays and sparse algebra | Inclusive and exclusive scans, stable pair and segment sorting, indexed gathers, repeated scatter sums and their input gradients, run-length encoding, sum and inner product, tridiagonal matrix and squared-matrix products |
| Finite elements | All entries of six P1 matrices on an embedded triangle mesh and two tetrahedra. Both implementations apply reaction–diffusion, anisotropic stiffness and boundary mass matrices to every coordinate vector. |
| Optimizers | Seven steps of Adam and Nesterov SGD on alternating inputs |
| Particle trajectory | Five semi-implicit steps and a scalar sum of squared lengths divided by two. With `--ad`, compare gradients of initial positions, velocities and accelerations. JWarp records in-place updates with checkpoint interval two. The reference uses separate buffers per step. |

Integer arrays, discrete geometry results and the first uniform draw
must agree exactly. Ray orientation is checked by sign and by value since
Warp's floating point result can be a few ulps from ±1. The other
comparisons use Julia's elementwise `isapprox` with absolute and relative
tolerances of 2×10⁻⁵. A vector element is compared by Euclidean norm.
The summed energy can have a larger absolute difference because the
reduction order varies. Its relative error is checked by the same rule.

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
