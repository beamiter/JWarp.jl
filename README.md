# JWarp.jl (v0.1.0 proof-of-concept)

**An independent Julia-native, NVIDIA Warp-inspired kernel + spatial computing prototype.**

This is **not** NVIDIA Warp, not a port of its source, not an implementation of
all Warp APIs, and not affiliated with NVIDIA. This starter library is designed
as a foundation for future differentiable geometry, contact, and robotics work.

## What works in the source code

- Warp-style GPU/CPU kernel authoring with `@kernel`, `@index` and `launch!`
  using the existing Julia package `KernelAbstractions.jl`.
- `Vec3{T}` / `Vec3f` immutable, GPU-friendly vector arithmetic.
- One-kernel batched symplectic-Euler particle stepping.
- One-kernel batched sphere/sphere signed distance and normals.
- Geometric primitives: sphere/plane SDF, analytic sphere SDF gradient,
  ray/sphere intersection.
- CPU-focused tests; optional CUDA example.

**Execution status (2026-10-27):** Validated on Linux with Julia 1.12.6 and
KernelAbstractions 0.9.42. `Pkg.test()` passes all 26 CPU assertions; both CPU
examples and the CPU smoke benchmark run successfully. All nine Julia files
parse, and `Test.detect_ambiguities(JWarp; recursive=true)` reports no method
ambiguities. Julia 1.10 compatibility has not yet been tested. GPU kernel
compilation and CUDA execution remain unvalidated because the validation host
has no working NVIDIA driver. This is still an early proof of concept.

## Quick start

Install Julia 1.10+ on your system, then clone and test the package:

```bash
git clone https://github.com/beamiter/JWarp.jl.git
cd JWarp.jl
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. examples/particles_cpu.jl
julia --project=. examples/contact_cpu.jl
```

To install directly into another Julia environment (the package is not yet
registered in General):

```julia
using Pkg
Pkg.add(url="https://github.com/beamiter/JWarp.jl", rev="master")
```

GPU example (NVIDIA with compatible drivers):

```bash
julia --project=. -e 'using Pkg; Pkg.add("CUDA")'
julia --project=. examples/particles_cuda.jl
```

This package does *not* require the CUDA dependency for CPU use. Backend selection
is based on the array type; supported GPU backends require separate installation
and compatible system drivers. This package has not been tested on GPU.

## CPU compatibility checks

The GitHub Actions CPU workflow runs `Pkg.test()` on the Julia 1.10 series and
Julia 1.12.6. The suite covers both built-in kernels, direction rescaling and
degenerate ray cases, timestep conversion, ordered launches, and a
non-square 2D user kernel. This workflow does not validate CUDA or Warp parity.

Run the separate NVIDIA Warp CPU comparison from a Python 3.12 virtual
environment (the Python packages are not JWarp runtime dependencies):

```bash
python -m pip install 'numpy==2.3.5' 'warp-lang==1.19.0'
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python validation/warp_cpu.py
```

The runner checks constant-acceleration, semi-implicit Euler integration in
both Float32 and Float64: an empty batch, a single particle, and 257 particles
over five steps. It compares the final position and velocity from both CPU
kernels with each other and with a closed-form result. It does not benchmark
either implementation, establish parity for other APIs, or test CUDA.

A smaller committed reference set checks four ordinary sphere contacts and
a 3×5 coordinate-coded launch in `Pkg.test()`; these tests do not install or
execute Python. To regenerate their CSVs with the pinned Warp CPU kernels:

```bash
python validation/generate_warp_fixtures.py
git diff -- test/fixtures
```

### Same-host CPU timing

After the CPU parity setup above, run both drivers separately on the same
available CPU core (replace `0` below if that core is outside your affinity):

```bash
taskset -c 0 julia --threads=1 --project=. benchmarks/matched_cpu.jl
taskset -c 0 python benchmarks/matched_cpu.py
```

The CSV rows report median and min/max microseconds per completed step over
15 warmed samples. Both use resident AoS arrays, equivalent Float32/Float64
steps and the same inputs. Reset and full numerical checks are outside each
timer. Inputs and loop counts match; the Julia driver measures its public
integration API (including alias/backend checks), while Warp uses its
direct kernel launch. The 255/256/257 cases bracket a Julia workgroup
boundary. This is host API wall time, not kernel-only, process startup, CPU
thread scaling, or CUDA performance. Repeat in reversed order to check for
host noise; capture CPU model, affinity and version information with results.

## Julia API sample

```julia
using JWarp

@kernel function scale_kernel!(output, input, factor)
    i = @index(Global, Linear)
    @inbounds output[i] = factor * input[i]
end

input = Float32[1, 2, 3, 4]
output = similar(input)
launch!(scale_kernel!, output, input, 2f0; sync=true)
@assert output == Float32[2, 4, 6, 8]

x = fill(Vec3f(0, 0, 0), 100_000)
v = fill(Vec3f(1, 0, 0), 100_000)
a = fill(Vec3f(0, -9.81f0, 0), 100_000)
integrate_particles!(x, v, a, 0.01f0; sync=true)
```

## Important limitations

- **No general automatic differentiation / tape / backward kernels yet.**
  `sphere_sdf_gradient` is an analytic special case, not a general AD system.
- No BVH, triangle mesh, hash grid, sparse linear algebra, FEM, physics engine,
  G1 solver, automatic contact Jacobians, tile programming or CUDA graph capture.
- `Vec3` array layout is AoS, not yet optimized against a SoA representation.
- `launch!` checks backend *types*, not the exact device ID of every array;
  use arrays on one device and do not mix CPU/device arrays.
- Geometry degenerate-case conventions are deliberately simple.
- `@kernel` is a re-export of KernelAbstractions, *not* a new compiler.

## Scope

The long-term goal is to capture Warp's **programming experience** in Julia,
not to reproduce Warp's implementation. NVIDIA's Newton is the higher-level
simulation engine built on Warp; physics-engine functionality is a separate
project layer. See `docs/ROADMAP.md` for planned milestones and validation gates.

## Upstream dependencies / design references

- https://nvidia.github.io/warp/
- https://juliagpu.github.io/KernelAbstractions.jl/
- https://cuda.juliagpu.org/stable/
- https://enzymead.github.io/Enzyme.jl/stable/
- https://newton-physics.github.io/newton/

## License

MIT license for this original proof-of-concept source.
