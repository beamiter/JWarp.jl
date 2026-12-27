# Dense tile factorizations and solves

Use the tile routines for small dense systems, including batches of independent
systems. For example, each pair of coupled shafts in the
[gear example](../examples/tile_gears.jl) contributes a symmetric indefinite
3×3 matrix. One call factors all 257 matrices. The example also builds the
same systems inside a kernel and checks speeds, first derivatives and
second derivatives against closed-form expressions.

```bash
julia --project=. examples/tile_gears.jl
```

In an [environment with CUDA](../README.md#optional-cuda-and-enzyme-tests)
append `--cuda` to run the same example on the GPU.

## Choosing a factorization

| Matrix | Factor | Solve |
| --- | --- | --- |
| General square | `lu, p, info = tile_lu(a)` | `tile_lu_solve(lu, p, b)` |
| Symmetric, possibly indefinite | `ld, p, info = tile_ldlt(a)` | `tile_ldlt_solve(ld, p, b)` |
| Symmetric positive definite | `l = tile_cholesky(a)` | `tile_cholesky_solve(l, b)` |
| Lower or upper triangular | Use the matrix directly | `tile_lower_solve(l, b)` or `tile_upper_solve(u, b)` |

Use one floating-point type, Float32 or Float64, on a single backend. The
matrix order n is 1 through 64. Use arrays for batched work from host code
and [static values](#inside-a-kernel) for small systems inside a kernel.

| Quantity | One matrix | B matrices |
| --- | --- | --- |
| Input and packed factor | `(n,n)` | `(n,n,B)` |
| Pivots | `(n,)` | `(n,B)` |
| Status | `(1,)` | `(B,)` |
| One right-hand side and solution | `(n,)` | `(n,B)` |
| R right-hand sides and solutions | `(n,R)` | `(n,R,B)` |

The symmetric routines default to `fill_mode=:lower`. Only the selected
triangle of the input is read. The other triangle of the factor is zero.
With `fill_mode=:upper`, both the input triangle and the output layout
are transposed. Pass the same mode to the solve. Triangular solves read
the indicated triangle including the diagonal.

For general matrices, `tile_lu_solve(lu, p, b; transposed=true)` solves
`transpose(a)*x = b` using the original factors. This reverses the order
of triangular substitutions and applies the inverse row permutation last.

```julia
using JWarp

a = [0.0 0 3; 0 2 1; 3 1 0]
b = [1.0 0; 2 1; 0 -1]
ld, pivots, info = tile_ldlt(a)
@assert only(info) == 0
@assert pivots == [-3, -3, 3]
@assert a * tile_ldlt_solve(ld, pivots, b) ≈ b
```

## Diagonal shifts

`tile_diag_add(a, d)` adds a vector to the diagonal of each matrix. For
a batch, pass a shared vector of length n or an array of shape `(n,B)`
with one column per matrix. For repeated regularized solves, reuse the
output via `tile_diag_add!(out, a, d)` or update just the diagonal via
`tile_diag_add!(a, d)`. Diagonal addition has no order limit. Elements
must share a bits type closed under addition. Dense floating-point arrays
and packed vectors support Tape with no snapshots. The gradient of a
shared vector is the sum of the diagonal gradients in batch order.

## Inside a kernel

The same nonmutating functions accept immutable static matrices. Each
thread owns a full small system. For example, the following kernel
projects a right-hand side through a regularized normal matrix.

```julia
using JWarp

@kernel function regularized!(out, matrices, rhs, shift)
    i = @index(Global, Linear)
    @inbounds begin
        a = matrices[i]
        h = tile_diag_add(transpose(a)*a, shift)
        out[i] = tile_cholesky_solve(tile_cholesky(h), rhs[i])
    end
end

a = [Mat22f(1, 2, 0, 1)]
b = [Vec2f(3, -1)]
x = similar(b)
launch!(regularized!, x, a, b, Vec2f(0.25))
@assert (transpose(a[1])*a[1] + 0.25f0*one(a[1]))*x[1] ≈ b[1]
```

`Mat22`, `Mat33`, `Mat44` and `SpatialMatrix` are static matrices.
The LU and LDLᵀ results contain a static factor, an immutable vector
of one-based pivots and a scalar Int32 status. Pass a packed vector or
a static matrix of right-hand sides to the solve. It returns the same
type as the right-hand side. Local storage and compilation costs grow
with the matrix order, so prefer the batched array routines for larger
tiles.

Static matrices may hold jets based on Float32 or Float64. Use
`JetSpace` for gradients or `JetSpace2` for both gradients and Hessians.
The primal values determine the pivots. The [gear example](../examples/tile_gears.jl)
seeds one ratio and evaluates all three quantities in one kernel.

## Reading the packed factors

- **LU** uses partial row pivoting. Start with `order = collect(1:n)` and
  swap positions k and `pivots[k]` in increasing k. Then
  `a[order,:] ≈ L*U`. The strict lower part of the output holds L without
  its unit diagonal. The remaining entries hold U.
- **LDLᵀ** uses Bunch-Kaufman pivoting. For a positive pivot, swap k with
  `pivots[k]` in the order vector and advance by one. For a negative pivot,
  the next entry repeats it. Swap k+1 with `-pivots[k]` and advance by two.
  Then `a[order,order] ≈ L*D*transpose(L)`. The diagonal holds the diagonal
  of D. The paired pivots identify the entries `ld[k+1,k]` that complete
  symmetric 2×2 blocks of D. Set these entries to zero when forming L.
  The remaining strict lower entries already have their final order. The
  [tests](../test/tile_factors.jl) show the unpacking procedure.
- **Cholesky** returns L with `a ≈ L*transpose(L)`, or U with
  `a ≈ transpose(U)*U` for `:upper`.

Pivots and status use Int32. To convert the
[Warp 1.20 pivot encoding](https://github.com/NVIDIA/warp/releases/tag/v1.20.0)
to JWarp, add one to each nonnegative pivot and leave negative entries
alone. The status has the same interpretation. Zero means success, and a
positive value gives the first exactly zero pivot for LU or LDLᵀ. A
singular factorization still completes. For Cholesky, pass a status vector
as `info=...` to record the first nonpositive or nonfinite pivot.
The routines assume finite entries in the selected input and do not estimate
conditioning. Check status and the residual before trusting a solution.
Use pivots from the matching factorization. Invalid swap indices and
singular scalar pivots produce NaN solutions for the affected systems.

## Reuse and differentiation

Reuse output arrays to avoid allocating result buffers on each forward pass.
For CUDA graph capture warm up with the exact same shapes and argument
types. No host copy of the pivots or status is required during replay.

```julia
using JWarp

a = [0.0 2; 3 1]
b = [1.0, -2.0]
lu = similar(a)
rows = similar(a, Int32, size(a, 1))
status = similar(a, Int32, 1)
x = similar(b)
tile_lu!(lu, rows, status, a)
tile_lu_solve!(x, lu, rows, b)
@assert a * x ≈ b
```

`tile_ldlt!` and `tile_ldlt_solve!` have the same argument order. The
Cholesky and triangular variants omit the pivot arguments. Exact in-place
factorization is supported by passing the same array as input and factor.
Omitting the final matrix in `tile_lu!` or `tile_ldlt!` has the same effect.
For Cholesky, `tile_cholesky!(a; zero_opposite=false)` preserves the
unselected triangle. Omit the final right-hand side argument from a
mutating solve to overwrite its first argument. Partial overlap and
overlapping output arrays are rejected. Use `stream` and `sync` as with
[`launch!`](COMPATIBILITY.md#execution).

All three factorizations and all five solves support [Tape](AD.md)
without Enzyme. Replay uses private snapshots of packed factors, pivots
and, for a solve, the solution. Pivot decisions and block sizes stay fixed.
At singular matrices or changes in those decisions the derivatives can be
undefined. For symmetric inputs only the selected triangle receives
gradients. One off-diagonal entry represents both symmetric occurrences.
For an in-place Cholesky factorization that preserves the other triangle,
the unchanged entries pass their derivatives through.

For `A*x = b` the forward direction solves `A*dx = db - dA*x`.
The reverse pass solves `transpose(A)*λ = seed` and adds λ to the
right-hand side adjoint. The matrix contribution is
`-λ*transpose(x)`, projected onto the stored parameters. Multiple columns
accumulate their contributions in column order. To differentiate with
respect to the original matrix, record the factorization as well as the
solve. Recording just the solve gives derivatives with respect to the
packed factor.

## Batch execution and measurement

A CPU worker factors each matrix directly in the output storage.
Triangular substitution uses a private vector per right-hand side.
On CUDA, orders through four use a private factor per thread and
orders through eight use a private solve per thread. Larger systems
use one workgroup per matrix or right-hand side. Pivoted factorizations
share the pivot panel before applying row interchanges and updating
the trailing matrix. Cholesky uses one lane per row. The largest
Float64 factor uses 32 KiB of shared matrix storage. A cooperative
solve pads that matrix by one row for efficient transposed reads.

The paired [Julia](../benchmarks/tile_factors.jl) and
[Warp](../benchmarks/tile_factors_warp.py) benchmarks use the same
deterministic Float32 inputs. They force row swaps for LU and 2×2
pivots for LDLᵀ. Each run checks reconstruction and a two-column
Cholesky solve before reporting success.

```bash
julia --project=. -t4 benchmarks/tile_factors.jl
python benchmarks/tile_factors_warp.py
```

In environments with CUDA, append `--cuda` to both commands. Use
`--cuda --graph` to replay groups of 32 captured launches. The
reference script also accepts `--native` to disable cuSOLVERDx.
Times are medians in microseconds per **whole batch**, after warmup,
with synchronization at each sample boundary. Direct launch timings
include host dispatch. The Julia `host_bytes` count measures a single
direct call to the preallocated operation, even in graph mode.
