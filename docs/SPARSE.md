# Several loads on a shared sparse system

Use columns for independent right-hand sides. For a matrix with `m` block
rows, `n` block columns and `k` loads, `X` has size `(n, k)` and `Y` has size
`(m, k)`. Each column is contiguous in a dense Julia array. This corresponds
to a row of a batch in Python Warp. For scalar CSR use scalar entries. For
3×3 BSR blocks, use one `Vec3` per entry. Rectangular blocks can change the
element type, for example `Vec3f` in and `Vec2f` out for a 2×3 block.

## Products

```julia
using JWarp, LinearAlgebra

rows = [1, 1, 2, 2, 2, 3, 3]
cols = [1, 2, 1, 2, 3, 2, 3]
A = bsr_from_triplets(3, 3, rows, cols, Float32[4, -1, -1, 4, -1, -1, 4])
B = Float32[1 3; 2 2; 3 1]
Y = A * B
@assert Y == Float32[2 10; 4 4; 10 2]
bsr_mv!(Y, A, B; alpha=2, beta=-1)
@assert Y == A * B
```

`bsr_mv!(Y, A, X)` implements `Y = alpha*A*X + beta*Y`. The defaults are
one and zero. Zero `beta` skips reading old Y. Zero `alpha` skips reading
the matrix entries and X in the product. `mul!` also accepts matrix operands.
For `X === Y` supply `work_buffer=similar(X)`, or reuse that separate array.
Other overlaps are rejected. The workspace is temporary and its old contents
are discarded. `transpose=true` uses the transpose of every stored block
and scatters into the destination with scalar atomics. Results can differ
by rounding units between runs. For repeated products in a deterministic
row order, use `bsr_transposed(A)` once when A is fixed.

| `algorithm` | Work distribution |
| --- | --- |
| `:auto`, `:rows` | One worker per block row and right-hand side in a single launch. |
| `:columns` | Each worker reads the sparse row once per group of up to four right-hand sides. No transpose buffers are needed. |
| `:loop` | Launch an independent row kernel for each column. |

All three strategies accept a tape, rectangular blocks and CPU or CUDA
arrays. `bsr_scale!(A, factor)` multiplies the stored values in place,
keeping explicit zeros and the sparsity pattern. The factor is constant
during differentiation.

## Preparing a solve

The example below continues with the same `A` and `B`.

```julia
plan = KrylovSolve(A; method=:cg, nrhs=size(B, 2), tol=1e-5, residual=:fresh)
X = similar(B)
solve!(X, plan, B)
@assert all(plan.converged)
@assert norm(A*X - B) <= 1e-5 * norm(B)
first_solution = copy(X)

bsr_scale!(A, 2)
solve!(X, plan, B; x0=X)
@assert all(plan.converged)
@assert isapprox(X, first_solution/2; rtol=2e-5)
@show krylov_results(plan)
```

`solve!` starts at zero unless given `x0`. It returns the supplied output
even if a column fails. Check the diagnostics before using the solution.
For a single right-hand side pass vectors or one-column matrices throughout.
The output can be the RHS, the initial guess, or both. Shifted, overlapping
storage is rejected. `ldiv!(X, plan, B)` is the zero-start spelling.

Use `with_nrhs(plan, k)` to process a shorter batch, for example the last
three columns after several batches of 64. The smaller plan has separate
diagnostics and statistics. It shares the workspace, working matrix and
preconditioner. Run these solves sequentially and order any graph replays
that share the workspace.

| Method | Matrix assumption | Preconditioning |
| --- | --- | --- |
| `:cg` | Symmetric positive definite | Symmetric positive definite inverse |
| `:cr` | Symmetric. Indefinite problems can break down. | Symmetric positive definite inverse |
| `:bicgstab` | General real | Fixed right inverse |
| `:gmres` | General real | Fixed right inverse, restarted Arnoldi basis |

A prepared solve binds one nonempty square operator with square blocks.
Pass a `BSRMatrix`, `BSRBuffer`, dense matrix, diagonal vector or
`LinearOperator`. Supply `M=jacobi_preconditioner(A)` for a BSR matrix,
`M=FSAI(A)` for a compact BSR matrix or an explicit inverse operator.
Setup does not check the global symmetry or definiteness of A.
An existing preconditioner keeps its own values when A changes. Refresh or
rebuild it when needed. For an existing function `op!(out, input)` that
writes the entire result, use `cg!`, `cr!`, `bicgstab!` or `gmres!`. The single-system
`cg!` and `cr!` also accept `restart=k` to rebuild the residual and search
directions every k iterations. On a prepared plan `restart` applies to
GMRES only.

`maxiter` bounds the work of each column independently. For GMRES the
default restart length is 64, clipped to the scalar dimension and the
iteration limit. Each CPU worker or CUDA workgroup handles a complete
right-hand side, including reductions and the projected GMRES problem.
This layout targets many simultaneous loads. For a large system with
one or two loads, benchmark the single-system functions as well.

## Matrix-free solves

For a stencil, supply a row function and the arrays it reads. Each call
receives one column of the input, a one-based row number, the coefficients
and any extra arguments. The kernel handles the output and the loop over
right-hand sides. Here the two end rows have a single neighbor.

```julia
using JWarp

function diffusion(x, i, d, edge)
    v = d[i]*x[i]
    i > 1 && (v -= edge[i-1]*x[i-1])
    i < length(x) && (v -= edge[i]*x[i+1])
    return v
end

n = 129
d, edge = fill(4f0, n), ones(Float32, n-1)
op = LinearOperator((n,n), diffusion, d, edge)
target = Float32[cos(i*j) for i in 1:n, j in 1:3]
loads = op * target
solver = KrylovSolve(op; nrhs=3, M=inv.(d), tol=1f-5, residual=:fresh)
u = solve!(similar(loads), solver, loads)
@assert all(solver.converged)
@assert isapprox(u, target; rtol=2f-5)
```

Pass the coefficients as explicit arguments, including any extra arrays.
The row function must be an isbits callable that reads its arguments
without changing them. Coefficients and edge weights can change in place
between solves. For CUDA, put the arrays on the same device before
constructing the operator and use `all(Array(solver.converged))` to
inspect results on the host. See the [graph test](../test/prepared_solve_cuda.jl)
for changing weights on replay.

`LinearOperator(matrix)` and `LinearOperator(diagonal)` also support
`mul!(y, op, x, alpha, beta)`. Inputs and outputs must have disjoint
storage for this product. A custom row always uses its coefficient
precision. Dense and diagonal wrappers support a different working
precision in JWarp. Warp 1.20.1 restricts this option to sparse matrices.
Both explicit wrappers support tape recording for products. The adjoint of
the coefficient array sums the contributions from all right-hand sides.
A custom row function has no general transpose rule and cannot be recorded.

## Precision and diagnostics

Use `working_dtype=Float32` to iterate in single precision with a Float64
matrix, RHS and solution. The working values are refreshed on the device
on every solve. A preconditioner must use the working precision.
`residual=:recurrence` reports the iterative estimate. Use `residual=:fresh`
to recompute `‖A*x-b‖` at the caller's precision, including the final
rounding of x. If a solution overflows on conversion to the output type,
both policies mark that column `:nonfinite`. A failed fresh check reports `:residual_mismatch` if the
iteration had declared convergence. There is no iterative refinement.

The tolerance is `max(atol, tol*‖b‖, floor)` in working precision. Float32
defaults to `tol=1e-6` with a floor of `1e-18`. Float64 defaults to
`tol=1e-12` with a floor of `1e-36`. The default `atol` is zero. At least
one tolerance must be positive. The zero RHS selects the zero solution.

- `iterations`, `converged`, `absolute_residual`, `relative_residual` and
  `tolerance` stay on the backend. Each new call overwrites them.
- `krylov_results(plan)` reads a vector of `KrylovResult` on the host,
  including the termination reason. Iterations count the work done on
  **each column**. Warp's scheduled batch iteration count can differ.
- `stats` contains the sum of iteration counts, maximum iteration count,
  failed columns and total attempted columns. `residual_maxima` stores
  maximum absolute and relative residuals. Use `reset_stats!(plan)`
  to clear these cumulative statistics.

Build the plan and warm up each argument combination before CUDA graph
capture. Keep arrays, storage sizes and addresses fixed. For an ordinary
`BSRMatrix` keep the topology fixed as well. A `BSRBuffer` can change the
active rows and columns. Updating coefficients in place, solving and
resetting statistics can all be captured.
Use a single stream or explicitly order operations that share a plan.
See [CUDA graph tests](../test/prepared_solve_cuda.jl).

## Differentiation

Use `solve_spd!(X, A, B; tape)` to differentiate a converged symmetric
positive definite solve. It checks convergence on the host and leaves X
unchanged if any column fails. Its [implicit rule](AD.md#differentiating-a-linear-system)
sums contributions to A from all columns. `solve!` itself cannot be
recorded. The [heat equation example](../examples/batched_diffusion.jl)
runs both paths and checks the derivative against an analytic solution.

## Changing sparsity during replay

Use `BSRAssemblyPlan` when the input coordinates stay fixed. For moving
connections use `BSRBuffer` and `BSRTripletWorkspace`. The matrix reserves
one total capacity for all rows, with active blocks stored contiguously at
the front. A workspace of capacity k accepts up to k input triplets, which
may contain more duplicates than there are free output slots. Only the
number of distinct retained blocks has to fit in the output.

```julia
using JWarp

r = Int32[2, 1, 1, 1, 2]
c = Int32[2, 1, 1, 2, 1]
v = [3., 1., 2., -1., -1.]
used = Int32[5]
K = BSRBuffer(2, 2, zeros(4))
work = BSRTripletWorkspace(K, length(v))
plan = KrylovSolve(K)
x = zeros(2)
b = [1., 1.]
for active in (5, 3)
    used[1] = active
    bsr_set_from_triplets!(K, work, r, c, v; count=used)
    solve!(x, plan, b)
    @assert all(plan.converged)
    @assert K*x ≈ b
end
@assert bsr_capacity(K) == 4 && bsr_nnz(K) == 2
```

Pass all arrays on the same backend. Triplets use one-based indices unless
`index_base=0`. Supply a host integer or a one-element Int32 or Int64 vector
as `count`. The latter lets a device kernel set the active input prefix on
each graph replay. Within a row, equal columns are summed in input order,
including on the GPU. `drop_zeros=true` removes exactly zero sums.

A failed assembly leaves the previous matrix unchanged. By default the call
checks the result on the host. For CUDA graph capture use `check=false`
after warming up with the exact argument types. Inspect `Array(work.status)`
after replay. The first entry counts invalid indices or is −1 for an invalid
device count. For valid inputs the second gives the required output capacity.
A subsequent captured product or solve still runs against the previous matrix
on failure. Check both the assembly and the solver status.

- `bsr_set_transpose!(dest, workspace, K)` writes the active transpose to
  another buffer. Give its workspace space for `bsr_capacity(K)` entries.
- `bsr_compress(K; prune_numerical_zeros=false)` copies active storage into
  a compact `BSRMatrix`. Omitting the keyword removes exactly zero blocks.
  This call and `bsr_nnz(K)` read a scalar back to the host. Inside a kernel
  the active count is `K.offsets[end]-1`.
- Checked assembly and transpose, compression, products and `solve_spd!`
  can all be recorded. Each call differentiates its selected blocks. The
  tape saves the grouping and index information it needs for replay.
  Inactive triplets and pruned groups have zero derivative.

The [spring network example](../examples/spring_network.jl) changes the
number and endpoints of the braces in a ring. It solves three load cases
per configuration. On CUDA the updates share a graph. A separate tape
compares the derivative of compliance with the squared difference of the
endpoint displacements for each spring.

## Converting blocks and rebuilding products

`bsr_copy` changes the scalar precision, the block shape or both. Each
new block dimension must divide its old dimension or be a multiple of
it, and divide the corresponding scalar dimension of the matrix. Each
block side can be 1, 2, 3, 4 or 6. The shape `(1,1)` gives scalar CSR.
The output contains every block overlapping stored source coefficients.
Expanding a merged block can therefore expose explicit numerical zeros.
Use `bsr_compress` to drop zero blocks or `structure_only=true` to get a
zero-filled copy of the pattern.

```julia
using JWarp

A = bsr_from_triplets(6, 6, [1,1,2,4,6], [1,4,2,4,6], Float32[2,1,-1,3,4])
packed = bsr_copy(A; block_shape=(2,3), scalar_type=Float64)
@assert size(packed) == (3,2)
unpacked = bsr_copy(packed; block_shape=(1,1), scalar_type=Float32)
@assert A * ones(Float32,6) == unpacked * ones(Float32,6)
@assert bsr_nnz(bsr_compress(unpacked)) == bsr_nnz(A)

# Restrict the copy to the existing diagonal mask.
diagonal = bsr_diag(zeros(Float32,6))
bsr_assign!(diagonal, packed)
@assert diagonal.values == Float32[2,-1,0,3,0,4]
```

`bsr_assign!(dest, A)` writes only to the current pattern of `dest`.
Missing input coefficients become zeros. Pass a `BSRPatternWorkspace`
as the second argument to replace the pattern in a `BSRBuffer`. This also
works for sums and products of compact or capacity-backed matrices.
The output storage must be disjoint from the inputs when rebuilding.

```julia
P = BSRBuffer(6, 6, zeros(Float32,36))
S = BSRBuffer(6, 6, zeros(Float32,36))
w = BSRPatternWorkspace(P)
bsr_mm!(P, w, A, A)
bsr_axpy!(S, w, P, A; alpha=2, beta=-3)
u = Float32.(1:6)
@assert S*u == 2*(A*(A*u))-3*(A*u)
bsr_assign!(S, w, packed)
@assert S*u == A*u
```

Each update counts output blocks per row, computes offsets by an
inclusive scan and enumerates sorted columns in device storage. The
workspace holds row counts and partial sums. A product merges source
rows without allocating every pairwise contribution. With a workspace
`bsr_mm!` requires `beta=0`. Without one it accepts `beta` and uses the
existing destination as a fixed mask.

`Array(w.status)` gives an overflow flag and the required block count for
the latest update. An overflow leaves the previous output unchanged.
Use separate workspaces when each status must remain available, for
example while [replaying a graph](../test/sparse_pattern_cuda.jl) with
`check=false`. Checked updates support `backward!` and `jvp`. The tape
retains the offsets and columns of each mutable pattern for replay.
The [conversion tests](../test/sparse_reblock.jl) overwrite all intermediate
buffers before checking derivatives of a sparse polynomial.

## Factorized sparse approximate inverses

An `FSAI` applies the positive definite operator `transpose(G)*G`. Each row
of G is computed independently from a small principal submatrix. Supply
a symmetric positive definite `BSRMatrix` with both triangles stored.
Square blocks expand to scalar coordinates during selection. Global
symmetry and definiteness are caller assumptions.

```julia
using JWarp

A = bsr_from_triplets(2, 2, [1, 1, 2, 2], [1, 2, 1, 2], [3., -1., -1., 3.])
M = FSAI(A; max_row_size=2, reuse_pattern=true)
b, x = [2., 4.], zeros(2)
@assert cg!(x, A, b; M, tol=1e-10).converged
@assert A*x ≈ b
bsr_scale!(A, 2)
fsai_update!(M)
fsai_apply!(x, M, b)
@assert A*x ≈ b  # Both factor rows have full support in this example.
```

The diagonal scaling D has entries `1/sqrt(A[i,i])`. For row i the support S
starts with i. The builder solves `(D*A*D)[S,S]*z = e₁` and appends earlier
columns with the largest absolute off-support residuals. The row on S is
`z .* D[S] / sqrt(z[1])`, where `D[S]` denotes the selected scale factors.
The local Cholesky factor grows by one row at a time. The workspace processes
chunks of rows, limiting the total size of the quadratic scratch matrices.

| Option | Effect |
| --- | --- |
| `max_row_size=8` | Limit the number of scalar entries per row to 1 through 64. One gives scalar Jacobi. |
| `max_step_size=1` | Add up to this many distinct candidates per search. A larger value can select a different support. |
| `kap_tolerance=1e-3` | Stop when the relative improvement `1-z_old[1]/z_new[1]` is at most this value. Zero disables the test. |
| `pivot_floor` | Truncate before a failed equilibrated pivot. Defaults to `1e-6` for Float32 and `1e-12` for Float64. |
| `factor_dtype` | Store Float64 factors in Float32 when requested. GT transposes the rounded values and both products accumulate in the source precision. |

Use `fsai_apply!(out, M, x; y=out, alpha=1, beta=0)` for an affine product
`alpha*M*x + beta*y`. Scalar and matching packed block loads work with
one or several columns, including exact in-place operation. `M(out, x)`
and `mul!(out, M, x)` use the defaults. Use `M` in `cg!`, `cr!` or a prepared
solve on the same block type and working precision. FSAI has no tape rule.

### Updating the coefficients

With `reuse_pattern=true`, `fsai_update!(M)` recomputes the factor coefficients
in their original growth order. A checked update can bind a new source matrix
with the same storage types and topology. The two factor arrays keep their
addresses, including when a prepared solve refers to them.

`M.update_status` contains four device counts in order. They report topology
mismatches, invalid scalar diagonals, failed local systems and regularized
rows. A topology mismatch always rejects the update. By default a bad
diagonal or failed row also rejects it, preserving both previous factors.
With `regularize_refit=true`, small pivots are raised to the floor and
unusable rows fall back to scaled diagonal or unit entries. Only disable
`validate_topology` when unchanged indices are guaranteed.

With `defer_pattern=true` and `reuse_pattern=true` the constructor reads only
the topology. The preconditioner acts as the identity until the first
successful update. That update selects supports on the backend, later calls
reuse them. The factors use `BSRBuffer` storage. `M.pattern_ready[1]` becomes
one after publication and `M.pattern_status[2:3]` report truncations and
unrepresentable factor rows. For ordinary preparation use `M.truncated_rows`.

To record a CUDA graph use `fsai_update!(M; check=false)` and inspect the
counts after replay. Order all uses of the same workspace on a stream.
The [diffusion example](../examples/fsai.jl) changes the coefficients
three times and compares the iteration counts with and without FSAI. A
lower iteration count need not imply a lower total time, since building,
updating and applying the factors all have a cost.
