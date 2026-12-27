# Interpret both symmetric factorizations as lower triangular throughout.
# A GPU workgroup cooperates on one matrix, except for tiny tiles that
# fit in private storage. A CPU worker factors directly into the output.
@inline function _factor_order(a, ::Type{T}=eltype(a)) where {T}
    Base.require_one_based_indexing(a)
    T in (Float32, Float64) || throw(ArgumentError("tile factors require Float32 or Float64"))
    n = size(a, 1)
    ndims(a) in (2, 3) && n == size(a, 2) ||
        throw(DimensionMismatch("expected a square matrix or a batch of square matrices"))
    1 <= n <= 64 || throw(ArgumentError("tile order must be between 1 and 64"))
    return n
end

@inline function _factor_upper(fill_mode)
    fill_mode in (:lower, :upper) || throw(ArgumentError("fill_mode must be :lower or :upper"))
    return fill_mode == :upper
end

_pivot_shape(a) = ndims(a) == 2 ? (size(a, 1),) : (size(a, 1), size(a, 3))

function _check_pivots(p, a)
    Base.require_one_based_indexing(p)
    eltype(p) == Int32 || throw(ArgumentError("tile pivots require Int32"))
    size(p) == _pivot_shape(a) || throw(DimensionMismatch("incorrect pivot dimensions"))
end

function _factor_launch!(kernel::K, out, args::Vararg{Any,A}; n, count,
    width=n <= 8 ? 32 : 128) where {K,A}
    # Buckets limit the number of compiled kernels. The largest uses
    # 32 KiB for a Float64 matrix, leaving room for the pivot data.
    capacity = n <= 16 ? 16 : n <= 32 ? 32 : 64
    lanes = get_backend(out) isa CPU ? 1 : width
    return launch!(kernel, out, args..., Val(capacity), Val(lanes);
        ndrange=Base.Checked.checked_mul(count, lanes), workgroupsize=lanes, tape=nothing)
end

@inline _tile_get(a, i, j, b, upper) = @inbounds upper ? a[j, i, b] : a[i, j, b]
@inline function _tile_set!(a, i, j, b, upper, v)
    @inbounds if upper
        a[j, i, b] = v
    else
        a[i, j, b] = v
    end
end

# Decode pairs by advancing through whole blocks. Adjacent 2×2 blocks
# may refer to the same target, giving four identical negative entries.
# Invalid user-supplied pivots must never turn into array indices.
@inline function _tile_permutation!(perm, blocks, pivots, batch, n, kind)
    @inbounds for k in 1:n
        perm[k], blocks[k] = k, 1
    end
    pivots === nothing && return true
    offset = (batch-1)*n
    k = 1
    @inbounds while k <= n
        p = Int(pivots[offset+k])
        target = k
        if p < 0
            kind === Val(:ldlt) && k < n && pivots[offset+k+1] == p || return false
            blocks[k], blocks[k+1] = 2, 0
            p, target = -p, k+1
        end
        target <= p <= n || return false
        perm[target], perm[p] = perm[p], perm[target]
        k = target+1
    end
    return true
end

# In a 2×2 Bunch-Kaufman block [a b; b c], |a/b| < 1. Eliminate
# against b instead of forming a determinant or a possibly infinite inverse.
# Halve both differences if a subtraction overflows near floatmax.
@inline function _pivot_ratio(u, v, b, c, r)
    num, den = fma(-r, v, u), fma(-r, c, b)
    if !isfinite(num) || !isfinite(den)
        num = fma(-r, v/2, u/2)
        den = fma(-r, c/2, b/2)
    end
    return num/den
end

@inline function _solve_pivot_pair(a, b, c, u, v)
    y = _pivot_ratio(u, v, b, c, a/b)
    if abs(c) <= abs(b)
        x = _pivot_ratio(v, u, b, a, c/b)
    else
        # c/b may overflow even though both the solution and the Schur
        # complement are finite. Use the other equation for x in this case.
        num = fma(-c, y, v)
        x = isfinite(num) ? num/b : fma(-c, y/2, v/2)/(b/2)
    end
    return x, y
end

@inline function _tile_pivot(f, k, n, ::Val{:lu})
    p = k
    @inbounds best = abs(f[k, k])
    @inbounds for i in (k+1):n
        candidate = abs(f[i, k])
        if candidate > best
            p, best = i, candidate
        end
    end
    return p, 1
end

@inline function _tile_pivot(f, k, n, ::Val{:ldlt})
    # Bunch-Kaufman diagonal pivoting. Keep the first maximum in a tie.
    T = eltype(f)
    alpha = (one(T) + sqrt(T(17)))/8
    p, col = k, zero(T)
    @inbounds for i in (k+1):n
        v = abs(f[i, k])
        if v > col
            p, col = i, v
        end
    end
    @inbounds d = abs(f[k, k])
    (iszero(col) || (!iszero(d) && d >= alpha*col)) && return k, 1
    row = col
    @inbounds for j in (k+1):n
        j == p || (row = max(row, abs(f[max(j, p), min(j, p)])))
    end
    !iszero(d) && d >= alpha*col*(col/row) && return k, 1
    @inbounds return p, abs(f[p, p]) >= alpha*row ? 1 : 2
end

@inline function _select_tile_pivot!(f, state, pivots, batch, k, n, kind)
    @inbounds begin
        if k > 1 && state[2] == 2
            state[2] = 0 # second column of an already processed block
            return
        end
        if kind === Val(:cholesky)
            p, width = k, 1
            d = f[k, k]
            bad = !(isfinite(d) && d > 0)
            f[k, k] = bad ? eltype(f)(NaN) : sqrt(d)
        else
            p, width = _tile_pivot(f, k, n, kind)
            t = (batch-1)*n+k
            if width == 2
                pivots[t] = pivots[t+1] = -p
                bad = false
            else
                pivots[t] = p
                bad = iszero(kind === Val(:lu) ? f[p, k] : f[p, p])
            end
        end
        state[1], state[2] = p, width
        bad && iszero(state[3]) && (state[3] = k)
    end
end

@inline function _tile_swap!(f, k, p, j, kind)
    @inbounds if p != k
        if kind === Val(:lu) || j < k
            f[k, j], f[p, j] = f[p, j], f[k, j]
        elseif j == k
            f[k, k], f[p, p] = f[p, p], f[k, k]
        elseif j < p
            f[j, k], f[p, j] = f[p, j], f[j, k]
        elseif j > p
            f[j, k], f[j, p] = f[j, p], f[j, k]
        end
    end
end

@inline function _tile_multipliers!(f, i, k, width, kind)
    @inbounds begin
        # LDLᵀ uses the unused upper triangle to retain the original panel
        # for the Schur update, even when the pivot inverse would overflow.
        if kind === Val(:ldlt)
            f[k, i] = f[i, k]
            if width == 2
                f[k+1, i] = f[i, k+1]
                f[i, k], f[i, k+1] = _solve_pivot_pair(
                    f[k, k], f[k+1, k], f[k+1, k+1], f[k, i], f[k+1, i])
                return
            end
        end
        iszero(f[k, k]) || (f[i, k] /= f[k, k])
    end
end

@inline function _tile_schur!(f, i, j, k, width, kind)
    @inbounds if kind === Val(:lu) || i >= j
        rhs = kind === Val(:cholesky) ? f[j, k] : f[k, j]
        v = muladd(-f[i, k], rhs, f[i, j])
        if kind === Val(:ldlt) && width == 2
            v = muladd(-f[i, k+1], f[k+1, j], v)
        end
        f[i, j] = v
    end
end

# Factor directly in the output storage. Symmetric factorizations use
# the unused half as scratch, except when preserving that half in Cholesky.
@kernel function _cpu_factor_tiles!(out, pivots, info, a, kind, upper, keep)
    batch = @index(Global, Linear)
    n = size(a, 1)
    @inbounds begin
        tile = view(out, :, :, batch)
        if out !== a
            for j in 1:n
                lo = kind === Val(:lu) || upper ? 1 : j
                hi = upper ? j : n
                for i in lo:hi
                    tile[i, j] = a[i, j, batch]
                end
            end
        end
        code = kind !== Val(:lu) && upper ?
            _serial_factor!(transpose(tile), pivots, batch, n, kind) :
            _serial_factor!(tile, pivots, batch, n, kind)
        info === nothing || (info[batch] = code)
        if kind !== Val(:lu) && !keep
            for j in 1:n, i in 1:(j-1)
                _tile_set!(out, i, j, batch, upper, zero(eltype(out)))
            end
        end
    end
end

@kernel function _small_factor_tiles!(out, pivots, info, a, kind, upper, keep, ::Val{N}) where {N}
    batch = @index(Global, Linear)
    f = StaticArrays.MMatrix{N,N,eltype(a)}(undef)
    @inbounds begin
        for j in 1:N, i in 1:N
            if kind === Val(:lu) || i >= j
                f[i, j] = _tile_get(a, i, j, batch, upper)
            end
        end
        code = _serial_factor!(f, pivots, batch, N, kind)
        info === nothing || (info[batch] = code)
        for j in 1:N, i in 1:N
            if kind === Val(:lu) || i >= j
                _tile_set!(out, i, j, batch, upper, f[i, j])
            elseif !keep
                _tile_set!(out, i, j, batch, upper, zero(eltype(a)))
            end
        end
    end
end

# Pivoted LU and LDLᵀ. Use a fixed 2D layout of lanes, even as the
# trailing matrix shrinks, to avoid a dynamic division per entry.
@kernel function _factor_tiles!(out, pivots, info, a, kind, upper, ::Val{N}, ::Val{W}) where {N,W}
    batch = @index(Group, Linear)
    lane = @index(Local, Linear)
    n = @uniform size(a, 1)
    rows = @uniform (W == 32 ? 8 : 16)
    f = @localmem eltype(a) (N, N)
    state = @localmem Int32 3
    @inbounds begin
        lane == 1 && (state[3] = 0)
        row, col = rem(lane-1, rows)+1, div(lane-1, rows)+1
        for j in col:(W÷rows):n, i in row:rows:n
            if kind === Val(:lu) || i >= j
                f[i, j] = _tile_get(a, i, j, batch, upper)
            end
        end
    end
    @synchronize
    for k in 1:n
        @inbounds if lane == 1
            _select_tile_pivot!(f, state, pivots, batch, k, n, kind)
            if state[2] != 0
                # Finish the pivot block before exposing its entries.
                q, p = k+state[2]-1, Int(state[1])
                _tile_swap!(f, q, p, k, kind)
                state[2] == 2 && _tile_swap!(f, q, p, q, kind)
            end
        end
        @synchronize
        @inbounds if state[2] != 0
            q, p = k+state[2]-1, Int(state[1])
            for i in lane:W:n
                # Only this lane swaps entries used by multiplier row i.
                (i < k || i > q) && _tile_swap!(f, q, p, i, kind)
                i > q && _tile_multipliers!(f, i, k, state[2], kind)
            end
        end
        @synchronize
        @inbounds if state[2] != 0
            start = k+state[2]
            row, col = rem(lane-1, rows), div(lane-1, rows)
            for j in (start+col):(W÷rows):n, i in (start+row):rows:n
                _tile_schur!(f, i, j, k, state[2], kind)
            end
        end
        @synchronize
    end
    @inbounds begin
        lane == 1 && (info[batch] = state[3])
        row, col = rem(lane-1, rows)+1, div(lane-1, rows)+1
        for j in col:(W÷rows):n, i in row:rows:n
            v = kind === Val(:lu) || i >= j ? f[i, j] : zero(eltype(a))
            _tile_set!(out, i, j, batch, upper, v)
        end
    end
end

# Left-looking Cholesky needs one lane per row. Each step reads only
# complete columns, so there are no inter-row reads until the first barrier.
@kernel function _cholesky_tiles!(out, info, a, upper, keep, ::Val{N}, ::Val) where {N}
    batch = @index(Group, Linear)
    lane = @index(Local, Linear)
    n = @uniform size(a, 1)
    f = @localmem eltype(a) (N, N)
    status = @localmem Int32 1
    @inbounds begin
        lane == 1 && (status[1] = 0)
        if lane <= n
            for j in 1:lane
                f[lane, j] = _tile_get(a, lane, j, batch, upper)
            end
        end
    end
    for k in 1:n
        @inbounds if k <= lane <= n
            d = f[lane, k]
            for j in 1:(k-1)
                d = muladd(-f[lane, j], f[k, j], d)
            end
            if lane == k
                bad = !(isfinite(d) && d > 0)
                bad && iszero(status[1]) && (status[1] = k)
                f[k, k] = bad ? eltype(a)(NaN) : sqrt(d)
            else
                f[lane, k] = d
            end
        end
        @synchronize
        @inbounds if k < lane <= n
            f[lane, k] /= f[k, k]
        end
        @synchronize
    end
    @inbounds begin
        if lane == 1 && info !== nothing
            info[batch] = status[1]
        end
        if lane <= n
            for j in 1:n
                if lane >= j
                    _tile_set!(out, lane, j, batch, upper, f[lane, j])
                elseif !keep
                    _tile_set!(out, lane, j, batch, upper, zero(eltype(a)))
                end
            end
        end
    end
end

function _launch_factors!(out, pivots, info, a, kind, upper, keep)
    n, count = size(a, 1), size(a, 3)
    if get_backend(out) isa CPU
        launch!(_cpu_factor_tiles!, out, pivots, info, a, kind, upper, keep;
            ndrange=count, workgroupsize=1, tape=nothing)
    elseif n <= 4
        launch!(_small_factor_tiles!, out, pivots, info, a, kind, upper, keep, Val(n);
            ndrange=count, tape=nothing)
    elseif kind === Val(:cholesky)
        _factor_launch!(_cholesky_tiles!, out, info, a, upper, keep;
            n, count, width=n <= 32 ? 32 : 64)
    else
        _factor_launch!(_factor_tiles!, out, pivots, info, a, kind, upper;
            n, count, width=n <= 16 ? 32 : 128)
    end
end

function _tile_factor!(out, pivots, info, a, kind; fill_mode=:lower, zero_opposite::Bool=true,
    sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    _factor_order(a)
    upper = _factor_upper(fill_mode)
    kind === Val(:lu) && upper && throw(ArgumentError("LU uses both input triangles"))
    zero_opposite || (kind === Val(:cholesky) && out === a) ||
        throw(ArgumentError("preserving the opposite triangle requires in-place Cholesky"))
    Base.require_one_based_indexing(out)
    size(out) == size(a) || throw(DimensionMismatch("factor and input shapes differ"))
    eltype(out) == eltype(a) || throw(ArgumentError("factor and input precisions differ"))
    _check_writable(out)
    if pivots !== nothing
        _check_pivots(pivots, a)
        _check_writable(pivots)
    end
    if info !== nothing
        info isa AbstractVector{Int32} || throw(ArgumentError("tile status requires an Int32 vector"))
        _check_lengths(size(a, 3), info)
        _check_writable(info)
    end
    backend = get_backend(out)
    _check_backend(backend, out, a, pivots, info)
    return _with_stream(backend, stream) do
        out === a || _check_noalias(out, a)
        _check_two_outputs(pivots, info, out, a)
        args = out === a ? (out, pivots, info) : (out, a, pivots, info)
        tape === nothing || _validate_tape_args(tape, args)
        _launch_factors!(out, pivots, info, a, kind, upper, !zero_opposite)
        if tape !== nothing
            entry = _RecordedFactor(out, a, copy(out), pivots === nothing ? nothing : copy(pivots),
                kind, upper, !zero_opposite)
            _commit!(tape, entry, args)
        end
        sync && synchronize(backend)
        return out
    end
end

"""
    tile_lu(a; sync=false, stream=nothing, tape=...) -> (lu, pivots, info)

Factor one square matrix or a batch of shape (n,n,batch) with partial pivoting.
Use Float32 or Float64 and 1 ≤ n ≤ 64. Apply the one-based row swaps in
order to get P*a = L*U. The strict lower part of lu stores the unit lower
factor without its diagonal. The remaining entries store U. Each Int32
status is zero on success or the first exactly zero pivot index.
"""
function tile_lu(a::AbstractArray; kwargs...)
    _factor_order(a)
    return tile_lu!(similar(a), similar(a, Int32, _pivot_shape(a)), similar(a, Int32, size(a, 3)),
        a; kwargs...)
end

"""
    tile_lu!(lu, pivots, info, a=lu; kwargs...)

Write the result of [`tile_lu`](@ref) into lu, pivots and info. Omit a to factor lu in place.
"""
function tile_lu!(lu::AbstractArray, pivots::AbstractArray, info::AbstractVector,
    a::AbstractArray=lu; kwargs...)
    _tile_factor!(lu, pivots, info, a, Val(:lu); kwargs...)
    return (; lu, pivots, info)
end

"""
    tile_ldlt(a; fill_mode=:lower, sync=false, stream=nothing, tape=...) -> (ld, pivots, info)

Factor the symmetric matrix defined by one triangle using Bunch-Kaufman
pivoting. Shapes and status follow [`tile_lu`](@ref). For a positive pivot
swap rows and columns k and pivots[k]. A pair of equal negative pivots
marks a 2×2 block. Swap k+1 with -pivots[k] and advance by two. The result
satisfies P*a*P' = L*D*L'. ld holds the lower triangle of D and all
remaining strict lower entries of unit L. Use :upper for transposed storage.
"""
function tile_ldlt(a::AbstractArray; kwargs...)
    _factor_order(a)
    return tile_ldlt!(similar(a), similar(a, Int32, _pivot_shape(a)), similar(a, Int32, size(a, 3)),
        a; kwargs...)
end

"""
    tile_ldlt!(ld, pivots, info, a=ld; kwargs...)

Write the result of [`tile_ldlt`](@ref) into ld, pivots and info. Omit a to factor ld in place.
"""
function tile_ldlt!(ld::AbstractArray, pivots::AbstractArray, info::AbstractVector,
    a::AbstractArray=ld; kwargs...)
    _tile_factor!(ld, pivots, info, a, Val(:ldlt); kwargs...)
    return (; ld, pivots, info)
end

"""
    tile_cholesky(a; fill_mode=:lower, info=nothing, sync=false, stream=nothing, tape=...)

Return the Cholesky factor of a positive definite tile or batch, reading
only the selected triangle. The opposite triangle is zero. For :lower,
a = L*L'. For :upper, a = U'*U. Shapes follow [`tile_lu`](@ref). Supply an
Int32 status vector to receive zero on success or the first nonpositive
or nonfinite pivot index for each matrix. Failed pivots yield NaN.
"""
function tile_cholesky(a::AbstractArray; kwargs...)
    _factor_order(a)
    return tile_cholesky!(similar(a), a; kwargs...)
end

"""
    tile_cholesky!(out, a=out; zero_opposite=true, kwargs...)

Write [`tile_cholesky`](@ref) to out. With one argument, overwrite the
input in place and optionally preserve the other triangle.
"""
function tile_cholesky!(out::AbstractArray, a::AbstractArray=out; info=nothing, kwargs...)
    return _tile_factor!(out, nothing, info, a, Val(:cholesky); kwargs...)
end
