"""
    FSAI(A; max_row_size=8, max_step_size=1, kap_tolerance=1e-3,
         pivot_floor=nothing, factor_dtype=nothing, reuse_pattern=false,
         regularize_refit=false, validate_topology=true, defer_pattern=false, stream=nothing)

Build a factorized sparse approximate inverse for a real symmetric positive
definite BSR matrix with both triangles stored. Each scalar row of the lower
triangular factor `G` is selected independently on the matrix backend. The
preconditioner applies `transpose(G)*G`. Use it as `M` in `cg!`, `cr!` or
`KrylovSolve`. The matrix must have square blocks and canonical, sorted rows.

`max_row_size` bounds the scalar support including the diagonal. Each step
adds at most `max_step_size` columns. Both bounds are in 1:64. Growth stops
when the relative local improvement is at most `kap_tolerance` (zero disables
this test), the frontier is empty, or a pivot fails. `truncated_rows` counts
rows stopped by the pivot safeguard. `factor_dtype=Float32` compresses a
Float64 factor. Both products still accumulate in the source precision.

Preparation synchronizes. With `reuse_pattern=true`, use [`fsai_update!`](@ref)
to refit after changing coefficients. Keep `G` and `GT` read-only. Uses of
the same object's scratch storage must be ordered. There is no tape rule.

With `defer_pattern=true` preparation reads only the topology and binds
an identity preconditioner. The first successful update selects the supports.
Later updates refit them. This requires `reuse_pattern=true`. The factors
are [`BSRBuffer`](@ref)s and `truncated_rows` is `nothing`. Read
`pattern_ready[1]` and `pattern_status[2:3]` on the device for readiness,
the number of truncated rows and the number of unrepresentable factor rows.
"""
mutable struct FSAI{A,G,V,P,U,R}
    source::A
    G::G
    GT::G
    truncated_rows::Union{Nothing,Int}
    scratch::V
    plan::P
    update_status::U
    pattern_ready::R
    pattern_status::R
end

get_backend(m::FSAI) = get_backend(m.G)
Base.size(m::FSAI) = size(m.source)
Base.size(m::FSAI, i::Integer) = size(m.source, i)
_buffers(m::FSAI) = (_buffers(m.source)..., _buffers(m.G)..., _buffers(m.GT)..., m.scratch)
function Base.show(io::IO, m::FSAI)
    print(io, "FSAI(", m.G.nrow, " scalar rows, ", bsr_nnz(m.G), " entries in G, ",
        eltype(m.G), ", reuse_pattern=", m.plan !== nothing, ")")
end

function _fsai_storage(a)
    Base.require_one_based_indexing(a.offsets, a.columns, a.values)
    length(a.offsets) == a.nrow+1 && length(a.columns) == length(a.values) ||
        throw(ArgumentError("invalid BSR storage sizes"))
    _check_backend(get_backend(a), a)
    return nothing
end

function FSAI(a::BSRMatrix{B}; max_row_size::Integer=8, max_step_size::Integer=1,
    kap_tolerance::Real=1e-3, pivot_floor::Union{Nothing,Real}=nothing, factor_dtype=nothing,
    reuse_pattern::Bool=false, regularize_refit::Bool=false, validate_topology::Bool=true,
    defer_pattern::Bool=false, stream=nothing) where {B}
    _current_tape() === nothing || throw(ArgumentError("FSAI cannot be recorded on a tape"))
    _check_block_type(B)
    rows, cols = _block_shape(B)
    0 <= a.nrow == a.ncol && rows == cols ||
        throw(DimensionMismatch("FSAI requires a square matrix with square blocks"))
    _fsai_storage(a)
    defer_pattern && !reuse_pattern &&
        throw(ArgumentError("defer_pattern requires reuse_pattern=true"))
    for k in (max_row_size, max_step_size)
        !(k isa Bool) && 1 <= k <= 64 ||
            throw(ArgumentError("max_row_size and max_step_size must be integers in 1:64"))
    end
    T = _scalar_type(B)
    F = something(factor_dtype, T)
    F === T || (T === Float64 && F === Float32) ||
        throw(ArgumentError("only Float64 factors can be compressed to Float32"))
    kap = T(kap_tolerance)
    floor = T(something(pivot_floor, T === Float32 ? 1e-6 : 1e-12))
    0 <= kap_tolerance < 1 && kap < 1 || throw(ArgumentError("kap_tolerance must be in [0,1)"))
    0 < floor < 1 || throw(ArgumentError("pivot_floor must be in (0,1)"))
    opts = (; floor, kap, regularize=regularize_refit)
    n = Base.checked_mul(a.nrow, rows)
    width = max(1, min(n, Int(max_row_size)))
    step = min(width, Int(max_step_size))
    n <= (typemax(Int32)-1) ÷ width || throw(ArgumentError("factor capacity must fit Int32"))
    backend = get_backend(a)
    return _with_stream(backend, stream) do
        status = fill!(similar(a.columns, Int32, 4), Int32(0))
        launch!(_fsai_validate!, status, a; ndrange=max(1, a.nrow), tape=nothing)
        d = similar(a.values, T, n)
        w = _fsai_workspace(a.values, T, n, width, step)
        lanes = size(w.support, 1)
        columns = similar(a.columns, Int32, n, width)
        values = similar(a.values, F, n, width)
        offsets = fill!(similar(a.columns, Int32, n+1), Int32(1))
        if defer_pattern
            all(iszero, Array(status)) || throw(ArgumentError("FSAI requires canonical, sorted BSR rows"))
            return _fsai_deferred(a, status, d, w, opts, columns, values, offsets, validate_topology)
        end
        launch!(_fsai_scale!, d, a, status; tape=nothing)
        for start in 0:lanes:(n-1)
            launch!(_fsai_select!, columns, values, offsets, status, a, d, w, opts, start, nothing;
                ndrange=min(lanes, n-start), tape=nothing)
        end
        bad, invalid, failed, truncated = Array(status)
        iszero(bad) || throw(ArgumentError("FSAI requires canonical, sorted BSR rows"))
        iszero(invalid) || throw(ArgumentError("FSAI requires finite positive scalar diagonals"))
        iszero(failed) || throw(ArgumentError("invalid factor at the selected storage precision"))
        array_scan!(offsets, offsets; tape=nothing)
        nnz = Int(_last_scalar(offsets))-1
        g = BSRMatrix(n, n, offsets, similar(a.columns, Int32, nnz), similar(a.values, F, nnz))
        order = reuse_pattern ? similar(g.columns) : nothing
        launch!(_fsai_pack!; dim=n, inputs=(g, order, columns, values, nothing), tape=nothing)
        gt = bsr_transposed(g; tape=nothing)
        plan = reuse_pattern ?
            _fsai_refit_plan(a, g, gt, order, w, d, opts, validate_topology) : nothing
        update = reuse_pattern ? fill!(status, Int32(0)) : nothing
        scratch = similar(d)
        synchronize(backend)
        return FSAI(a, g, gt, Int(truncated), scratch, plan, update, nothing, nothing)
    end
end

"""
    fsai_update!(M, A=M.source; check=true, stream=nothing)

Refit a reusable FSAI on the original supports. By default invalid numerical
data or a mismatched sparsity pattern leaves both factors unchanged. With
`regularize_refit=true`, small pivots are raised to the floor and failed rows
fall back to a scaled diagonal. `validate_topology=false` requires the caller
to guarantee identical row offsets and columns.

Use `check=false` to enqueue an update of the current source without a host
read, including during CUDA graph capture. Inspect `M.update_status` after
execution. The four counts are topology mismatches, invalid scalar diagonals,
failed rows and regularized rows. With checking enabled an unsuccessful
update raises an error and a successful update binds the supplied matrix.
"""
function fsai_update!(m::FSAI, a::BSRMatrix=m.source; check::Bool=true, stream=nothing)
    _current_tape() === nothing || throw(ArgumentError("FSAI cannot be recorded on a tape"))
    plan = m.plan
    plan === nothing && throw(ArgumentError("prepare FSAI with reuse_pattern=true"))
    size(a) == size(m.source) && bsr_nnz(a) == plan.nnz ||
        throw(DimensionMismatch("FSAI matrix dimensions and storage sizes must stay fixed"))
    typeof(a) === typeof(m.source) || throw(ArgumentError("source storage types must match"))
    check || a === m.source || throw(ArgumentError("changing the bound matrix requires check=true"))
    _fsai_storage(a)
    backend = get_backend(m)
    _check_backend(backend, m, a)
    return _with_stream(backend, stream) do
        status, opts = m.update_status, plan.opts
        # Rebinding may share the old source's topology. Publishing or
        # applying the new factor must never overwrite that source.
        a === m.source || _check_noalias(a, m.G, m.GT, m.scratch, status, plan)
        fill!(status, 0)
        if plan.original !== nothing
            launch!(_fsai_compare!, status, a, plan.original;
                ndrange=max(length(a.offsets), length(a.columns)), tape=nothing)
        end
        launch!(_fsai_scale!, plan.d, a, status; tape=nothing)
        n = length(plan.d)
        lanes = size(plan.w.support, 1)
        for start in 0:lanes:(n-1)
            launch!(_fsai_refit!, plan.next, m.G, plan.order, a, plan.d, plan.w,
                opts, status, start, m.pattern_ready; ndrange=min(lanes, n-start), tape=nothing)
        end
        launch!(_fsai_publish!, m.G.values, m.GT.values, plan.next, plan.mapping,
            status, opts.regularize, m.G.offsets, m.pattern_ready; tape=nothing)
        if plan.deferred !== nothing
            _fsai_try_select!(m, a, plan.deferred)
        end
        if check
            counts = Array(status)
            iszero(counts[1]) || throw(ArgumentError("FSAI source sparsity changed"))
            _fsai_can_publish(counts, opts.regularize) ||
                throw(ArgumentError("FSAI requires finite positive diagonals and SPD local systems"))
            m.source = a
        end
        return m
    end
end
