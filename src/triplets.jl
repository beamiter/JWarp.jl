"""
    BSRAssemblyPlan(nrow, ncol, rows, cols; index_base=1)

Group duplicate triplet coordinates in input order. Reuse this pattern with
`bsr_from_triplets(plan, values)` and `bsr_assemble!(matrix, plan, values)`
when only the values change. The plan follows the backend of rows. A device
build reads back one scalar to validate indices and size the output.
The pattern, permutation and grouping arrays must remain unchanged.
"""
struct BSRAssemblyPlan{I<:AbstractVector{Int32},G<:AbstractVector{UnitRange{Int32}}}
    nrow::Int
    ncol::Int
    offsets::I
    columns::I
    permutation::I
    groups::G
end
Adapt.@adapt_structure BSRAssemblyPlan
_buffers(p::BSRAssemblyPlan) = (p.offsets, p.columns, p.permutation, p.groups)
get_backend(p::BSRAssemblyPlan) = get_backend(p.offsets)
Base.size(p::BSRAssemblyPlan) = (p.nrow, p.ncol)
bsr_nnz(p::BSRAssemblyPlan) = length(p.columns)

function _host_triplet_plan(m, n, rows, cols, prototype, base)
    all(i -> base <= i < m+base, rows) || throw(ArgumentError("row index out of bounds"))
    all(j -> base <= j < n+base, cols) || throw(ArgumentError("column index out of bounds"))
    order = sortperm(eachindex(rows); by=i -> (rows[i], cols[i], i))
    offsets, columns, groups = zeros(Int32, m+1), Int32[], UnitRange{Int32}[]
    offsets[1] = 1
    k = 1
    while k <= length(order)
        i, start = order[k], k
        k += 1
        while k <= length(order) && rows[order[k]] == rows[i] && cols[order[k]] == cols[i]
            k += 1
        end
        offsets[Int(rows[i])-base+2] += 1
        push!(columns, Int32(Int(cols[i])-base+1))
        push!(groups, Int32(start):Int32(k-1))
    end
    cumsum!(offsets, offsets)
    return BSRAssemblyPlan(m, n, _copy_like(prototype, offsets), _copy_like(prototype, columns),
        _copy_like(prototype, Int32.(order)), _copy_like(prototype, groups))
end

# Encode valid one-based coordinates into a 64-bit lexicographic sort key.
# Invalid coordinates sort last and never reach a memory access.
@kernel function _triplet_keys!(keys, rows, cols, m, n, base)
    i = @index(Global, Linear)
    @inbounds begin
        r, c = rows[i], cols[i]
        if base <= r < base+m && base <= c < base+n
            keys[i] = UInt64(Int(r)-base+1) << 32 | UInt64(Int(c)-base+1)
        else
            keys[i] = typemax(UInt64)
        end
    end
end

@kernel function _triplet_flags!(flags, keys, order)
    i = @index(Global, Linear)
    @inbounds flags[i] = Int32(i == 1 || keys[order[i]] != keys[order[i-1]])
end

@kernel function _triplet_starts!(starts, ids, order, keys, count)
    i = @index(Global, Linear)
    @inbounds begin
        if i == 1 || ids[i] != ids[i-1]
            starts[ids[i]] = i
        end
        if i == length(ids)
            starts[ids[i]+1] = i+1
            count[1] = keys[order[i]] == typemax(UInt64) ? Int32(-1) : ids[i]
        end
    end
end

@kernel function _triplet_groups!(groups, rows, cols, keys, order, starts)
    k = @index(Global, Linear)
    @inbounds begin
        lo = starts[k]
        key = keys[order[lo]]
        groups[k] = lo:(starts[k+1]-Int32(1))
        rows[k] = _key_high(key)
        cols[k] = _key_low(key)
    end
end

@kernel function _row_offsets!(offsets, sorted_rows)
    i = @index(Global, Linear)
    @inbounds offsets[i] = lower_bound(sorted_rows, i)
end

function _device_triplet_plan(m, n, rows, cols, prototype, base)
    count = length(rows)
    keys = similar(prototype, UInt64, count)
    ids = similar(prototype, Int32, count)
    starts = similar(ids, count+1)
    status = similar(ids, 1)
    launch!(_triplet_keys!, keys, rows, cols, m, n, base; tape=nothing)
    # Stable sort keeps floating point summation in original input order.
    order = Int32.(sortperm(keys))
    launch!(_triplet_flags!, ids, keys, order; tape=nothing)
    array_scan!(ids, ids; tape=nothing)
    launch!(_triplet_starts!, starts, ids, order, keys, status; ndrange=count, tape=nothing)
    nnz = Int(only(Array(status)))
    nnz >= 0 || throw(ArgumentError("triplet row or column out of bounds"))
    groups = similar(prototype, UnitRange{Int32}, nnz)
    unique_rows, columns = similar(ids, nnz), similar(ids, nnz)
    offsets = similar(ids, m+1)
    launch!(_triplet_groups!, groups, unique_rows, columns, keys, order, starts; tape=nothing)
    launch!(_row_offsets!, offsets, unique_rows; tape=nothing)
    return BSRAssemblyPlan(m, n, offsets, columns, order, groups)
end

function _triplet_plan(nrow, ncol, rows, cols, prototype, index_base)
    _check_lengths(length(rows), rows, cols)
    foreach(_check_device, (rows, cols, prototype))
    0 <= nrow < typemax(Int32) && 0 <= ncol < typemax(Int32) ||
        throw(ArgumentError("block dimensions must be nonnegative and fit Int32 storage"))
    index_base in (0, 1) || throw(ArgumentError("index_base must be 0 or 1"))
    length(rows) < typemax(Int32) || throw(ArgumentError("too many entries for Int32 offsets"))
    m, n, base = Int(nrow), Int(ncol), Int(index_base)
    backend = _index_backend(prototype)
    if backend isa CPU || isempty(rows) || (_index_backend(rows) isa CPU && _index_backend(cols) isa CPU)
        return _host_triplet_plan(m, n, _host_vector(rows), _host_vector(cols), prototype, base)
    end
    row = _index_backend(rows) isa CPU ? _copy_like(prototype, _host_vector(rows)) : rows
    col = _index_backend(cols) isa CPU ? _copy_like(prototype, _host_vector(cols)) : cols
    _check_backend(backend, row, col)
    return _device_triplet_plan(m, n, row, col, prototype, base)
end

function BSRAssemblyPlan(nrow::Integer, ncol::Integer, rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer}; index_base::Integer=1)
    return _triplet_plan(nrow, ncol, rows, cols, rows, index_base)
end

@inline _orient_block(b, ::Val{false}) = b
@inline _orient_block(b, ::Val{true}) = transpose(b)

@kernel function _triplet_sum!(dest, source, order, groups, orient)
    k = @index(Global, Linear)
    @inbounds begin
        range = groups[k]
        # A recorded capacity buffer may have an inactive tail.
        value = isempty(range) ? zero(eltype(dest)) : source[order[first(range)]]
        for i in (first(range)+1):last(range)
            value += source[order[i]]
        end
        dest[k] = _orient_block(value, orient)
    end
end

@kernel function _triplet_reverse!(dest, source, order, groups, orient)
    k = @index(Global, Linear)
    @inbounds begin
        value = _orient_block(dest[k], orient)
        for i in groups[k]
            source[order[i]] += value
        end
        dest[k] = zero(eltype(dest))
    end
end

struct _RecordedTriplets{D,S,P,O} <: _TapeEntry
    dest::D
    source::S
    plan::P
    orient::O
end
_saved_bytes(e::_RecordedTriplets) = sizeof(e.plan.permutation) + sizeof(e.plan.groups)
function _replay_triplets!(kernel, entry, buffers)
    launch!(kernel, buffers[entry.dest], buffers[entry.source], entry.plan.permutation,
        entry.plan.groups, entry.orient; tape=nothing)
    return nothing
end
_forward_launch!(e::_RecordedTriplets, tangents) = _replay_triplets!(_triplet_sum!, e, tangents)
_reverse_launch!(e::_RecordedTriplets, adjoints) = _replay_triplets!(_triplet_reverse!, e, adjoints)

function _check_block_type(::Type{B}) where {B}
    isconcretetype(B) && B <: Union{Float32,Float64,StaticArrays.SMatrix} &&
    _scalar_type(B) <: Union{Float32,Float64} ||
        throw(ArgumentError("values must be Float32, Float64 or static matrices of those types"))
    _mv_types(B)
end

function _assemble_triplets!(a, plan, values, orient, sync, stream, tape)
    _check_block_type(eltype(values))
    _check_lengths(length(plan.permutation), values)
    _check_lengths(length(plan.groups), a.values)
    a.offsets === plan.offsets && a.columns === plan.columns && size(a) == size(plan) ||
        throw(ArgumentError("use a matrix returned by bsr_from_triplets for this plan"))
    _check_backend(get_backend(a), plan, values)
    _check_writable(a.values)
    return _with_stream(get_backend(a), stream) do
        _check_noalias(a.values, plan, values)
        args = (a.values, values)
        tape === nothing || _validate_tape_args(tape, args)
        launch!(_triplet_sum!, a.values, values, plan.permutation, plan.groups, orient;
            sync, tape=nothing)
        if tape !== nothing
            _commit!(tape, _RecordedTriplets(a.values, values, plan, orient), args)
        end
        return a
    end
end

"""Update a matrix created with this plan from values in the original triplet order."""
function bsr_assemble!(a::BSRMatrix{B}, plan::BSRAssemblyPlan, values::AbstractVector{B};
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {B}
    return _assemble_triplets!(a, plan, values, Val(false), sync, stream, tape)
end

function _plan_matrix(plan, ::Type{B}) where {B}
    return BSRMatrix(plan.nrow, plan.ncol, plan.offsets, plan.columns,
        similar(plan.columns, B, bsr_nnz(plan)))
end

"""
    bsr_from_triplets(nrow, ncol, rows, cols, values; index_base=1, drop_zeros=false)
    bsr_from_triplets(plan, values; sync=false, stream=nothing, tape=...)

Assemble scalar CSR or fixed-size blocks, adding duplicates in input order.
The result follows values. Host indices can be supplied for device values.
With device indices the sort, scan and numeric sum run on the device.
Block dimensions can be 1, 2, 3, 4 or 6. The tape differentiates triplet
values at fixed coordinates. With drop_zeros, removed groups have zero
derivatives. Use a reusable plan to avoid rebuilding a fixed pattern.
"""
function bsr_from_triplets(
    plan::BSRAssemblyPlan,
    values::AbstractVector{B};
    stream=nothing,
    kwargs...,
) where {B}
    _check_block_type(B)
    return _with_stream(get_backend(values), stream) do
        bsr_assemble!(_plan_matrix(plan, B), plan, values; kwargs...)
    end
end

function bsr_from_triplets(nrow::Integer, ncol::Integer, rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer}, values::AbstractVector{B};
    index_base::Integer=1, drop_zeros::Bool=false, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {B}
    _check_lengths(length(values), rows, cols, values)
    _check_block_type(B)
    return _with_stream(get_backend(values), stream) do
        plan = _triplet_plan(nrow, ncol, rows, cols, values, index_base)
        if drop_zeros && !isempty(values)
            plan = _nonzero_plan(plan, bsr_from_triplets(plan, values; tape=nothing).values)
        end
        bsr_from_triplets(plan, values; sync, tape)
    end
end

@kernel function _compact_offsets!(dest, src, ids)
    i = @index(Global, Linear)
    @inbounds dest[i] = src[i] == 1 ? 1 : ids[src[i]-1]+1
end

@kernel function _compact_groups!(columns, groups, plan, ids)
    k = @index(Global, Linear)
    @inbounds if ids[k] != (k == 1 ? 0 : ids[k-1])
        columns[ids[k]] = plan.columns[k]
        groups[ids[k]] = plan.groups[k]
    end
end

function _nonzero_plan(plan, values)
    ids = Int32.((!iszero).(values))
    array_scan!(ids, ids; tape=nothing)
    nnz = Int(_last_scalar(ids))
    nnz == length(ids) && return plan
    offsets = similar(plan.offsets)
    columns, groups = similar(plan.columns, nnz), similar(plan.groups, nnz)
    launch!(_compact_offsets!, offsets, plan.offsets, ids; tape=nothing)
    launch!(_compact_groups!, columns, groups, plan, ids; ndrange=length(ids), tape=nothing)
    return BSRAssemblyPlan(plan.nrow, plan.ncol, offsets, columns, plan.permutation, groups)
end

@kernel function _bsr_row_ids!(rows, a)
    k = @index(Global, Linear)
    @inbounds rows[k] = bsr_row_index(a, k)
end

"""Transpose the sparsity pattern and each stored block on the matrix backend."""
function bsr_transposed(a::BSRMatrix{B}; sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {B}
    _check_backend(get_backend(a), a)
    return _with_stream(get_backend(a), stream) do
        rows = similar(a.columns)
        launch!(_bsr_row_ids!, rows, a; tape=nothing)
        plan = BSRAssemblyPlan(a.ncol, a.nrow, a.columns, rows)
        out = _plan_matrix(plan, typeof(transpose(zero(B))))
        _assemble_triplets!(out, plan, a.values, Val(true), sync, nothing, tape)
    end
end
