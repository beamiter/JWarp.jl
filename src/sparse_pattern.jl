"""
    BSRPatternWorkspace(out::BSRBuffer)

Reserve row counts and a scan workspace for changing the pattern of
`out` in [`bsr_assign!`](@ref), [`bsr_axpy!`](@ref) and [`bsr_mm!`](@ref).
Reuse the workspace for other buffers with the same number of block rows
on the same device. After an operation `status` contains two Int64 entries,
the overflow flag (0 on success) and the number of blocks required.

The update preserves all old output arrays on overflow. A checked call
throws after reading the status. Pass `check=false` for CUDA graph capture
and inspect the status after replay. Recording on a tape requires a checked
update. A shared workspace retains only the status of the latest operation.
"""
struct BSRPatternWorkspace{I,S}
    offsets::I
    scan::S
    status::I
end

function BSRPatternWorkspace(out::BSRBuffer)
    _check_backend(get_backend(out), out)
    offsets = similar(out.offsets, Int64, out.nrow+1)
    return BSRPatternWorkspace(offsets, _ScanWorkspace(offsets),
        fill!(similar(offsets, 2), 0))
end
_buffers(w::BSRPatternWorkspace) = (w.offsets, _buffers(w.scan)..., w.status)
get_backend(w::BSRPatternWorkspace) = get_backend(w.offsets)

# Count and enumerate each row twice. This avoids staging an array
# proportional to the number of unmerged products in the sparse product.
@kernel function _publish_pattern!(offsets, columns, sizes, status, a, b, operation)
    i = @index(Global, Linear)
    @inbounds begin
        needed = sizes[end]-1
        ok = needed <= length(columns)
        if i == 1
            status[1] = Int64(!ok)
            status[2] = needed
        end
        if ok
            if i <= length(offsets)
                offsets[i] = Int32(sizes[i])
                i < length(offsets) && _enumerate_columns!(columns, Int(sizes[i]), a, b, i, operation)
            end
            if needed < i <= length(columns)
                columns[i] = Int32(0)
            end
        end
    end
end

@inline _pattern_ready(::Nothing) = true
@inline _pattern_ready(status) = @inbounds iszero(status[1])

_pattern_update!(out, ::Nothing, a, b, operation, check, tape) = nothing
function _pattern_update!(out::BSRBuffer, w::BSRPatternWorkspace, a, b, operation, check, tape)
    check || tape === nothing || throw(ArgumentError("recording a pattern update requires check=true"))
    _check_lengths(out.nrow+1, out.offsets, w.offsets)
    _check_lengths(bsr_capacity(out), out.columns)
    _check_lengths(2, w.status)
    _check_backend(get_backend(out), w)
    _check_two_outputs(out, w, a, b)
    fill!(w.offsets, Int64(1))
    launch!(_symbolic_rows!, w.offsets, nothing, a, b, operation; ndrange=out.nrow, tape=nothing)
    _scan_inclusive!(w.offsets, w.scan)
    launch!(_publish_pattern!, out.offsets, out.columns, w.offsets, w.status, a, b, operation;
        ndrange=max(out.nrow+1, bsr_capacity(out)), tape=nothing)
    if check
        overflow, needed = Array(w.status)
        iszero(overflow) || throw(DimensionMismatch("insufficient output capacity for $needed stored blocks"))
        return nothing
    end
    return w.status
end

bsr_axpy!(out::BSRBuffer, w::BSRPatternWorkspace, a::_BlockRows, b::_BlockRows; kwargs...) =
    _sparse_sum!(out, w, a, b; kwargs...)
bsr_mm!(out::BSRBuffer, w::BSRPatternWorkspace, a::_BlockRows, b::_BlockRows; kwargs...) =
    _sparse_product!(out, w, a, b; kwargs...)
