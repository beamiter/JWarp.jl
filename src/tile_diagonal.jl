# When the destination is the input, launch only the diagonal entries.
# Otherwise copy the matrix and shift its diagonal in a single pass.
@kernel function _tile_diag_add!(out, a, d, inplace)
    t = @index(Global, Linear)
    n = size(a, 1)
    q, i = divrem(t-1, n)
    b, j = inplace ? (q, i) : divrem(q, n)
    @inbounds begin
        x = a[i+1, j+1, b+1]
        if i == j
            x += d[ndims(d) == 1 ? i+1 : b*n+i+1]
        end
        out[i+1, j+1, b+1] = x
    end
end

struct _RecordedDiagAdd{O,A,D} <: _TapeEntry
    out::O
    a::A
    d::D
end
_saved_bytes(::_RecordedDiagAdd) = 0

"""
    tile_diag_add(a, d; sync=false, stream=nothing, tape=...)

Return a copy of a with d added to its diagonal. For a square (n,n)
matrix, use a length-n vector. For an (n,n,batch) array use an (n,batch)
array or one shared vector. All operands must share precision and backend.
The Tape rule needs no saved values and sums gradients of a shared vector
in batch order.
"""
tile_diag_add(a::AbstractArray, d::AbstractArray; kwargs...) =
    tile_diag_add!(similar(a), a, d; kwargs...)

"""
    tile_diag_add!(out, a, d; kwargs...)
    tile_diag_add!(a, d; kwargs...)

Write [`tile_diag_add`](@ref) to out. Using a itself as the output
updates only its diagonal. Other output overlaps are rejected.
"""
function tile_diag_add!(out::AbstractArray, a::AbstractArray, d::AbstractArray;
    sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    Base.require_one_based_indexing(out, a, d)
    n, count = size(a, 1), size(a, 3)
    ndims(a) in (2, 3) && n == size(a, 2) ||
        throw(DimensionMismatch("expected a square matrix or a batch of square matrices"))
    size(out) == size(a) || throw(DimensionMismatch("output and input shapes differ"))
    size(d) == (n,) || (ndims(a) == 3 && size(d) == (n, count)) ||
        throw(DimensionMismatch("incorrect diagonal dimensions"))
    T = eltype(a)
    T == eltype(d) == eltype(out) || throw(ArgumentError("tile diagonal types differ"))
    isbitstype(T) && Base.promote_op(+, T, T) === T ||
        throw(ArgumentError("tile diagonal elements must be bits types closed under addition"))
    _check_writable(out)
    backend = get_backend(out)
    _check_backend(backend, out, a, d)
    return _with_stream(backend, stream) do
        inplace = out === a
        _check_noalias(out, d)
        inplace || _check_noalias(out, a)
        args = inplace ? (a, d) : (out, a, d)
        if tape !== nothing
            _is_active(T) ||
                throw(ArgumentError("recorded diagonal additions require differentiable elements"))
            _validate_tape_args(tape, args)
        end
        launch!(_tile_diag_add!, out, a, d, inplace;
            ndrange=inplace ? n*count : length(out), sync, tape=nothing)
        tape === nothing || _commit!(tape, _RecordedDiagAdd(out, a, d), args)
        return out
    end
end

tile_diag_add!(a::AbstractArray, d::AbstractArray; kwargs...) = tile_diag_add!(a, a, d; kwargs...)

@kernel function _tile_diag_grad!(dd, dy)
    t = @index(Global, Linear)
    b, i = divrem(t-1, size(dy, 1))
    @inbounds begin
        acc = dd[t]
        for j in (b+1):(ndims(dd) == 1 ? size(dy, 3) : b+1)
            acc += dy[i+1, i+1, j]
        end
        dd[t] = acc
    end
end

function _reverse_launch!(e::_RecordedDiagAdd, adjoints)
    dy = adjoints[e.out]
    launch!(_tile_diag_grad!, adjoints[e.d], dy; tape=nothing)
    if e.out !== e.a
        adjoints[e.a] .+= dy
        fill!(dy, zero(eltype(dy)))
    end
    return nothing
end

function _forward_launch!(e::_RecordedDiagAdd, tangents)
    tile_diag_add!(tangents[e.out], tangents[e.a], tangents[e.d]; tape=nothing)
    return nothing
end
