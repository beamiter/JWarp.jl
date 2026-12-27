"""
    LinearOperator(matrix)
    LinearOperator(diagonal)
    LinearOperator((nrow, ncol), row, coefficients, args...)

Wrap a dense matrix or a vector of diagonal blocks, or define a matrix-free
operator by returning one output entry from `row(x, i, coefficients, args...)`.
Here `x` is a read-only vector for one right-hand side and `i` is one-based.
The element type of `coefficients` sets the block dimensions and precision.
Pass arrays explicitly so their backend, shape and aliases can be checked.
The row function must be isbits, linear in `x` and safe to call from a kernel.
It may read any input entry but must never write to its arguments.

Use `A*x`, `mul!(y, A, x, alpha, beta)` or supply the operator to a Krylov
solver. A matrix of inputs holds one right-hand side per column. Coefficients
can change in place. Keep all array sizes fixed for the operator's lifetime.
Dense and diagonal products have built-in tape rules. Custom rows can read
shared inputs and do not support tape recording.
"""
struct LinearOperator{F,V,A,S}
    nrow::Int
    ncol::Int
    row::F
    values::V
    args::A
    shapes::S
end
@kernel_struct LinearOperator

Base.size(a::LinearOperator) = (a.nrow, a.ncol)
Base.size(a::LinearOperator, d::Integer) = d == 1 ? a.nrow : d == 2 ? a.ncol : 1
Base.eltype(::Type{<:LinearOperator{F,V}}) where {F,V} = eltype(V)
get_backend(a::LinearOperator) = get_backend(a.values)

function LinearOperator(shape::Tuple{Integer,Integer}, row, values::AbstractArray, args...)
    all(i -> !(i isa Bool) && 0 <= i <= typemax(Int32), shape) ||
        throw(ArgumentError("operator dimensions must be nonnegative Int32 sizes"))
    isbits(row) || throw(ArgumentError("pass arrays as operator arguments instead of capturing them"))
    _check_block_type(eltype(values))
    _check_backend(get_backend(values), values, args)
    arrays = _buffers((values, args))
    Base.require_one_based_indexing(arrays...)
    return LinearOperator(Int(shape[1]), Int(shape[2]), row, values, args, map(size, arrays))
end

@inline function _dense_row(x, i, a)
    v = zero(first(_mv_types(eltype(a))))
    @inbounds for j in 1:size(a, 2)
        v += _block_mul(a[i,j], x[j])
    end
    return v
end
@inline _diagonal_row(x, i, d) = @inbounds _block_mul(d[i], x[i])
LinearOperator(a::AbstractMatrix) = LinearOperator(size(a), _dense_row, a)
LinearOperator(d::AbstractVector) = LinearOperator((length(d), length(d)), _diagonal_row, d)

_explicit_operator(a::LinearOperator) = a.row === _dense_row || a.row === _diagonal_row
function _with_values(a::LinearOperator, values)
    _explicit_operator(a) ||
        throw(ArgumentError("custom row operators require working_dtype to match their coefficients"))
    return LinearOperator(values)
end

function _check_operator_shape(a::LinearOperator)
    map(size, _buffers((a.values, a.args))) == a.shapes ||
        throw(ArgumentError("operator storage changed size"))
end

@inline _solve_row(a::LinearOperator, x, i) = a.row(x, i, a.values, a.args...)

@kernel function _operator_product!(y, a, x, alpha, beta)
    k = @index(Global, Linear)
    @inbounds begin
        v = zero(eltype(y))
        if !iszero(alpha)
            j, i = divrem(k-1, a.nrow)
            v = alpha * _solve_row(a, _solve_slice(x, j+1), i+1)
        end
        y[k] = iszero(beta) ? v : v + beta*y[k]
    end
end

function LinearAlgebra.mul!(y::AbstractVecOrMat, a::LinearOperator, x::AbstractVecOrMat,
    alpha::Real, beta::Real)
    Base.require_one_based_indexing(y, x)
    size(x,1) == a.ncol && size(y,1) == a.nrow &&
        ndims(x) == ndims(y) && size(x,2) == size(y,2) ||
        throw(DimensionMismatch("incompatible operator product or batch dimensions"))
    (eltype(y), eltype(x)) == _mv_types(eltype(a)) ||
        throw(ArgumentError("vector element types do not match operator blocks"))
    _check_operator_shape(a)
    _check_backend(get_backend(y), y, a, x)
    _check_writable(y)
    _check_noalias(y, a, x)
    T = _scalar_type(eltype(a))
    tape = _current_tape()
    scale, add = T(alpha), T(beta)
    if tape !== nothing
        _explicit_operator(a) || throw(ArgumentError("cannot record a custom operator row"))
        args = (y, a.values, x)
        _validate_tape_args(tape, args)
        entry = _RecordedOperatorProduct(y, a.values, x, copy(a.values), copy(x), scale, add)
    end
    launch!(_operator_product!, y, a, x, scale, add; tape=nothing)
    tape === nothing || _commit!(tape, entry, args)
    return y
end

struct _RecordedOperatorProduct{Y,V,X,A,S,T} <: _TapeEntry
    dest::Y
    values::V
    src::X
    a::A
    x::S
    alpha::T
    beta::T
end
_saved_bytes(e::_RecordedOperatorProduct) = sizeof(e.a) + _payload_bytes(e.x)

# One worker owns a complete input column of A and the matching row of x.
# This also handles a shared diagonal without atomics across right-hand sides.
@kernel function _operator_reverse!(dx, da, dy, a, x, alpha)
    j = @index(Global, Linear)
    first, last = ndims(a) == 1 ? (j, j) : (1, size(a, 1))
    @inbounds for i in first:last
        k = ndims(a) == 1 ? i : (j-1)*size(a, 1)+i
        block = transpose(a[k])
        grad = da[k]
        for rhs in 0:(size(x, 2)-1)
            p = j+rhs*size(x, 1)
            g = alpha*dy[i+rhs*size(dy, 1)]
            grad += _block_outer(eltype(da), g, x[p])
            dx[p] += _block_mul(block, g)
        end
        da[k] = grad
    end
end

function _reverse_launch!(e::_RecordedOperatorProduct, adjoints)
    dy = adjoints[e.dest]
    if !iszero(e.alpha)
        launch!(_operator_reverse!, adjoints[e.src], adjoints[e.values], dy, e.a, e.x,
            e.alpha; ndrange=size(e.x, 1), tape=nothing)
    end
    _scale_mv!(dy, e.beta)
    return nothing
end

function _forward_launch!(e::_RecordedOperatorProduct, tangents)
    dy = tangents[e.dest]
    launch!(_operator_product!, dy, LinearOperator(e.a), tangents[e.src], e.alpha, e.beta;
        tape=nothing)
    launch!(_operator_product!, dy, LinearOperator(tangents[e.values]), e.x, e.alpha,
        one(e.beta); tape=nothing)
    return nothing
end
LinearAlgebra.mul!(y::AbstractVecOrMat, a::LinearOperator, x::AbstractVecOrMat) =
    LinearAlgebra.mul!(y, a, x, 1, 0)
function Base.:*(a::LinearOperator, x::AbstractVecOrMat)
    Y, _ = _mv_types(eltype(a))
    return LinearAlgebra.mul!(similar(x, Y, (a.nrow, Base.tail(size(x))...)), a, x)
end
