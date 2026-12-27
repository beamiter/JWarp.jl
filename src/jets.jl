const _JetComposite = Union{AbstractVec,StaticArrays.SMatrix}

abstract type _JetSpace{N,T,S} end

"""
    JetSpace(n; dtype=Float32, width=n)
    JetSpace(slots; width=nothing)

Describe first-order forward derivatives of a small function inside a kernel.
Supply a positive number of scalar inputs, a single input type or a tuple of
types. Packed vectors, quaternions and static matrices count once per component.
The inputs must have one common floating-point precision. Each direction
adds one derivative to every scalar intermediate.

Use [`jet_seed`](@ref) for all coordinate directions or [`jet_directional`](@ref)
for a chosen set of directions. Construct the space on the host and pass it
by value to the kernel. `length(space)` is the number of directions.
"""
struct JetSpace{N,T,S<:Tuple} <: _JetSpace{N,T,S} end

"""
    JetSpace2(n; dtype=Float32)
    JetSpace2(slots)

Like [`JetSpace`](@ref), with a dense Hessian in addition to the gradient.
The number of entries carried by each scalar grows quadratically with the
number of input components. Use for small, fixed-size local calculations.
"""
struct JetSpace2{N,T,S<:Tuple} <: _JetSpace{N,T,S} end

_jet_count(::Type{<:Real}) = 1
_jet_count(::Type{<:AbstractVec{N}}) where {N} = N
_jet_count(::Type{<:StaticArrays.SMatrix{M,N}}) where {M,N} = M*N

function _jet_layout(order, n::Integer, dtype, width)
    n > 0 && !(n isa Bool) || throw(ArgumentError("the number of jet inputs must be positive"))
    T = dtype === nothing ? Float32 : dtype
    T in (Float16, Float32, Float64) || throw(ArgumentError("expected a floating-point jet precision"))
    return _jet_space(order, NTuple{Int(n),T}, T, width === nothing ? n : width)
end

function _jet_layout(order, slots, dtype, width)
    types = slots isa Tuple ? slots : (slots,)
    isempty(types) && throw(ArgumentError("a jet space needs at least one input"))
    T, n = dtype, 0
    for V in types
        V isa Type && isconcretetype(V) && V <: Union{_JetFloat,_JetComposite} ||
            throw(ArgumentError("jet inputs must be floats, packed vectors or static matrices"))
        T === nothing && (T = eltype(V))
        T in (Float16, Float32, Float64) && eltype(V) === T ||
            throw(ArgumentError("jet inputs must share one floating-point precision"))
        _jet_count(V) > 0 || throw(ArgumentError("jet inputs must not be empty"))
        n += _jet_count(V)
    end
    return _jet_space(order, Tuple{types...}, T, width === nothing ? n : width)
end

function _jet_space(order, S, T, width)
    width isa Integer && !(width isa Bool) && width > 0 ||
        throw(ArgumentError("jet width must be a positive integer"))
    return order{Int(width),T,S}()
end

JetSpace(slots; dtype=nothing, width=nothing) = _jet_layout(JetSpace, slots, dtype, width)
JetSpace2(slots; dtype=nothing) = _jet_layout(JetSpace2, slots, dtype, nothing)
Base.length(::_JetSpace{N}) where {N} = N
Base.eltype(::_JetSpace{N,T}) where {N,T} = T

"""
    jet_type(space, [V])

Return the scalar jet type, or the type corresponding to a packed or static
value of type V with one scalar jet per component.
"""
jet_type(::JetSpace{N,T}) where {N,T} = _Jet{N,T,Nothing}
jet_type(::JetSpace2{N,T}) where {N,T} = _Jet{N,T,StaticArrays.SMatrix{N,N,T,N*N}}
function jet_type(s::_JetSpace, ::Type{T}) where {T<:_JetFloat}
    T === eltype(s) || throw(ArgumentError("precision differs from the jet space"))
    return jet_type(s)
end
function jet_type(s::_JetSpace, ::Type{V}) where {V<:_JetComposite}
    eltype(V) === eltype(s) || throw(ArgumentError("precision differs from the jet space"))
    return StaticArrays.similar_type(V, jet_type(s))
end

@inline _zero_hess(::Type{Nothing}) = nothing
@inline _zero_hess(::Type{H}) where {H} = zero(H)
@inline function _Jet{N,T,H}(value::Union{Integer,Rational,_JetFloat,AbstractIrrational}) where {N,T,H}
    return _Jet(T(value), zero(StaticArrays.SVector{N,T}), _zero_hess(H))
end
@inline (::Type{J})(x::J) where {J<:_Jet} = x

"""Embed a constant in a jet space with zero derivatives."""
@inline jet_constant(s::_JetSpace, x::Real) = jet_type(s)(eltype(s)(jet_value(x)))
@inline function jet_constant(s::_JetSpace, x::_JetComposite)
    v = jet_value(x)
    return jet_type(s, typeof(v))(v)
end

@inline function _jet_variable(::Type{_Jet{N,T,H}}, x, direction) where {N,T,H}
    g = StaticArrays.SVector{N,T}(ntuple(k -> T(k == direction), Val(N)))
    return _Jet(T(x), g, _zero_hess(H))
end

const _JetGradient{N,T} = Union{StaticArrays.StaticVector{N,T},NTuple{N,T}}

"""
    jet_variable(space, x, direction)
    jet_variable(space, x, grad[, hess])

Seed a scalar with derivative one in a single one-based direction or with
explicit partial derivatives. Supply `grad` as a static vector or tuple of
the space's width and precision. A second-order space also accepts a static
Hessian, defaulting to zero.
"""
Base.@propagate_inbounds function jet_variable(s::_JetSpace, x::Real, direction::Integer)
    @boundscheck 1 <= direction <= length(s) || throw(BoundsError(s, direction))
    return _jet_variable(jet_type(s), x, direction)
end
@inline function jet_variable(s::_JetSpace{N,T}, x::Real, g::_JetGradient{N,T}) where {N,T}
    z = jet_constant(s, x)
    return _Jet(z.value, StaticArrays.SVector{N,T}(g), z.hess)
end
@inline function jet_variable(s::JetSpace2{N,T}, x::Real, g::_JetGradient{N,T},
    h::StaticArrays.SMatrix{N,N,T}) where {N,T}
    return jet_type(s)(T(x), StaticArrays.SVector{N,T}(g), h)
end

# Warp orders matrix directions by row. Keep the actual SMatrix column-major
# and convert between direction order and linear storage only at the boundary.
@inline _jet_direction(::Type, i) = i
@inline _jet_storage(::Type, i) = i
@inline _jet_direction(::Type{<:StaticArrays.SMatrix{M,N}}, i) where {M,N} =
    rem(i-1, M)*N + div(i-1, M) + 1
@inline _jet_storage(::Type{<:StaticArrays.SMatrix{M,N}}, i) where {M,N} =
    rem(i-1, N)*M + div(i-1, N) + 1

@inline _seed_slot(s, x::Real, offset) = _jet_variable(jet_type(s), x, offset+1)
@inline function _seed_slot(s, x::V, offset) where {V<:_JetComposite}
    return jet_type(s, V)(ntuple(Val(_jet_count(V))) do k
        @inbounds _jet_variable(jet_type(s), x[k], offset+_jet_direction(V, k))
    end)
end

@inline _seed_slots(s, ::Tuple{}, offset) = ()
@inline function _seed_slots(s, args::Tuple, offset)
    x = first(args)
    return (_seed_slot(s, x, offset), _seed_slots(s, Base.tail(args), offset+_jet_count(typeof(x)))...)
end

@inline _jet_unwrap(t::Tuple) = t
@inline _jet_unwrap(t::Tuple{Any}) = first(t)

"""
    jet_seed(space, values...)

Seed one coordinate per input component. Return a tuple of jets, or the bare
jet for one input. Directions are ordered by input, then by component
(x, y, z, w for quaternions and row-major for matrices). For example
`x, y = jet_seed(JetSpace2(2), 1f0, 2f0)` gives two scalar jets. Evaluate a
generic function of x and y to read its `.value`, `.grad` and `.hess`.
"""
@inline function jet_seed(s::_JetSpace{N,T,S}, args::Vararg{Any,K}) where {N,T,S,K}
    typeof(args) === S || throw(ArgumentError("jet inputs must match the declared types"))
    sum(ntuple(i -> _jet_count(fieldtype(S, i)), Val(K))) == N ||
        throw(ArgumentError("use jet_directional for a custom number of directions"))
    return _jet_unwrap(_seed_slots(s, args, 0))
end

@inline function _directional_slot(s::JetSpace{N,T}, x::T, directions) where {N,T}
    return _Jet(x, StaticArrays.SVector{N,T}(directions), nothing)
end
@inline function _directional_slot(s::JetSpace{N,T}, x::V, directions) where {N,T,V<:_JetComposite}
    return jet_type(s, V)(ntuple(Val(_jet_count(V))) do i
        @inbounds _directional_slot(s, x[i], ntuple(k -> directions[k][i], Val(N)))
    end)
end

"""
    jet_directional(space::JetSpace, values..., directions...)

Seed explicit first derivatives. Supply all input values followed by one
complete set of perturbations per direction, matching the input types.
For `s = JetSpace((Vec3f, Vec3f); width=1)`, the call
`a, b = jet_directional(s, x, y, dx, dy)` gives the derivative along the
combined direction (dx, dy) in `f(a, b).grad[1]`.
"""
@inline function jet_directional(s::JetSpace{N,T,S}, args::Vararg{Any,K}) where {N,T,S,K}
    n = fieldcount(S)
    K == n*(N+1) || throw(ArgumentError("expected one set of inputs per direction after the values"))
    jets = ntuple(Val(n)) do i
        directions = ntuple(k -> args[i+k*n], Val(N))
        V = fieldtype(S, i)
        typeof(args[i]) === V && typeof(directions) === NTuple{N,V} ||
            throw(ArgumentError("values and directions must match the declared types"))
        _directional_slot(s, args[i], directions)
    end
    return _jet_unwrap(jets)
end

"""Read a jet's primal value. Plain numeric inputs pass through unchanged."""
@inline jet_value(x::Real) = x
@inline jet_value(x::_Jet) = x.value
@inline jet_value(x::_JetComposite) = map(jet_value, x)

"""
    jet_gradient(x)

Read the gradient of a scalar jet or the Jacobian of a vector, quaternion
or static matrix of jets. Jacobian rows follow the output components
(row-major for matrices), columns follow the seeded directions.
"""
@inline jet_gradient(x::_Jet) = x.grad
@inline function jet_gradient(x::V) where {V<:_JetComposite}
    return _jet_jacobian(x, eltype(V), Val(_jet_count(V)))
end
@inline function _jet_jacobian(x::V, ::Type{<:_Jet{N,T}}, ::Val{M}) where {V,N,T,M}
    return StaticArrays.SMatrix{M,N,T,M*N}(ntuple(Val(M*N)) do k
        i, j = rem(k-1, M)+1, div(k-1, M)+1
        @inbounds x[_jet_storage(V, i)].grad[j]
    end)
end

"""Read the dense Hessian of a second-order scalar jet."""
@inline jet_hessian(x::_Jet{N,T,<:StaticArrays.SMatrix}) where {N,T} = x.hess

include("jets_geometry.jl")
include("jets_factorizations.jl")
