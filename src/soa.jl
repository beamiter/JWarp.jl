"""
    Vec3SoA(x, y, z)
    Vec3SoA(points)

A vector of `Vec3` values backed by three disjoint, equally sized component
vectors. The three-argument constructor shares storage. The one-argument
constructor copies a vector of points on its own backend. Use `aos(v)` to
pack the components back into an ordinary vector of points.
"""
struct Vec3SoA{T<:AbstractFloat,X<:AbstractVector{T},Y<:AbstractVector{T},Z<:AbstractVector{T}} <:
       AbstractVector{Vec3{T}}
    x::X
    y::Y
    z::Z
    # The unchecked path is for Adapt: GPU kernel arguments are device views,
    # whose storage has already been checked on the host.
    function Vec3SoA{T,X,Y,Z}(x::X, y::Y, z::Z) where {T,X,Y,Z}
        new{T,X,Y,Z}(x, y, z)
    end
end

function Vec3SoA(
    x::X,
    y::Y,
    z::Z,
) where {T<:AbstractFloat,X<:AbstractVector{T},Y<:AbstractVector{T},Z<:AbstractVector{T}}
    _check_lengths(length(x), x, y, z)
    _check_backend(get_backend(x), x, y, z)
    if !isempty(x)
        _check_noalias(x, y, z)
        _check_noalias(y, z)
    end
    return Vec3SoA{T,X,Y,Z}(x, y, z)
end

function Adapt.adapt_structure(to, a::Vec3SoA{T}) where {T}
    x, y, z = map(t -> Adapt.adapt(to, t), (a.x, a.y, a.z))
    return Vec3SoA{T,typeof(x),typeof(y),typeof(z)}(x, y, z)
end

_buffers(a::Vec3SoA) = (a.x, a.y, a.z)
_tape_leaves(a::Vec3SoA) = _tape_leaves(_buffers(a))
_map_tape(f, a::Vec3SoA) = Vec3SoA(_map_tape(f, _buffers(a))...)
function _derivative_buffer(buffers, a::Vec3SoA{T}) where {T}
    x, y, z = map(v -> _derivative_buffer(buffers, v), _buffers(a))
    return Vec3SoA{T,typeof(x),typeof(y),typeof(z)}(x, y, z)
end
Base.haskey(b::_ReplayBuffers, a::Vec3SoA) = all(x -> haskey(b, x), _buffers(a))
_clear_derivative!(a) = fill!(a, zero(eltype(a)))
_clear_derivative!(a::Vec3SoA) = foreach(_clear_derivative!, _buffers(a))
_payload_bytes(a) = sizeof(a)
_payload_bytes(a::Vec3SoA) = sum(sizeof, _buffers(a))

# Packed vectors scatter through a scalar reinterpretation. SoA components
# are already scalar arrays and must retain their separate device addresses.
_scatter_storage(::Type{T}, a) where {T} = eltype(a) <: Real ? vec(a) : vec(reinterpret(T, a))
_scatter_storage(::Type, a::Vec3SoA) = a
@inline function _scatter_add!(a::Vec3SoA, i, v::Vec3)
    @inbounds begin
        atomic_add!(a.x, i, v.x)
        atomic_add!(a.y, i, v.y)
        atomic_add!(a.z, i, v.z)
    end
    return nothing
end
_fill_seed!(a::Vec3SoA, seed) = foreach(fill!, _buffers(a), Tuple(seed))
_copy_seed!(a::Vec3SoA, seed) = launch!(_pack_points!, a, seed; tape=nothing)
_copy_seed!(a::Union{DenseArray,SubArray}, seed::Vec3SoA) =
    launch!(_pack_points!, a, seed; tape=nothing)
_check_device(a::Vec3SoA) = foreach(_check_device, _buffers(a))
_check_writable(a::Vec3SoA) = foreach(_check_writable, _buffers(a))
get_backend(a::Vec3SoA) = get_backend(a.x)
Base.size(a::Vec3SoA) = size(a.x)
Base.IndexStyle(::Type{<:Vec3SoA}) = IndexLinear()
Base.similar(a::Vec3SoA, ::Type{S}, dims::Dims) where {S} = similar(a.x, S, dims)
Base.dataids(a::Vec3SoA) = (Base.dataids(a.x)..., Base.dataids(a.y)..., Base.dataids(a.z)...)
Base.Array(a::Vec3SoA) = Array(aos(a))
Base.copy(a::Vec3SoA) = Vec3SoA(copy(a.x), copy(a.y), copy(a.z))

Base.@propagate_inbounds function Base.getindex(a::Vec3SoA{T}, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    @inbounds return Vec3{T}(a.x[i], a.y[i], a.z[i])
end

Base.@propagate_inbounds function Base.setindex!(a::Vec3SoA{T}, v::Vec3{T}, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    @inbounds a.x[i], a.y[i], a.z[i] = v.x, v.y, v.z
    return a
end

@kernel function _pack_points!(dst, src)
    i = @index(Global, Linear)
    @inbounds dst[i] = src[i]
end

function Vec3SoA(points::AbstractVector{Vec3{T}}; sync=false) where {T}
    Base.require_one_based_indexing(points)
    out = Vec3SoA(ntuple(_ -> similar(points, T), 3)...)
    return launch!(_pack_points!, out, points; sync)
end

"""Pack a structure of arrays into a vector of `Vec3` on the same backend."""
aos(v::Vec3SoA; sync=false) = launch!(_pack_points!, similar(v), v; sync)
