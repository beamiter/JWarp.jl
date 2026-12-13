"""Spatial and mip filtering choices, TEXTURE_CLOSEST or TEXTURE_LINEAR."""
@enum TextureFilterMode::UInt8 TEXTURE_CLOSEST TEXTURE_LINEAR
"""Texture addressing choices for coordinates outside the base image."""
@enum TextureAddressMode::UInt8 TEXTURE_WRAP TEXTURE_CLAMP TEXTURE_MIRROR TEXTURE_BORDER
@doc "Use the containing texel or the nearest mip level." TEXTURE_CLOSEST
@doc "Interpolate between neighboring texels or mip levels." TEXTURE_LINEAR
@doc "Repeat the texture periodically." TEXTURE_WRAP
@doc "Extend the nearest edge texel." TEXTURE_CLAMP
@doc "Reflect the texture at each edge." TEXTURE_MIRROR
@doc "Return zero for out-of-range texels." TEXTURE_BORDER

"""
    Texture(data; filter_mode, address_mode=TEXTURE_CLAMP, normalized_coords=true,
            num_mip_levels=1, mip_filter_mode)

Copy a nonempty one-, two- or three-dimensional array in (x,y,z) order.
Each element is a scalar, a Vec2 or Vec4, or a homogeneous tuple of 1, 2
or 4 channels. Channel types are Float16, Float32, and signed or unsigned
8-, 16- or 32-bit integers. 32-bit integer channels require nearest
filtering. Other types default to linear filtering.

A single addressing mode applies to all axes. Alternatively use a tuple
in coordinate order. On CUDA, unnormalized wrap and mirror modes behave
as clamp. Use num_mip_levels=0 to generate all possible resolutions.
Each coarser level averages adjacent pairs on every nonsingleton axis
and omits the last texel of an odd-sized axis.

Sampling runs in portable kernels using Float32 arithmetic. Level zero is
the original resolution. See [`texture_sample`](@ref) and [`texture_copy!`](@ref).
"""
struct Texture{N,T,A<:AbstractVector{T}}
    data::A
    dims::NTuple{N,Int}
    filter_mode::TextureFilterMode
    address_mode::NTuple{N,TextureAddressMode}
    normalized_coords::Bool
    num_mip_levels::Int
    mip_filter_mode::TextureFilterMode
end
"""A one-dimensional [`Texture`](@ref)."""
const Texture1D = Texture{1}
"""A two-dimensional [`Texture`](@ref)."""
const Texture2D = Texture{2}
"""A three-dimensional [`Texture`](@ref)."""
const Texture3D = Texture{3}

Adapt.@adapt_structure Texture
get_backend(t::Texture) = get_backend(t.data)
_buffers(t::Texture) = (t.data,)
Base.ndims(::Texture{N}) where {N} = N
Base.size(t::Texture) = t.dims
Base.eltype(::Type{<:Texture{N,T}}) where {N,T} = T
_texture_address(backend, modes, normalized) = modes
_texel_format(::Type{T}) where {T<:Real} = (1, T)
_texel_format(::Type{<:NTuple{C,T}}) where {C,T<:Real} = (C, T)
_texel_format(::Type{<:AbstractVec{C,T}}) where {C,T} = (C, T)
_texel_format(::Type) = (0, Nothing)
@inline _texture_type(::Type{T}) where {T} = _texture_output(Val(first(_texel_format(T))))
_texture_output(::Val{1}) = Float32
_texture_output(::Val{2}) = Vec2f
_texture_output(::Val{4}) = Vec4f
@inline _texel(x::Real, c) = c == 1 ? x : zero(x)
@inline _texel(x, c) = c <= length(x) ? (@inbounds x[c]) : zero(first(x))
@inline _pixel(f, ::Type{T}) where {T<:Real} = f(1)
@inline _pixel(f, ::Type{T}) where {T<:Tuple} = ntuple(f, Val(fieldcount(T)))
@inline _pixel(f, ::Type{T}) where {N,T<:AbstractVec{N}} = T(ntuple(f, Val(N)))
@inline _coarser(dims) = map(x -> max(x÷2, 1), dims)

function Texture(data::AbstractArray{T,N}; kwargs...) where {T,N}
    return Texture{N}(data; kwargs...)
end

function Texture{N}(data::AbstractArray{T}; filter_mode=nothing, address_mode=TEXTURE_CLAMP,
    normalized_coords::Bool=true, num_mip_levels::Integer=1, mip_filter_mode=nothing) where {N,T}
    ndims(data) == N || throw(DimensionMismatch("input rank must match texture rank"))
    N in 1:3 || throw(ArgumentError("texture rank must be 1, 2 or 3"))
    Base.require_one_based_indexing(data)
    isempty(data) && throw(ArgumentError("empty texture"))
    channels, scalar = _texel_format(T)
    channels in (1, 2, 4) && scalar in (Float16, Float32, UInt8, Int8, UInt16, Int16, UInt32, Int32) ||
        throw(ArgumentError("expected 1, 2 or 4 supported texture channels"))
    nearest = scalar in (Int32, UInt32)
    default = nearest ? TEXTURE_CLOSEST : TEXTURE_LINEAR
    filter = something(filter_mode, default)
    mip_filter = something(mip_filter_mode, default)
    filter isa TextureFilterMode && mip_filter isa TextureFilterMode ||
        throw(ArgumentError("invalid texture filter"))
    nearest && (filter != TEXTURE_CLOSEST || mip_filter != TEXTURE_CLOSEST) &&
        throw(ArgumentError("Int32 and UInt32 require closest filtering"))
    modes = address_mode isa Tuple ? address_mode : ntuple(_ -> address_mode, Val(N))
    modes isa NTuple{N,TextureAddressMode} || throw(ArgumentError("invalid texture address modes"))
    maxlevels = 1+floor(Int, log2(maximum(size(data))))
    0 <= num_mip_levels <= maxlevels || throw(ArgumentError("invalid mip level count"))
    levels = iszero(num_mip_levels) ? maxlevels : Int(num_mip_levels)
    dims, count = size(data), length(data)
    for _ in 2:levels
        dims = _coarser(dims)
        count = Base.Checked.checked_add(count, prod(dims))
    end
    _check_device(data)
    dest = similar(data, T, count)
    modes = _texture_address(get_backend(dest), modes, normalized_coords)
    t = Texture(dest, size(data), filter, modes, normalized_coords, levels, mip_filter)
    return texture_copy!(t, data)
end

# Levels are consecutive in one device allocation. Offsets and texel
# coordinates here are zero-based, array access is always one-based.
@inline function _texture_index(dims, index)
    return LinearIndices(dims)[CartesianIndex(index .+ 1)]
end

@inline _mip_round(::Type{T}, v) where {T<:Integer} = unsafe_trunc(T, round(v))
@inline _mip_round(::Type{T}, v) where {T<:AbstractFloat} = T(v)
@inline function _mip_average(data, base, dims::NTuple{N}, target, c) where {N}
    # Infer the scalar here. Capturing a DataType in a kernel closure leads
    # to dynamic dispatch on Julia 1.10.
    S = eltype(eltype(data))
    # Accumulate 32-bit integer sums without losing units to Float32 rounding.
    A = S <: Union{UInt32,Int32} ? Float64 : Float32
    value = zero(A)
    @inbounds for corner in 0:(2^N-1)
        coords = ntuple(Val(N)) do d
            min(dims[d]-1, 2target[d] + ((corner >> (d-1)) & 1))
        end
        value += A(_texel(data[base+_texture_index(dims, coords)], c))
    end
    return _mip_round(S, value/A(2^N))
end

@kernel function _texture_upload!(data, src)
    i = @index(Global, Linear)
    @inbounds data[i] = src[i]
end

@kernel function _texture_downsample!(data, offset, dims, destdims)
    i = @index(Global, Linear)
    @inbounds begin
        target = Tuple(CartesianIndices(destdims)[i]) .- 1
        T = eltype(data)
        data[offset+prod(dims)+i] = _pixel(T) do c
            _mip_average(data, offset, dims, target, c)
        end
    end
end

"""Replace the base image of a texture and regenerate its mip levels on the same backend."""
function texture_copy!(t::Texture, src::AbstractArray; stream=nothing, sync::Bool=false)
    Base.require_one_based_indexing(src)
    size(src) == size(t) || throw(DimensionMismatch("texture dimensions differ"))
    eltype(src) == eltype(t) || throw(ArgumentError("texture element types differ"))
    backend = get_backend(t)
    _check_backend(backend, t, src)
    _with_stream(backend, stream) do
        _check_noalias(t.data, src)
        launch!(_texture_upload!, t.data, src; ndrange=length(src), tape=nothing)
        offset, dims = 0, t.dims
        for _ in 2:t.num_mip_levels
            destdims = _coarser(dims)
            launch!(
                _texture_downsample!,
                t.data,
                offset,
                dims,
                destdims;
                ndrange=prod(destdims),
                tape=nothing,
            )
            offset += prod(dims)
            dims = destdims
        end
        sync && synchronize(backend)
    end
    return t
end
