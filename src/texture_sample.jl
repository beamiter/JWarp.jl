@inline _texture_coords(::Val{1}, p::Real) = (Float32(p),)
@inline _texture_coords(::Val{N}, p::AbstractVec{N}) where {N} = map(Float32, Tuple(p))
@inline _tex_channel(x::Union{UInt8,UInt16}) = Float32(x)/Float32(typemax(typeof(x)))
@inline _tex_channel(x::Union{Int8,Int16}) = max(-1.0f0, Float32(x)/Float32(typemax(typeof(x))))
@inline _tex_channel(x) = Float32(x)

# Address each interpolation tap independently, so border and repeat
# filtering blend the correct two texels even across a texture seam.
@inline function _address_texel(i, n, mode)
    if mode == TEXTURE_CLAMP
        return clamp(i, 0, n-1)
    elseif mode == TEXTURE_WRAP
        return mod(i, n)
    elseif mode == TEXTURE_MIRROR
        k = mod(i, 2n)
        return min(k, 2n-1-k)
    end
    return 0 <= i < n ? i : -1
end

@inline function _fetch_texel(t::Texture{N}, offset, dims, coords, ::Type{R}) where {N,R}
    indices = ntuple(d -> _address_texel(coords[d], dims[d], t.address_mode[d]), Val(N))
    any(<(0), indices) && return zero(R)
    value = @inbounds t.data[offset+_texture_index(dims, indices)]
    return _pixel(c -> _tex_channel(_texel(value, c)), R)
end

@inline function _tex_position(p, n, mode, normalized)
    width = Float32(n)
    # Bound large finite coordinates before conversion to an integer.
    if mode == TEXTURE_CLAMP || mode == TEXTURE_BORDER
        x = normalized ? p*width : p
        return clamp(x, -2.0f0, width+2.0f0)
    end
    period = mode == TEXTURE_WRAP ? 1.0f0 : 2.0f0
    return normalized ? rem(p, period)*width : rem(p, period*width)
end

@inline function _texture_layout(t, level)
    dims, offset = t.dims, 0
    for _ in 1:level
        offset += prod(dims)
        dims = _coarser(dims)
    end
    return dims, offset
end

@inline function _texture_level(t::Texture{N}, p, level, ::Type{R}, ::Val{Grad}) where {N,R,Grad}
    dims, offset = _texture_layout(t, level)
    x = ntuple(d -> _tex_position(p[d], dims[d], t.address_mode[d], t.normalized_coords), Val(N))
    slope = ntuple(_ -> zero(R), Val(N))
    if t.filter_mode == TEXTURE_CLOSEST
        coord = map(v -> unsafe_trunc(Int, floor(v)), x)
        return _fetch_texel(t, offset, dims, coord, R), slope
    end
    # Texel i starts at i and has its center at i+1/2.
    base = map(v -> unsafe_trunc(Int, floor(v-0.5f0)), x)
    fraction = ntuple(d -> x[d]-0.5f0-Float32(base[d]), Val(N))
    value = zero(R)
    @inbounds for corner in 0:(2^N-1)
        high = ntuple(d -> !iszero(corner & (1 << (d-1))), Val(N))
        weights = ntuple(d -> high[d] ? fraction[d] : 1.0f0-fraction[d], Val(N))
        sample = _fetch_texel(t, offset, dims, base .+ high, R)
        value += prod(weights)*sample
        if Grad
            previous = slope
            slope = ntuple(Val(N)) do d
                w = high[d] ? 1.0f0 : -1.0f0
                for other in 1:N
                    if other != d
                        w *= weights[other]
                    end
                end
                previous[d] + w*sample
            end
        end
    end
    if Grad && t.normalized_coords
        partials = slope
        slope = ntuple(d -> Float32(dims[d])*partials[d], Val(N))
    end
    return value, slope
end

const _TextureResult = Union{Float32,Vec2f,Vec3f,Vec4f}
@inline function _texture_eval(
    t::Texture{N},
    coord,
    lod,
    ::Type{R},
    grad::Val{G},
) where {N,R<:_TextureResult,G}
    p = _texture_coords(Val(N), coord)
    if !all(isfinite, p) || isnan(lod)
        return zero(R), ntuple(_ -> zero(R), Val(N)), zero(R)
    end
    limit = t.num_mip_levels-1
    z = clamp(Float32(lod), 0.0f0, Float32(limit))
    nearest = t.mip_filter_mode == TEXTURE_CLOSEST
    lo = unsafe_trunc(Int, floor(nearest ? z+0.5f0 : z))
    v0, g0 = _texture_level(t, p, lo, R, grad)
    if nearest || lo == limit || lod < 0 || (!G && z == lo)
        return v0, g0, zero(R)
    end
    v1, g1 = _texture_level(t, p, lo+1, R, grad)
    fraction = z-Float32(lo)
    slope = ntuple(d -> lerp(g0[d], g1[d], fraction), Val(N))
    return lerp(v0, v1, fraction), slope, v1-v0
end

"""
    texture_sample(texture, coord; lod=0, dtype)

Sample a texture at a scalar, Vec2 or Vec3 coordinate. Normalized coordinates
map [0,1] to the outer edges. With unnormalized coordinates the first texel
center is 0.5. The level of detail (lod) is clamped to the available range.

The default output is Float32, Vec2f or Vec4f according to the stored channel
count. Specify one of those types or Vec3f to truncate or zero-pad channels.
8- and 16-bit integers are normalized to [0,1] or [-1,1]. 32-bit integers
are converted to Float32 without normalization.
"""
@inline function texture_sample(
    t::Texture{N,T},
    p;
    lod::Real=0.0f0,
    dtype::Type{R}=_texture_type(T),
) where {N,T,R}
    return first(_texture_eval(t, p, lod, R, Val(false)))
end

@inline function _texture_gradient(slopes::NTuple{N,R}) where {N,R}
    if N == 1
        return first(slopes)
    elseif R == Float32
        return N == 2 ? Vec2f(slopes) : Vec3f(slopes)
    else
        return matrix_from_cols(slopes...)
    end
end

"""
    texture_sample_grad(texture, coord; lod=0, dtype)

Return the value, spatial gradient and level-of-detail derivative. For
multiple coordinates and channels the Jacobian stores coordinate partials
in its columns. At linear interpolation knots the positive-side derivative
is selected. Closest filtering and clamped mip levels give zero derivatives
in the corresponding variables.
"""
@inline function texture_sample_grad(
    t::Texture{N,T},
    p;
    lod::Real=0.0f0,
    dtype::Type{R}=_texture_type(T),
) where {N,T,R}
    value, slopes, dlevel = _texture_eval(t, p, lod, R, Val(true))
    return value, _texture_gradient(slopes), dlevel
end
