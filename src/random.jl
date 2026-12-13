"""
    rand_init(seed[, offset])

Initialize a local PCG random stream. In a kernel, use the zero-based
offset `i-1` to reproduce the stream of a Warp thread with that ID.
Construct the RNG inside each worker. Sampling advances the local state.
"""
mutable struct WarpRNG
    state::UInt32
end

# PCG RXS-M-XS 32-bit permutation. All arithmetic wraps modulo 2^32.
@inline function _pcg(x::UInt32)
    y = UInt32(747796405) * x + UInt32(2891336453)
    shift = (y >> 28) + UInt32(4)
    z = xor(y, y >> shift) * UInt32(277803737)
    return xor(z, z >> 22)
end

"""Initialize a local PCG stream from a seed and an optional zero-based worker offset."""
@inline rand_init(seed::Integer) = WarpRNG(_pcg(seed % UInt32))
@inline rand_init(seed::Integer, offset::Integer) =
    WarpRNG(_pcg((seed % UInt32) + _pcg(offset % UInt32)))

"""Draw a UInt32, optionally within the half-open interval [lo,hi)."""
@inline function randu(r::WarpRNG)
    r.state = _pcg(r.state)
    return r.state
end
"""Draw an Int32, optionally within the half-open interval [lo,hi)."""
@inline randi(r::WarpRNG) = reinterpret(Int32, randu(r))
@inline function randu(r::WarpRNG, lo::Integer, hi::Integer)
    a, b = UInt32(lo), UInt32(hi)
    a < b || throw(ArgumentError("empty unsigned interval"))
    return a + rem(randu(r), b-a)
end
@inline function randi(r::WarpRNG, lo::Integer, hi::Integer)
    a, b = Int32(lo), Int32(hi)
    a < b || throw(ArgumentError("empty signed interval"))
    width = reinterpret(UInt32, b-a)
    return a + reinterpret(Int32, rem(randu(r), width))
end

"""Uniform Float32 draw in [0,1), using the upper 24 bits of a PCG word."""
@inline randf(r::WarpRNG) = Float32(randu(r) >> 8) * (1.0f0 / 16777216.0f0)
@inline randf(r::WarpRNG, lo::Real, hi::Real) = lerp(Float32(lo), Float32(hi), randf(r))
# Keep this small per-thread state separate from AbstractRNG. GPU backends
# override randn(::AbstractRNG) and can select a different Box-Muller branch.
@inline Random.rand(r::WarpRNG) = randf(r)
@inline Random.rand(r::WarpRNG, ::Type{UInt32}) = randu(r)
@inline Random.rand(r::WarpRNG, ::Type{Int32}) = randi(r)
@inline Random.rand(r::WarpRNG, ::Type{UInt64}) = UInt64(randu(r)) << 32 | UInt64(randu(r))
@inline Random.rand(r::WarpRNG, ::Type{Float64}) = Float64(rand(r, UInt64) >> 11) * 0x1.0p-53
@inline Random.rand(r::WarpRNG, ::Type{Float32}) = randf(r)
@inline Random.randn(r::WarpRNG) =
    sqrt(-2.0f0 * log(max(randf(r), eps(Float32)/2))) * cos(Float32(2pi) * randf(r))

"""Sample a normalized, nondecreasing CDF and return a one-based index. Empty input yields 0."""
@inline function sample_cdf(r::WarpRNG, cdf::AbstractVector)
    x = randf(r)
    lo, hi = 1, length(cdf)
    @inbounds while lo < hi
        mid = lo + ((hi-lo) >> 1)
        if cdf[mid] < x
            lo = mid + 1
        else
            hi = mid
        end
    end
    return hi
end

"""Uniform triangle sample expressed as weights of the first two vertices."""
@inline function sample_triangle(r::WarpRNG)
    u = sqrt(randf(r))
    return Vec2f(1.0f0-u, u*randf(r))
end

"""Sample uniformly from a square of side one centered at zero."""
@inline sample_unit_square(r::WarpRNG) = Vec2f(randf(r)-0.5f0, randf(r)-0.5f0)
"""Sample uniformly from a cube of side one centered at zero."""
@inline sample_unit_cube(r::WarpRNG) = Vec3f(randf(r)-0.5f0, randf(r)-0.5f0, randf(r)-0.5f0)
"""Sample uniformly from the unit circle."""
@inline function sample_unit_ring(r::WarpRNG)
    s, c = sincos(Float32(2pi) * randf(r))
    return Vec2f(c, s)
end
"""Sample uniformly by area from the unit disk."""
@inline sample_unit_disk(r::WarpRNG) = sqrt(randf(r)) * sample_unit_ring(r)

@inline function _sphere_sample(r::WarpRNG, z::Float32)
    xy = sqrt(max(1.0f0-z*z, 0.0f0)) * sample_unit_ring(r)
    return Vec3f(xy.x, xy.y, z)
end
# Match Warp's polar coordinate convention. Consume the two direction
# uniforms before drawing the radius so a seeded stream gives the same point.
"""Sample uniformly by area from the unit sphere surface."""
@inline sample_unit_sphere_surface(r::WarpRNG) = _sphere_sample(r, 1.0f0 - 2.0f0*randf(r))
"""Sample uniformly by area from the unit hemisphere with nonnegative z."""
@inline sample_unit_hemisphere_surface(r::WarpRNG) = _sphere_sample(r, 1.0f0 - randf(r))
"""Sample uniformly by volume from the unit ball."""
@inline sample_unit_sphere(r::WarpRNG) = sample_unit_sphere_surface(r) * cbrt(randf(r))
"""Sample uniformly by volume from the half ball with nonnegative z."""
@inline sample_unit_hemisphere(r::WarpRNG) = sample_unit_hemisphere_surface(r) * cbrt(randf(r))
