module JWarpCUDAExt

using JWarp
import CUDA

function JWarp._solve_width(::CUDA.CUDABackend, n)
    # Each system stays in a single block. Use a single warp for small
    # problems and spread long rows over more lanes on larger systems.
    return n <= 128 ? 32 : n <= 4096 ? 256 : n <= 16384 ? 512 : 1024
end
@inline JWarp._solve_barrier(::CUDA.CUDABackend) = CUDA.sync_threads()

@inline function _warp_reduce(value, op, width)
    delta = width ÷ 2
    while delta > 0
        value = op(value, CUDA.shfl_xor_sync(0xffffffff, value, delta))
        delta >>= 1
    end
    return value
end

# Every block has a power of two full warps and follows the same convergence
# tests. Reduce within each warp, then exchange only one partial per warp.
@inline function JWarp._solve_reduce(g::JWarp._SolveGroup{W,CUDA.CUDABackend},
    value::T, op) where {W,T}
    partial = _warp_reduce(value, op, 32)
    if W > 32
        lane = g.lane - 1
        if lane % 32 == 0
            @inbounds g.scratch[1 + lane ÷ 32] = partial
        end
        CUDA.sync_threads()
        # Repeat the same short reduction in every warp. All reads must
        # complete before a later reduction reuses the shared array.
        @inbounds partial = T(g.scratch[1 + lane % (W ÷ 32)])
        CUDA.sync_threads()
        partial = _warp_reduce(partial, op, W ÷ 32)
    end
    return CUDA.shfl_sync(0xffffffff, partial, 1)
end

function JWarp._texture_address(::CUDA.CUDABackend, modes, normalized)
    normalized && return modes
    return map(m -> m in (TEXTURE_WRAP, TEXTURE_MIRROR) ? TEXTURE_CLAMP : m, modes)
end

function JWarp._check_device(a::CUDA.CuArray)
    CUDA.context(a) == CUDA.context() ||
        throw(ArgumentError("CUDA arrays must belong to the current CUDA context"))
    return nothing
end

function JWarp._alias_token(a::CUDA.CuArray)
    JWarp._check_device(a)
    start = UInt(pointer(a))
    return JWarp._MemorySpan(a, start, start+UInt(sizeof(a)))
end

# Strided views can overlap a contiguous CuArray with an offset data pointer.
# Conservatively include the full parent allocation in that case.
JWarp._alias_token(a::SubArray{T,N,P}) where {T,N,P<:CUDA.CuArray} = JWarp._alias_token(parent(a))

function JWarp._with_stream(f, ::Union{Nothing,CUDA.CUDABackend}, stream::CUDA.CuStream)
    if isdefined(stream, :ctx) && stream.ctx !== nothing && stream.ctx != CUDA.context()
        throw(ArgumentError("stream must belong to the current CUDA context"))
    end
    # CUDA.jl disallows entering a new stream scope during capture, even
    # for the stream that is already recording the graph.
    if stream == CUDA.stream() && isdefined(CUDA, :is_capturing) && CUDA.is_capturing(stream)
        return f()
    end
    return CUDA.stream!(f, stream)
end

end
