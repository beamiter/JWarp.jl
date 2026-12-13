module JWarpCUDAExt

using JWarp
import CUDA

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
