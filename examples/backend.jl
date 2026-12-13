# The same examples run on CPU by default and on CUDA with --cuda.
if "--cuda" in ARGS
    import CUDA
    CUDA.functional() || error("A functional CUDA backend is required for --cuda")
    CUDA.allowscalar(false)
    const to_device = CUDA.CuArray
else
    const to_device = identity
end
