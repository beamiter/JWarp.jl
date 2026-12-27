# Run the same tests as runtests.jl or cuda.jl with a fresh process for
# each suite. Pass suite names to rerun just those groups, for example
# julia --project=. -t4 test/split.jl geometry sparse
# julia --project=... -t4 test/split.jl --cuda
const split_cuda = "--cuda" in ARGS
if "--worker" in ARGS
    using Test, JWarp
    if split_cuda
        import CUDA
        CUDA.functional() || error("CUDA parity tests require a functional GPU")
        CUDA.allowscalar(false)
    end
    include("portable.jl")
    to = split_cuda ? (x -> CUDA.CuArray(x)) : identity
    test_backend(to; suites=(Symbol(last(ARGS)),))
else
    include("suites.jl")
    available = (:extras, keys(BACKEND_SUITES)...)
    selected = Symbol.(filter(!=("--cuda"), ARGS))
    isempty(selected) && append!(selected, available)
    all(in(available), selected) || error("Available suites are $(join(available, ", "))")
    project = dirname(Base.active_project())
    julia = `$(Base.julia_cmd()) --project=$project --threads=$(Threads.nthreads())`
    backend_args = split_cuda ? ["--cuda"] : String[]
    for name in selected
        println("Testing ", name, " on ", split_cuda ? "CUDA" : "CPU")
        flush(stdout)
        if name == :extras
            entry = joinpath(@__DIR__, split_cuda ? "cuda.jl" : "runtests.jl")
            run(`$julia $entry --extras-only`)
        else
            run(`$julia $(@__FILE__) --worker $backend_args $name`)
        end
    end
end
