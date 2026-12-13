# Count nearby particles in two independent batches occupying the same box.
using JWarp
include("backend.jl")

@kernel function init_cloud!(positions, seed)
    i = @index(Global, Linear)
    rng = rand_init(seed, i-1)
    @inbounds positions[i] = sample_unit_cube(rng)
end

function cloud(n=8192)
    positions = to_device(Vector{Vec3f}(undef, n))
    groups = to_device(Int32[isodd(i) for i in 1:n])
    radius = 0.075f0
    launch!(init_cloud!, positions, Int32(42))
    grid = HashGrid(positions, radius; groups)
    counts = similar(groups)
    for step in 1:3
        if step > 1
            launch!(init_cloud!, positions, Int32(41+step))
            rebuild!(grid, positions)
        end
        count_neighbors!(counts, grid, positions, radius; sync=true)
        directed = array_sum(counts)
        @assert iseven(directed) && directed > 0
        println("step ", step, "   pairs within radius = ", directed ÷ 2)
    end
end

cloud()
