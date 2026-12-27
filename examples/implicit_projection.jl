# Compare a sequence of normal corrections with a constrained Newton solve.
# Both reach the same contour. The latter also minimizes travel distance
# for these exterior queries on a strictly convex oval.
using JWarp
include("backend.jl")

@inline function oval(x)
    r2 = length_sq(x)
    return r2 + 4*x.y*x.y + x.x*x.y/4 + r2*r2/8 - 1
end

@kernel function project_oval!(out, queries, direction, space)
    i = @index(Global, Linear)
    @inbounds begin
        p = queries[i]
        x = p
        for _ in 1:10
            f = oval(jet_seed(space, x))
            abs(f.value) <= 1f-6 && break
            g = Vec2f(f.grad)
            x -= (f.value/length_sq(g))*g
        end
        result = project_level_set(oval, p; atol=1f-6, rtol=0f0)
        tangent = newton_jvp(oval, result, p, direction)
        out[i] = (result.x, x, tangent, result.info)
    end
end

function compare_projections()
    n = 1024
    queries = [Vec2f((1.5+0.15cos(3t))*cos(t), (1.3+0.1sin(5t))*sin(t))
        for t in range(0, 2pi; length=n+1)[1:end-1]]
    direction = Vec2f(0.75,-0.5)
    h = 0.004f0
    # Include perturbed queries in the same launch for a central-difference
    # check of the projection's directional derivative.
    input = to_device(vcat(queries, queries .+ Ref(h*direction), queries .- Ref(h*direction)))
    output = similar(input, Tuple{Vec2f,Vec2f,Vec2f,Int32})
    launch!(project_oval!, output, input, direction, JetSpace(Vec2f); sync=true)
    results = Array(output)
    @assert all(r -> iszero(r[4]), results)

    gains = Float32[]
    discrepancy = 0f0
    for (i,p) in enumerate(queries)
        nearest, normal, tangent, _ = results[i]
        @assert max(abs(oval(nearest)), abs(oval(normal))) < 2f-6
        push!(gains, norm(normal-p) - norm(nearest-p))
        difference = (results[n+i][1] - results[2n+i][1])/(2h)
        discrepancy = max(discrepancy, norm(difference-tangent))
    end
    @assert minimum(gains) >= -2f-6 && maximum(gains) > 1f-2
    @assert discrepancy < 5f-4
    println("maximum distance saved = ", maximum(gains))
    println("maximum directional derivative error = ", discrepancy)
end

compare_projections()
