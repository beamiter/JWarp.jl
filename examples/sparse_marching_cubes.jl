# Extract a sphere from a callable field without allocating a dense grid.
# Measure the root mean square radius and differentiate the measurement.
using JWarp
include("backend.jl")

@kernel function ball_distance!(distances, points, radius)
    i = @index(Global, Linear)
    @inbounds distances[i] = norm(points[i])-radius
end

function sparse_sphere(n=65, radius=0.56f0)
    prototype = to_device(Float32[])
    latest = Ref{typeof(prototype)}()
    function evaluate(points)
        values = similar(points, Float32)
        # Treat the final samples as independent inputs for the tape.
        launch!(ball_distance!, values, points, radius; tape=nothing)
        latest[] = values
        return values
    end

    tape = Tape()
    verts, indices, stats = sparse_marching_cubes(evaluate, n, n, n;
        lower=Vec3f(-1), upper=Vec3f(1), prototype, return_stats=true, tape)
    println(stats.field_evaluations, " field evaluations for ", n^3, " grid nodes")
    println(stats.leaf_cells, " candidate cells, ", length(verts), " vertices, ",
        length(indices)÷3, " triangles")
    @assert stats.field_evaluations < n^3

    measured = sqrt(array_inner(verts, verts)/length(verts))
    # Derivative of sqrt(sum(dot(p,p))/N) with respect to each vertex p.
    seed = verts ./ (length(verts)*measured)
    backward!(tape, verts; seed)
    # Increasing the sphere radius lowers every sample at unit speed.
    slope = -array_sum(gradient(tape, latest[]))
    motion = jvp(tape, verts, latest[]=>-1.0f0)
    println("radius = ", measured, ",  d(measured)/d(radius) = ", slope)
    @assert isapprox(slope, array_inner(seed, motion); rtol=2e-5)
    @assert isapprox(measured, radius; rtol=0.01)
    @assert isapprox(slope, 1; rtol=0.05)
end

sparse_sphere()
