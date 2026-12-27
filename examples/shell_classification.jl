# Reconstruct a hollow sphere, move it and differentiate signed distances.
# Run on CPU or pass --cuda with CUDA installed in the active environment.
using JWarp
include("backend.jl")

@kernel function place_shell!(positions, rest, center, scale)
    i = @index(Global, Linear)
    @inbounds positions[i] = center + scale*rest[i]
end

function classify_shell(n=33)
    axis = range(-1.0f0, 1.0f0; length=n)
    field = to_device([abs(norm(Vec3f(x,y,z))-0.58f0)-0.18f0
        for x in axis, y in axis, z in axis])
    rest, faces = marching_cubes(field; lower=Vec3f(-1), upper=Vec3f(1))
    m = Mesh(copy(rest), faces; support_winding_number=true, builder=:morton)
    println(length(m), " triangles and ", sizeof(m.winding), " bytes of winding moments")
    probes = [Vec3f(x,0.0625,0.03125) for x in range(-1.5f0, 1.5f0; length=257)]
    points = to_device(probes)
    out = similar(points, Float32)
    for (center, scale) in ((Vec3f(0), 1.0f0), (Vec3f(0.25,0,0), 1.25f0))
        launch!(place_shell!, m.points, rest, center, scale)
        refit!(m)
        tape = Tape()
        batch_mesh_distances!(out, m, points; signed=:winding, tape)
        distances = Array(out)
        exact = [abs(norm(p-center)-scale*0.58f0)-scale*0.18f0 for p in probes]
        # Skip the narrow band where discretization can change the sign.
        far = abs.(exact) .> 0.01f0
        @assert sign.(distances[far]) == sign.(exact[far])
        @assert maximum(abs, distances-exact) < 0.01f0
        # The cavity and exterior are both outside the material.
        @assert distances[1] > 0 && distances[129] > 0 && distances[end] > 0
        @assert any(<(0), distances)

        # A rigid translation of the probes and all vertices changes no
        # distance. The reverse pass and each forward direction must agree.
        backward!(tape, out; seed=1)
        gp = gradient(tape, points)
        gv = gradient(tape, m.points)
        @assert norm(array_sum(gp)+array_sum(gv)) < 1e-4
        direction = Vec3f(1,0,0)
        simultaneous = jvp(tape, out, points=>direction, m.points=>direction)
        @assert maximum(abs, Array(simultaneous)) < 1e-5
        println("scale = ", scale, ", probes in shell = ", count(<(0), distances),
            ", maximum distance error = ", maximum(abs, distances-exact))
    end
end

classify_shell()
