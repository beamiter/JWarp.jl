# julia --project=. -t4 benchmarks/mesh_winding.jl [--cuda]
using JWarp
import KernelAbstractions
include("../examples/backend.jl")
include("sample_batch.jl")

@kernel function solid_angles!(out, mesh, points, accuracy)
    i = @index(Global, Linear)
    @inbounds out[i] = mesh_winding_number(mesh, points[i]; accuracy)
end

function mesh_winding(n=33, count=1025)
    radius = 0.675f0
    grid = range(-1.0f0, 1.0f0; length=n)
    field = to_device([norm(Vec3f(x,y,z))-radius for x in grid, y in grid, z in grid])
    vertices, faces = marching_cubes(field; lower=Vec3f(-1), upper=Vec3f(1))
    direct = Mesh(vertices, faces; builder=:morton)
    approx = Mesh(vertices, faces; builder=:morton, support_winding_number=true)
    backend = KernelAbstractions.get_backend(vertices)
    println("backend=", backend, "  triangles=", length(direct),
        "  bytes for moments=", sizeof(approx.winding))
    sample_batch(() -> refit!(direct), backend, "refit", 8)
    sample_batch(() -> refit!(approx), backend, "refit + moments", 8)

    # Keep every probe clear of the discretization band of the surface.
    directions = [normalize(Vec3f(sin(i),cos(31i),sin(7i))) for i in 1:count]
    for (name, r) in (("near", 1.08f0), ("far", 6.0f0))
        points = to_device([(isodd(i) ? r : inv(r))*radius*d for (i,d) in enumerate(directions)])
        out = similar(points, Float32)
        println(name, "  probes=", count)
        sample_batch(backend, "exact", 1) do
            launch!(solid_angles!, out, direct, points, Inf32)
        end
        reference = Array(out)
        @assert maximum(abs, reference .- iseven.(1:count)) < 1e-4
        for accuracy in (2.0f0, 4.0f0)
            sample_batch(backend, "accuracy $accuracy", 4) do
                launch!(solid_angles!, out, approx, points, accuracy)
            end
            result = Array(out)
            @assert (result .> 0.5) == iseven.(1:count)
            println("  max absolute error = ", maximum(abs, result - reference))
        end
        sample_batch(backend, "signed distance", 2) do
            batch_mesh_distances!(out, approx, points; signed=:winding)
        end
        @assert (Array(out) .< 0) == iseven.(1:count)
    end
end

println("Julia ", VERSION, "  KernelAbstractions ", pkgversion(KernelAbstractions),
    "  threads=", Threads.nthreads())
mesh_winding()
