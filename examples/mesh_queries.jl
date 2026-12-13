# Probe a moving triangle surface from above, then reconstruct hit positions
# and interpolate the surface velocity at the same barycentric coordinates.
using JWarp
include("backend.jl")

@kernel function sample_surface!(samples, mesh, rays)
    i = @index(Global, Linear)
    @inbounds begin
        hit = rays[i]
        if hit.result
            p = mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            v = mesh_eval_velocity(mesh, hit.face, hit.u, hit.v)
            samples[i] = (p, v)
        else
            samples[i] = (zero(Vec3f), zero(Vec3f))
        end
    end
end

function probe_surface(n=32)
    points = [Vec3f(i/n, j/n, 0) for i in 0:n, j in 0:n]
    velocities = [Vec3f(0, 0, p.x+p.y) for p in vec(points)]
    faces = NTuple{3,Int}[]
    for j in 1:n, i in 1:n
        a = i + (j-1)*(n+1)
        b, c, d = a+1, a+n+1, a+n+2
        push!(faces, (a, b, c), (b, d, c))
    end
    mesh = Mesh(to_device(vec(points)), faces; velocities=to_device(velocities))
    origins = to_device([Vec3f((i-0.25)/n, (i-0.5)/n, 2) for i in 1:n])
    directions = to_device(fill(Vec3f(0, 0, -1), n))
    hits = similar(origins, MeshQueryRay{Float32})
    samples = similar(origins, Tuple{Vec3f,Vec3f})
    for time in (0.0f0, 0.5f0)
        if time > 0
            mesh.points .+= time .* mesh.velocities
            refit!(mesh)
        end
        batch_mesh_rays!(hits, mesh, origins, directions)
        launch!(sample_surface!, samples, mesh, hits; sync=true)
        @assert all(h -> h.result && h.sign > 0, Array(hits))
        for (p, v) in Array(samples)
            @assert isapprox(p.x+p.y, v.z; atol=1.0f-5)
            @assert isapprox(p.z, time*v.z; atol=1.0f-5)
        end
        println("time = ", time, "   first hit and velocity = ", first(Array(samples)))
    end
end

probe_surface()
