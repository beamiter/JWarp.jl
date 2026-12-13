function test_mesh_distance(to)
    @testset "Mesh distance derivatives ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        verts = [V(0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)]
        faces = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
        host = Mesh(verts, faces)
        mesh = Mesh(to(copy(verts)), faces)
        z = V(0, 0, 1)
        p0 = [V(0.25, 0.25, -0.5), V(0.125, 0.25, 0.0625), V(-1, 0.25, -0.5), V(2), V(0)]
        p = to(copy(p0))
        out = to(zeros(T, length(p)))
        @test mesh_sdf(host, p0[2]) == -T(0.0625)
        @test mesh_sdf_gradient(host, p0[2]) == -z
        @test mesh_sdf_gradient(host, p0[5]) == V(0)
        @test mesh_sdf(host, p0[4], 1) == one(T)
        @test_throws ArgumentError batch_mesh_distances!(out, mesh, p; max_dist=-1)
        tape = Tape(checkpoint_interval=3)
        loss = to(T[0])
        record!(tape) do
            batch_mesh_distances!(out, mesh, p; max_dist=2)
            array_sum!(loss, out)
        end
        @test Array(out) ≈ T[0.5, -0.0625, sqrt(1.25), 2, 0]
        @test tape_bytes(tape) > 0
        backward!(tape, loss)
        dp = Array(gradient(tape, p))
        dv = Array(gradient(tape, mesh.points))
        @test dp ≈ [-z, -z, normalize(V(-1, 0, -0.5)), V(0), V(0)]
        @test sum(dp)+sum(dv) ≈ V(0) atol=8eps(T)
        # Exclude the exact surface point from finite differences. On the
        # surface, a zero derivative is chosen explicitly.
        h = cbrt(eps(T))
        pert = [V(0.2, 0.5, 0.3), V(1, -0.25, 0.5), V(-1, 0, 0.25), V(0), V(0)]
        vert = [V(0.2, 0.1, 1), V(0.1, 0.2, 0), V(0, 0, 1), V(-1, 1, 0.5)]
        function value(s)
            m = Mesh(verts .+ s .* vert, faces)
            return sum(mesh_sdf(m, p0[i]+s*pert[i], 2) for i in 1:4)
        end
        directional = only(Array(jvp(tape, loss, p=>to(pert), mesh.points=>to(vert))))
        @test directional ≈ (value(h)-value(-h))/(2h) atol=16h^2
        @test directional ≈ sum(dot.(dp, pert))+sum(dot.(dv, vert)) atol=16eps(T)
        @test Array(p) == p0 && Array(mesh.points) == verts
        # Many threads contribute to the same three vertices.
        reset!(tape)
        n = 2051
        repeated = to(fill(first(p0), n))
        distances = similar(out, n)
        batch_mesh_distances!(distances, mesh, repeated; signed=false, tape)
        backward!(tape, distances; seed=one(T))
        @test all(==(-z), Array(gradient(tape, repeated)))
        @test Array(gradient(tape, mesh.points)) == n .* [z/2, z/4, z/4, V(0)]
        @test all(iszero, Array(jvp(tape, distances, repeated=>z, mesh.points=>z)))
        batch_mesh_distances!(out, mesh, p; signed=false)
        @test Array(out) ≈ abs.([mesh_sdf(host, q) for q in p0])
    end
end
