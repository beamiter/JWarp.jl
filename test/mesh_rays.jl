function test_mesh_rays(to)
    @testset "Differentiable ray outputs ($T)" for T in (Float32, Float64)
        V, U = Vec3{T}, Vec2{T}
        verts = [V(0), V(2, 0, 0.5), V(0, 2, -0.5)]
        mesh = Mesh(to(copy(verts)), [(1, 2, 3)])
        targets = [V(0.5, 0.5, 0), V(0.25, 0.75, -0.125), V(1, 0.25, 0.1875)]
        dirs0 = [V(0.5, -0.5, -2), V(0.25, 0, 1), V(0, 0, -0.5)]
        origin0 = targets .- T[1, 1.5, 0.5] .* dirs0
        # A miss outside the triangle and a hit beyond the cutoff.
        push!(origin0, V(3, 3, 1), V(0.5, 0.5, 4))
        push!(dirs0, V(0, 0, -1), V(0, 0, -1))
        origins, dirs = to(copy(origin0)), to(copy(dirs0))
        n = length(origins)
        depth, uv, normals = to(zeros(T, n)), to(fill(U(1), n)), similar(origins)
        tape = Tape(checkpoint_interval=3)
        @test batch_mesh_rays!(depth, mesh, origins, dirs; uv, normals, max_t=3, tape) === depth
        @test Array(depth) ≈ T[1, 1.5, 0.5, 3, 3]
        @test Array(uv) ≈ [U(0.5, 0.25), U(0.5, 0.125), U(0.375, 0.5), U(0), U(0)]
        normal = normalize(V(-1, 1, 4))
        @test Array(normals) ≈ [normal, normal, normal, V(0), V(0)]
        @test_throws ArgumentError batch_mesh_rays!(depth, mesh, origins, dirs; normals=origins)
        @test_throws ArgumentError batch_mesh_rays!(depth, mesh, origins, dirs; max_t=-1)
        @test_throws DimensionMismatch batch_mesh_rays!(depth, mesh, origins, dirs; uv=similar(uv, 1))

        # Solve the plane intersection as an independent dense linear system
        # for each known interior hit, then differentiate by central differences.
        dv = [V(0.1, 0.2, 0.5), V(0.1, -0.125, 0.25), V(-0.2, 0.3, -0.4)]
        dx = [V(i/32, 0.3, -i/8) for i in 1:n]
        dd = [V(i/16, -i/10, 0.25) for i in 1:n]
        function exact(s)
            a, b, c = verts .+ s .* dv
            t, coords, ns = fill(T(3), n), fill(zero(U), n), fill(zero(V), n)
            for i in 1:3
                d = dirs0[i] + s*dd[i]
                o = origin0[i] + s*dx[i]
                sol = Matrix(matrix_from_cols(a-c, b-c, -d)) \ collect(o-c)
                coords[i], t[i] = U(sol[1], sol[2]), sol[3]
                ns[i] = normalize(cross(b-a, c-a))
            end
            return (t, coords, ns)
        end
        h = cbrt(eps(T))
        lo, hi = exact(-h), exact(h)
        seeds = (origins=>to(dx), dirs=>to(dd), mesh.points=>to(dv))
        outputs = (depth, uv, normals)
        tangents = map(y -> Array(jvp(tape, y, seeds...)), outputs)
        for i in 1:3
            @test tangents[i] ≈ (hi[i] .- lo[i]) ./ (2h) atol=16h^2
        end
        weights = (T[1, -2, 0.5, 1, 1], fill(U(0.1, -0.2), n), fill(V(-0.3, 0.4, 1), n))
        backward!(tape, depth=>to(weights[1]), uv=>to(weights[2]), normals=>to(weights[3]))
        gradients = map(x -> Array(gradient(tape, x)), (origins, dirs, mesh.points))
        lhs = sum(dot(tangents[i], weights[i]) for i in 1:3)
        rhs = dot(gradients[1], dx) + dot(gradients[2], dd) + dot(gradients[3], dv)
        @test lhs ≈ rhs atol=64eps(T)
        @test sum(gradients[1])+sum(gradients[3]) ≈ V(0) atol=32eps(T)
        @test all(iszero, gradients[1][4:5]) && all(iszero, gradients[2][4:5])
        @test all(y -> all(iszero, Array(gradient(tape, y))), outputs)
        @test all(iszero, Array(jvp(tape, depth, origins=>normal, mesh.points=>normal)))
        # Exercise the smaller depth-only tape and high vertex contention.
        full = tape_bytes(tape)
        reset!(tape)
        batch_mesh_rays!(depth, mesh, origins, dirs; tape)
        @test tape_bytes(tape) < full
        @test isinf(Array(depth)[4])
        reset!(tape)
        nthreads = 1025
        z = V(0, 0, 1)
        plane = Mesh(to([V(0), V(1, 0, 0), V(0, 1, 0)]), [(1, 2, 3)])
        points = to(fill(V(0.25, 0.25, 3), nthreads))
        directions = to(fill(-2z, nthreads))
        t = similar(depth, nthreads)
        batch_mesh_rays!(t, plane, points, directions; tape)
        backward!(tape, t; seed=one(T))
        @test all(==(z/2), Array(gradient(tape, points)))
        @test all(==(3z/4), Array(gradient(tape, directions)))
        @test Array(gradient(tape, plane.points)) == -nthreads .* [z/4, z/8, z/8]
        @test all(==(T(0.75)), Array(jvp(tape, t, directions=>z)))
    end
end
