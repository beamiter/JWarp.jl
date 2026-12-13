function test_fem_topology(to)
    @testset "P1 connectivity and exterior integration ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        u, v, w = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        p = [V(0), u, u+v, v, (u+v)/2]
        cells = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
        ref = P1Space(p, cells; index_base=0)
        source = to(copy(cells))
        s = P1Space(to(copy(p)), source; index_base=0)
        fill!(source, (0, 0, 0))
        for field in (:cells, :starts, :incident, :offsets, :columns)
            @test Array(getproperty(s, field)) == getproperty(ref, field)
        end
        edges = fem_boundary(s)
        @test edges.points === s.points
        @test Array(edges.cells) == [(1, 2), (2, 3), (3, 4), (4, 1)]
        @test Array(fem_boundary_mask(s)) == Bool[1, 1, 1, 1, 0]
        @test_throws ArgumentError fem_boundary(edges)
        mass = fem_assemble(edges; diffusion=0, mass=1)
        expected = T[4 1 0 1 0; 1 4 1 0 0; 0 1 4 1 0; 1 0 1 4 0; 0 0 0 0 0]/6
        @test _fem_dense(mass) ≈ expected
        @test _fem_dense(fem_assemble(edges)) ≈ T[2 -1 0 -1 0; -1 2 -1 0 0;
            0 -1 2 -1 0; -1 0 -1 2 0; 0 0 0 0 0]
        @test sum(Array(mass.values)) ≈ T(4)
        g = similar(s.points, 4)
        fem_gradient!(g, edges, to(T[0, 2, 5, 3, 2.5]))
        @test Array(g) ≈ [2u, 3v, 2u, 3v]
        # Robin boundary conditions have an exact constant solution.
        rhs = mass*to(fill(T(3), 5))
        a = fem_assemble(s) + mass
        x = to(zeros(T, 5))
        @test cg!(x, a, rhs; tol=32eps(T)).converged
        @test Array(x) ≈ fill(T(3), 5)
        @test_throws ArgumentError P1Space(s.points, to([(0, 2, 3)]))
        @test_throws ArgumentError P1Space(s.points, to([(1, 2, 6)]))
        @test_throws ArgumentError P1Space(s.points, to([(UInt64(1), typemax(UInt64))]))
        repeated = P1Space(s.points, to([(1, 2, 2)]))
        @test_throws ArgumentError fem_boundary(repeated)
        @test_throws ArgumentError fem_boundary_mask(repeated)

        # Four positively oriented tetrahedra meet at an interior vertex.
        points = [V(0), u, v, w, (u+v+w)/4]
        tets = [(5, 2, 3, 4), (1, 5, 3, 4), (1, 2, 5, 4), (1, 2, 3, 5)]
        volume = P1Space(to(copy(points)), to(tets))
        surface = fem_boundary(volume)
        @test length(surface) == 4
        @test Array(fem_boundary_mask(volume)) == Bool[1, 1, 1, 1, 0]
        for (i, j, k) in Array(surface.cells)
            a, b, c = points[i], points[j], points[k]
            @test dot(cross(b-a, c-a), a-points[5]) > 0
        end
        @test sum(Array(fem_assemble(surface; diffusion=0, mass=1).values)) ≈ (3+sqrt(T(3)))/2
        @test all(iszero, Array(fem_boundary_mask(surface)))
        @test isempty(fem_boundary(surface).cells)
        empty = P1Space(to(V[]), to(NTuple{3,Int32}[]))
        @test isempty(fem_boundary_mask(empty))
        @test Array(fem_boundary(empty).offsets) == [1]

        # A partial final workgroup and many equivalent keys exercise stable
        # incidence ordering. The last vertex has no incident cells.
        pts = fill(V(0), 92)
        tris = [(i, i+1, i+11) for i in 1:80]
        append!(tris, [(i+1, i+12, i+11) for i in 1:79])
        orig = P1Space(pts, tris)
        built = P1Space(to(pts), to(tris))
        @test Array(built.incident) == orig.incident
        @test Array(built.offsets) == orig.offsets
        @test Array(built.columns) == orig.columns
        @test Array(fem_boundary(built).cells) == fem_boundary(orig).cells
        @test !last(Array(fem_boundary_mask(built)))
    end
end
