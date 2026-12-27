function test_isosurface_volume(to)
    @testset "Sparse volume surfaces ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        origin = V(2, 1, -3)
        basis = matrix_from_cols(V(-1,0,0), V(0.5,2,0), V(0,0.5,3))
        active = [(-3,-1,0), (-2,-1,0), (-2,0,0), (2,0,0), (2,0,1)]
        x = T[-0.75,-1.5,0.5,-0.5,-1]
        data = to(x)
        bg = T(1.25)
        background = to([bg])
        layout = IndexVolume(to(active); precision=T, origin, basis)
        sparse = volume_field(layout, data; background)
        grid = SparseCellGrid(layout)
        # Reconstruct the same finite support with a one-node halo. There are
        # two connected components separated by several unallocated voxels.
        halo = fill(bg, 8, 4, 4)
        offsets = [CartesianIndex(p .+ (5,3,2)) for p in active]
        halo[offsets] .= x
        dense = Volume(to(halo); index_origin=(-4,-2,-1), origin, basis)
        threshold = T(0.125)
        ts, td = Tape(), Tape()
        surface = sparse_marching_cubes(sparse; threshold, tape=ts)
        ref = marching_cubes(dense; threshold, tape=td)
        @test length(ts) == 2
        verts, indices = Array(surface.verts), Array(surface.indices)
        @test verts ≈ Array(ref.verts)
        @test indices == Array(ref.indices)
        @test Array(sparse_marching_cubes(dense; threshold).indices) == indices
        edges = iso_incidence(verts, indices, 3)
        @test all(==(2), values(edges))
        @test length(verts)-length(edges)+length(indices)÷3 == 4
        faces = reinterpret(NTuple{3,Int32}, indices)
        @test sum(dot(verts[i], cross(verts[j], verts[k])) for (i,j,k) in faces) > 0

        cells = sort!(unique([a .- d for a in active for d in SPARSE_CELL_OFFSETS]))
        @test length(grid) == length(cells)
        prepared = sparse_marching_cubes_from_cells(grid, sparse; threshold)
        subset = sparse_marching_cubes_from_cells(cells, dense; threshold)
        @test Array(prepared.verts) == Array(subset.verts) == verts
        @test Array(prepared.indices) == Array(subset.indices) == indices
        @test_throws ArgumentError sparse_marching_cubes_from_cells(grid, Volume(to(halo)))
        @test_throws ArgumentError SparseCellGrid(dense)
        @test_throws ArgumentError sparse_marching_cubes(sparse; threshold=Inf)

        seed = to([V(i%7-3, i%9-4, i%11-5)/8 for i in eachindex(verts)])
        backward!(ts, surface.verts; seed)
        backward!(td, ref.verts; seed)
        df = Array(gradient(td, dense.data))
        @test Array(gradient(ts, data)) ≈ df[offsets]
        df[offsets] .= zero(T)
        @test only(Array(gradient(ts, background))) ≈ sum(df)
        direction = T[0.75,0.25,-0.125,0.5,-0.75]
        dbg = T(0.375)
        dense_seed = fill(dbg, size(halo))
        dense_seed[offsets] .= direction
        velocity = Array(jvp(ts, surface.verts, data=>to(direction), background=>dbg))
        @test velocity ≈ Array(jvp(td, ref.verts, dense.data=>to(dense_seed)))

        function perturb(h)
            perturbed = volume_field(layout, to(x .+ h .* direction); background=bg+h*dbg)
            return Array(sparse_marching_cubes_from_cells(grid, perturbed; threshold).verts)
        end
        h = T === Float32 ? T(2^-8) : T(2^-16)
        tol = T === Float32 ? 7e-4 : 3e-9
        @test velocity ≈ (perturb(h) - perturb(-h))/(2h) rtol=tol

        emptyvol = Volume(NTuple{3,Int}[], to(T[]))
        @test isempty(sparse_marching_cubes(emptyvol).verts)
        for endpoint in (typemin(Int32), typemax(Int32))
            invalid = Volume([(Int(endpoint),0,0)], to(T[-1]))
            @test_throws ArgumentError SparseCellGrid(invalid)
        end
    end
    @test_throws ArgumentError sparse_marching_cubes(Volume([(0,0,0)], to(Int32[1])))
end
