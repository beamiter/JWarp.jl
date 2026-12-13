function _mesh_intersection_cases(to, ::Type{T}) where {T}
    V = Vec3{T}
    points = V[V(0), V(2, 0, 0), V(0, 2, 0), V(2, 2, 0),
        V(0.5, 0.5, -1), V(0.5, 0.5, 1), V(0.75, 0.5, 0)]
    faces = [(1, 2, 3), (2, 4, 3), (1, 3, 2), (5, 6, 7), (1, 2, 2)]
    labels = to(Int32[1, 1, 2, 1, -1])
    m = Mesh(to(points), to(faces); groups=labels)
    # First two triangles form a square. The third is a duplicate, the
    # fourth crosses both copies and the last is a collapsed triangle.
    counts = to(zeros(Int32, length(m)))
    @test count_mesh_intersections!(counts, m; sync=true) === counts
    @test Array(counts) == [2, 0, 1, 0, 0]
    @test sort(Array(mesh_intersections(m))) == [(1, 3), (1, 4), (3, 4)]
    @test Array(mesh_intersections(m; within_groups=true)) == [(1, 4)]
    count_mesh_intersections!(counts, m; within_groups=true)
    @test Array(counts) == [1, 0, 0, 0, 0]
    rebuild!(m; builder=:morton)
    @test sort(Array(mesh_intersections(m))) == [(1, 3), (1, 4), (3, 4)]

    other = Mesh(to(copy(points[5:7])), [(1, 2, 3), (3, 2, 1)]; groups=[1, 4])
    @test sort(Array(mesh_intersections(m, other))) ==
          [(1, 1), (1, 2), (3, 1), (3, 2), (4, 1), (4, 2)]
    @test sort(Array(mesh_intersections(other, m; within_groups=true))) == [(1, 1), (1, 4)]
    count_mesh_intersections!(counts, m, other; within_groups=true)
    @test Array(counts) == [1, 0, 0, 1, 0]
    copyto!(other.points, points[5:7] .+ Ref(V(0, 0, 3)))
    refit!(other)
    @test isempty(mesh_intersections(other, m))
    @test isempty(mesh_intersections(m, other))
    empty = Mesh(to(V[]), Int32[])
    @test isempty(mesh_intersections(m, empty))
    @test isempty(mesh_intersections(empty, m))
    @test_throws ArgumentError mesh_intersections(m, empty; within_groups=true)
    @test_throws ArgumentError mesh_intersections(m; tol=-1)
    @test_throws ArgumentError mesh_intersections(m; tol=Inf)
    @test_throws DimensionMismatch count_mesh_intersections!(counts, other, m)
    @test_throws ArgumentError count_mesh_intersections!(view(m.indices, 1:length(m)), m)
end

function test_mesh_intersections(to)
    @testset "Mesh intersection pairs ($T)" for T in (Float32, Float64)
        _mesh_intersection_cases(to, T)
    end
    @testset "BVH pairs against exhaustive traversal" begin
        # Every face has separate vertex IDs. Even coincident positions
        # count as contacts. Exclude collapsed faces in the same way as the
        # mesh queries and verify that no pair is duplicated or missed.
        corpus = _intersection_corpus(193)
        p = Vec3f[]
        for c in corpus
            append!(p, Vec3f.(c[1:3]))
        end
        a = Mesh(Vec3SoA(to(p)), Int32.(1:length(p)); builder=:morton)
        expected = Tuple{Int,Int}[]
        hist = zeros(Int64, length(a))
        for i in 1:length(a), j in (i+1):length(a)
            if intersect_tri_tri(corpus[i][1:3]..., corpus[j][1:3]..., 0)
                push!(expected, (i, j))
                hist[i]+=1
            end
        end
        @test !isempty(expected)
        counts = similar(a.indices, Int64, length(a))
        count_mesh_intersections!(counts, a; workgroupsize=32)
        @test Array(counts) == hist
        pairs = Array(mesh_intersections(a; workgroupsize=32))
        @test issorted(first.(pairs))
        @test sort(pairs) == expected
    end
end
