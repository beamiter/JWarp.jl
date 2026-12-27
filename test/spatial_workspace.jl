function test_spatial_workspace(to::F) where {F}
    @testset "Morton rebuild scratch and rollback ($T)" for T in (Float32,Float64)
        _test_spatial_workspace(to, T)
    end
    @testset "Shared spatial input lengths" begin
        _test_spatial_lengths(to)
    end
end

function _test_spatial_lengths(to::F) where {F}
    verts = Vec3f[Vec3f(0), Vec3f(1,0,0), Vec3f(0,1,0), Vec3f(0,0,1)]
    faces = Int32[1,2,3,1,4,2]
    m = Mesh(to(copy(verts)), faces; velocities=to(copy(verts)), support_winding_number=true)
    w = BVHRebuildWorkspace(m)
    nodes, moments = Array(m.bvh.nodes), Array(m.winding)
    # Even nonchecking rebuilds must reject bad references before touching points.
    copyto!(m.indices, Int32[1,2,0,5,4,2])
    rebuild!(m,w; check=false)
    @test Array(w.status) == [2]
    @test Array(m.bvh.nodes) == nodes && Array(m.winding) == moments
    @test_throws ArgumentError rebuild!(m,w)
    copyto!(m.indices, faces)
    @test rebuild!(m,w; sync=true) === m
    @test Array(w.status) == [0]

    # Exercise shared resizing on ordinary vectors, including after adaptation.
    h = JWarp.Adapt.adapt(Array, m)
    @test Mesh(h.points, h.indices, h.velocities, h.bvh).winding === nothing
    @test Mesh(h.points, h.indices, h.velocities, h.bvh, h.winding) === h
    scratch = BVHRebuildWorkspace(h)
    for data in (h.points, h.velocities, h.indices, h.winding)
        last = pop!(data)
        @test_throws DimensionMismatch refit!(h)
        @test_throws DimensionMismatch rebuild!(h)
        @test_throws DimensionMismatch rebuild!(h,scratch; check=false)
        @test_throws DimensionMismatch batch_mesh_points!(Vector{MeshQueryPoint{Float32}}(undef,4),h,verts)
        push!(data,last)
    end
    @test refit!(h) === h
    labels = Int32[1,1,2,2]
    g = HashGrid(verts, 1; groups=labels)
    tmp = HashGridWorkspace(g)
    counts = fill(Int32(-1),4)
    candidates = hash_grid_query(g, Vec3f(0), 2, Int32(2))
    pop!(labels)
    @test isempty(candidates)
    @test_throws DimensionMismatch rebuild!(g,verts)
    @test_throws DimensionMismatch rebuild!(g,tmp,verts)
    @test_throws DimensionMismatch count_neighbors!(counts,g,verts,1)
    @test counts == fill(-1,4)
    push!(labels,2)
    @test count_neighbors!(counts,g,verts,1) == [1,1,0,0]
    soa = Vec3SoA(verts)
    other = Mesh(soa,faces)
    pop!(soa.z)
    @test_throws DimensionMismatch refit!(other)
    @test_throws DimensionMismatch rebuild!(g,tmp,soa)
    @test_throws DimensionMismatch count_neighbors!(counts,g,soa,1)
end

function _test_spatial_workspace(to::F, ::Type{T}) where {F,T}
    V = Vec3{T}
    for n in (0,1,255,256,257,773)
        old = V[V(i,0,0) for i in 1:n]
        new = V[V(i%7,(3i)%17,(i%13)) for i in 1:n]
        lo, hi = to(new), to(new .+ Ref(V(1)))
        bounds = to(AABB{T}[AABB(p,p+V(1)) for p in new])
        grid = HashGrid(to(old), T(0.5); dims=(7,5,3))
        scratch = HashGridWorkspace(grid)
        @test rebuild!(grid, scratch, lo; sync=true) === grid
        check = HashGrid(lo, T(0.5); dims=(7,5,3))
        for field in (:keys,:cells,:starts,:stops)
            @test Array(getfield(grid,field)) == Array(getfield(check,field))
        end
        for grouped in (false,true)
            labels = grouped ? to(Int32[isodd(i) ? -3 : i%5 for i in 1:n]) : nothing
            tree = BVH(to(old), to(old); groups=labels, builder=:median)
            nodes = tree.nodes
            w = BVHRebuildWorkspace(tree)
            @test rebuild!(tree, w, lo, hi; sync=true) === tree
            @test Array(w.status) == [0]
            ref = BVH(bounds; groups=labels, builder=:morton)
            @test Array(nodes) == Array(ref.nodes)
            @test rebuild!(tree, w, bounds; check=false) === tree
            @test tree.nodes === nodes && Array(nodes) == Array(ref.nodes)
            n > 0 && @test_throws ArgumentError rebuild!(tree, w, w.boxes)
            if n > 1
                invalid = Array(bounds)
                invalid[2] = AABB(V(1),V(0))
                invalid[n] = AABB(V(NaN),V(0))
                @test_throws ArgumentError rebuild!(tree, w, to(invalid))
                @test Array(w.status) == [2]
                rebuild!(tree, w, to(invalid); check=false)
                @test Array(w.status) == [2] && Array(nodes) == Array(ref.nodes)
                @test_throws DimensionMismatch rebuild!(tree,w,to(old[1:end-1]),hi)
                rebuild!(tree, w, to(old), to(old); check=false)
                @test Array(w.status) == [0]
                @test Array(nodes) == Array(BVH(to(old), to(old); groups=labels, builder=:morton).nodes)
            end
        end
    end

    # A failed mesh rebuild leaves both internal tables unchanged.
    vertices = [V(0),V(1,0,0),V(0,1,0),V(0,0,1)]
    faces = [(1,3,2),(1,2,4),(1,4,3),(2,3,4)]
    m = Mesh(to(copy(vertices)), faces; builder=:morton, support_winding_number=true)
    w = BVHRebuildWorkspace(m)
    expected_nodes, expected_moments = Array(m.bvh.nodes), Array(m.winding)
    broken = copy(vertices)
    broken[1] = V(NaN,0,0)
    copyto!(m.points, broken)
    @test_throws ArgumentError rebuild!(m,w)
    rebuild!(m,w; check=false)
    @test Array(w.status) == [3]
    @test Array(m.bvh.nodes) == expected_nodes && Array(m.winding) == expected_moments
    moved = [2p+V(1) for p in vertices]
    copyto!(m.points,moved)
    @test rebuild!(m,w; sync=true) === m
    @test Array(w.status) == [0]
    ref = Mesh(to(moved), faces; builder=:morton, support_winding_number=true)
    @test Array(m.bvh.nodes) == Array(ref.bvh.nodes)
    @test Array(m.winding) == Array(ref.winding)
    other = Mesh(to(vertices), faces; groups=1:4)
    @test_throws ArgumentError rebuild!(other,w)
    other = Mesh(to(vertices), faces[1:3])
    @test_throws DimensionMismatch rebuild!(other,w)
    grid = HashGrid(to(vertices),T(1))
    @test_throws DimensionMismatch rebuild!(grid, HashGridWorkspace(HashGrid(to(V[]),T(1))), to(vertices))
end
