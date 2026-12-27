import Random

@kernel function _sample_winding!(out, m, probes, groups, thresholds)
    i = @index(Global, Linear)
    @inbounds begin
        p = probes[i]
        T = eltype(probes[i])
        root = groups === nothing ? Int32(-1) : mesh_get_group_root(m, groups[i])
        scoped = groups === nothing ? m : JWarp._scoped_mesh(m, root)
        approx, err = JWarp._winding_estimate(scoped, p, T(2))
        exact = mesh_winding_number(scoped, p; accuracy=Inf)
        tighter = groups === nothing ? mesh_winding_number(m, p; accuracy=6) :
            mesh_winding_number(m, p, root; accuracy=6)
        q = mesh_query_point_sign_winding_number(scoped, p, T(Inf), 2, thresholds[i])
        out[i] = (approx, err, exact, tighter, q.sign)
    end
end

function _get_winding(to, m, probes, thresholds; groups=nothing)
    T = eltype(first(probes))
    out = similar(m.indices, NTuple{5,T}, length(probes))
    launch!(_sample_winding!, out, m, to(probes), isnothing(groups) ? nothing : to(groups), to(thresholds))
    return Array(out)
end

function _winding_sheet(::Type{T}, n, size=one(T)) where {T}
    V = Vec3{T}
    points = V[size*V(2i/n-1, 2j/n-1, 0) for j in 0:n for i in 0:n]
    faces = NTuple{3,Int}[]
    for j in 0:n-1, i in 0:n-1
        a = 1+i+(n+1)*j
        push!(faces, (a, a+1, a+n+2), (a, a+n+2, a+n+1))
    end
    return points, faces
end

function _winding_sheet_test(to::F, ::Type{T}) where {F,T}
    V = Vec3{T}
    # For a square of half width a and an axial probe at positive height
    # h, the solid angle is -4 atan(a² / (h*sqrt(h² + 2a²))).
    heights = T[0.01, 0.21, 0.51, 1, 4, 8, 24]
    expected = T[-atan(inv(h*sqrt(h*h+2)))/pi for h in Float64.(heights)]
    scales = T === Float32 ? T[1e-24, 1, 1e24] : T[1e-180, 1, 1e180]
    for s in scales
        points, faces = _winding_sheet(T, 9, s)
        m = Mesh(to(points), faces; builder=:morton, support_winding_number=true)
        storage = m.winding
        @test length(storage) == length(faces)-1
        @test sizeof(eltype(storage)) == 21sizeof(T)
        probes = V[V(0, 0, h*s) for h in heights]
        results = _get_winding(to, m, probes, expected .- T(3e-5))
        for (i, (w, error, exact, tighter, sign)) in enumerate(results)
            @test isfinite(w) && isfinite(error)
            @test abs(exact - expected[i]) <= 64eps(T)
            @test abs(w-exact) <= error + 64eps(T)
            @test abs(tighter-exact) <= 1e-4
            @test sign == -one(T)
        end
        # The whole root is accepted at height 4. Using the second moments
        # improves the point-area estimate by more than an order of magnitude.
        approx, err, exact = results[5]
        @test err > 0
        @test abs(approx-exact) < abs(-1/(16pi)-exact)/10
        @test abs(approx-exact) > 1e-6
        # Deliberately put the threshold between the two estimates. Both
        # signs must follow the direct sum when the expansion is ambiguous.
        midpoint = (approx+exact)/2
        thresholds = T[midpoint, exact-T(2e-6), exact+T(2e-6)]
        classified = _get_winding(to, m, fill(probes[5], 3), thresholds)
        @test last.(classified) == ifelse.(exact .> thresholds, -one(T), one(T))

        # Invert the sheet without changing the triangle index buffers.
        reflected = [V(-p.x,p.y,p.z) for p in points]
        copyto!(m.points, reflected)
        @test refit!(m; workgroupsize=64, sync=true) === m
        r = _get_winding(to, m, probes, zeros(T, length(probes)))
        @test getindex.(r, 3) ≈ -expected atol=64eps(T)
        @test getindex.(r, 1) ≈ -getindex.(results, 1) atol=64eps(T)
        @test last.(r) == fill(-one(T), length(probes))
        @test rebuild!(m; builder=:median, sync=true) === m
        @test m.winding === storage
        r = _get_winding(to, m, probes, zeros(T, length(probes)))
        @test getindex.(r, 3) ≈ -expected atol=64eps(T)
        @test all(abs(t[1]-t[3]) <= t[2] + 64eps(T) for t in r)
    end
end

function _winding_group_test(to::F, ::Type{T}) where {F,T}
    V = Vec3{T}
    # Unequal group sizes cut through different internal nodes. Their
    # geometry overlaps and their opposite orientations must never mix.
    points, faces = _winding_sheet(T, 7)
    faces = [faces; reverse.(faces); faces[1:9]]
    labels = [fill(Int32(-3),98); fill(Int32(17),98); fill(typemax(Int32),9)]
    order = Random.randperm(Random.Xoshiro(15),length(faces))
    m = Mesh(to(points), faces[order]; groups=to(labels[order]),
        support_winding_number=true, builder=:morton)
    probes = repeat(V[V(0,0,0.1), V(0.5,-0.5,4), V(0,0,100)], 2)
    groups = Int32[-3, -3, -3, 17, 17, 17]
    for builder in (:median, :morton)
        rebuild!(m; builder)
        results = _get_winding(to, m, probes, zeros(T,6); groups)
        @test last.(results) == [1,1,1,-1,-1,-1]
        for (i,(w,error,exact,tighter,_)) in enumerate(results)
            sign = i <= 3 ? -1 : 1
            @test sign*w > 0
            @test sign*tighter > 0
            @test abs(w-exact) <= error + 64eps(T)
        end
        @test getindex.(results[1:3],3) ≈ -getindex.(results[4:6],3) atol=64eps(T)
    end
end

function test_mesh_winding(to)
    @testset "Hierarchical solid angles ($T)" for T in (Float32, Float64)
        _winding_sheet_test(to, T)
        _winding_group_test(to, T)
        V = Vec3{T}
        points, faces = _winding_sheet(T, 1)
        for f in (NTuple{3,Int}[], faces[1:1], fill((1,1,1), 5))
            m = Mesh(to(points), f; support_winding_number=true)
            refit!(m)
            h = JWarp.Adapt.adapt(Array, m)
            @test mesh_winding_number(h, V(1)) == mesh_winding_number(Mesh(points, f), V(1))
        end
        ordinary = Mesh(points, faces)
        @test ordinary.winding === nothing
        @test mesh_winding_number(ordinary, V(3)) ==
            mesh_winding_number(ordinary, V(3); accuracy=Inf)
        rng = Random.Xoshiro(4)
        vertices = [V(rand(rng, 3)...) for _ in 1:3*97]
        mesh = Mesh(to(vertices), 1:length(vertices); builder=:morton, support_winding_number=true)
        probes = [V(0.5) + T(1+i/50)*normalize(V(randn(rng,3)...)) for i in 1:257]
        result = _get_winding(to, mesh, probes, zeros(T, length(probes)))
        @test all(t -> abs(t[1]-t[3]) <= t[2] + 64eps(T), result)
        @test all(t -> t[5] == (t[3] > 0 ? -1 : 1), result)
    end
    _test_batched_signs(to)
end

function _test_batched_signs(to::F) where {F}
    @testset "Batch sign methods and fixed signs in derivatives" begin
        x, y, z = Vec3f(1,0,0), Vec3f(0,1,0), Vec3f(0,0,1)
        vertices = to([Vec3f(0),x,y,z])
        m = Mesh(vertices, [(1,3,2),(1,2,4),(1,4,3),(2,3,4)];
            groups=fill(-8,4), support_winding_number=true)
        p = to([Vec3f(0.25,0.25,0.0625), Vec3f(0.25,0.25,-0.125),
            Vec3f(0.25,0.25,0.0625), Vec3f(2,2,2)])
        groups = to(Int32[-8, -8, 10, -8])
        out = similar(vertices, Float32, 4)
        hits = similar(vertices, MeshQueryPoint{Float32}, 4)
        for options in ((; signed=:winding, accuracy=2, threshold=0.75),
            (; signed=:parity, n_sample=5, perturbation_scale=0.2),
            (; signed=:normal, epsilon=0.001))
            batch_mesh_points!(hits, m, p; groups, max_dist=1, options...)
            @test getproperty.(Array(hits), :result) == [true, true, false, false]
            @test getproperty.(Array(hits)[1:2], :sign) == [-1, 1]
            tape = Tape()
            batch_mesh_distances!(out, m, p; groups, max_dist=1, tape, options...)
            @test Array(out) ≈ Float32[-0.0625, 0.125, 1, 1]
            backward!(tape, out; seed=1)
            @test Array(gradient(tape, p)) ≈ [-z,-z,zero(z),zero(z)]
            @test sum(Array(gradient(tape, vertices))) ≈ 2z
            @test Array(jvp(tape, out, p=>z)) == Float32[-1,-1,0,0]
        end
        fill!(out, 9.0f0)
        for options in ((; signed=:unknown), (; signed=:winding, accuracy=-2),
            (; signed=:winding, threshold=NaN), (; signed=:parity, n_sample=0),
            (; signed=:parity, perturbation_scale=Inf), (; signed=:normal, epsilon=-0.01))
            @test_throws ArgumentError batch_mesh_points!(hits, m, p; options...)
            @test_throws ArgumentError batch_mesh_distances!(out, m, p; options...)
        end
        @test Array(out) == fill(9.0f0, 4)
    end
end
