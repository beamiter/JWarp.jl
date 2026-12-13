# A recording can mix packed arrays, SoA vectors and individual scalar
# component arrays. No compiler-based AD or GPU scalar indexing is needed.
_soa(to, input) = Vec3SoA(to(input))

function _test_soa_reductions(to, ::Type{T}) where {T}
    V = Vec3{T}
    values = V[V(1, 2, 3), V(2, 1, -1), V(3, 0, 1), V(1, 1, 1)]
    x = _soa(to, values)
    y = _soa(to, zeros(V, 4))
    z = _soa(to, zeros(V, 1))
    loss = to(zeros(T, 1))
    t = Tape(checkpoint_interval=3)
    record!(t) do
        array_scan!(y, x)
        array_inner!(loss, y, y)
        array_sum!(z, y)
    end
    partial = accumulate(+, values)
    @test length(t) == 3
    @test tape_bytes(t) == sizeof(values)
    @test Array(y) == partial && only(Array(z)) == sum(partial)
    @test only(Array(loss)) == sum(length_sq, partial)
    d = V(1, 2, -1)
    backward!(t, loss=>1, z=>d)
    expected = [sum(v -> 2v+d, partial[i:end]) for i in eachindex(partial)]
    g = gradient(t, x)
    @test g isa Vec3SoA && g.x === gradient(t, x.x)
    @test Array(g) == expected
    @test all(iszero, Array(gradient(t, y)))
    @test all(iszero, Array(gradient(t, z)))
    @test only(Array(jvp(t, z, x=>d))) == 10d
    @test only(Array(jvp(t, loss, x.x=>1))) == sum(i -> 2i*partial[i].x, eachindex(partial))
    @test_throws ArgumentError backward!(t, z=>d, z.x=>one(T))
    reset!(t)
    array_scan!(x, x; inclusive=false, tape=t)
    @test Array(x) == [zero(V), partial[1:(end-1)]...]
    backward!(t, x; seed=_soa(to, values))
    @test Array(gradient(t, x)) == [sum(values[(i+1):end]; init=zero(V)) for i in 1:4]
    @test Array(jvp(t, x, x=>d)) == [i*d for i in 0:3]

    # One-dimensional seeds broadcast over trailing dimensions of packed inputs.
    reset!(t)
    a = to(reshape(copy(values), 2, 2))
    b = _soa(to, zeros(V, 2))
    array_sum!(b, a; tape=t)
    backward!(t, b; seed=to(values[1:2]))
    @test Array(gradient(t, a)) == repeat(values[1:2], 1, 2)
    @test Array(jvp(t, b, a=>d)) == fill(2d, 2)
    # A recorded view is still rejected, including when nested in a SoA.
    invalid = Vec3SoA(view(x.x, 1:2:3), to(zeros(T, 2)), to(zeros(T, 2)))
    @test_throws ArgumentError array_sum!(z, invalid; tape=t)
end

function _test_soa_geometry(to, ::Type{T}) where {T}
    V = Vec3{T}
    ex, ey, ez = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
    coords = [zero(V), ex, ey]
    verts = _soa(to, coords)
    mesh = Mesh(verts, [(1, 2, 3)])
    # Keep the ray origins and query points identical across two operations.
    n = 65
    p = _soa(to, fill(V(0.25, 0.25, 2), n))
    dirs = _soa(to, fill(-ez, n))
    normals = _soa(to, zeros(V, n))
    d, depth = to(zeros(T, n)), to(zeros(T, n))
    t = Tape()
    record!(t) do
        batch_mesh_distances!(d, mesh, p; signed=false)
        batch_mesh_rays!(depth, mesh, p, dirs; normals)
    end
    @test Array(d) == Array(depth) == fill(T(2), n)
    @test Array(normals) == fill(ez, n)
    backward!(t, d=>1, depth=>1, normals=>ez)
    @test Array(gradient(t, p)) == fill(2ez, n)
    @test Array(gradient(t, dirs)) == fill(2ez, n)
    @test Array(gradient(t, verts)) == [-n*ez, -n*ez/2, -n*ez/2]
    @test Array(jvp(t, d, verts.z=>1, p=>ez)) == zeros(T, n)
    @test Array(jvp(t, depth, dirs=>ez)) == fill(T(2), n)
    @test Array(jvp(t, normals, verts=>_soa(to, [zero(V), ez, zero(V)]))) == fill(-ex, n)

    reset!(t)
    field = to(T[0, 1, 2])
    s = P1Space(verts, [(1, 2, 3)])
    grad = _soa(to, zeros(V, 1))
    fem_gradient!(grad, s, field; tape=t)
    @test tape_bytes(t) == sizeof(coords)+sizeof(field)
    backward!(t, grad; seed=ex)
    @test Array(gradient(t, field)) == [-1, 1, 0]
    @test Array(gradient(t, verts)) == [V(1, 2, 0), V(-1, -2, 0), zero(V)]
    @test only(Array(jvp(t, grad, field=>field))) == V(1, 2, 0)
    reset!(t)
    a = fem_assemble(s; diffusion=0, mass=1, tape=t)
    @test tape_bytes(t) == sizeof(coords)
    backward!(t, a.values; seed=1)
    @test Array(gradient(t, verts)) ≈ [-(ex+ey)/2, ex/2, ey/2]
    @test sum(Array(jvp(t, a.values, verts=>verts))) ≈ one(T)
end

function _test_soa_operators(to, ::Type{T}) where {T}
    V, I = Vec3{T}, one(Mat33{T})
    t = Tape()
    a = bsr_diag(to([2I, 4I]))
    initial = [V(1, 2, -3), V(4, 5, 6)]
    x, y, z = _soa(to, initial), _soa(to, zeros(V, 2)), _soa(to, zeros(V, 2))
    record!(t) do
        bsr_mv!(y, a, x)
        solve_spd!(z, a, y; jacobi=true)
    end
    @test Array(z) ≈ initial
    backward!(t, z; seed=x)
    @test Array(gradient(t, x)) ≈ initial
    @test all(iszero, Array(gradient(t, a.values)))
    @test Array(jvp(t, z, x=>x)) ≈ initial

    reset!(t)
    probes = _soa(to, [V(0.5), V(1.5)])
    vol = Volume([(0, 0, 0)], to([V(8, 16, 24)]))
    batch_volume_sample!(z, vol, probes; tape=t)
    @test Array(z) == [V(1, 2, 3), V(0)]
    backward!(t, z; seed=V(1))
    @test Array(gradient(t, probes)) ≈ [V(-12), V(0)]
    @test Array(jvp(t, z, probes.x=>1)) ≈ [V(-2, -4, -6), V(0)]

    if T == Float32
        reset!(t)
        tex = Texture(to(reshape(T.(0:7), 2, 2, 2)))
        sample = to(zeros(T, 2))
        batch_texture_sample!(sample, tex, probes; tape=t)
        backward!(t, sample; seed=1)
        @test Array(gradient(t, probes)) == [V(2, 4, 8), V(0)]
        @test Array(jvp(t, sample, probes=>V(1))) == T[14, 0]
    end
end

function test_soa_ad(to)
    @testset "SoA operator derivatives ($T)" for T in (Float32, Float64)
        _test_soa_reductions(to, T)
        _test_soa_geometry(to, T)
        _test_soa_operators(to, T)
    end
end
