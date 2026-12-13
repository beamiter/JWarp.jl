import Random

# Independent separating-axis reference. On this integer lattice all dot
# and cross products used by the reference are exact in Float64. Project
# every vertex explicitly, including the eight corners of a box.
function _separated(axis, a, b)
    lo, hi = extrema(x -> dot(axis, x), a)
    left, right = extrema(x -> dot(axis, x), b)
    return max(lo, left)>min(hi, right)
end

function _hulls_intersect(a, b, edges_a, edges_b, normals)
    any(n -> _separated(n, a, b), normals) && return false
    for e in edges_a, f in edges_b
        _separated(cross(e, f), a, b) && return false
    end
    # Extra in-plane axes distinguish disjoint coplanar polygons.
    for n in normals, e in (edges_a..., edges_b...)
        _separated(cross(n, e), a, b) && return false
    end
    return true
end

function _intersection_reference(vertices)
    a, b, c, p, q, r, lo, hi = vertices
    box = [Vec3d(x, y, z) for x in (lo.x, hi.x), y in (lo.y, hi.y), z in (lo.z, hi.z)]
    axes = (Vec3d(1, 0, 0), Vec3d(0, 1, 0), Vec3d(0, 0, 1))
    e = (b-a, c-b, a-c)
    f = (q-p, r-q, p-r)
    n, m = cross(e[1], e[2]), cross(f[1], f[2])
    boxes = all(i -> min(a[i], b[i])<=hi[i] && max(a[i], b[i])>=lo[i], 1:3)
    sb = _hulls_intersect((a, b), box, (e[1],), axes, axes)
    tb = _hulls_intersect((a, b, c), box, e, axes, (axes..., n))
    st = !iszero(n) && _hulls_intersect((a, b, c), (p, q), e, (f[1],), (n,))
    tt = !iszero(n) && !iszero(m) && _hulls_intersect((a, b, c), (p, q, r), e, f, (n, m))
    return boxes, sb, tb, st, tt
end

function _intersection_values(vertices)
    a, b, c, p, q, r, lo, hi = vertices
    return (intersect_aabb_aabb(min.(a, b), max.(a, b), lo, hi),
        intersect_seg_aabb(a, b, lo, hi), intersect_tri_aabb(a, b, c, lo, hi),
        intersect_seg_tri(p, q, a, b, c), intersect_tri_tri(a, b, c, p, q, r))
end

@kernel function intersection_values!(out, cases)
    i = @index(Global, Linear)
    @inbounds out[i] = _intersection_values(cases[i])
end

@kernel function self_intersections!(out, cases)
    i = @index(Global, Linear)
    @inbounds begin
        a, b, c, p, q, r, ia, ib = cases[i]
        out[i] = intersect_tri_tri_self(a, b, c, p, q, r, ia, ib)
    end
end

function _self_cases(to, ::Type{T}) where {T}
    V = Vec3{T}
    o, x, y, z = V(0), V(2, 0, 0), V(0, 2, 0), V(0, 0, 1)
    first, ids = (o, x, y), (1, 2, 3)
    # Duplicate faces, a shared edge with either winding, a shared vertex,
    # and coordinate coincidences between topologically different vertices.
    samples = (
        ((o, x, y), (1, 2, 3), true),
        ((o, x, x+y), (1, 2, 4), true),
        ((o, x, -y), (1, 2, 4), false),
        ((o, x, y+z), (1, 2, 4), false),
        ((o, x, y+T(1e-8)*z), (1, 2, 4), true),
        ((o, -x, -y), (1, 4, 5), false),
        ((o, x/2, y/2), (1, 4, 5), true),
        ((o, x/2+z, x/2-z), (1, 4, 5), true),
        ((o, z, x+z), (1, 4, 5), false),
        ((o, -x, -y), (4, 5, 6), true),
        ((-x, -y, -x-y), (4, 5, 6), false),
    )
    perms = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1), (2, 1, 3), (1, 3, 2))
    cases = Tuple{V,V,V,V,V,V,NTuple{3,Int32},NTuple{3,Int32}}[]
    expected = Bool[]
    for (second, other, hit) in samples, pa in perms, pb in perms
        a, b = map(i -> first[i], pa), map(i -> second[i], pb)
        ia, ib = map(i -> Int32(ids[i]), pa), map(i -> Int32(other[i]), pb)
        push!(cases, (a..., b..., ia, ib))
        push!(expected, hit)
    end
    out = to(Vector{Bool}(undef, length(cases)))
    launch!(self_intersections!, out, to(cases))
    @test Array(out) == expected
    @test !intersect_tri_tri_self(o, x, y, o, x, y+T(1e-8)*z, ids, (1, 2, 4), zero(T))
end

function _intersection_corpus(n)
    rng = Random.Xoshiro(753)
    return map(1:n) do i
        points = ntuple(8) do j
            z = i%4==0 ? 0 : rand(rng, -3:3)
            Vec3d(rand(rng, -3:3), rand(rng, -3:3), z)
        end
        a, b, c, p, q, r, lo, hi = points
        i%9==0 && (b=a)
        i%13==0 && (q=p)
        i%17==0 && (p=a)
        i%19==0 && (hi=lo)
        (a, b, c, p, q, r, min.(lo, hi), max.(lo, hi))
    end
end

function test_intersections(to)
    corpus = _intersection_corpus(2049)
    expected = _intersection_reference.(corpus)
    @testset "Closed intersection predicates ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        cases = map(points -> map(V, points), corpus)
        out = to(Vector{NTuple{5,Bool}}(undef, length(cases)))
        launch!(intersection_values!, out, to(cases))
        got = Array(out)
        for k in 1:5
            mismatches = findall(i -> got[i][k] != expected[i][k], eachindex(cases))
            @test isempty(mismatches)
        end
        _self_cases(to, T)
        o, x, y, z = V(0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        p = V(0.25, 0.25, 0)
        @test intersect_seg_tri(p, p, o, x, y)
        @test !intersect_seg_tri(p+z, p+z, o, x, y)
        @test !intersect_seg_tri(p+z, p-z, o, x, x)
        @test intersect_seg_tri(-x, o, o, x, y)
        @test intersect_tri_tri(o, x, y, x, 2x, x+y)
        @test !intersect_tri_tri(o, x, y, 2x, 3x, 2x+y)
        @test !intersect_tri_tri(o, x, y, o, x, x)
        @test intersect_tri_aabb(o, o, o, AABB(o, o))
        @test !intersect_tri_aabb(o, x, y, V(0.6, 0.6, 0), V(0.65, 0.65, 0))
        @test intersect_seg_aabb(o, o, AABB(o, o))
        @test !intersect_seg_aabb(z, z, AABB(o, o))
        @test intersect_aabb_aabb(AABB(o, x), AABB(x, x+y))
        # Tolerance is a strict cutoff on the unnormalized plane value.
        h = T(1e-6)
        @test !intersect_seg_tri(p+h*z, p+h*z, o, x, y, h)
        @test intersect_seg_tri(p+h*z, p+h*z, o, x, y, nextfloat(h))
        @test intersect_seg_tri(p+h*z, p+h*z, o, x, y) == (T===Float32)
        @test !intersect_tri_tri(o, x, y, h*z, x+h*z, y+h*z, h)
        @test intersect_tri_tri(o, x, y, h*z, x+h*z, y+h*z, nextfloat(h))
        for s in (T===Float32 ? T[1e-24, 1e24] : T[1e-180, 1e180])
            @test intersect_seg_tri(s*(p-z), s*(p+z), o, s*x, s*y, 0)
            @test intersect_tri_tri(o, s*x, s*y, s*(p-z), s*(p+z), s*x, 0)
            @test !intersect_tri_tri(o, s*x, s*y, s*z, s*(x+z), s*(y+z), 0)
            @test intersect_tri_aabb(o, s*x, s*y, s*p, s*p)
        end
    end
end
