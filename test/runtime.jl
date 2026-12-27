@kernel function grid_indices!(dest)
    i, j = @index(Global, NTuple)
    @inbounds dest[i, j] = 100i + j
end

@kernel function atomic_tickets!(tickets, counters)
    i = @index(Global, Linear)
    @inbounds begin
        tickets[i] = atomic_add!(counters, 1, Int32(1))
        atomic_sub!(counters, 2, Int32(1))
        atomic_min!(counters, 3, Int32(i))
        atomic_max!(counters, 4, Int32(i))
    end
end

function test_runtime(to)
    @testset "Repeated destinations" begin
        # A range can also denote a many-to-one gather.
        storage = to(zeros(Float32, 2))
        repeated = SubArray(storage, (Base.StepRangeLen(1, 0, 2),))
        @test_throws ArgumentError BSRBuffer(1, 2, repeated)
        @test bsr_capacity(BSRBuffer(1, 2, tape_view(storage, 2:-1:1))) == 2
    end
    @testset "Launch dimensions and atomics" begin
        out = to(zeros(Int32, 23, 7))
        @test launch!(grid_indices!, out; ndrange=size(out), workgroupsize=(5, 3), sync=true) === out
        @test Array(out) == [100i+j for i in 1:23, j in 1:7]
        fill!(out, 0)
        launch!(grid_indices!, out; ndrange=(23, 0), sync=true)
        @test all(iszero, Array(out))
        launch!(grid_indices!, out; ndrange=size(out), sync=true)
        @test Array(out) == [100i+j for i in 1:23, j in 1:7]
        for dims in ((), (-1,), (1, -3), 0.1)
            @test_throws ArgumentError launch!(grid_indices!, out; ndrange=dims)
        end
        for group in (0, (), (3, -1), (2, 1, 1))
            @test_throws ArgumentError launch!(grid_indices!, out; ndrange=size(out), workgroupsize=group)
        end
        n = 4099
        tickets, counters = to(zeros(Int32, n)), to(Int32[0, n, n, 0])
        launch!(atomic_tickets!, tickets, counters; sync=true)
        @test Array(counters) == [n, 0, 1, n]
        @test sort(Array(tickets)) == 0:(n-1)
    end

    @testset "Particle storage and contacts ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        n = 513
        p = [V(i, -i, 1) for i in 1:n]
        v = [V(i/2, i, 0) for i in 1:n]
        a = fill(V(0, -9.8125, 1), n)
        x, y, z = (to(getproperty.(p, k)) for k in (:x, :y, :z))
        @test_throws ArgumentError Vec3SoA(x, x, z)
        @test_throws DimensionMismatch Vec3SoA(x, y, to(T[]))
        xs = Vec3SoA(x, y, z)
        @test xs.x === x
        @test Array(aos(xs)) == p
        xs2 = Vec3SoA(to(p))
        @test Array(aos(xs2)) == p
        vs = Vec3SoA(to(v))
        xa, va, aa = to(p), to(v), to(a)
        # identity() on the CPU shares vectors, so build the reference first.
        h = T(0.125)
        vnext = v .+ a .* h
        xnext = p .+ vnext .* h
        integrate_particles!(xs, vs, aa, h; sync=true, workgroupsize=64)
        integrate_particles!(xa, va, aa, h; sync=true)
        @test Array(aos(vs)) == Array(va) == vnext
        @test Array(aos(xs)) == Array(xa) == xnext
        @test Array(y) == getproperty.(xnext, :y)
        @test_throws ArgumentError integrate_particles!(xs, xs, aa, h)
        @test_throws ArgumentError integrate_particles!(xa, va, va, h)
        @test_throws ArgumentError integrate_particles!(xa, va, aa, Inf)
        if T == Float32
            @test_throws ArgumentError integrate_particles!(xa, va, aa, floatmax(Float64))
        end
        zvec = to(V[])
        @test integrate_particles!(zvec, zvec, zvec, 0; sync=true) === (zvec, zvec)
        @test_throws ArgumentError integrate_particles!(zvec, zvec, zvec, 1; workgroupsize=0)

        ca, cb = to(fill(V(1, 2, 3), n)), to(fill(V(1, 5, 7), n))
        r = to(fill(T(3), n))
        d = similar(r)
        norm = Vec3SoA(to(fill(zero(V), n)))
        batch_sphere_contacts!(d, norm, ca, r, cb, r; sync=true)
        @test Array(d) == fill(T(-1), n)
        @test Array(norm.y) ≈ fill(T(0.6), n)
        @test Array(norm.z) ≈ fill(T(0.8), n)
        @test_throws ArgumentError batch_sphere_contacts!(r, norm, ca, r, cb, r)
        @test_throws ArgumentError batch_sphere_contacts!(d, ca, ca, r, cb, r)
        @test_throws DimensionMismatch batch_sphere_contacts!(d, norm, zvec, r, cb, r)
    end
end
