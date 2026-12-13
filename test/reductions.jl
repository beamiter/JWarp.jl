function test_reductions(to)
    @testset "Multidimensional reductions ($T)" for T in (Float32, Float64)
        a, b = reshape(T.(1:35), 5, 7), reshape(T.(-17:17), 5, 7)
        x, y = to(a), to(b)
        for dims in ((1,), (5,), (1, 7), (5, 1))
            out = to(zeros(T, dims))
            axes = Tuple(i for i in 1:2 if size(out, i) == 1)
            tape = Tape(checkpoint_interval=5)
            array_sum!(out, x; tape, sync=true)
            @test Array(out) == reshape(sum(a; dims=axes), dims)
            @test tape_bytes(tape) == 0
            backward!(tape, out; seed=one(T))
            @test Array(gradient(tape, x)) == ones(T, size(a))
            seed = reshape(T.(1:length(out)), dims)
            reset!(tape)
            array_inner!(out, x, y; tape)
            @test Array(out) == reshape(sum(a .* b; dims=axes), dims)
            @test tape_bytes(tape) == sizeof(x)+sizeof(y)
            backward!(tape, out; seed=to(seed))
            @test Array(gradient(tape, x)) == b .* seed
            @test Array(gradient(tape, y)) == a .* seed
            @test Array(jvp(tape, out, x=>x, y=>y)) == 2Array(out)
        end
        p = to([Vec3{T}(i, 1, 2) for i in 1:12])
        loss = to(T[0])
        t = Tape()
        array_inner!(loss, p, p; tape=t)
        @test only(Array(loss)) == array_inner(p, p)
        @test tape_bytes(t) == sizeof(p)
        backward!(t, loss)
        @test Array(gradient(t, p)) == 2Array(p)
        @test only(Array(jvp(t, loss, p=>p))) == 2array_inner(p, p)
        @test_throws DimensionMismatch array_sum!(to(zeros(T, 3)), x)
        @test_throws DimensionMismatch array_inner!(loss, x, loss)
        @test_throws ArgumentError array_inner!(x, x, y)
        @test_throws ArgumentError array_inner!(to(Int32[0]), x, y)
        @test only(Array(array_sum!(loss, to(zeros(T, 0, 3))))) == 0
    end
end
