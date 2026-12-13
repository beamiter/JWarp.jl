import Random

@kernel function _test_lower!(out, table, queries)
    i = @index(Global, Linear)
    @inbounds out[i] = lower_bound(table, queries[i])
end

function test_arrays(to)
    @testset "Prefix sums and reverse scans" begin
        for T in (Int32, Float32, Float64, Vec3f)
            input = T.(mod.(1:2053, 9))
            inc = accumulate(+, input)
            exc = vcat([zero(T)], inc[1:(end-1)])
            for inclusive in (true, false), inplace in (true, false)
                x = to(copy(input))
                y = inplace ? x : similar(x)
                tape = T <: Integer ? nothing : Tape(checkpoint_interval=5)
                @test array_scan!(y, x; inclusive, tape, sync=true) === y
                @test Array(y) == (inclusive ? inc : exc)
                inplace || @test Array(x) == input
                if tape !== nothing
                    backward!(tape, y; seed=T(1))
                    expected = T.(reverse((inclusive ? 1 : 0) .+ (0:(length(x)-1))))
                    @test Array(gradient(tape, x)) == expected
                    @test Array(jvp(tape, y, x=>T(1))) == reverse(expected)
                end
            end
        end
        x = to(Int32[])
        @test isempty(Array(array_scan!(x, x)))
        @test_throws DimensionMismatch array_scan!(x, to(Int32[1]))
    end

    @testset "Ordering and run-length encoding" begin
        rng = Random.Xoshiro(42)
        for T in (Int32, UInt32, Float32)
            x = T.(rand(rng, 1:1000, 1301))
            if T === Float32
                x[1:8] = Float32[-0.0, NaN, Inf, -Inf, -3.5, NaN, 0.0, -0.01]
            elseif T === Int32
                x .-= Int32(500)
            end
            original = Int32.(eachindex(x))
            for rev in (true, false)
                k, v = to(copy(x)), to(copy(original))
                sort_pairs!(k, v; rev, sync=true)
                @test isequal(Array(k), sort(x; rev))
                @test isequal(x[Array(v)], Array(k))
                @test sort(Array(v)) == original
            end
            k, v = to(copy(x)), to(copy(original))
            offsets = [1, 103, 103, 204, 205, 1302]
            segmented_sort_pairs!(k, v, to(Int32.(offsets)); sync=true)
            @test isequal(x[Array(v)], Array(k))
            for i in 1:(length(offsets)-1)
                seg = offsets[i]:(offsets[i+1]-1)
                @test isequal(Array(k)[seg], sort(x[seg]))
                @test sort(Array(v)[seg]) == seg
            end
            @test_throws ArgumentError segmented_sort_pairs!(k, v, [0, 1301])
            @test_throws ArgumentError segmented_sort_pairs!(k, v, [1, 5, 4, 1302])
            @test_throws ArgumentError sort_pairs!(v, v)
        end
        table = Int32[1, 2, 2, 2, 5, 7, 10]
        queries = Int32.(-1:12)
        out = to(zeros(Int32, length(queries)))
        launch!(_test_lower!, out, to(table), to(queries); sync=true)
        @test Array(out) == [searchsortedfirst(table, q) for q in queries]
        @test lower_bound(table, 2, 3, 7) == 3
        @test_throws BoundsError lower_bound(table, 0, 0, 3)
        for x in (Int32[], Int32[4], fill(Int32(5), 4097), Int32.(1:8193),
            Int32.(rand(rng, -2:2, 13831)), Int32[1, 1, 1, 2, 2, 3, 1])
            expected = findall(i -> i == 1 || x[i] != x[i-1], eachindex(x))
            input = to(x)
            values, counts, runs = similar(input), similar(input), to(Int32[-1])
            @test runlength_encode!(values, counts, runs, input; sync=true) === runs
            n = only(Array(runs))
            @test n == length(expected)
            @test Array(values)[1:n] == x[expected]
            @test Array(counts)[1:n] == diff([expected; length(x)+1])
        end
    end
end
