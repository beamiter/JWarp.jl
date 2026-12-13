@kernel function _test_selection!(out, view)
    i = @index(Global, Linear)
    @inbounds out[i] = view[i] + view[i]
end

# Deliberately serial Julia reference. A view with repeated indices would
# use last-write semantics for ordinary assignment.
function _serial_scatter(initial, values, ids...)
    out = copy(initial)
    for i in CartesianIndices(values)
        target = ntuple(d -> ids[d][i[d]], length(ids))
        out[target...] += values[i]
    end
    return out
end

function test_indexing(to)
    @testset "Indexed selections and repeated contributions ($to)" begin
        for T in (Float32, Float64)
            rows = mod.(37 .* (1:521), 79) .+ 1
            cols = [4, 2, 1, 1, 2, 2, 2, 2, 1]
            ids = to(Int32.(rows .- 1))
            p = IndexPlan(81, ids; index_base=0)
            q = IndexPlan(5, to(UInt16.(cols)))
            fill!(ids, -1)
            @test length(p) == length(rows)
            x = reshape(T.(1:405), 81, 5)
            u = reshape(T.(mod.(1:(length(rows)*length(cols)), 9) .- 4), length(rows), length(cols))
            y0 = T.(mod.(x, 13))
            src, vals, dst = to(copy(x)), to(copy(u)), to(copy(y0))
            v = IndexedArray(src, p, q)
            @test parent(v) === src
            @test Array(v) == x[rows, cols]
            @test Array(IndexedArray(src, :, q)) == x[:, cols]
            @test Array(IndexedArray(src, p, :)) == x[rows, :]
            @test Array(JWarp.Adapt.adapt(Array, v)) == x[rows, cols]
            @test Array(launch!(_test_selection!, similar(v), v)) == 2*x[rows, cols]
            @test_throws ArgumentError array_gather!(v, src, p, q)
            @test_throws DimensionMismatch IndexedArray(src, q, p)
            @test_throws DimensionMismatch array_gather!(similar(src), v)
            @test_throws DimensionMismatch array_scatter_add!(dst, src, p, q)
            @test_throws ArgumentError array_gather!(src, src, :, :)
            @test_throws ArgumentError array_scatter_add!(src, src, :, :)
            for clear in (false, true)
                copyto!(dst, to(y0))
                tmp = similar(vals)
                tape = Tape(checkpoint_interval=3)
                record!(tape) do
                    @test array_gather!(tmp, src, p, q) === tmp
                    @test array_scatter_add!(dst, tmp, p, q; clear, sync=true) === dst
                    array_scatter_add!(dst, vals, p, q)
                end
                start = clear ? zero(y0) : y0
                expected = _serial_scatter(start, x[rows, cols] + u, rows, cols)
                @test length(tape) == 3
                @test iszero(tape_bytes(tape))
                @test Array(tmp) == x[rows, cols]
                @test Array(dst) == expected
                backward!(tape, dst; seed=to(y0))
                grad = _serial_scatter(zero(x), y0[rows, cols], rows, cols)
                @test Array(gradient(tape, src)) == grad
                @test Array(gradient(tape, tmp)) == zero(u)
                @test Array(gradient(tape, vals)) == y0[rows, cols]
                @test Array(gradient(tape, dst)) == start
                j = jvp(tape, dst, src=>to(x), vals=>to(u), dst=>to(y0))
                @test Array(j) == expected
                @test sum(grad .* x) + sum(y0[rows, cols] .* u) + sum(start .* y0) == sum(y0 .* expected)
                backward!(tape, dst; seed=to(y0), accumulate=true)
                @test Array(gradient(tape, src)) == 2*grad
                @test Array(dst) == expected
            end
        end
        # Different dimensions have different plans, including an untouched axis.
        a = reshape(Int32.(1:42), 2, 3, 7)
        selectors = ([2, 1, 1], 1:3, [7, 7, 1, 3, 7])
        r, s = IndexPlan(2, to(selectors[1])), IndexPlan(7, to(selectors[3]))
        selected = a[selectors...]
        result = to(similar(selected))
        array_gather!(result, to(a), r, :, s)
        @test Array(result) == selected
        out = to(fill(Int32(17), size(a)))
        array_scatter_add!(out, result, r, :, s; clear=true)
        @test Array(out) == _serial_scatter(zero(a), selected, selectors...)
        @test_throws ArgumentError array_scatter_add!(out, result, r, :, s; tape=Tape())
        @test_throws ArgumentError array_gather!(result, to(a), r, :, s; tape=Tape())
        @test_throws ArgumentError IndexPlan(-1, to(Int32[]))
        @test_throws ArgumentError IndexPlan(3, to([0, 2]))
        @test_throws ArgumentError IndexPlan(0, to([1]))
        @test_throws ArgumentError IndexPlan(3, to(UInt64[1, typemax(UInt64)]))
        @test_throws ArgumentError IndexPlan(3, to(Int32[3, 1]); index_base=0)
        @test_throws ArgumentError IndexPlan(2, to(Bool[true, false]))
        @test_throws ArgumentError IndexPlan(2, to(Int32[]); index_base=2)
        @test_throws ArgumentError IndexPlan(Int64(typemax(Int32))+1, to(Int32[]))
        empty_plan = IndexPlan(3, to(Int32[]))
        x = to(Float32[1, 2, 3])
        y = to(Float32[])
        @test isempty(Array(array_gather!(y, x, empty_plan)))
        @test Array(array_scatter_add!(x, y, empty_plan)) == Float32[1, 2, 3]
        @test Array(array_scatter_add!(x, y, empty_plan; clear=true)) == zeros(Float32, 3)
        # Reordering these contributions changes the result substantially.
        repeated = IndexPlan(1, to(fill(1, 3072)))
        updates = to(repeat(Float32[1.0f12, -1.0f12, 1], 1024))
        for _ in 1:4
            @test Array(array_scatter_add!(to(Float32[0]), updates, repeated)) == Float32[1]
        end
    end

    @testset "Indexed packed and separate vectors ($to)" begin
        x = Vec3f[Vec3f(i, 1, -i) for i in 1:7]
        ids = [6, 4, 4, 1, 3, 2, 3, 7, 1]
        p = IndexPlan(7, to(ids))
        src = Vec3SoA(to(x))
        tmp = Vec3SoA(to(fill(Vec3f(0), length(ids))))
        out = Vec3SoA(to(copy(x)))
        seed = to(x)
        tape = Tape()
        array_gather!(tmp, IndexedArray(src, p); tape)
        array_scatter_add!(out, tmp, p; clear=true, tape)
        expected = _serial_scatter(zero(x), x[ids], ids)
        @test Array(out) == expected
        backward!(tape, out; seed)
        @test Array(gradient(tape, src)) == expected
        @test Array(gradient(tape, tmp)) == zero(x[ids])
        @test Array(gradient(tape, out)) == zero(x)
        @test Array(jvp(tape, out, src=>seed)) == expected
        packed = to(similar(x, length(ids)))
        @test Array(array_gather!(packed, src, p)) == x[ids]
        @test Array(array_scatter_add!(out, packed, p)) == 2*expected
    end
end
