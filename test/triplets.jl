import Random

function test_triplets(to)
    @testset "Triplet plans on $to" begin
        rows = to(Int32[3, 0, 1, 0, 3, 1])
        cols = to(Int32[1, 0, 2, 2, 1, 2])
        plan = BSRAssemblyPlan(4, 3, rows, cols; index_base=0)
        @test size(plan) == (4, 3) && bsr_nnz(plan) == 4
        @test Array(plan.offsets) == [1, 3, 4, 4, 5]
        @test Array(plan.columns) == [1, 3, 3, 2]
        @test Array(plan.permutation) == [2, 4, 3, 6, 1, 5]
        @test_throws ArgumentError BSRAssemblyPlan(4, 3, to(Int32[-1]), to(Int32[1]))
        @test_throws ArgumentError BSRAssemblyPlan(4, 3, to(Int32[1]), to(UInt32[4]))
        @test_throws ArgumentError BSRAssemblyPlan(4, 3, to(UInt64[typemax(UInt64)]), to(Int32[1]))
        @test_throws ArgumentError BSRAssemblyPlan(4, 3, rows, cols; index_base=2)
        @test_throws DimensionMismatch BSRAssemblyPlan(4, 3, rows, to(Int32[1]))
        empty = BSRAssemblyPlan(0, 0, to(Int[]), to(Int[]))
        @test Array(empty.offsets) == [1]
        @test Array(BSRAssemblyPlan(3, 3, 1:3, 1:3).columns) == 1:3
        @test Array(bsr_from_triplets(3, 3, 1:3, to(Int32[3, 2, 1]), to(Float32[1, 2, 3])).columns) ==
              [3, 2, 1]
        @test isempty(bsr_from_triplets(empty, to(Float32[])).values)

        # Distinguish a stable sort from one that happens to add duplicates
        # in a different order. A lost unit before cancellation stays lost.
        n = 2053
        r = to(fill(Int32(2), n))
        c = to(fill(Int32(3), n))
        ordered = [Float32[1e20, -1e20, 1]; zeros(Float32, n-3)]
        @test only(Array(bsr_from_triplets(3, 3, r, c, to(ordered)).values)) == 1
        @test bsr_nnz(bsr_from_triplets(3, 3, r, c, to(zeros(Float32, n)); drop_zeros=true)) == 0

        rng = Random.Xoshiro(216)
        r0, c0 = rand(rng, 1:27, n), rand(rng, 1:35, n)
        vals = randn(rng, Float32, n)
        dense = zeros(Float32, 27, 35)
        for i in 1:n
            dense[r0[i], c0[i]] += vals[i]
        end
        matrix = bsr_from_triplets(27, 35, to(r0), to(c0), to(vals))
        @test _dense(matrix) == dense
        @test _dense(bsr_transposed(matrix)) == transpose(dense)
    end

    @testset "Triplet differentiation and reassembly ($T)" for T in (Float32, Float64)
        r, c = to(Int32[4, 1, 2, 1, 4, 2]), to(Int32[2, 1, 3, 3, 2, 3])
        plan = BSRAssemblyPlan(4, 3, r, c)
        x = to(T[3, 4, -2, 1, 5, 2])
        a = bsr_from_triplets(plan, x)
        @test Array(a.values) == T[4, 1, 0, 8]
        @test bsr_assemble!(a, plan, to(T[1, 2, 3, 4, 5, 6])) === a
        @test Array(a.values) == T[2, 4, 9, 6]
        @test_throws DimensionMismatch bsr_assemble!(a, plan, to(T[1, 2]))
        @test_throws ArgumentError bsr_assemble!(copy(a), plan, x)
        tape = Tape()
        bsr_assemble!(a, plan, x; tape)
        backward!(tape, a.values; seed=to(T[1, 2, 3, 4]))
        @test Array(gradient(tape, x)) == T[4, 1, 3, 2, 4, 3]
        @test all(iszero, Array(gradient(tape, a.values)))
        @test Array(jvp(tape, a.values, x=>one(T))) == T[1, 1, 2, 2]
        reset!(tape)
        b = bsr_from_triplets(4, 3, r, c, x; drop_zeros=true, tape)
        @test Array(b.offsets) == [1, 3, 3, 3, 4]
        @test Array(b.columns) == [1, 3, 2]
        backward!(tape, b.values; seed=to(T[1, 2, 3]))
        @test Array(gradient(tape, x)) == T[3, 1, 0, 2, 3, 0]
        @test Array(jvp(tape, b.values, x=>one(T))) == T[1, 1, 2]

        reset!(tape)
        v = Vec3{T}(1, 2, 3)
        block = matrix_from_rows(v, -v)
        data = to([block, 2block, 3block, 4block, 5block, 6block])
        t = record!(tape) do
            bsr_transposed(bsr_from_triplets(plan, data))
        end
        @test Array(t.values) == transpose.([2block, 6block, 4block, 9block])
        backward!(tape, t.values; seed=transpose(block))
        @test Array(gradient(tape, data)) == fill(block, 6)
        @test Array(jvp(tape, t.values, data=>data)) == Array(t.values)
    end
end
