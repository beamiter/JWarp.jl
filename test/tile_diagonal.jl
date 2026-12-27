function tile_shift_reference(a, d)
    y = copy(a)
    for b in axes(a, 3), i in axes(a, 1)
        y[i, i, b] += ndims(d) == 1 ? d[i] : d[i, b]
    end
    return y
end

function check_diagonal_tape(to, a, d, seed, inplace)
    x, v = to(copy(a)), to(copy(d))
    tape = Tape()
    y = record!(tape) do
        inplace ? tile_diag_add!(x, v) : tile_diag_add(x, v)
    end
    @test tape_bytes(tape) == 0
    @test (x === y) == inplace
    @test Array(y) == tile_shift_reference(a, d)
    @test Array(v) == d
    @test Array(jvp(tape, y, x=>to(seed), v=>to(d))) == tile_shift_reference(seed, d)
    backward!(tape, y; seed=to(seed))
    dv = fill(zero(eltype(d)), size(d))
    for b in axes(a, 3), i in axes(a, 1)
        dv[i, ndims(d) == 1 ? 1 : b] += seed[i, i, b]
    end
    @test Array(gradient(tape, v)) == dv
    @test Array(gradient(tape, x)) == seed
    if !inplace
        @test all(iszero, Array(gradient(tape, y)))
        @test Array(x) == a
    end
end

function test_tile_diagonal(to)
    @testset "Tile diagonal additions" begin
        # More rows than the order limit for factorizations.
        n = 67
        a = Float32[i+j-3b for i in 1:n, j in 1:n, b in 1:5]
        seed = Float32[i-2j+b for i in 1:n, j in 1:n, b in 1:5]
        shifts = Float32[2i-b for i in 1:n, b in 1:5]
        for inplace in (true, false), d in (shifts, shifts[:, 1])
            check_diagonal_tape(to, a, d, seed, inplace)
        end
        check_diagonal_tape(to, a[:, :, 1], shifts[:, 1], seed[:, :, 1], false)
        check_diagonal_tape(to, a[:, :, 1:0], shifts[:, 1], seed[:, :, 1:0], true)
        check_diagonal_tape(to, fill(Vec3f(1, 2, 3), 2, 2), [Vec3f(2), Vec3f(4)],
            fill(Vec3f(3, -1, 2), 2, 2), false)
        ata = PermutedDimsArray(to(a), (2, 1, 3))
        @test Array(tile_diag_add(ata, to(shifts))) ==
            tile_shift_reference(permutedims(a, (2, 1, 3)), shifts)

        m = to(Int32[1 2; 3 4])
        d = to(Int32[1, 2])
        @test tile_diag_add!(m, d; sync=true) === m
        @test Array(m) == [2 2; 3 6]
        @test size(tile_diag_add(to(zeros(Float32, 0, 0)), to(Float32[]))) == (0, 0)
        @test_throws DimensionMismatch tile_diag_add(m, to(Int32[1]))
        @test_throws DimensionMismatch tile_diag_add(to(ones(Int32, 2, 3)), d)
        @test_throws DimensionMismatch tile_diag_add!(d, m, d)
        @test_throws ArgumentError tile_diag_add(m, to(Float32[1, 2]))
        @test_throws ArgumentError tile_diag_add(m, d; tape=Tape())
        @test_throws ArgumentError tile_diag_add!(m, view(m, :, 1))
        larger = to(ones(Int32, 2, 3))
        @test_throws ArgumentError tile_diag_add!(view(larger, :, 1:2), view(larger, :, 2:3), d)
    end
end
