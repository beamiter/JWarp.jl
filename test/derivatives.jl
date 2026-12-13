# These rules are available without the optional Enzyme extension.
function test_derivatives(to)
    @testset "Differentiable tiled products ($T)" for T in (Float32, Float64)
        a0, seed0 = T[1 2; 3 4], T[-1 1; 0 2]
        square = to(a0)
        squared = similar(square)
        shared = Tape()
        tile_matmul!(squared, square, square; tape=shared)
        backward!(shared, squared; seed=to(seed0))
        @test tape_bytes(shared) == sizeof(square)
        @test Array(gradient(shared, square)) == seed0*transpose(a0)+transpose(a0)*seed0
        @test Array(jvp(shared, squared, square=>square)) == 2a0*a0
        for batched in (false, true)
            batch = batched ? (3,) : ()
            count = batched ? 3 : 1
            shape(m, n) = (m, n, batch...)
            a = reshape(T.(sin.(1:(17*13*count))), shape(17, 13))
            b = reshape(T.(cos.(1:(13*8*count))), shape(13, 8))
            c = fill(T(-1), shape(17, 8))
            seed = reshape(T.(sin.(1:length(c))), size(c))
            lhs, rhs, out = to(a), to(b), to(copy(c))
            alpha, beta = T(0.75), T(-0.25)
            tape = Tape(checkpoint_interval=3)
            record!(tape) do
                tile_matmul!(out, lhs, rhs; alpha, beta, tile_size=8)
            end
            @test tape_bytes(tape) == sizeof(a)+sizeof(b)
            @test length(tape) == 1
            backward!(tape, out; seed=to(seed))
            da, db, dc = (Array(gradient(tape, x)) for x in (lhs, rhs, out))
            ts = Array(jvp(tape, out, lhs=>lhs, rhs=>rhs, out=>to(c)))
            for k in 1:count
                x, y, z, d = a[:, :, k], b[:, :, k], c[:, :, k], seed[:, :, k]
                @test Array(out)[:, :, k] ≈ alpha*x*y + beta*z
                @test da[:, :, k] ≈ alpha*d*transpose(y)
                @test db[:, :, k] ≈ alpha*transpose(x)*d
                @test dc[:, :, k] == beta*d
                @test ts[:, :, k] ≈ 2alpha*x*y + beta*z
            end
            @test sum(ts .* seed) ≈ sum(da .* a) + sum(db .* b) + sum(dc .* c) atol=256eps(T)
        end
    end
end
