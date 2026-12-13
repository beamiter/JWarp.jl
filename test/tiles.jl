@kernel function split_affine!(x, scale, y, z)
    i = @index(Global, Linear)
    @inbounds begin
        y[i] = x[i] * scale
        z[i] = x[i] + scale
    end
end

function test_tiles(to)
    @testset "Ordered launches" begin
        x = to(Float32[1, 2, 3])
        y, z = similar(x), similar(x)
        @test launch!(split_affine!; dim=3, inputs=(x, 2.0f0), outputs=(y, z), sync=true) === (y, z)
        @test Array(y) == [2, 4, 6] && Array(z) == [3, 4, 5]
        @test launch!(split_affine!; dim=3, inputs=(x, 3.0f0, y, z), sync=true) === ()
        @test Array(y) == [3, 6, 9] && Array(z) == [4, 5, 6]
        @test_throws ArgumentError launch!(split_affine!; dim=1, inputs=(1.0f0,))
        @test_throws OverflowError launch!(split_affine!, x; ndrange=(typemax(Int), 2))
    end
    @testset "Half precision edge tiles" begin
        x = Float16[mod(i+3j, 5)-2 for i in 1:11, j in 1:17]
        y = Float16[mod(i-2j, 7)-3 for i in 1:17, j in 1:9]
        a, b, out = to(x), to(y), to(ones(Float16, 11, 9))
        tile_matmul!(out, a, b; tile_size=8, beta=0.5)
        @test Array(out) == Float32.(x)*Float32.(y) .+ 0.5f0
        @test_throws ArgumentError tile_matmul!(out, a, b; tape=Tape())
    end
    @testset "Workgroup tiles ($T)" for T in (Float32, Float64)
        for (m, k, n) in ((0, 3, 7), (15, 0, 9), (1, 1, 1), (12, 15, 27), (32, 48, 16))
            a = reshape(T.(sin.(1:(m*k))), m, k)
            b = reshape(T.(cos.(1:(k*n))), k, n)
            out = to(fill(T(NaN), m, n))
            @test tile_matmul!(out, to(a), to(b); sync=true) === out
            @test Array(out) ≈ a*b
            tile_matmul!(out, to(a), to(b); alpha=2, beta=1, tile_size=8, sync=true)
            @test Array(out) ≈ 3*(a*b)
        end
        a = reshape(T.(1:(17*13*3)), 17, 13, 3)
        b = reshape(T.(1:(13*8*3)), 13, 8, 3)
        out = to(zeros(T, 17, 8, 3))
        tile_matmul!(out, to(a), to(b); sync=true)
        host = Array(out)
        @test all(i -> host[:, :, i] ≈ a[:, :, i]*b[:, :, i], 1:3)
        a2 = to(ones(T, 2, 2))
        @test_throws ArgumentError tile_matmul!(a2, a2, a2)
        @test_throws ArgumentError tile_matmul!(similar(a2), a2, a2; tile_size=0)
        @test_throws DimensionMismatch tile_matmul!(similar(a2), a2, to(zeros(T, 3, 2)))
    end
end
