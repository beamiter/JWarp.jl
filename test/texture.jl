@kernel function _sample_and_slope!(values, slopes, lods, tex, coords, level)
    i = @index(Global, Linear)
    @inbounds begin
        v, g, d = texture_sample_grad(tex, coords[i]; lod=level, dtype=eltype(values))
        values[i] = v
        slopes[i] = g
        lods[i] = d
    end
end

function test_texture(to)
    @testset "Texture addressing on $to" begin
        values = Float32[0.25, 1, 0.5, 0.75]
        x = to(Float32[-0.25, -0.0625, 0, 0.125, 0.25, 0.875, 1, 1.25, 2])
        y = similar(x)
        slope, dlevel = similar(y), similar(y)
        refs = (
            (TEXTURE_WRAP, [0.625, 0.625, 0.5, 0.25, 0.625, 0.75, 0.5, 0.625, 0.5],
                [0.75, 0.75, 0.25, 0.25, 1, 0.75, 0.25, 1, 0.25], [1, -2, -2, 3, 3, -2, -2, 3, -2]),
            (TEXTURE_CLAMP, [0.25, 0.25, 0.25, 0.25, 0.625, 0.75, 0.75, 0.75, 0.75],
                [0.25, 0.25, 0.25, 0.25, 1, 0.75, 0.75, 0.75, 0.75], [0, 0, 0, 3, 3, 0, 0, 0, 0]),
            (TEXTURE_MIRROR, [0.625, 0.25, 0.25, 0.25, 0.625, 0.75, 0.75, 0.625, 0.25],
                [0.25, 0.25, 0.25, 0.25, 1, 0.75, 0.75, 0.5, 0.25], [-3, 0, 0, 3, 3, 0, 0, -1, 0]),
            (TEXTURE_BORDER, [0, 0.0625, 0.125, 0.25, 0.625, 0.75, 0.375, 0, 0],
                [0, 0, 0.25, 0.25, 1, 0.75, 0, 0, 0], [0, 1, 1, 3, 3, -3, -3, 0, 0]),
        )
        for (addr, linear, nearest, grad) in refs, mode in (TEXTURE_LINEAR, TEXTURE_CLOSEST)
            input = to(copy(values))
            tex = Texture1D(input; address_mode=addr, filter_mode=mode)
            fill!(input, 0.0f0)
            launch!(_sample_and_slope!, y, slope, dlevel, tex, x, 0.0f0)
            @test Array(y) == (mode == TEXTURE_LINEAR ? linear : nearest)
            @test Array(slope) == (mode == TEXTURE_LINEAR ? grad : zeros(9))
            @test all(iszero, Array(dlevel))
            @test batch_texture_sample!(y, tex, x) === y
            @test Array(y) == (mode == TEXTURE_LINEAR ? linear : nearest)
        end
        tex = Texture1D(to(values); normalized_coords=false)
        batch_texture_sample!(y, tex, to(Float32[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]))
        @test Array(y) == [0.25, 0.25, 0.625, 1, 0.75, 0.5, 0.625, 0.75, 0.75]
        batch_texture_sample!(y, tex, to(Float32[NaN, Inf, -Inf, 1e30, -1e30, 0, 0, 0, 0]))
        @test Array(y)[1:5] == [0, 0, 0, 0.75, 0.25]
        @test_throws ArgumentError Texture(Float32[])
        @test_throws DimensionMismatch Texture2D(values)
        @test_throws ArgumentError Texture(fill(1.0f0, 1, 1, 2, 3))
        @test_throws ArgumentError Texture(Float64[1])
        @test_throws ArgumentError Texture([Vec3f(1)])
        @test_throws ArgumentError Texture(values; address_mode=(TEXTURE_WRAP, TEXTURE_CLAMP))
        @test_throws ArgumentError Texture(values; filter_mode=1)
        @test_throws ArgumentError Texture(values; num_mip_levels=4)
        @test_throws ArgumentError Texture(values; num_mip_levels=-1)
        @test_throws ArgumentError Texture(Int32[1]; filter_mode=TEXTURE_LINEAR)
        @test_throws ArgumentError Texture(UInt32[1, 2]; mip_filter_mode=TEXTURE_LINEAR)
        @test_throws ArgumentError batch_texture_sample!(x, tex, x)
        @test_throws ArgumentError batch_texture_sample!(y, tex, to(fill(Vec2f(0), 9)))
        @test_throws DimensionMismatch batch_texture_sample!(y, tex, to(Float32[0]))
        @test_throws DimensionMismatch batch_texture_sample!(y, tex, x; lod=to(Float32[0]))
    end

    @testset "Multi-channel and mipmapped textures on $to" begin
        for T in (UInt8, Int8, UInt16, Int16, Int32, UInt32, Float16, Float32)
            input = T <: Integer ? T[typemin(T), 0, 1, typemax(T)] : T[-2.25, 0, 1, 0.125]
            tex = Texture(to(input))
            actual = to(zeros(Float32, 4))
            coords = to(Float32[0.125, 0.375, 0.625, 0.875])
            batch_texture_sample!(actual, tex, coords)
            expected =
                T <: Integer && sizeof(T) < 4 ?
                max.(-1.0f0, Float32.(input) ./ Float32(typemax(T))) : Float32.(input)
            @test Array(actual) ≈ expected
        end
        raw = to(UInt8[0, 1, 1, 2, 2, 3, 3, 4])
        tex = Texture1D(raw; num_mip_levels=0)
        @test tex.num_mip_levels == 4 && size(tex) == (8,)
        @test Array(tex.data)[9:end] == [0, 2, 2, 4, 1, 3, 2]
        @test texture_copy!(tex, to(fill(UInt8(9), 8)); sync=true) === tex
        @test all(==(9), Array(tex.data))
        @test_throws DimensionMismatch texture_copy!(tex, to(UInt8[1]))
        @test_throws ArgumentError texture_copy!(tex, to(zeros(Float32, 8)))
        t = Texture(to(Float32[0, 1, 2, 3, 4]); num_mip_levels=0)
        @test Array(t.data) == Float32[0, 1, 2, 3, 4, 0.5, 2.5, 1.5]
        levels = to(Float32[-1, 0, 0.5, 1, 1.5, 2, 4])
        p, y = to(zeros(Float32, 7)), similar(levels)
        batch_texture_sample!(y, t, p; lod=levels)
        @test Array(y) == [0, 0, 0.25, 0.5, 1, 1.5, 1.5]
        nearest = Texture(to(Float32[0, 1, 2, 3, 4]); num_mip_levels=0, mip_filter_mode=TEXTURE_CLOSEST)
        batch_texture_sample!(y, nearest, p; lod=levels)
        @test Array(y) == [0, 0, 0.5, 0.5, 1.5, 1.5, 1.5]

        # A bilinear map is reproduced exactly, as are both columns of its Jacobian.
        img = to([Vec4f(i, j, 2i-j, 1) for i in 0:7, j in 0:3])
        t2 = Texture2D(img; address_mode=(TEXTURE_WRAP, TEXTURE_BORDER), num_mip_levels=0)
        @test size(t2) == (8, 4) && t2.num_mip_levels == 4
        points = to([Vec2f(0.25, 0.375), Vec2f(1.25, 0.375), Vec2f(0.25, -1)])
        value = similar(points, Vec4f)
        expected = matrix_from_cols(Vec4f(8, 0, 16, 0), Vec4f(0, 4, -4, 0))
        jac, level = similar(points, typeof(expected)), similar(value)
        launch!(_sample_and_slope!, value, jac, level, t2, points, 0.0f0)
        v = Vec4f(1.5, 1, 2, 1)
        @test Array(value) == [v, v, zero(v)]
        @test Array(jac) == [expected, expected, zero(expected)]
        @test all(iszero, Array(level))
        onechannel = similar(points, Float32)
        batch_texture_sample!(onechannel, t2, points)
        @test Array(onechannel) == [1.5, 1.5, 0]
        img3 = [(UInt8(255), UInt8(17i+3j+k)) for i in 0:3, j in 0:1, k in 0:2]
        t3 = Texture3D(to(img3); num_mip_levels=0)
        @test ndims(t3) == 3 && t3.num_mip_levels == 3
        coords = to([Vec3f(0.5, 0.5, 0.5), Vec3f(0, 0, 0), Vec3f(1, 1, 1)])
        out = similar(coords, Vec4f)
        batch_texture_sample!(out, t3, coords)
        @test Array(out) ≈ [Vec4f(1, 28/255, 0, 0), Vec4f(1, 0, 0, 0), Vec4f(1, 56/255, 0, 0)]
        @test texture_sample(Texture(UInt8[255]), 0.5f0; dtype=Vec3f) == Vec3f(1, 0, 0)
    end
end
