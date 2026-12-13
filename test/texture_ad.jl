function test_texture_ad(to)
    @testset "Texture coordinate and level derivatives on $to" begin
        # Compare equally spaced samples on a line to the exact piecewise
        # derivatives. The level derivative at an integer looks to the right.
        tex = Texture(to(Float32[0, 1, 2, 3, 4]); num_mip_levels=0)
        levels = to(Float32[-1, 0, 0.5, 1, 1.5, 2, 4])
        p = to(zeros(Float32, 7))
        y = similar(p)
        tap = Tape()
        batch_texture_sample!(y, tex, p; lod=levels, tape=tap)
        backward!(tap, y; seed=1)
        @test Array(gradient(tap, levels)) == [0, 0.5, 0.5, 1, 1, 0, 0]
        @test Array(gradient(tap, p)) == zeros(7)
        @test_throws ArgumentError gradient(tap, tex.data)
        @test Array(jvp(tap, y, levels=>1, p=>0.5f0)) == [0, 0.5, 0.5, 1, 1, 0, 0]
        reset!(tap)
        # One array can drive both the coordinate and level.
        q = to(Float32[0.125, 0.5, 0.75])
        z = similar(q)
        batch_texture_sample!(z, tex, q; lod=q, tape=tap)
        backward!(tap, z; seed=1)
        expected = map(Array(q)) do x
            _, gx, gl = texture_sample_grad(Texture(Float32[0, 1, 2, 3, 4]; num_mip_levels=0), x; lod=x)
            gx+gl
        end
        @test Array(gradient(tap, q)) ≈ expected
        @test Array(jvp(tap, z, q=>1)) ≈ expected
        reset!(tap)
        nearest = Texture(to(Float32[0, 1, 2, 3]); filter_mode=TEXTURE_CLOSEST,
            mip_filter_mode=TEXTURE_CLOSEST, num_mip_levels=0)
        batch_texture_sample!(z, nearest, q; tape=tap)
        backward!(tap, z; seed=1)
        @test all(iszero, Array(gradient(tap, q)))
        @test all(iszero, Array(jvp(tap, z, q=>1)))
    end

    @testset "Texture adjoint and finite differences on $to" begin
        images = ([Vec2f(sin(i+j), cos(i-j)) for i in 1:8, j in 1:4],
            [Float32(sin(i*j)+0.4cos(k+j)) for i in 1:6, j in 1:5, k in 1:4])
        for (index, data) in enumerate(images)
            args = (; num_mip_levels=0, address_mode=TEXTURE_MIRROR)
            src = Texture(data; args...)
            device = Texture(to(data); args...)
            samples =
                index == 1 ? [Vec2f(0.21, 0.4), Vec2f(-0.2, 0.6), Vec2f(1.34, 0.65)] :
                [Vec3f(0.27, 0.23, 0.41), Vec3f(1.22, 0.68, 0.38), Vec3f(-0.28, 0.81, -0.43)]
            levels = Float32[0.21, 0.38, 1.26]
            dp = reverse(samples) .* 0.3f0
            dl = Float32[0.14, -0.5, 0.75]
            weights = index == 1 ? [Vec2f(1, -2), Vec2f(0.5, 1), Vec2f(-1, 0.1)] : Float32[1, -2, 0.5]
            coords, lod = to(copy(samples)), to(copy(levels))
            out = similar(coords, eltype(weights))
            t = Tape()
            record!(t) do
                batch_texture_sample!(out, device, coords; lod)
            end
            predicted = Array(out)
            # Later uploads and external changes to the queries must not
            # affect the sample derivatives saved during the forward pass.
            texture_copy!(device, to(zero(data)))
            fill!(coords, zero(eltype(coords)))
            fill!(lod, 0.0f0)
            backward!(t, out; seed=to(weights))
            tangent = Array(jvp(t, out, coords=>to(dp), lod=>to(dl)))
            g, h = Array(gradient(t, coords)), Array(gradient(t, lod))
            @test all(iszero, Array(gradient(t, out)))
            @test dot(g, dp)+dot(h, dl) ≈ dot(weights, tangent) atol=3e-6
            function eval_at(s)
                [texture_sample(src, samples[i]+s*dp[i]; lod=levels[i]+s*dl[i]) for i in 1:3]
            end
            step = 0.001f0
            @test predicted ≈ eval_at(0.0f0) atol=4e-6
            @test tangent ≈ (eval_at(step) .- eval_at(-step)) ./ (2step) atol=0.0004
            @test Array(out) == predicted
            @test tape_bytes(t) == (ndims(data)+1)*sizeof(out)
        end
    end
end
