# A direct sum of tensor-product basis functions, independent of the
# nested interpolation and mixed-partial implementation in src/volume.jl.
function _stencil_reference(coords, values, background, p::Vec3{T}, J) where {T}
    value = zero(background)
    grad = ntuple(_ -> zero(background), 3)
    for i in 0:1, j in 0:1, k in 0:1
        xyz = (i, j, k)
        location = findfirst(==(xyz), coords)
        v = location === nothing ? background : values[location]
        a = ntuple(d -> xyz[d] == 0 ? 1-p[d] : p[d], 3)
        value += prod(a)*v
        grad = ntuple(3) do d
            w = T(2xyz[d]-1)
            for axis in 1:3
                if axis != d
                    w *= a[axis]
                end
            end
            grad[d] + w*v
        end
    end
    g = background isa Real ? transpose(J)*Vec3{T}(grad) : matrix_from_cols(grad...)*J
    return value, g
end

function test_volume_gradients(to)
    @testset "Differentiating the volume gradient ($to, $T)" for T in (Float32, Float64)
        V, M = Vec3{T}, Mat33{T}
        origin = V(-0.25, 1, 2)
        basis = M(0, 2, 0, -1, 0, 0, 0.5, 0, 0.5)
        coords = sort([(0, 0, 1), (1, 0, 0), (1, 1, 0), (0, 1, 1), (0, 0, 0)])
        topology = IndexVolume(to(coords); precision=T, origin, basis)
        queries = [V(0.25, 0.75, 0.125), V(0.75, 0.5, 0.875), V(0.375, 0.25, 0.5)]
        direction = [V(0, 0.25, 1), V(0.5, -1, 0.25), V(0.125, -0.5, 0.5)]
        h = cbrt(eps(T))
        for vector in (false, true), world in (false, true)
            value(i) = vector ? V(i, -i*i, i+1) : T(i)
            vals = [value(i) for i in (0.25, 1, -1.5, -2, 3)]
            dvals = [value(i) for i in (1, 0.5, 2, -1, -0.75)]
            bg, dbg = value(-0.5), value(0.75)
            raw = world ? [origin+basis*q for q in queries] : queries
            J = world ? inv(basis) : one(M)
            function reference(step)
                v = vals + step*dvals
                b = bg + step*dbg
                p = raw + step*direction
                result = [_stencil_reference(coords, v, b, J*(q-(world ? origin : V(0))), J) for q in p]
                return first.(result), last.(result)
            end
            expected, expected_g = reference(zero(T))
            y0, g0 = reference(-h)
            y1, g1 = reference(h)
            dy, dg = (y1-y0)/(2h), (g1-g0)/(2h)
            data = to(vals)
            back = to([bg])
            field = volume_field(topology, data; background=back)
            points = to(copy(raw))
            y = similar(data, 3)
            grad = to(similar(expected_g))
            t = Tape()
            @test batch_volume_sample!(y, field, points; gradients=grad, world, tape=t) === y
            @test Array(y) ≈ expected
            @test Array(grad) ≈ expected_g
            seeds = (points=>to(direction), data=>to(dvals), back=>dbg)
            j1 = Array(jvp(t, y, seeds...))
            j2 = Array(jvp(t, grad, seeds...))
            @test j1 ≈ dy rtol=25h^2
            @test j2 ≈ dg rtol=25h^2
            a = [value(1.5), value(-0.25), value(-1)]
            b = vector ? [M(i, 2, -1, 1, i, 0, 0, -2i, 1) for i in 1:3] : direction
            backward!(t, y=>to(a), grad=>to(b))
            dv, db, dp = map(x -> Array(gradient(t, x)), (data, back, points))
            @test dot(dv, dvals)+dot(only(db), dbg)+dot(dp, direction) ≈ dot(a, j1)+dot(b, j2) rtol=100eps(
                T,
            )
            @test all(iszero, Array(gradient(t, y)))
            @test all(iszero, Array(gradient(t, grad)))
            @test sum(dv)+only(db) ≈ sum(a) atol=40eps(T)
            backward!(t, grad; seed=to(b))
            @test sum(Array(gradient(t, data))) + only(Array(gradient(t, back))) ≈ zero(bg) atol=60eps(T)
            @test Array(grad) ≈ expected_g
            @test_throws ArgumentError batch_volume_sample!(y, field, points; gradients=y)
            @test_throws DimensionMismatch batch_volume_sample!(
                y,
                field,
                points;
                gradients=similar(grad, 2),
            )
            if !vector
                @test_throws ArgumentError batch_volume_sample!(y, field, points; gradients=points)
            end
            reset!(t)
            batch_volume_sample!(y, field, points; gradients=grad, world, tape=t, mode=VOLUME_CLOSEST)
            @test all(iszero, Array(grad))
            backward!(t, grad; seed=to(b))
            for x in (points, data, back)
                @test all(iszero, Array(gradient(t, x)))
            end
            @test all(iszero, Array(jvp(t, grad, seeds...)))
        end
    end
end
