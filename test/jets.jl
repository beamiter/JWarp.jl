import LinearAlgebra

# These are plain Julia formulas. The finite-difference checks below evaluate
# the same function on high-precision numbers, without any jet arithmetic.
@inline function _jet_test_curve(x, y)
    return sin(x*y) + cos(y) + tan(x/2) + atan(y,x) + atan(x) +
           sinh(x-y) + cosh(y) + tanh(x+y) + asin(x) + acos(y) +
           exp(-x*y) + expm1(x-y) + log(x) + log1p(y) + log2(x) + log10(y) +
           sqrt(x/y) + cbrt(x+y) + x^y + x^1.75 + 2.0^y + y^(-2) +
           smoothstep(0, 1, x) + lerp(x, y, x*y) +
           sinpi(x) + cospi(y) + hypot(x,y) + fma(x,y,x)
end

function _jet_finite_differences(f, point)
    setprecision(BigFloat, 192) do
        x = BigFloat.(collect(point))
        n = length(x)
        h = BigFloat(2)^(-40)
        steps = h * Matrix{BigFloat}(LinearAlgebra.I, n, n)
        g = [(f(x+u) - f(x-u))/(2h) for u in eachcol(steps)]
        hess = [(f(x+u+v)-f(x+u-v)-f(x-u+v)+f(x-u-v))/(4h*h)
            for u in eachcol(steps), v in eachcol(steps)]
        return Float64(f(x)), Float64.(g), Float64.(hess)
    end
end

@kernel function _test_scalar_jets!(out, space, points)
    i = @index(Global, Linear)
    @inbounds begin
        x, y = jet_seed(space, points[i].x, points[i].y)
        out[1,i] = _jet_test_curve(x,y)
        out[2,i] = (1-x)^2 + 100*(y-x*x)^2
    end
end

@inline function _jet_half_functions(x::T) where {T}
    small, large = T(0.000244140625), T(49152)
    a, b = small*x, small*(1+x)
    v = Vec2(large*x, large*((1+x)/2))
    return a/b, sqrt(a)+cbrt(a), atan(a,b), log(a), norm(Vec2(a,b)), normalize(v).x
end

@kernel function _test_half_jets!(out, space, points)
    i = @index(Global, Linear)
    @inbounds begin
        x = jet_seed(space, points[i])
        values = _jet_half_functions(x)
        for j in 1:6
            out[j,i] = values[j]
        end
    end
end

@kernel function _test_rotation_jets!(out, space, offsets, src, dst)
    i = @index(Global, Linear)
    @inbounds begin
        v = jet_seed(space, offsets[i])
        r = quat_rotate(quat_exp_map(v), src) - dst
        out[i] = dot(r,r)/2
    end
end

@kernel function _test_directional_jets!(out, space, m, x, direction)
    i = @index(Global, Linear)
    @inbounds begin
        a, b = jet_directional(space, m, x[i], m, direction, one(m), x[i])
        out[i] = dot(a*b, b) + det(a)
    end
end

@inline function _jet_test_matrices(x::T, y::T) where {T}
    small = Mat22{T}(1+x, 2x-y, -y, 1+y)
    m = Mat33{T}(3+x*y, y, x+y, -x, 2+y, y-x, y, x, -1+x)
    return small, m, m+transpose(m)
end

@kernel function _test_factor_jets!(out, space, points)
    i = @index(Global, Linear)
    @inbounds begin
        x, y = jet_seed(space, points[i].x, points[i].y)
        small, m, symmetric = _jet_test_matrices(x,y)
        a, _, b = svd2(small)
        u, s, v = svd3(m)
        q, d = eig3(symmetric)
        out[1,i] = (a*transpose(b))[2,1]
        out[2,i] = (u*diag(s .* s .* s)*transpose(v))[1,2]
        out[3,i] = (q*diag(d .* d)*transpose(q))[2,3]
    end
end

# These identities are independent of sign conventions and do not call a
# factorization. The first is the sine of the 2D polar rotation angle.
function _jet_factor_reference(p)
    a, m, symmetric = _jet_test_matrices(p...)
    off = a[2,1]-a[1,2]
    return off/hypot(tr(a),off), (m*transpose(m)*m)[1,2], (symmetric*symmetric)[2,3]
end

@kernel function _test_branch_jets!(out, space, a, b)
    i = @index(Global, Linear)
    @inbounds begin
        x, y = jet_seed(space, a[i], b[i])
        out[1,i] = abs(x)
        out[2,i] = sign(x)
        out[3,i] = floor(x)
        out[4,i] = min(x,y)
        out[5,i] = max(x,y)
        out[6,i] = clamp(x, -1, 1)
        out[7,i] = atan(y,x)
        out[8,i] = asin(x)
        out[9,i] = acos(x)
        out[10,i] = norm(Vec2(x,y))
        out[11,i] = normalize(Vec2(x,y)).x
        out[12,i] = normalize(Quat(x,y,x,y)).w
    end
end

function test_jets(to)
    @testset "Jet space layouts and precision ($T)" for T in (Float32, Float64)
        V, Q, M = Vec3{T}, Quat{T}, Mat22{T}
        v = V(1,2,3)
        q = Q(1,2,3,4)
        m = M(1,2,3,4)
        for space in (JetSpace((V,T,Q)), JetSpace2((V,T,Q)))
            @test eltype(space) === T && length(space) == 8
            @test isbits(space) && isbitstype(jet_type(space))
            @test sizeof(jet_type(space)) == (space isa JetSpace ? 9 : 73)*sizeof(T)
            x, y, z = @inferred jet_seed(space, v, T(5), q)
            @test jet_value(x) === v && jet_value(y) === T(5) && jet_value(z) === q
            @test typeof(x) === jet_type(space, V)
            @test typeof(z) === jet_type(space, Q)
            @test vcat(jet_gradient(x), transpose(y.grad), jet_gradient(z)) ==
                  Matrix{T}(LinearAlgebra.I, 8, 8)
            @test iszero(jet_gradient(jet_constant(space, v)))
            @test iszero(jet_gradient(jet_constant(space, x)))
            @test iszero(jet_gradient(jet_constant(space, y)))
            @test jet_variable(space, T(8), 4).grad == y.grad
            @test_throws BoundsError jet_variable(space, T(1), 0)
            @test_throws BoundsError jet_variable(space, T(1), 9)
            @test_throws ArgumentError jet_seed(space, q, T(1), v)
        end
        a = @inferred jet_seed(JetSpace(M), m)
        @test jet_value(a) === m
        @test jet_gradient(a) == one(Mat44{T})
        @test jet_gradient(det(a)) == T[4,-2,-3,1]
        @test jet_gradient(a[1,2]) == T[0,1,0,0]
        @test jet_value(inv(a)) ≈ inv(m)
        rect = matrix_from_cols(v, -v)
        r = jet_seed(JetSpace(typeof(rect)), rect)
        @test jet_gradient(r[2,1]) == T[0,0,1,0,0,0]
        @test jet_gradient(tr(transpose(r)*r)) == 2T[1,-1,2,-2,3,-3]
        s = JetSpace(V; width=1)
        j = @inferred jet_directional(s, v, -v)
        @test jet_gradient(j)[:,1] == -v
        @test_throws ArgumentError jet_seed(s, v)
        @test_throws ArgumentError jet_directional(s, v)
        @test_throws ArgumentError jet_directional(s, v, q)
        @test_throws ArgumentError jet_directional(s, v, v, v)
        @test jet_value(v) === v && jet_value(T(3)) === T(3)
        g = Vec2{T}(2,-1)
        h = Mat22{T}(1,0.25,0.25,-3)
        first_order = @inferred jet_variable(JetSpace(2; dtype=T), T(3), Tuple(g))
        second_order = @inferred jet_variable(JetSpace2(2; dtype=T), T(3), g, h)
        @test (first_order^2).grad == (second_order^2).grad == 6g
        @test (second_order^2).hess == 6h + 2outer(g,g)
        @test iszero(jet_variable(JetSpace2(2; dtype=T), T(3), g).hess)
        twist = SpatialVector(v, -v)
        motion = jet_seed(JetSpace(typeof(twist)), twist)
        @test jet_value(motion) === twist
        @test jet_gradient(motion) == one(SpatialMatrix{T})
        @test jet_gradient(spatial_cross(motion, twist)) == -jet_gradient(spatial_cross(twist, motion))

        # A plain value may be on either side of a jet in a generic kernel.
        t = jet_seed(JetSpace(T), T(0.25))
        @test (t*(1//2)).grad[1] == T(0.5)
        @test (pi*t).grad[1] == T(pi)
        @test all(f -> iszero(f(t).grad), (ceil, round, trunc))
        @test jet_gradient(v*t)[:,1] == v
        @test jet_gradient(v/t)[:,1] == -16v
        @test jet_gradient(lerp(q, one(q), t))[:,1] == one(q)-q
        @test jet_gradient(cw_mul(v,j))[:,1] == -cw_mul(v,v)
        @test jet_gradient(cw_div(v,j))[:,1] == V(1)
        @test jet_gradient(cross(v,j))[:,1] == zero(v)
        @test jet_gradient(quat_rotate(one(q),j))[:,1] == -v
        @test jet_gradient(quat_rotate(jet_constant(s,one(q)),v))[:,1] == zero(v)
        for orientation in (one(q),normalize(q),q)
            a = jet_seed(JetSpace2(Q), orientation)
            via_matrix = quat_to_matrix(a)*v
            rotated = quat_rotate(a,v)
            @test jet_value(via_matrix) ≈ jet_value(rotated) rtol=8eps(T)
            @test jet_gradient(via_matrix) ≈ jet_gradient(rotated) rtol=8eps(T)
            @test all(i -> via_matrix[i].hess == rotated[i].hess, 1:3)
        end
        z = V(0,0,1)
        angle = jet_seed(JetSpace(T), zero(T))
        @test jet_gradient(quat_rotate(quat_from_axis_angle(z,angle),v))[:,1] == cross(z,v)
        @test jet_gradient(quat_exp_map(jet_seed(JetSpace(V),zero(v)))) ==
            T[0.5 0 0; 0 0.5 0; 0 0 0.5; 0 0 0]
        @test quat_exp_map(v) ≈ quat_from_axis_angle(normalize(v), norm(v))
        @test quat_exp_map(zero(v)) == one(q)
        @test cross2(Vec2{T}(2,3), Vec2{T}(4,5)) == T(-2)
        @test perp(Vec2{T}(2,3)) == Vec2{T}(-3,2)
    end

    @testset "Half precision jet intermediates" begin
        # A reciprocal square and the length of the last large vector
        # overflow Float16. These final values and derivatives all fit.
        points = Float16[0.5, 0.75, 1]
        refs = [_jet_finite_differences(v -> _jet_half_functions(v[1])[j], (x,))
            for j in 1:6, x in points]
        for space in (JetSpace(Float16), JetSpace2(Float16))
            out = to(Matrix{jet_type(space)}(undef, 6, length(points)))
            launch!(_test_half_jets!, out, space, to(points); ndrange=length(points))
            for (f,(v,g,h)) in zip(Array(out), refs)
                @test f.value ≈ v rtol=4eps(Float16)
                @test f.grad ≈ g rtol=8eps(Float16)
                if space isa JetSpace2
                    @test f.hess ≈ h rtol=8eps(Float16)
                end
            end
        end
    end

    @testset "Jet space validation" begin
        for space in (JetSpace, JetSpace2)
            @test_throws ArgumentError space(0)
            @test_throws ArgumentError space(-2)
            @test_throws ArgumentError space(true)
            @test_throws ArgumentError space(())
            @test_throws ArgumentError space(Int)
            @test_throws ArgumentError space((Vec3f, Float64))
            @test_throws ArgumentError space(2; dtype=Int)
            @test_throws ArgumentError space((Vec3f, Vec2f); dtype=Float64)
            @test_throws ArgumentError jet_seed(space(1), 1.0)
            @test_throws ArgumentError jet_seed(space(1), 1f0, 2f0)
        end
        @test_throws ArgumentError JetSpace(2; width=0)
        @test_throws ArgumentError JetSpace(2; width=1.5)
        @test_throws ArgumentError JetSpace(2; width=true)
        @test_throws ArgumentError jet_type(JetSpace(2), Float64)
        @test_throws ArgumentError jet_type(JetSpace(2), Vec3d)
    end

    @testset "Kernel jets against independent derivatives ($T)" for T in (Float32, Float64)
        V, U = Vec3{T}, Vec2{T}
        samples = U[U(0.125,0.875), U(0.5,0.25), U(0.75,0.625)]
        points = repeat(samples, 87)
        refs = [_jet_finite_differences(p -> _jet_test_curve(p...), x) for x in samples]
        for space in (JetSpace(2; dtype=T), JetSpace2(2; dtype=T))
            out = to(Matrix{jet_type(space)}(undef, 2, length(points)))
            launch!(_test_scalar_jets!, out, space, to(points); ndrange=length(points), sync=true)
            f = Array(out)
            @test all(i -> f[1,i] === f[1,mod1(i,3)] && f[2,i] === f[2,mod1(i,3)], eachindex(points))
            for (i,(x,y)) in enumerate(samples)
                value, grad, hess = refs[i]
                @test f[1,i].value ≈ value atol=32eps(T) rtol=32eps(T)
                @test f[1,i].grad ≈ grad atol=32eps(T) rtol=32eps(T)
                @test f[2,i].value == (1-x)^2 + 100*(y-x*x)^2
                @test f[2,i].grad == T[2*(x-1)-400x*(y-x*x), 200*(y-x*x)]
                if space isa JetSpace2
                    @test jet_hessian(f[1,i]) ≈ hess atol=64eps(T) rtol=64eps(T)
                    @test f[2,i].hess == T[2-400y+1200x*x -400x; -400x 200]
                end
            end
        end

        pose = JetSpace2(V)
        src, dst = V(0.5,-1,0.75), V(-1,0.25,1)
        offsets = V[zero(V), V(1e-4,-2e-4,5e-5), V(-0.2,0.35,0.7)]
        out = to(Vector{jet_type(pose)}(undef, length(offsets)))
        launch!(_test_rotation_jets!, out, pose, to(offsets), src, dst)
        loss = Array(out)
        @test loss[1].grad == cross(dst,src)
        @test loss[1].hess == dot(src,dst)*one(Mat33{T}) - (outer(src,dst)+outer(dst,src))/2
        for i in 2:3
            value, g, h = _jet_finite_differences(offsets[i]) do w
                # Rodrigues' formula avoids differentiating any quaternion operation.
                u, p, q = normalize(Vec3{BigFloat}(w)), Vec3{BigFloat}(src), Vec3{BigFloat}(dst)
                angle = norm(w)
                r = cos(angle)*p + sin(angle)*cross(u,p) + (1-cos(angle))*dot(u,p)*u
                dot(r-q,r-q)/2
            end
            @test loss[i].value ≈ value rtol=32eps(T)
            @test loss[i].grad ≈ g rtol=64eps(T)
            @test loss[i].hess ≈ h rtol=128eps(T)
        end

        m, direction = Mat22{T}(1,2,-1,3), U(-2,1)
        ds = JetSpace((typeof(m),U); width=2)
        proj = to(Vector{jet_type(ds)}(undef, length(points)))
        launch!(_test_directional_jets!, proj, ds, m, to(points), direction)
        for (x, j) in zip(samples, Array(proj))
            @test j.value == dot(x,m*x) + det(m)
            @test j.grad[1] == dot(m*x,x) + dot(m*direction,x) + dot(m*x,direction) + 2det(m)
            @test j.grad[2] == dot(x,x) + 2dot(x,m*x) + tr(m)
        end
    end

    @testset "Local matrix factor derivatives ($T)" for T in (Float32, Float64)
        V = Vec2{T}
        # The origin gives an identity matrix for the polar factor, and
        # distinct diagonal spectra for the other two factorizations.
        points = V[zero(V), V(0.125,0.25), V(-0.25,0.125)]
        refs = [_jet_finite_differences(p -> _jet_factor_reference(p)[j], x)
            for j in 1:3, x in points]
        for space in (JetSpace(2; dtype=T), JetSpace2(2; dtype=T))
            out = to(Matrix{jet_type(space)}(undef, 3, length(points)))
            launch!(_test_factor_jets!, out, space, to(points); ndrange=length(points))
            for (f,(v,g,h)) in zip(Array(out), refs)
                @test f.value ≈ v atol=128eps(T) rtol=64eps(T)
                @test f.grad ≈ g atol=256eps(T) rtol=128eps(T)
                if space isa JetSpace2
                    @test f.hess ≈ h atol=512eps(T) rtol=256eps(T)
                end
            end
        end
        # Repeated values have no unique vector basis. The chosen gap
        # convention keeps the first derivatives finite.
        for m in (zero(Mat33{T}), one(Mat33{T}))
            z = jet_directional(JetSpace(typeof(m); width=1), m, Mat33{T}(0,1,0,1,0,1,0,1,0))
            @test all(a -> all(isfinite, jet_gradient(a)), svd3(z))
            @test all(a -> all(isfinite, jet_gradient(a)), eig3(z))
        end
    end

    @testset "Jet conventions at singular points ($T)" for T in (Float32, Float64)
        a, b = T[0,-1,1,-2,2,NaN], T[0,-1,1,1,1,1]
        for s in (JetSpace(2; dtype=T), JetSpace2(2; dtype=T))
            out = to(Matrix{jet_type(s)}(undef, 12, length(a)))
            launch!(_test_branch_jets!, out, s, to(a), to(b); ndrange=length(a))
            z = Array(out)
            @test z[1,1].grad == T[1,0]
            @test z[2,1].value == one(T)
            @test all(j -> iszero(j.grad), z[2:3,:])
            @test all(j -> j.grad == T[0,1], z[4:5,[1,2,3,6]])
            @test z[6,2].grad == T[1,0] && iszero(z[6,3].grad)
            @test z[7,1].value == zero(T) && iszero(z[7,1].grad)
            @test all(j -> iszero(j.grad), z[8:9,2:5])
            @test z[8,4].value ≈ -T(pi)/2 && z[9,5].value == zero(T)
            @test all(j -> iszero(j.grad), z[10:12,1])
            @test z[12,1].value == one(T)
            @test isnan(z[10,6].value) && z[11,6].value == zero(T) && z[12,6].value == one(T)
            if s isa JetSpace2
                @test all(j -> iszero(j.hess), z[[1,2,3,4,5,6,7,10,11,12],1])
            end
            x, y = jet_seed(s, zero(T), one(T))
            @test (x^y).grad == (x^one(T)).grad == x.grad
            @test iszero((x^x).grad) && iszero((zero(T)^y).grad)
            if s isa JetSpace2
                @test iszero((x^y).hess) && iszero((x^x).hess)
                @test (x^(2y)).hess == T[2 0; 0 0]
            end
        end

        # The quotient derivative is finite even though 1/tiny^2 overflows.
        tiny = T == Float32 ? T(1e-22) : T(1e-170)
        x = jet_seed(JetSpace2(T), one(T))
        y = (tiny*x)/(tiny*(1+x))
        @test y.value == T(0.5)
        @test y.grad[1] ≈ T(0.25) rtol=16eps(T)
        @test y.hess[1,1] ≈ T(-0.25) rtol=16eps(T)
        n = norm(jet_seed(JetSpace2(Vec2{T}), Vec2{T}(tiny,0)))
        @test n.grad == T[1,0]
        @test n.hess ≈ T[0 0; 0 inv(tiny)] rtol=4eps(T)
        for scale in (tiny, inv(tiny))
            r = norm(Vec2(scale*x, scale*(x-1)))
            @test r.grad[1] ≈ scale rtol=4eps(T)
            @test r.hess[1,1] ≈ scale rtol=8eps(T)
        end
        angle = atan(x/tiny)
        @test angle.grad[1] ≈ tiny rtol=4eps(T)
        @test angle.hess[1,1] ≈ -2tiny rtol=8eps(T)
        t = tanh(jet_seed(JetSpace2(T), T(20)))
        @test t.grad[1] ≈ inv(cosh(T(20)))^2 rtol=4eps(T)
        @test t.hess[1,1] ≈ -2*t.grad[1] rtol=4eps(T)
    end
end
