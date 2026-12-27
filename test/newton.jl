@inline _cubic_residual(x, p) = x^3-p
@inline _positive_log(x) = x > 0 ? log(x) : oftype(x, NaN)
@inline _coupled_residual(x, p, k) = Vec2(x.x+x.y^2-p.x, x.y-k*x.x-p.y*p.z)
@inline _linear_residual(x, p, a, b) = a*x-p*b
@inline _ellipsoid_field(x, weights) = dot(weights, cw_mul(x,x))-1

@kernel function _test_newton_products!(out, params, f, x0, dp, seed, args)
    i = @index(Global, Linear)
    @inbounds begin
        p = params[i]
        r = local_newton(f, x0, p, args...)
        out[i] = (r, newton_jvp(f,r,p,dp,args...), newton_vjp(f,r,p,seed,args...))
    end
end

function _newton_batch(to, f, x0::X, params::Vector{P}, dp, seed, args...) where {X,P}
    R = NewtonResult{X,eltype(X),Nothing}
    out = to(Vector{Tuple{R,X,P}}(undef, length(params)))
    launch!(_test_newton_products!, out, to(params), f, x0, dp, seed, args)
    return Array(out)
end

@kernel function _test_level_products!(out, queries, weights, dp, seed)
    i = @index(Global, Linear)
    @inbounds begin
        p = queries[i]
        r = project_level_set(_ellipsoid_field, p, weights)
        out[i] = (r, newton_jvp(_ellipsoid_field,r,p,dp,weights),
            newton_vjp(_ellipsoid_field,r,p,seed,weights))
    end
end

# Independent Schur complement of the ellipsoid's KKT system. The upper
# block is diagonal, so this needs only componentwise division and dot.
function _ellipsoid_tangent(weights, point, multiplier, v)
    g = 2*cw_mul(weights,point)
    diagonal = typeof(g)(1) + 2multiplier*weights
    z, h = cw_div(v,diagonal), cw_div(g,diagonal)
    return z - h*(dot(g,z)/dot(g,h))
end

function test_newton(to)
    @testset "Damped Newton termination ($T)" for T in (Float32,Float64)
        z, u = zero(T), one(T)
        at_root = @inferred local_newton(_cubic_residual, u, u; maxiter=0)
        @test isbits(at_root) && at_root.converged && at_root.iterations == 0
        @test at_root.x == u && at_root.residual_norm == z && at_root.multiplier === nothing
        @test local_newton(_cubic_residual, z, u).info == 1
        @test local_newton(_cubic_residual, T(0.1), u; maxiter=0).info == -1
        @test local_newton(_cubic_residual, T(0.1), u; maxbacktracks=0).info == -2
        @test local_newton(_cubic_residual, T(NaN), u).info == -3
        @test local_newton(x -> sqrt(x)-1, z).info == -3
        @test local_newton(_cubic_residual, u, u; maxiter=-1).info == -4
        @test local_newton(_cubic_residual, u, u; atol=-1).info == -4
        @test local_newton(_cubic_residual, u, u; rtol=Inf).info == -4
        # A nonfinite trial must be rejected without losing the previous iterate.
        bad_trial = local_newton(_positive_log, T(100); maxbacktracks=0)
        @test bad_trial.info == -2 && bad_trial.x == T(100) && bad_trial.iterations == 0
        recovered = local_newton(_positive_log, T(100))
        @test recovered.converged && recovered.backtracks > 0 && recovered.x ≈ u
        repeated = local_newton(_cubic_residual, z, z)
        @test repeated.converged
        @test isnan(newton_jvp(_cubic_residual, repeated, z, u))
        @test isnan(newton_vjp(_cubic_residual, repeated, z, u))
        @test local_newton(x -> Vec2{T}(1), Vec2{T}(0)).info == 1
    end

    @testset "Local roots and implicit products ($T)" for T in (Float32,Float64)
        n = 131
        V, P = Vec2{T}, Vec3{T}
        roots = T[0.75+(i%13)/16 for i in 1:n]
        cubic = _newton_batch(to, _cubic_residual, T(0.1), roots.^3, T(1.5), T(-2))
        for ((r,dx,dp),x) in zip(cubic, roots)
            @test r.info == 0 && r.converged && r.backtracks > 0
            @test r.x ≈ x rtol=8eps(T)
            @test dx ≈ T(1.5)/(3x^2) rtol=16eps(T)
            @test dp ≈ -2/(3x^2) rtol=16eps(T)
        end
        # Distinct state and parameter dimensions, with a nonsymmetric
        # Jacobian. Both directions have a closed-form solution.
        k, d, w = T(0.5), P(1,-2,0.5), V(-1,2)
        truth = [V((i%11-5)/8,(i%7+1)/8) for i in 1:n]
        params = [P(q.x+q.y^2, q.y-k*q.x, 1) for q in truth]
        batch = _newton_batch(to, _coupled_residual, zero(V), params, d, w, k)
        for ((r,dx,dp),p,q) in zip(batch,params,truth)
            @test r.info == 0 && r.converged
            @test r.x ≈ q atol=16eps(T)
            a = Mat22{T}(1,-k,2q.y,1)
            b = T[1 0 0; 0 p.z p.y]
            @test dx ≈ inv(a)*(b*d) atol=32eps(T)
            @test dp ≈ transpose(b)*inv(transpose(a))*w atol=32eps(T)
            @test dot(dx,w) ≈ dot(d,dp) atol=32eps(T)
        end
        # The first column requires a row swap. A scalar parameter drives
        # all four equations.
        a = Mat44{T}(0,1,0,0, 1,0,0,0, 0,0,2,0, 0,0,0,0.5)
        b = Vec4{T}(1,2,3,4)
        r, dx, dp = only(_newton_batch(to, _linear_residual, zero(b), T[2], T(1), b, a, b))
        @test r.converged && r.iterations == 1 && r.x == 2*inv(a)*b
        @test dx == inv(a)*b && dp == dot(b,dx)
    end

    @testset "Closest points and sensitivities ($V)" for V in (Vec2f,Vec3f,Vec2d,Vec3d)
        T, n = eltype(V), 131
        weights = V(ntuple(k -> T(k)/2, length(V)))
        dp = V(ntuple(k -> T(k), length(V)))
        seed = V(ntuple(k -> T(1-k), length(V)))
        points = [normalize(V(ntuple(k -> T(cos(k*i+0.3)), length(V)))) ./ sqrt.(weights)
            for i in 1:n]
        multipliers = T[(i%9-2)/24 for i in 1:n]
        queries = [x + (2t)*cw_mul(weights,x) for (x,t) in zip(points,multipliers)]
        push!(queries, zero(V))
        R = NewtonResult{V,T,T}
        out = to(Vector{Tuple{R,V,V}}(undef, n+1))
        launch!(_test_level_products!, out, to(queries), weights, dp, seed)
        results = Array(out)
        for ((r,d,g),x,t) in zip(results,points,multipliers)
            @test r.converged && r.residual_norm <= 32eps(T)
            @test r.x ≈ x atol=32eps(T)
            @test r.multiplier ≈ t atol=32eps(T)
            @test d ≈ _ellipsoid_tangent(weights,x,t,dp) atol=128eps(T)
            @test g ≈ _ellipsoid_tangent(weights,x,t,seed) atol=128eps(T)
        end
        failed, d, g = last(results)
        @test !failed.converged && failed.info == length(V)+1 && failed.x == zero(V)
        @test all(isnan,d) && all(isnan,g)
    end
end
