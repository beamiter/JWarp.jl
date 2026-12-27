import LinearAlgebra

# Variable diagonal and edge weights. The endpoint rows have only one neighbor.
@inline function stencil_row(x, i, d, edge, scale)
    @inbounds begin
        v = d[i]*x[i]
        i > 1 && (v -= edge[i-1]*x[i-1])
        i < length(x) && (v -= scale*edge[i]*x[i+1])
        return v
    end
end

function stencil_problem(to, n, scale)
    d = Float32[4 + 0.125*(i%7) for i in 1:n]
    edge = Float32[0.5 + 0.125*(i%3) for i in 1:n-1]
    ref = LinearAlgebra.Tridiagonal(-edge, d, -scale*edge)
    a = LinearOperator((n,n), stencil_row, to(copy(d)), to(copy(edge)), scale)
    return a, ref
end

function test_linear_operator(to)
    test_operator_derivatives(to)
    @testset "Matrix-free $method" for method in (:cg, :cr, :bicgstab, :gmres)
        n = 263
        a, ref = stencil_problem(to, n, method in (:cg, :cr) ? 1f0 : -0.5f0)
        expected = Float32[j == 2 ? 0 : cos(i*j) for i in 1:n, j in 1:4]
        rhs = to(ref*expected)
        x = to(copy(expected))
        y = fill!(similar(x), Float32(NaN))
        @test size(a) == size(ref)
        @test eltype(a) == Float32
        @test LinearAlgebra.mul!(y, a, x) === y
        @test Array(y) ≈ Array(rhs)
        @test LinearAlgebra.mul!(y, a, x, 0.75, -0.25) === y
        @test Array(y) ≈ Array(rhs)/2
        @test Array(a*x) ≈ Array(rhs)
        prec = to(inv.(ref.d))
        plan = KrylovSolve(a; nrhs=4, M=prec, method, tol=1f-5, residual=:fresh)
        solve!(y, plan, rhs)
        @test all(Array(plan.converged))
        @test Array(y) ≈ expected rtol=2f-5
        @test Array(plan.iterations)[2] == 0
        a.values .+= 1f0
        ref.d .+= 1f0
        solve!(rhs, plan, rhs; x0=y)
        @test all(Array(plan.converged))
        @test Array(rhs) ≈ ref \ ((ref - LinearAlgebra.I)*expected) rtol=2f-5
        @test_throws ArgumentError KrylovSolve(a; working_dtype=Float64)
        @test_throws ArgumentError LinearAlgebra.mul!(x, a, x)
        @test_throws ArgumentError record!(() -> a*x, Tape())
        @test_throws ArgumentError solve!(a.values, KrylovSolve(a), similar(a.values))
        if method == :cg
            b = to(ref*expected[:,1])
            z = fill!(similar(b), 0)
            @test cg!(z, a, b; M=LinearOperator(prec), tol=2f-5).converged
            @test Array(z) ≈ expected[:,1] rtol=4f-5
        end
    end
    @testset "Dense, diagonal and packed operators" begin
        m = [4.0 -1 0; -1 5 -1; 0 -1 6]
        b = [1.0 0; 2 3; 4 5]
        for (src, ref) in ((to(copy(m)), m), (to(diag(m)), LinearAlgebra.Diagonal(diag(m))))
            s = KrylovSolve(src; nrhs=2, working_dtype=Float32, tol=1e-5, residual=:fresh)
            y = to(copy(b))
            solve!(y, s, y)
            @test Array(y) ≈ ref \ b rtol=2e-5
            @test all(Array(s.converged))
            @test Array(s.absolute_residual) ≈ [norm(ref*Array(y)[:,j]-b[:,j]) for j in 1:2] atol=2e-14
            src .*= 2
            solve!(y, s, to(b))
            @test Array(y) ≈ ref \ (b/2) rtol=2e-5
        end

        blocks = [Mat22f(3,-1,-1,4), Mat22f(6,1,1,6)]
        a = LinearOperator(to(blocks))
        x = to([Vec2f(1,2), Vec2f(3,-4)])
        rhs = a*x
        @test Array(rhs) == [Vec2f(1,7), Vec2f(14,-21)]
        solve!(rhs, KrylovSolve(a; M=to(inv.(blocks))), rhs)
        @test Array(rhs) ≈ Array(x)
        rect = LinearOperator(to(m[1:2,:]))
        @test Array(rect*to(b)) ≈ m[1:2,:]*b
        @test_throws DimensionMismatch KrylovSolve(rect)
        @test_throws DimensionMismatch rect*to(b[1:2,:])
        @test_throws ArgumentError rect*to(Float32.(b))
        @test_throws ArgumentError LinearOperator(to([1,2,3]))
        @test_throws ArgumentError LinearOperator((-1,1), stencil_row, to(diag(m)))
        @test_throws ArgumentError LinearOperator((2,2), (v,i,d) -> x[i]*v[i], x)
        @test_throws DimensionMismatch KrylovSolve(to(m); M=to([1.,2.]))
    end
    if to === identity
        a, _ = stencil_problem(to, 7, 1f0)
        p = KrylovSolve(a)
        resize!(a.args[1], 3)
        @test_throws ArgumentError a*ones(Float32, 7)
        @test_throws ArgumentError solve!(zeros(Float32,7), p, ones(Float32,7))
    end
end

function test_operator_derivatives(to)
    @testset "Operator product adjoints and tangents" begin
        for data in ([2.0 0 -1; 0 1 4], [2.0, 3, 5])
            m = data isa Vector ? LinearAlgebra.Diagonal(data) : data
            input = [1.0 0; 2 3; 4 5]
            v, x = to(copy(data)), to(copy(input))
            y = to(fill(1.0, size(m,1), 2))
            seed = reshape(Float64.(1:length(y)), size(y))
            t = Tape()
            record!(t) do
                LinearAlgebra.mul!(y, LinearOperator(v), x, 0.5, -2)
            end
            @test Array(y) == (0.5*m*input .- 2)
            @test tape_bytes(t) == sizeof(x) + sizeof(v)
            fill!(x, 0)
            fill!(v, 0)
            backward!(t, y; seed=to(copy(seed)))
            grad = 0.5*seed*transpose(input)
            @test Array(gradient(t, v)) == (data isa Vector ? diag(grad) : grad)
            @test Array(gradient(t, x)) == 0.5*transpose(m)*seed
            @test Array(gradient(t, y)) == -2seed
            @test Array(jvp(t, y, v=>to(copy(data)), x=>to(copy(input)), y=>1)) == (m*input .- 2)
        end
        a = Mat22f(1,2,-1,4)
        b = Vec2f(3,-2)
        v, x = to([a]), to([b])
        t = Tape()
        y = record!(() -> LinearOperator(v)*x, t)
        g = Vec2f(0.5,1.5)
        backward!(t, y; seed=g)
        @test only(Array(gradient(t,v))) == outer(g,b)
        @test only(Array(gradient(t,x))) == transpose(a)*g
        @test only(Array(jvp(t, y, x=>g))) == a*g
    end
end
