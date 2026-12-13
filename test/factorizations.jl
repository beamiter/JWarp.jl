import LinearAlgebra, Random

@kernel function _test_factor!(out, input)
    i = @index(Global, Linear)
    @inbounds begin
        m = input[i]
        n = Mat22{eltype(m)}(m[1, 1], m[2, 1], m[1, 2], m[2, 2])
        out[i] = (qr3(m), eig3(m+transpose(m)), svd3(m), svd2(n))
    end
end

function test_factorizations(to)
    @testset "Small matrix decompositions ($T)" for T in (Float32, Float64)
        rng = Random.Xoshiro(1729)
        M, V = Mat33{T}, Vec3{T}
        u, v = V(-1, 2, -3), V(3, 2, 1)
        matrices = M[zero(M), one(M), -one(M), outer(u, v), matrix_from_cols(u, v, 2u+v),
            matrix_from_cols(V(0), v, 2v), diag(V(3, 2, -1)), diag(V(0, 0, 1)),
            diag(V(-1, 1, 1)), diag(V(1, eps(T), -eps(T)^2))]
        append!(matrices, [M(randn(rng, T, 3, 3)) for _ in 1:121])
        push!(matrices, matrices[end]*T(1e20), matrices[end]*T(1e-20))
        Result = Tuple{Tuple{M,M},Tuple{M,V},Tuple{M,V,M},Tuple{Mat22{T},Vec2{T},Mat22{T}}}
        out = to(Vector{Result}(undef, length(matrices)))
        launch!(_test_factor!, out, to(matrices); sync=true)
        tol = 64eps(T)
        for (m, ((q, r), (basis, d), full, small)) in zip(matrices, Array(out))
            scale = max(floatmin(T), maximum(abs, m))
            @test all(isfinite, r)
            @test LinearAlgebra.istriu(r)
            @test q*transpose(q) ≈ one(M) atol=tol
            @test det(q) ≈ one(T) atol=tol
            @test q*r ≈ m atol=tol*scale
            @test det(basis) ≈ one(T) atol=tol
            @test transpose(basis)*basis ≈ one(M) atol=tol
            @test basis*diag(d)*transpose(basis) ≈ m+transpose(m) atol=tol*scale
            eigen = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(Matrix(m+transpose(m))))
            @test sort(collect(d)) ≈ eigen atol=tol*scale
            n = Mat22{T}(m[1, 1], m[2, 1], m[1, 2], m[2, 2])
            for (a, (left, s, right)) in ((m, full), (n, small))
                @test left*transpose(left) ≈ one(a) atol=tol
                @test right*transpose(right) ≈ one(a) atol=tol
                @test left*diag(s)*transpose(right) ≈ a atol=tol*scale
                @test collect(abs.(s)) ≈ LinearAlgebra.svdvals(Matrix(a)) atol=tol*scale
                @test s[1] >= s[2] >= 0
                if length(s) == 3
                    @test s[2] >= abs(s[3])
                    @test det(left) ≈ one(T) atol=tol
                    @test det(right) ≈ one(T) atol=tol
                end
            end
        end
    end
end
