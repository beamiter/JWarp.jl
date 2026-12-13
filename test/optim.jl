function test_optim(to)
    @testset "Adam and SGD ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        u = V(1, -2, 3)
        p0 = T[1, -0.5, 2]
        p, q = to(copy(p0)), to(fill(u, 259))
        opt = Adam((p, q); lr=0.03, betas=(0.8, 0.99))
        x, m, v = Float64.(p0), zeros(3), zeros(3)
        for k in 1:15
            g = T.(sin.(k .+ (1:3)))
            grad = to(g)
            step!(opt, (grad, to(fill(V(g), 259))))
            m = 0.8 .* m .+ 0.2 .* Float64.(g)
            v = 0.99 .* v .+ 0.01 .* Float64.(g) .^ 2
            x = x .- 0.03 .* (m ./ (1-0.8^k)) ./ (sqrt.(v ./ (1-0.99^k)) .+ 1e-8)
            @test Array(p) ≈ x atol=32eps(T)
            @test all(val -> isapprox(val-u, V(x)-V(p0); atol=32eps(T)), Array(q))
            @test Array(grad) == g
        end
        old = Array(p)
        @test opt.iterations == 15
        @test reset!(opt) === opt
        @test iszero(opt.iterations) && all(iszero, Array(opt.first[1])) &&
              all(iszero, Array(opt.second[2]))
        @test_throws DimensionMismatch step!(opt, (to(copy(p0)), to([u])))
        @test_throws ArgumentError step!(opt, (p, to(fill(u, 259))))
        @test Array(p) == old && opt.iterations == 0
        @test_throws ArgumentError Adam(p; betas=(0.1, 1))
        @test_throws ArgumentError Adam(p; eps=0)
        @test_throws ArgumentError Adam((p, p))
        @test_throws ArgumentError SGD(q; nesterov=true)
        @test_throws ArgumentError SGD(p; momentum=0.8, dampening=0.1, nesterov=true)
        @test_throws ArgumentError SGD(p; lr=Inf)
        for nesterov in (true, false)
            damp = nesterov ? 0.0 : 0.1
            r = to(copy(p0))
            sgd = SGD(r; lr=0.1, momentum=0.8, dampening=damp, weight_decay=0.2, nesterov)
            ref, buf = Float64.(p0), zeros(3)
            for k in 1:10
                g = T.(cos.(k .+ (1:3)))
                step!(sgd, to(g); sync=true)
                delta = g + 0.2ref
                buf = k == 1 ? delta : 0.8buf + (1-damp)*delta
                ref -= 0.1*(nesterov ? delta + 0.8buf : buf)
                @test Array(r) ≈ ref atol=16eps(T)
            end
        end
        # A complete optimization step with analytic mesh gradients.
        mesh = Mesh(to([V(0), V(1, 0, 0), V(0, 1, 0)]), [1, 2, 3])
        src = to([V(0.25, 0.25, 0.5), V(0.25, 0.5, -1)])
        d, loss = to(zeros(T, 2)), to(zeros(T, 1))
        solver = SGD(src; lr=0.25)
        tape = Tape()
        for _ in 1:4
            reset!(tape)
            batch_mesh_distances!(d, mesh, src; signed=false, tape)
            array_sum!(loss, d; tape)
            backward!(tape, loss)
            @test step!(solver, tape) === solver
        end
        @test Array(src) == [V(0.25, 0.25, 0), V(0.25, 0.5, 0)]
    end
end
