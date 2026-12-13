# Independent host reference using a Gram matrix for embedded simplices
# and a dense solve. The gradients of the last N-1 basis functions are the
# columns of the transposed left inverse of the cell's edge matrix.
function _reference_field(points, cells, diff, mass, load, fixed, prescribed, lumped)
    n = length(points)
    a = zeros(n, n)
    operators = Matrix{Float64}[]
    for (cell, ids) in enumerate(cells)
        N = length(ids)
        indices = collect(ids)
        edges = hcat([collect(points[i]-points[ids[1]]) for i in ids[2:end]]...)
        gram = transpose(edges)*edges
        volume = sqrt(det(gram))/factorial(N-1)
        cols = edges/gram
        g = hcat(-sum(cols; dims=2), cols)
        push!(operators, g)
        m = [lumped ? Float64(i==j) : (1+(i==j))/(N+1) for i in 1:N, j in 1:N]
        a[indices, indices] .+= volume .* (diff[cell]*transpose(g)*g + (mass[cell]/N)*m)
    end
    b = load - a[:, fixed]*prescribed[fixed]
    b[fixed] = prescribed[fixed]
    a[:, fixed] .= 0
    a[fixed, :] .= 0
    for i in findall(fixed)
        a[i, i] = 1
    end
    x = a \ b
    values = [Vec3d(g*x[collect(ids)]) for (g, ids) in zip(operators, cells)]
    return x, values
end

function test_fem_ad(to)
    @testset "P1 shape, material and boundary derivatives ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        pts = [V(0.1, -0.1, 0), V(1, 0.1, 0), V(0, 1, 0.2), V(0, 0, 1), V(1, 1, 1.125)]
        for cells in ([(1, 2), (2, 3)], [(1, 2, 3), (2, 4, 3)], [(1, 2, 3, 4), (2, 4, 3, 5)]),
            lumped in (false, true)

            n = length(first(cells))+1
            mask = Bool[i == 1 || i == n for i in 1:n]
            data = (pts[1:n], T[1.2, 0.7], T[1.5, 2], T[i/7 for i in 1:n], T[1-i/5 for i in 1:n])
            delta = ([V(sin(i), cos(i), i/5)/4 for i in 1:n], T[-0.125, 0.25], T[0.4, -0.2],
                T[i/10 for i in 1:n], T[0.05-i/20 for i in 1:n])
            device = map(a -> to(copy(a)), data)
            coords, diffusion, mass, rhs, prescribed = device
            space = P1Space(coords, cells)
            x = similar(rhs)
            field = similar(coords, length(cells))
            fixed = to(mask)
            tape = Tape(checkpoint_interval=3)
            a = record!(tape) do
                matrix = fem_assemble(space; diffusion, mass, lumped)
                fem_dirichlet!(matrix, rhs, space, fixed, prescribed)
                solve_spd!(x, matrix, rhs; tol=16eps(T), maxiter=64, jacobi=true)
                fem_gradient!(field, space, x)
                matrix
            end
            @test length(tape) == 4 && tape_bytes(tape) > 0
            function expected(s)
                p = Vec3d.(data[1]) .+ s .* Vec3d.(delta[1])
                d, m, f, u = map(2:5) do i
                    Float64.(data[i]) .+ s .* Float64.(delta[i])
                end
                _reference_field(p, cells, d, m, f, mask, u, lumped)
            end
            h = 1.0e-5
            lo, hi, base = expected(-h), expected(h), expected(0.0)
            directions = map((x, d) -> x=>to(d), device, delta)
            eps_fd = T === Float32 ? 3e-5 : 2e-9
            dy = map(y -> Array(jvp(tape, y, directions...)), (x, field))
            for (i, y) in enumerate((x, field))
                @test Array(y) ≈ base[i] atol=eps_fd
                @test dy[i] ≈ (hi[i] .- lo[i]) ./ (2h) atol=eps_fd
            end
            weights = (T[1/i for i in 1:n], [V(0.3, -1, 0.2), V(1, 0.5, -0.25)])
            backward!(tape, x=>to(weights[1]), field=>to(weights[2]))
            lhs = dot(dy[1], weights[1]) + dot(dy[2], weights[2])
            rhs_product = sum(dot(Array(gradient(tape, device[i])), delta[i]) for i in 1:5)
            @test lhs ≈ rhs_product atol=eps_fd
            @test all(iszero, Array(gradient(tape, rhs))[mask])
            @test all(iszero, Array(gradient(tape, prescribed))[.!mask])
            @test all(iszero, Array(gradient(tape, a.values)))
            @test sum(Array(gradient(tape, coords))) ≈ V(0) atol=eps_fd
            @test all(iszero, Array(jvp(tape, field, coords=>V(1, 2, 3))))
        end

        # A shared array controls two forms. Sum all entries so the stiffness
        # drops out, leaving the total mass times the area.
        xy = to([V(0), V(1, 0, 0), V(0, 1, 0)])
        space = P1Space(xy, [(1, 2, 3), (1, 1, 2)])
        coefficient = to(T[2, 3])
        tape = Tape()
        a = fem_assemble(space; diffusion=coefficient, mass=coefficient, tape)
        backward!(tape, a.values; seed=one(T))
        @test Array(gradient(tape, coefficient)) ≈ T[0.5, 0]
        @test sum(Array(jvp(tape, a.values, coefficient=>one(T)))) ≈ T(0.5)
        @test Array(gradient(tape, xy)) ≈ [V(-1, -1, 0), V(1, 0, 0), V(0, 1, 0)]
        reset!(tape)
        b, fixed = to(T[1, 2, 3]), to(Bool[1, 0, 0])
        record!(tape) do
            fem_assemble!(a, space; diffusion=1, mass=0)
            fem_dirichlet!(a, b, space, fixed, 2)
        end
        backward!(tape, b; seed=one(T))
        @test Array(gradient(tape, b)) == T[0, 1, 1]
        @test Array(jvp(tape, b, b=>one(T))) == T[0, 1, 1]
    end
end
