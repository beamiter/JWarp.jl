function _jacobian_reference(columns, motions, points)
    T = eltype(eltype(motions))
    j = zeros(T, 6length(columns), length(motions))
    for (i, ids) in enumerate(columns), k in ids
        s = motions[k]
        w, v = spatial_top(s), spatial_bottom(s)
        p = points === nothing ? zero(v) : points[i]
        j[(6i-5):(6i-3), k] = w
        j[(6i-2):6i, k] = v + cross(w, p)
    end
    return j
end

function _mass_reference(j, inertias)
    T = eltype(j)
    mass = zeros(T, size(j, 2), size(j, 2))
    for (i, inertia) in enumerate(inertias)
        row = j[(6i-5):6i, :]
        mass += transpose(row)*inertia*row
    end
    return mass
end

function test_jacobians(to)
    @testset "Articulated Jacobian topology ($to)" begin
        for parent in ([0, 1, 3], [2, 3, 1], [0, 3, 2], [0, 3], [0, -1])
            @test_throws ArgumentError SpatialJacobianPlan(to(parent))
        end
        @test_throws ArgumentError SpatialJacobianPlan(to([0, 1]), [1, -1])
        @test_throws ArgumentError SpatialJacobianPlan(to([0, 1]), typemax(Int32))
        @test_throws ArgumentError SpatialJacobianPlan(to([0, 1]), typemax(Int32)-1)
        @test_throws ArgumentError SpatialJacobianPlan(to([0]); index_base=2)
        @test_throws DimensionMismatch SpatialJacobianPlan(to([0, 1]), [1])
        # Ensure overflow is checked before allocating large block arrays.
        @test_throws ArgumentError SpatialJacobianPlan(to(collect(0:65535)))
        for n in (0, 5)
            p = SpatialJacobianPlan(to(zeros(Int32, n)), 0)
            @test size(p) == (n, 0)
            j = spatial_jacobian(p, to(SpatialVectorf[]))
            @test bsr_nnz(j) == 0
            @test Array(j*to(Float32[])) == zeros(SpatialVectorf, n)
        end
    end
    @testset "Spatial velocity, power and kinetic energy ($to, $T)" for T in (Float32, Float64)
        # A branched tree with a parent numbered after its children, plus
        # an independent prismatic joint. Two links have no local velocity.
        V, S = Vec3{T}, SpatialVector{T}
        links = [4, 1, 1, 0, 6, 0]
        widths = [1, 0, 2, 1, 1, 0]
        rows = [[1, 4], [1, 4], [1, 2, 3, 4], [4], [5], Int[]]
        plan = SpatialJacobianPlan(to(links), to(widths))
        p0 = SpatialJacobianPlan(to(Int32.(links .- 1)), widths; index_base=0)
        @test Array(plan.offsets) == Array(p0.offsets) == [1, 3, 5, 9, 10, 11, 11]
        @test Array(plan.columns) == Array(p0.columns) == vcat(rows...)
        @test size(plan) == (6, 5)
        @test size(JWarp.Adapt.adapt(Array, plan)) == (6, 5)
        ex, ey, ez = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        axes = [S(ez, -ey), S(V(0), ey), S(ex, ez), S(ey, V(0)), S(V(0), ex)]
        points = [V(i/2, 1-i/4, i%2) for i in 1:6]
        q = T[1, -0.5, 0.25, 2, 0.75]
        forces = [S(V(1, 2i, -1), V(0.5, -i, 1)) for i in 1:6]
        ds = to(copy(axes))
        x = Vec3SoA(to(copy(points)))
        qd = to(copy(q))
        J = spatial_jacobian(plan, ds; points=x)
        @test bsr_nnz(J)==10
        @test_throws DimensionMismatch spatial_jacobian(plan, to(axes[1:4]))
        @test_throws DimensionMismatch spatial_jacobian(plan, ds; points=to(points[2:end]))
        @test_throws ArgumentError spatial_jacobian!(J, p0, ds)
        twists = Array(J*qd)
        torques = Array(bsr_transposed(J)*to(forces))
        ref = _jacobian_reference(rows, axes, points)
        @test reinterpret(T, twists) ≈ ref*q
        @test torques ≈ transpose(ref)*reinterpret(T, forces)
        @test dot(twists, forces) ≈ dot(q, torques)
        @test spatial_jacobian!(J, plan, ds; sync=true) === J
        @test reinterpret(T, Array(J*qd)) ≈ _jacobian_reference(rows, axes, nothing)*q
        t = Tape()
        spatial_jacobian!(J, plan, ds; tape=t)
        @test iszero(tape_bytes(t))
        @test Array(jvp(t, J.values, ds=>ds)) == Array(J.values)
        backward!(t, J.values; seed=J.values)
        @test Array(gradient(t, ds)) == [count(r -> i in r, rows)*axes[i] for i in 1:5]

        masses = T[1, 2, 1, 2, 1, 2]
        offsets = [V(i/8, 0.25, -0.5) for i in 1:6]
        inertia = diag(V(2, 1, 3))
        blocks = spatial_inertia.(masses, offsets, Ref(inertia))
        @test all(a -> a == transpose(a), blocks)
        @test eltype(blocks) == SpatialMatrix{T}
        inertias = to(blocks)
        reset!(t)
        out = similar(qd)
        spatial_jacobian!(J, plan, ds; points=x, tape=t)
        M = spatial_mass(J, inertias; tape=t)
        bsr_mv!(out, M, qd; tape=t)
        mass = _mass_reference(ref, blocks)
        @test size(M) == (5, 5)
        @test_throws DimensionMismatch spatial_mass(J, to(blocks[1:4]))
        @test Array(out) ≈ mass*q
        twice_energy = sum(1:6) do i
            w = spatial_top(twists[i])
            v = velocity_at_point(twists[i], offsets[i])
            dot(w, inertia*w)+masses[i]*dot(v, v)
        end
        @test dot(q, Array(out)) ≈ twice_energy
        solved = similar(qd)
        solve_spd!(solved, M, out; jacobi=true, tol=50eps(T), maxiter=64)
        @test Array(solved) ≈ q rtol=200eps(T)

        # A nonsymmetric seed tests both appearances of J in J' * I * J.
        seed = T[0.5, -0.25, 1.5, -1, 2]
        backward!(t, out; seed=to(seed))
        @test Array(gradient(t, qd)) ≈ mass*seed
        dx = [V(0.25, i/8, -0.75) for i in 1:6]
        du = [S(V(i/4, -1, 0), V(0.5, 1, -1)) for i in 1:5]
        dI = [one(SpatialMatrix{T})*T(i/8) for i in 1:6]
        dq = T[-1, 0.125, -0.25, 1, 1.5]
        direction = jvp(t, out, x=>to(dx), ds=>to(du), inertias=>to(dI), qd=>to(dq))
        function eval_at(h)
            a = _jacobian_reference(rows, axes+h*du, points+h*dx)
            return _mass_reference(a, blocks+h*dI)*(q+h*dq)
        end
        h = cbrt(eps(T))
        finite = (eval_at(h)-eval_at(-h))/(2h)
        @test Array(direction) ≈ finite rtol=35h^2
        vjp =
            sum(dot(Array(gradient(t, a)), v) for (a, v) in ((x, dx), (ds, du), (inertias, dI), (qd, dq)))
        @test vjp ≈ dot(seed, Array(direction)) rtol=100eps(T)
        @test all(iszero, Array(gradient(t, J.values)))
    end
end
