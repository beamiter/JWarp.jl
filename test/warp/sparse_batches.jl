function sparse_batch_results(to, a, angles)
    data = Array(angles)
    batch = hcat((circshift(data, j) for j in (0, 3, 5, 11, 17))...)
    x, y, seed = map(to, (batch, reverse(batch; dims=2), circshift(batch, (1, 0))))
    solves = solve_results(a, x)
    tape = Tape()
    bsr_mv!(y, a, x; alpha=0.75, beta=-0.5, algorithm=:columns, tape)
    backward!(tape, y; seed)
    return (; batch_mv=y, batch_mv_dx=gradient(tape, x), batch_mv_dy=gradient(tape, y),
        batch_mv_dA=gradient(tape, a.values), solves...)
end

function solve_results(a, rhs)
    n, nrhs = size(rhs)
    out = similar(rhs)
    solve_batch = Array{Float32}(undef, n, nrhs, 8)
    solve_relative = Matrix{Float32}(undef, nrhs, 8)
    for (j, method) in enumerate((:cg, :cr, :bicgstab, :gmres))
        solver = KrylovSolve(a; nrhs, method, residual=:fresh, tol=2e-6,
            maxiter=64, restart=method == :gmres ? 8 : nothing)
        for warm in (false, true)
            warm && bsr_scale!(a, 2)
            solve!(out, solver, rhs; x0=warm ? out : nothing)
            @assert all(Array(solver.converged))
            solve_batch[:, :, 2j-1+warm] = Array(out)
            solve_relative[:, 2j-1+warm] = Array(solver.relative_residual)
        end
        bsr_scale!(a, 0.5)
    end
    return (; solve_batch, solve_relative)
end

# Independent host check of both implementations. The two solvers can
# stop at different iterations, so evaluate each residual at its own x.
function check_relative_residuals(angles, solutions, relative; periodic)
    shifts = periodic ? (0, 1, 25) : (0, 3, 5, 11, 17)
    n = length(angles)
    measured = similar(relative, Float64)
    for k in axes(solutions, 3), (j, shift) in enumerate(shifts)
        b = circshift(Float64.(angles), shift)
        x = Float64.(solutions[:, j, k])
        warm = iseven(k)
        ax = similar(b)
        for i in eachindex(b)
            left = i > 1 ? x[i-1] : periodic ? x[end] : 0.0
            right = i < n ? x[i+1] : periodic ? x[1] : 0.0
            if periodic
                ax[i] = (4 + ((i-1)%8)/8 + warm)*x[i] - left - right
            else
                ax[i] = (warm ? 2 : 1)*(4*x[i] - left - right)
            end
        end
        measured[j, k] = norm(ax - b) / norm(b)
    end
    @test all(r -> 0 <= r <= 2e-6, relative)
    # Allow for Float32 rounding in each three-term row product.
    @test maximum(abs, measured .- relative) <= 5e-8
end
