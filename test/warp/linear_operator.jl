@inline function diffusion_row(x, i, d)
    n = length(x)
    @inbounds return d[i]*x[i] - (x[i == 1 ? n : i-1] + x[i == n ? 1 : i+1])
end

function operator_results(to, angles)
    data = Array(angles)
    n = length(data)
    d = to(Float32[4 + (i%8)*0.125 for i in 0:n-1])
    op = LinearOperator((n,n), diffusion_row, d)
    rhs = to(hcat((circshift(data, j) for j in (0, 1, 25))...))
    out = similar(rhs)
    plan = KrylovSolve(op; nrhs=3, M=inv.(d), tol=2f-6, residual=:fresh, maxiter=64)
    solve!(out, plan, rhs)
    @assert all(Array(plan.converged))
    cold = Array(plan.relative_residual)
    first = copy(out)
    d .+= 1f0
    solve!(out, plan, rhs; x0=out)
    @assert all(Array(plan.converged))
    return (; operator_solve=cat(Array(first), Array(out); dims=3),
        operator_relative=hcat(cold, Array(plan.relative_residual)))
end
