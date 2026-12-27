# A ring of masses attached to unit springs, with an adjustable set of
# longer braces. Each column gives a separate external force. Run on CPU
# or add --cuda to capture assembly and all three solves in one graph.
using JWarp
include("backend.jl")

@kernel function spring_entries!(rows, cols, values, count, setting, n)
    i = @index(Global, Linear)
    @inbounds begin
        braces = Int(setting[1])
        if i == 1
            count[1] = n + 4*(n + braces)
        end
        rows[i] = cols[i] = i
        values[i] = 1.0
        # Each edge contributes k * (e_i - e_j) * (e_i - e_j)'.
        for edge in 0:1
            k = edge == 0 ? 2.0 : 0.75
            j = 1 + (i + edge*(4 + braces%17))%n
            start = n + 4*(i-1 + edge*n)
            rows[start+1] = rows[start+3] = i
            rows[start+2] = rows[start+4] = j
            cols[start+1] = cols[start+4] = i
            cols[start+2] = cols[start+3] = j
            values[start+1] = values[start+2] = k
            values[start+3] = values[start+4] = -k
        end
    end
end

function spring_network(n=257)
    rows = to_device(zeros(Int32, 9n))
    cols, count = similar(rows), similar(rows, 1)
    values = similar(rows, Float64)
    setting = to_device(Int32[0])
    a = BSRBuffer(n, n, similar(values, 5n))
    workspace = BSRTripletWorkspace(a, 9n)
    loads = to_device([sinpi(2i*j/n) for i in 1:n, j in (1, 4, 17)])
    solver = KrylovSolve(a; nrhs=3, tol=1e-10, maxiter=100, residual=:fresh)
    u = similar(loads)
    function assemble_and_solve!()
        launch!(spring_entries!, rows, cols, values, count, setting, n; ndrange=n)
        bsr_set_from_triplets!(a, workspace, rows, cols, values; count, check=false)
        solve!(u, solver, loads)
    end
    assemble_and_solve!()
    exec = "--cuda" in ARGS ? CUDA.instantiate(CUDA.capture(assemble_and_solve!)) : nothing
    for braces in (0, n÷4, n, n÷2)
        fill!(setting, Int32(braces))
        exec === nothing ? assemble_and_solve!() : CUDA.launch(exec)
        @assert Array(workspace.status) == [0, 3n + 2braces]
        @assert all(Array(solver.converged))
        @assert Array(a*u) ≈ Array(loads)
        println(braces, " braces, ", bsr_nnz(a), " blocks, compliance = ", array_inner(loads, u))
    end

    # Differentiate compliance at the final set of connections, keeping
    # their endpoints fixed. Each stiffness derivative is the negative
    # sum of squared relative displacements across the load cases.
    t, compliance = Tape(), similar(u, 1)
    record!(t) do
        bsr_set_from_triplets!(a, workspace, rows, cols, values; count)
        solve_spd!(u, a, loads; tol=1e-10)
        array_inner!(compliance, loads, u)
    end
    backward!(t, compliance)
    g = Array(gradient(t, values))
    r, c, x = Array(rows), Array(cols), Array(u)
    active = only(Array(count))
    for k in (n+1):4:active
        i, j = r[k+2], c[k+2]
        adjoint = g[k] + g[k+1] - g[k+2] - g[k+3]
        @assert isapprox(adjoint, -sum(abs2, x[i, :]-x[j, :]); atol=1e-10)
    end
    @assert all(iszero, g[active+1:end])
    println("Checked ", (active-n)÷4, " stiffness derivatives.")
end

spring_network()
