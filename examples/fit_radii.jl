# Infer radii from tangency constraints. Every sphere participates in two
# contacts. Built-in derivatives for gathering repeated indices, distances
# and inner products suffice, including on CUDA with --cuda.
using JWarp
include("backend.jl")

function fit_radii(count=257)
    # The triangle sides have lengths 3s, 4s and 5s. Tangency uniquely
    # determines radii s, 2s and 3s. Vary s over independent triangles.
    scales = Float32[0.5 + i/count for i in 1:count]
    centers = Vec3f[]
    first, second = Int32[], Int32[]
    for s in scales
        i = length(centers)
        append!(centers, (Vec3f(0), Vec3f(3s, 0, 0), Vec3f(0, 4s, 0)))
        append!(first, (i+1, i+1, i+2))
        append!(second, (i+2, i+3, i+3))
    end
    n = length(centers)
    a, b = IndexPlan(n, to_device(first)), IndexPlan(n, to_device(second))
    x = to_device(centers)
    xa, xb = similar(x), similar(x)
    array_gather!(xa, x, a)
    array_gather!(xb, x, b)
    r = to_device(ones(Float32, n))
    ra, rb = similar(r), similar(r)
    gaps, normals = similar(r), similar(x)
    loss = similar(r, 1)
    optimizer = SGD(r; lr=0.2)
    tape = Tape()
    for iteration in 1:32
        reset!(tape)
        record!(tape) do
            array_gather!(ra, r, a)
            array_gather!(rb, r, b)
            batch_sphere_contacts!(gaps, normals, xa, ra, xb, rb)
            array_inner!(loss, gaps, gaps)
        end
        backward!(tape, loss)
        step!(optimizer, gradient(tape, r))
        if iteration in (1, 8, 16, 32)
            println("iteration ", iteration, "   mean squared gap = ", only(Array(loss))/n)
        end
    end
    expected = Float32[j*s for s in scales for j in 1:3]
    error = maximum(abs.(Array(r)-expected))
    println("maximum radius error = ", error)
    @assert error < 5.0f-6
end

fit_radii()
