# Project two shaft velocities onto a gear constraint w1 = r*w2.
# Choose positive angular directions so the ratio r is positive.
using JWarp
include("backend.jl")

# A second implementation builds and solves one static system per thread.
# Seed the gear ratio locally to get both derivatives in the same pass.
@kernel function gear_derivatives!(out, space, ratio, inertia, momentum)
    i = @index(Global, Linear)
    @inbounds begin
        r = jet_seed(space, ratio)
        J = jet_type(space)
        a = Mat33{J}(0, 1, -r, 1, inertia[i].x, 0, -r, 0, inertia[i].y)
        b = Vec3{J}(0, momentum[i].x, momentum[i].y)
        ld, p, _ = tile_ldlt(a)
        w = tile_ldlt_solve(ld, p, b).z
        out[i] = Vec3d(jet_value(w), jet_gradient(w)[1], jet_hessian(w)[1, 1])
    end
end

function tile_gears()
    n = 257
    ratio = 0.5
    inertia1 = [0.25 + 0.25*(i%6) for i in 1:n]
    inertia2 = [1.0 + 0.25*(i%5) for i in 1:n]
    momentum1 = [1.0 + (i%13)/16 for i in 1:n]
    momentum2 = [-0.125 + (i%7)/32 for i in 1:n]
    # Each system has one multiplier and two angular velocities. The
    # leading zero makes the system indefinite even for positive inertias.
    matrices = Array{Float64}(undef, 3, 3, n)
    for i in 1:n
        matrices[:, :, i] = [0 1 -ratio; 1 inertia1[i] 0; -ratio 0 inertia2[i]]
    end
    a = to_device(matrices)
    b = to_device(permutedims(hcat(zeros(n), momentum1, momentum2)))
    tape = Tape()
    ld, pivots, info = tile_ldlt(a; tape)
    x = tile_ldlt_solve(ld, pivots, b; tape)
    @assert all(iszero, Array(info))

    # Differentiate the sum of the second shafts' projected velocities.
    weights = zeros(3, n)
    weights[3, :] .= 1
    backward!(tape, x; seed=to_device(weights))
    da, db = Array(gradient(tape, a)), Array(gradient(tape, b))
    denom = ratio^2*inertia1 + inertia2
    speed = (ratio*momentum1 + momentum2) ./ denom
    dr = (momentum1 - 2ratio*(inertia1 .* speed)) ./ denom
    @assert Array(x)[2, :] ≈ ratio*speed
    @assert Array(x)[3, :] ≈ speed
    @assert db[2, :] ≈ ratio ./ denom
    # The lower entry represents both symmetric occurrences of -ratio.
    @assert -da[3, 1, :] ≈ dr

    local_result = to_device(Vector{Vec3d}(undef, n))
    launch!(gear_derivatives!, local_result, JetSpace2(1; dtype=Float64), ratio,
        to_device(Vec2d.(inertia1, inertia2)), to_device(Vec2d.(momentum1, momentum2)))
    values = Array(local_result)
    d2r = -2inertia1 .* (speed + 2ratio*dr) ./ denom
    @assert [v.x for v in values] ≈ speed
    @assert [v.y for v in values] ≈ dr
    @assert [v.z for v in values] ≈ d2r
    println("systems with an initial 2×2 pivot = ", count(<(0), Array(pivots)[1, :]))
    println("derivative of total speed with respect to the gear ratio = ", -sum(da[3, 1, :]))
    println("second derivative = ", sum(v.z for v in values))
end

tile_gears()
