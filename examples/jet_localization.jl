# Recover independent 2D positions from four squared distance measurements.
# Each worker takes Newton steps using the local two-variable Hessian.
using JWarp
include("backend.jl")

@inline function localization_loss(p, observed)
    r = length_sq(p) + 1
    a = r - 2p.x - observed.x
    b = r + 2p.x - observed.y
    c = r - 2p.y - observed.z
    d = r + 2p.y - observed.w
    return (a*a + b*b + c*c + d*d)/2
end

@kernel function locate!(out, measurements, space)
    i = @index(Global, Linear)
    @inbounds begin
        x = zero(Vec2f)
        for _ in 1:6
            loss = localization_loss(jet_seed(space, x), measurements[i])
            x -= Vec2f(inv(loss.hess)*loss.grad)
        end
        out[i] = x
    end
end

function localize()
    # The four beacons are at unit distance from the origin. For exact
    # measurements inside the unit disk this loss has a positive definite
    # Hessian everywhere, so the 2x2 Newton system is nonsingular.
    beacons = (Vec2f(1,0), Vec2f(-1,0), Vec2f(0,1), Vec2f(0,-1))
    truth = [Vec2f(0.5cos(t), 0.45sin(2t)) for t in range(0, 2pi; length=1025)]
    data = [Vec4f(map(b -> length_sq(p-b), beacons)) for p in truth]
    measured = to_device(data)
    positions = similar(measured, Vec2f)
    launch!(locate!, positions, measured, JetSpace2(Vec2f); sync=true)
    err = maximum(norm, Array(positions) .- truth)
    println("maximum localization error = ", err)
    @assert err < 2f-6
end

localize()
