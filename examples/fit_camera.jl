# Estimate the lateral offset of an orthographic camera from intensities
# on a textured triangle. Visibility is fixed throughout the fit.
using JWarp
include("backend.jl")

function fit_camera()
    # With this vertex order, the two barycentric weights are exactly the
    # hit point's x and y coordinates in the unit triangle.
    vertices = [Vec3f(1, 0, 0), Vec3f(0, 1, 0), Vec3f(0)]
    mesh = Mesh(to_device(vertices), [(1, 2, 3)])
    pixels = Float32[0.5 + 0.2sin(0.13i+0.07j) + 0.3cos(0.16j-0.09i)
                     for i in 1:64, j in 1:64]
    texture = Texture2D(to_device(pixels))
    grid = [Vec3f(0.1+i/96, 0.1+j/96, 1) for i in 0:31 for j in 0:31]
    base = to_device(grid)
    origins = similar(base)
    directions = to_device(fill(Vec3f(0, 0, -1), length(base)))
    depth = similar(base, Float32)
    uv = similar(base, Vec2f)
    intensity = similar(depth)
    function render!()
        batch_mesh_rays!(depth, mesh, origins, directions; uv)
        batch_texture_sample!(intensity, texture, uv)
    end

    known = Vec3f(0.0225, -0.0175, 0)
    origins .= base .+ Ref(known)
    target = copy(render!())
    estimate = zero(Vec3f)
    tape = Tape()
    for iteration in 1:10
        reset!(tape)
        origins .= base .+ Ref(estimate)
        record!(render!, tape)
        residual = intensity .- target
        mse = array_inner(residual, residual)/length(base)
        println("iteration ", iteration, "   offset = ", estimate, "   mean squared error = ", mse)
        mse < 1.0f-12 && break
        # A common offset moves every ray origin. Sum their adjoints and
        # use two directional derivatives for the Gauss-Newton matrix.
        backward!(tape, intensity; seed=residual)
        g = array_sum(gradient(tape, origins))
        dx = jvp(tape, intensity, origins=>Vec3f(1, 0, 0))
        dy = jvp(tape, intensity, origins=>Vec3f(0, 1, 0))
        xx, xy, yy = array_inner(dx, dx), array_inner(dx, dy), array_inner(dy, dy)
        delta = [xx xy; xy yy] \ [g.x, g.y]
        estimate -= Vec3f(delta[1], delta[2], 0)
    end
    @assert norm(estimate-known) < 1.0f-5
end

fit_camera()
