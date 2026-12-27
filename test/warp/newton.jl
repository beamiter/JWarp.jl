@inline function _projection_contour(x)
    radius2 = length_sq(x)
    return radius2 + x.y*x.y + 0.25f0*x.x*x.y + 0.125f0*radius2*radius2 - 1
end
@inline _projection_cubic(t, a) = t^3-a

@kernel function _newton_table!(out, points, directions, angles)
    i = @index(Global, Linear)
    @inbounds begin
        x, v = points[i], directions[i]
        p = Vec2f(1.125f0 + 0.5f0*x.x, 0.125f0 + 0.5f0*angles[i])
        r = project_level_set(_projection_contour, p; atol=1f-6, rtol=0f0)
        d = newton_jvp(_projection_contour, r, p, Vec2f(v.x,v.y))
        g = newton_vjp(_projection_contour, r, p, Vec2f(v.z,x.z))
        out[1,i], out[2,i] = r.x.x, r.x.y
        out[3,i], out[4,i] = r.multiplier, r.residual_norm
        out[5,i], out[6,i] = d.x, d.y
        out[7,i], out[8,i] = g.x, g.y
        a = 1f0 + 0.25f0*x.z
        root = local_newton(_projection_cubic, 0.1f0, a; atol=1f-6, rtol=0f0)
        out[9,i] = root.x
        out[10,i] = newton_jvp(_projection_cubic, root, a, 1f0)
    end
end

function newton_results(to, points, directions, angles)
    newton = to(zeros(Float32, 10, length(points)))
    launch!(_newton_table!, newton, points, directions, angles; ndrange=length(points))
    return (; newton)
end
