# Nested cubes with an oppositely oriented cavity. Each face is a patch
# of 128 triangles, large enough to exercise far-field classification.
function _winding_shell()
    points, faces = Vec3f[], NTuple{3,Int}[]
    for radius in (1.0f0, 0.375f0), axis in 0:2, side in (-1, 1)
        start = length(points)
        for j in -4:4, i in -4:4
            base = (side, i/4, j/4)
            push!(points, radius*Vec3f(ntuple(k -> base[mod1(k-axis,3)], 3)))
        end
        for j in 0:7, i in 0:7
            a = start+1+i+9j
            for f in ((a,a+1,a+10), (a,a+10,a+9))
                push!(faces, (side > 0) == (radius == 1) ? f : reverse(f))
            end
        end
    end
    return points, faces
end

@kernel function _winding_queries!(signs, distances, m, probes, scale)
    i = @index(Global, Linear)
    @inbounds begin
        p = (1.5f0*scale)*probes[i]
        a = mesh_query_point_sign_winding_number(m, p, 8scale, 2, 0.5f0)
        b = mesh_query_point_sign_winding_number(m, p, 8scale, 5, 0.35f0)
        signs[1, i] = Int32(a.sign)
        signs[2, i] = Int32(b.sign)
        distances[i] = a.sign*a.distance/scale
    end
end

function winding_results(to, probes)
    points, faces = _winding_shell()
    m = Mesh(to(copy(points)), faces; builder=:morton, support_winding_number=true)
    signs = similar(probes, Int32, 2, length(probes))
    distances = similar(probes, Float32)
    winding_signs = Array{Int32}(undef, 2, length(probes), 3)
    winding_distances = Matrix{Float32}(undef, length(probes), 3)
    for (j, scale) in enumerate((1.0f0, 0.0625f0, 128.0f0))
        if j != 1
            shape = Vec3f(0.75, 1.25, 1)
            offset = Vec3f(0.125, -0.0625, 0.25)
            copyto!(m.points, [scale*(cw_mul(shape,p)+offset) for p in points])
            refit!(m)
        end
        launch!(_winding_queries!, signs, distances, m, probes, scale; ndrange=length(probes))
        winding_signs[:, :, j] .= Array(signs)
        winding_distances[:, j] .= Array(distances)
    end
    return (; winding_signs, winding_distances)
end
