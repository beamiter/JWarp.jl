const _scalar_jets = JetSpace2(2)
const _rotation_jets = JetSpace2(Vec3f)
const _quaternion_jets = JetSpace(Quatf)
const _matrix_jets = JetSpace(Mat22f)
const _spectrum_jets = JetSpace(Mat33f; width=1)
const _directional_jets = JetSpace((Vec3f, Float32); width=2)

@inline function _write_jet!(out, offset, i, jet)
    n = length(jet.grad)
    @inbounds begin
        out[offset+1, i] = jet.value
        for j in 1:n
            out[offset+1+j, i] = jet.grad[j]
            if jet.hess !== nothing
                for k in 1:n
                    out[offset+1+n*j+k, i] = jet.hess[j,k]
                end
            end
        end
    end
end

@kernel function jet_table!(out, points, vectors, angles)
    i = @index(Global, Linear)
    @inbounds begin
        p, v, angle = points[i], vectors[i], angles[i]
        x, y = jet_seed(_scalar_jets, 1f0+0.25f0*p.x, 0.5f0+0.125f0*angle)
        f = sin(x*y) + exp(-y*y) + x^y + atan(y,x) + log(x) - sqrt(1+x*y)
        _write_jet!(out, 0, i, f)
        u, t = jet_directional(_directional_jets, p, angle, v, 0.25f0, Vec3f(1,0,0), -0.5f0)
        d = (1+0.125f0*t*t)*log(1+length_sq(u-v)) + sin(t)*dot(v,u)
        _write_jet!(out, 7, i, d)

        w = i == 1 ? Vec3f(0) : i == 2 ? Vec3f(0.001,-0.002,0.003) : 0.5f0*v
        q = quat_exp_map(jet_seed(_rotation_jets, w))
        e = 0.5f0*length_sq(quat_rotate(q, p)-v)
        _write_jet!(out, 10, i, e)
        q4 = jet_seed(_quaternion_jets, Quat(0.25f0*v, 1f0+0.125f0*angle))
        cost = dot(quat_rotate(q4, p), v) + dot(quat_rotate_inv(q4, v), p+v)
        _write_jet!(out, 23, i, cost)

        m = jet_seed(_matrix_jets, Mat22f(2f0+p.x, v.x, v.y, 2f0+p.z))
        a = tr(inv(m)) + det(m) + m[1,2]*m[2,2]
        _write_jet!(out, 28, i, a)
        s, b = jet_seed(_scalar_jets, Float32((i-1)%3 - 1), Float32(((i-1)÷3)%3 - 1))
        edge = abs(s) + max(s,b) - 2min(s,b) + clamp(s,-1,1) + sign(b) + atan(s,b)
        _write_jet!(out, 33, i, edge)

        a2 = i == 1 ? one(Mat22f) : Mat22f(2+0.125f0*p.x, 0.125f0*v.y, 0.125f0*v.x, 1.25)
        u2, _, v2 = svd2(jet_seed(_matrix_jets, a2))
        _write_jet!(out, 40, i, (u2*transpose(v2))[2,1])

        a3 = Mat33f(2+0.125f0*p.x, 0.125f0*v.y, 0,
            0.125f0*v.x, 1.25, 0.125f0*v.z, 0.125f0*p.z, 0.125f0*p.y, -0.75)
        matrix = jet_directional(_spectrum_jets, a3, outer(p,v))
        u3, s3, v3 = svd3(matrix)
        singular = 0.125f0*(u3*diag(s3 .* s3 .* s3)*transpose(v3))[1,2]
        basis, spectrum = eig3(matrix + transpose(matrix))
        eigen = 0.125f0*(basis*diag(spectrum .* spectrum)*transpose(basis))[2,3]
        _write_jet!(out, 45, i, singular)
        _write_jet!(out, 47, i, eigen)
    end
end

function jet_results(to, points, vectors, angles)
    jets = to(zeros(Float32, 49, length(points)))
    launch!(jet_table!, jets, points, vectors, angles; ndrange=length(points))
    return (; jets)
end
