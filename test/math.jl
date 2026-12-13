@kernel function pose_kernel!(points, twists, axes, angles, shift, v)
    i = @index(Global, Linear)
    @inbounds begin
        axis = normalize3(axes[i])
        q = quat_from_axis_angle(axis, angles[i])
        half = quat_slerp(one(q), q, 0.5f0)
        x = Transform(shift, half * half)
        m = transform_to_matrix(x)
        points[i] = transform_point(transform_from_matrix(m), v)
        twists[i] = spatial_adjoint(x) * SpatialVector(axis, v)
    end
end

@kernel function align_kernel!(rotations, velocities, a, b, offset)
    i = @index(Global, Linear)
    @inbounds begin
        rotations[i] = quat_between_vectors(a[i], b[i])
        velocities[i] = velocity_at_point(SpatialVector(a[i], b[i]), offset)
    end
end

function test_pose_kernel(to)
    @testset "Rigid poses on backend ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        angles = T.(range(-pi, pi, length=193))
        axes = [V(sin(t), cos(t), t) for t in angles]
        p, v = V(1, -2, 0.5), V(-1, 0, 3)
        out = to(similar(axes))
        twists = to(Vector{SpatialVector{T}}(undef, length(angles)))
        launch!(pose_kernel!, out, twists, to(axes), to(angles), p, v; sync=true)
        points_host, twists_host = Array(out), Array(twists)
        for i in eachindex(angles)
            # Independent Rodrigues reference. The twist's angular part lies on
            # the rotation axis and is invariant to this rotation.
            u, t = normalize(axes[i]), angles[i]
            w = cos(t) * v + sin(t) * cross(u, v) + (1 - cos(t)) * dot(u, v) * u
            @test points_host[i] ≈ p + w atol=64eps(T)
            @test spatial_top(twists_host[i]) ≈ u atol=32eps(T)
            @test spatial_bottom(twists_host[i]) ≈ w + cross(p, u) atol=64eps(T)
        end

        # Non-unit, antiparallel, nearly antiparallel and zero inputs.
        delta = sqrt(eps(T))/T(4)
        source = vcat(axes, V[p, p, p, V(0), p])
        target = vcat(reverse(axes), V[p, -3p, -p+V(delta, 0, 0), p, V(0)])
        rotations = to(Vector{Quat{T}}(undef, length(source)))
        velocities = to(similar(source))
        launch!(align_kernel!, rotations, velocities, to(source), to(target), v; sync=true)
        for (u, w, q, velocity) in zip(source, target, Array(rotations), Array(velocities))
            if iszero(u) || iszero(w)
                @test q == one(q)
            else
                @test norm(q) ≈ one(T)
                @test quat_rotate(q, normalize(u)) ≈ normalize(w) atol=24eps(T)
                @test q.w >= zero(T)
            end
            @test velocity ≈ w+cross(u, v) atol=16eps(T)
        end
    end
end

function test_math()
    @testset "Packed linear algebra ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        u, v = V(1, 2, 3), V(-1, 3, 5)
        @test isbitstype(V) && sizeof(V) == 3sizeof(T)
        @test Tuple(u) == (T(1), T(2), T(3))
        for VT in (Vec2{T}, V, Vec4{T}, Quat{T}, SpatialVector{T})
            @test VT() == zero(VT)
        end
        @test Transform{T}() == one(Transform{T})
        @test zero(Transform{T}).q == zero(Quat{T})
        @test Quat{T}(u, 1) == Quat(u, 1)
        @test SpatialVector{T}(u, v) == SpatialVector(u, v)
        @test normalize(V(floatmax(T), floatmax(T), 0)) ≈ normalize(V(1, 1, 0))
        @test Vec2{T}(2) == Vec2{T}(2, 2)
        @test normalize(Vec4{T}(0)) == zero(Vec4{T})
        @test length_sq(Vec4{T}(1, 2, 3, 4)) == T(30)
        @test normalize3(V(eps(T)/2, 0, 0)) == V(1, 0, 0)
        @test cw_div(cw_mul(u, v), v) == u
        @test (u * 2.0) isa V
        @test skew(u) * v == cross(u, v)
        @test outer(u, v) * u == dot(v, u) * u
        @test matrix_from_cols(u, v, u) == transpose(matrix_from_rows(u, v, u))
        @test ddot(one(Mat33{T}), one(Mat33{T})) == T(3)
    end
    @testset "Rotation, transform and spatial identities ($T)" for T in (Float32, Float64)
        V, Q = Vec3{T}, Quat{T}
        ex, ey, ez = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        h = T(pi)/2
        q = quat_from_axis_angle(ez, h)
        @test isbitstype(Transform{T}) && sizeof(Transform{T}) == 7sizeof(T)
        @test quat_rotate(q, ex) ≈ ey
        @test quat_rotate_inv(q, ey) ≈ ex
        @test quat_rpy(zero(T), zero(T), h) ≈ q
        @test normalize(zero(Q)) == one(Q) == quat_identity(T)
        @test quat_to_axis_angle(one(Q)) == (zero(V), zero(T))
        @test quat_slerp(q, -q, T(0.5)) ≈ q
        @test quat_slerp(q, one(Q), T(0.5)) ≈ quat_from_axis_angle(ez, h/2)
        @test quat_twist(ez, q) ≈ q
        @test quat_twist(ex, q) ≈ one(Q)
        @test (2q) * inv(2q) ≈ one(Q)
        for axis in (ex, ey, ez, normalize(V(1, 2, 3))), angle in (T(pi), -T(pi), T(0.1))
            r = quat_from_axis_angle(axis, angle)
            @test abs(dot(r, quat_from_matrix(quat_to_matrix(r)))) ≈ one(T)
            @test abs(dot(r, quat_from_axis_angle(quat_to_axis_angle(-r)...))) ≈ one(T)
            @test quat_to_matrix(r) * ex ≈ quat_rotate(r, ex)
        end
        for pitch in (-h, zero(T), h, T(-1.25))
            r = quat_rpy(T(0.3), pitch, T(-0.2))
            @test abs(dot(r, quat_rpy(quat_to_rpy(r)...))) ≈ one(T)
        end

        a = Transform(V(1, 2, 3), q)
        b = Transform(V(-3, 2, -1), quat_from_axis_angle(ey, h))
        @test transform_point(a, ex) ≈ a.p + ey
        @test transform_vector(a, ex) ≈ ey
        @test transform_point(a*b, ex) ≈ transform_point(a, transform_point(b, ex))
        @test transform_point(inv(a), transform_point(a, ex)) ≈ ex
        @test transform_to_matrix(a*b) ≈ transform_to_matrix(a) * transform_to_matrix(b)
        @test transform_vector(transform_to_matrix(b), ex) ≈ -ez
        @test transform_point(transform_compose(a.p, q, V(3)), ex) ≈ a.p + 3ey
        @test transform_identity(T) == one(a)
        w, f = SpatialVector(ex+ey, -ez), SpatialVector(ey, ex+ez)
        @test transform_twist(a, w) ≈ spatial_adjoint(a) * w
        @test spatial_adjoint(a) isa SpatialMatrix{T}
        @test velocity_at_point(transform_twist(b, w), transform_point(b, a.p)) ≈
              transform_vector(b, velocity_at_point(w, a.p))
        @test dot(transform_twist(b, w), transform_wrench(b, f)) ≈ dot(w, f) atol=32eps(T)
        @test spatial_cross(w, w) == zero(w)
        @test spatial_dot(spatial_cross(w, f), w) == -dot(f, spatial_cross_dual(w, w))
    end
end

@kernel function _euler_kernel!(out, angles, orders)
    idx = @index(Global, Linear)
    @inbounds begin
        i, j, k = orders[idx]
        q = quat_from_euler(angles[idx], i, j, k)
        e = quat_to_euler(q, i, j, k)
        s = Vec3{eltype(q)}(-1, 2, 3)
        p, r, scales = transform_decompose(transform_compose(angles[idx], q, s))
        out[idx] = (q, e, transform_compose(p, r, scales))
    end
end

function test_euler(to)
    @testset "Euler sequences and decomposition ($T)" for T in (Float32, Float64)
        V, Q = Vec3{T}, Quat{T}
        xyz = (V(1, 0, 0), V(0, 1, 0), V(0, 0, 1))
        orders = NTuple{3,Int32}[]
        angles = V[]
        for i in 0:2, j in 0:2, k in 0:2
            (i == j || j == k) && continue
            for b in (0, pi/2, -pi/2, pi, 0.3, -1.7)
                push!(orders, (i, j, k))
                push!(angles, Base.setindex(V(-0.2, 0.4, 1.5), T(b), j+1))
            end
        end
        out = to(Vector{Tuple{Q,V,Mat44{T}}}(undef, length(orders)))
        launch!(_euler_kernel!, out, to(angles), to(orders); sync=true)
        for ((q, e, m), a, (i, j, k)) in zip(Array(out), angles, orders)
            qa = quat_from_axis_angle(xyz[i+1], a[i+1])
            qb = quat_from_axis_angle(xyz[j+1], a[j+1])
            qc = quat_from_axis_angle(xyz[k+1], a[k+1])
            @test q ≈ qc*qb*qa
            r =
                quat_from_axis_angle(xyz[k+1], e[4-i-j]) *
                quat_from_axis_angle(xyz[j+1], e[j+1]) * quat_from_axis_angle(xyz[i+1], e[i+1])
            @test abs(dot(q, r)) ≈ one(T)
            @test m ≈ transform_compose(a, q, V(-1, 2, 3))
        end
        q = quat_rpy(T(0.1), T(-0.8), T(1.7))
        for x in (-1, 0, 1), y in (-2, 0, 2), z in (-3, 0, 3)
            m = transform_compose(V(1, 2, 3), q, V(x, y, z))
            @test transform_compose(transform_decompose(m)...) ≈ m
        end
        r = quat_from_axis_angle(xyz[2], T(-0.8))
        @test quat_twist_angle_signed(xyz[2], r) ≈ T(-0.8)
        @test quat_twist_angle(xyz[2], r) ≈ T(0.8)
        @test_throws ArgumentError quat_to_euler(q, 1, 1, 1)
        @test_throws ArgumentError quat_from_euler(V(0), 0, 1, 3)
    end
end
