# Independent Float64 reference using the Gram matrix of each simplex.
# Keep the material and the contraction weights nonsymmetric to expose
# accidental transposes in both the forward operator and its adjoint.
function _tensor_reference(points, cells, tensors, mass)
    out = zeros(length(points), length(points))
    for (cell, ids) in enumerate(cells)
        n = length(ids)
        indices = collect(ids)
        edges = hcat((collect(points[i]-points[ids[1]]) for i in ids[2:end])...)
        gram = transpose(edges)*edges
        measure = sqrt(det(gram))/factorial(n-1)
        cols = edges/gram
        g = hcat(-sum(cols; dims=2), cols)
        local_mass = [(1+(i==j))/(n*(n+1)) for i in 1:n, j in 1:n]
        out[indices, indices] .+= measure .* (g' * Matrix(tensors[cell]) * g + mass[cell]*local_mass)
    end
    return out
end

function _tensor_case(to, ::Type{T}, cells) where {T}
    V, M = Vec3{T}, Mat33{T}
    n = length(first(cells))+1
    xyz = V[V(0.1, -0.1, 0), V(1, 0.1, 0), V(0, 1, 0.2), V(0, 0, 1), V(1, 1, 1.125)][1:n]
    # The non-axis-aligned elements mix normal and tangent directions.
    material = [M(2, 0.2, 0.1, -0.3, 1, 0.5, 0.3, -0.4, 1.8), M(1, 0.3, 0.4, 0.2, 3, -0.7, 0.1, 0.2, 2)]
    mass = T[0.2, 0.8]
    dx = [V(i/5, sin(i), cos(i))/3 for i in 1:n]
    dk = [M(ntuple(i->T(sin(i+j)/3), 9)) for j in 1:2]
    dm = T[-0.3, 0.75]
    points, k, rho = to(copy(xyz)), to(copy(material)), to(copy(mass))
    s = P1Space(points, cells)
    t = Tape()
    a = fem_assemble(s; diffusion=k, mass=rho, tape=t)
    @test tape_bytes(t) == sizeof(xyz)+sizeof(material)+sizeof(mass)
    coeff = (; points=Vec3d.(xyz), tensors=Mat33d.(material), mass=Float64.(mass))
    function expected(h)
        _tensor_reference(coeff.points .+ h .* Vec3d.(dx), cells,
            coeff.tensors .+ h .* Mat33d.(dk), coeff.mass .+ h .* Float64.(dm))
    end
    tol = T == Float32 ? 3e-5 : 3e-9
    @test _fem_dense(a) ≈ expected(0) atol=tol
    h = 1e-5
    tangent = jvp(t, a.values, points=>to(dx), k=>to(dk), rho=>to(dm))
    da = BSRMatrix(n, n, a.offsets, a.columns, tangent)
    numerical = (expected(h)-expected(-h))/(2h)
    @test _fem_dense(da) ≈ numerical atol=tol
    weights = T[sin(2i+j) for i in 1:n, j in 1:n]
    offsets, columns = Array(a.offsets), Array(a.columns)
    seed = T[weights[i, columns[j]] for i in 1:n for j in offsets[i]:(offsets[i+1]-1)]
    backward!(t, a.values; seed=to(seed))
    dp = Array(gradient(t, points))
    dmaterial = Array(gradient(t, k))
    drho = Array(gradient(t, rho))
    @test all(iszero, Array(gradient(t, a.values)))
    @test dot(dp, dx) + dot(dmaterial, dk) + dot(drho, dm) ≈ dot(weights, numerical) atol=tol
    @test sum(dp) ≈ zero(V) atol=tol
    # Compare every vertex coordinate and tensor entry against the dense
    # reference, including off-diagonal entries and out-of-plane motion.
    function objective()
        return dot(weights, _tensor_reference(coeff.points, cells, coeff.tensors, coeff.mass))
    end
    for (arr, result) in ((coeff.points, dp), (coeff.tensors, dmaterial))
        fd = map(eachindex(arr)) do i
            original = arr[i]
            elements = ntuple(length(original)) do j
                arr[i] = Base.setindex(original, original[j]+h, j)
                plus = objective()
                arr[i] = Base.setindex(original, original[j]-h, j)
                minus = objective()
                arr[i] = original
                (plus-minus)/(2h)
            end
            typeof(original)(elements)
        end
        @test result ≈ fd atol=tol
    end

    # A matrix provided by value is a constant and occupies no tape payload.
    reset!(t)
    fem_assemble!(a, s; diffusion=material[1], tape=t)
    @test tape_bytes(t) == sizeof(xyz)
    @test _fem_dense(a) ≈ _tensor_reference(coeff.points, cells, fill(coeff.tensors[1], 2), zeros(2)) atol=tol
    backward!(t, a.values; seed=to(seed))
    @test sum(Array(gradient(t, points))) ≈ zero(V) atol=tol
    @test all(iszero, Array(jvp(t, a.values, points=>V(1, 2, -1))))
    @test_throws DimensionMismatch fem_assemble!(a, s; diffusion=to(material[1:1]))
    @test_throws ArgumentError fem_assemble!(a, s; mass=material[1])
    @test_throws ArgumentError fem_assemble!(a, s; diffusion=to(fill(V(1), 2)))
end

function test_fem_tensor(to)
    @testset "Anisotropic P1 diffusion ($T)" for T in (Float32, Float64)
        _tensor_case(to, T, [(1, 2), (2, 3)])
        _tensor_case(to, T, [(1, 2, 3), (2, 4, 3)])
        _tensor_case(to, T, [(1, 2, 3, 4), (2, 4, 3, 5)])
    end
end
