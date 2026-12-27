# Reverse over a single forward direction. The only arrays visible to the
# tape are ordinary vectors and scalars. Jets live entirely inside a thread.
@inline _jet_local_energy(p) = exp(-dot(p,p)/2) + p.x*p.y*p.z + p.z^4/4

@kernel function _jet_local_derivative!(out, points, directions, space)
    i = @index(Global, Linear)
    @inbounds begin
        x = jet_directional(space, points[i], directions[i])
        out[i] = _jet_local_energy(x).grad[1]
    end
end

function _analytic_jet_products(p::Vec3{T}, d::Vec3{T}) where {T}
    x, y, z = p
    a = exp(-dot(p,p)/2)
    g = -a*p + Vec3{T}(y*z, x*z, x*y+z^3)
    Hd = a*(dot(p,d)*p-d) +
         Vec3{T}(z*d.y+y*d.z, z*d.x+x*d.z, y*d.x+x*d.y+3z*z*d.z)
    return g, Hd
end

function test_enzyme_jets(to, T)
    @testset "Reverse over local jet directions on $to ($T)" begin
        n = 67
        V = Vec3{T}
        points = [V((i%7-3)/4, (i%5-2)/2, (i%9-4)/8) for i in 1:n]
        directions = [V((i%3-1)/2, -1, (i%11-5)/8) for i in 1:n]
        weights = T[(i%7-3)/4 for i in 1:n]
        expected = _analytic_jet_products.(points, directions)
        g, Hd = first.(expected), last.(expected)
        x, d, z = to(points), to(directions), to(zeros(T, n))
        tape = Tape()
        space = JetSpace(V; width=1)
        launch!(_jet_local_derivative!, z, x, d, space; workgroupsize=32, tape)
        @test Array(z) ≈ dot.(g, directions) rtol=32eps(T)
        for _ in 1:2
            backward!(tape, z; seed=to(weights))
            @test Array(gradient(tape,x)) ≈ weights .* Hd rtol=32eps(T)
            @test Array(gradient(tape,d)) ≈ weights .* g rtol=32eps(T)
            u, v = V(1,-2,0.5), V(-1,0,1.5)
            @test Array(jvp(tape, z, x=>u, d=>v)) ≈
                  [dot(Hd[i],u) + dot(g[i],v) for i in 1:n] rtol=32eps(T)
        end
        @test Array(x) == points && Array(d) == directions
    end
end

for T in (Float32, Float64)
    test_enzyme_jets(identity, T)
    if "--cuda" in ARGS
        test_enzyme_jets(CUDA.CuArray, T)
    end
end
