# Paired with jet_springs_warp.py. One thread evaluates a spring with two
# 3D endpoints. Each output column is contiguous, including all 36 Hessian
# entries in the second-order case.
using JWarp
import KernelAbstractions
include("../examples/backend.jl")
include("sample_batch.jl")

@inline function spring_energy(x, y)
    extension = norm(x-y) - 1.125f0
    return 1.25f0*extension*extension
end

@kernel function spring_jets!(out, a, b, space)
    i = @index(Global, Linear)
    @inbounds begin
        n = length(space)
        if n == 1
            x, y = jet_directional(space, a[i], b[i],
                Vec3f(0.5,-0.25,1), Vec3f(-0.25,0.25,0.5))
        else
            x, y = jet_seed(space, a[i], b[i])
        end
        f = spring_energy(x,y)
        out[1,i] = f.value
        for j in 1:n
            out[1+j,i] = f.grad[j]
            if space isa JetSpace2
                for k in 1:n
                    out[1+n*j+k,i] = f.hess[j,k]
                end
            end
        end
    end
end

function spring_error(out, a, b)
    error = 0.0
    for i in eachindex(a)
        delta = Vec3d(a[i])-Vec3d(b[i])
        r = norm(delta)
        u = delta/r
        g = (2.5*(r-1.125))*u
        error = max(error, abs(out[1,i]-1.25*(r-1.125)^2))
        if size(out,1) == 2
            error = max(error, abs(out[2,i]-dot(g,Vec3d(0.75,-0.5,0.5))))
        else
            h = 2.5*((1-1.125/r)*one(Mat33d) + (1.125/r)*outer(u,u))
            for j in 1:6
                expected = j <= 3 ? g[j] : -g[j-3]
                error = max(error, abs(out[1+j,i]-expected))
                if size(out,1) == 43
                    for k in 1:6
                        sign = (j <= 3) == (k <= 3) ? 1 : -1
                        value = sign*h[mod1(j,3),mod1(k,3)]
                        error = max(error, abs(out[1+6j+k,i]-value))
                    end
                end
            end
        end
    end
    return error
end

function time_springs(space, name, rows, a, b, backend, repeats)
    out = similar(a, Float32, rows, length(a))
    sample_batch(backend, name, repeats) do
        launch!(spring_jets!, out, a, b, space; ndrange=length(a), workgroupsize=128)
    end
    return Array(out)
end

function benchmark_springs(count, repeats)
    # Exact dyadic coordinates. Lengths stay away from zero and straddle
    # the rest length so the workload includes compression and extension.
    point(i) = Vec3f(mod(13i+3,113)-56, mod(17i+7,127)-63, mod(5i+1,103)-51)/128
    offset(i) = Vec3f(mod(19i,97)+96, mod(7i+11,109)-54, mod(23i+13,101)-50)/128
    x = [point(i) for i in 0:count-1]
    y = [x[i+1]+offset(i) for i in 0:count-1]
    a, b = to_device(x), to_device(y)
    backend = KernelAbstractions.get_backend(a)
    println("backend=", backend, "  springs=", count, "  repeats=", repeats)
    slots = (Vec3f,Vec3f)
    cases = ((JetSpace(slots; width=1), "directional", 2),
        (JetSpace(slots), "gradient", 7), (JetSpace2(slots), "Hessian", 43))
    for (space,name,rows) in cases
        data = time_springs(space, name, rows, a, b, backend, repeats)
        error = spring_error(data, x, y)
        println("  max_abs_error=", error)
        @assert error < 1e-5
    end
end

benchmark_springs(1024, 128)
benchmark_springs(65536, 16)
