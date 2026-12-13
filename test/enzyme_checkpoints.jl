# The counter is inactive, but advances in place with the floating point
# state. Later Jacobians need the current value of both arrays.
@kernel function nonlinear_step!(x, count)
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(x)
        factor = one(T) + T(count[i]) / T(8)
        x[i] = factor * x[i] * x[i]
        count[i] += Int32(1)
    end
end

function _scalar_trajectory(x::T, steps) where {T}
    dx = one(T)
    for k in 0:(steps-1)
        w = one(T) + T(k)/T(8)
        dx *= 2w*x
        x = w*x*x
    end
    return x, dx
end

function test_replay_workspace(to, stream)
    @testset "Changing replay storage and inactive state on $to" begin
        x0 = Float64[0.4, 0.5, 0.6, 0.7, 0.8]
        y0 = Float32[0.5, 0.25, 0.75]
        counts = Int32[2, 2, 2, 2, 1]
        mid = _scalar_trajectory.(x0, counts)
        final = _scalar_trajectory.(x0, counts .+ 1)
        other = _scalar_trajectory.(y0, 2)
        dx = last.(final) .+ 2 .* first.(mid) .* last.(mid)
        dy = 2 .* last.(other)
        for k in (1, 2, 4, 7, typemax(Int))
            t = Tape(checkpoint_interval=k)
            x, y = to(copy(x0)), to(copy(y0))
            cx, cy = to(zeros(Int32, length(x))), to(zeros(Int32, length(y)))
            a, b = similar(x, 1), similar(y, 1)
            record!(t; stream) do
                launch!(nonlinear_step!, x, cx)
                launch!(nonlinear_step!, x, cx; ndrange=4)
                array_inner!(a, x, x)
                launch!(nonlinear_step!, y, cy)
                launch!(nonlinear_step!, x, cx)
                launch!(nonlinear_step!, y, cy)
                array_sum!(b, y)
            end
            for _ in 1:2
                backward!(t, a=>1, b=>2, x=>1; stream, sync=true)
                @test Array(gradient(t, x)) ≈ dx
                @test Array(gradient(t, y)) ≈ dy
                @test_throws ArgumentError gradient(t, cx)
                @test Array(jvp(t, x, x=>1; stream, sync=true)) ≈ last.(final)
                @test only(Array(jvp(t, b, y=>2; stream, sync=true))) ≈ sum(dy)
                @test only(Array(jvp(t, a, x=>1; stream, sync=true))) ≈ sum(dx-last.(final))
            end
            @test Array(x) ≈ first.(final)
            @test Array(y) ≈ first.(other)
            @test Array(cx) == counts .+ 1 && Array(cy) == Int32[2, 2, 2]
        end
    end
end

test_replay_workspace(identity, nothing)
if "--cuda" in ARGS
    test_replay_workspace(CUDA.CuArray, CUDA.CuStream())
end
