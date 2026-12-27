@testset "Tape recording" begin
    t = Tape()
    a, b = Float32[1, 2, 3], zeros(Float32, 3)
    @test record!(t) do
        launch!(square_kernel!, b, a)
        true
    end
    @test b == [1, 4, 9]
    @test length(t) == 1
    @test tape_bytes(t) == sizeof(a) + sizeof(b)
    launch!(square_kernel!, a, b; tape=t)
    @test length(t) == 2
    @test_throws ArgumentError gradient(t, a)
    @test_throws ArgumentError launch!(square_kernel!, a, a; tape=t)
    @test_throws ArgumentError launch!(square_kernel!, b, view(a, [1, 2, 3]); tape=t)
    @test_throws ArgumentError array_sum!(zeros(Float32, 1), 1.0f0:3.0f0; tape=t)
    @test_throws ArgumentError array_scan!(b, Vec3f(1, 2, 3); tape=t)
    @test_throws ArgumentError record!(() -> record!(identity, t), t)
    @test_throws ErrorException record!(() -> error("stop"), t)
    @test_throws ArgumentError record!(() -> nothing, t; stream=:invalid)
    launch!(square_kernel!, b, a)
    @test length(t) == 2  # scope restored after exceptions
    if Base.get_extension(JWarp, :JWarpEnzymeExt) === nothing
        @test_throws ArgumentError backward!(t, a; seed=1)
    end
    @test reset!(t) === t
    @test length(t) == tape_bytes(t) == 0
    @test_throws ArgumentError gradient(t, b)
end

@testset "Stale and malformed tape views" begin
    x = Float32.(1:10)
    full, odd = view(x, :), tape_view(x, 1:2:9)
    y = zeros(Float32, 1)
    t = Tape()
    array_sum!(y, odd; tape=t)
    backward!(t, y)
    nested = view(odd, 5:-1:2)
    @test parent(gradient(t, nested)) === gradient(t, x)
    @test gradient(t, nested) == ones(4)
    resize!(x, 6)
    @test_throws DimensionMismatch backward!(t, y)
    @test_throws BoundsError array_sum!(y, odd; tape=t)
    @test_throws BoundsError array_sum!(y, full; tape=Tape())
    @test_throws BoundsError gradient(t, odd)
    v = view(x, 1:3)
    bad = typeof(v)(x, (1:3,), 2, 1)
    @test_throws ArgumentError array_sum!(y, bad; tape=Tape())
    @test_throws ArgumentError array_sum!(y, view(transpose(x), 1, :); tape=Tape())
    resize!(x, 12)
    @test_throws DimensionMismatch gradient(t, tape_view(x, 11:12))
    @test length(t) == 1 && only(y) == 25
end

@testset "Replay synchronization" begin
    t = Tape()
    x, y = Float32[2, 3], zeros(Float32, 1)
    array_inner!(y, x, x; tape=t)
    @test backward!(t, y; sync=true) === t
    @test gradient(t, x) == 2x
    @test only(jvp(t, y, x => 1; sync=true)) == 10
    @test_throws ArgumentError backward!(t, y; stream=:unsupported)
    @test_throws ArgumentError jvp(t, y, x => 1; stream=:unsupported)
    @test zero_grad!(t; sync=true) === t
    @test iszero(gradient(t, x))
end

@testset "Checkpoint storage" begin
    @test_throws ArgumentError Tape(checkpoint_interval=0)
    a, b = Float32[0.9, 1], zeros(Float32, 2)
    t = Tape(checkpoint_interval=4)
    for i in 1:10
        launch!(square_kernel!, b, a; tape=t)
        a, b = b, a
    end
    @test length(t) == 10
    @test tape_bytes(t) == 3*(sizeof(a)+sizeof(b))
    reset!(t)
    launch!(square_kernel!, b, a; tape=t)
    @test tape_bytes(t) == sizeof(a)+sizeof(b)
end
