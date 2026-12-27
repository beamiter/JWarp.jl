# Paired with tile_factors_warp.py. Pass --cuda for CUDA arrays and
# optionally add --graph to amortize dispatch over 32 captured launches.
using JWarp
import KernelAbstractions, LinearAlgebra
include("../examples/backend.jl")

function measure_tiles(issue!::F, backend, name, repeats, group, bytes) where {F}
    issue!()
    KernelAbstractions.synchronize(backend)
    samples = Float64[]
    for _ in 1:7
        dt = @elapsed begin
            for _ in 1:(repeats÷group)
                issue!()
            end
            KernelAbstractions.synchronize(backend)
        end
        push!(samples, dt*1e6/repeats)
    end
    println(rpad(name, 21), "median_us=", round(sort!(samples)[4]; digits=2), "  host_bytes=", bytes)
    flush(stdout)
end

function time_tile(step!::F, backend, name, repeats) where {F}
    step!()
    KernelAbstractions.synchronize(backend)
    bytes = @allocated step!()
    KernelAbstractions.synchronize(backend)
    if "--graph" in ARGS
        command = CUDA.instantiate(CUDA.capture() do
            for _ in 1:32
                step!()
            end
        end)
        measure_tiles(() -> CUDA.launch(command), backend, name, repeats, 32, bytes)
    else
        measure_tiles(step!, backend, name, repeats, 1, bytes)
    end
end

function check_packed(a, f, swaps, symmetric)
    n = size(a, 1)
    l = LinearAlgebra.tril(f, -1) + LinearAlgebra.I
    r = symmetric ? Matrix(LinearAlgebra.Diagonal(LinearAlgebra.diag(f))) : LinearAlgebra.triu(f)
    perm = collect(1:n)
    k = 1
    while k <= n
        p = swaps[k]
        if p < 0
            @assert symmetric && swaps[k+1] == p
            r[k+1, k] = r[k, k+1] = l[k+1, k]
            l[k+1, k] = 0
            k, p = k+1, -p
        end
        perm[k], perm[p] = perm[p], perm[k]
        k += 1
    end
    if symmetric
        @assert maximum(abs, a[perm, perm]-l*r*transpose(l)) < 1f-5
    else
        @assert maximum(abs, a[perm, :]-l*r) < 1f-5
    end
end

function benchmark_tiles(n, count, repeats)
    # Exact dyadic perturbations of 4I and 4J, where J reverses the rows.
    # LU needs row swaps and LDLᵀ needs 2×2 pivots throughout.
    entry(i, j, b) = (mod(37i + 19j + 3i*j + 11b, 127)-63)/(64n)
    z = Float32[entry(i, j, b) for i in 0:n-1, j in 0:n-1, b in 0:count-1]
    h = z + permutedims(z, (2, 1, 3))
    s = copy(h)
    for b in 1:count, i in 1:n
        h[i, i, b] += 4
        s[i, n-i+1, b] += 4
    end
    a = h[end:-1:1, :, :]
    rhs = Float32[entry(i, j, b)*n for i in 0:n-1, j in 0:1, b in 0:count-1]
    general, indefinite, positive, y = map(to_device, (a, s, h, rhs))
    f, p, info = similar(general), similar(general, Int32, n, count), similar(general, Int32, count)
    x = similar(y)
    backend = KernelAbstractions.get_backend(f)
    println("backend=", backend, "  n=", n, "  batch=", count, "  repeats=", repeats)
    for (name, factor!, input, target, sym) in (
        ("tile_lu", tile_lu!, general, a, false), ("tile_ldlt", tile_ldlt!, indefinite, s, true))
        time_tile(backend, name, repeats) do
            factor!(f, p, info, input)
        end
        @assert all(iszero, Array(info))
        packed, swaps = Array(f), Array(p)
        for b in (1, count÷2, count)
            check_packed(target[:, :, b], packed[:, :, b], swaps[:, b], sym)
        end
    end
    time_tile(backend, "tile_cholesky", repeats) do
        tile_cholesky!(f, positive)
    end
    time_tile(backend, "tile_cholesky_solve", repeats) do
        tile_cholesky_solve!(x, f, y)
    end
    factors, result = Array(f), Array(x)
    for b in (1, count÷2, count)
        l = factors[:, :, b]
        @assert maximum(abs, h[:, :, b]-l*transpose(l)) < 1f-5
        @assert maximum(abs, rhs[:, :, b]-h[:, :, b]*result[:, :, b]) < 1f-5
    end
end

"--graph" in ARGS && !("--cuda" in ARGS) && error("--graph requires --cuda")
println("Julia ", VERSION, "  KernelAbstractions ", pkgversion(KernelAbstractions),
    "  threads=", Threads.nthreads(), "  graph=", "--graph" in ARGS)
for (n, count) in ((4, 8192), (8, 4096), (16, 1024), (32, 256), (64, 64))
    benchmark_tiles(n, count, "--cuda" in ARGS ? 128 : 8)
end
