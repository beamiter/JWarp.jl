# julia --project=. -t4 benchmarks/grouped_bvh.jl  [--cuda]
using JWarp
import KernelAbstractions
import Random
include("../examples/backend.jl")
include("sample_batch.jl")

# Reference implementation with one normalization over the entire scene,
# followed by a stable sort by group. The two paths share the node layout.
function global_rebuild!(tree, boxes)
    all(JWarp._valid, boxes) || error("invalid boxes")
    scene = mapreduce(identity, union, boxes; init=AABB(Vec3f(Inf), Vec3f(-Inf)))
    keys = similar(boxes, UInt64)
    launch!(JWarp._morton_keys!, keys, boxes, scene; tape=nothing)
    sort!(keys)
    ids = JWarp._key_low.(keys)
    grouped = keys[sortperm(tree.groups.labels[ids])]
    n = length(boxes)
    launch!(JWarp._place_leaves!, tree.nodes, boxes, grouped, prevpow(2, n), nothing;
        ndrange=n, tape=nothing)
    return JWarp._update_tree!(tree)
end

@kernel function point_hits!(hits, tree, groups, points)
    i = @index(Global, Linear)
    @inbounds begin
        root = bvh_get_group_root(tree, groups[i])
        p = points[i]
        total = count = Int32(0)
        for id in bvh_query_aabb(tree, p, p, root)
            total += id
            count += Int32(1)
        end
        hits[i] = (count, total)
    end
end

# Deterministic work measure independent of JIT and host launch times.
function mean_visits(tree, groups, points)
    b = JWarp.Adapt.adapt(Array, tree)
    visits = 0
    for (g, p) in zip(groups, points)
        window = JWarp._group_window(b, bvh_get_group_root(b, g))
        node = window.start
        while node != 0 && JWarp._within_group(window, node)
            visits += 1
            q = b.nodes[node]
            node = q.item == 0 && overlaps(q.bounds, AABB(p,p)) ? 2node : q.escape
        end
    end
    return visits/length(points)
end

function grouped_bvh(num_groups, n, spacing)
    rng = Random.Xoshiro(5678)
    labels = Random.shuffle(rng, repeat(Int32.(1:num_groups), inner=n))
    points = [Vec3f(g*spacing) + Vec3f(rand(rng, 0:1023, 3)...)/128 for g in labels]
    radius = Vec3f(1/16)
    boxes = [AABB(p-radius, p+radius) for p in points]
    nb = 1024
    reference = map(1:nb) do i
        count = total = 0
        for j in eachindex(boxes)
            if labels[j] == labels[i] && overlaps(boxes[j], AABB(points[i],points[i]))
                count += 1
                total += j
            end
        end
        (count, total)
    end
    queries, groups = points[1:nb], labels[1:nb]
    data, pts, ids = to_device(boxes), to_device(queries), to_device(groups)
    tree = BVH(data; groups=to_device(labels), builder=:morton)
    backend = KernelAbstractions.get_backend(data)
    hits = similar(data, Tuple{Int32,Int32}, nb)
    println("backend=", backend, "  groups=", num_groups, "  items/group=", n,
        "  spacing=", spacing, "  queries=", nb)
    workspace = BVHRebuildWorkspace(tree)
    for name in ("global", "local", "scratch")
        sample_batch(backend, "$name rebuild", 4) do
            if name == "global"
                global_rebuild!(tree, data)
            elseif name == "local"
                rebuild!(tree, data; builder=:morton)
            else
                rebuild!(tree, workspace, data; check=false)
            end
        end
        @assert iszero(only(Array(workspace.status)))
        sample_batch(backend, "$name queries", 8) do
            launch!(point_hits!, hits, tree, ids, pts)
        end
        @assert Array(hits) == reference
        println("  mean node visits = ", round(mean_visits(tree, groups, queries); digits=2))
    end
end

println("Julia ", VERSION, "  KernelAbstractions ", pkgversion(KernelAbstractions),
    "  threads=", Threads.nthreads())
grouped_bvh(8, 2049, 0)
grouped_bvh(8, 2049, 8192)
grouped_bvh(512, 33, 128)
