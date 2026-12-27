# Run the Julia examples in order in a fresh module for each guide.
# julia --project=. test/documentation.jl [README.md docs/SPARSE.md ...]
# Use --ad to include examples that import Enzyme in the optional environment.
function run_guide(path)
    sandbox = Module(gensym(:Guide))
    source = read(path, String)
    blocks = 0
    for block in eachmatch(r"(?ms)^```julia[ \t]*\r?\n(.*?)^```[ \t]*\r?$", source)
        blocks += 1
        # Include the Markdown line number in stack traces.
        line = count(==('\n'), SubString(source, 1, block.offset))
        println("Testing ", path, " (example ", blocks, ")")
        flush(stdout)
        Base.include_string(sandbox, "\n"^(line+1) * only(block.captures), path)
    end
    return blocks
end

function test_documentation(args)
    paths = filter(!=("--ad"), args)
    if isempty(paths)
        root = dirname(@__DIR__)
        push!(paths, joinpath(root, "README.md"))
        for path in readdir(joinpath(root, "docs"); join=true)
            endswith(path, ".md") || continue
            basename(path) == "AD.md" && !("--ad" in args) && continue
            push!(paths, path)
        end
    end
    total = sum(run_guide, paths)
    total > 0 || error("No Julia examples found")
    println("Ran ", total, " Julia examples")
end

test_documentation(ARGS)
