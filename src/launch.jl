"""
    Launch(kernel; dim, inputs=(), outputs=(), workgroupsize=256)

Prepare one ordered kernel launch without executing it. Equivalent to
`launch!(kernel; dim, inputs, outputs, workgroupsize, record_cmd=true)`.
The command holds the selected backend, workgroup specialization, dimensions
and argument references. Compilation can still occur on the first execution.

Use `launch!(command; sync, stream, tape)` to run it and return its output
tuple. Only execution is recorded by an active tape or a CUDA graph.
[`set_params!`](@ref) and [`set_param!`](@ref) affect subsequent launches
and leave already recorded operations unchanged. Do not update a command
concurrently with its use.
"""
mutable struct Launch{K,B,D<:Tuple,I<:Tuple,O<:Tuple}
    const kernel::K
    const backend::B
    dim::D
    inputs::I
    outputs::O
end

function Launch(kernel; dim, inputs::Tuple=(), outputs::Tuple=(), workgroupsize=256)
    dims, group = _launch_config(dim, workgroupsize)
    args = (inputs..., outputs...)
    backend = _infer_backend(args)
    _check_backend(backend, args...)
    return Launch(kernel(backend, _launch_block(dims, group)), backend, dims, inputs, outputs)
end

function Base.show(io::IO, cmd::Launch)
    print(io, "Launch(", cmd.backend, ", dim=", cmd.dim, ", ", length(cmd.inputs),
        " inputs, ", length(cmd.outputs), " outputs)")
end

"""
    set_params!(cmd; dim=cmd.dim, inputs=cmd.inputs, outputs=cmd.outputs)

Update a reusable launch, preserving its rank, argument types and backend.
Validates the entire replacement before changing the command. The caller
is responsible for ensuring the arrays cover the new kernel access range.
"""
function set_params!(cmd::Launch; dim=cmd.dim, inputs::Tuple=cmd.inputs, outputs::Tuple=cmd.outputs)
    dims = _checked_dims(dim)
    typeof(dims) === typeof(cmd.dim) ||
        throw(DimensionMismatch("cannot change the rank of a prepared launch"))
    typeof(inputs) === typeof(cmd.inputs) && typeof(outputs) === typeof(cmd.outputs) ||
        throw(ArgumentError("replacement arguments must preserve the prepared types and counts"))
    _check_backend(cmd.backend, inputs..., outputs...)
    cmd.dim, cmd.inputs, cmd.outputs = dims, inputs, outputs
    return cmd
end

"""Replace one argument by its one-based position, counting inputs before outputs."""
function set_param!(cmd::Launch, index::Integer, value)
    n = length(cmd.inputs)
    1 <= index <= n+length(cmd.outputs) || throw(BoundsError(cmd, index))
    if index <= n
        return set_params!(cmd; inputs=Base.setindex(cmd.inputs, value, Int(index)))
    end
    return set_params!(cmd; outputs=Base.setindex(cmd.outputs, value, Int(index)-n))
end

function launch!(cmd::Launch; sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    args = (cmd.inputs..., cmd.outputs...)
    # Check the current device again in case a task switched contexts since
    # preparation. Never cache raw device pointers.
    _check_backend(cmd.backend, args...)
    dims = _checked_dims(cmd.dim)
    _with_stream(cmd.backend, stream) do
        if !any(iszero, dims)
            _run_kernel!(cmd.kernel, args, dims, tape)
        end
        sync && synchronize(cmd.backend)
    end
    return cmd.outputs
end
