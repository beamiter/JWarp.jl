module JWarpEnzymeExt

using JWarp
using Enzyme: Const, Duplicated, EnzymeRules

function _annotate(entry, adjoints)
    return map(entry.args) do original
        # Replay provides private writable storage. In forward mode the
        # next launch must observe this launch's updated primal values.
        primal = JWarp._map_tape(a -> a isa DenseArray ? entry.saved[a] : a, original)
        if !any(a -> a isa DenseArray && haskey(adjoints, a), JWarp._tape_leaves(original))
            return Const(primal)
        end
        shadow = JWarp._map_tape(original) do a
            if a isa DenseArray
                # Integer buffers within mixed structs have no derivatives.
                return haskey(adjoints, a) ? adjoints[a] : copy(entry.saved[a])
            end
            return JWarp._is_active(typeof(a)) ? zero(a) : a
        end
        Duplicated(primal, shadow)
    end
end

function JWarp._reverse_launch!(entry::JWarp._RecordedLaunch, adjoints)
    annotated = _annotate(entry, adjoints)
    # Call KernelAbstractions' Enzyme rules directly. Generic host dispatch
    # through a vararg keyword call can lose scalar Const annotations on GPU.
    # Replay needs no return value or shadow and has one adjoint per input.
    # Nothing (including the kernel itself) changes between these two calls.
    modified = ntuple(_ -> false, length(annotated)+1)
    cfg = EnzymeRules.RevConfig{false,false,1,modified,false,false}()
    k = Const(entry.kernel)
    forward = EnzymeRules.augmented_primal(cfg, k, Const{Nothing}, annotated...; ndrange=entry.dims)
    EnzymeRules.reverse(cfg, k, Const{Nothing}, forward.tape, annotated...; ndrange=entry.dims)
    return nothing
end

function JWarp._forward_launch!(entry::JWarp._RecordedLaunch, tangents)
    annotated = _annotate(entry, tangents)
    cfg = EnzymeRules.FwdConfig{false,false,1,false,false}()
    EnzymeRules.forward(cfg, Const(entry.kernel), Const{Nothing}, annotated...; ndrange=entry.dims)
    return nothing
end

end
