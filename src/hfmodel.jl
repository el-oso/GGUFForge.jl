## HFModelSource: config.json + (sharded or single-file) safetensors loading.
##
## Trap 1: SafeTensors.jl returns tensors whose `size()` equals the python (row-major)
## shape, with elements in the correct order — see the README example in
## ~/.julia/packages/SafeTensors. We rely on that directly; no permutation happens here.

struct HFModelSource <: AbstractTensorSource
    dir::String
    config::Dict{String, Any}
    shard_of::Dict{String, String}    # tensor name -> safetensors filename (relative to dir)
    _cache::Dict{String, Any}          # filename -> mmap'd SafeTensors.SafeTensor handle
end

"""
    HFModelSource(dir::AbstractString) -> HFModelSource

Open a HuggingFace model directory: reads `config.json` and indexes tensor names to
their safetensors shard (via `model.safetensors.index.json` if sharded, else the single
`model.safetensors`). Tensor bytes are not loaded until `tensor_data`/`tensor_meta` is
called for a given name (shards are mmap'd lazily and cached per file).
"""
function HFModelSource(dir::AbstractString)
    isdir(dir) || error("HFModelSource: not a directory: $dir")
    config_path = joinpath(dir, "config.json")
    isfile(config_path) || error("HFModelSource: no config.json found in $dir")
    config = JSON.parsefile(config_path)

    shard_of = Dict{String, String}()
    index_path = joinpath(dir, "model.safetensors.index.json")
    if isfile(index_path)
        idx = JSON.parsefile(index_path)
        weight_map = idx["weight_map"]
        for (name, file) in weight_map
            shard_of[name] = String(file)
        end
    else
        single = joinpath(dir, "model.safetensors")
        isfile(single) || error("HFModelSource: neither model.safetensors.index.json nor model.safetensors found in $dir")
        st = SafeTensors.deserialize(single; mmap = true)
        for name in keys(st)
            shard_of[name] = "model.safetensors"
        end
    end

    return HFModelSource(String(dir), config, shard_of, Dict{String, Any}())
end

function _handle(src::HFModelSource, name::AbstractString)
    file = src.shard_of[name]
    return get!(src._cache, file) do
        SafeTensors.deserialize(joinpath(src.dir, file); mmap = true)
    end
end

tensor_names(src::HFModelSource)::Vector{String} = sort!(collect(keys(src.shard_of)))

function tensor_meta(src::HFModelSource, name::AbstractString)::@NamedTuple{dims::Vector{Int}, dtype::Symbol}
    t = _handle(src, name)[name]
    return (dims = collect(Int, size(t)), dtype = Symbol(eltype(t)))
end

tensor_data(src::HFModelSource, name::AbstractString)::AbstractArray = _handle(src, name)[name]
