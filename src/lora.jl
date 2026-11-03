## PEFT LoRA adapter loading + merge (pure tensor arithmetic).
##
## Trap 2: because SafeTensors.jl preserves python shapes AND element order, the merge is
## literally `W .+= (alpha/r) .* (B*A)` with `B :: (out,r)`, `A :: (r,in)`, `W :: (out,in)`
## — ordinary Julia matmul, no transposes needed.

struct LoRAAdapter
    dir::String
    config::Dict{String, Any}
    alpha::Float64
    r::Int
    target_modules::Vector{String}
    tensors::Dict{String, Array}     # SafeTensors.load_{sharded_,}safetensors returns Dict{String,Array}
    pairs::Dict{String, Tuple{String, String}}   # base HF weight name -> (lora_A name, lora_B name)
end

function _base_weight_name(adapter_tensor_name::AbstractString)
    s = replace(adapter_tensor_name, r"^base_model\.model\." => "")
    s = replace(s, r"\.lora_[AB]\.weight$" => ".weight")
    return s
end

function _lora_pairs(tensors::AbstractDict{String})
    pairs = Dict{String, Tuple{String, String}}()
    for name in keys(tensors)
        endswith(name, ".lora_A.weight") || continue
        bname = replace(name, ".lora_A.weight" => ".lora_B.weight")
        haskey(tensors, bname) || error("LoRAAdapter: \"$name\" has no matching lora_B counterpart \"$bname\"")
        pairs[_base_weight_name(name)] = (name, bname)
    end
    return pairs
end

"""
    LoRAAdapter(dir::AbstractString) -> LoRAAdapter

Load a PEFT LoRA adapter directory: `adapter_config.json` (for `lora_alpha`, `r`,
`target_modules`) and the adapter safetensors (sharded or single-file). LoRA adapters are
small (tens–hundreds of MB), so — unlike `HFModelSource` — tensors are loaded eagerly.
"""
function LoRAAdapter(dir::AbstractString)
    isdir(dir) || error("LoRAAdapter: not a directory: $dir")
    config_path = joinpath(dir, "adapter_config.json")
    isfile(config_path) || error("LoRAAdapter: no adapter_config.json found in $dir")
    config = JSON.parsefile(config_path)
    alpha = Float64(config["lora_alpha"])
    r = Int(config["r"])
    target_modules = String.(get(config, "target_modules", String[]))

    index_path = joinpath(dir, "adapter_model.safetensors.index.json")
    tensors = if isfile(index_path)
        SafeTensors.load_sharded_safetensors(dir)
    else
        single = joinpath(dir, "adapter_model.safetensors")
        isfile(single) || error("LoRAAdapter: neither adapter_model.safetensors.index.json nor adapter_model.safetensors found in $dir")
        SafeTensors.load_safetensors(single)
    end

    pairs = _lora_pairs(tensors)
    return LoRAAdapter(String(dir), config, alpha, r, target_modules, tensors, pairs)
end

"""
    lora_merge(W, B, A, alpha, r) -> Matrix{Float32}

`W' = W + (alpha/r)*B*A`, computed in Float32. `B :: (out,r)`, `A :: (r,in)`,
`W :: (out,in)` — ordinary matmul, no transposes (Trap 2).
"""
function lora_merge(W::AbstractMatrix, B::AbstractMatrix, A::AbstractMatrix, alpha::Real, r::Integer)::Matrix{Float32}
    scale = Float32(alpha / r)
    Wf = Matrix{Float32}(W)
    Bf = Matrix{Float32}(B)
    Af = Matrix{Float32}(A)
    return Wf .+ scale .* (Bf * Af)
end

"""
    apply_lora(W, adapter, base_name) -> AbstractArray

If `adapter` has a LoRA pair for `base_name`, returns the merged `Matrix{Float32}`
(Trap 2). Otherwise returns `W` unchanged (passthrough — most tensors in a model are not
LoRA targets).
"""
function apply_lora(W::AbstractArray, adapter::LoRAAdapter, base_name::AbstractString)
    pair = get(adapter.pairs, base_name, nothing)
    pair === nothing && return W
    Aname, Bname = pair
    B = adapter.tensors[Bname]
    A = adapter.tensors[Aname]
    return lora_merge(W, B, A, adapter.alpha, adapter.r)
end
