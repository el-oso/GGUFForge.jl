## Orchestration: HFModelSource (+ optional LoRA merge) -> arch tensor/KV mapping -> GGUF.

const _HF_ARCH_MAP = Dict(
    "Qwen2ForCausalLM" => :qwen2,
)

function _resolve_arch(config::AbstractDict)::Symbol
    archs = get(config, "architectures", nothing)
    (archs === nothing || isempty(archs)) && error("forge: config.json has no \"architectures\" entry; pass arch= explicitly")
    name = String(first(archs))
    sym = get(_HF_ARCH_MAP, name, nothing)
    sym === nothing && error("forge: unmapped HF architecture \"$name\" (known: $(collect(keys(_HF_ARCH_MAP)))); pass arch= explicitly or add support in src/arch/")
    return sym
end

_arch_instance(sym::Symbol) = sym == :qwen2 ? Qwen2Arch() : error("forge: unsupported arch :$sym")

_dtype_julia_type(dtype::Symbol)::DataType = dtype == :bf16 ? BFloat16 :
    dtype == :f32 ? Float32 :
    error("forge: dtype must be :bf16 or :f32, got :$dtype")

"""
    forge(model_dir; out, adapter=nothing, dtype=:bf16, arch=:auto) -> String

Read a HuggingFace model directory (`config.json` + sharded/single `*.safetensors`),
optionally merge a PEFT LoRA adapter, and write a GGUF v3 file to `out` (BF16 or F32
tensors). `arch = :auto` reads `config.json`'s `architectures[1]`; only `Qwen2ForCausalLM`
(`:qwen2`) is supported in v0.1. Returns `out`.
"""
function forge(
        model_dir::AbstractString; out::AbstractString,
        adapter::Union{Nothing, AbstractString} = nothing,
        dtype::Symbol = :bf16, arch::Symbol = :auto,
    )::String
    T = _dtype_julia_type(dtype)
    src = HFModelSource(model_dir)
    resolved = arch == :auto ? _resolve_arch(src.config) : arch
    archobj = _arch_instance(resolved)
    loraadapter = adapter === nothing ? nothing : LoRAAdapter(adapter)

    kvs = Pair{String, Any}[]
    append!(kvs, metadata_kvs(archobj, src.config))
    # general.file_type: spec documents ALL_F32=0 explicitly; it does not document a
    # BF16 value in the fetched spec text (only lists up to MOSTLY_Q6_K=18), and the key
    # is "Optional; can be inferred from the tensor types" — so we write it only for the
    # case the spec unambiguously covers and omit it otherwise rather than guess an
    # unverified enum number. See final report for this spec-ambiguity resolution.
    dtype == :f32 && push!(kvs, "general.file_type" => UInt32(0))
    append!(kvs, tokenizer_kvs(archobj, model_dir))

    tensors = Pair{String, Array{T}}[]
    for name in tensor_names(src)
        gguf_name = map_tensor_name(archobj, name)
        gguf_name === nothing && error("forge: HF tensor \"$name\" has no qwen2 GGUF mapping (unknown tensor; add it to src/arch/qwen2.jl if it's legitimate)")
        W = tensor_data(src, name)
        merged = loraadapter === nothing ? W : apply_lora(W, loraadapter, name)
        push!(tensors, gguf_name => cast_elements(T, merged))
    end

    return write_gguf(out, kvs, tensors)
end
