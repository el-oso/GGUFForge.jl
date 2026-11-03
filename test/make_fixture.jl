## Builds a tiny qwen2-shaped HF model directory (+ a matching LoRA adapter directory)
## entirely offline, for test/runtests.jl. Per DESIGN.md §Tests item 2.
##
## Deviation from DESIGN.md's literal wording ("a tiny in-test safetensors *writer*...
## SafeTensors.jl only needs to *read* it back"): SafeTensors.jl actually also exports
## `serialize` (verified by reading its source/README before writing this), so hand-
## rolling a second safetensors writer here would just be duplicating an already-tested,
## already-a-dependency function. Reusing `SafeTensors.serialize` is the ponytail call
## (rung 2/5: already-available code solves it) and keeps this fixture-builder honest
## about round-tripping real safetensors bytes. Flagged here and in the final report as
## required by the "deviations require strong justification, not silent" rule.
module MakeFixture

using JSON
using SafeTensors
using Random
using GGUFForge: cast_elements
using BFloat16s

export build_model_dir, build_adapter_dir

"""
    build_model_dir(dir; seed=1) -> NamedTuple

Writes config.json, model.safetensors, tokenizer.json, tokenizer_config.json for a tiny
2-layer / hidden=8 / 4-head (2 kv-head, GQA) qwen2-shaped model into `dir`. Returns the
shape parameters used, so the caller can build a matching adapter / assert dims.
"""
function build_model_dir(dir::AbstractString; seed::Int = 1)
    mkpath(dir)
    rng = MersenneTwister(seed)
    hidden, heads, kv_heads, ffn, nlayers, vocab = 8, 4, 2, 16, 2, 20
    kv_dim = kv_heads * (hidden ÷ heads)

    config = Dict(
        "architectures" => ["Qwen2ForCausalLM"],
        "_name_or_path" => "gguf-forge-test-fixture",
        "num_hidden_layers" => nlayers,
        "hidden_size" => hidden,
        "intermediate_size" => ffn,
        "num_attention_heads" => heads,
        "num_key_value_heads" => kv_heads,
        "max_position_embeddings" => 128,
        "rms_norm_eps" => 1.0e-6,
        "rope_theta" => 10000.0,
        "vocab_size" => vocab,
        "eos_token_id" => vocab - 1,
        "bos_token_id" => nothing,
        "pad_token_id" => vocab - 1,
        "tie_word_embeddings" => false,
    )
    open(io -> JSON.print(io, config), joinpath(dir, "config.json"), "w")

    rnd(dims...) = cast_elements(BFloat16, rand(rng, Float32, dims...) .- 0.5f0)
    tensors = Dict{String, Array}()
    tensors["model.embed_tokens.weight"] = rnd(vocab, hidden)
    tensors["model.norm.weight"] = rnd(hidden)
    tensors["lm_head.weight"] = rnd(vocab, hidden)
    for l in 0:(nlayers - 1)
        p = "model.layers.$l."
        tensors[p * "input_layernorm.weight"] = rnd(hidden)
        tensors[p * "self_attn.q_proj.weight"] = rnd(hidden, hidden)
        tensors[p * "self_attn.q_proj.bias"] = rnd(hidden)
        tensors[p * "self_attn.k_proj.weight"] = rnd(kv_dim, hidden)
        tensors[p * "self_attn.k_proj.bias"] = rnd(kv_dim)
        tensors[p * "self_attn.v_proj.weight"] = rnd(kv_dim, hidden)
        tensors[p * "self_attn.v_proj.bias"] = rnd(kv_dim)
        tensors[p * "self_attn.o_proj.weight"] = rnd(hidden, hidden)
        tensors[p * "post_attention_layernorm.weight"] = rnd(hidden)
        tensors[p * "mlp.gate_proj.weight"] = rnd(ffn, hidden)
        tensors[p * "mlp.up_proj.weight"] = rnd(ffn, hidden)
        tensors[p * "mlp.down_proj.weight"] = rnd(hidden, ffn)
    end
    SafeTensors.serialize(joinpath(dir, "model.safetensors"), tensors)

    # 16 base-vocab tokens + 4 added/special tokens == vocab_size (20), exercising both
    # the "normal" and "control"/"user defined" token_type branches (Trap 3).
    base_tokens = ["<0x00>", "!", "\"", "#", "a", "b", "c", "d", "ab", "bc", "the", "end", "start", "pad", "unk", "tok"]
    vocab_dict = Dict(t => i - 1 for (i, t) in enumerate(base_tokens))
    merges = ["a b", "b c", "a bc"]
    added = [
        Dict("id" => 16, "content" => "<|im_start|>", "special" => true),
        Dict("id" => 17, "content" => "<|im_end|>", "special" => true),
        Dict("id" => 18, "content" => "<|extra|>", "special" => false),
        Dict("id" => 19, "content" => "<|endoftext|>", "special" => true),
    ]
    tj = Dict("model" => Dict("type" => "BPE", "vocab" => vocab_dict, "merges" => merges), "added_tokens" => added)
    open(io -> JSON.print(io, tj), joinpath(dir, "tokenizer.json"), "w")

    tok_cfg = Dict("chat_template" => "{% for m in messages %}{{ m.content }}{% endfor %}")
    open(io -> JSON.print(io, tok_cfg), joinpath(dir, "tokenizer_config.json"), "w")

    return (; hidden, heads, kv_heads, kv_dim, ffn, nlayers, vocab)
end

"""
    build_adapter_dir(dir; hidden, kv_dim, r=2, alpha=4.0, seed=2)

Writes adapter_config.json + adapter_model.safetensors for a LoRA adapter targeting only
`self_attn.q_proj`/`self_attn.v_proj` of layer 0 of the model built by `build_model_dir`.
"""
function build_adapter_dir(dir::AbstractString; hidden::Integer, kv_dim::Integer, r::Integer = 2, alpha::Real = 4.0, seed::Int = 2)
    mkpath(dir)
    rng = MersenneTwister(seed)
    config = Dict("lora_alpha" => alpha, "r" => r, "target_modules" => ["q_proj", "v_proj"])
    open(io -> JSON.print(io, config), joinpath(dir, "adapter_config.json"), "w")

    rnd(dims...) = rand(rng, Float32, dims...) .- 0.5f0
    tensors = Dict{String, Array}(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" => rnd(r, hidden),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight" => rnd(hidden, r),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight" => rnd(r, hidden),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight" => rnd(kv_dim, r),
    )
    SafeTensors.serialize(joinpath(dir, "adapter_model.safetensors"), tensors)
    return nothing
end

end # module MakeFixture
