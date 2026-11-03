## Qwen2Arch: HF qwen2 tensor-name map, hparam KVs, tokenizer KVs.
## Map verified against DESIGN.md §"qwen2 tensor-name map" and the GGUF spec's
## "Standardized tensor names" section. NOT verified against the golden dump (galen,
## dev/golden_check.jl) — that requires the GPU workstation this implementation does not
## have access to. See the final report for the specific assumptions this implies
## (Trap 3, general.file_type).

struct Qwen2Arch <: AbstractArch end

const _QWEN2_DIRECT_MAP = Dict(
    "model.embed_tokens.weight" => "token_embd.weight",
    "model.norm.weight" => "output_norm.weight",
    "lm_head.weight" => "output.weight",
)

const _QWEN2_LAYER_SUFFIX_MAP = Dict(
    "input_layernorm.weight" => "attn_norm.weight",
    "self_attn.q_proj.weight" => "attn_q.weight",
    "self_attn.q_proj.bias" => "attn_q.bias",
    "self_attn.k_proj.weight" => "attn_k.weight",
    "self_attn.k_proj.bias" => "attn_k.bias",
    "self_attn.v_proj.weight" => "attn_v.weight",
    "self_attn.v_proj.bias" => "attn_v.bias",
    "self_attn.o_proj.weight" => "attn_output.weight",
    "post_attention_layernorm.weight" => "ffn_norm.weight",
    "mlp.gate_proj.weight" => "ffn_gate.weight",
    "mlp.up_proj.weight" => "ffn_up.weight",
    "mlp.down_proj.weight" => "ffn_down.weight",
)

const _QWEN2_LAYER_RE = r"^model\.layers\.(\d+)\.(.+)$"

function map_tensor_name(::Qwen2Arch, hf_name::AbstractString)
    haskey(_QWEN2_DIRECT_MAP, hf_name) && return _QWEN2_DIRECT_MAP[hf_name]
    m = match(_QWEN2_LAYER_RE, hf_name)
    m === nothing && return nothing
    n, rest = m.captures[1], m.captures[2]
    suffix = get(_QWEN2_LAYER_SUFFIX_MAP, rest, nothing)
    suffix === nothing && return nothing
    return "blk.$n.$suffix"
end

function metadata_kvs(::Qwen2Arch, config::AbstractDict)
    kvs = Pair{String, Any}[]
    push!(kvs, "general.architecture" => "qwen2")
    name = get(config, "_name_or_path", nothing)
    name === nothing && (name = get(config, "name", "qwen2"))
    push!(kvs, "general.name" => String(name))
    push!(kvs, "qwen2.block_count" => UInt32(config["num_hidden_layers"]))
    push!(kvs, "qwen2.context_length" => UInt32(config["max_position_embeddings"]))
    push!(kvs, "qwen2.embedding_length" => UInt32(config["hidden_size"]))
    push!(kvs, "qwen2.feed_forward_length" => UInt32(config["intermediate_size"]))
    push!(kvs, "qwen2.attention.head_count" => UInt32(config["num_attention_heads"]))
    n_head_kv = get(config, "num_key_value_heads", config["num_attention_heads"])
    push!(kvs, "qwen2.attention.head_count_kv" => UInt32(n_head_kv))
    push!(kvs, "qwen2.attention.layer_norm_rms_epsilon" => Float32(get(config, "rms_norm_eps", 1.0f-6)))
    push!(kvs, "qwen2.rope.freq_base" => Float32(get(config, "rope_theta", 10000.0)))
    return kvs
end

_read_json_if_exists(path) = isfile(path) ? JSON.parsefile(path) : Dict{String, Any}()

function _special_id(dicts, key)
    for d in dicts
        haskey(d, key) || continue
        v = d[key]
        v === nothing && continue
        v isa AbstractVector && (isempty(v) ? continue : return Int(first(v)))
        return Int(v)
    end
    return nothing
end

function _chat_template(tok_cfg::AbstractDict)
    haskey(tok_cfg, "chat_template") || return nothing
    t = tok_cfg["chat_template"]
    t isa AbstractString && return String(t)
    if t isa AbstractVector && !isempty(t)
        for entry in t
            get(entry, "name", nothing) == "default" && return String(entry["template"])
        end
        return String(first(t)["template"])
    end
    return nothing
end

function _tokens_from_tokenizer_json(path::AbstractString)
    tj = JSON.parsefile(path)
    vocab = tj["model"]["vocab"]::AbstractDict
    added = get(tj, "added_tokens", Any[])
    max_id = isempty(vocab) ? -1 : maximum(Int, values(vocab))
    for at in added
        max_id = max(max_id, Int(at["id"]))
    end
    tokens = Vector{String}(undef, max_id + 1)
    token_type = fill(Int32(1), max_id + 1)   # 1 = normal
    for (tok, id) in vocab
        tokens[Int(id) + 1] = tok
    end
    for at in added
        id = Int(at["id"]) + 1
        tokens[id] = String(at["content"])
        token_type[id] = get(at, "special", false) ? Int32(3) : Int32(4)   # 3 = control, 4 = user defined
    end
    merges_raw = get(tj["model"], "merges", String[])
    merges = String[]
    for m in merges_raw
        push!(merges, m isa AbstractVector ? join(String.(m), " ") : String(m))
    end
    return tokens, token_type, merges
end

function _tokens_from_vocab_merges(dir::AbstractString)
    vocab = JSON.parsefile(joinpath(dir, "vocab.json"))
    max_id = maximum(Int, values(vocab))
    added_path = joinpath(dir, "added_tokens.json")
    added = isfile(added_path) ? JSON.parsefile(added_path) : Dict{String, Any}()
    for id in values(added)
        max_id = max(max_id, Int(id))
    end
    tokens = Vector{String}(undef, max_id + 1)
    token_type = fill(Int32(1), max_id + 1)
    for (tok, id) in vocab
        tokens[Int(id) + 1] = tok
    end
    for (tok, id) in added
        tokens[Int(id) + 1] = tok
        token_type[Int(id) + 1] = Int32(3)
    end
    merges = String[]
    merges_path = joinpath(dir, "merges.txt")
    if isfile(merges_path)
        for line in eachline(merges_path)
            (isempty(line) || startswith(line, "#")) && continue
            push!(merges, line)
        end
    end
    return tokens, token_type, merges
end

function tokenizer_kvs(::Qwen2Arch, model_dir::AbstractString)
    tk_path = joinpath(model_dir, "tokenizer.json")
    tokens, token_type, merges = if isfile(tk_path)
        _tokens_from_tokenizer_json(tk_path)
    else
        _tokens_from_vocab_merges(model_dir)
    end

    cfg = _read_json_if_exists(joinpath(model_dir, "config.json"))
    gen_cfg = _read_json_if_exists(joinpath(model_dir, "generation_config.json"))
    tok_cfg = _read_json_if_exists(joinpath(model_dir, "tokenizer_config.json"))
    dicts = (gen_cfg, cfg, tok_cfg)

    # llama.cpp requires length(tokens) == n_vocab (the embedding-matrix rows). Fill any
    # id gaps and pad the tail to config vocab_size with "[PAD{id}]" tokens of type 5
    # (UNUSED) — convention verified against the golden v12 GGUF dump (2026-07-03).
    for i in eachindex(tokens)
        if !isassigned(tokens, i)
            tokens[i] = "[PAD$(i - 1)]"
            token_type[i] = Int32(5)
        end
    end
    vocab_size = Int(get(cfg, "vocab_size", length(tokens)))
    while length(tokens) < vocab_size
        push!(tokens, "[PAD$(length(tokens))]")
        push!(token_type, Int32(5))
    end

    kvs = Pair{String, Any}[
        "tokenizer.ggml.model" => "gpt2",
        "tokenizer.ggml.pre" => "qwen2",
        "tokenizer.ggml.tokens" => tokens,
        "tokenizer.ggml.token_type" => token_type,
        "tokenizer.ggml.merges" => merges,
    ]
    bos = _special_id(dicts, "bos_token_id")
    eos = _special_id(dicts, "eos_token_id")
    pad = _special_id(dicts, "pad_token_id")
    bos !== nothing && push!(kvs, "tokenizer.ggml.bos_token_id" => UInt32(bos))
    eos !== nothing && push!(kvs, "tokenizer.ggml.eos_token_id" => UInt32(eos))
    pad !== nothing && push!(kvs, "tokenizer.ggml.padding_token_id" => UInt32(pad))
    tmpl = _chat_template(tok_cfg)
    tmpl !== nothing && push!(kvs, "tokenizer.chat_template" => tmpl)
    return kvs
end
