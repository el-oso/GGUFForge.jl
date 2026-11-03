# GGUFForge.jl — Design (by Fable, 2026-07-02)

> **"Forges GGUF models for the hammer."** SafeTensors in → LoRA merged → GGUF out.
> Replaces `convert_hf_to_gguf.py` + the peft merge step for the architectures we use.
> First target: **qwen2** (Qwen2.5-Coder-14B — the julia-expert-v12 lineage).

## Hard rules (inherited from the user's global rules — do not violate)

- **No Python, in any capacity.** Not as a dependency, not as a subprocess, not "just to check
  something". The only sanctioned external binaries are C/C++ CLI tools (`llama-quantize`,
  `llama-cli`) invoked as subprocesses.
- **JSON.jl (compat "1.6"), never JSON3.**
- **UUIDs via Pkg only** — `Pkg.generate`, `Pkg.add`, `Pkg.develop`. Never hand-write UUIDs
  into Project.toml.
- **Runic before every commit**: `runic -i src/ test/`.
- **TypeContracts.jl for the interfaces** (see §Contracts). Try `Pkg.add("TypeContracts")`
  first; if it is not in General, `Pkg.develop(path="/home/el_oso/Documents/claude/TypeContracts")`.
- MIT license, package name `GGUFForge`, local git repo (init + commit; no remote).

## Goals / non-goals

**Goals**
1. Read a HuggingFace model directory (config.json + sharded `*.safetensors`) via SafeTensors.jl.
2. Optionally merge a PEFT LoRA adapter (`adapter_config.json` + adapter safetensors):
   `W' = W + (α/r)·B·A`.
3. Write a valid GGUF v3 file (BF16 or F32 tensors) that llama.cpp loads.
4. Read GGUF (metadata + lazy tensor access) — needed for round-trip tests and golden-diff.
5. Quantize via `llama-quantize` subprocess (`q4_k_m` default).

**Non-goals (v0.1)**: quantized-tensor *writing* (delegated to llama-quantize), architectures
other than qwen2 (the arch layer is pluggable; gemma3 etc. come later), tokenizer *training*,
uploading/downloading models.

## Public API

```julia
forge(model_dir::AbstractString; out::AbstractString,
      adapter::Union{Nothing,AbstractString} = nothing,
      dtype::Symbol = :bf16, arch::Symbol = :auto) -> String   # returns `out` path

read_gguf(path) -> GGUFFile           # metadata::Dict{String,Any} + lazy tensors
quantize(bf16_gguf, out; type = "q4_k_m",
         binary = something(ENV-override, "llama-quantize" on PATH)) -> String
```

`arch = :auto` reads `config.json`'s `architectures[1]` (`"Qwen2ForCausalLM"` → `:qwen2`)
and errors loudly on anything unmapped.

## Package layout

```
src/GGUFForge.jl     module: exports, includes, @verify calls at top level
src/types.jl         GGML/GGUF enums + KV value types (FROM THE SPEC, see §Format)
src/reader.jl        GGUF v3 parser (header, KVs, tensor infos, mmap'd data views)
src/writer.jl        GGUF v3 writer (KVs, aligned tensor blobs; BF16/F16/F32)
src/hfmodel.jl       HFModelSource: config.json + sharded safetensors loading
src/lora.jl          adapter loading + merge (pure tensor arithmetic)
src/arch/qwen2.jl    Qwen2Arch: tensor-name map, hparam KVs, tokenizer KVs
src/forge.jl         orchestration of the above
src/quantize.jl      llama-quantize subprocess wrapper
test/runtests.jl     synthetic + fixture tests (see §Tests). NO network, NO big downloads.
test/fixtures/       tiny hand-built qwen2-shaped model (created by test/make_fixture.jl)
dev/golden_check.jl  galen-side validation vs the Python-produced v12 GGUF (see §Golden)
```

## Contracts (TypeContracts.jl)

Pattern (from TypeContracts README — forward-declare, `@contract` on the abstract type,
`@verify` each concrete type at module top level):

```julia
abstract type AbstractTensorSource end   # something that yields named tensors
function tensor_names end                 # (::Self) :: Vector{String}
function tensor_meta end                  # (::Self, name) :: raw dims (python order) + dtype
function tensor_data end                  # (::Self, name) :: AbstractArray (python-shaped)
@contract AbstractTensorSource begin
    tensor_names(::Self) :: Vector{String}
    tensor_meta(::Self, ::AbstractString) :: @NamedTuple{dims::Vector{Int}, dtype::Symbol}
    tensor_data(::Self, ::AbstractString) :: AbstractArray
end

abstract type AbstractArch end            # per-architecture knowledge
function map_tensor_name end              # (::Self, hf_name) :: Union{Nothing,String}
function metadata_kvs end                 # (::Self, config) :: Vector{Pair{String,Any}}
function tokenizer_kvs end                # (::Self, model_dir) :: Vector{Pair{String,Any}}
@contract AbstractArch begin
    map_tensor_name(::Self, ::AbstractString) :: Union{Nothing, String}
    metadata_kvs(::Self, ::AbstractDict) :: Vector{Pair{String, Any}}
    tokenizer_kvs(::Self, ::AbstractString) :: Vector{Pair{String, Any}}
end
```

Concrete: `HFModelSource <: AbstractTensorSource` (and `GGUFFile` may implement the same
interface for round-trip tests), `Qwen2Arch <: AbstractArch`. `@verify` all of them.
Exact signatures may be adapted to what TypeContracts 0.13 supports — read its README first;
if `@NamedTuple` return annotations are awkward, use a small concrete struct instead.
Return types must be concrete (user rule: abstract inferred returns are bugs, never benign).

## GGUF format (§authoritative source)

The normative spec is `ggml/docs/gguf.md` in the ggml repo
(https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). **Fetch and read it before
writing `types.jl`; take every enum value (GGUF value types, GGML tensor types incl. BF16),
the v3 header layout, string encoding (u64 length + UTF-8 bytes, no NUL), and the alignment
rule (`general.alignment` KV, default 32, tensor data section aligned, every tensor offset
aligned relative to the section start) from the spec — do not trust memory or this document
for the numeric values.** Little-endian throughout.

## ⚠ The three correctness traps (each one has bitten the Python ecosystem; test each)

**Trap 1 — dims order & byte layout.** SafeTensors.jl returns arrays whose `size()` equals
the *python (row-major) shape*, with elements correctly ordered for Julia. GGML/GGUF stores
`ne` (dims) in **reverse** of the python shape, and expects the *original row-major bytes*
(ne[1] in GGUF notation is the contiguous/fastest dim, which equals the python LAST dim).
Therefore, for a tensor with python shape `(r, c)` loaded by SafeTensors.jl as a Julia
`(r, c)` column-major array `x`:
- GGUF `dims` to write = `reverse(python_shape)` = `reverse(size(x))`
- bytes to write = row-major bytes = `permutedims(x, ndims(x):-1:1)` streamed in Julia
  column-major order (a per-tensor transient copy is acceptable; largest qwen2 tensor is the
  ~1.5 GB embedding — never materialize the whole model twice).
Round-trip test: write → read with our reader → compare against the SafeTensors source
array exactly.

**Trap 2 — LoRA merge orientation.** Because SafeTensors.jl preserves python shapes AND
element order, the merge is literally `W .+= (alpha / r) .* (B * A)` with
`B :: (out, r)`, `A :: (r, in)`, `W :: (out, in)` — ordinary Julia matmul, no transposes.
Read `alpha` (`lora_alpha`), `r`, and `target_modules` from `adapter_config.json`; adapter
tensor names look like `base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight`.
Merge in Float32, cast back to the base dtype (BF16). Unit-test with tiny hand-computed
matrices (e.g. 3×2·2×4) — assert exact expected values.

**Trap 3 — tokenizer KVs.** This is where `convert_hf_to_gguf.py` broke on Gemma 4. For
qwen2 the tokenizer is GPT-2-style byte-level BPE. Required KVs (verify the exact key list
against the golden dump in `dev/golden_check.jl`): `tokenizer.ggml.model = "gpt2"`,
`tokenizer.ggml.pre = "qwen2"`, `tokenizer.ggml.tokens` (ALL tokens in id order, including
added/special tokens from `tokenizer.json`/`added_tokens`), `tokenizer.ggml.token_type`,
`tokenizer.ggml.merges` (from `merges.txt` order), special ids (`eos_token_id`,
`padding_token_id`, `bos_token_id` if present) from `config.json`/`generation_config.json`/
`tokenizer_config.json`, and `tokenizer.chat_template` from `tokenizer_config.json`.
Sources in the HF dir: prefer `tokenizer.json` (it contains vocab, merges, added_tokens);
`vocab.json`/`merges.txt` are the fallback pair.

## qwen2 tensor-name map (verify against golden dump before trusting)

```
model.embed_tokens.weight                            → token_embd.weight
model.norm.weight                                    → output_norm.weight
lm_head.weight                                       → output.weight   (absent if tied)
model.layers.N.input_layernorm.weight                → blk.N.attn_norm.weight
model.layers.N.self_attn.{q,k,v}_proj.{weight,bias}  → blk.N.attn_{q,k,v}.{weight,bias}
model.layers.N.self_attn.o_proj.weight               → blk.N.attn_output.weight
model.layers.N.post_attention_layernorm.weight       → blk.N.ffn_norm.weight
model.layers.N.mlp.gate_proj.weight                  → blk.N.ffn_gate.weight
model.layers.N.mlp.up_proj.weight                    → blk.N.ffn_up.weight
model.layers.N.mlp.down_proj.weight                  → blk.N.ffn_down.weight
```
(qwen2 has q/k/v biases; norms are weight-only.) Metadata KVs (`qwen2.block_count`,
`qwen2.context_length`, `qwen2.embedding_length`, `qwen2.feed_forward_length`,
`qwen2.attention.head_count`, `qwen2.attention.head_count_kv`,
`qwen2.attention.layer_norm_rms_epsilon`, `qwen2.rope.freq_base`, `general.architecture`,
`general.name`, `general.file_type`, …) — map from `config.json`; confirm the exact key set
and value types from the golden dump, which is the ground truth.

## Tests (`Pkg.test()` must pass offline, fast, no Python)

1. **Writer↔reader round-trip (synthetic):** random small tensors (F32/F16/BF16, 1-D/2-D/3-D,
   odd sizes to exercise alignment padding), assorted KV types incl. arrays of strings and
   the full int/float/bool/string zoo → write → `read_gguf` → exact equality of KVs, dims,
   and bytes. Include a tensor whose name/size forces offset padding.
2. **Fixture model e2e:** `test/make_fixture.jl` builds a tiny qwen2-shaped HF dir
   (config.json with 2 layers / hidden 8 / 4 heads, random BF16 safetensors written via a
   tiny in-test safetensors *writer* — safetensors' JSON-header+blob format is simple enough
   to emit directly; SafeTensors.jl only needs to *read* it back — plus a minimal but real
   tokenizer.json with a handful of tokens/merges). `forge()` it → `read_gguf` → assert
   tensor names match the map, dims reversed correctly, tokenizer/hparam KVs present.
3. **LoRA merge unit test:** tiny matrices, exact expected `W + (α/r)BA`, plus an e2e
   fixture-adapter run asserting only `target_modules` tensors changed.
4. **Contracts:** module loads (which runs `@verify`) — that IS the contract test; plus
   `satisfies(HFModelSource, AbstractTensorSource)`-style assertions if the API offers them.
5. **GGUFFiles.jl cross-check (test-only dep, best effort):** if it can parse our output,
   assert its view of header/KVs agrees; if its parser errors, `@test_broken` and move on
   (upstream courtesy issue later, not our gate).

## Golden validation (`dev/golden_check.jl` — run on galen, NOT in Pkg.test)

Reference: the Python-produced GGUF of julia-expert-qwen25coder-v12 at
`galen:~/Documents/claude/julia-expert-gemma/finetune/qwen25coder-14B-julia-coder-v12-gguf/model.Q4_K_M.gguf`
(quantized) — and, more importantly, re-run the forge on the same base+adapter
(`Qwen/Qwen2.5-Coder-14B-Instruct` HF cache + `finetune/adapter_qwen25coder_14b_julia_v12`)
and compare:
1. metadata KV set + values vs the reference GGUF (dump both with `read_gguf`; report diff),
2. tensor names/dims/dtypes match,
3. `llama-quantize` our BF16 → Q4_K_M, load with `/usr/local/lib/ollama/llama-server`
   (or `llama-cli`) and generate a completion — the load itself is the gate,
4. (stretch) deploy as `julia-expert-v12-forged` and run `eval_compare.jl` vs
   `julia-expert-qwen25coder-v12` — scores should match within noise.

## Style & workflow for the implementer

- Ponytail rules apply: smallest working diff, stdlib first, no speculative abstractions
  beyond the two contracts above. Mark deliberate ceilings with `# ponytail:` comments.
- Type-stable, concrete return types everywhere; check the hot paths with
  `Base.return_types` when in doubt.
- Iterate with filtered tests; the full `Pkg.test()` is the commit gate.
- Commit in sensible increments (types+reader, writer, hfmodel+lora, arch, forge+quantize,
  tests green, docs). `runic -i src/ test/` before each commit.
- README.md: name, tagline, the API above, a 5-line usage example, and an honest
  "v0.1: qwen2 only" scope note. No docs site yet.
