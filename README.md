# GGUFForge.jl

**"Forges GGUF models for the hammer."** SafeTensors in → LoRA merged → GGUF out.

Reads a HuggingFace model directory (`config.json` + sharded/single `*.safetensors`) via
[SafeTensors.jl](https://github.com/FluxML/SafeTensors.jl), optionally merges a PEFT LoRA
adapter, and writes a GGUF v3 file (BF16/F32 tensors) that `llama.cpp` loads — replacing
`convert_hf_to_gguf.py` + the `peft` merge step for the architectures GGUFForge supports.

## API

```julia
forge(model_dir::AbstractString; out::AbstractString,
      adapter::Union{Nothing,AbstractString} = nothing,
      dtype::Symbol = :bf16, arch::Symbol = :auto) -> String   # returns `out` path

read_gguf(path) -> GGUFFile           # metadata::Dict{String,Any} + lazy mmap'd tensors

quantize(bf16_gguf, out; type = "q4_k_m",
         binary = something(ENV-override, "llama-quantize" on PATH)) -> String
```

## Usage

```julia
using GGUFForge

# Base model only:
forge("Qwen2.5-Coder-14B-Instruct/"; out = "model.bf16.gguf")

# With a merged PEFT LoRA adapter, then quantized:
forge("Qwen2.5-Coder-14B-Instruct/"; out = "model.bf16.gguf", adapter = "adapter_dir/")
quantize("model.bf16.gguf", "model.Q4_K_M.gguf")
```

## Scope (v0.1)

Only the **qwen2** architecture (`Qwen2ForCausalLM`) is supported — the arch layer
(`src/arch/qwen2.jl`) is pluggable, so gemma3 etc. can be added later without touching the
reader/writer/LoRA/orchestration code. Writing *quantized* tensors is out of scope in
v0.1; quantization is delegated to the `llama-quantize` CLI via `quantize()`. Tokenizer
*training*, and model up/downloading are also out of scope.

No Python anywhere, in any capacity — only Julia, plus the C++ `llama-quantize`/
`llama-cli` binaries invoked as subprocesses.
