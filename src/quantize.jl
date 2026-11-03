## llama-quantize subprocess wrapper. Writing quantized tensors ourselves is a v0.1
## non-goal (delegated to llama.cpp's C++ CLI) — see DESIGN.md Goals/non-goals. Not
## exercised by Pkg.test() (needs the real binary + a real BF16/F32 GGUF); this is glue
## around a subprocess, not something to unit-test with fakes.

"""
    quantize(bf16_gguf, out; type = "q4_k_m", binary = ...) -> String

Run `llama-quantize bf16_gguf out type` as a subprocess. `binary` defaults to the
`GGUFFORGE_LLAMA_QUANTIZE` environment variable if set, else `"llama-quantize"` resolved
via `PATH`. Returns `out`.
"""
function quantize(
        bf16_gguf::AbstractString, out::AbstractString; type::AbstractString = "q4_k_m",
        binary::AbstractString = get(ENV, "GGUFFORGE_LLAMA_QUANTIZE", "llama-quantize"),
    )::String
    isfile(bf16_gguf) || error("quantize: input file not found: $bf16_gguf")
    resolved = Sys.which(binary)
    resolved === nothing && error("quantize: \"$binary\" not found on PATH (set GGUFFORGE_LLAMA_QUANTIZE or install llama.cpp)")
    run(`$resolved $bf16_gguf $out $type`)
    isfile(out) || error("quantize: llama-quantize did not produce $out")
    return out
end
