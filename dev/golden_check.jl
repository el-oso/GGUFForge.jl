## dev/golden_check.jl — galen-side validation vs the Python-produced v12 GGUF.
##
## NOT part of Pkg.test() (needs the real 14B model + adapter + llama.cpp binaries on the
## GPU workstation "galen"; the implementer of this package does not have SSH access to
## galen and has NOT run this script — see DESIGN.md §Golden validation and the final
## report for what that implies: the qwen2 tensor-name map, hparam KVs and Trap 3
## tokenizer KVs are implemented per the GGUF spec + DESIGN.md but are UNVERIFIED against
## the actual golden dump this script produces).
##
## Usage (on galen):
##   julia --project=. dev/golden_check.jl
##
## Expects (paths per DESIGN.md §Golden validation):
##   - base model:    ENV["GGUFFORGE_BASE_MODEL"], default the local HF cache path for
##                     Qwen/Qwen2.5-Coder-14B-Instruct
##   - adapter:        ENV["GGUFFORGE_ADAPTER"], default
##                     ~/Documents/claude/julia-expert-gemma/finetune/adapter_qwen25coder_14b_julia_v12
##   - reference GGUF: ENV["GGUFFORGE_REFERENCE_GGUF"], default
##                     ~/Documents/claude/julia-expert-gemma/finetune/qwen25coder-14B-julia-coder-v12-gguf/model.Q4_K_M.gguf
##   - llama-quantize / llama-cli / llama-server on PATH (or GGUFFORGE_LLAMA_QUANTIZE /
##     GGUFFORGE_LLAMA_SERVER env overrides)

using GGUFForge
using GGUFForge: tensor_names, tensor_meta

base_model = get(ENV, "GGUFFORGE_BASE_MODEL", joinpath(homedir(), ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-14B-Instruct"))
adapter = get(ENV, "GGUFFORGE_ADAPTER", joinpath(homedir(), "Documents/claude/julia-expert-gemma/finetune/adapter_qwen25coder_14b_julia_v12"))
reference_gguf = get(ENV, "GGUFFORGE_REFERENCE_GGUF", joinpath(homedir(), "Documents/claude/julia-expert-gemma/finetune/qwen25coder-14B-julia-coder-v12-gguf/model.Q4_K_M.gguf"))
llama_server = get(ENV, "GGUFFORGE_LLAMA_SERVER", "/usr/local/lib/ollama/llama-server")

# cleanup=false: mktempdir's default atexit cleanup deletes the 28 GB artifact even when
# the script errors — we want it to survive for reuse/inspection.
out_bf16 = get(ENV, "GGUFFORGE_OUT_BF16", joinpath(mktempdir(; cleanup = false), "julia-expert-v12-forged.bf16.gguf"))
mkpath(dirname(out_bf16))
out_q4km = joinpath(dirname(out_bf16), "julia-expert-v12-forged.Q4_K_M.gguf")

println("== step 0: forge() ==")
if isfile(out_bf16) && filesize(out_bf16) > 0
    println("reusing existing ", out_bf16, " (", filesize(out_bf16), " bytes)")
else
    @time forge(base_model; out = out_bf16, adapter = adapter, dtype = :bf16)
    println("wrote ", out_bf16, " (", filesize(out_bf16), " bytes)")
end

println()
println("== step 1: metadata KV diff vs reference ==")
ours = read_gguf(out_bf16)
ref = read_gguf(reference_gguf)
all_keys = sort(collect(union(keys(ours.metadata), keys(ref.metadata))))
mismatches = String[]
for k in all_keys
    ov = get(ours.metadata, k, missing)
    rv = get(ref.metadata, k, missing)
    # isequal, not !=: a key missing on one side yields `missing != x` -> missing -> throws
    if !isequal(ov, rv)
        # tensor-heavy arrays (tokens/merges) are noisy to print in full — truncate.
        ov_s = ov isa AbstractVector ? "$(typeof(ov)) length=$(length(ov))" : repr(ov)
        rv_s = rv isa AbstractVector ? "$(typeof(rv)) length=$(length(rv))" : repr(rv)
        push!(mismatches, "  $k: ours=$ov_s  reference=$rv_s")
    end
end
if isempty(mismatches)
    println("no metadata KV mismatches")
else
    println(length(mismatches), " metadata KV mismatches:")
    foreach(println, mismatches)
end

println()
println("== step 2: tensor names/dims/dtypes vs reference ==")
our_names = Set(tensor_names(ours))
ref_names = Set(tensor_names(ref))
only_ours = setdiff(our_names, ref_names)
only_ref = setdiff(ref_names, our_names)
!isempty(only_ours) && println("tensors only in ours (", length(only_ours), "): ", sort(collect(only_ours))[1:min(10, end)])
!isempty(only_ref) && println("tensors only in reference (", length(only_ref), "): ", sort(collect(only_ref))[1:min(10, end)])
common = intersect(our_names, ref_names)
dim_mismatches = String[]
for name in common
    om = tensor_meta(ours, name)
    # reference is Q4_K_M-quantized: dtype will differ by design (v0.1 doesn't write
    # quantized tensors, see Goals/non-goals) — only dims are comparable here.
    rm = tensor_meta(ref, name)
    om.dims == rm.dims || push!(dim_mismatches, "  $name: ours=$(om.dims) reference=$(rm.dims)")
end
if isempty(dim_mismatches)
    println(length(common), " common tensors, dims agree")
else
    println(length(dim_mismatches), " dim mismatches:")
    foreach(println, dim_mismatches)
end

println()
println("== step 3: llama-quantize + load gate ==")
quantize(out_bf16, out_q4km; type = "q4_k_m")
println("quantized to ", out_q4km, " (", filesize(out_q4km), " bytes)")
println("Manually verify the load+completion gate, e.g.:")
println("  $llama_server -m $out_q4km --port 8099 &")
println("  curl -s localhost:8099/completion -d '{\"prompt\":\"function fib(n)\",\"n_predict\":32}'")
println("(not automated here — starting a server + waiting for a response is out of scope")
println(" for a single script; run it interactively and confirm the model loads and")
println(" produces coherent output.)")

println()
println("== step 4 (stretch): eval_compare.jl vs julia-expert-qwen25coder-v12 ==")
println("Not scripted here — lives in the julia-expert-gemma project, not GGUFForge.jl.")
println("Deploy $out_q4km as julia-expert-v12-forged in Ollama and run that project's")
println("eval_compare.jl against julia-expert-qwen25coder-v12; scores should match within noise.")
