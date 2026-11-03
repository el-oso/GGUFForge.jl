using Test
using Random
using JSON
using SafeTensors
using BFloat16s
using TypeContracts: satisfies, verified_trait, Implemented, contract_signatures
using GGUFFiles

using GGUFForge
using GGUFForge: HFModelSource, LoRAAdapter, Qwen2Arch, GGUFFile,
    AbstractTensorSource, AbstractArch,
    write_gguf, cast_elements, lora_merge, apply_lora,
    tensor_names, tensor_meta, tensor_data,
    map_tensor_name, metadata_kvs, tokenizer_kvs

include("make_fixture.jl")
using .MakeFixture

@testset "GGUFForge.jl" begin

    # -------------------------------------------------------------------------------
    # 1. Writer <-> reader round trip (synthetic) — Trap 1, alignment, full KV zoo.
    # -------------------------------------------------------------------------------
    @testset "writer<->reader round trip (synthetic)" begin
        rng = MersenneTwister(42)
        tmp = tempname() * ".gguf"

        kvs = Pair{String, Any}[
            "general.architecture" => "qwen2",
            "general.name" => "roundtrip-test",
            "u8" => UInt8(7),
            "i8" => Int8(-7),
            "u16" => UInt16(1234),
            "i16" => Int16(-1234),
            "u32" => UInt32(123456),
            "i32" => Int32(-123456),
            "u64" => UInt64(123456789012345),
            "i64" => Int64(-123456789012345),
            "f32" => Float32(3.14159),
            "f64" => Float64(2.718281828459045),
            "flag_true" => true,
            "flag_false" => false,
            "str" => "hello gguf",
            "empty_str" => "",
            "strs" => ["alpha", "beta", "gamma"],
            "ints" => Int32[1, 2, 3, -4, 5],
            "floats" => Float32[1.5, -2.5, 0.0],
        ]

        # Odd/prime-ish sizes on purpose: F32/F16/BF16, 1-D/2-D/3-D — exercises Trap 1
        # across ndims and forces non-32-aligned byte lengths (padding, checked below).
        t_f32_1d = rand(rng, Float32, 7)
        t_f32_2d = reshape(rand(rng, Float32, 15), 3, 5)
        t_f16_2d = reshape(rand(rng, Float16, 14), 2, 7)
        t_bf16_3d = cast_elements(BFloat16, reshape(rand(rng, Float32, 30), 2, 3, 5))
        t_f32_odd = reshape(rand(rng, Float32, 33), 3, 11)   # forces offset padding downstream

        tensors = Pair{String, AbstractArray}[
            "t_f32_1d" => t_f32_1d,
            "t_f32_2d" => t_f32_2d,
            "t_f16_2d" => t_f16_2d,
            "t_bf16_3d" => t_bf16_3d,
            "t_f32_odd" => t_f32_odd,
        ]

        write_gguf(tmp, kvs, tensors)
        gf = read_gguf(tmp)

        @test gf.alignment == 32
        for (k, v) in kvs
            @test gf.metadata[k] == v
        end

        @test sort(tensor_names(gf)) == sort(first.(tensors))
        for (name, orig) in tensors
            rec = tensor_data(gf, name)
            @test collect(size(rec)) == collect(size(orig))
            @test collect(rec) == collect(orig)
            meta = tensor_meta(gf, name)
            @test meta.dims == collect(Int, size(orig))
            @test meta.dtype == Symbol(eltype(orig))
        end

        # Every tensor's data offset must be aligned (spec: align_offset(offset)==offset).
        for info in gf.tensor_infos
            @test info.offset % gf.alignment == 0
        end
        # Odd sizes actually force non-trivial padding somewhere (sanity that the test is
        # exercising the padding path, not just accidentally 32-aligned throughout).
        raw_lens = [sizeof(eltype(arr)) * length(arr) for (_, arr) in tensors]
        @test any(l -> l % 32 != 0, raw_lens)
    end

    # -------------------------------------------------------------------------------
    # 4. Contracts — every implementation the module verified, the `GGUFFile` type
    #    `read_gguf` returns among them, passed `@verify` when the module loaded.
    # -------------------------------------------------------------------------------
    @testset "contracts" begin
        tmp = write_gguf(tempname() * ".gguf", Pair{String, Any}["general.architecture" => "qwen2"], Pair{String, AbstractArray}["t" => zeros(Float32, 4)])
        impls = unique((e.contract, e.T) for e in contract_signatures(GGUFForge))
        @test (AbstractTensorSource, HFModelSource) in impls && (AbstractArch, Qwen2Arch) in impls
        @test (AbstractTensorSource, typeof(read_gguf(tmp))) in impls
        for (I, T) in impls
            @test verified_trait(I, T) isa Implemented
        end
        @test satisfies(GGUFFile, AbstractTensorSource).satisfied
    end

    # -------------------------------------------------------------------------------
    # 3a. LoRA merge unit test — Trap 2, exact hand-computed values.
    # -------------------------------------------------------------------------------
    @testset "LoRA merge (Trap 2) — exact values" begin
        # B :: (out=3, r=2), A :: (r=2, in=4), W :: (out=3, in=4)
        B = Float32[1 2; 3 4; 5 6]
        A = Float32[1 0 1 0; 0 1 0 1]
        W = zeros(Float32, 3, 4)
        alpha, r = 4.0, 2
        merged = lora_merge(W, B, A, alpha, r)
        @test merged isa Matrix{Float32}

        scale = alpha / r
        expected = scale .* (B * A)
        @test merged == expected
        # Hand-computed spot checks (B*A)[1,1] = 1*1+2*0 = 1, scale=2 -> 2.0
        @test merged[1, 1] == 2.0f0
        @test merged[1, 3] == 2.0f0
        @test merged[3, 2] == 2.0f0 * (5 * 0 + 6 * 1)
        @test merged[2, 4] == 2.0f0 * (3 * 0 + 4 * 1)

        # Non-zero W: merge is additive.
        W2 = ones(Float32, 3, 4)
        merged2 = lora_merge(W2, B, A, alpha, r)
        @test merged2 == W2 .+ expected
    end

    # -------------------------------------------------------------------------------
    # HFModelSource sharded-safetensors loading (not covered by the single-file fixture
    # used below — a real branch in hfmodel.jl, worth its own tiny direct test).
    # -------------------------------------------------------------------------------
    @testset "HFModelSource sharded loading" begin
        dir = mktempdir()
        open(io -> JSON.print(io, Dict("architectures" => ["Qwen2ForCausalLM"], "num_hidden_layers" => 1)), joinpath(dir, "config.json"), "w")
        a = rand(Float32, 3, 2)
        b = rand(Float32, 4)
        SafeTensors.serialize(joinpath(dir, "shard1.safetensors"), Dict{String, Array}("tensorA" => a))
        SafeTensors.serialize(joinpath(dir, "shard2.safetensors"), Dict{String, Array}("tensorB" => b))
        open(joinpath(dir, "model.safetensors.index.json"), "w") do io
            JSON.print(io, Dict("weight_map" => Dict("tensorA" => "shard1.safetensors", "tensorB" => "shard2.safetensors")))
        end

        src = HFModelSource(dir)
        @test sort(tensor_names(src)) == ["tensorA", "tensorB"]
        @test collect(tensor_data(src, "tensorA")) == a
        @test collect(tensor_data(src, "tensorB")) == b
        @test tensor_meta(src, "tensorA").dims == [3, 2]
        @test tensor_meta(src, "tensorA").dtype == :Float32
    end

    # -------------------------------------------------------------------------------
    # 2 & 3b. Fixture model e2e: forge(), tensor-name map, dims, hparam/tokenizer KVs,
    # and a LoRA e2e run asserting only target_modules tensors changed.
    # -------------------------------------------------------------------------------
    @testset "fixture e2e (forge + qwen2 arch + tokenizer KVs)" begin
        model_dir = mktempdir()
        shapes = build_model_dir(model_dir)

        out = tempname() * ".gguf"
        result_path = forge(model_dir; out = out, dtype = :bf16)
        @test result_path == out
        gf = read_gguf(out)

        # general/arch metadata KVs present with correct values.
        @test gf.metadata["general.architecture"] == "qwen2"
        @test gf.metadata["qwen2.block_count"] == UInt32(shapes.nlayers)
        @test gf.metadata["qwen2.embedding_length"] == UInt32(shapes.hidden)
        @test gf.metadata["qwen2.feed_forward_length"] == UInt32(shapes.ffn)
        @test gf.metadata["qwen2.attention.head_count"] == UInt32(shapes.heads)
        @test gf.metadata["qwen2.attention.head_count_kv"] == UInt32(shapes.kv_heads)
        @test gf.metadata["qwen2.context_length"] == UInt32(128)

        # tokenizer KVs present (Trap 3).
        @test gf.metadata["tokenizer.ggml.model"] == "gpt2"
        @test gf.metadata["tokenizer.ggml.pre"] == "qwen2"
        @test length(gf.metadata["tokenizer.ggml.tokens"]) == shapes.vocab
        @test length(gf.metadata["tokenizer.ggml.token_type"]) == shapes.vocab
        @test gf.metadata["tokenizer.ggml.merges"] == ["a b", "b c", "a bc"]
        @test gf.metadata["tokenizer.ggml.eos_token_id"] == UInt32(shapes.vocab - 1)
        @test gf.metadata["tokenizer.ggml.padding_token_id"] == UInt32(shapes.vocab - 1)
        @test !haskey(gf.metadata, "tokenizer.ggml.bos_token_id")   # config.json had bos=null
        @test gf.metadata["tokenizer.chat_template"] == "{% for m in messages %}{{ m.content }}{% endfor %}"
        # control-type special tokens got token_type==3, the ordinary "user defined" one ==4
        tt = gf.metadata["tokenizer.ggml.token_type"]
        @test tt[17] == Int32(3)   # <|im_start|>, id 16 -> index 17
        @test tt[19] == Int32(4)   # <|extra|>, id 18 -> index 19, special=false

        # Tensor name map (qwen2 table) + dims reversed correctly (Trap 1).
        names = Set(tensor_names(gf))
        @test "token_embd.weight" in names
        @test "output_norm.weight" in names
        @test "output.weight" in names
        @test "blk.0.attn_norm.weight" in names
        @test "blk.0.attn_q.weight" in names
        @test "blk.0.attn_q.bias" in names
        @test "blk.0.attn_k.weight" in names
        @test "blk.0.attn_v.weight" in names
        @test "blk.0.attn_output.weight" in names
        @test "blk.0.ffn_norm.weight" in names
        @test "blk.0.ffn_gate.weight" in names
        @test "blk.0.ffn_up.weight" in names
        @test "blk.0.ffn_down.weight" in names
        @test "blk.1.attn_q.weight" in names   # second layer present too
        @test length(names) == 3 + shapes.nlayers * 12

        @test tensor_meta(gf, "token_embd.weight").dims == [shapes.vocab, shapes.hidden]
        @test tensor_meta(gf, "blk.0.attn_q.weight").dims == [shapes.hidden, shapes.hidden]
        @test tensor_meta(gf, "blk.0.attn_k.weight").dims == [shapes.kv_dim, shapes.hidden]
        @test tensor_meta(gf, "blk.0.ffn_gate.weight").dims == [shapes.ffn, shapes.hidden]

        # Round trip against the HF source directly: forge()'s output must equal the
        # original safetensors values exactly (BF16 in, BF16 out — no lossy detour).
        src = HFModelSource(model_dir)
        @test collect(tensor_data(gf, "blk.1.attn_q.weight")) == collect(tensor_data(src, "model.layers.1.self_attn.q_proj.weight"))

        # --- LoRA e2e: only target_modules tensors change -------------------------
        adapter_dir = mktempdir()
        build_adapter_dir(adapter_dir; hidden = shapes.hidden, kv_dim = shapes.kv_dim)
        out_lora = tempname() * ".gguf"
        forge(model_dir; out = out_lora, dtype = :bf16, adapter = adapter_dir)
        gf_lora = read_gguf(out_lora)

        for name in tensor_names(gf)
            base = collect(tensor_data(gf, name))
            merged = collect(tensor_data(gf_lora, name))
            if name in ("blk.0.attn_q.weight", "blk.0.attn_v.weight")
                @test base != merged
            else
                @test base == merged
            end
        end
    end

    # -------------------------------------------------------------------------------
    # 4c. Golden-check regressions (found running dev/golden_check.jl on galen).
    # -------------------------------------------------------------------------------
    @testset "tensor_meta on quantized types reports GGML name, no error" begin
        info = GGUFForge.GGUFTensorInfo("t", [4, 2], GGUFForge.GGML_TYPE_Q4_K, UInt64(0))
        f = GGUFForge.GGUFFile(
            Dict{String, Any}(), [info], Dict("t" => 1), UInt8[], UInt32(32)
        )
        m = GGUFForge.tensor_meta(f, "t")
        @test m.dims == [2, 4]
        @test m.dtype == :Q4_K
        @test_throws ErrorException GGUFForge.tensor_data(f, "t")   # decode still refuses
    end

    @testset "tokenizer pads to config vocab_size with [PAD{id}] type 5" begin
        mktempdir() do dir
            write(
                joinpath(dir, "tokenizer.json"), """
                {"model": {"vocab": {"a": 0, "b": 1, "c": 2}, "merges": ["a b"]},
                 "added_tokens": [{"id": 3, "content": "<s>", "special": true}]}
                """
            )
            write(joinpath(dir, "config.json"), """{"vocab_size": 6}""")
            kvs = Dict(GGUFForge.tokenizer_kvs(GGUFForge.Qwen2Arch(), dir))
            toks = kvs["tokenizer.ggml.tokens"]
            tt = kvs["tokenizer.ggml.token_type"]
            @test length(toks) == 6 && length(tt) == 6
            @test toks[5] == "[PAD4]" && toks[6] == "[PAD5]"
            @test tt[5] == 5 && tt[6] == 5
            @test toks[4] == "<s>" && tt[4] == 3
        end
    end

    # -------------------------------------------------------------------------------
    # 5. GGUFFiles.jl cross-check (test-only dep, best effort).
    # -------------------------------------------------------------------------------
    @testset "GGUFFiles.jl cross-check (best effort)" begin
        tmp = tempname() * ".gguf"
        kvs = Pair{String, Any}["general.architecture" => "qwen2", "n" => UInt32(42)]
        tensors = Pair{String, AbstractArray}["w" => rand(MersenneTwister(1), Float32, 3, 4)]
        write_gguf(tmp, kvs, tensors)
        ours = read_gguf(tmp)

        try
            hdr, mkv, tinfo = GGUFFiles.parse_gguf(tmp)
            @test hdr.tensor_count == length(tensors)
            @test hdr.metadata_kv_count == length(kvs)
            @test length(tinfo) == 1
            @test tinfo[1].name == "w"
            @test collect(tinfo[1].dimensions) == reverse(collect(size(tensors[1].second)))
            @test Integer(tinfo[1].type) == Integer(ours.tensor_infos[1].ggml_type)
            mkv_dict = Dict(kv.key => kv.value for kv in mkv)
            @test mkv_dict["general.architecture"] == "qwen2"
            @test mkv_dict["n"] == 42
        catch e
            @test_broken false
            @warn "GGUFFiles.jl cross-check could not run/parse our output (best-effort, non-gating)" exception = (e, catch_backtrace())
        end
    end

end
