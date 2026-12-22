## GGML tensor element types and GGUF metadata value types, taken verbatim from the
## authoritative spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
## (fetched 2026-07-02; enum values copied from the `enum ggml_type` and
## `enum gguf_metadata_value_type` C blocks in that document).

# ggml_type: only entries that are still valid (spec comments out removed ones:
# Q4_2=4, Q4_3=5, Q4_0_4_4=31, Q4_0_4_8=32, Q4_0_8_8=33, IQ4_NL_4_4=36, IQ4_NL_4_8=37,
# IQ4_NL_8_8=38 have "support has been removed" / are unused placeholders).
Base.@enum GGMLType::UInt32 begin
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    GGML_TYPE_Q4_0 = 2
    GGML_TYPE_Q4_1 = 3
    GGML_TYPE_Q5_0 = 6
    GGML_TYPE_Q5_1 = 7
    GGML_TYPE_Q8_0 = 8
    GGML_TYPE_Q8_1 = 9
    GGML_TYPE_Q2_K = 10
    GGML_TYPE_Q3_K = 11
    GGML_TYPE_Q4_K = 12
    GGML_TYPE_Q5_K = 13
    GGML_TYPE_Q6_K = 14
    GGML_TYPE_Q8_K = 15
    GGML_TYPE_IQ2_XXS = 16
    GGML_TYPE_IQ2_XS = 17
    GGML_TYPE_IQ3_XXS = 18
    GGML_TYPE_IQ1_S = 19
    GGML_TYPE_IQ4_NL = 20
    GGML_TYPE_IQ3_S = 21
    GGML_TYPE_IQ2_S = 22
    GGML_TYPE_IQ4_XS = 23
    GGML_TYPE_I8 = 24
    GGML_TYPE_I16 = 25
    GGML_TYPE_I32 = 26
    GGML_TYPE_I64 = 27
    GGML_TYPE_F64 = 28
    GGML_TYPE_IQ1_M = 29
    GGML_TYPE_BF16 = 30
    GGML_TYPE_TQ1_0 = 34
    GGML_TYPE_TQ2_0 = 35
    GGML_TYPE_MXFP4 = 39
    GGML_TYPE_FQ4_G256 = 44
end

# Element type <-> GGMLType, for the tensor dtypes GGUFForge actually reads/writes
# element-wise (F32/F16/BF16). Quantized types (Trap: writing them is a v0.1 non-goal,
# delegated to llama-quantize) stay opaque uint32 tags in tensor_infos; we never decode
# their bytes.
const _GGML_ELTYPE = Dict{GGMLType, Type}(
    GGML_TYPE_F32 => Float32,
    GGML_TYPE_F16 => Float16,
    GGML_TYPE_BF16 => BFloat16,
)
const _ELTYPE_GGML = Dict{Type, GGMLType}(v => k for (k, v) in _GGML_ELTYPE)

ggml_type_for(::Type{T}) where {T} = get(_ELTYPE_GGML, T) do
    error("GGUFForge: no GGMLType mapping for element type $T (only Float32/Float16/BFloat16 are supported for writing)")
end

julia_type_for(t::GGMLType) = get(_GGML_ELTYPE, t) do
    error("GGUFForge: ggml type $t has no decodable Julia element type (quantized types are not decoded, v0.1)")
end

# gguf_metadata_value_type
Base.@enum GGUFValueType::UInt32 begin
    GGUF_UINT8 = 0
    GGUF_INT8 = 1
    GGUF_UINT16 = 2
    GGUF_INT16 = 3
    GGUF_UINT32 = 4
    GGUF_INT32 = 5
    GGUF_FLOAT32 = 6
    GGUF_BOOL = 7
    GGUF_STRING = 8
    GGUF_ARRAY = 9
    GGUF_UINT64 = 10
    GGUF_INT64 = 11
    GGUF_FLOAT64 = 12
end

# Scalar KV Julia type <-> GGUFValueType tag. Arrays are handled separately (tag
# GGUF_ARRAY wraps one of these as the element tag) — see writer.jl/reader.jl.
const _KV_TAG_FOR_TYPE = Dict{Type, GGUFValueType}(
    UInt8 => GGUF_UINT8, Int8 => GGUF_INT8,
    UInt16 => GGUF_UINT16, Int16 => GGUF_INT16,
    UInt32 => GGUF_UINT32, Int32 => GGUF_INT32,
    Float32 => GGUF_FLOAT32, Bool => GGUF_BOOL, String => GGUF_STRING,
    UInt64 => GGUF_UINT64, Int64 => GGUF_INT64, Float64 => GGUF_FLOAT64,
)
const _TYPE_FOR_KV_TAG = Dict{GGUFValueType, Type}(v => k for (k, v) in _KV_TAG_FOR_TYPE)

kv_tag_for(::Type{T}) where {T} = get(_KV_TAG_FOR_TYPE, T) do
    error("GGUFForge: no GGUF KV type mapping for $T (supported: UInt8/Int8/UInt16/Int16/UInt32/Int32/Float32/Bool/String/UInt64/Int64/Float64, or Vector thereof)")
end

## On-disk block size (bytes) and block length (elements) for every GGMLType, taken from
## ggml's own `type_traits` table (`ggml.c`) and the block struct sizes in
## `ggml-common.h` — authoritative for computing a tensor's raw byte span regardless of
## whether the type is element-wise decodable (`_GGML_ELTYPE` above covers only
## F32/F16/BF16; every other type here is quantized and has no Julia element type, but
## still occupies a fixed, computable number of bytes per block).
const _GGML_TYPE_SIZE = Dict{GGMLType, Int}(
    GGML_TYPE_F32 => 4, GGML_TYPE_F16 => 2, GGML_TYPE_BF16 => 2,
    GGML_TYPE_I8 => 1, GGML_TYPE_I16 => 2, GGML_TYPE_I32 => 4, GGML_TYPE_I64 => 8, GGML_TYPE_F64 => 8,
    GGML_TYPE_Q4_0 => 18, GGML_TYPE_Q4_1 => 20, GGML_TYPE_Q5_0 => 22, GGML_TYPE_Q5_1 => 24,
    GGML_TYPE_Q8_0 => 34, GGML_TYPE_Q8_1 => 36,
    GGML_TYPE_Q2_K => 84, GGML_TYPE_Q3_K => 110, GGML_TYPE_Q4_K => 144, GGML_TYPE_Q5_K => 176,
    GGML_TYPE_Q6_K => 210, GGML_TYPE_Q8_K => 292,
    GGML_TYPE_IQ2_XXS => 66, GGML_TYPE_IQ2_XS => 74, GGML_TYPE_IQ3_XXS => 98, GGML_TYPE_IQ1_S => 50,
    GGML_TYPE_IQ4_NL => 18, GGML_TYPE_IQ3_S => 110, GGML_TYPE_IQ2_S => 82, GGML_TYPE_IQ4_XS => 136,
    GGML_TYPE_IQ1_M => 56, GGML_TYPE_TQ1_0 => 54, GGML_TYPE_TQ2_0 => 66, GGML_TYPE_MXFP4 => 17,
    GGML_TYPE_FQ4_G256 => 132,
)
const _GGML_BLCK_SIZE = Dict{GGMLType, Int}(
    GGML_TYPE_F32 => 1, GGML_TYPE_F16 => 1, GGML_TYPE_BF16 => 1,
    GGML_TYPE_I8 => 1, GGML_TYPE_I16 => 1, GGML_TYPE_I32 => 1, GGML_TYPE_I64 => 1, GGML_TYPE_F64 => 1,
    GGML_TYPE_Q4_0 => 32, GGML_TYPE_Q4_1 => 32, GGML_TYPE_Q5_0 => 32, GGML_TYPE_Q5_1 => 32,
    GGML_TYPE_Q8_0 => 32, GGML_TYPE_Q8_1 => 32,
    GGML_TYPE_Q2_K => 256, GGML_TYPE_Q3_K => 256, GGML_TYPE_Q4_K => 256, GGML_TYPE_Q5_K => 256,
    GGML_TYPE_Q6_K => 256, GGML_TYPE_Q8_K => 256,
    GGML_TYPE_IQ2_XXS => 256, GGML_TYPE_IQ2_XS => 256, GGML_TYPE_IQ3_XXS => 256, GGML_TYPE_IQ1_S => 256,
    GGML_TYPE_IQ4_NL => 32, GGML_TYPE_IQ3_S => 256, GGML_TYPE_IQ2_S => 256, GGML_TYPE_IQ4_XS => 256,
    GGML_TYPE_IQ1_M => 256, GGML_TYPE_TQ1_0 => 256, GGML_TYPE_TQ2_0 => 256, GGML_TYPE_MXFP4 => 32,
    GGML_TYPE_FQ4_G256 => 256,
)

ggml_type_size(t::GGMLType) = get(_GGML_TYPE_SIZE, t) do
    error("GGUFForge: no on-disk size known for ggml type $t")
end
ggml_blck_size(t::GGMLType) = get(_GGML_BLCK_SIZE, t) do
    error("GGUFForge: no block length known for ggml type $t")
end

# ponytail: converting TO BFloat16 — `BFloat16.(x)`, `map(BFloat16, x)`, or even a plain
# scalar `@inbounds for i in eachindex(x); out[i] = BFloat16(x[i]); end` loop inside a
# *compiled* function — hits a hard LLVM SelectionDAG crash ("Cannot select: v16bf16 =
# insert_subvector ...", X86ISD::VFPROUND) on this host's AVX512-BF16 CPU (AMD Zen5-class,
# `avx512_bf16` flag) with the LLVM 18.1 bundled in Julia 1.12.6. It SIGABRTs the whole
# process — not a catchable Julia exception — because LLVM's auto-vectorizer batches the
# scalar `BFloat16(::Float32)` (== `Base.fptrunc`) calls into a vectorized `vcvtneps2bf16`-
# shaped pattern that this LLVM/hardware combination cannot select, regardless of `@simd`
# hints (confirmed: crashes even in a hint-free `@inbounds` loop; only an *interpreted*,
# i.e. never-JIT'd, top-level loop avoids it, which is not a usable workaround for library
# code). Root cause is in BFloat16s.jl's `llvm_arithmetic` path (bfloat16.jl:166), which is
# hard-selected by `Sys.ARCH`/LLVM version with no runtime opt-out.
#
# Workaround: bypass `BFloat16(::Float32)` (and hence `Base.fptrunc`) entirely and do the
# round-to-nearest-even truncation ourselves in plain integer arithmetic — the exact
# algorithm BFloat16s.jl itself uses on platforms where `llvm_arithmetic` is false (see
# bfloat16.jl:173-180). This never emits a bf16-typed SIMD instruction, so it can't hit
# this codegen bug; verified bit-exact against native `BFloat16(x)` (interpreted, scalar)
# for finite/subnormal/overflow/NaN/Inf/±0.0 inputs, and crash-free at 200k elements.
# Upgrade path: once Julia bundles a fixed LLVM, `T.(arr)` is fine for T===BFloat16 too —
# but this costs nothing extra and removes a hardware-specific footgun either way.
@inline function _f32_to_bf16_bits(x::Float32)::UInt16
    isnan(x) && return 0x7fc0 # BFloat16s.jl's NaNB16 bit pattern
    h = reinterpret(UInt32, x)
    h += 0x7fff + ((h >> 16) & 0x01)
    return (h >> 16) % UInt16
end

function cast_elements(::Type{T}, arr::AbstractArray) where {T}
    T === BFloat16 || return T.(arr)
    out = Array{BFloat16}(undef, size(arr))
    @inbounds for i in eachindex(arr)
        out[i] = reinterpret(BFloat16, _f32_to_bf16_bits(Float32(arr[i])))
    end
    return out
end
