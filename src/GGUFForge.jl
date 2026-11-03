module GGUFForge

using JSON
using SafeTensors
using BFloat16s
using Mmap
using TypeContracts

## --- Contracts (TypeContracts.jl) -----------------------------------------------------
## Two interfaces, per DESIGN.md §Contracts. Forward-declare, `@contract` the abstract
## type, define concrete methods in the included files below, `@verify_all` at the end.

abstract type AbstractTensorSource end   # something that yields named, python-shaped tensors

function tensor_names end                 # (::Self) :: Vector{String}
function tensor_meta end                  # (::Self, name) :: dims (python order) + dtype
function tensor_data end                  # (::Self, name) :: AbstractArray (python-shaped)

@contract AbstractTensorSource begin
    tensor_names(::Self)::Vector{String}
    tensor_meta(::Self, ::AbstractString)::@NamedTuple{dims::Vector{Int}, dtype::Symbol}
    tensor_data(::Self, ::AbstractString)::AbstractArray
end

abstract type AbstractArch end            # per-architecture knowledge (tensor names, hparams)

function map_tensor_name end              # (::Self, hf_name) :: Union{Nothing,String}
function metadata_kvs end                 # (::Self, config) :: Vector{Pair{String,Any}}
function tokenizer_kvs end                # (::Self, model_dir) :: Vector{Pair{String,Any}}

@contract AbstractArch begin
    map_tensor_name(::Self, ::AbstractString)::Union{Nothing, String}
    metadata_kvs(::Self, ::AbstractDict)::Vector{Pair{String, Any}}
    tokenizer_kvs(::Self, ::AbstractString)::Vector{Pair{String, Any}}
end

## --- Includes ---------------------------------------------------------------------------

include("types.jl")
include("reader.jl")
include("writer.jl")
include("hfmodel.jl")
include("lora.jl")
include("arch/qwen2.jl")
include("forge.jl")
include("quantize.jl")

export forge, read_gguf, quantize, raw_tensor_bytes

# The instance `read_gguf` returns: its data is a view of the mmapped file.
@verify GGUFFile{SubArray{UInt8, 1, Vector{UInt8}, Tuple{UnitRange{Int}}, true}}
@verify_all

end # module GGUFForge
