## GGUF v3 parser: header, KV metadata, tensor infos, and a lazy mmap'd tensor-data view.
## Layout, alignment rule and string encoding are taken from the spec (see types.jl header
## comment). Little-endian only (matches "Little-endian throughout" in the design; this
## package assumes an LE host, as does everything else in the GGML/llama.cpp ecosystem in
## practice).

struct GGUFTensorInfo
    name::String
    dims::Vector{Int}       # GGUF/"ne" order == reverse(python shape); see Trap 1 in DESIGN.md
    ggml_type::GGMLType
    offset::UInt64           # relative to the tensor_data section start, multiple of ALIGNMENT
end

struct GGUFFile{D <: AbstractVector{UInt8}} <: AbstractTensorSource
    metadata::Dict{String, Any}
    tensor_infos::Vector{GGUFTensorInfo}
    index::Dict{String, Int}
    data::D                  # tensor_data section, sliced out of the mmap'd file
    alignment::UInt32
end

_align_up(x::Integer, alignment::Integer) = x + (alignment - x % alignment) % alignment

function _read_string(io::IO)::String
    n = Int(ltoh(read(io, UInt64)))
    return String(read(io, n))
end

function _read_scalar(io::IO, tag::GGUFValueType)
    tag == GGUF_STRING && return _read_string(io)
    tag == GGUF_BOOL && return read(io, UInt8) != 0x00
    T = _TYPE_FOR_KV_TAG[tag]
    return ltoh(read(io, T))
end

function _read_typed_value(io::IO)
    tag = GGUFValueType(ltoh(read(io, UInt32)))
    if tag == GGUF_ARRAY
        elemtag = GGUFValueType(ltoh(read(io, UInt32)))
        n = Int(ltoh(read(io, UInt64)))
        T = elemtag == GGUF_STRING ? String : (elemtag == GGUF_BOOL ? Bool : _TYPE_FOR_KV_TAG[elemtag])
        vals = Vector{T}(undef, n)
        for i in 1:n
            vals[i] = _read_scalar(io, elemtag)
        end
        return vals
    else
        return _read_scalar(io, tag)
    end
end

"""
    read_gguf(path::AbstractString) -> GGUFFile

Parse a GGUF v3 file: eagerly reads the header, metadata KVs and tensor infos; tensor
data is exposed lazily via `tensor_data`/`getindex`, backed by an mmap of the file (no
tensor bytes are copied at open time).
"""
function read_gguf(path::AbstractString)::GGUFFile
    io = open(path, "r")
    local metadata, infos, tensor_data_start, alignment
    try
        magic = String(read(io, 4))
        magic == "GGUF" || error("read_gguf: not a GGUF file (bad magic $(repr(magic))) at $path")
        version = ltoh(read(io, UInt32))
        version == 3 || error("read_gguf: unsupported GGUF version $version (GGUFForge only supports v3)")
        tensor_count = Int(ltoh(read(io, UInt64)))
        kv_count = Int(ltoh(read(io, UInt64)))

        metadata = Dict{String, Any}()
        sizehint!(metadata, kv_count)
        for _ in 1:kv_count
            key = _read_string(io)
            metadata[key] = _read_typed_value(io)
        end
        alignment = UInt32(get(metadata, "general.alignment", 32))

        infos = Vector{GGUFTensorInfo}(undef, tensor_count)
        for i in 1:tensor_count
            name = _read_string(io)
            ndim = Int(ltoh(read(io, UInt32)))
            ndim <= 4 || error("read_gguf: tensor \"$name\" has $ndim dimensions (spec allows at most 4)")
            dims = [Int(ltoh(read(io, UInt64))) for _ in 1:ndim]
            gtype = GGMLType(ltoh(read(io, UInt32)))
            offset = ltoh(read(io, UInt64))
            infos[i] = GGUFTensorInfo(name, dims, gtype, offset)
        end

        pos = position(io)
        pad = _align_up(pos, alignment) - pos
        pad > 0 && skip(io, pad)
        tensor_data_start = position(io)
    finally
        close(io)
    end

    mmapped = Mmap.mmap(path)
    data = @view mmapped[(tensor_data_start + 1):end]
    index = Dict{String, Int}(info.name => i for (i, info) in enumerate(infos))
    return GGUFFile(metadata, infos, index, data, alignment)
end

tensor_names(f::GGUFFile)::Vector{String} = [info.name for info in f.tensor_infos]

function tensor_meta(f::GGUFFile, name::AbstractString)::@NamedTuple{dims::Vector{Int}, dtype::Symbol}
    info = f.tensor_infos[f.index[name]]
    T = get(_GGML_ELTYPE, info.ggml_type, nothing)
    # Quantized types have no decodable Julia eltype (v0.1 non-goal), but their *metadata*
    # must still be readable — e.g. diffing a Q4_K_M reference file. Report the GGML name
    # (:Q4_K, :Q8_0, …) instead of erroring; only `tensor_data` demands decodability.
    dtype = T === nothing ? Symbol(replace(String(Symbol(info.ggml_type)), "GGML_TYPE_" => "")) :
        Symbol(T)
    return (dims = reverse(info.dims), dtype = dtype)
end

function tensor_data(f::GGUFFile, name::AbstractString)::AbstractArray
    info = f.tensor_infos[f.index[name]]
    T = julia_type_for(info.ggml_type)
    dims = info.dims
    n = prod(dims)  # prod(Int[]) == 1, correctly handles a 0-d tensor
    start = info.offset + 0x01
    stop = info.offset + UInt64(n) * UInt64(sizeof(T))
    raw = @view f.data[start:stop]
    # `dims` is GGUF/"ne" order == reverse(python shape); the raw bytes are the
    # original row-major bytes. Reinterpreting them into a Julia column-major array of
    # size `dims` reproduces the exact byte layout (dims[1] is the fastest-varying/
    # contiguous dim, matching row-major's last python dim). Reversing the dimension
    # order then recovers the python shape with elements in the correct position — the
    # same trick SafeTensors.jl uses on the way in (Trap 1 in DESIGN.md), applied in
    # reverse.
    arr = reshape(reinterpret(T, raw), Tuple(dims))
    return PermutedDimsArray(arr, ndims(arr):-1:1)
end

Base.getindex(f::GGUFFile, name::AbstractString) = tensor_data(f, name)
Base.haskey(f::GGUFFile, name::AbstractString) = haskey(f.index, name)

"""
    raw_tensor_bytes(f::GGUFFile, name::AbstractString) -> AbstractVector{UInt8}

A tensor's on-disk bytes, for any `GGMLType` including the quantized ones `tensor_data`
cannot decode. The byte count is `cld(nelem, blck_size) * type_size`, i.e. the file's own
block-aligned storage for that element count — not `nelem * type_size`, which only holds
for the type-size-1 element-wise types.
"""
function raw_tensor_bytes(f::GGUFFile, name::AbstractString)::AbstractVector{UInt8}
    info = f.tensor_infos[f.index[name]]
    nelem = prod(info.dims)
    nblocks = cld(nelem, ggml_blck_size(info.ggml_type))
    nbytes = nblocks * ggml_type_size(info.ggml_type)
    start = info.offset + 0x01
    stop = info.offset + UInt64(nbytes)
    return @view f.data[start:stop]
end
