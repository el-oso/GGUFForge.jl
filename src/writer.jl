## GGUF v3 writer: KV metadata + aligned tensor blobs, mirroring reader.jl's layout.

function _write_string(io::IO, s::AbstractString)
    b = codeunits(s)
    write(io, htol(UInt64(length(b))))
    write(io, b)
    return nothing
end

_write_raw(io::IO, v::AbstractString) = _write_string(io, v)
_write_raw(io::IO, v::Bool) = write(io, UInt8(v))
_write_raw(io::IO, v) = write(io, htol(v))

function _write_typed_value(io::IO, value::AbstractVector{T}) where {T}
    write(io, htol(UInt32(GGUF_ARRAY)))
    elemtag = T == String ? GGUF_STRING : (T == Bool ? GGUF_BOOL : kv_tag_for(T))
    write(io, htol(UInt32(elemtag)))
    write(io, htol(UInt64(length(value))))
    for v in value
        _write_raw(io, v)
    end
    return nothing
end

function _write_typed_value(io::IO, value)
    tag = value isa String ? GGUF_STRING : (value isa Bool ? GGUF_BOOL : kv_tag_for(typeof(value)))
    write(io, htol(UInt32(tag)))
    _write_raw(io, value)
    return nothing
end

function _write_kv(io::IO, key::AbstractString, value)
    _write_string(io, key)
    _write_typed_value(io, value)
    return nothing
end

function _get_alignment(kvs)
    for (k, v) in kvs
        k == "general.alignment" && return Int(v)
    end
    return 32
end

"""
    write_gguf(path, kvs, tensors; ) -> String

`kvs::AbstractVector{<:Pair{<:AbstractString}}` — ordered metadata key/value pairs.
`tensors::AbstractVector{<:Pair{<:AbstractString}}` — ordered `name => array` pairs,
arrays in **python shape/order** (as returned by `tensor_data` on an
`AbstractTensorSource`) and already cast to the element type to be written
(`Float32`/`Float16`/`BFloat16`). Returns `path`.
"""
function write_gguf(path::AbstractString, kvs::AbstractVector, tensors::AbstractVector)::String
    alignment = _get_alignment(kvs)
    open(path, "w") do io
        write(io, UInt8('G'), UInt8('G'), UInt8('U'), UInt8('F'))
        write(io, htol(UInt32(3)))
        write(io, htol(UInt64(length(tensors))))
        write(io, htol(UInt64(length(kvs))))
        for (k, v) in kvs
            _write_kv(io, k, v)
        end

        # Trap 1: GGUF dims are reverse(python shape); bytes are the row-major bytes of
        # the python-shaped array, i.e. `permutedims(arr, ndims(arr):-1:1)` in Julia
        # column-major storage (the reversal is its own inverse — reader.jl undoes it
        # the same way).
        offsets = UInt64[]
        off = UInt64(0)
        for (_, arr) in tensors
            nb = UInt64(sizeof(eltype(arr)) * length(arr))
            push!(offsets, off)
            off = _align_up(off + nb, alignment)
        end

        for (i, (name, arr)) in enumerate(tensors)
            ndims(arr) <= 4 || error("write_gguf: tensor \"$name\" has $(ndims(arr)) dims (spec allows at most 4)")
            _write_string(io, name)
            dims = reverse(collect(Int, size(arr)))
            write(io, htol(UInt32(length(dims))))
            for d in dims
                write(io, htol(UInt64(d)))
            end
            write(io, htol(UInt32(ggml_type_for(eltype(arr)))))
            write(io, htol(offsets[i]))
        end

        pos = position(io)
        pad = _align_up(pos, alignment) - pos
        pad > 0 && write(io, zeros(UInt8, pad))
        tensor_data_start = position(io)

        for (i, (name, arr)) in enumerate(tensors)
            cur = position(io) - tensor_data_start
            padnow = Int(offsets[i]) - cur
            padnow > 0 && write(io, zeros(UInt8, padnow))
            row_major = permutedims(arr, ndims(arr):-1:1)
            write(io, row_major)
        end
    end
    return path
end
