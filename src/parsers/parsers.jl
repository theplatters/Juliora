"""
Juliora GLORIA parser.

Reads unquoted, delimiter-separated GLORIA SUT/satellite CSV files with a fast
byte scanner and builds complete [`MRIO`](@ref) databases.

# CSV assumptions

- Files are plain unquoted CSV: fields are separated by a single delimiter
  (default `','`) and rows by `'\\n'` (`'\\r\\n'` is tolerated). Quote handling
  is NOT implemented: a `'"'` character is treated as ordinary field content
  and such a field falls back to `0.0` (see below).
- Every row must contain exactly the expected number of fields. Empty fields
  (two adjacent delimiters, or a delimiter at a row start/end) parse as `0.0`;
  short/long rows throw [`ParserError`](@ref).
- Any number of trailing delimiters/whitespace after the expected field count
  at end-of-row is tolerated (`_check_row_trailing`): values are fully
  consumed by then, so no misalignment is possible.
- Unparseable tokens are leniently treated as `0.0` (the whole field is
  skipped, never re-scanned mid-field), so sparse/placeholder cells do not
  abort a parse.
- A leading UTF-8 BOM (`EF BB BF`) is skipped.
- Table dimensions are inferred from the Y file assuming 6 final-demand
  categories per region, then cross-validated against the T file.
"""
module Parser

using CSV
using DataFrames
import ZipArchives as za
using LinearAlgebra
using Mmap
using Parsers
using XLSX
using JLD2
import ..Juliora: MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, LeontiefFactorization, assemble_mrio!

export ParserError, ParserWarning, GloriaSource, entry_bytes, readme_path, parse_gloria_sut, sut_to_iot!, save_gloria_cache, load_gloria_cache, is_gloria_cache_path, is_gloria_zip_path

# Custom Exceptions
struct ParserError <: Exception
    msg::String
end
struct ParserWarning <: Exception
    msg::String
end

const NEW_LINE = 0x0a
const CARRIAGE_RETURN = 0x0d
const N_REGIONS = 164
const N_SECTORS = 120

const GLORIA_CACHE_SCHEMA = "Juliora.GLORIA.MRIO"
const GLORIA_CACHE_VERSION = 3 # Bump when the serialized layout or required fields change.
const _GLORIA_CACHE_FIELDS = ("A", "T", "VA", "FD", "X", "env")

is_gloria_cache_path(path::String) = endswith(lowercase(path), ".jld2") || endswith(lowercase(path), ".jdl2")
is_gloria_zip_path(path::String) = endswith(lowercase(path), ".zip")

include("gloria_source.jl")

function _check_cache_path(path::String)
    return is_gloria_cache_path(path) ||
        throw(ArgumentError("GLORIA cache path must end in .jld2 (the .jdl2 alias is also accepted): $path"))
end

"""
    save_gloria_cache(path::String, mrio::MRIO)

Save the `MRIO` to a versioned JLD2 cache, including labels and environmental
data. The Leontief factorization `L` is never stored; it is reconstructed lazily
and factored on first use after loading. Creates parent directories and writes
atomically. `.jdl2` is accepted as an alias for `.jld2`; returns the supplied
path.
"""
function save_gloria_cache(path::String, mrio::MRIO)
    _check_cache_path(path)
    target = abspath(path)
    isdir(target) && throw(ArgumentError("Cannot save GLORIA cache: target is a directory: $path"))
    parent = dirname(target)
    mkpath(parent)
    temporary_path, temporary_io = mktemp(parent)
    close(temporary_io)
    try
        jldopen(temporary_path, "w") do file
            file["schema"] = GLORIA_CACHE_SCHEMA
            file["schema_version"] = GLORIA_CACHE_VERSION
            file["A"] = mrio.A
            file["T"] = mrio.T
            file["VA"] = mrio.VA
            file["FD"] = mrio.FD
            file["X"] = mrio.X
            file["env"] = mrio.env
        end
        Base.mv(temporary_path, target; force = true)
    catch err
        isfile(temporary_path) && rm(temporary_path; force = true)
        throw(ErrorException("Could not save GLORIA cache $path: $(sprint(showerror, err))"))
    end
    return path
end

save_gloria_cache(mrio::MRIO, path::String) = save_gloria_cache(path, mrio)

"""
    load_gloria_cache(path::String)::MRIO

Load and validate an MRIO from a versioned `.jld2` cache (schema version 3).
The `.jdl2` spelling is also accepted. The Leontief factorization `L` is
reconstructed lazily for square systems and factored on first use. Missing,
malformed, stale (version 1 or 2), incompatible, and invalid files produce
descriptive errors.
"""
function load_gloria_cache(path::String)::MRIO
    _check_cache_path(path)
    isdir(path) && throw(ArgumentError("Cannot load GLORIA cache: path is a directory: $path"))
    isfile(path) || throw(ArgumentError("GLORIA cache file does not exist: $path"))
    file = try
        jldopen(path, "r")
    catch err
        throw(ErrorException("Malformed GLORIA cache $path: $(sprint(showerror, err))"))
    end
    try
        haskey(file, "schema") && haskey(file, "schema_version") ||
            throw(ArgumentError("GLORIA cache has the wrong schema (missing required fields): $path"))
        file["schema"] == GLORIA_CACHE_SCHEMA ||
            throw(ArgumentError("Unsupported GLORIA cache schema in $path"))
        version = file["schema_version"]
        version == GLORIA_CACHE_VERSION ||
            throw(
            ArgumentError(
                "GLORIA cache at $path has version $version (expected $GLORIA_CACHE_VERSION) " *
                    "and appears stale or incompatible (written by another Juliora version); " *
                    "re-parse with Gloria and overwrite the cache"
            )
        )
        all(k -> haskey(file, k), _GLORIA_CACHE_FIELDS) ||
            throw(ArgumentError("GLORIA cache has the wrong schema (missing required fields): $path"))
        A, T, VA, FD, X, env = try
            (file["A"], file["T"], file["VA"], file["FD"], file["X"], file["env"])
        catch err
            throw(
                ErrorException(
                    "GLORIA cache at $path appears stale or incompatible (written by another Juliora version); " *
                        "re-parse with Gloria and overwrite the cache: $(sprint(showerror, err))"
                )
            )
        end
        A isa MatrixEntry && T isa MatrixEntry && VA isa MatrixEntry &&
            FD isa MatrixEntry && X isa SeriesEntry &&
            (env === nothing || env isa EnvironmentalExtension) ||
            throw(ArgumentError("GLORIA cache contains invalid field types: $path"))
        L = size(A.data, 1) == size(A.data, 2) ? LeontiefFactorization(A) : nothing
        return MRIO(A, T, VA, FD, L, X, env)
    finally
        close(file)
    end
end

const UTF8_BOM = (0xef, 0xbb, 0xbf)

"""Return 3 when `raw` starts with a UTF-8 BOM, else 0 (scan start offset)."""
@inline function _bom_offset(raw::Vector{UInt8})::Int
    return length(raw) >= 3 && raw[1] == UTF8_BOM[1] && raw[2] == UTF8_BOM[2] && raw[3] == UTF8_BOM[3] ? 3 : 0
end

abstract type AbstractGloriaElement end
struct TFile <: AbstractGloriaElement end
struct YFile <: AbstractGloriaElement end
struct VAFile <: AbstractGloriaElement end
struct QFile <: AbstractGloriaElement end
struct YQFile <: AbstractGloriaElement end

const _ROW_SCAN_MIN_CHUNK = 1 << 20 # 1 MiB minimum chunk for threaded newline search

function _find_newlines_range(raw_bytes::Vector{UInt8}, lo::Int, hi::Int, est::Int = 0)::Vector{Int}
    starts = Int[]
    est > 0 && sizehint!(starts, est)
    chunk = @view raw_bytes[lo:hi]
    offset = lo - 1
    pos = 1
    n = length(chunk)
    while pos <= n
        idx = findnext(==(NEW_LINE), chunk, pos)
        idx === nothing && break
        push!(starts, offset + idx + 1)
        pos = idx + 1
    end
    return starts
end

"""
    find_row_starts(raw_bytes::Vector{UInt8}, est_rows::Integer = 0)

Scans raw byte vectors for newline delimiters to map out matrix coordinate rows.
Uses a chunked, threaded `memchr`-backed newline search for large buffers.
"""
function find_row_starts(raw_bytes::Vector{UInt8}, est_rows::Integer = 0)::Vector{Int}
    len = length(raw_bytes)
    len == 0 && return Int[]
    scan_end = len - 1
    scan_end < 1 && return Int[1]

    nchunks = min(Threads.nthreads(), max(1, scan_end ÷ _ROW_SCAN_MIN_CHUNK))
    if nchunks <= 1
        row_starts = Int[1]
        est_rows > 1 && sizehint!(row_starts, Int(est_rows))
        chunk = @view raw_bytes[1:scan_end]
        pos = 1
        while pos <= scan_end
            idx = findnext(==(NEW_LINE), chunk, pos)
            idx === nothing && break
            push!(row_starts, idx + 1)
            pos = idx + 1
        end
        return row_starts
    end

    est_per_chunk = est_rows > 0 ? cld(Int(est_rows), nchunks) : 0
    tasks = Vector{Task}(undef, nchunks)
    for c in 1:nchunks
        lo = div((c - 1) * scan_end, nchunks) + 1
        hi = div(c * scan_end, nchunks)
        tasks[c] = Threads.@spawn _find_newlines_range(raw_bytes, lo, hi, est_per_chunk)
    end
    parts = [fetch(t)::Vector{Int} for t in tasks]

    total = 1
    for p in parts
        total += length(p)
    end
    row_starts = Vector{Int}(undef, total)
    @inbounds row_starts[1] = 1
    cursor = 2
    for p in parts
        np = length(p)
        if np > 0
            copyto!(row_starts, cursor, p, 1, np)
            cursor += np
        end
    end
    return row_starts
end


"""Index of the next `delim_byte` at or after `pos`, bounded by `row_end`.

`row_end` is exclusive: the returned index satisfies `pos <= result <= row_end`
and never points past the end of the current row, so field scanning cannot
wrap into the next row.
"""
@inline function _field_end(raw_data::Vector{UInt8}, pos::Int, row_end::Int, delim_byte::UInt8)::Int
    fend = pos
    while fend < row_end
        @inbounds b = raw_data[fend]
        b == delim_byte && break
        fend += 1
    end
    return fend
end

"""Parse the field `raw_data[fstart:(fend - 1)]` as `Float64`.

Empty fields and unparseable tokens leniently yield `0.0`; the caller always
advances past the whole field (to `fend + 1`), never re-scanning mid-field.
"""
@inline function _parse_field_value(raw_data::Vector{UInt8}, fstart::Int, fend::Int, opts::Parsers.Options)::Float64
    fstart >= fend && return 0.0
    if fend == fstart + 1
        @inbounds return raw_data[fstart] == 0x30 ? 0.0 : _xparse_or_zero(raw_data, fstart, fend, opts)
    end
    return _xparse_or_zero(raw_data, fstart, fend, opts)
end

@inline function _xparse_or_zero(raw_data::Vector{UInt8}, fstart::Int, fend::Int, opts::Parsers.Options)::Float64
    res = Parsers.xparse(Float64, raw_data, fstart, fend - 1, opts)
    return Parsers.ok(res.code) ? res.val : 0.0
end

"""Check that `raw_data[pos:(row_end - 1)]` holds only delimiters/whitespace.

Called after the expected field count was consumed; any other byte means the
row has extra fields. Throws `ParserError` naming `fname` and the row.
"""
function _check_row_trailing(raw_data::Vector{UInt8}, pos::Int, row_end::Int, delim_byte::UInt8, fname::String, i::Integer, ncols::Integer)
    p = pos
    while p < row_end
        @inbounds b = raw_data[p]
        if b == delim_byte || b == 0x20 || b == 0x09 || b == CARRIAGE_RETURN
            p += 1
        else
            throw(ParserError("$fname row $i: expected $ncols fields, found more"))
        end
    end
    return nothing
end

function count_first_row_columns(raw_data::Vector{UInt8}, delim_byte::UInt8)::Int
    ncols = 1
    @inbounds for pos in 1:length(raw_data)
        b = raw_data[pos]
        if b == delim_byte
            ncols += 1
        elseif b == NEW_LINE
            break
        end
    end
    return ncols
end

"""
    TableLayout{K}

Precomputed `Int32` row and column index tables driving [`scan_table!`](@ref).

- `nrows`, `ncols`: expected input CSV dimensions.
- `row_dest[i]`: destination index in `1:K`, or `0` to skip row `i` (column
  count validation still runs on skipped rows).
- `row_local[i]`: target row index in destination `row_dest[i]` (`0` when
  skipped).
- `col_local[d][j]`: target column index in destination `d` for input column
  `j`, or `0` to skip field `(i, j)`.
- `row_labels`, `col_labels`, `n_sectors`: optional metadata used only when
  formatting off-diagonal supply [`ParserError`](@ref) messages.
"""
struct TableLayout{K}
    nrows::Int
    ncols::Int
    row_dest::Vector{Int32}
    row_local::Vector{Int32}
    col_local::NTuple{K, Vector{Int32}}
    row_labels::Union{Nothing, Vector{String}}
    col_labels::Union{Nothing, Vector{String}}
    n_sectors::Int
end

function TableLayout(
        nrows::Integer,
        ncols::Integer,
        row_dest::AbstractVector{<:Integer},
        row_local::AbstractVector{<:Integer},
        col_local::NTuple{K, AbstractVector{<:Integer}};
        row_labels::Union{Nothing, Vector{String}} = nothing,
        col_labels::Union{Nothing, Vector{String}} = nothing,
        n_sectors::Integer = 0,
    ) where {K}
    (nrows < 0 || ncols < 0) && throw(ArgumentError("nrows and ncols must be non-negative"))
    length(row_dest) == nrows ||
        throw(ArgumentError("row_dest length ($(length(row_dest))) must equal nrows ($nrows)"))
    length(row_local) == nrows ||
        throw(ArgumentError("row_local length ($(length(row_local))) must equal nrows ($nrows)"))
    for (d, cm) in enumerate(col_local)
        length(cm) == ncols ||
            throw(ArgumentError("col_local[$d] length ($(length(cm))) must equal ncols ($ncols)"))
    end
    return TableLayout{K}(
        Int(nrows),
        Int(ncols),
        Int32.(row_dest),
        Int32.(row_local),
        ntuple(d -> Int32.(col_local[d]), Val(K)),
        row_labels,
        col_labels,
        Int(n_sectors),
    )
end

function TableLayout(
        nrows::Integer,
        ncols::Integer,
        row_dest::AbstractVector{<:Integer},
        row_local::AbstractVector{<:Integer},
        col_local::AbstractVector{<:Integer};
        row_labels::Union{Nothing, Vector{String}} = nothing,
        col_labels::Union{Nothing, Vector{String}} = nothing,
        n_sectors::Integer = 0,
    )
    return TableLayout(
        nrows, ncols, row_dest, row_local, (col_local,);
        row_labels = row_labels, col_labels = col_labels, n_sectors = n_sectors,
    )
end

function _industry_col_map(n_regions::Int, n_sectors::Int)::Vector{Int32}
    ncols = 2 * n_regions * n_sectors
    col_map = zeros(Int32, ncols)
    local_idx = Int32(0)
    @inbounds for r in 0:(n_regions - 1)
        base = 2 * r * n_sectors
        for s in 1:n_sectors
            local_idx += Int32(1)
            col_map[base + s] = local_idx
        end
    end
    return col_map
end

function _product_col_map(n_regions::Int, n_sectors::Int)::Vector{Int32}
    ncols = 2 * n_regions * n_sectors
    col_map = zeros(Int32, ncols)
    local_idx = Int32(0)
    @inbounds for r in 0:(n_regions - 1)
        base = (2 * r + 1) * n_sectors
        for s in 1:n_sectors
            local_idx += Int32(1)
            col_map[base + s] = local_idx
        end
    end
    return col_map
end

"""Build the [`TableLayout`](@ref) for a GLORIA T (Supply-Use) table.

Destination 1 receives supply entries (`industry` rows × `product` columns,
stored diagonally in `Diagonal(g)`); destination 2 receives use entries
(`product` rows × `industry` columns, stored densely in `U`).
"""
function t_layout(
        n_regions::Integer,
        n_sectors::Integer;
        row_labels::Union{Nothing, Vector{String}} = nothing,
        col_labels::Union{Nothing, Vector{String}} = nothing,
    )::TableLayout{2}
    nr = Int(n_regions)
    ns = Int(n_sectors)
    (nr < 0 || ns < 0) && throw(ArgumentError("n_regions and n_sectors must be non-negative"))
    n = 2 * nr * ns
    row_dest = Vector{Int32}(undef, n)
    row_local = Vector{Int32}(undef, n)
    local_idx = Int32(0)
    @inbounds for r in 0:(nr - 1)
        ind_base = 2 * r * ns
        prod_base = ind_base + ns
        for s in 1:ns
            local_idx += Int32(1)
            row_dest[ind_base + s] = Int32(1)
            row_local[ind_base + s] = local_idx
            row_dest[prod_base + s] = Int32(2)
            row_local[prod_base + s] = local_idx
        end
    end
    col_local = (_product_col_map(nr, ns), _industry_col_map(nr, ns))
    return TableLayout{2}(n, n, row_dest, row_local, col_local, row_labels, col_labels, ns)
end

"""Build the [`TableLayout`](@ref) for a GLORIA Y (final-demand) table."""
function y_layout(n_regions::Integer, n_sectors::Integer, ncols::Integer)::TableLayout{1}
    nr = Int(n_regions)
    ns = Int(n_sectors)
    nc = Int(ncols)
    (nr < 0 || ns < 0 || nc < 0) && throw(ArgumentError("n_regions, n_sectors, and ncols must be non-negative"))
    nrows = 2 * nr * ns
    row_dest = zeros(Int32, nrows)
    row_local = zeros(Int32, nrows)
    local_idx = Int32(0)
    @inbounds for r in 0:(nr - 1)
        prod_base = (2 * r + 1) * ns
        for s in 1:ns
            local_idx += Int32(1)
            row_dest[prod_base + s] = Int32(1)
            row_local[prod_base + s] = local_idx
        end
    end
    col_local = (collect(Int32, 1:nc),)
    return TableLayout{1}(nrows, nc, row_dest, row_local, col_local, nothing, nothing, ns)
end

"""Build the [`TableLayout`](@ref) for a GLORIA VA (value-added) table."""
function va_layout(nrows::Integer, n_regions::Integer, n_sectors::Integer)::TableLayout{1}
    m = Int(nrows)
    nr = Int(n_regions)
    ns = Int(n_sectors)
    (m < 0 || nr < 0 || ns < 0) && throw(ArgumentError("nrows, n_regions, and n_sectors must be non-negative"))
    ncols = 2 * nr * ns
    row_dest = fill(Int32(1), m)
    row_local = collect(Int32, 1:m)
    col_local = (_industry_col_map(nr, ns),)
    return TableLayout{1}(m, ncols, row_dest, row_local, col_local, nothing, nothing, ns)
end

"""Build the [`TableLayout`](@ref) for a GLORIA Q (satellite) table."""
function q_layout(nrows::Integer, n_regions::Integer, n_sectors::Integer)::TableLayout{1}
    return va_layout(nrows, n_regions, n_sectors)
end

"""Build the [`TableLayout`](@ref) for a GLORIA YQ (final-demand satellite) table."""
function yq_layout(nrows::Integer, n_regions::Integer, n_fd::Integer)::TableLayout{1}
    m = Int(nrows)
    nr = Int(n_regions)
    nf = Int(n_fd)
    (m < 0 || nr < 0 || nf < 0) && throw(ArgumentError("nrows, n_regions, and n_fd must be non-negative"))
    ncols = nr * nf
    row_dest = fill(Int32(1), m)
    row_local = collect(Int32, 1:m)
    col_local = (collect(Int32, 1:ncols),)
    return TableLayout{1}(m, ncols, row_dest, row_local, col_local, nothing, nothing, 0)
end

function _format_sut_label(labels::Union{Nothing, Vector{String}}, local_idx::Int, n_sectors::Int, kind::String)::String
    if labels !== nothing && 1 <= local_idx <= length(labels)
        return labels[local_idx]
    elseif n_sectors > 0
        region = (local_idx - 1) ÷ n_sectors + 1
        sector = (local_idx - 1) % n_sectors + 1
        return "$kind $local_idx (region $region, sector $sector)"
    else
        return "$kind $local_idx"
    end
end

@noinline function _throw_offdiag_supply(
        fname::String,
        i::Int,
        j::Int,
        local_i::Int,
        local_j::Int,
        v::Float64,
        layout::TableLayout,
    )
    rlabel = _format_sut_label(layout.row_labels, local_i, layout.n_sectors, "industry")
    clabel = _format_sut_label(layout.col_labels, local_j, layout.n_sectors, "product")
    throw(ParserError("$fname row $i ($rlabel), col $j ($clabel): non-zero off-diagonal supply entry $v"))
end

@inline function _write_cell!(
        M::Matrix{Float64},
        local_i::Int,
        local_j::Int,
        v::Float64,
        ::String,
        ::Int,
        ::Int,
        ::TableLayout,
    )
    @inbounds M[local_i, local_j] = v
    return nothing
end

@inline function _write_cell!(
        D::Diagonal{Float64, Vector{Float64}},
        local_i::Int,
        local_j::Int,
        v::Float64,
        fname::String,
        i::Int,
        j::Int,
        layout::TableLayout,
    )
    if local_i == local_j
        @inbounds D.diag[local_i] = v
    else
        _throw_offdiag_supply(fname, i, j, local_i, local_j, v, layout)
    end
    return nothing
end

function _scan_row!(
        target::D,
        col_map::Union{Nothing, Vector{Int32}},
        raw_bytes::Vector{UInt8},
        row_start::Int,
        row_end::Int,
        local_i::Int,
        ncols::Int,
        delim_byte::UInt8,
        opts::Parsers.Options,
        fname::String,
        i::Int,
        layout::TableLayout,
    ) where {D}
    pos = row_start
    row_view = @view raw_bytes[1:(row_end - 1)]
    for j in 1:ncols
        if pos >= row_end
            # A row ending in a delimiter (or a wholly empty first
            # field) still holds one final empty field -> 0.0.
            if pos == row_end && (j == 1 || @inbounds(raw_bytes[pos - 1]) == delim_byte)
                pos += 1
                continue
            end
            throw(ParserError("$fname row $i: expected $ncols fields, found $(j - 1)"))
        end
        @inbounds b = raw_bytes[pos]
        if b == delim_byte
            # Empty field -> 0.0, advance exactly one delimiter.
            pos += 1
            continue
        end
        if b == 0x30
            if pos + 1 < row_end && @inbounds(raw_bytes[pos + 1]) == delim_byte
                pos += 2
                continue
            elseif pos + 3 < row_end && delim_byte != 0x2e &&
                    @inbounds(raw_bytes[pos + 1]) == 0x2e &&
                    @inbounds(raw_bytes[pos + 2]) == 0x30 &&
                    @inbounds(raw_bytes[pos + 3]) == delim_byte
                pos += 4
                continue
            end
        end
        local_j = col_map === nothing ? Int32(0) : @inbounds(col_map[j])
        if local_j == Int32(0)
            idx = findnext(==(delim_byte), row_view, pos)
            fend = idx === nothing ? row_end : idx
            pos = fend + 1
            continue
        end
        fend = _field_end(raw_bytes, pos, row_end, delim_byte)
        v = _parse_field_value(raw_bytes, pos, fend, opts)
        if v != 0.0
            _write_cell!(target, local_i, Int(local_j), v, fname, i, j, layout)
        end
        pos = fend + 1
    end
    _check_row_trailing(raw_bytes, pos, row_end, delim_byte, fname, i, ncols)
    return nothing
end

@inline function _dispatch_row!(
        dests::Tuple,
        col_locals::Tuple,
        d::Int32,
        idx::Int,
        raw_bytes::Vector{UInt8},
        row_start::Int,
        row_end::Int,
        local_i::Int,
        ncols::Int,
        delim_byte::UInt8,
        opts::Parsers.Options,
        fname::String,
        i::Int,
        layout::TableLayout,
    )
    if d == idx
        _scan_row!(
            first(dests), first(col_locals), raw_bytes, row_start, row_end,
            local_i, ncols, delim_byte, opts, fname, i, layout,
        )
    else
        _dispatch_row!(
            Base.tail(dests), Base.tail(col_locals), d, idx + 1, raw_bytes, row_start, row_end,
            local_i, ncols, delim_byte, opts, fname, i, layout,
        )
    end
    return nothing
end

@inline function _dispatch_row!(
        ::Tuple{},
        ::Tuple{},
        d::Int32,
        ::Int,
        ::Vector{UInt8},
        ::Int,
        ::Int,
        ::Int,
        ::Int,
        ::UInt8,
        ::Parsers.Options,
        ::String,
        i::Int,
        ::TableLayout,
    )
    throw(ArgumentError("TableLayout row $i references out-of-range destination $d"))
end

"""
    scan_table!(dest, raw_bytes::Vector{UInt8}, layout::TableLayout; delim=',', fname="table", row_starts=nothing)

Scan an unquoted, delimiter-separated GLORIA CSV byte buffer into one or more
pre-zeroed destination matrices (`Matrix{Float64}` or `Diagonal{Float64, Vector{Float64}}`)
according to `layout`.

`dest` may be a single destination matrix when `layout isa TableLayout{1}` or a
`K`-tuple of destinations when `layout isa TableLayout{K}`. Returns `dest`.
"""
function scan_table!(
        dest::Tuple,
        raw_bytes::Vector{UInt8},
        layout::TableLayout{K};
        delim::Char = ',',
        fname::String = "table",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    ) where {K}
    length(dest) == K ||
        throw(ArgumentError("Expected $K destination(s) for TableLayout{$K}, got $(length(dest))"))
    len = length(raw_bytes)
    nrows = layout.nrows
    if nrows == 0 && len == 0
        return dest
    end

    rs = row_starts === nothing ? find_row_starts(raw_bytes, nrows) : row_starts
    length(rs) == nrows ||
        throw(ParserError("$fname: expected $nrows rows, found $(length(rs))"))

    delim_byte = UInt8(delim)
    opts = Parsers.Options(delim = delim)
    bom = _bom_offset(raw_bytes)
    last_row_end = (len > 0 && @inbounds(raw_bytes[len]) == NEW_LINE) ? len : len + 1

    ncols = layout.ncols
    row_dest = layout.row_dest
    row_local = layout.row_local
    col_local = layout.col_local

    err_flag = Threads.Atomic{Bool}(false)
    err_lock = ReentrantLock()
    row_err = Ref{Union{Nothing, ParserError}}(nothing)

    Threads.@threads for i in 1:nrows
        err_flag[] && continue
        try
            row_end = i < nrows ? @inbounds(rs[i + 1]) - 1 : last_row_end
            row_start = @inbounds(rs[i]) + (i == 1 ? bom : 0)
            d = @inbounds row_dest[i]
            if d == Int32(0)
                _scan_row!(
                    nothing, nothing, raw_bytes, row_start, row_end,
                    0, ncols, delim_byte, opts, fname, i, layout,
                )
            else
                local_i = Int(@inbounds row_local[i])
                _dispatch_row!(
                    dest, col_local, d, 1, raw_bytes, row_start, row_end,
                    local_i, ncols, delim_byte, opts, fname, i, layout,
                )
            end
        catch e
            e isa ParserError || rethrow()
            @lock err_lock begin
                if row_err[] === nothing
                    row_err[] = e
                    err_flag[] = true
                end
            end
        end
    end
    row_err[] !== nothing && throw(row_err[])

    return dest
end

function scan_table!(
        dest::AbstractMatrix{Float64},
        raw_bytes::Vector{UInt8},
        layout::TableLayout{1};
        delim::Char = ',',
        fname::String = "table",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    )
    scan_table!((dest,), raw_bytes, layout; delim = delim, fname = fname, row_starts = row_starts)
    return dest
end

function parse(
        ::TFile,
        raw_bytes::Vector{UInt8};
        delim::Char = ',',
        n_regions::Integer = N_REGIONS,
        n_sectors::Integer = N_SECTORS,
        fname::String = "T",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
        row_labels::Union{Nothing, Vector{String}} = nothing,
        col_labels::Union{Nothing, Vector{String}} = nothing,
    )::Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}}
    (n_regions < 0 || n_sectors < 0) && throw(ArgumentError("n_regions and n_sectors must be non-negative"))
    isempty(raw_bytes) && return (Diagonal(Float64[]), zeros(0, 0))

    layout = t_layout(n_regions, n_sectors; row_labels = row_labels, col_labels = col_labels)
    rs = row_starts === nothing ? find_row_starts(raw_bytes, layout.nrows) : row_starts
    length(rs) == layout.nrows ||
        throw(ParserError("$fname: expected $(layout.nrows) rows (2 x $n_regions regions x $n_sectors sectors), found $(length(rs))"))

    n = Int(n_regions) * Int(n_sectors)
    S = Diagonal(zeros(Float64, n))
    U = zeros(Float64, n, n)
    scan_table!((S, U), raw_bytes, layout; delim = delim, fname = fname, row_starts = rs)
    return (S, U)
end

function parse(
        ::VAFile,
        raw_data::Vector{UInt8};
        delim::Char = ',',
        n_regions::Integer = N_REGIONS,
        n_sectors::Integer = N_SECTORS,
        fname::String = "VA",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    )::Matrix{Float64}
    (n_regions < 0 || n_sectors < 0) && throw(ArgumentError("n_regions and n_sectors must be non-negative"))
    isempty(raw_data) && return zeros(0, 0)

    delim_byte = UInt8(delim)
    ncols_expected = 2 * Int(n_regions) * Int(n_sectors)
    ncols = count_first_row_columns(raw_data, delim_byte)
    ncols == ncols_expected ||
        throw(ParserError("$fname: expected $ncols_expected columns (2 x $n_regions regions x $n_sectors sectors), found $ncols"))

    rs = row_starts === nothing ? find_row_starts(raw_data, cld(length(raw_data), 2 * ncols + 2)) : row_starts
    layout = va_layout(length(rs), n_regions, n_sectors)
    VA = zeros(Float64, layout.nrows, Int(n_regions) * Int(n_sectors))
    return scan_table!(VA, raw_data, layout; delim = delim, fname = fname, row_starts = rs)
end

function parse(
        ::YFile,
        raw_data::Vector{UInt8};
        delim::Char = ',',
        n_regions::Integer = N_REGIONS,
        n_sectors::Integer = N_SECTORS,
        fname::String = "Y",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    )::Matrix{Float64}
    (n_regions < 0 || n_sectors < 0) && throw(ArgumentError("n_regions and n_sectors must be non-negative"))
    isempty(raw_data) && return zeros(0, 0)

    delim_byte = UInt8(delim)
    ncols = count_first_row_columns(raw_data, delim_byte)
    rs = row_starts === nothing ? find_row_starts(raw_data, cld(length(raw_data), 2 * ncols + 2)) : row_starts
    layout = y_layout(n_regions, n_sectors, ncols)
    length(rs) == layout.nrows ||
        throw(ParserError("$fname: expected $(layout.nrows) rows (2 x $n_regions regions x $n_sectors sectors), found $(length(rs))"))

    Y = zeros(Float64, Int(n_regions) * Int(n_sectors), ncols)
    return scan_table!(Y, raw_data, layout; delim = delim, fname = fname, row_starts = rs)
end

function parse(
        ::QFile,
        raw_data::Vector{UInt8};
        delim::Char = ',',
        n_regions::Integer = N_REGIONS,
        n_sectors::Integer = N_SECTORS,
        fname::String = "Q",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    )::Matrix{Float64}
    (n_regions < 0 || n_sectors < 0) && throw(ArgumentError("n_regions and n_sectors must be non-negative"))
    isempty(raw_data) && return zeros(0, 0)

    delim_byte = UInt8(delim)
    ncols_expected = 2 * Int(n_regions) * Int(n_sectors)
    ncols = count_first_row_columns(raw_data, delim_byte)
    ncols == ncols_expected ||
        throw(ParserError("$fname: expected $ncols_expected columns (2 x $n_regions regions x $n_sectors sectors), found $ncols"))

    rs = row_starts === nothing ? find_row_starts(raw_data, cld(length(raw_data), 2 * ncols + 2)) : row_starts
    layout = q_layout(length(rs), n_regions, n_sectors)
    Q = zeros(Float64, layout.nrows, Int(n_regions) * Int(n_sectors))
    return scan_table!(Q, raw_data, layout; delim = delim, fname = fname, row_starts = rs)
end

function parse(
        ::YQFile,
        raw_data::Vector{UInt8};
        delim::Char = ',',
        n_regions::Integer = N_REGIONS,
        n_fd::Integer = 6,
        fname::String = "YQ",
        row_starts::Union{Nothing, Vector{Int}} = nothing,
    )::Matrix{Float64}
    (n_regions < 0 || n_fd < 0) && throw(ArgumentError("n_regions and n_fd must be non-negative"))
    isempty(raw_data) && return zeros(0, 0)

    delim_byte = UInt8(delim)
    ncols_expected = Int(n_regions) * Int(n_fd)
    ncols = count_first_row_columns(raw_data, delim_byte)
    ncols == ncols_expected ||
        throw(ParserError("$fname: expected $ncols_expected columns ($n_regions regions x $n_fd final-demand categories), found $ncols"))

    rs = row_starts === nothing ? find_row_starts(raw_data, cld(length(raw_data), 2 * ncols + 2)) : row_starts
    layout = yq_layout(length(rs), n_regions, n_fd)
    YQ = zeros(Float64, layout.nrows, ncols_expected)
    return scan_table!(YQ, raw_data, layout; delim = delim, fname = fname, row_starts = rs)
end

function detect_gloria_dims(y_bytes::Vector{UInt8}, delim::Char = ','; y_row_starts::Union{Nothing, Vector{Int}} = nothing)
    delim_byte = UInt8(delim)
    len = length(y_bytes)
    if len == 0
        return 0, 0
    end
    ncols_y = count_first_row_columns(y_bytes, delim_byte)
    n_regions = max(1, ncols_y ÷ 6)

    nrows_y = y_row_starts === nothing ? length(find_row_starts(y_bytes)) : length(y_row_starts)
    n_sectors = max(1, nrows_y ÷ (2 * n_regions))

    return n_regions, n_sectors
end

"""
    validate_sut_dims(t_bytes, y_bytes, n_regions, n_sectors, t_file; t_row_starts=nothing, y_row_starts=nothing)

Cross-validate dimensions detected from the Y file against the T file: the Y
column count must be divisible by 6 final-demand categories per region, the Y
row count must split evenly over regions, and the T file must hold exactly
`2 * n_regions * n_sectors` rows and columns. Throws `ParserError` naming the
offending file (with expected/actual counts) otherwise.
"""
function validate_sut_dims(
        t_bytes::Vector{UInt8},
        y_bytes::Vector{UInt8},
        n_regions::Integer,
        n_sectors::Integer,
        t_file::String;
        t_row_starts::Union{Nothing, Vector{Int}} = nothing,
        y_row_starts::Union{Nothing, Vector{Int}} = nothing,
    )
    delim_byte = UInt8(',')
    y_ncols = count_first_row_columns(y_bytes, delim_byte)
    y_ncols % 6 == 0 ||
        throw(ParserError("Y file has $y_ncols columns, which is not divisible by 6 final-demand categories per region (detected $n_regions regions); the ÷6 FD-category assumption may be wrong"))
    y_nrows = y_row_starts === nothing ? length(find_row_starts(y_bytes)) : length(y_row_starts)
    y_nrows % (2 * n_regions) == 0 ||
        throw(ParserError("Y file has $y_nrows rows, which does not split evenly over $n_regions regions (detected $n_sectors sectors); the ÷6 FD-category assumption may be wrong"))

    expected = 2 * n_regions * n_sectors
    nrows_t = t_row_starts === nothing ? length(find_row_starts(t_bytes)) : length(t_row_starts)
    nrows_t == expected ||
        throw(ParserError("$t_file has $nrows_t rows, expected $expected (2 x $n_regions regions x $n_sectors sectors); the ÷6 FD-category assumption may be wrong"))
    ncols_t = count_first_row_columns(t_bytes, delim_byte)
    ncols_t == expected ||
        throw(ParserError("$t_file first row has $ncols_t columns, expected $expected (2 x $n_regions regions x $n_sectors sectors)"))
    return nothing
end

function _parse_sut(
        src::GloriaSource;
        row_labels::Union{Nothing, Vector{String}} = nothing,
        col_labels::Union{Nothing, Vector{String}} = nothing,
    )::Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}
    kind_label = src.mrio.kind === GLORIA_DIR ? "unzipped directory" : "ZIP archive"
    @info "Parsing GLORIA SUT from $kind_label: $(src.mrio.path)"
    y_bytes = entry_bytes(src, :Y)
    y_row_starts = find_row_starts(y_bytes)
    n_regions, n_sectors = detect_gloria_dims(y_bytes; y_row_starts = y_row_starts)
    if n_regions == 0 || n_sectors == 0
        t_empty = isempty(entry_bytes(src, :T))
        va_empty = isempty(entry_bytes(src, :VA))
        y_bytes = nothing
        (t_empty && va_empty) ||
            throw(ParserError("Y entry is empty but T/VA entries in $(src.mrio.path) are not; cannot detect dimensions"))
        return (Diagonal(Float64[]), zeros(0, 0), zeros(0, 0), zeros(0, 0))
    end

    va_bytes = entry_bytes(src, :VA)
    isempty(va_bytes) && throw(ParserError("Required GLORIA VA entry in $(src.mrio.path) is empty"))
    t_bytes = entry_bytes(src, :T)
    isempty(t_bytes) && throw(ParserError("Required GLORIA T entry in $(src.mrio.path) is empty"))

    t_name = _entry_suffix(:T, src.year, src.version)
    y_name = _entry_suffix(:Y, src.year, src.version)
    va_name = _entry_suffix(:VA, src.year, src.version)

    t_row_starts = find_row_starts(t_bytes, 2 * n_regions * n_sectors)
    validate_sut_dims(
        t_bytes, y_bytes, n_regions, n_sectors, t_name;
        t_row_starts = t_row_starts, y_row_starts = y_row_starts,
    )

    n_ind = n_regions * n_sectors
    t_row_labels = (row_labels !== nothing && length(row_labels) == n_ind) ? row_labels : nothing
    t_col_labels = (col_labels !== nothing && length(col_labels) == n_ind) ? col_labels : nothing

    S, U = parse(
        TFile(), t_bytes;
        n_regions = n_regions, n_sectors = n_sectors, fname = t_name,
        row_starts = t_row_starts, row_labels = t_row_labels, col_labels = t_col_labels,
    )
    t_bytes = nothing
    t_row_starts = nothing

    Y = parse(
        YFile(), y_bytes;
        n_regions = n_regions, n_sectors = n_sectors, fname = y_name,
        row_starts = y_row_starts,
    )
    y_bytes = nothing
    y_row_starts = nothing

    VA = parse(VAFile(), va_bytes; n_regions = n_regions, n_sectors = n_sectors, fname = va_name)
    va_bytes = nothing

    return (S, U, Y, VA)
end

"""
    parse_gloria_sut(path::String, year::Integer; version::Integer = 60)

Parse raw GLORIA Supply-Use Tables (`S`, `U`, `Y`, `VA`) for `year` and
`version` from `path` (a year folder, its parent folder, or a direct MRIO
`.zip` archive). `S` is returned as `Diagonal(g)` reflecting GLORIA's diagonal
supply structure; `U`, `Y`, and `VA` are dense `Matrix{Float64}`s.

When both an unzipped folder and a `.zip` archive exist, the unzipped folder
wins. Reading from `.zip` archives inflates entries serially; the fast routes
are unzipping once (memory-mapped folder reads) or using the JLD2 cache via
[`Gloria`](@ref) and [`save_gloria_cache`](@ref).
"""
function parse_gloria_sut(path::String, year::Integer; version::Integer = 60)::Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}
    src = GloriaSource(path; year = year, version = version, require_satellites = false, require_readme = false)
    return _parse_sut(src)
end

function collect_nonmissing_strings(df::DataFrame, col::Symbol)::Vector{String}
    return string.(coalesce.(df[!, col], ""))
end

"""Read a readme label column without shifting positions.

Blank cells become `""` (positions are preserved, unlike `skipmissing` which
shifts all subsequent labels); trailing blank cells are dropped. Mid-table
blanks are kept as `""` so `_require_nonblank_labels` can report them.
"""
function collect_readme_labels(df::DataFrame, col::Symbol, sheet::String)::Vector{String}
    labels = string.(coalesce.(df[!, col], ""))
    last = findlast(l -> !isempty(strip(l)), labels)
    return last === nothing ? String[] : labels[1:last]
end

"""Throw `ParserError` if any label is blank; `sheet` names the readme sheet."""
function _require_nonblank_labels(labels::Vector{String}, sheet::String, what::String)
    for (k, label) in enumerate(labels)
        isempty(strip(label)) &&
            throw(ParserError("$sheet sheet: blank $what label at position $k"))
    end
    return nothing
end


function _is_empty_region(
        g::AbstractVector{<:Real},
        U::Matrix{Float64},
        r_start::Int,
        r_end::Int,
    )::Bool
    @inbounds for k in r_start:r_end
        g[k] != 0.0 && return false
    end
    n = size(U, 1)
    @inbounds for j in r_start:r_end
        for i in 1:n
            U[i, j] != 0.0 && return false
        end
    end
    @inbounds for j in 1:n
        for i in r_start:r_end
            U[i, j] != 0.0 && return false
        end
    end
    return true
end

function _find_empty_regions(
        g::AbstractVector{<:Real},
        U::Matrix{Float64},
        n_regions::Int,
        n_sectors::Int,
    )::Vector{Int}
    empty_regions = Int[]
    for r in 1:n_regions
        r_start = (r - 1) * n_sectors + 1
        r_end = r * n_sectors
        if _is_empty_region(g, U, r_start, r_end)
            push!(empty_regions, r)
        end
    end
    return empty_regions
end

function _keep_indices(keep_country::Vector{Bool}, block_size::Int)::Vector{Int}
    n_kept = count(keep_country)
    indices = Vector{Int}(undef, n_kept * block_size)
    pos = 0
    @inbounds for (r, keep) in enumerate(keep_country)
        keep || continue
        base = (r - 1) * block_size
        for k in 1:block_size
            pos += 1
            indices[pos] = base + k
        end
    end
    return indices
end

function _build_sector_indices(regions_clean, sectors::Vector)::DataFrame
    n_regions_clean = length(regions_clean)
    n_sectors = length(sectors)
    country_codes = Vector{String}(undef, n_regions_clean * n_sectors)
    sector_names = Vector{String}(undef, n_regions_clean * n_sectors)

    idx = 1
    for r in regions_clean
        for s in sectors
            country_codes[idx] = string(r)
            sector_names[idx] = string(s)
            idx += 1
        end
    end

    return DataFrame(CountryCode = country_codes, Sector = sector_names)
end

function _build_category_indices(regions_clean, categories::Vector)::DataFrame
    n_regions_clean = length(regions_clean)
    n_categories = length(categories)
    country_codes = Vector{String}(undef, n_regions_clean * n_categories)
    category_names = Vector{String}(undef, n_regions_clean * n_categories)

    idx = 1
    for r in regions_clean
        for c in categories
            country_codes[idx] = string(r)
            category_names[idx] = string(c)
            idx += 1
        end
    end

    return DataFrame(CountryCode = country_codes, Category = category_names)
end

"""
    sut_to_iot!(g, Z, Y, VA, Q, YQ, regions, sectors, va_cats, fd_cats, sat_df)

Convert GLORIA Supply-Use tables with strictly diagonal supply (`g = diag(S)`)
and use matrix already stored in the `Z` buffer into labelled input-output
tables `(Z, Y, VA, F, F_Y)` ready for [`assemble_mrio!`](@ref).

1. Validates `g` (length matches `length(regions) * length(sectors)` and all
   entries are non-negative) and the dimensions of `Z`, `Y`, `VA`, `Q`, and `YQ`.
2. Drops empty countries: a region is empty when `g == 0` for all its
   industries and all its rows and columns in `Z` (`U`) are zero.
3. Zeroes the `Z`, `VA`, and `Q` columns of zero-supply industries in non-empty
   regions (`g_k == 0`) in place, emitting a single `@warn` with the count.
   Does not zero `YQ` columns.
"""
function sut_to_iot!(
        g::AbstractVector{<:Real},
        Z::Matrix{Float64},
        Y::Matrix{Float64},
        VA::Matrix{Float64},
        Q::Matrix{Float64},
        YQ::Matrix{Float64},
        regions::Vector,
        sectors::Vector,
        va_cats::Vector,
        fd_cats::Vector,
        sat_df::DataFrame,
    )
    n_regions = length(regions)
    n_sectors = length(sectors)
    n_ind = n_regions * n_sectors
    n_fd = length(fd_cats)
    n_va = length(va_cats)

    length(g) == n_ind || throw(
        DimensionMismatch(
            "supply vector g has length $(length(g)), expected $n_ind ($n_regions regions x $n_sectors sectors)"
        )
    )
    size(Z) == (n_ind, n_ind) || throw(
        DimensionMismatch("U/Z has size $(size(Z)), expected ($n_ind, $n_ind)")
    )
    size(Y) == (n_ind, n_regions * n_fd) || throw(
        DimensionMismatch("Y has size $(size(Y)), expected ($n_ind, $(n_regions * n_fd))")
    )
    size(VA) == (n_regions * n_va, n_ind) || throw(
        DimensionMismatch("VA has size $(size(VA)), expected ($(n_regions * n_va), $n_ind)")
    )
    size(Q) == (nrow(sat_df), n_ind) || throw(
        DimensionMismatch("Q has size $(size(Q)), expected ($(nrow(sat_df)), $n_ind)")
    )
    size(YQ) == (nrow(sat_df), n_regions * n_fd) || throw(
        DimensionMismatch("YQ has size $(size(YQ)), expected ($(nrow(sat_df)), $(n_regions * n_fd))")
    )

    n_negative = count(<(0), g)
    n_negative == 0 || throw(
        ArgumentError(
            "supply vector g contains $n_negative negative entries; supply totals must be non-negative"
        )
    )

    empty_regions = _find_empty_regions(g, Z, n_regions, n_sectors)
    if isempty(empty_regions)
        Z_clean = Z
        Y_clean = Y
        VA_clean = VA
        Q_clean = Q
        YQ_clean = YQ
        g_clean = g
        regions_clean = regions
    else
        keep_country = fill(true, n_regions)
        keep_country[empty_regions] .= false
        keep_ind = _keep_indices(keep_country, n_sectors)
        keep_fd = _keep_indices(keep_country, n_fd)
        keep_va = _keep_indices(keep_country, n_va)

        Z_clean = Z[keep_ind, keep_ind]
        Y_clean = Y[keep_ind, keep_fd]
        VA_clean = VA[keep_va, keep_ind]
        Q_clean = Q[:, keep_ind]
        YQ_clean = YQ[:, keep_fd]
        g_clean = g[keep_ind]
        regions_clean = regions[keep_country]
    end

    n_zero_supply = 0
    n_clean = length(g_clean)
    @inbounds for k in 1:n_clean
        if g_clean[k] == 0.0
            n_zero_supply += 1
            for i in 1:size(Z_clean, 1)
                Z_clean[i, k] = 0.0
            end
            for i in 1:size(VA_clean, 1)
                VA_clean[i, k] = 0.0
            end
            for i in 1:size(Q_clean, 1)
                Q_clean[i, k] = 0.0
            end
        end
    end
    if n_zero_supply > 0
        @warn "GLORIA SUT->IOT: $n_zero_supply of $n_clean industries in non-empty regions have zero supply; zeroing their Z, VA, and F columns" n_zero_supply = n_zero_supply n_industries = n_clean
    end

    t_row_indices = _build_sector_indices(regions_clean, sectors)
    fd_col_indices = _build_category_indices(regions_clean, fd_cats)
    va_row_indices = _build_category_indices(regions_clean, va_cats)

    Z_entry = MatrixEntry(Z_clean, t_row_indices, t_row_indices)
    Y_entry = MatrixEntry(Y_clean, fd_col_indices, t_row_indices)
    VA_entry = MatrixEntry(VA_clean, t_row_indices, va_row_indices)
    F_entry = MatrixEntry(Q_clean, t_row_indices, sat_df)
    F_Y_entry = MatrixEntry(YQ_clean, fd_col_indices, sat_df)

    return (Z = Z_entry, Y = Y_entry, VA = VA_entry, F = F_entry, F_Y = F_Y_entry)
end

function sut_to_iot!(
        S::Diagonal{<:Real},
        Z::Matrix{Float64},
        Y::Matrix{Float64},
        VA::Matrix{Float64},
        Q::Matrix{Float64},
        YQ::Matrix{Float64},
        regions::Vector,
        sectors::Vector,
        va_cats::Vector,
        fd_cats::Vector,
        sat_df::DataFrame,
    )
    return sut_to_iot!(S.diag, Z, Y, VA, Q, YQ, regions, sectors, va_cats, fd_cats, sat_df)
end


"""
    parse_gloria(path::String, year::Integer; version::Integer = 60, readme = nothing, country_names::String = "gloria")

Internal GLORIA loader backing [`Gloria`](@ref). Resolves `path` once via
[`GloriaSource`](@ref), parses the SUT tables and satellite accounts through
[`entry_bytes`](@ref), reads metadata from [`readme_path`](@ref), and builds
the complete [`MRIO`](@ref) database.

- `version`: GLORIA release number (e.g. `60`), matched against file names.
- `readme`: optional path overriding readme discovery.
- `country_names`: `"gloria"` uses the readme `Region_acronyms` column,
  anything else uses `Region_names`.
"""
function parse_gloria(
        path::String,
        year::Integer;
        version::Integer = 60,
        readme::Union{Nothing, AbstractString} = nothing,
        country_names::String = "gloria",
    )
    src = GloriaSource(path; year = year, version = version, readme = readme)

    gloria_meta_path = readme_path(src)

    # Regions (blank cells stay positional so labels cannot shift silently)
    df_regions = DataFrame(XLSX.readtable(gloria_meta_path, "Regions"))
    country_col = Symbol(country_names == "gloria" ? "Region_acronyms" : "Region_names")
    regions = collect_readme_labels(df_regions, country_col, "Regions")
    _require_nonblank_labels(regions, "Regions", "region")

    # Sectors
    df_sectors = DataFrame(XLSX.readtable(gloria_meta_path, "Sectors"))
    sectors = collect_readme_labels(df_sectors, :Sector_names, "Sectors")
    _require_nonblank_labels(sectors, "Sectors", "sector")

    # Value added and final demand
    df_va_fd = DataFrame(XLSX.readtable(gloria_meta_path, "Value added and final demand"))
    va_cats = collect_readme_labels(df_va_fd, :Value_added_names, "Value added and final demand")
    fd_cats = collect_readme_labels(df_va_fd, :Final_demand_names, "Value added and final demand")
    _require_nonblank_labels(va_cats, "Value added and final demand", "value-added")
    _require_nonblank_labels(fd_cats, "Value added and final demand", "final-demand")

    sut_labels = ["$(r):$(s)" for r in regions for s in sectors]
    (S, U, Y, VA) = _parse_sut(src; row_labels = sut_labels, col_labels = sut_labels)

    n_regions = length(regions)
    n_sectors = length(sectors)

    n_regions * n_sectors == size(S, 1) ||
        throw(ParserError("Regions/Sectors sheets imply $(n_regions) x $n_sectors = $(n_regions * n_sectors) industries but S has $(size(S, 1)) rows"))
    size(Y, 2) == n_regions * length(fd_cats) ||
        throw(ParserError("Value added and final demand sheet lists $(length(fd_cats)) final-demand categories for $n_regions regions = $(n_regions * length(fd_cats)) columns but Y has $(size(Y, 2)) columns"))
    size(VA, 1) == n_regions * length(va_cats) ||
        throw(ParserError("Value added and final demand sheet lists $(length(va_cats)) value-added categories for $n_regions regions = $(n_regions * length(va_cats)) rows but VA has $(size(VA, 1)) rows"))

    # Satellites
    df_sat = DataFrame(XLSX.readtable(gloria_meta_path, "Satellites"))
    stressors = collect_nonmissing_strings(df_sat, :Sat_indicator)
    sources = collect_nonmissing_strings(df_sat, :Sat_head_indicator)
    units = collect_nonmissing_strings(df_sat, :Sat_unit)
    sat_df = DataFrame(Stressor = stressors, Source = sources, Unit = units)

    q_bytes = entry_bytes(src, :Q)
    q_name = _entry_suffix(:Q, src.year, src.version)
    Q_SUT = parse(QFile(), q_bytes; n_regions = n_regions, n_sectors = n_sectors, fname = q_name)
    q_bytes = nothing
    size(Q_SUT, 1) == nrow(sat_df) ||
        throw(ParserError("Satellites sheet lists $(nrow(sat_df)) indicators but the satellite table has $(size(Q_SUT, 1)) rows"))

    yq_bytes = entry_bytes(src, :YQ)
    yq_name = _entry_suffix(:YQ, src.year, src.version)
    YQ_SUT = parse(YQFile(), yq_bytes; n_regions = n_regions, n_fd = length(fd_cats), fname = yq_name)
    yq_bytes = nothing
    size(YQ_SUT, 1) == nrow(sat_df) ||
        throw(ParserError("Satellites sheet lists $(nrow(sat_df)) indicators but the final-demand satellite table ($yq_name) has $(size(YQ_SUT, 1)) rows"))

    @info "Constructing MRIO"
    g = S.diag
    S = nothing
    large = size(U, 1) > 1000
    iot = sut_to_iot!(g, U, Y, VA, Q_SUT, YQ_SUT, regions, sectors, va_cats, fd_cats, sat_df)
    g = nothing
    U = nothing
    Y = nothing
    VA = nothing
    Q_SUT = nothing
    YQ_SUT = nothing
    large && GC.gc()
    return assemble_mrio!(; Z = iot.Z, Y = iot.Y, VA = iot.VA, F = iot.F, F_Y = iot.F_Y)
end

end # Module End
