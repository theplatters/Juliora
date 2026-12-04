"""
	SeriesEntry

A structure for storing a vector of numerical data with labeled indices,
optimized for economic time series or cross-sectional data.

# Fields
- `data::Vector{Float64}`: The numerical vector data
- `col_indices::DataFrame`: DataFrame containing labels and metadata for each element

# Examples
```jldoctest
julia> using DataFrames

julia> data = [100.0, 200.0, 150.0];

julia> indices = DataFrame(Country=["USA", "CHN", "DEU"], Sector=["Total", "Total", "Total"]);

julia> series = SeriesEntry(data, indices);

julia> series.data
3-element Vector{Float64}:
 100.0
 200.0
 150.0

julia> series.col_indices.Country
3-element Vector{String}:
 "USA"
 "CHN"
 "DEU"
```
"""
struct SeriesEntry{T}
    data::T
    col_indices::DataFrame
    col_lookup::Dict{NamedTuple, Int}
end

function SeriesEntry(data::T, col_indices::DataFrame) where {T}
    if length(data) != nrow(col_indices)
        throw(DimensionMismatch("data length $(length(data)) must match index DataFrame rows $(nrow(col_indices))"))
    end
    col_lookup = _build_lookup(col_indices, "column")
    return SeriesEntry{T}(data, col_indices, col_lookup)
end

function SeriesEntry(data, col_indices)
    return SeriesEntry(data, safe_dataframe(col_indices))
end

Base.length(m::SeriesEntry) = length(m.data)


function Base.getindex(m::SeriesEntry, col_key::NamedTuple)
    col_idx = get(m.col_lookup, col_key, nothing)

    if !isnothing(col_idx)
        return m.data[col_idx]
    end

    # No exact match: fall back to a partial-key scan mirroring the
    # MatrixEntry `m[:, key]` semantics (single match -> scalar value,
    # multiple matches -> SeriesEntry subset, none -> BoundsError).
    matched = Int64[]
    for (full_key, idx) in m.col_lookup
        if _partial_key_match(full_key, col_key)
            push!(matched, idx)
        end
    end

    isempty(matched) && throw(BoundsError(m, col_key))

    sort!(matched)
    if length(matched) == 1
        return m.data[matched[1]]
    else
        return SeriesEntry(m.data[matched], m.col_indices[matched, :])
    end
end

function Base.getindex(m::SeriesEntry, mask::AbstractVector{Bool})
    return SeriesEntry(m.data[mask], m.col_indices[mask, :])
end

function Base.getindex(m::SeriesEntry, idxs::AbstractVector{<:Integer})
    return SeriesEntry(m.data[idxs], m.col_indices[idxs, :])
end


struct GroupedSeriesEntry
    original::SeriesEntry
    grouped::GroupedDataFrame
    cols
end

function groupby(s::SeriesEntry, cols)
    norm_cols = _r_symbols(cols)
    grouped = DataFrames.groupby(s.col_indices, norm_cols)
    return GroupedSeriesEntry(s, grouped, norm_cols)
end

function aggregate(gs::GroupedSeriesEntry, func::Function = sum)
    ind = groupindices(gs.grouped)
    groups = unique(ind)
    new_data = [func(gs.original.data[ind .== g]) for g in groups]
    new_col_indices = unique(select(gs.original.col_indices, groupcols(gs.grouped)))
    return SeriesEntry(new_data, new_col_indices)
end
