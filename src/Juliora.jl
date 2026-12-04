module Juliora

import TidierData
using LinearAlgebra
using DataFrames
using CSV
using Statistics
using Tables
using PrecompileTools


export Eora, Gloria, MRIO, assemble_mrio, parse_gloria_sut, save_gloria_cache, load_gloria_cache, EnvironmentalExtension, groupby, aggregate, filter_rows, filter_cols, filter_sectors, drop, drop!
export MatrixEntry, SeriesEntry
export solve_leontief, sum_rows, sum_cols
export to_long_dataframe, from_long_dataframe, groupby_matrix, sum_by_country, sum_by_sector, add_calculated_column, pivot_matrix_to_wide, matrix_summary, country_summary, environmental_impact, induced_production
export countries, country, sectors, sector, stressors, stressor
export @filter_rows, @filter_cols, @mutate_rows, @mutate_cols, @select_rows, @select_cols, @rename_rows, @rename_cols, @slice_rows, @slice_cols
export update_row_indices, update_col_indices
export CommunityResult, mrio_graph, graph_summary, to_simple_graph, communities, community_table, community_summary, pagerank_scores, node_similarity, similarity_graph, compare_networks, compare_partitions


function safe_dataframe(df)
    if df isa DataFrame
        return df
    end
    colnames = propertynames(df)
    cols = Any[]
    for colname in colnames
        col = getproperty(df, colname)
        if col isa AbstractArray
            push!(cols, collect(col))
        else
            push!(cols, [col])
        end
    end
    return DataFrame(cols, collect(colnames))
end

export safe_dataframe

"""
    _r_symbols(x)

Internal helper converting `String`/`AbstractVector{<:AbstractString}` (or
`Symbol`/`AbstractVector{Symbol}`) arguments from R into Julia `Symbol` or
`Vector{Symbol}` values on the Julia side, avoiding per-element `Symbol`
round trips across `JuliaConnectoR`.
"""
_r_symbols(s::Symbol) = s
_r_symbols(s::AbstractString) = Symbol(s)
_r_symbols(v::AbstractVector) = Symbol[Symbol(x) for x in v]

"""
    _partial_key_match(full_key::NamedTuple, partial_key::NamedTuple)

Internal helper: true when every field of `partial_key` exists in `full_key`
with an `isequal` value. `isequal` semantics make `missing` and `NaN`
metadata values match themselves instead of throwing or silently missing.
"""
function _partial_key_match(full_key::NamedTuple, partial_key::NamedTuple)
    return all(k -> haskey(full_key, k) && isequal(full_key[k], partial_key[k]), keys(partial_key))
end

"""
    _build_lookup(indices::DataFrame, what::String)

Internal helper: build a `Dict{NamedTuple,Int}` row-label lookup for an
index frame. When two rows share the same full label, the later row shadows
the earlier one in the lookup (last wins); a single `@warn` naming an
example duplicate key is emitted since the first duplicate becomes
unreachable through label indexing.
"""
function _build_lookup(indices::DataFrame, what::String)
    lookup = Dict{NamedTuple, Int}()
    n_duplicates = 0
    example = nothing
    for (i, row) in enumerate(eachrow(indices))
        key = NamedTuple(row)
        if haskey(lookup, key)
            n_duplicates += 1
            if isnothing(example)
                example = (key = key, first_seen_at_row = lookup[key], duplicate_at_row = i)
            end
        end
        # Last wins (matches the previous Dict-comprehension behavior).
        lookup[key] = i
    end
    if n_duplicates > 0
        @warn "duplicate $what labels collapse in lookups (later rows shadow earlier ones)" n_duplicates example
    end
    return lookup
end

include("selection.jl")
include("seriesentry.jl")
include("matrixentry.jl")
include("LeontiefFactorization.jl")
include("environmental_extension.jl")
include("mrio.jl")
include("assembly.jl")
include("graph_interface.jl")
include("parsers/parsers.jl")
using .Parser: parse_gloria_sut
using .Parser: save_gloria_cache, load_gloria_cache
include("aggregation.jl")
include("analysis.jl")
include("tidier_integrations.jl")

# R helper functions
function make_named_tuple(keys::Union{String, Vector{String}}, values::Union{Vector, Any})
    keys_vec = keys isa Vector ? Symbol.(keys) : [Symbol(keys)]
    values_vec = values isa Vector ? values : [values]
    if length(keys_vec) != length(values_vec)
        throw(ArgumentError("make_named_tuple: got $(length(keys_vec)) keys but $(length(values_vec)) values; keys and values must have the same length"))
    end
    return NamedTuple(keys_vec .=> values_vec)
end

function make_named_tuple_vector(keys_list::Vector, values_list::Vector)
    if length(keys_list) != length(values_list)
        throw(ArgumentError("make_named_tuple_vector: got $(length(keys_list)) key entries but $(length(values_list)) value entries; both lists must have the same length"))
    end
    return [make_named_tuple(keys_list[i], values_list[i]) for i in 1:length(keys_list)]
end

export make_named_tuple, make_named_tuple_vector

@setup_workload begin
    tmpdir = mktempdir()
    try
        year = 2020
        version = 60
        sut_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
        sat_dir = joinpath(tmpdir, "GLORIA_Satellite_0$(version)_$(year)")
        mkpath(sut_dir)
        mkpath(sat_dir)

        t_mat = zeros(Float64, 8, 8)
        t_mat[1, 3] = 10.0
        t_mat[2, 4] = 10.0
        t_mat[5, 7] = 10.0
        t_mat[6, 8] = 10.0
        for r in (3, 4, 7, 8), c in (1, 2, 5, 6)
            t_mat[r, c] = 1.0
        end
        t_csv = join([join(t_mat[i, :], ",") for i in 1:8], "\n") * "\n"
        y_csv = join([join(fill(0.5, 12), ",") for _ in 1:8], "\n") * "\n"
        va_row = "1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0"
        va_csv = va_row * "\n" * va_row * "\n"
        q_csv = "0.2,0.2,0.0,0.0,0.2,0.2,0.0,0.0\n"
        yq_csv = join(fill(0.1, 12), ",") * "\n"

        write(joinpath(sut_dir, "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"), t_csv)
        write(joinpath(sut_dir, "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"), y_csv)
        write(joinpath(sut_dir, "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"), va_csv)
        write(joinpath(sat_dir, "20250101_120secMother_AllCountries_002_TQ-Results_$(year)_0$(version)_Markup001(full).csv"), q_csv)
        write(joinpath(sat_dir, "20250101_120secMother_AllCountries_002_YQ-Results_$(year)_0$(version)_Markup001(full).csv"), yq_csv)

        readme_file = joinpath(tmpdir, "GLORIA_ReadMe_0$(version).xlsx")
        Parser.XLSX.writetable(
            readme_file, [
                "Regions" => DataFrame(Region_acronyms = ["R1", "R2"], Region_names = ["Region 1", "Region 2"]),
                "Sectors" => DataFrame(Sector_names = ["S1", "S2"]),
                "Value added and final demand" => DataFrame(
                    Value_added_names = Union{String, Missing}["VA1", missing, missing, missing, missing, missing],
                    Final_demand_names = ["FD1", "FD2", "FD3", "FD4", "FD5", "FD6"],
                ),
                "Satellites" => DataFrame(Sat_indicator = ["CO2"], Sat_head_indicator = ["Air"], Sat_unit = ["kg"]),
            ]; overwrite = true,
        )
        cache_path = joinpath(tmpdir, "precompile_cache.jld2")

        @compile_workload begin
            Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                parse_gloria_sut(tmpdir, year; version = version)
                mrio = Gloria(tmpdir, version, year)
                assembled = MRIO(; Z = mrio.Z, Y = mrio.Y, VA = mrio.VA)
                grouped_sym = groupby(mrio.Z, :CountryCode; dims = 1)
                aggregate(grouped_sym, sum)
                grouped_vec = groupby(mrio.Z, [:CountryCode]; dims = 1)
                aggregate(grouped_vec, "sum")
                aggregate(mrio, [:CountryCode]; dims = 1)
                aggregate(mrio, [:CountryCode]; dims = 2)
                solve_leontief(assembled.L, ones(size(assembled.A.data, 1)))
                countries(mrio)
                sectors(mrio)
                stressors(mrio)
                safe_dataframe(mrio.Z.row_indices)
                make_named_tuple("CountryCode", "R1")
                make_named_tuple(["CountryCode", "Sector"], ["R1", "S1"])
                save_gloria_cache(cache_path, mrio)
                load_gloria_cache(cache_path)
            end
        end
    finally
        rm(tmpdir; recursive = true, force = true)
    end
end

end # module Juliora
