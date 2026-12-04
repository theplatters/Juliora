"""
  MRIO	

Complete global multi-region input-output (MRIO) database structure.

# Fields
- `A::MatrixEntry`: Technical coefficients matrix (intermediate inputs per unit output)
- `T::MatrixEntry`: Intermediate transaction matrix (monetary flows between sectors)
- `VA::MatrixEntry`: Value added matrix (primary inputs by sector)
- `FD::MatrixEntry`: Final demand matrix (consumption, investment, government, exports)
- `L::Union{LeontiefFactorization,Nothing}`: Lazy Leontief factorization (`lu!(I - A)` computed on first use), `nothing` for non-square systems
- `X::SeriesEntry`: Total output vector by sector
- `env::Union{EnvironmentalExtension,Nothing}`: Environmental impact data, `nothing` when constructed without environmental data


# Matrix Dimensions
All matrices share consistent country-sector dimensions, typically:
- Rows/Columns: Countries × Sectors (e.g., 189 countries × 26 sectors)
- Environmental: Stressors × (Countries × Sectors)

# Keyword Constructor
`MRIO(; Z, Y, VA, X = nothing)` builds a database from transaction (`Z`), final
demand (`Y`), value added (`VA`), and optional total output (`X`) via
[`assemble_mrio`](@ref). It validates that `size(Y.data, 1) == size(Z.data, 1)`
and `size(VA.data, 2) == size(Z.data, 2)` (throwing `DimensionMismatch`
otherwise). Square systems derive `x = rowsum(Z) + rowsum(Y)` when `X` is
omitted and attach a lazy `LeontiefFactorization`; non-square systems require
an explicit column total output `X` (throwing `ArgumentError` otherwise) and
set `L = nothing`. Sectors with zero total output get coefficient `0.0` in `A`
with a single `@warn`. The keyword constructor never fabricates environmental
data: `env` is always `nothing`, and `environmental_impact`/`induced_production`
throw a clear `ArgumentError` when the data they need is absent.
"""
struct MRIO
    A::MatrixEntry
    T::MatrixEntry
    VA::MatrixEntry
    FD::MatrixEntry
    L::Union{LeontiefFactorization, Nothing}
    X::SeriesEntry
    env::Union{EnvironmentalExtension, Nothing}
end

"""
	Eora(path::String)

Load and construct complete Eora MRIO database from file directory.

# Arguments
- `path::String`: Directory path containing Eora database files

# Required Files
- `T.txt`: Intermediate transactions matrix
- `VA.txt`: Value added matrix
- `FD.txt`: Final demand matrix
- `labels_T.txt`: Sector labels for T matrix (Country, Industry, Sector)
- `labels_VA.txt`: Value added category labels
- `labels_FD.txt`: Final demand category labels
- Environmental files (`Q.txt`, `QY.txt`, `labels_Q.txt`) for environmental extension

# File Layout Requirement
`VA.txt` columns and `Q.txt` columns must align one-to-one with the rows of
`T.txt` (one column per `T` row, including the `ROW` aggregate region, which
is filtered out during loading). `QY.txt` columns must align one-to-one with
the rows of `labels_FD.txt` (including `ROW`), and `QY.txt` rows must equal
`Q.txt` rows. A `DimensionMismatch` is thrown otherwise.

# Returns
- `MRIO`: Complete MRIO database with all matrices and environmental data

# Calculations Performed
- Technical coefficients: A = T ./ x (where x is total output)
- Total output: x = rowSums(T) + rowSums(FD)  
- Leontief inverse: L = inv(I - A)
- Environmental intensities: F ./ x

# Examples
```julia
# Load Eora database for 2017
eora = Eora("data/2017/")

# Access different components
trade_matrix = eora.T
tech_coefficients = eora.A
multipliers = eora.L
co2_impacts = eora.env.F

# Perform analysis
usa_exports = sum_by_country(eora.T; dimension=:rows)
manufacturing_linkages = filter_rows(eora.A, row -> row.Sector == "Manufacturing")
```
"""
function _read_eora_labels(path::String, cols::Vector{Int}, colnames::Vector{Symbol})
    csv_file = CSV.File(path; delim = '\t', header = false, select = cols, stringtype = String)
    df = DataFrame(csv_file)
    rename!(df, colnames)
    return df
end

function Eora(path::String)
    isdir(path) || throw(ArgumentError("Eora database directory does not exist: $path"))
    required_files = ["T.txt", "labels_T.txt", "VA.txt", "labels_VA.txt", "FD.txt", "labels_FD.txt", "Q.txt", "QY.txt", "labels_Q.txt"]
    missing_files = filter(f -> !isfile(joinpath(path, f)), required_files)
    isempty(missing_files) || throw(ArgumentError("Eora database directory $path is missing required files: $(join(missing_files, ", "))"))
    # Parallel file reading using Threads.@spawn
    t_task = Threads.@spawn CSV.read(joinpath(path, "T.txt"), Tables.matrix, header = false)
    t_indices_task = Threads.@spawn _read_eora_labels(
        joinpath(path, "labels_T.txt"), [2, 3, 4], [:CountryCode, :Industry, :Sector]
    )

    v_task = Threads.@spawn CSV.read(joinpath(path, "VA.txt"), Tables.matrix, header = false)
    v_colnames_task = Threads.@spawn _read_eora_labels(
        joinpath(path, "labels_VA.txt"), [2], [:PrimaryInput]
    )

    y_task = Threads.@spawn CSV.read(joinpath(path, "FD.txt"), Tables.matrix, header = false)
    y_indices_task = Threads.@spawn _read_eora_labels(
        joinpath(path, "labels_FD.txt"), [2, 3, 4], [:CountryCode, :Industry, :Category]
    )

    q_task = Threads.@spawn CSV.read(joinpath(path, "Q.txt"), Tables.matrix, header = false)
    qy_task = Threads.@spawn CSV.read(joinpath(path, "QY.txt"), Tables.matrix, header = false)
    q_indices_task = Threads.@spawn _read_eora_labels(
        joinpath(path, "labels_Q.txt"), [1, 2], [:Stressor, :Source]
    )

    t_indices = fetch(t_indices_task)
    t_matrix = fetch(t_task)
    y_indices = fetch(y_indices_task)
    y_matrix = fetch(y_task)
    v_matrix = fetch(v_task)
    v_colnames = fetch(v_colnames_task)
    q_matrix = fetch(q_task)
    qy_matrix = fetch(qy_task)
    q_indices = fetch(q_indices_task)

    row_mask = t_indices.CountryCode .!= "ROW"
    size(v_matrix, 2) == size(t_matrix, 1) || throw(
        DimensionMismatch(
            "VA.txt has $(size(v_matrix, 2)) columns but T has $(size(t_matrix, 1)) rows; " *
                "VA.txt columns must align one-to-one with T rows (one column per T row, " *
                "including the ROW aggregate region, which is filtered out during loading)"
        )
    )
    size(q_matrix, 2) == length(row_mask) || throw(
        DimensionMismatch(
            "Q.txt has $(size(q_matrix, 2)) columns but T has $(length(row_mask)) rows; " *
                "Q.txt columns must align one-to-one with T rows (one column per T row, " *
                "including the ROW aggregate region, which is filtered out during loading)"
        )
    )

    t_indices_clean = t_indices[row_mask, :]
    y_mask = y_indices.CountryCode .!= "ROW"
    size(qy_matrix, 2) == length(y_mask) || throw(
        DimensionMismatch(
            "QY.txt has $(size(qy_matrix, 2)) columns but labels_FD.txt has $(length(y_mask)) rows; " *
                "QY.txt columns must align one-to-one with labels_FD.txt rows (one column per FD label row, " *
                "including the ROW aggregate region, which is filtered out during loading)"
        )
    )
    size(qy_matrix, 1) == size(q_matrix, 1) || throw(
        DimensionMismatch(
            "QY.txt has $(size(qy_matrix, 1)) rows but Q.txt has $(size(q_matrix, 1)) rows; " *
                "QY.txt must have one row per stressor in Q.txt"
        )
    )
    y_indices_clean = y_indices[y_mask, :]

    z = MatrixEntry(t_matrix[row_mask, row_mask], t_indices_clean, t_indices_clean)
    y = MatrixEntry(y_matrix[row_mask, y_mask], y_indices_clean, t_indices_clean)
    va = MatrixEntry(v_matrix[:, row_mask], t_indices_clean, v_colnames)
    f = MatrixEntry(q_matrix[:, row_mask], t_indices_clean, q_indices)
    f_y = MatrixEntry(qy_matrix[:, y_mask], y_indices_clean, q_indices)

    return assemble_mrio!(; Z = z, Y = y, VA = va, F = f, F_Y = f_y)
end

"""
    Gloria(path::String, version::Integer, year::Integer; readme = nothing, country_names::String = "gloria")

Load a complete GLORIA MRIO from a `.jld2`/`.jdl2` cache, an unzipped folder
(year folder or parent folder), or a direct MRIO `.zip` archive. For cache
files, `version` and `year` are ignored because the cache contains the complete
serialized MRIO.

When both an unzipped folder and a `.zip` archive exist, the unzipped folder
wins. Reading from `.zip` archives inflates entries serially; the fast routes
are unzipping once (memory-mapped folder reads) or using the JLD2 cache via
[`save_gloria_cache`](@ref).
"""
function Gloria(
        path::String,
        version::Integer,
        year::Integer;
        readme::Union{Nothing, AbstractString} = nothing,
        country_names::String = "gloria",
    )
    if Parser.is_gloria_cache_path(path)
        return Parser.load_gloria_cache(path)
    end
    return Parser.parse_gloria(path, year; version = version, readme = readme, country_names = country_names)
end

"""
    Gloria(path::String)

Load a complete GLORIA MRIO from a `.jld2` or `.jdl2` cache file. Source
directories and ZIP files require the three-argument constructor.
"""
function Gloria(path::String)
    Parser.is_gloria_cache_path(path) ||
        throw(ArgumentError("Gloria(path) accepts cache files only (.jld2 or .jdl2); provide version and year for GLORIA source data"))
    return Parser.load_gloria_cache(path)
end


"""
    MRIO(; Z::MatrixEntry, Y::MatrixEntry, VA::MatrixEntry, X = nothing)

Build an `MRIO` from transaction (`Z`), final demand (`Y`), value added (`VA`),
and optional total output (`X`) via [`assemble_mrio`](@ref).

Requires `size(Y.data, 1) == size(Z.data, 1)` and
`size(VA.data, 2) == size(Z.data, 2)` (`DimensionMismatch` otherwise). Square
systems derive `x = rowsum(Z) + rowsum(Y)` when `X === nothing` and attach a
lazy `LeontiefFactorization`. Non-square systems require an explicit column
total output `X` (`ArgumentError` otherwise) and set `L = nothing`. Sectors
with zero total output receive coefficient `0.0` in `A` with a single `@warn`.
The environmental extension is always `nothing`; use [`assemble_mrio`](@ref)
with `F`, `environmental_impact` with an explicit `EnvironmentalExtension`, or
build via `Eora`/`Gloria` for environmental analysis.
"""
function MRIO(;
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        X::Union{SeriesEntry, AbstractVector{<:Real}, Nothing} = nothing,
    )
    return assemble_mrio(; Z = Z, Y = Y, VA = VA, X = X)
end

function Base.getproperty(eora::MRIO, sym::Symbol)
    if sym === :Z
        return getfield(eora, :T)
    elseif sym === :Y
        return getfield(eora, :FD)
    else
        return getfield(eora, sym)
    end
end

# Convenience query functions

"""
    countries(df::DataFrame)
    countries(m::AbstractMatrixEntry)
    countries(s::SeriesEntry)
    countries(env::EnvironmentalExtension)
    countries(mrio::MRIO)

Return a vector of unique country codes/names available in the data or database.
"""
function countries(df::DataFrame)
    if "CountryCode" in names(df)
        return unique(df.CountryCode)
    elseif "Country" in names(df)
        return unique(df.Country)
    else
        return String[]
    end
end

function countries(m::AbstractMatrixEntry)
    c_rows = countries(m.row_indices)
    c_cols = countries(m.col_indices)
    return unique(vcat(c_rows, c_cols))
end

countries(s::SeriesEntry) = countries(s.col_indices)
countries(env::EnvironmentalExtension) = countries(env.F)
countries(mrio::MRIO) = countries(mrio.Z)

const country = countries

"""
    sectors(df::DataFrame)
    sectors(m::AbstractMatrixEntry)
    sectors(s::SeriesEntry)
    sectors(env::EnvironmentalExtension)
    sectors(mrio::MRIO)

Return sector names as an ordered `Vector{String}`.

Sector metadata from both Eora and Gloria is exposed through the canonical
`Sector` column. Duplicate names (for example, the same sector repeated for
several countries) are returned once, in order of first appearance. Missing
metadata values are ignored. For compatibility with generic data frames that
only contain an `Industry` column, that column is used as a fallback.

# Examples
```julia
sector_names = sectors(mrio)
```
"""
function _unique_strings(values)::Vector{String}
    result = String[]
    seen = Set{String}()
    for value in skipmissing(values)
        string_value = string(value)
        if string_value ∉ seen
            push!(seen, string_value)
            push!(result, string_value)
        end
    end
    return result
end

function sectors(df::DataFrame)
    if "Sector" in names(df)
        return _unique_strings(df.Sector)
    elseif "Industry" in names(df)
        return _unique_strings(df.Industry)
    else
        return String[]
    end
end

function sectors(m::AbstractMatrixEntry)
    s_rows = sectors(m.row_indices)
    s_cols = sectors(m.col_indices)
    return unique(vcat(s_rows, s_cols))
end

sectors(s::SeriesEntry) = sectors(s.col_indices)
sectors(env::EnvironmentalExtension) = sectors(env.F)
sectors(mrio::MRIO) = sectors(mrio.Z)

const sector = sectors

"""
    stressors(df::DataFrame)
    stressors(m::AbstractMatrixEntry)
    stressors(s::SeriesEntry)
    stressors(env::EnvironmentalExtension)
    stressors(mrio::MRIO)

Return a vector of unique stressor names available in the database.
"""
function stressors(df::DataFrame)
    if "Stressor" in names(df)
        return unique(df.Stressor)
    else
        return String[]
    end
end

function stressors(m::AbstractMatrixEntry)
    s_rows = stressors(m.row_indices)
    s_cols = stressors(m.col_indices)
    return unique(vcat(s_rows, s_cols))
end

stressors(s::SeriesEntry) = stressors(s.col_indices)
stressors(env::EnvironmentalExtension) = stressors(env.F.row_indices)
stressors(mrio::MRIO) = mrio.env === nothing ? String[] : stressors(mrio.env)

const stressor = stressors

function _require_square_mrio(mrio::MRIO)
    nrows, ncols = size(mrio.T.data)
    nrows == ncols || throw(
        ArgumentError("filter_sectors requires a square MRIO, got $(nrows)×$(ncols)")
    )
    return nrows
end

"""
    filter_sectors(mrio::MRIO, mask::AbstractVector{Bool}) -> MRIO
    filter_sectors(predicate, mrio::MRIO) -> MRIO

Filter an [`MRIO`](@ref) to a closed sub-economy defined by a sector mask or a
predicate applied to each sector's label `NamedTuple`.

The same sector mask is applied to both rows and columns so the resulting
`MRIO` is always square. Every field is sliced directly from the parent and
never re-derived:
- `A` and `T`: sliced on both rows and columns (`[mask, mask]`)
- `FD`: rows sliced (`[mask, :]`), final-demand columns untouched
- `VA`: columns sliced (`[:, mask]`), value-added rows untouched
- `X`: parent total output sliced (`[mask]`)
- `env`: `env.F` and `env.A` columns sliced (`[:, mask]`) with stressor rows
  untouched. `env.F_Y` is passed through unchanged because `FD` columns are
  untouched. `env` is `nothing` if the parent has no environmental extension.
- `L`: a new lazy [`LeontiefFactorization`](@ref) constructed from `A_sub`

# Closed Sub-Economy Semantics
Excluded sectors are treated as exogenous: their supply chains leak out of the
filtered system. Consequently `X_sub != rowsum(Z_sub) + rowsum(Y_sub)`; the
gap equals intermediate sales to excluded sectors. If you want global
multipliers restricted to a subset of countries or sectors rather than a closed
sub-economy, use [`induced_production`](@ref) on the full `MRIO`.

# Throws
- `ArgumentError`: if `mrio` is non-square (for example after
  `aggregate(mrio, cols; dims = 1)`), if `mask` selects no sectors, or if
  `length(mask)` does not match the number of sectors.
"""
function filter_sectors(mrio::MRIO, mask::AbstractVector{Bool})::MRIO
    n = _require_square_mrio(mrio)
    length(mask) == n || throw(
        ArgumentError("mask length ($(length(mask))) must match the number of sectors ($n)")
    )
    any(mask) || throw(
        ArgumentError("filter_sectors produced an empty selection; at least one sector must be selected")
    )

    A_sub = mrio.A[mask, mask]
    T_sub = mrio.T[mask, mask]
    FD_sub = mrio.FD[mask, :]
    VA_sub = mrio.VA[:, mask]
    X_sub = mrio.X[mask]
    L_sub = LeontiefFactorization(A_sub)
    env_sub = if mrio.env === nothing
        nothing
    else
        EnvironmentalExtension(mrio.env.F[:, mask], mrio.env.A[:, mask], mrio.env.F_Y)
    end

    return MRIO(A_sub, T_sub, VA_sub, FD_sub, L_sub, X_sub, env_sub)
end

function filter_sectors(predicate, mrio::MRIO)::MRIO
    _require_square_mrio(mrio)
    mask = Bool[predicate(NamedTuple(row)) for row in eachrow(mrio.T.row_indices)]
    return filter_sectors(mrio, mask)
end
