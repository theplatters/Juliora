# MRIO assembly module: single shared derivation of total output X, technical
# coefficients A, environmental intensities env.A, and lazy Leontief
# factorization L for all input-output table builders.

function _compute_total_output!(
        x::Vector{Float64},
        Z::AbstractMatrix{Float64},
        Y::AbstractMatrix{Float64},
    )
    nrows = size(Z, 1)
    fill!(x, 0.0)
    @inbounds for j in 1:size(Z, 2)
        for i in 1:nrows
            x[i] += Z[i, j]
        end
    end
    @inbounds for j in 1:size(Y, 2)
        for i in 1:nrows
            x[i] += Y[i, j]
        end
    end
    return x
end

function _compute_coefficients!(
        dest::Matrix{Float64},
        src::AbstractMatrix{Float64},
        x::AbstractVector{Float64},
    )
    nrows, ncols = size(src)
    @inbounds for j in 1:ncols
        xj = x[j]
        if xj == 0.0
            for i in 1:nrows
                dest[i, j] = 0.0
            end
        else
            inv_xj = 1.0 / xj
            for i in 1:nrows
                dest[i, j] = src[i, j] * inv_xj
            end
        end
    end
    return dest
end

_validate_env_flows(::Nothing, ::Int) = nothing
function _validate_env_flows(F::MatrixEntry, ncols::Int)
    size(F.data, 2) == ncols || throw(
        DimensionMismatch(
            "F has $(size(F.data, 2)) columns but Z has $ncols columns; " *
                "F must have one column per Z column"
        )
    )
    return nothing
end

_validate_final_demand_env_flows(::Nothing, _, ::MatrixEntry) = nothing
function _validate_final_demand_env_flows(::MatrixEntry, ::Nothing, ::MatrixEntry)
    throw(ArgumentError("F_Y requires industry environmental flows F to be provided as well"))
end
function _validate_final_demand_env_flows(F_Y::MatrixEntry, F::MatrixEntry, Y::MatrixEntry)
    size(F_Y.data, 1) == size(F.data, 1) || throw(
        DimensionMismatch(
            "F_Y has $(size(F_Y.data, 1)) rows but F has $(size(F.data, 1)) rows; " *
                "F_Y must have one row per stressor in F"
        )
    )
    isequal(F_Y.row_indices, F.row_indices) || throw(
        ArgumentError("F_Y.row_indices must match F.row_indices (stressor labels)")
    )
    size(F_Y.data, 2) == size(Y.data, 2) || throw(
        DimensionMismatch(
            "F_Y has $(size(F_Y.data, 2)) columns but Y has $(size(Y.data, 2)) columns; " *
                "F_Y must have one column per Y column"
        )
    )
    return nothing
end

function _validate_total_output(::Nothing, nrows::Int, ncols::Int)
    nrows == ncols || throw(
        ArgumentError(
            "non-square Z ($(nrows)×$(ncols)) requires an explicit total output vector X"
        )
    )
    return nothing
end

function _validate_total_output(
        X::SeriesEntry{<:AbstractVector{<:Real}},
        nrows::Int,
        ncols::Int,
    )
    return _validate_total_output(X.data, nrows, ncols)
end

function _validate_total_output(X::AbstractVector{<:Real}, ::Int, ncols::Int)
    x_len = length(X)
    x_len == ncols || throw(
        DimensionMismatch(
            "X has length $x_len but Z has $ncols columns; " *
                "X must have one entry per Z column"
        )
    )
    return nothing
end

function _validate_assembly_inputs(
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F,
        X,
        F_Y = nothing,
    )
    nrows, ncols = size(Z.data)
    size(Y.data, 1) == nrows || throw(
        DimensionMismatch(
            "Y has $(size(Y.data, 1)) rows but Z has $nrows rows; " *
                "Y must have one row per Z row"
        )
    )
    size(VA.data, 2) == ncols || throw(
        DimensionMismatch(
            "VA has $(size(VA.data, 2)) columns but Z has $ncols columns; " *
                "VA must have one column per Z column"
        )
    )
    _validate_env_flows(F, ncols)
    _validate_final_demand_env_flows(F_Y, F, Y)
    _validate_total_output(X, nrows, ncols)
    return nothing
end

_prepare_x_buf(::Nothing, ncols::Int) = Vector{Float64}(undef, ncols)
function _prepare_x_buf(buf::Vector{Float64}, ncols::Int)
    length(buf) == ncols ||
        throw(DimensionMismatch("x_buf has length $(length(buf)), expected $ncols"))
    return buf
end

function _prepare_matrix_buf(::Nothing, nrows::Int, ncols::Int, ::AbstractString)
    return Matrix{Float64}(undef, nrows, ncols)
end
function _prepare_matrix_buf(
        buf::Matrix{Float64},
        nrows::Int,
        ncols::Int,
        name::AbstractString,
    )
    size(buf) == (nrows, ncols) ||
        throw(DimensionMismatch("$name has size $(size(buf)), expected ($nrows, $ncols)"))
    return buf
end

function _resolve_total_output!(
        ::Nothing,
        Z::MatrixEntry,
        Y::MatrixEntry,
        x_buf,
    )::SeriesEntry{Vector{Float64}}
    buf = _prepare_x_buf(x_buf, size(Z.data, 2))
    _compute_total_output!(buf, Z.data, Y.data)
    return SeriesEntry(buf, Z.col_indices)
end

function _resolve_total_output!(
        X::SeriesEntry{Vector{Float64}},
        ::MatrixEntry,
        ::MatrixEntry,
        _,
    )::SeriesEntry{Vector{Float64}}
    return X
end

function _resolve_total_output!(
        X::SeriesEntry{<:AbstractVector{<:Real}},
        ::MatrixEntry,
        ::MatrixEntry,
        _,
    )::SeriesEntry{Vector{Float64}}
    return SeriesEntry(collect(Float64, X.data), X.col_indices)
end

function _resolve_total_output!(
        X::Vector{Float64},
        Z::MatrixEntry,
        ::MatrixEntry,
        _,
    )::SeriesEntry{Vector{Float64}}
    return SeriesEntry(X, Z.col_indices)
end

function _resolve_total_output!(
        X::AbstractVector{<:Real},
        Z::MatrixEntry,
        ::MatrixEntry,
        _,
    )::SeriesEntry{Vector{Float64}}
    return SeriesEntry(collect(Float64, X), Z.col_indices)
end

_copy_total_output(::Nothing) = nothing
function _copy_total_output(X::SeriesEntry{<:AbstractVector{<:Real}})
    return SeriesEntry(collect(Float64, X.data), copy(X.col_indices))
end
_copy_total_output(X::AbstractVector{<:Real}) = collect(Float64, X)

_assemble_env!(::Nothing, ::Vector{Float64}, _, ::Nothing = nothing) = nothing
function _assemble_env!(
        F::MatrixEntry,
        x::Vector{Float64},
        env_A_buf,
        F_Y::Union{MatrixEntry, Nothing} = nothing,
    )::EnvironmentalExtension
    n_stressors, ncols = size(F.data)
    env_A_data = _prepare_matrix_buf(env_A_buf, n_stressors, ncols, "env_A_buf")
    _compute_coefficients!(env_A_data, F.data, x)
    env_A_entry = MatrixEntry(env_A_data, F.col_indices, F.row_indices)
    return EnvironmentalExtension(F, env_A_entry, F_Y)
end

"""
    assemble_mrio!(; Z, Y, VA, F = nothing, F_Y = nothing, X = nothing, A_buf = nothing, env_A_buf = nothing, x_buf = nothing) -> MRIO

Internal mutating MRIO assembly entry point for parsers that own their buffers.
May overwrite `A_buf`, `env_A_buf`, and `x_buf` when provided, and takes
ownership of `X` when given as a `Vector{Float64}` or
`SeriesEntry{Vector{Float64}}` without copying. When `F_Y` is provided, it is
stored as-is on `env.F_Y` (never divided by `x`).

Public callers should use [`assemble_mrio`](@ref).
"""
function assemble_mrio!(;
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F = nothing,
        F_Y = nothing,
        X = nothing,
        A_buf = nothing,
        env_A_buf = nothing,
        x_buf = nothing,
    )::MRIO
    _validate_assembly_inputs(Z, Y, VA, F, X, F_Y)
    nrows, ncols = size(Z.data)

    X_entry = _resolve_total_output!(X, Z, Y, x_buf)
    x = X_entry.data

    n_zero = count(iszero, x)
    if n_zero > 0
        @warn "MRIO assembly: $n_zero of $(length(x)) sectors have zero total output; setting their A and env.A coefficient columns to 0" n_zero_output = n_zero n_sectors = length(x)
    end

    A_data = _prepare_matrix_buf(A_buf, nrows, ncols, "A_buf")
    _compute_coefficients!(A_data, Z.data, x)
    A_entry = MatrixEntry(A_data, Z.col_indices, Z.row_indices)

    L_entry = nrows == ncols ? LeontiefFactorization(A_entry) : nothing
    env_entry = _assemble_env!(F, x, env_A_buf, F_Y)

    return MRIO(A_entry, Z, VA, Y, L_entry, X_entry, env_entry)
end

"""
    assemble_mrio(; Z, Y, VA, F = nothing, F_Y = nothing, X = nothing) -> MRIO

Assemble an [`MRIO`](@ref) from labeled input-output tables `Z`, `Y`, `VA`,
optional industry environmental flows `F`, optional final-demand environmental
flows `F_Y`, and optional total output `X`.

- Square systems derive `x = rowsum(Z) + rowsum(Y)` when `X === nothing` and
  attach a lazy [`LeontiefFactorization`](@ref) computed on first use.
- Non-square systems require an explicit column total output `X` (throwing an
  `ArgumentError` otherwise) and set `L = nothing`.
- Any sector with `x_j == 0` receives coefficient `0.0` in both `A` and `env.A`,
  with a single `@warn` reporting how many such sectors exist.
- When `F_Y` is provided, `F` must also be given with matching stressor rows
  and labels and `F_Y` columns must match `Y` columns; `F_Y` is stored as-is
  (never divided by `x`).
- Never mutates its arguments.
"""
function assemble_mrio(;
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F = nothing,
        F_Y = nothing,
        X = nothing,
    )::MRIO
    return assemble_mrio!(; Z = Z, Y = Y, VA = VA, F = F, F_Y = F_Y, X = _copy_total_output(X))
end
