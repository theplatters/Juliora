# MRIO assembly module: single shared derivation of total output X, technical
# coefficients A, environmental intensities env.A, and lazy Leontief
# factorization L for all input-output table builders.

function _compute_total_output!(
        x::Vector{Float64},
        Z::AbstractMatrix{Float64},
        Y::AbstractMatrix{Float64}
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
        x::AbstractVector{Float64}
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

function _validate_assembly_inputs(
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F::Union{MatrixEntry, Nothing},
        X::Union{SeriesEntry, AbstractVector{<:Real}, Nothing},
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
    if F !== nothing
        size(F.data, 2) == ncols || throw(
            DimensionMismatch(
                "F has $(size(F.data, 2)) columns but Z has $ncols columns; " *
                    "F must have one column per Z column"
            )
        )
    end
    if nrows != ncols && X === nothing
        throw(
            ArgumentError(
                "non-square Z ($(nrows)×$(ncols)) requires an explicit total output vector X"
            )
        )
    end
    if X !== nothing
        x_len = X isa SeriesEntry ? length(X.data) : length(X)
        x_len == ncols || throw(
            DimensionMismatch(
                "X has length $x_len but Z has $ncols columns; " *
                    "X must have one entry per Z column"
            )
        )
    end
    return nothing
end

"""
    assemble_mrio!(; Z, Y, VA, F = nothing, X = nothing, A_buf = nothing, env_A_buf = nothing, x_buf = nothing) -> MRIO

Internal mutating MRIO assembly entry point for parsers that own their buffers.
May overwrite `A_buf`, `env_A_buf`, and `x_buf` when provided, and takes
ownership of `X` when given as a `Vector{Float64}` without copying.

Public callers should use [`assemble_mrio`](@ref).
"""
function assemble_mrio!(;
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F::Union{MatrixEntry, Nothing} = nothing,
        X::Union{SeriesEntry, AbstractVector{<:Real}, Nothing} = nothing,
        A_buf::Union{Matrix{Float64}, Nothing} = nothing,
        env_A_buf::Union{Matrix{Float64}, Nothing} = nothing,
        x_buf::Union{Vector{Float64}, Nothing} = nothing,
    )::MRIO
    _validate_assembly_inputs(Z, Y, VA, F, X)
    nrows, ncols = size(Z.data)
    is_square = nrows == ncols

    x = if X === nothing
        buf = if x_buf === nothing
            Vector{Float64}(undef, ncols)
        else
            length(x_buf) == ncols ||
                throw(DimensionMismatch("x_buf has length $(length(x_buf)), expected $ncols"))
            x_buf
        end
        _compute_total_output!(buf, Z.data, Y.data)
    elseif X isa SeriesEntry
        X.data isa Vector{Float64} ? X.data : collect(Float64, X.data)
    else
        X isa Vector{Float64} ? X : collect(Float64, X)
    end

    n_zero = count(iszero, x)
    if n_zero > 0
        @warn "MRIO assembly: $n_zero of $(length(x)) sectors have zero total output; setting their A and env.A coefficient columns to 0" n_zero_output = n_zero n_sectors = length(x)
    end

    A_data = if A_buf === nothing
        Matrix{Float64}(undef, nrows, ncols)
    else
        size(A_buf) == (nrows, ncols) ||
            throw(DimensionMismatch("A_buf has size $(size(A_buf)), expected ($nrows, $ncols)"))
        A_buf
    end
    _compute_coefficients!(A_data, Z.data, x)
    A_entry = MatrixEntry(A_data, Z.col_indices, Z.row_indices)

    L_entry = is_square ? LeontiefFactorization(A_entry) : nothing

    x_indices = X isa SeriesEntry ? X.col_indices : Z.col_indices
    X_entry = SeriesEntry(x, x_indices)

    env_entry = if F === nothing
        nothing
    else
        n_stressors = size(F.data, 1)
        env_A_data = if env_A_buf === nothing
            Matrix{Float64}(undef, n_stressors, ncols)
        else
            size(env_A_buf) == (n_stressors, ncols) ||
                throw(DimensionMismatch("env_A_buf has size $(size(env_A_buf)), expected ($n_stressors, $ncols)"))
            env_A_buf
        end
        _compute_coefficients!(env_A_data, F.data, x)
        env_A_entry = MatrixEntry(env_A_data, F.col_indices, F.row_indices)
        EnvironmentalExtension(F, env_A_entry)
    end

    return MRIO(A_entry, Z, VA, Y, L_entry, X_entry, env_entry)
end

"""
    assemble_mrio(; Z, Y, VA, F = nothing, X = nothing) -> MRIO

Assemble an [`MRIO`](@ref) from labeled input-output tables `Z`, `Y`, `VA`,
optional environmental flows `F`, and optional total output `X`.

- Square systems derive `x = rowsum(Z) + rowsum(Y)` when `X === nothing` and
  attach a lazy [`LeontiefFactorization`](@ref) computed on first use.
- Non-square systems require an explicit column total output `X` (throwing an
  `ArgumentError` otherwise) and set `L = nothing`.
- Any sector with `x_j == 0` receives coefficient `0.0` in both `A` and `env.A`,
  with a single `@warn` reporting how many such sectors exist.
- Never mutates its arguments.
"""
function assemble_mrio(;
        Z::MatrixEntry,
        Y::MatrixEntry,
        VA::MatrixEntry,
        F::Union{MatrixEntry, Nothing} = nothing,
        X::Union{SeriesEntry, AbstractVector{<:Real}, Nothing} = nothing,
    )::MRIO
    X_owned = if X === nothing
        nothing
    elseif X isa SeriesEntry
        SeriesEntry(copy(X.data), copy(X.col_indices))
    else
        collect(Float64, X)
    end
    return assemble_mrio!(; Z = Z, Y = Y, VA = VA, F = F, X = X_owned)
end
