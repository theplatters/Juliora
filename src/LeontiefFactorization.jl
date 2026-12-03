const _LeontiefLU = LU{Float64, Matrix{Float64}, Vector{LinearAlgebra.BlasInt}}

"""
    LeontiefFactorization <: AbstractMatrixEntry

Lazy LU factorization of `I - A` with labeled row/column indices. Holds the
technical coefficients matrix `A` and runs `lu!(I - A)` on first use, guarded
by a `ReentrantLock` so concurrent tasks factor once.

Constructed via `LeontiefFactorization(a::MatrixEntry)` or
`LeontiefFactorization(A::AbstractMatrix{<:Real}, col_indices::DataFrame, row_indices::DataFrame)`.

!!! warning "Shared state"
    `getproperty(lf, :data)` materializes the full Leontief inverse on first
    access and caches it; every subsequent access returns *the same matrix
    object*. Treat `lf.data` and `lf.A` as READ-ONLY — mutating them in place
    corrupts cached results. Likewise treat `row_indices`/`col_indices` as
    immutable: modifying them in place silently invalidates lookups and the
    dimension checks performed at construction time.
"""
struct LeontiefFactorization <: AbstractMatrixEntry
    A::Matrix{Float64}
    col_indices::DataFrame
    row_indices::DataFrame
    row_lookup::Dict{NamedTuple, Int}
    col_lookup::Dict{NamedTuple, Int}
    factorization_cache::Base.RefValue{Union{Nothing, _LeontiefLU}}
    inverse_cache::Base.RefValue{Union{Nothing, Matrix{Float64}}}
    lock::ReentrantLock
end

function LeontiefFactorization(A::Matrix{Float64}, col_indices::DataFrame, row_indices::DataFrame)
    nrows, ncols = size(A)
    nrows == ncols ||
        throw(DimensionMismatch("LeontiefFactorization requires a square matrix A, got $(size(A))"))
    expected = (nrow(row_indices), nrow(col_indices))
    size(A) == expected ||
        throw(DimensionMismatch("A $(size(A)) dimensions must match index DataFrames $expected"))
    row_lookup = _build_lookup(row_indices, "row")
    col_lookup = _build_lookup(col_indices, "column")
    return LeontiefFactorization(
        A,
        col_indices,
        row_indices,
        row_lookup,
        col_lookup,
        Ref{Union{Nothing, _LeontiefLU}}(nothing),
        Ref{Union{Nothing, Matrix{Float64}}}(nothing),
        ReentrantLock(),
    )
end

function LeontiefFactorization(A::AbstractMatrix{<:Real}, col_indices::DataFrame, row_indices::DataFrame)
    return LeontiefFactorization(Matrix{Float64}(A), col_indices, row_indices)
end

function LeontiefFactorization(a::MatrixEntry)
    return LeontiefFactorization(a.data, a.col_indices, a.row_indices)
end

function _relabel_leontief(m::LeontiefFactorization, col_indices::DataFrame, row_indices::DataFrame)
    A = getfield(m, :A)
    expected = (nrow(row_indices), nrow(col_indices))
    size(A) == expected ||
        throw(DimensionMismatch("A $(size(A)) dimensions must match index DataFrames $expected"))
    row_lookup = _build_lookup(row_indices, "row")
    col_lookup = _build_lookup(col_indices, "column")
    return LeontiefFactorization(
        A,
        col_indices,
        row_indices,
        row_lookup,
        col_lookup,
        getfield(m, :factorization_cache),
        getfield(m, :inverse_cache),
        getfield(m, :lock),
    )
end

function _factorize_leontief(A::Matrix{Float64})::_LeontiefLU
    n = size(A, 1)
    M = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n
        for i in 1:n
            M[i, j] = -A[i, j]
        end
        M[j, j] += 1.0
    end
    return lu!(M)
end

function _ensure_factorization(m::LeontiefFactorization)::_LeontiefLU
    return lock(getfield(m, :lock)) do
        cache = getfield(m, :factorization_cache)
        f = cache[]
        if f === nothing
            f = _factorize_leontief(getfield(m, :A))
            cache[] = f
        end
        return f
    end
end

function _ensure_inverse(m::LeontiefFactorization)::Matrix{Float64}
    return lock(getfield(m, :lock)) do
        inv_cache = getfield(m, :inverse_cache)
        inv_mat = inv_cache[]
        if inv_mat === nothing
            f = _ensure_factorization(m)
            n = size(getfield(m, :A), 1)
            inv_mat = f \ Matrix{Float64}(I, n, n)
            inv_cache[] = inv_mat
        end
        return inv_mat
    end
end

"""
    solve_leontief(factorization::LeontiefFactorization, final_demand::AbstractVecOrMat{<:Number})

Solve the Leontief system for a numeric final-demand vector or matrix.
"""
function solve_leontief(
        factorization::LeontiefFactorization,
        final_demand::AbstractVecOrMat{<:Number}
    )
    return _ensure_factorization(factorization) \ final_demand
end

"""
    sum_rows(x::AbstractMatrix{<:Number})

Return the sum of each row of a numeric matrix as a vector.
"""
sum_rows(x::AbstractMatrix{<:Number}) = vec(sum(x; dims = 2))
sum_rows(x::MatrixEntry) = sum_rows(x.data)
sum_rows(x::LeontiefFactorization) = sum_rows(x.data)

"""
    sum_cols(x::AbstractMatrix{<:Number})

Return the sum of each column of a numeric matrix as a vector.
"""
sum_cols(x::AbstractMatrix{<:Number}) = vec(sum(x; dims = 1))
sum_cols(x::MatrixEntry) = sum_cols(x.data)
sum_cols(x::LeontiefFactorization) = sum_cols(x.data)

function Base.getproperty(m::LeontiefFactorization, sym::Symbol)
    if sym === :factorization
        return _ensure_factorization(m)
    elseif sym === :data
        return _ensure_inverse(m)
    else
        return getfield(m, sym)
    end
end
