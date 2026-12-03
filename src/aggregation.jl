"""
    aggregate(mrio::MRIO, cols; dims::Int = 1)

Aggregate the components of an MRIO database by summing over specified column
names (e.g. `:Sector` or `[:CountryCode, :Sector]`), then reassembling the
resulting input-output tables through [`assemble_mrio`](@ref).

# Arguments
- `mrio::MRIO`: The MRIO database to aggregate.
- `cols`: A `Symbol` or collection of `Symbol`s specifying the grouping columns in the indices.
- `dims::Int = 1`: Dimension along which to aggregate (`1` for rows, `2` for columns).

# Returns
A new `MRIO` instance with aggregated components. Square results derive total
output `x = rowsum(Z) + rowsum(Y)` and attach a lazy `LeontiefFactorization`;
non-square results pass the column total output `X` and set `L = nothing`.
"""
function aggregate(mrio::MRIO, cols; dims::Int = 1)
    cols_vec = cols isa Symbol ? [cols] : collect(cols)
    if dims == 1
        Z_agg = aggregate(groupby(mrio.Z, cols_vec; dims = 1), sum)
        Y_agg = aggregate(groupby(mrio.Y, cols_vec; dims = 1), sum)
        VA_agg = mrio.VA
        F_agg = mrio.env === nothing ? nothing : mrio.env.F
        F_Y_agg = mrio.env === nothing ? nothing : mrio.env.F_Y
        X_cols = mrio.X
    elseif dims == 2
        Z_agg = aggregate(groupby(mrio.Z, cols_vec; dims = 2), sum)
        VA_agg = aggregate(groupby(mrio.VA, cols_vec; dims = 2), sum)
        agg_y_cols = all(c -> string(c) in names(mrio.Y.col_indices), cols_vec)
        Y_agg = if agg_y_cols
            aggregate(groupby(mrio.Y, cols_vec; dims = 2), sum)
        else
            mrio.Y
        end
        F_agg = if mrio.env === nothing
            nothing
        else
            aggregate(groupby(mrio.env.F, cols_vec; dims = 2), sum)
        end
        F_Y_agg = if mrio.env === nothing || mrio.env.F_Y === nothing
            nothing
        elseif agg_y_cols
            aggregate(groupby(mrio.env.F_Y, cols_vec; dims = 2), sum)
        else
            mrio.env.F_Y
        end
        X_cols = aggregate(groupby(mrio.X, cols_vec), sum)
    else
        throw(ArgumentError("dims must be 1 or 2"))
    end

    is_square = size(Z_agg.data, 1) == size(Z_agg.data, 2)
    return assemble_mrio(;
        Z = Z_agg,
        Y = Y_agg,
        VA = VA_agg,
        F = F_agg,
        F_Y = F_Y_agg,
        X = is_square ? nothing : X_cols,
    )
end

function string_to_func(func::AbstractString)
    f = lowercase(func)
    if f == "sum" || f == "base.sum"
        return sum
    elseif f == "mean" || f == "statistics.mean"
        return Statistics.mean
    elseif f == "median" || f == "statistics.median"
        return Statistics.median
    elseif f == "std" || f == "statistics.std"
        return Statistics.std
    elseif f == "var" || f == "statistics.var"
        return Statistics.var
    elseif f == "min" || f == "minimum" || f == "base.minimum"
        return minimum
    elseif f == "max" || f == "maximum" || f == "base.maximum"
        return maximum
    else
        throw(ArgumentError("Unknown aggregation function string: $func"))
    end
end

function aggregate(gm::GroupedMatrixEntry, func::AbstractString)
    return aggregate(gm, string_to_func(func))
end

function aggregate(gs::GroupedSeriesEntry, func::AbstractString)
    return aggregate(gs, string_to_func(func))
end
