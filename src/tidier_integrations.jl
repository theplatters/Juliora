# TidierData.jl Integrations for Juliora

using DataFrames
using Juliora: AbstractMatrixEntry, MatrixEntry, SeriesEntry, LeontiefFactorization

# Helper functions for updating metadata dataframes in-place/zero-copy
function update_row_indices(m::MatrixEntry, new_row_indices)
    return MatrixEntry(m.data, m.col_indices, safe_dataframe(new_row_indices))
end

function update_col_indices(m::MatrixEntry, new_col_indices)
    return MatrixEntry(m.data, safe_dataframe(new_col_indices), m.row_indices)
end

function update_col_indices(se::SeriesEntry, new_col_indices)
    return SeriesEntry(se.data, safe_dataframe(new_col_indices))
end

function update_row_indices(m::LeontiefFactorization, new_row_indices)
    return _relabel_leontief(m, m.col_indices, safe_dataframe(new_row_indices))
end

function update_col_indices(m::LeontiefFactorization, new_col_indices)
    return _relabel_leontief(m, safe_dataframe(new_col_indices), m.row_indices)
end

# 2D-style indexing for SeriesEntry to support column filtering and slicing uniformly
function Base.getindex(m::SeriesEntry, ::Colon, idxs::AbstractVector{<:Integer})
    return m[idxs]
end

function Base.getindex(m::SeriesEntry, ::Colon, mask::AbstractVector{Bool})
    return m[mask]
end

# Integer indexing for AbstractMatrixEntry
function Base.getindex(m::AbstractMatrixEntry, row_idxs::AbstractVector{<:Integer}, ::Colon)
    if !all(1 <= idx <= size(m.data, 1) for idx in row_idxs)
        throw(BoundsError(m, row_idxs))
    end
    new_data = m.data[row_idxs, :]
    new_row_indices = m.row_indices[row_idxs, :]
    return MatrixEntry(new_data, m.col_indices, new_row_indices)
end

function Base.getindex(m::AbstractMatrixEntry, ::Colon, col_idxs::AbstractVector{<:Integer})
    if !all(1 <= idx <= size(m.data, 2) for idx in col_idxs)
        throw(BoundsError(m, col_idxs))
    end
    new_data = m.data[:, col_idxs]
    new_col_indices = m.col_indices[col_idxs, :]
    return MatrixEntry(new_data, new_col_indices, m.row_indices)
end

function Base.getindex(m::AbstractMatrixEntry, row_idxs::AbstractVector{<:Integer}, col_idxs::AbstractVector{<:Integer})
    if !all(1 <= idx <= size(m.data, 1) for idx in row_idxs)
        throw(BoundsError(m, row_idxs))
    end
    if !all(1 <= idx <= size(m.data, 2) for idx in col_idxs)
        throw(BoundsError(m, col_idxs))
    end
    new_data = m.data[row_idxs, col_idxs]
    new_row_indices = m.row_indices[row_idxs, :]
    new_col_indices = m.col_indices[col_idxs, :]
    return MatrixEntry(new_data, new_col_indices, new_row_indices)
end

# Macros using TidierData internally.
#
# Hygiene: the expanded block is escaped so that the entry expression and the
# TidierData column expressions (including caller-side `!!` interpolation)
# evaluate in caller scope, while every helper and TidierData macro is
# referenced through a GlobalRef to its defining module. Callers therefore do
# NOT need `using Tidier`, `TidierData`, `DataFrames`, `copy`, or `nrow` in
# scope.

function _build_frame_selection_expr(
        source::LineNumberNode,
        td_macro::Symbol,
        dims::Int,
        m,
        exprs,
    )
    df_arg = gensym("df")
    m_val = gensym("m")
    pos = gensym("pos")
    field = dims == 1 ? :row_indices : :col_indices
    sentinel = dims == 1 ? :__row_id__ : :__col_id__
    td_call = Expr(:macrocall, GlobalRef(TidierData, td_macro), source, df_arg, exprs...)
    index_expr = dims == 1 ? :($m_val[$pos, :]) : :($m_val[:, $pos])
    return esc(
        quote
            local $m_val = $m
            local $pos = $(GlobalRef(Juliora, :_frame_positions))(
                $df_arg -> $td_call,
                $m_val.$field;
                sentinel = $(QuoteNode(sentinel)),
            )
            $index_expr
        end
    )
end

function _build_relabel_expr(
        source::LineNumberNode,
        td_macro::Symbol,
        dims::Int,
        m,
        exprs,
    )
    m_val = gensym("m")
    df_temp = gensym("df")
    relabelled = gensym("relabelled")
    field = dims == 1 ? :row_indices : :col_indices
    updater = dims == 1 ? :update_row_indices : :update_col_indices
    td_call = Expr(:macrocall, GlobalRef(TidierData, td_macro), source, df_temp, exprs...)
    return esc(
        quote
            local $m_val = $m
            local $df_temp = $(GlobalRef(Base, :copy))($m_val.$field)
            local $relabelled = $td_call
            $(GlobalRef(Juliora, updater))($m_val, $relabelled)
        end
    )
end

macro filter_rows(m, exprs...)
    return _build_frame_selection_expr(__source__, Symbol("@filter"), 1, m, exprs)
end

macro filter_cols(m, exprs...)
    return _build_frame_selection_expr(__source__, Symbol("@filter"), 2, m, exprs)
end

macro slice_rows(m, exprs...)
    return _build_frame_selection_expr(__source__, Symbol("@slice"), 1, m, exprs)
end

macro slice_cols(m, exprs...)
    return _build_frame_selection_expr(__source__, Symbol("@slice"), 2, m, exprs)
end

macro mutate_rows(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@mutate"), 1, m, exprs)
end

macro mutate_cols(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@mutate"), 2, m, exprs)
end

macro select_rows(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@select"), 1, m, exprs)
end

macro select_cols(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@select"), 2, m, exprs)
end

macro rename_rows(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@rename"), 1, m, exprs)
end

macro rename_cols(m, exprs...)
    return _build_relabel_expr(__source__, Symbol("@rename"), 2, m, exprs)
end
