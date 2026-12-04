# Selection adapters: label frame + selector -> kept mask / positions

function _label_mask_barrier(pred::F, iter, n::Int)::BitVector where {F}
    mask = BitVector(undef, n)
    i = 0
    for row in iter
        i += 1
        res = pred(row)
        if !(res isa Bool)
            throw(
                ArgumentError(
                    "predicate must return a Bool, got $(repr(res)) ($(typeof(res))) at row $i"
                )
            )
        end
        @inbounds mask[i] = res
    end
    return mask
end

"""
    _label_mask(pred, labels::AbstractDataFrame) -> BitVector

Internal per-row predicate adapter. Iterates `Tables.namedtupleiterator(labels)`
behind a type-stable function barrier and returns a `BitVector` mask of kept
positions. Throws an `ArgumentError` naming the row index and returned value if
`pred` returns `missing` or any non-`Bool` value.
"""
function _label_mask(pred, labels::AbstractDataFrame)::BitVector
    n = nrow(labels)
    iter = Tables.namedtupleiterator(labels)
    return _label_mask_barrier(pred, iter, n)
end

"""
    _frame_positions(verb, labels::AbstractDataFrame; sentinel = :__row_id__) -> Vector{Int}

Internal frame-verb adapter used by the Tidier selection macros (`@filter_*`,
`@slice_*`). Copies `labels`, verifies that no column named `sentinel` already
exists, attaches `1:nrow(labels)` under `sentinel`, applies `verb(df)`, and
returns the kept 1-based positions as a `Vector{Int}` in the order produced by
`verb`.
"""
function _frame_positions(
        verb,
        labels::AbstractDataFrame;
        sentinel::Union{Symbol, AbstractString} = :__row_id__,
    )::Vector{Int}
    sentinel_sym = Symbol(sentinel)
    sentinel_name = string(sentinel_sym)
    if sentinel_name in names(labels)
        throw(
            ArgumentError(
                "index frame already contains a column named \"$sentinel_name\"; " *
                    "rename it before using the Tidier macros"
            )
        )
    end
    df = copy(labels)
    df[!, sentinel_sym] = collect(1:nrow(df))
    selected = verb(df)
    return collect(Int, selected[!, sentinel_sym])
end
