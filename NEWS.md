# Juliora 0.3.0

## Breaking Changes

- **Unified zero-output coefficient rule**: All MRIO builders (`Gloria`, `Eora`, `MRIO(; Z, Y, VA, X)`, `aggregate(mrio, cols; dims)`, and `assemble_mrio`) now share one MRIO assembly module. Any sector with zero total output (`x_j == 0`) gets coefficient `0.0` in both `A` and `env.A`, with a single `@warn` reporting the count. This changes `A`, `L`, and `env.A` for zero-output sectors in Eora, keyword-built, and aggregated MRIOs (previously raw flows were left unscaled via `x == 0 => 1`).
- **GLORIA cache version 2**: `GLORIA_CACHE_VERSION` is now `2`. JLD2 caches no longer store the Leontief factorization `L`; it is reconstructed lazily and factored on first use after loading. Version-1 caches are not migrated and fail with a stale/incompatible cache error instructing to re-parse and overwrite the cache.
- **Explicit `X` required for non-square `Z`**: `MRIO(; Z, Y, VA, X = nothing)` and `assemble_mrio` now throw an `ArgumentError` when `Z` is non-square and total output `X` is omitted. In R, `filter.MRIO` passes the parent's `X` sliced to the kept columns.
- **Removal of `agg_func` from `aggregate(mrio, cols; dims)`**: MRIO aggregation now always sums flow matrices and reassembles through `assemble_mrio` (passing column total output `X` for non-square results). `aggregate(::GroupedMatrixEntry, func)`, `aggregate(::GroupedSeriesEntry, func)`, and `groupby_matrix` continue to accept arbitrary aggregation functions.
- **Removed legacy internal assembly helpers**: Deleted `_calculate_io_matrices`, `_find_empty_country_indices`, `_apply_empty_country_filter`, `_build_mrio_entries`, `_construct_IO`, `_inverse_or_zero`, `calculate_technical_coefficients`, `calculate_total_output`, `calculate_leontief_factorization`, and `EnvironmentalExtension(path, x, t_indices, row_mask)`.

## Performance & Architecture

- **Lazy `LeontiefFactorization`**: `LeontiefFactorization` now stores `A` and runs `lu!(I - A)` on first use, guarded by a `ReentrantLock` so concurrent tasks factor once.
- **In-place GLORIA `sut_to_iot!`**: Exploits GLORIA's strictly diagonal supply matrix `S = Diagonal(g)`, dropping empty countries directly on `(g, U)` and zeroing zero-supply columns in place without matrix multiplication before handing labelled tables to `assemble_mrio!`.
