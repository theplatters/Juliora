# Juliora 0.3.0

## Breaking Changes

- **Removal of `filter_matrix`**: `filter_matrix` has been removed from both Julia and R. Migrate to `filter(g, filter(f, m; dims = 1); dims = 2)` in Julia and `filter_cols(filter_rows(m, f), g)` in R.
- **Unified zero-output coefficient rule**: All MRIO builders (`Gloria`, `Eora`, `MRIO(; Z, Y, VA, X)`, `aggregate(mrio, cols; dims)`, and `assemble_mrio`) now share one MRIO assembly module. Any sector with zero total output (`x_j == 0`) gets coefficient `0.0` in both `A` and `env.A`, with a single `@warn` reporting the count. This changes `A`, `L`, and `env.A` for zero-output sectors in Eora, keyword-built, and aggregated MRIOs (previously raw flows were left unscaled via `x == 0 => 1`).
- **GLORIA cache version 3**: `GLORIA_CACHE_VERSION` is now `3` (reflecting the new `F_Y` field on `EnvironmentalExtension`; JLD2 caches continue to omit the lazy Leontief factorization `L`, which is reconstructed on first use). Version-1 and version-2 caches are not migrated and fail with a stale/incompatible cache error instructing to re-parse and overwrite the cache.
- **Required final-demand satellite files (`YQ-Results` and `QY.txt`)**: `Gloria` now requires `YQ-Results_{year}_0{version}_Markup001(full).csv` in the satellite container (throwing `ParserError` when missing), and `Eora` now requires `QY.txt` in the database directory (throwing `ArgumentError` when missing).
- **Explicit `X` required for non-square `Z`**: `MRIO(; Z, Y, VA, X = nothing)` and `assemble_mrio` now throw an `ArgumentError` when `Z` is non-square and total output `X` is omitted. In R, `filter.MRIO` passes the parent's `X` sliced to the kept columns.
- **Removal of `agg_func` from `aggregate(mrio, cols; dims)`**: MRIO aggregation now always sums flow matrices and reassembles through `assemble_mrio` (passing column total output `X` for non-square results). `aggregate(::GroupedMatrixEntry, func)`, `aggregate(::GroupedSeriesEntry, func)`, and `groupby_matrix` continue to accept arbitrary aggregation functions.
- **Removed legacy internal assembly helpers**: Deleted `_calculate_io_matrices`, `_find_empty_country_indices`, `_apply_empty_country_filter`, `_build_mrio_entries`, `_construct_IO`, `_inverse_or_zero`, `calculate_technical_coefficients`, `calculate_total_output`, `calculate_leontief_factorization`, and `EnvironmentalExtension(path, x, t_indices, row_mask)`.

## Features

- **Final-demand satellite (`env.F_Y`)**: `EnvironmentalExtension` now stores direct final-demand impacts in `F_Y::Union{MatrixEntry, Nothing}` (stressors × final-demand categories, aligned with `mrio.Y`'s columns, with no intensity counterpart). Loaded automatically by `Gloria` and `Eora`, accepted by `assemble_mrio` / `assemble_mrio!`, preserved or aggregated alongside `Y` by `aggregate`, and exposed as `mrio$env$F_Y` in R.

## Performance & Architecture

- **Lazy `LeontiefFactorization`**: `LeontiefFactorization` now stores `A` and runs `lu!(I - A)` on first use, guarded by a `ReentrantLock` so concurrent tasks factor once.
- **In-place GLORIA `sut_to_iot!`**: Exploits GLORIA's strictly diagonal supply matrix `S = Diagonal(g)`, dropping empty countries directly on `(g, U)` and zeroing zero-supply columns in place without matrix multiplication before handing labelled tables to `assemble_mrio!`.
