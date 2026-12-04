# Juliora domain glossary

## MRIO tables

- **MRIO**: a multi-region input-output database: `T`/`Z` (intermediate transactions), `FD`/`Y` (final demand), `VA` (value added), `X` (total output), `A` (technical coefficients), lazy `L` (Leontief factorization), optional `env`.
- **Sector**: one country × industry row/column of `Z`. Labelled by `CountryCode` + `Sector`.
- **Final-demand category**: one country × category column of `Y` (GLORIA: 6 per region; Eora: from `labels_FD.txt`). Not a sector dimension.
- **Closed sub-economy**: result of `filter_sectors`; excluded sectors are exogenous (see #7).

## Environmental extension

- **Stressor**: one environmental indicator (e.g. a CO2 source). Rows of every satellite matrix.
- **Environmental extension** (`EnvironmentalExtension`): the satellite accounts attached to an MRIO (`mrio.env`).
- **Industry satellite** (`env.F`): stressors × sectors; emissions caused by production. Source: GLORIA `TQ-Results`, Eora `Q.txt`. Its intensities are `env.A = F ./ x`.
- **Final-demand satellite** (`env.F_Y`): stressors × final-demand categories; emissions caused directly by final users (e.g. household fuel combustion), not by any sector's production. Source: GLORIA `YQ-Results`, Eora `QY.txt`. Has no intensity counterpart. Invariant: its columns are always exactly `mrio.Y`'s columns (same count, same labels): every operation that reshapes `Y`'s columns reshapes `F_Y` identically. _Avoid_: "household emissions" (it also covers government and other categories), "YQ" outside parser code.
- **Production-based impact** (`environmental_impact`): `env.A * production`. Never includes the final-demand satellite, because a production vector carries no final-demand categories.

## Selection

- **Selection**: given a label frame (`AbstractDataFrame`) and a selector, determining which positions are kept (`src/selection.jl`). Built around two internal adapters: a per-row predicate adapter (`_label_mask`, iterating `Tables.namedtupleiterator` behind a type-stable function barrier with strict `Bool` checking) and a frame-verb adapter (`_frame_positions`, running whole-column frame verbs via a sentinel position column).
