"""
    EnvironmentalExtension

Structure containing environmental impact data for input-output analysis.

# Fields
- `F::MatrixEntry`: Direct industry environmental impacts matrix (stressors × sectors)
- `A::MatrixEntry`: Environmental multipliers matrix (impacts per unit of output; stressors × sectors)
- `F_Y::Union{MatrixEntry, Nothing}`: Direct final-demand environmental impacts matrix
  (stressors × final-demand categories, with the same rows as `F` and the same columns
  as `mrio.Y`), or `nothing` when absent. Has no intensity counterpart.

# Constructors
- `EnvironmentalExtension(F, A, F_Y)`
- `EnvironmentalExtension(F, A)` — sets `F_Y = nothing`

# Description
The environmental extension links economic activity to environmental impacts
such as CO2 emissions, water use, land use, etc. The `F` matrix contains
direct industry impacts, `A` contains impact intensities (impacts per dollar of
output), and `F_Y` (when present) contains direct impacts attributed to
final-demand categories such as household fuel combustion.
"""
struct EnvironmentalExtension
    F::MatrixEntry
    A::MatrixEntry
    F_Y::Union{MatrixEntry, Nothing}
end

EnvironmentalExtension(F, A) = EnvironmentalExtension(F, A, nothing)
