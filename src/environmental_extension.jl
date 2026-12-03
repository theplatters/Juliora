"""
    EnvironmentalExtension

Structure containing environmental impact data for input-output analysis.

# Fields
- `F::MatrixEntry`: Direct environmental impacts matrix (absolute impacts)
- `A::MatrixEntry`: Environmental multipliers matrix (impacts per unit of output)

# Description
The environmental extension links economic activity to environmental impacts
such as CO2 emissions, water use, land use, etc. The `F` matrix contains
direct impacts while `A` contains impact intensities (impacts per dollar of output).
"""
struct EnvironmentalExtension
    F::MatrixEntry
    A::MatrixEntry
end
