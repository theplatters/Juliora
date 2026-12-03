using Test
using Juliora
import Juliora as IO
using DataFrames
using LinearAlgebra
using Statistics
using TidierData

# Test groups, selectable by name:
#
#   Pkg.test()                                   # every default group
#   Pkg.test(test_args = ["graphs", "gloria"])   # only these groups
#   Pkg.test(test_args = ["realdata"])           # opt-in groups must be named
#
# `JULIORA_TEST_GROUPS="graphs gloria"` does the same when test_args cannot be
# passed (e.g. from an editor's test runner).
const TEST_GROUPS = [
    "matrixentry" => ("MatrixEntry Tests", "test_matrixentry.jl"),
    "seriesentry" => ("SeriesEntry Tests", "test_seriesentry.jl"),
    "leontief" => ("Leontief Factorization Tests", "test_leontief_factorization.jl"),
    "assembly" => ("MRIO Assembly Tests", "test_assembly.jl"),
    "boolean_indexing" => ("Boolean Indexing Tests", "test_boolean_indexing.jl"),
    "filtering" => ("Filtering Tests", "test_filtering.jl"),
    "environmental" => ("Environmental Extension Tests", "test_environmental_extension.jl"),
    "eora" => ("Eora Database Tests", "test_eora.jl"),
    "analysis" => ("Analysis Functions Tests", "test_analysis_functions.jl"),
    "sectors" => ("Sector Helper Tests", "test_sectors.jl"),
    "gloria" => ("Gloria Parser Tests", "test_gloria.jl"),
    "aggregation" => ("Aggregation Tests", "test_aggregation.jl"),
    "graphs" => ("Graph Extension Tests", "test_graphs.jl"),
    "tidier" => ("Tidier.jl Integration Tests", "test_tidier_integrations.jl"),
    # Opt-in: parses the full GLORIA release from data/GLORIA (~37 GB).
    "realdata" => ("Gloria Real-Data Tests", "test_gloria_realdata.jl"),
]
const OPT_IN_GROUPS = Set(["realdata"])

function selected_groups(args)
    known = first.(TEST_GROUPS)
    requested = isempty(args) ? split(get(ENV, "JULIORA_TEST_GROUPS", "")) : args
    isempty(requested) && return filter(!in(OPT_IN_GROUPS), known)
    unknown = setdiff(requested, known)
    isempty(unknown) ||
        error("Unknown test group(s) $(join(unknown, ", ")). Known: $(join(known, ", "))")
    return filter(in(requested), known)
end

const RUN = selected_groups(ARGS)

@testset "Juliora.jl" begin
    for (name, (label, file)) in TEST_GROUPS
        name in RUN || continue
        @testset "$label" begin
            include(file)
        end
    end
end
