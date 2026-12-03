# Opt-in: parses the full GLORIA 2019 release (~37 GB, minutes of runtime).
# Run with `Pkg.test(test_args = ["realdata"])`; see test/runtests.jl.
using Test
using Juliora
import Juliora.Parser as P

@testset "Gloria real-data integration" begin
    parent_path = "data/GLORIA"
    if !isdir(joinpath(parent_path, "2019"))
        parent_path = joinpath(dirname(dirname(pathof(Juliora))), "data", "GLORIA")
    end
    year = 2019
    version = 60
    year_path = joinpath(parent_path, string(year))

    if isdir(year_path)
        @test P.GloriaSource(parent_path; year = year, version = version) ==
            P.GloriaSource(year_path; year = year, version = version)

        mrio = Juliora.Gloria(year_path, version, year)

        @test mrio isa Juliora.MRIO
        @test mrio.A isa Juliora.MatrixEntry
        @test mrio.T isa Juliora.MatrixEntry
        @test mrio.VA isa Juliora.MatrixEntry
        @test mrio.FD isa Juliora.MatrixEntry
        @test mrio.L isa Juliora.LeontiefFactorization
        @test mrio.X isa Juliora.SeriesEntry
        @test mrio.env isa Juliora.EnvironmentalExtension

        # Verify dimensions for 164 regions (1 clean empty country removed -> 163 regions remaining), 120 sectors, 6 fd categories, 6 va categories
        # The intermediate matrices after constructing symmetric IOT should be (163 * 120) x (163 * 120) = 19560 x 19560
        @test size(mrio.T.data) == (19560, 19560)
        @test size(mrio.A.data) == (19560, 19560)
        @test size(mrio.FD.data) == (19560, 978) # 163 * 6 = 978 final demand columns
        @test size(mrio.VA.data) == (978, 19560) # 163 * 6 = 978 value added rows
        @test length(mrio.X.data) == 19560

        # Verify EnvironmentalExtension has filled matrices
        @test size(mrio.env.F.data) == (6130, 19560)
        @test size(mrio.env.A.data) == (6130, 19560)
    else
        @warn "GLORIA real-data test skipped: no data at $year_path"
    end
end
