using Test
using Juliora
import Juliora as IO
using DataFrames

@testset "MatrixEntry Groupby and Aggregation" begin
    # Mock data: 4 sectors, 2 countries
    data = [
        1.0 2.0 3.0 4.0;
        5.0 6.0 7.0 8.0;
        9.0 10.0 11.0 12.0;
        13.0 14.0 15.0 16.0
    ]
    row_df = DataFrame(
        Country = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"]
    )
    col_df = DataFrame(
        Country = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"]
    )

    m = IO.MatrixEntry(data, col_df, row_df)

    # 1. Test groupby and aggregate rows (dims=1) by Country
    g_rows = IO.groupby(m, :Country; dims = 1)
    @test g_rows isa IO.GroupedMatrixEntry
    @test g_rows.dims == 1

    m_agg_rows = IO.aggregate(g_rows)
    @test size(m_agg_rows.data) == (2, 4)
    # Group 1 (USA): rows 1 & 2 -> 1+5=6, 2+6=8, 3+7=10, 4+8=12
    # Group 2 (CHN): rows 3 & 4 -> 9+13=22, 10+14=24, 11+15=26, 12+16=28
    @test m_agg_rows.data[1, :] == [6.0, 8.0, 10.0, 12.0]
    @test m_agg_rows.data[2, :] == [22.0, 24.0, 26.0, 28.0]
    @test m_agg_rows.row_indices.Country == ["USA", "CHN"]

    # 2. Test groupby and aggregate columns (dims=2) by Sector
    g_cols = IO.groupby(m, :Sector; dims = 2)
    @test g_cols isa IO.GroupedMatrixEntry
    @test g_cols.dims == 2

    m_agg_cols = IO.aggregate(g_cols)
    @test size(m_agg_cols.data) == (4, 2)
    # Group 1 (Agriculture): cols 1 & 3 -> 1+3=4, 5+7=12, 9+11=20, 13+15=28
    # Group 2 (Manufacturing): cols 2 & 4 -> 2+4=6, 6+8=14, 10+12=22, 14+16=30
    @test m_agg_cols.data[:, 1] == [4.0, 12.0, 20.0, 28.0]
    @test m_agg_cols.data[:, 2] == [6.0, 14.0, 22.0, 30.0]
    @test m_agg_cols.col_indices.Sector == ["Agriculture", "Manufacturing"]
end

@testset "MRIO Aggregation" begin
    # Setup simple MRIO matrices
    sector_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Primary", "Secondary", "Primary", "Secondary"]
    )

    z_data = [
        10.0 2.0 3.0 1.0;
        1.0 15.0 2.0 4.0;
        4.0 1.0 12.0 3.0;
        2.0 3.0 1.0 18.0
    ]
    y_data = [
        5.0 1.0;
        2.0 8.0;
        1.0 3.0;
        4.0 6.0
    ]
    va_data = [
        2.0 3.0 1.0 4.0;
        1.0 1.0 2.0 2.0
    ]

    z_matrix = IO.MatrixEntry(z_data, sector_indices, sector_indices)
    y_matrix = IO.MatrixEntry(y_data, DataFrame(CountryCode = ["USA", "CHN"]), sector_indices)

    va_col_indices = DataFrame(Category = ["Compensation", "Taxes"])
    va_matrix = IO.MatrixEntry(va_data, sector_indices, va_col_indices)

    # Mock environmental data for MRIO env field
    f_data = [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]
    f_indices = DataFrame(Stressor = ["CO2", "Water"], Source = ["Fossil", "Fresh"])
    f_matrix = IO.MatrixEntry(f_data, sector_indices, f_indices)
    a_matrix = IO.MatrixEntry(f_data ./ [10.0, 20.0, 30.0, 40.0]', sector_indices, f_indices)
    env = EnvironmentalExtension(f_matrix, a_matrix)

    mrio = MRIO(
        z_matrix, # A
        z_matrix, # T
        va_matrix, # VA
        y_matrix, # FD
        IO.LeontiefFactorization(z_matrix), # L
        SeriesEntry([10.0, 20.0, 30.0, 40.0], sector_indices), # X
        env # env
    )

    # Aggregate by Sector (dims=1)
    mrio_agg_sector = IO.aggregate(mrio, :Sector; dims = 1)
    @test mrio_agg_sector isa MRIO

    # The row dimension of T should now be 2 (Primary and Secondary)
    @test size(mrio_agg_sector.T.data, 1) == 2
    @test mrio_agg_sector.T.row_indices.Sector == ["Primary", "Secondary"]

    # Aggregate by Country (dims=1)
    mrio_agg_country = IO.aggregate(mrio, :CountryCode; dims = 1)
    @test mrio_agg_country isa MRIO
    @test size(mrio_agg_country.T.data, 1) == 2
    @test mrio_agg_country.T.row_indices.CountryCode == ["USA", "CHN"]
end

@testset "MRIO Aggregation Cols Normalization (Symbol and Vector)" begin
    sector_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Primary", "Secondary", "Primary", "Secondary"]
    )
    z_data = [
        10.0 2.0 3.0 1.0;
        1.0 15.0 2.0 4.0;
        4.0 1.0 12.0 3.0;
        2.0 3.0 1.0 18.0
    ]
    y_data = [
        5.0 1.0;
        2.0 8.0;
        1.0 3.0;
        4.0 6.0
    ]
    va_data = [
        2.0 3.0 1.0 4.0;
        1.0 1.0 2.0 2.0
    ]
    z_matrix = IO.MatrixEntry(z_data, sector_indices, sector_indices)
    y_matrix = IO.MatrixEntry(y_data, DataFrame(CountryCode = ["USA", "CHN"]), sector_indices)
    va_col_indices = DataFrame(Category = ["Compensation", "Taxes"])
    va_matrix = IO.MatrixEntry(va_data, sector_indices, va_col_indices)
    f_data = [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]
    f_indices = DataFrame(Stressor = ["CO2", "Water"], Source = ["Fossil", "Fresh"])
    f_matrix = IO.MatrixEntry(f_data, sector_indices, f_indices)
    a_matrix = IO.MatrixEntry(f_data ./ [10.0, 20.0, 30.0, 40.0]', sector_indices, f_indices)
    env = EnvironmentalExtension(f_matrix, a_matrix)
    mrio = MRIO(
        z_matrix,
        z_matrix,
        va_matrix,
        y_matrix,
        IO.LeontiefFactorization(z_matrix),
        SeriesEntry([10.0, 20.0, 30.0, 40.0], sector_indices),
        env
    )

    # Symbol and Vector{Symbol} agree for dims=1
    agg_sym_1 = IO.aggregate(mrio, :Sector; dims = 1)
    agg_vec_1 = IO.aggregate(mrio, [:Sector]; dims = 1)
    @test agg_sym_1.T.data == agg_vec_1.T.data
    @test size(agg_sym_1.T.data, 1) == 2
    @test agg_sym_1.T.row_indices.Sector == ["Primary", "Secondary"]
    # dims=1 on this fixture is non-square (2x4): L must be nothing, env kept
    @test agg_sym_1.L === nothing
    @test agg_sym_1.env isa EnvironmentalExtension
    @test agg_sym_1.env.F.data == f_data

    # Symbol and Vector{Symbol} agree for dims=2
    agg_sym_2 = IO.aggregate(mrio, :Sector; dims = 2)
    agg_vec_2 = IO.aggregate(mrio, [:Sector]; dims = 2)
    @test agg_sym_2.T.data == agg_vec_2.T.data
    @test size(agg_sym_2.T.data, 2) == 2
    @test agg_sym_2.T.col_indices.Sector == ["Primary", "Secondary"]
    # dims=2 aggregates env columns as well
    @test size(agg_sym_2.env.F.data, 2) == 2

    # Multi-column vector grouping works for both dims
    agg_multi_1 = IO.aggregate(mrio, [:CountryCode, :Sector]; dims = 1)
    @test size(agg_multi_1.T.data, 1) == 4
    agg_multi_2 = IO.aggregate(mrio, [:CountryCode, :Sector]; dims = 2)
    @test size(agg_multi_2.T.data, 2) == 4

    # dims=1 aggregation values: Primary rows (USA_Primary + CHN_Primary)
    @test agg_sym_1.T.data[1, :] ≈ [14.0, 3.0, 15.0, 4.0]
end

@testset "MRIO Aggregation Without Environmental Extension" begin
    sector_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Primary", "Secondary", "Primary", "Secondary"]
    )
    z = IO.MatrixEntry(
        [10.0 2.0 3.0 1.0; 1.0 15.0 2.0 4.0; 4.0 1.0 12.0 3.0; 2.0 3.0 1.0 18.0],
        sector_indices,
        sector_indices
    )
    y = IO.MatrixEntry(
        [5.0 1.0; 2.0 8.0; 1.0 3.0; 4.0 6.0],
        DataFrame(CountryCode = ["USA", "CHN"]),
        sector_indices
    )
    va = IO.MatrixEntry(
        [2.0 3.0 1.0 4.0; 1.0 1.0 2.0 2.0],
        sector_indices,
        DataFrame(Category = ["Compensation", "Taxes"])
    )
    m = MRIO(Z = z, Y = y, VA = va)
    @test m.env === nothing

    agg1 = IO.aggregate(m, :Sector; dims = 1)
    @test agg1 isa MRIO
    @test agg1.env === nothing
    @test size(agg1.T.data, 1) == 2
    @test agg1.VA.data == va.data
    @test agg1.X.data == m.X.data
    @test agg1.L === nothing  # 2x4 non-square

    agg2 = IO.aggregate(m, :CountryCode; dims = 2)
    @test agg2.env === nothing
    @test size(agg2.T.data, 2) == 2
    @test agg2.VA.data ≈ [5.0 5.0; 2.0 4.0]
    @test agg2.L === nothing  # 4x2 non-square

    # Chaining dims=1 and dims=2 on the same grouping yields a valid square MRIO with lazy L
    agg_sq = IO.aggregate(agg2, :CountryCode; dims = 1)
    @test size(agg_sq.T.data) == (2, 2)
    @test agg_sq.X.data ≈ [sum(m.X.data[1:2]), sum(m.X.data[3:4])]
    @test agg_sq.A.data ≈ agg_sq.T.data ./ agg_sq.X.data'
    @test agg_sq.L isa IO.LeontiefFactorization
    @test agg_sq.L.factorization_cache[] === nothing
    @test solve_leontief(agg_sq.L, [1.0, 2.0]) ≈ (I - agg_sq.A.data) \ [1.0, 2.0]
end

@testset "MRIO Aggregation via Assembly Module (zero-output rule and removed agg_func)" begin
    sector_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Primary", "Secondary", "Primary", "Secondary"],
    )
    # CHN Secondary (col 4) has zero total output; CHN Primary (col 3) is active.
    z_data = [
        10.0 2.0 3.0 5.0;
        1.0 15.0 2.0 6.0;
        4.0 1.0 12.0 7.0;
        0.0 0.0 0.0 0.0
    ]
    y_data = [
        5.0 1.0;
        2.0 8.0;
        1.0 3.0;
        0.0 0.0
    ]
    va_data = [
        2.0 3.0 1.0 0.0;
        1.0 1.0 2.0 0.0
    ]
    f_data = [
        1.0 2.0 3.0 9.0;
        5.0 6.0 7.0 11.0
    ]
    z = IO.MatrixEntry(z_data, sector_indices, sector_indices)
    y = IO.MatrixEntry(y_data, DataFrame(CountryCode = ["USA", "CHN"]), sector_indices)
    va = IO.MatrixEntry(va_data, sector_indices, DataFrame(Category = ["Compensation", "Taxes"]))
    f = IO.MatrixEntry(f_data, sector_indices, DataFrame(Stressor = ["CO2", "Water"], Source = ["Fossil", "Fresh"]))

    m = @test_logs (:warn, r"1 of 4 sectors have zero total output") assemble_mrio(; Z = z, Y = y, VA = va, F = f)

    # Zero-output column 4 propagates through dims=1 aggregation -> A and env.A col 4 are 0 with one warning
    agg_zero = @test_logs (:warn, r"1 of 4 sectors have zero total output") IO.aggregate(m, :CountryCode; dims = 1)
    @test agg_zero.L === nothing
    @test agg_zero.X.data == m.X.data
    @test agg_zero.A.data[:, 4] == [0.0, 0.0]
    @test agg_zero.env.A.data[:, 4] == [0.0, 0.0]
    @test agg_zero.A.data[:, 1:3] ≈ agg_zero.T.data[:, 1:3] ./ m.X.data[1:3]'
    @test agg_zero.env.A.data[:, 1:3] ≈ agg_zero.env.F.data[:, 1:3] ./ m.X.data[1:3]'

    # agg_func keyword is removed from aggregate(::MRIO, ...), while GroupedMatrixEntry still accepts arbitrary functions
    @test_throws MethodError IO.aggregate(m, :CountryCode; dims = 1, agg_func = sum)
    gm = IO.groupby(z, :CountryCode; dims = 1)
    @test size(IO.aggregate(gm, maximum).data) == (2, 4)
end

@testset "MRIO Aggregation with Final-Demand Satellite F_Y" begin
    sector_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Sector = ["Primary", "Secondary", "Primary", "Secondary"],
    )
    fd_indices = DataFrame(
        CountryCode = ["USA", "USA", "CHN", "CHN"],
        Category = ["Households", "Government", "Households", "Government"],
    )
    va_indices = DataFrame(Category = ["Compensation", "Taxes"])
    sat_indices = DataFrame(Stressor = ["CO2", "Water"], Source = ["Fossil", "Fresh"])

    z = IO.MatrixEntry(
        [
            10.0 2.0 3.0 1.0;
            1.0 15.0 2.0 4.0;
            4.0 1.0 12.0 3.0;
            2.0 3.0 1.0 18.0
        ],
        sector_indices,
        sector_indices,
    )
    y = IO.MatrixEntry(
        [
            5.0 2.0 1.0 0.5;
            2.0 1.0 8.0 2.0;
            1.0 0.5 3.0 1.5;
            4.0 1.5 6.0 2.5
        ],
        fd_indices,
        sector_indices,
    )
    va = IO.MatrixEntry(
        [2.0 3.0 1.0 4.0; 1.0 1.0 2.0 2.0],
        sector_indices,
        va_indices,
    )
    f = IO.MatrixEntry(
        [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0],
        sector_indices,
        sat_indices,
    )
    f_y = IO.MatrixEntry(
        [0.5 1.5 2.0 3.0; 10.0 20.0 30.0 40.0],
        fd_indices,
        sat_indices,
    )

    mrio = assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = f_y)

    # dims = 1 leaves F_Y unchanged; invariant holds
    agg1 = IO.aggregate(mrio, :Sector; dims = 1)
    @test agg1.env.F_Y !== nothing
    @test agg1.env.F_Y.data == f_y.data
    @test size(agg1.env.F_Y.data, 2) == size(agg1.Y.data, 2)
    @test agg1.env.F_Y.col_indices == agg1.Y.col_indices
    @test agg1.env.F_Y.row_indices == agg1.env.F.row_indices

    # dims = 2 by :CountryCode (present in Y.col_indices) groups F_Y like Y; invariant holds
    agg2_cc = IO.aggregate(mrio, :CountryCode; dims = 2)
    @test agg2_cc.env.F_Y !== nothing
    @test size(agg2_cc.env.F_Y.data) == (2, 2)
    @test agg2_cc.env.F_Y.data ≈ [2.0 5.0; 30.0 70.0]
    @test size(agg2_cc.env.F_Y.data, 2) == size(agg2_cc.Y.data, 2)
    @test agg2_cc.env.F_Y.col_indices == agg2_cc.Y.col_indices
    @test agg2_cc.env.F_Y.row_indices == agg2_cc.env.F.row_indices

    # dims = 2 by :Sector (absent from Y.col_indices) leaves F_Y unchanged; invariant holds
    agg2_sec = IO.aggregate(mrio, :Sector; dims = 2)
    @test agg2_sec.env.F_Y !== nothing
    @test agg2_sec.env.F_Y.data == f_y.data
    @test size(agg2_sec.env.F_Y.data, 2) == size(agg2_sec.Y.data, 2)
    @test agg2_sec.env.F_Y.col_indices == agg2_sec.Y.col_indices
    @test agg2_sec.env.F_Y.row_indices == agg2_sec.env.F.row_indices

    # When F_Y is nothing, aggregation keeps it nothing
    mrio_no_fy = assemble_mrio(; Z = z, Y = y, VA = va, F = f)
    @test IO.aggregate(mrio_no_fy, :Sector; dims = 1).env.F_Y === nothing
    @test IO.aggregate(mrio_no_fy, :CountryCode; dims = 2).env.F_Y === nothing
    @test IO.aggregate(mrio_no_fy, :Sector; dims = 2).env.F_Y === nothing
end
