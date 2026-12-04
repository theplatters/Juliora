@testset "Filter Rows Function" begin
    data = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0; 10.0 11.0 12.0]
    row_df = DataFrame(
        Country = ["USA", "CHN", "DEU", "JPN"],
        Region = ["NA", "Asia", "EU", "Asia"],
        GDP = [20000, 14000, 4000, 5000],
        Developed = [true, false, true, true]
    )
    col_df = DataFrame(
        Sector = ["Agr", "Man", "Ser"],
        Share = [0.1, 0.3, 0.6]
    )

    matrix_entry = IO.MatrixEntry(data, col_df, row_df)

    # Test simple country filtering
    usa_filtered = filter_rows(matrix_entry, row -> row.Country == "USA")
    @test size(usa_filtered.data) == (1, 3)
    @test usa_filtered.data == [1.0 2.0 3.0]
    @test usa_filtered.row_indices.Country == ["USA"]

    # Test region filtering
    asia_filtered = filter_rows(matrix_entry, row -> row.Region == "Asia")
    @test size(asia_filtered.data) == (2, 3)
    @test asia_filtered.data == [4.0 5.0 6.0; 10.0 11.0 12.0]
    @test asia_filtered.row_indices.Country == ["CHN", "JPN"]

    # Test multiple condition filtering
    rich_developed = filter_rows(matrix_entry, row -> row.Developed && row.GDP > 10000)
    @test size(rich_developed.data) == (1, 3)  # Only USA
    @test rich_developed.row_indices.Country == ["USA"]

    # Test filtering with list membership
    selected_countries = filter_rows(matrix_entry, row -> row.Country in ["USA", "DEU"])
    @test size(selected_countries.data) == (2, 3)
    @test selected_countries.row_indices.Country == ["USA", "DEU"]

    # Test filtering that returns empty
    no_match = filter_rows(matrix_entry, row -> row.Country == "NONEXISTENT")
    @test size(no_match.data) == (0, 3)
    @test nrow(no_match.row_indices) == 0

    # Test filtering all rows
    all_rows = filter_rows(matrix_entry, row -> true)
    @test size(all_rows.data) == (4, 3)
    @test all_rows.data == data
end

@testset "Filter Columns Function" begin
    data = [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0; 9.0 10.0 11.0 12.0]
    row_df = DataFrame(Country = ["USA", "CHN", "DEU"])
    col_df = DataFrame(
        Sector = ["Agr", "Man", "Ser", "Min"],
        Primary = [true, false, true, true],
        Share = [0.05, 0.3, 0.6, 0.05],
        Tradable = [true, true, false, true]
    )

    matrix_entry = IO.MatrixEntry(data, col_df, row_df)

    # Test simple sector filtering
    agr_filtered = filter_cols(matrix_entry, col -> col.Sector == "Agr")
    @test size(agr_filtered.data) == (3, 1)
    @test agr_filtered.data == [1.0; 5.0; 9.0;;]
    @test agr_filtered.col_indices.Sector == ["Agr"]

    # Test primary sectors filtering
    primary_filtered = filter_cols(matrix_entry, col -> col.Primary)
    @test size(primary_filtered.data) == (3, 3)  # Agr, Ser, Min
    @test primary_filtered.col_indices.Sector == ["Agr", "Ser", "Min"]

    # Test share-based filtering
    major_sectors = filter_cols(matrix_entry, col -> col.Share > 0.1)
    @test size(major_sectors.data) == (3, 2)  # Man, Ser
    @test major_sectors.col_indices.Sector == ["Man", "Ser"]

    # Test complex filtering
    tradable_primary = filter_cols(matrix_entry, col -> col.Tradable && col.Primary)
    @test size(tradable_primary.data) == (3, 2)  # Agr, Min
    @test tradable_primary.col_indices.Sector == ["Agr", "Min"]

    # Test no match
    no_match = filter_cols(matrix_entry, col -> col.Share > 1.0)
    @test size(no_match.data) == (3, 0)
    @test nrow(no_match.col_indices) == 0
end

struct _TestCountryPred
    target::String
end
(p::_TestCountryPred)(row) = row.Country == p.target

@testset "Chained Row and Column Filtering" begin
    @test !isdefined(IO, :filter_matrix)

    data = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0; 10.0 11.0 12.0]
    row_df = DataFrame(
        Country = ["USA", "CHN", "DEU", "JPN"],
        Developed = [true, false, true, true]
    )
    col_df = DataFrame(
        Country = ["USA", "CHN", "DEU"],
        EU = [false, false, true]
    )

    matrix_entry = IO.MatrixEntry(data, col_df, row_df)

    # Test filtering both dimensions via chained Base.filter
    developed_to_eu = filter(
        col -> col.EU,
        filter(row -> row.Developed, matrix_entry; dims = 1);
        dims = 2,
    )
    @test size(developed_to_eu.data) == (3, 1)  # USA, DEU, JPN → DEU
    @test developed_to_eu.data == [3.0; 9.0; 12.0;;]
    @test developed_to_eu.row_indices.Country == ["USA", "DEU", "JPN"]
    @test developed_to_eu.col_indices.Country == ["DEU"]

    # Test specific country-to-country flows
    usa_to_china = filter(
        col -> col.Country == "CHN",
        filter(row -> row.Country == "USA", matrix_entry; dims = 1);
        dims = 2,
    )
    @test size(usa_to_china.data) == (1, 1)
    @test usa_to_china.data[1, 1] == 2.0

    # Test same condition for both dimensions
    same_countries = filter(
        col -> col.Country in ["USA", "DEU"],
        filter(row -> row.Country in ["USA", "DEU"], matrix_entry; dims = 1);
        dims = 2,
    )
    @test size(same_countries.data) == (2, 2)
    @test same_countries.row_indices.Country == ["USA", "DEU"]
    @test same_countries.col_indices.Country == ["USA", "DEU"]

    # Test empty result
    impossible = filter(
        col -> col.Country == "NONE",
        filter(row -> row.Country == "NONE", matrix_entry; dims = 1);
        dims = 2,
    )
    @test size(impossible.data) == (0, 0)
end

@testset "Selection: _label_mask and callable predicates" begin
    row_df = DataFrame(
        Country = ["USA", "CHN", "DEU", "JPN"],
        Population = Union{Int, Missing}[330, missing, 83, 125],
    )
    col_df = DataFrame(Country = ["USA", "CHN"])
    me = IO.MatrixEntry([1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0], col_df, row_df)

    # Type-inferred BitVector mask
    mask = @inferred IO._label_mask(row -> row.Country in ("USA", "DEU"), row_df)
    @test mask isa BitVector
    @test mask == BitVector([true, false, true, false])

    empty_df = DataFrame(Country = String[])
    empty_mask = @inferred IO._label_mask(row -> row.Country == "USA", empty_df)
    @test empty_mask isa BitVector
    @test isempty(empty_mask)

    # Strictness: missing result throws ArgumentError naming row index and value
    err_missing = try
        IO._label_mask(row -> row.Population > 100, row_df)
        nothing
    catch e
        e
    end
    @test err_missing isa ArgumentError
    @test occursin("row 2", err_missing.msg)
    @test occursin("missing", err_missing.msg)

    # Strictness: non-Bool result throws ArgumentError naming row index and value
    err_int = try
        IO._label_mask(row -> row.Country == "USA" ? true : 42, row_df)
        nothing
    catch e
        e
    end
    @test err_int isa ArgumentError
    @test occursin("row 2", err_int.msg)
    @test occursin("42", err_int.msg)

    err_str = try
        IO._label_mask(row -> "yes", row_df)
        nothing
    catch e
        e
    end
    @test err_str isa ArgumentError
    @test occursin("row 1", err_str.msg)
    @test occursin("yes", err_str.msg)

    # Callable struct predicate works in Base.filter, filter_rows, and filter_cols
    pred = _TestCountryPred("CHN")
    @test (@inferred IO._label_mask(pred, row_df)) == BitVector([false, true, false, false])

    fr = filter(pred, me; dims = 1)
    @test size(fr.data) == (1, 2)
    @test fr.row_indices.Country == ["CHN"]
    @test fr.data == [3.0 4.0]

    fc = filter(pred, me; dims = 2)
    @test size(fc.data) == (4, 1)
    @test fc.col_indices.Country == ["CHN"]
    @test fc.data == [2.0; 4.0; 6.0; 8.0;;]

    @test filter_rows(me, pred).data == fr.data
    @test filter_cols(me, pred).data == fc.data
end

@testset "Filtering Edge Cases" begin
    # Test with single row/column
    single_data = reshape([42.0], 1, 1)
    single_row = DataFrame(ID = [1], Name = ["A"])
    single_col = DataFrame(ID = [1], Type = ["X"])

    single_matrix = IO.MatrixEntry(single_data, single_col, single_row)

    # Filter that matches
    match_filter = filter_rows(single_matrix, row -> row.ID == 1)
    @test size(match_filter.data) == (1, 1)
    @test match_filter.data[1, 1] == 42.0

    # Filter that doesn't match
    no_match_filter = filter_rows(single_matrix, row -> row.ID == 999)
    @test size(no_match_filter.data) == (0, 1)

    # Test with missing values in indices
    data_missing = [1.0 2.0; 3.0 4.0]
    row_missing = DataFrame(
        Country = ["USA", "CHN"],
        Population = [330, missing]
    )
    col_df = DataFrame(Sector = ["A", "B"])

    matrix_missing = IO.MatrixEntry(data_missing, col_df, row_missing)

    # Filter handling missing values
    non_missing_pop = filter_rows(matrix_missing, row -> !ismissing(row.Population))
    @test size(non_missing_pop.data) == (1, 2)
    @test non_missing_pop.row_indices.Country == ["USA"]

    # Filter for missing values
    missing_pop = filter_rows(matrix_missing, row -> ismissing(row.Population))
    @test size(missing_pop.data) == (1, 2)
    @test missing_pop.row_indices.Country == ["CHN"]
end

@testset "Filtering Preserves Structure" begin
    data = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    row_df = DataFrame(
        Country = ["USA", "CHN", "DEU"],
        Code = ["US", "CN", "DE"]
    )
    col_df = DataFrame(
        Sector = ["Goods", "Services"],
        ID = [1, 2]
    )

    matrix_entry = IO.MatrixEntry(data, col_df, row_df)

    # Test that filtered result maintains lookup functionality
    filtered = filter_rows(matrix_entry, row -> row.Country != "CHN")

    @test filtered isa IO.MatrixEntry
    @test haskey(filtered.row_lookup, (Country = "USA", Code = "US"))
    @test haskey(filtered.row_lookup, (Country = "DEU", Code = "DE"))
    @test !haskey(filtered.row_lookup, (Country = "CHN", Code = "CN"))

    # Test that indexing works on filtered result
    @test filtered[(Country = "USA", Code = "US"), (Sector = "Goods", ID = 1)] == 1.0
    @test filtered[(Country = "DEU", Code = "DE"), (Sector = "Services", ID = 2)] == 6.0

    # Test error for removed keys
    @test_throws BoundsError filtered[(Country = "CHN", Code = "CN"), (Sector = "Goods", ID = 1)]
end

@testset "Base.filter over AbstractMatrixEntry (Leontief)" begin
    idx = DataFrame(K = ["a", "b"], G = ["x", "y"])
    a = IO.MatrixEntry([0.2 0.1; 0.3 0.2], idx, idx)
    lf = IO.LeontiefFactorization(a)

    # filter extends to AbstractMatrixEntry, materializing a MatrixEntry.
    fr = filter(row -> row.G == "x", lf; dims = 1)
    @test fr isa IO.MatrixEntry
    @test size(fr.data) == (1, 2)
    @test fr.row_indices.K == ["a"]
    @test fr.data ≈ lf.data[[1], :]

    fc = filter(col -> col.G == "y", lf; dims = 2)
    @test fc isa IO.MatrixEntry
    @test size(fc.data) == (2, 1)
    @test fc.col_indices.K == ["b"]

    @test_throws ArgumentError filter(row -> true, lf; dims = 3)
end

@testset "drop over AbstractMatrixEntry (Leontief)" begin
    idx = DataFrame(K = ["a", "b"], G = ["x", "y"])
    a = IO.MatrixEntry([0.2 0.1; 0.3 0.2], idx, idx)
    lf = IO.LeontiefFactorization(a)

    # Non-mutating drop works through the cached inverse.
    d = drop(lf, (G = "x",); dims = 1)
    @test d isa IO.MatrixEntry
    @test size(d.data) == (1, 2)
    @test d.data ≈ lf.data[[2], :]
    @test d.row_indices.K == ["b"]

    @test_throws BoundsError drop(lf, (G = "zzz",); dims = 1)
end

@testset "filter_sectors on MRIO" begin
    # Two-country, two-sector fixture (4 sectors total)
    sector_idx = DataFrame(
        CountryCode = ["USA", "USA", "DEU", "DEU"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"],
    )
    fd_idx = DataFrame(
        CountryCode = ["USA", "DEU"],
        Category = ["Households", "Households"],
    )
    va_idx = DataFrame(
        Category = ["Compensation", "Taxes"],
    )
    stressor_idx = DataFrame(
        Stressor = ["CO2", "Water"],
        Unit = ["kt", "m3"],
    )

    Z_mat = [
        10.0 4.0 2.0 1.0;
        3.0 12.0 1.0 5.0;
        1.0 2.0 8.0 3.0;
        2.0 4.0 2.0 14.0
    ]
    FD_mat = [
        20.0 3.0;
        15.0 4.0;
        2.0 18.0;
        3.0 21.0
    ]
    VA_mat = [
        15.0 10.0 12.0 14.0;
        9.0 9.0 8.0 9.0
    ]
    F_mat = [
        4.0 12.0 3.0 15.0;
        20.0 8.0 16.0 6.0
    ]

    Z = IO.MatrixEntry(Z_mat, sector_idx, sector_idx)
    FD = IO.MatrixEntry(FD_mat, fd_idx, sector_idx)
    VA = IO.MatrixEntry(VA_mat, sector_idx, va_idx)
    F = IO.MatrixEntry(F_mat, sector_idx, stressor_idx)
    F_Y = IO.MatrixEntry([0.5 0.75; 1.5 2.0], fd_idx, stressor_idx)

    mrio = assemble_mrio(; Z = Z, Y = FD, VA = VA, F = F, F_Y = F_Y)
    mrio_no_env = MRIO(; Z = Z, Y = FD, VA = VA)

    mask = [true, false, true, false]
    sub_mask = filter_sectors(mrio, mask)
    sub_bitmask = filter_sectors(mrio, BitVector(mask))
    sub_pred = filter_sectors(r -> r.Sector == "Agriculture", mrio)

    @test sub_mask isa IO.MRIO
    @test sub_bitmask isa IO.MRIO
    @test sub_pred isa IO.MRIO

    # Every field sliced directly from parent (never re-derived)
    @test sub_mask.A.data == mrio.A.data[mask, mask]
    @test sub_mask.A.row_indices == mrio.A.row_indices[mask, :]
    @test sub_mask.A.col_indices == mrio.A.col_indices[mask, :]

    @test sub_mask.T.data == mrio.T.data[mask, mask]
    @test sub_mask.T.row_indices == mrio.T.row_indices[mask, :]
    @test sub_mask.T.col_indices == mrio.T.col_indices[mask, :]

    @test sub_mask.FD.data == mrio.FD.data[mask, :]
    @test sub_mask.FD.row_indices == mrio.FD.row_indices[mask, :]
    @test sub_mask.FD.col_indices == mrio.FD.col_indices

    @test sub_mask.VA.data == mrio.VA.data[:, mask]
    @test sub_mask.VA.row_indices == mrio.VA.row_indices
    @test sub_mask.VA.col_indices == mrio.VA.col_indices[mask, :]

    @test sub_mask.X.data == mrio.X.data[mask]
    @test sub_mask.X.col_indices == mrio.X.col_indices[mask, :]

    # Closed sub-economy leakage identity: X_sub - (rowsum(Z_sub) + rowsum(Y_sub)) == sales to excluded sectors
    gap = sub_mask.X.data .- (sum_rows(sub_mask.T) .+ sum_rows(sub_mask.FD))
    excluded_sales = vec(sum(mrio.T.data[mask, .!mask]; dims = 2))
    @test any(!iszero, gap)
    @test gap ≈ excluded_sales

    # L_sub is lazy until first use and solves (I - A_sub) x = y
    @test sub_mask.L isa IO.LeontiefFactorization
    @test getfield(sub_mask.L, :factorization_cache)[] === nothing
    @test getfield(sub_mask.L, :inverse_cache)[] === nothing
    y_test = [10.0, 25.0]
    x_solved = solve_leontief(sub_mask.L, y_test)
    @test (I - sub_mask.A.data) * x_solved ≈ y_test
    @test sub_mask.L.data ≈ inv(I - sub_mask.A.data)

    # env sliced when present, nothing passed through when absent
    @test sub_mask.env isa IO.EnvironmentalExtension
    @test sub_mask.env.F.data == mrio.env.F.data[:, mask]
    @test sub_mask.env.F.row_indices == mrio.env.F.row_indices
    @test sub_mask.env.F.col_indices == mrio.env.F.col_indices[mask, :]
    @test sub_mask.env.A.data == mrio.env.A.data[:, mask]
    @test sub_mask.env.A.row_indices == mrio.env.A.row_indices
    @test sub_mask.env.A.col_indices == mrio.env.A.col_indices[mask, :]
    @test sub_mask.env.F_Y === mrio.env.F_Y
    @test sub_mask.env.F_Y.col_indices == sub_mask.FD.col_indices
    @test sub_mask.env.F_Y.row_indices == sub_mask.env.F.row_indices

    sub_no_env = filter_sectors(mrio_no_env, mask)
    @test sub_no_env.env === nothing
    @test sub_no_env.A.data == mrio_no_env.A.data[mask, mask]
    @test sub_no_env.T.data == mrio_no_env.T.data[mask, mask]
    @test sub_no_env.X.data == mrio_no_env.X.data[mask]

    # Mask, BitVector mask, and predicate forms produce identical results
    for other in (sub_bitmask, sub_pred)
        @test other.A.data == sub_mask.A.data
        @test other.A.row_indices == sub_mask.A.row_indices
        @test other.A.col_indices == sub_mask.A.col_indices
        @test other.T.data == sub_mask.T.data
        @test other.FD.data == sub_mask.FD.data
        @test other.FD.col_indices == sub_mask.FD.col_indices
        @test other.VA.data == sub_mask.VA.data
        @test other.VA.row_indices == sub_mask.VA.row_indices
        @test other.X.data == sub_mask.X.data
        @test other.X.col_indices == sub_mask.X.col_indices
        @test other.env.F.data == sub_mask.env.F.data
        @test other.env.A.data == sub_mask.env.A.data
        @test solve_leontief(other.L, y_test) ≈ x_solved
    end

    # Single-sector selection stays 1x1 square
    single = filter_sectors(r -> r.CountryCode == "USA" && r.Sector == "Agriculture", mrio)
    @test size(single.T.data) == (1, 1)
    @test size(single.A.data) == (1, 1)
    @test size(single.FD.data) == (1, 2)
    @test size(single.VA.data) == (2, 1)
    @test length(single.X) == 1
    @test size(single.env.F.data) == (2, 1)
    @test single.env.F_Y === mrio.env.F_Y
    @test solve_leontief(single.L, [10.0]) ≈ [10.0 / (1.0 - single.A.data[1, 1])]

    # Error cases: non-square input, empty selection, wrong mask length
    non_square_rows = aggregate(mrio, [:CountryCode]; dims = 1)
    non_square_cols = aggregate(mrio, [:CountryCode]; dims = 2)
    @test_throws ArgumentError filter_sectors(non_square_rows, [true, false])
    @test_throws ArgumentError filter_sectors(r -> r.CountryCode == "USA", non_square_rows)
    @test_throws ArgumentError filter_sectors(non_square_cols, [true, false, true, false])
    @test_throws ArgumentError filter_sectors(r -> r.CountryCode == "USA", non_square_cols)

    @test_throws ArgumentError filter_sectors(mrio, falses(4))
    @test_throws ArgumentError filter_sectors(r -> r.CountryCode == "ZZZ", mrio)

    @test_throws ArgumentError filter_sectors(mrio, [true, false])
    @test_throws ArgumentError filter_sectors(mrio, trues(5))
    @test_throws ArgumentError filter_sectors(mrio, Bool[])
end
