function sector_test_mrio(indices::DataFrame)
    n = nrow(indices)
    transactions = MatrixEntry(zeros(n, n), indices, indices)
    final_demand_indices = DataFrame(Category = ["Households"])
    final_demand = MatrixEntry(ones(n, 1), final_demand_indices, indices)
    value_added_indices = DataFrame(Category = ["Value added"])
    value_added = MatrixEntry(ones(1, n), indices, value_added_indices)
    return MRIO(Z = transactions, Y = final_demand, VA = value_added)
end

@testset "Eora and Gloria use the same sector representation" begin
    gloria_indices = DataFrame(
        CountryCode = ["AUT", "AUT", "DEU", "DEU"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"],
    )
    eora_indices = DataFrame(
        CountryCode = ["AUT", "AUT", "DEU", "DEU"],
        Industry = ["01", "02", "01", "02"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"],
    )

    gloria = sector_test_mrio(gloria_indices)
    eora = sector_test_mrio(eora_indices)

    expected = ["Agriculture", "Manufacturing"]
    @test (@inferred sectors(gloria)) == expected
    @test (@inferred sectors(eora)) == expected
    @test sectors(gloria) == sectors(eora)
    @test eltype(sectors(gloria)) === String
    @test eltype(sectors(eora)) === String
    @test sector(gloria) == expected
end

@testset "sectors preserves order and normalizes metadata to strings" begin
    indices = DataFrame(Sector = Any["Services", missing, :Agriculture, "Services"])

    @test sectors(indices) == ["Services", "Agriculture"]
    @test sectors(DataFrame(Industry = ["A", "B", "A"])) == ["A", "B"]
    @test sectors(DataFrame(CountryCode = ["AUT"])) == String[]
end

@testset "filter_sectors(pred, mrio) matches mask form" begin
    indices = DataFrame(
        CountryCode = ["AUT", "AUT", "DEU", "DEU"],
        Sector = ["Agriculture", "Manufacturing", "Agriculture", "Manufacturing"],
    )
    mrio = sector_test_mrio(indices)
    mask = [true, false, true, false]

    by_mask = filter_sectors(mrio, mask)
    by_pred = filter_sectors(row -> row.Sector == "Agriculture", mrio)

    @test by_pred.T.data == by_mask.T.data
    @test by_pred.T.row_indices == by_mask.T.row_indices
    @test by_pred.T.col_indices == by_mask.T.col_indices
    @test by_pred.A.data == by_mask.A.data
    @test by_pred.FD.data == by_mask.FD.data
    @test by_pred.VA.data == by_mask.VA.data
    @test by_pred.X.data == by_mask.X.data
    @test sectors(by_pred) == ["Agriculture"]

    # Strict predicate error propagation through _label_mask
    @test_throws ArgumentError filter_sectors(row -> missing, mrio)
    @test_throws ArgumentError filter_sectors(row -> 1, mrio)
end
