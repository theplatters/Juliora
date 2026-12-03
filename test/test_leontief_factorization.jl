@testset "solve_leontief" begin
    indices = DataFrame(CountryCode = ["AUT", "DEU"], Sector = ["A", "B"])
    coefficients = [0.2 0.1; 0.3 0.2]
    entry = MatrixEntry(coefficients, indices, indices)
    factorization = IO.LeontiefFactorization(entry)

    # Not factored until first use
    @test factorization.factorization_cache[] === nothing

    vector_demand = [10.0, 20.0]
    expected_vector = (I - coefficients) \ vector_demand
    @test solve_leontief(factorization, vector_demand) ≈ expected_vector
    @test solve_leontief(factorization, vector_demand) isa Vector{Float64}
    @test factorization.factorization_cache[] !== nothing

    matrix_demand = [10 2; 20 4]
    expected_matrix = (I - coefficients) \ matrix_demand
    @test solve_leontief(factorization, matrix_demand) ≈ expected_matrix
    @test size(solve_leontief(factorization, matrix_demand)) == size(matrix_demand)

    @test_throws DimensionMismatch solve_leontief(factorization, ones(3))
    @test_throws MethodError solve_leontief(factorization, ["10", "20"])
end

@testset "row and column sums" begin
    values = [1 2 3; 4 5 6]

    @test sum_rows(values) == [6, 15]
    @test sum_cols(values) == [5, 7, 9]
    @test sum_rows(zeros(0, 3)) == Float64[]
    @test sum_cols(zeros(2, 0)) == Float64[]

    @test_throws MethodError sum_rows(["a" "b"])
    @test_throws MethodError sum_cols(["a" "b"])
end

@testset "Leontief lazy factorization and inverse cache" begin
    indices = DataFrame(CountryCode = ["AUT", "DEU"], Sector = ["A", "B"])
    coefficients = [0.2 0.1; 0.3 0.2]
    entry = MatrixEntry(coefficients, indices, indices)
    factorization = IO.LeontiefFactorization(entry)

    # Starts with both caches empty.
    @test factorization.factorization_cache[] === nothing
    @test factorization.inverse_cache[] === nothing

    # First access to .data triggers factorization and materializes F\I; later
    # accesses return the identical matrix object.
    d1 = factorization.data
    @test factorization.factorization_cache[] !== nothing
    @test d1 ≈ (I - coefficients) \ Matrix{Float64}(I, 2, 2)
    @test factorization.data === d1
    @test factorization.data === d1

    # Labeled accessors route through the cached matrix.
    @test factorization[(CountryCode = "AUT", Sector = "A"), (CountryCode = "AUT", Sector = "A")] ≈ d1[1, 1]
    @test factorization.data === d1

    # Direct 3-arg construction from A also factors lazily and caches.
    lf2 = IO.LeontiefFactorization(coefficients, indices, indices)
    @test lf2.factorization_cache[] === nothing
    @test lf2.data ≈ d1
    @test lf2.data === lf2.data

    # Non-square A is rejected at construction.
    @test_throws DimensionMismatch IO.LeontiefFactorization(zeros(2, 3), DataFrame(K = ["a", "b", "c"]), indices)
end

@testset "Leontief lazy factorization under concurrent tasks" begin
    n = 64
    idx = DataFrame(Sector = ["S$i" for i in 1:n])
    A = fill(0.005, n, n)
    lf = IO.LeontiefFactorization(MatrixEntry(A, idx, idx))
    @test lf.factorization_cache[] === nothing

    rhs = ones(n)
    expected = (I - A) \ rhs
    n_tasks = 8
    start = Base.Event()
    tasks = [
        Threads.@spawn begin
                wait(start)
                f = lf.factorization
                sol = solve_leontief(lf, rhs)
                (f, sol)
            end
            for _ in 1:n_tasks
    ]
    notify(start)
    results = fetch.(tasks)

    first_f = results[1][1]
    @test lf.factorization_cache[] === first_f
    for (f, sol) in results
        @test f === first_f
        @test sol ≈ expected
    end
end

@testset "Leontief sum_rows/sum_cols" begin
    indices = DataFrame(CountryCode = ["AUT", "DEU"], Sector = ["A", "B"])
    coefficients = [0.2 0.1; 0.3 0.2]
    entry = MatrixEntry(coefficients, indices, indices)
    factorization = IO.LeontiefFactorization(entry)

    @test sum_rows(factorization) ≈ vec(sum(factorization.data; dims = 2))
    @test sum_cols(factorization) ≈ vec(sum(factorization.data; dims = 1))
    @test sum_rows(factorization) isa Vector{Float64}
    @test sum_cols(factorization) isa Vector{Float64}
end
