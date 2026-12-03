@testset "MRIO Assembly" begin
    sec_idx = DataFrame(CountryCode = ["USA", "CHN"], Sector = ["Agr", "Man"])
    fd_idx = DataFrame(CountryCode = ["USA", "CHN"])
    va_idx = DataFrame(Category = ["Compensation"])
    sat_idx = DataFrame(Stressor = ["CO2", "Water"], Source = ["Fossil", "Fresh"])

    @testset "square assembly derives X, A, env.A, and lazy L" begin
        z = MatrixEntry([10.0 2.0; 3.0 15.0], sec_idx, sec_idx)
        y = MatrixEntry([5.0 1.0; 2.0 8.0], fd_idx, sec_idx)
        va = MatrixEntry([2.0 3.0], sec_idx, va_idx)
        f = MatrixEntry([9.0 14.0; 18.0 28.0], sec_idx, sat_idx)

        m = @test_logs assemble_mrio(; Z = z, Y = y, VA = va, F = f)
        @test m isa MRIO
        @test m.X.data ≈ [18.0, 28.0]
        @test m.A.data ≈ [10.0 / 18.0 2.0 / 28.0; 3.0 / 18.0 15.0 / 28.0]
        @test m.env isa EnvironmentalExtension
        @test m.env.F === f
        @test m.env.F_Y === nothing
        @test m.env.A.data ≈ [9.0 / 18.0 14.0 / 28.0; 18.0 / 18.0 28.0 / 28.0]

        # Lazy L: not factored until used
        @test m.L isa Juliora.LeontiefFactorization
        @test m.L.factorization_cache[] === nothing
        @test m.L.inverse_cache[] === nothing

        sol = solve_leontief(m.L, [1.0, 2.0])
        @test m.L.factorization_cache[] !== nothing
        @test m.L.inverse_cache[] === nothing
        @test sol ≈ (I - m.A.data) \ [1.0, 2.0]
    end

    @testset "zero-output sectors set A and env.A columns to 0 with one warning" begin
        z = MatrixEntry([10.0 2.0; 0.0 0.0], sec_idx, sec_idx)
        y = MatrixEntry([5.0 3.0; 0.0 0.0], fd_idx, sec_idx)
        va = MatrixEntry([2.0 0.0], sec_idx, va_idx)
        f = MatrixEntry([9.0 7.0; 18.0 11.0], sec_idx, sat_idx)

        m = @test_logs (:warn, r"1 of 2 sectors have zero total output") assemble_mrio(; Z = z, Y = y, VA = va, F = f)
        @test m.X.data == [20.0, 0.0]
        @test m.A.data[:, 1] ≈ [0.5, 0.0]
        @test m.A.data[:, 2] == [0.0, 0.0]
        @test m.env.A.data[:, 1] ≈ [0.45, 0.9]
        @test m.env.A.data[:, 2] == [0.0, 0.0]
        @test !any(isnan, m.A.data)
        @test !any(isinf, m.A.data)
        @test !any(isnan, m.env.A.data)
        @test !any(isinf, m.env.A.data)
        # L still solves cleanly when a zero-output column is zeroed in A
        @test solve_leontief(m.L, [1.0, 1.0]) ≈ (I - m.A.data) \ [1.0, 1.0]
    end

    @testset "non-square assembly requires X and sets L = nothing" begin
        col_idx = DataFrame(CountryCode = ["USA", "CHN", "DEU"])
        z = MatrixEntry([10.0 2.0 3.0; 4.0 5.0 6.0], col_idx, sec_idx)
        y = MatrixEntry(reshape([5.0, 6.0], 2, 1), DataFrame(Category = ["HH"]), sec_idx)
        va = MatrixEntry([2.0 3.0 1.0], col_idx, va_idx)
        f = MatrixEntry([20.0 10.0 6.0], col_idx, DataFrame(Stressor = ["CO2"], Source = ["Fossil"]))

        @test_throws ArgumentError assemble_mrio(; Z = z, Y = y, VA = va)
        @test_throws ArgumentError assemble_mrio(; Z = z, Y = y, VA = va, F = f)
        @test_throws ArgumentError MRIO(; Z = z, Y = y, VA = va)

        # Wrong X length throws DimensionMismatch
        @test_throws DimensionMismatch assemble_mrio(; Z = z, Y = y, VA = va, X = [10.0, 20.0])
        @test_throws DimensionMismatch MRIO(; Z = z, Y = y, VA = va, X = SeriesEntry([10.0, 20.0], sec_idx))

        # Vector X
        x_vec = [20.0, 10.0, 0.0]
        m_vec = @test_logs (:warn, r"1 of 3 sectors have zero total output") assemble_mrio(;
            Z = z, Y = y, VA = va, F = f, X = x_vec
        )
        @test m_vec.L === nothing
        @test m_vec.X.data == [20.0, 10.0, 0.0]
        @test m_vec.X.data !== x_vec # non-mutating path does not alias caller's vector
        @test m_vec.A.data ≈ [0.5 0.2 0.0; 0.2 0.5 0.0]
        @test m_vec.env.A.data ≈ [1.0 1.0 0.0]

        # SeriesEntry X via MRIO keyword constructor
        x_ser = SeriesEntry([20.0, 10.0, 30.0], col_idx)
        m_ser = @test_logs MRIO(; Z = z, Y = y, VA = va, X = x_ser)
        @test m_ser.L === nothing
        @test m_ser.env === nothing
        @test m_ser.X.data == [20.0, 10.0, 30.0]
        @test m_ser.X.data !== x_ser.data
        @test m_ser.A.data ≈ [0.5 0.2 0.1; 0.2 0.5 0.2]
    end

    @testset "final-demand satellite F_Y assembly and validation" begin
        z = MatrixEntry([10.0 2.0; 3.0 15.0], sec_idx, sec_idx)
        y = MatrixEntry([5.0 1.0; 2.0 8.0], fd_idx, sec_idx)
        va = MatrixEntry([2.0 3.0], sec_idx, va_idx)
        f = MatrixEntry([9.0 14.0; 18.0 28.0], sec_idx, sat_idx)
        f_y_raw = [1.5 2.5; 3.5 4.5]
        f_y = MatrixEntry(copy(f_y_raw), fd_idx, sat_idx)

        m = @test_logs assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = f_y)
        @test m.env isa EnvironmentalExtension
        @test m.env.F === f
        @test m.env.F_Y === f_y
        @test m.env.F_Y.data == f_y_raw
        @test size(m.env.F_Y.data, 2) == size(m.Y.data, 2)
        @test m.env.F_Y.col_indices == m.Y.col_indices

        # Zero-output sector does not divide or zero F_Y
        z_zero = MatrixEntry([10.0 2.0; 0.0 0.0], sec_idx, sec_idx)
        y_zero = MatrixEntry([5.0 3.0; 0.0 0.0], fd_idx, sec_idx)
        m_zero = @test_logs (:warn, r"1 of 2 sectors have zero total output") assemble_mrio(;
            Z = z_zero, Y = y_zero, VA = va, F = f, F_Y = f_y
        )
        @test m_zero.env.F_Y === f_y
        @test m_zero.env.F_Y.data == f_y_raw

        # Error: F_Y without F
        @test_throws ArgumentError assemble_mrio(; Z = z, Y = y, VA = va, F_Y = f_y)

        # Error: stressor row-count mismatch with F
        f_y_bad_rows = MatrixEntry([1.0 2.0], fd_idx, DataFrame(Stressor = ["CO2"], Source = ["Fossil"]))
        @test_throws DimensionMismatch assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = f_y_bad_rows)

        # Error: stressor label mismatch with F
        sat_swapped = DataFrame(Stressor = ["Water", "CO2"], Source = ["Fresh", "Fossil"])
        f_y_bad_labels = MatrixEntry(copy(f_y_raw), fd_idx, sat_swapped)
        @test_throws ArgumentError assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = f_y_bad_labels)

        # Error: column-count mismatch with Y
        f_y_bad_cols = MatrixEntry(
            [1.0 2.0 3.0; 4.0 5.0 6.0],
            DataFrame(CountryCode = ["USA", "CHN", "DEU"]),
            sat_idx,
        )
        @test_throws DimensionMismatch assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = f_y_bad_cols)

        # Invalid type for F_Y
        @test_throws MethodError assemble_mrio(; Z = z, Y = y, VA = va, F = f, F_Y = "bad")
    end

    @testset "dimension validation" begin
        z = MatrixEntry([10.0 2.0; 3.0 15.0], sec_idx, sec_idx)
        y = MatrixEntry([5.0 1.0; 2.0 8.0], fd_idx, sec_idx)
        va = MatrixEntry([2.0 3.0], sec_idx, va_idx)
        f_bad = MatrixEntry([1.0 2.0 3.0], DataFrame(CountryCode = ["A", "B", "C"]), DataFrame(Stressor = ["CO2"]))
        @test_throws DimensionMismatch assemble_mrio(; Z = z, Y = y, VA = va, F = f_bad)
    end

    @testset "buffer ownership: assemble_mrio vs assemble_mrio!" begin
        z_raw = [10.0 2.0; 3.0 15.0]
        y_raw = [5.0 1.0; 2.0 8.0]
        va_raw = [2.0 3.0]
        f_raw = [9.0 14.0; 18.0 28.0]
        z_snap = copy(z_raw)
        y_snap = copy(y_raw)
        va_snap = copy(va_raw)
        f_snap = copy(f_raw)

        z = MatrixEntry(z_raw, sec_idx, sec_idx)
        y = MatrixEntry(y_raw, fd_idx, sec_idx)
        va = MatrixEntry(va_raw, sec_idx, va_idx)
        f = MatrixEntry(f_raw, sec_idx, sat_idx)

        m_pub = assemble_mrio(; Z = z, Y = y, VA = va, F = f)
        @test z_raw == z_snap
        @test y_raw == y_snap
        @test va_raw == va_snap
        @test f_raw == f_snap
        @test m_pub.A.data !== z_raw

        # assemble_mrio! writes directly into caller-supplied buffers
        A_buf = fill(-1.0, 2, 2)
        env_A_buf = fill(-1.0, 2, 2)
        x_buf = fill(-1.0, 2)
        m_mut = Juliora.assemble_mrio!(;
            Z = z, Y = y, VA = va, F = f,
            A_buf = A_buf, env_A_buf = env_A_buf, x_buf = x_buf,
        )
        @test m_mut.A.data === A_buf
        @test m_mut.env.A.data === env_A_buf
        @test m_mut.X.data === x_buf
        @test m_mut.A.data ≈ m_pub.A.data
        @test m_mut.env.A.data ≈ m_pub.env.A.data
        @test m_mut.X.data ≈ m_pub.X.data

        # Mismatched buffer sizes throw DimensionMismatch
        @test_throws DimensionMismatch Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, A_buf = zeros(3, 3))
        @test_throws DimensionMismatch Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, F = f, env_A_buf = zeros(1, 2))
        @test_throws DimensionMismatch Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, x_buf = zeros(3))

        # assemble_mrio! takes ownership of Vector{Float64} and SeriesEntry{Vector{Float64}} without copying
        x_f64 = [18.0, 28.0]
        m_own_vec = Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, X = x_f64)
        @test m_own_vec.X.data === x_f64

        x_se_f64 = SeriesEntry([18.0, 28.0], sec_idx)
        m_own_se = Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, X = x_se_f64)
        @test m_own_se.X === x_se_f64
        @test m_own_se.X.data === x_se_f64.data

        # Non-Float64 Real vectors and SeriesEntries convert cleanly to Vector{Float64}
        m_int_vec = @inferred assemble_mrio(; Z = z, Y = y, VA = va, X = [18, 28])
        @test m_int_vec.X.data isa Vector{Float64}
        @test m_int_vec.X.data == [18.0, 28.0]

        m_int_se = @inferred assemble_mrio(; Z = z, Y = y, VA = va, X = SeriesEntry([18, 28], sec_idx))
        @test m_int_se.X.data isa Vector{Float64}
        @test m_int_se.X.data == [18.0, 28.0]

        m_mut_int_se = @inferred Juliora.assemble_mrio!(; Z = z, Y = y, VA = va, X = SeriesEntry([18, 28], sec_idx))
        @test m_mut_int_se.X.data isa Vector{Float64}
        @test m_mut_int_se.X.data == [18.0, 28.0]

        # Dispatch helpers are type-stable and reject invalid argument types
        @test (@inferred Juliora._resolve_total_output!(nothing, z, y, nothing)) isa SeriesEntry{Vector{Float64}}
        @test (@inferred Juliora._resolve_total_output!(x_se_f64, z, y, nothing)) === x_se_f64
        @test (@inferred Juliora._resolve_total_output!([18, 28], z, y, nothing)) isa SeriesEntry{Vector{Float64}}
        @test (@inferred Juliora._assemble_env!(nothing, x_f64, nothing)) === nothing
        @test (@inferred Juliora._assemble_env!(f, x_f64, nothing)) isa EnvironmentalExtension
        f_y_inf = MatrixEntry([1.0 2.0; 3.0 4.0], fd_idx, sat_idx)
        @test (@inferred Juliora._assemble_env!(f, x_f64, nothing, f_y_inf)) isa EnvironmentalExtension

        @test_throws MethodError assemble_mrio(; Z = z, Y = y, VA = va, F = "bad")
        @test_throws MethodError assemble_mrio(; Z = z, Y = y, VA = va, X = "bad")
        @test_throws MethodError assemble_mrio(; Z = z, Y = y, VA = va, X = SeriesEntry(["a", "b"], sec_idx))
    end

    @testset "deleted legacy helpers are gone" begin
        @test !isdefined(Juliora, :calculate_technical_coefficients)
        @test !isdefined(Juliora, :calculate_total_output)
        @test !isdefined(Juliora, :calculate_leontief_factorization)
        @test !hasmethod(EnvironmentalExtension, Tuple{String, Any, Any, Any})
        @test !isdefined(Juliora.Parser, :_calculate_io_matrices)
        @test !isdefined(Juliora.Parser, :_find_empty_country_indices)
        @test !isdefined(Juliora.Parser, :_apply_empty_country_filter)
        @test !isdefined(Juliora.Parser, :_build_mrio_entries)
        @test !isdefined(Juliora.Parser, :_construct_IO)
        @test !isdefined(Juliora.Parser, :_inverse_or_zero)
    end
end
