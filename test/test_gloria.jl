using Test
using Juliora
import Juliora.Parser as P
using ZipArchives
using Mmap
using Random
using DataFrames
using JLD2
using XLSX

@testset "Parser Parser Rules" begin

    @testset "find_row_starts" begin
        # 1. Valid inputs/syntax
        bytes_valid = UInt8.(collect("1,2,3\n4,5,6\n7,8,9\n"))
        row_starts = @inferred P.find_row_starts(bytes_valid)
        @test row_starts == [1, 7, 13]

        # 2. Empty inputs
        @test (@inferred P.find_row_starts(UInt8[])) == Int[]

        # 3. Invalid/malformed inputs (e.g. carriage returns only or no newlines at all)
        bytes_cr = UInt8.(collect("1,2,3\r4,5,6\r7,8,9\r"))
        @test (@inferred P.find_row_starts(bytes_cr)) == [1]

        bytes_none = UInt8.(collect("no newlines here"))
        @test (@inferred P.find_row_starts(bytes_none)) == [1]

        # Non-ASCII and binary data
        bytes_binary = UInt8[0x00, 0x01, 0x0a, 0xff, 0x0a, 0x12]
        @test (@inferred P.find_row_starts(bytes_binary)) == [1, 4, 6]

        # Chunked threaded path (> 2 MiB buffer) matches serial reference exactly,
        # including newlines landing on exact chunk boundaries.
        chunk_bytes = fill(UInt8('a'), 2 * P._ROW_SCAN_MIN_CHUNK + 17)
        for pos in (1, 100, P._ROW_SCAN_MIN_CHUNK, P._ROW_SCAN_MIN_CHUNK + 1, 2 * P._ROW_SCAN_MIN_CHUNK, length(chunk_bytes))
            chunk_bytes[pos] = UInt8('\n')
        end
        expected_starts = Int[1]
        for pos in 1:(length(chunk_bytes) - 1)
            chunk_bytes[pos] == UInt8('\n') && push!(expected_starts, pos + 1)
        end
        @test (@inferred P.find_row_starts(chunk_bytes)) == expected_starts
    end

    @testset "Table layouts" begin
        # 2 regions x 2 sectors => global indices:
        #   1,2 = R1 industries (local 1,2); 3,4 = R1 products (local 1,2)
        #   5,6 = R2 industries (local 3,4); 7,8 = R2 products (local 3,4)
        @testset "t_layout" begin
            tl = @inferred P.t_layout(2, 2)
            @test tl isa P.TableLayout{2}
            @test tl.nrows == 8
            @test tl.ncols == 8
            @test tl.row_dest == Int32[1, 1, 2, 2, 1, 1, 2, 2]
            @test tl.row_local == Int32[1, 2, 1, 2, 3, 4, 3, 4]
            @test tl.col_local[1] == Int32[0, 0, 1, 2, 0, 0, 3, 4]
            @test tl.col_local[2] == Int32[1, 2, 0, 0, 3, 4, 0, 0]
            @test_throws ArgumentError P.t_layout(-1, 2)
            @test_throws ArgumentError P.t_layout(2, -1)
        end

        @testset "y_layout" begin
            yl = @inferred P.y_layout(2, 2, 12)
            @test yl isa P.TableLayout{1}
            @test yl.nrows == 8
            @test yl.ncols == 12
            @test yl.row_dest == Int32[0, 0, 1, 1, 0, 0, 1, 1]
            @test yl.row_local == Int32[0, 0, 1, 2, 0, 0, 3, 4]
            @test yl.col_local[1] == Int32.(1:12)
            @test_throws ArgumentError P.y_layout(-1, 2, 12)
            @test_throws ArgumentError P.y_layout(2, 2, -1)
        end

        @testset "va_layout" begin
            vl = @inferred P.va_layout(3, 2, 2)
            @test vl isa P.TableLayout{1}
            @test vl.nrows == 3
            @test vl.ncols == 8
            @test vl.row_dest == Int32[1, 1, 1]
            @test vl.row_local == Int32[1, 2, 3]
            @test vl.col_local[1] == Int32[1, 2, 0, 0, 3, 4, 0, 0]
            @test_throws ArgumentError P.va_layout(-1, 2, 2)
            @test_throws ArgumentError P.va_layout(3, -1, 2)
        end

        @testset "q_layout" begin
            ql = @inferred P.q_layout(4, 2, 2)
            @test ql isa P.TableLayout{1}
            @test ql.nrows == 4
            @test ql.ncols == 8
            @test ql.row_dest == Int32[1, 1, 1, 1]
            @test ql.row_local == Int32[1, 2, 3, 4]
            @test ql.col_local[1] == Int32[1, 2, 0, 0, 3, 4, 0, 0]
            @test_throws ArgumentError P.q_layout(-1, 2, 2)
            @test_throws ArgumentError P.q_layout(4, 2, -1)
        end

        @testset "yq_layout" begin
            yql = @inferred P.yq_layout(3, 2, 6)
            @test yql isa P.TableLayout{1}
            @test yql.nrows == 3
            @test yql.ncols == 12
            @test yql.row_dest == Int32[1, 1, 1]
            @test yql.row_local == Int32[1, 2, 3]
            @test yql.col_local[1] == Int32.(1:12)
            @test_throws ArgumentError P.yq_layout(-1, 2, 6)
            @test_throws ArgumentError P.yq_layout(3, -1, 6)
            @test_throws ArgumentError P.yq_layout(3, 2, -1)
        end
    end

    @testset "scan_table! direct" begin
        # 1. Single dense destination with skipped rows, skipped columns, BOM,
        # empty fields, 0 / 0.0 fast paths, lenient tokens, CRLF, trailing delim
        layout1 = P.TableLayout(
            3, 4,
            [0, 1, 1],
            [0, 2, 1],
            [0, 1, 0, 2],
        )
        bom = UInt8[0xef, 0xbb, 0xbf]
        # Row 1 skipped (unparseable/non-zero ignored); Row 2 -> dest row 2; Row 3 -> dest row 1
        # Trailing delimiter tolerated on both middle and last row
        raw1 = vcat(bom, Vector{UInt8}("skip,99,skip,88,\r\n0,1.5,0.0,2.5,\r\n9,,bad,0.0,\n"))
        dest1 = zeros(2, 2)
        res1 = @inferred P.scan_table!(dest1, raw1, layout1)
        @test res1 === dest1
        @test dest1 == [0.0 0.0; 1.5 2.5]

        # EOF without trailing newline and final empty field after delimiter
        raw_eof = Vector{UInt8}("0,0,0,0\n0,3.5,0,\n0,4.5,0,5.5")
        dest_eof = zeros(2, 2)
        P.scan_table!(dest_eof, raw_eof, layout1)
        @test dest_eof == [4.5 5.5; 3.5 0.0]

        # Custom delimiter
        raw_semi = Vector{UInt8}("a;b;c;d\n0;7.0;0;8.0\n0;9.0;0;10.0\n")
        dest_semi = zeros(2, 2)
        P.scan_table!(dest_semi, raw_semi, layout1; delim = ';')
        @test dest_semi == [9.0 10.0; 7.0 8.0]

        # Skipped rows still validate short and extra fields
        @test_throws P.ParserError P.scan_table!(zeros(2, 2), Vector{UInt8}("1,2\n0,1,0,2\n0,3,0,4\n"), layout1)
        @test_throws P.ParserError P.scan_table!(zeros(2, 2), Vector{UInt8}("1,2,3,4,5\n0,1,0,2\n0,3,0,4\n"), layout1)
        @test_throws P.ParserError P.scan_table!(zeros(2, 2), Vector{UInt8}("0,1,0,2\n"), layout1)

        # 2. Multi-destination tuple: Diagonal + dense Matrix
        layout2 = P.TableLayout(
            4, 4,
            [1, 1, 2, 2],
            [1, 2, 1, 2],
            ([0, 0, 1, 2], [1, 2, 0, 0]);
            row_labels = ["IND_A", "IND_B"],
            col_labels = ["PROD_A", "PROD_B"],
        )
        raw2 = Vector{UInt8}(
            "99,99,10.0,0.0\n" *
                "99,99,-0.0,20.0\n" *
                "1.0,2.0,99,99\n" *
                "3.0,4.0,99,99\n"
        )
        D2 = Diagonal(zeros(2))
        M2 = zeros(2, 2)
        out2 = @inferred P.scan_table!((D2, M2), raw2, layout2)
        @test out2 === (D2, M2)
        @test D2 == Diagonal([10.0, 20.0])
        @test M2 == [1.0 2.0; 3.0 4.0]

        # Off-diagonal write into Diagonal destination raises ParserError naming labels and value
        raw2_bad = Vector{UInt8}(
            "0,0,10.0,0.25\n" *
                "0,0,0.0,20.0\n" *
                "1.0,2.0,0,0\n" *
                "3.0,4.0,0,0\n"
        )
        err_off = try
            P.scan_table!((Diagonal(zeros(2)), zeros(2, 2)), raw2_bad, layout2; fname = "T_tiny")
            nothing
        catch e
            e
        end
        @test err_off isa P.ParserError
        @test occursin("T_tiny", err_off.msg)
        @test occursin("IND_A", err_off.msg)
        @test occursin("PROD_B", err_off.msg)
        @test occursin("0.25", err_off.msg)

        # Layout validation errors
        @test_throws ArgumentError P.TableLayout(2, 2, [1], [1, 2], [1, 2])
        @test_throws ArgumentError P.TableLayout(2, 2, [1, 1], [1], [1, 2])
        @test_throws ArgumentError P.TableLayout(2, 2, [1, 1], [1, 2], [1])
        @test_throws ArgumentError P.scan_table!((zeros(2, 2),), raw2, layout2)
    end

    @testset "parse TFile" begin
        # 1. Valid inputs/syntax
        csv_str = "1.0,2.0\n3.0,4.0\n"
        bytes = UInt8.(collect(csv_str))

        S, U = @inferred P.parse(P.TFile(), bytes; n_regions = 1, n_sectors = 1)
        @test S isa Diagonal{Float64, Vector{Float64}}
        @test U isa Matrix{Float64}
        @test size(S) == (1, 1)
        @test size(U) == (1, 1)
        @test S[1, 1] == 2.0
        @test S.diag == [2.0]
        @test U[1, 1] == 3.0

        # Delimiter variants (carriage returns, semicolons)
        csv_str_alt = "1.0;2.0\r\n3.0;4.0\r\n"
        bytes_alt = Vector{UInt8}(csv_str_alt)
        S_alt, U_alt = @inferred P.parse(P.TFile(), bytes_alt; delim = ';', n_regions = 1, n_sectors = 1)
        @test S_alt == S
        @test U_alt == U

        # 2. Empty inputs
        empty_bytes = UInt8[]
        S_empty, U_empty = @inferred P.parse(P.TFile(), empty_bytes; n_regions = 0, n_sectors = 0)
        @test S_empty isa Diagonal{Float64, Vector{Float64}}
        @test size(S_empty) == (0, 0)
        @test size(U_empty) == (0, 0)

        # 3. Diagonal supply enforcement: off-diagonal supply entry raises ParserError
        # with row/column labels and exact value (no tolerance; -0.0 is allowed)
        t_diag_ok = Vector{UInt8}(
            "9,9,10.0,-0.0\n" *
                "9,9,0.0,20.0\n" *
                "1.0,2.0,9,9\n" *
                "3.0,4.0,9,9\n"
        )
        S_ok, U_ok = @inferred P.parse(P.TFile(), t_diag_ok; n_regions = 1, n_sectors = 2)
        @test S_ok == Diagonal([10.0, 20.0])
        @test U_ok == [1.0 2.0; 3.0 4.0]

        t_offdiag = Vector{UInt8}(
            "0,0,10.0,0.0\n" *
                "0,0,-1e-12,20.0\n" *
                "1.0,2.0,0,0\n" *
                "3.0,4.0,0,0\n"
        )
        # Fallback region/sector labels when no explicit labels are passed
        err_default = try
            P.parse(P.TFile(), t_offdiag; n_regions = 1, n_sectors = 2, fname = "T_test")
            nothing
        catch e
            e
        end
        @test err_default isa P.ParserError
        @test occursin("T_test", err_default.msg)
        @test occursin("region 1, sector 2", err_default.msg)
        @test occursin("region 1, sector 1", err_default.msg)
        @test occursin("-1.0e-12", err_default.msg)

        # Explicit row/column labels
        err_labeled = try
            P.parse(
                P.TFile(), t_offdiag;
                n_regions = 1, n_sectors = 2, fname = "T_labeled",
                row_labels = ["USA:Agri", "USA:Steel"],
                col_labels = ["USA:Wheat", "USA:Cars"],
            )
            nothing
        catch e
            e
        end
        @test err_labeled isa P.ParserError
        @test occursin("T_labeled", err_labeled.msg)
        @test occursin("USA:Steel", err_labeled.msg)
        @test occursin("USA:Wheat", err_labeled.msg)
        @test occursin("-1.0e-12", err_labeled.msg)

        # 3. Invalid/malformed inputs: unparseable tokens default to 0.0 and
        # consume the whole field (no mid-field re-scan phantoms)
        csv_malformed = "1.0,abc\nxyz,4.0\n"
        bytes_malformed = UInt8.(collect(csv_malformed))
        S_m, U_m = @inferred P.parse(P.TFile(), bytes_malformed; n_regions = 1, n_sectors = 1)
        @test S_m[1, 1] == 0.0 # skipped, default 0
        @test U_m[1, 1] == 0.0 # skipped, default 0

        # Rows are strictly bounded: short rows throw instead of wrapping
        # into the next row
        csv_fewer = "1.0\n3.0,4.0\n"
        @test_throws P.ParserError P.parse(P.TFile(), UInt8.(collect(csv_fewer)); n_regions = 1, n_sectors = 1)

        # ... as do rows with extra trailing fields
        csv_extra = "1.0,2.0,3.0\n3.0,4.0,5.0\n"
        @test_throws P.ParserError P.parse(P.TFile(), UInt8.(collect(csv_extra)); n_regions = 1, n_sectors = 1)

        # Negative dimensions (boundary check)
        @test_throws ArgumentError P.parse(P.TFile(), bytes; n_regions = -1, n_sectors = 1)
        @test_throws ArgumentError P.parse(P.TFile(), bytes; n_regions = 1, n_sectors = -1)
    end

    @testset "parse VAFile" begin
        # 1. Valid inputs/syntax
        csv_str = "6.0,0.0\n7.0,0.0\n"
        bytes = UInt8.(collect(csv_str))

        VA = @inferred P.parse(P.VAFile(), bytes; n_regions = 1, n_sectors = 1)
        @test VA isa Matrix{Float64}
        @test size(VA) == (2, 1)
        @test VA[1, 1] == 6.0
        @test VA[2, 1] == 7.0

        # Delimiter variants
        csv_str_alt = "6.0;0.0\r\n7.0;0.0\r\n"
        bytes_alt = Vector{UInt8}(csv_str_alt)
        VA_alt = @inferred P.parse(P.VAFile(), bytes_alt; delim = ';', n_regions = 1, n_sectors = 1)
        @test VA_alt == VA

        # 2. Empty inputs
        empty_bytes = UInt8[]
        VA_empty = @inferred P.parse(P.VAFile(), empty_bytes; n_regions = 0, n_sectors = 0)
        @test size(VA_empty) == (0, 0)

        # 3. Invalid/malformed inputs
        csv_malformed = "abc,0.0\n7.0,xyz\n"
        bytes_malformed = UInt8.(collect(csv_malformed))
        VA_m = @inferred P.parse(P.VAFile(), bytes_malformed; n_regions = 1, n_sectors = 1)
        @test VA_m[1, 1] == 0.0
        @test VA_m[2, 1] == 7.0

        # Empty fields parse as 0.0 without shifting later columns
        VA_e = P.parse(P.VAFile(), UInt8.(collect("6.0,\n,0.0\n")); n_regions = 1, n_sectors = 1)
        @test VA_e == [6.0; 0.0;;]

        # A token with garbage around digits ("x5") must not fabricate a
        # phantom value: the whole field defaults to 0.0
        VA_x = P.parse(P.VAFile(), UInt8.(collect("x5,0.0\n7.0,0.0\n")); n_regions = 1, n_sectors = 1)
        @test VA_x == [0.0; 7.0;;]

        # Short and long rows throw
        @test_throws P.ParserError P.parse(P.VAFile(), UInt8.(collect("6.0\n7.0,0.0\n")); n_regions = 1, n_sectors = 1)
        @test_throws P.ParserError P.parse(P.VAFile(), UInt8.(collect("6.0,0.0,1.0\n7.0,0.0,1.0\n")); n_regions = 1, n_sectors = 1)

        # Negative dimensions
        @test_throws ArgumentError P.parse(P.VAFile(), bytes; n_regions = -1, n_sectors = 1)
        @test_throws ArgumentError P.parse(P.VAFile(), bytes; n_regions = 1, n_sectors = -1)
    end

    @testset "parse YFile" begin
        # 1. Valid inputs/syntax
        csv_str = "0.0,0.0,0.0,0.0,0.0,0.0\n5.0,5.0,5.0,5.0,5.0,5.0\n"
        bytes = UInt8.(collect(csv_str))

        Y = @inferred P.parse(P.YFile(), bytes; n_regions = 1, n_sectors = 1)
        @test Y isa Matrix{Float64}
        @test size(Y) == (1, 6)
        @test all(Y[1, :] .== 5.0)

        # Delimiter variants
        csv_str_alt = "0.0;0.0;0.0;0.0;0.0;0.0\r\n5.0;5.0;5.0;5.0;5.0;5.0\r\n"
        bytes_alt = Vector{UInt8}(csv_str_alt)
        Y_alt = P.parse(P.YFile(), bytes_alt; delim = ';', n_regions = 1, n_sectors = 1)
        @test Y_alt == Y

        # 2. Empty inputs
        empty_bytes = UInt8[]
        Y_empty = P.parse(P.YFile(), empty_bytes; n_regions = 0, n_sectors = 0)
        @test size(Y_empty) == (0, 0)

        # 3. Invalid/malformed inputs
        csv_malformed = "0.0,0.0,0.0,0.0,0.0,0.0\n5.0,abc,5.0,5.0,5.0,5.0\n"
        bytes_malformed = UInt8.(collect(csv_malformed))
        Y_m = P.parse(P.YFile(), bytes_malformed; n_regions = 1, n_sectors = 1)
        @test Y_m[1, 1] == 5.0
        @test Y_m[1, 2] == 0.0 # skipped, defaults to 0

        # Empty mid-row field -> 0.0 for that column only
        Y_e = P.parse(P.YFile(), UInt8.(collect("0.0,0.0,0.0\n5.0,,5.0\n")); n_regions = 1, n_sectors = 1)
        @test Y_e == [5.0 0.0 5.0]

        # Row count must match 2 * n_regions * n_sectors exactly
        @test_throws P.ParserError P.parse(P.YFile(), UInt8.(collect("0.0,0.0\n")); n_regions = 1, n_sectors = 1)

        # Negative dimensions
        @test_throws ArgumentError P.parse(P.YFile(), bytes; n_regions = -1, n_sectors = 1)
        @test_throws ArgumentError P.parse(P.YFile(), bytes; n_regions = 1, n_sectors = -1)
    end

    @testset "parse QFile" begin
        csv_str = "1.5,9.0,2.5,9.0\n3.5,9.0,4.5,9.0\n"
        bytes = Vector{UInt8}(csv_str)
        Q = @inferred P.parse(P.QFile(), bytes; n_regions = 2, n_sectors = 1)
        @test Q isa Matrix{Float64}
        @test Q == [1.5 2.5; 3.5 4.5]

        # Empty input, BOM, empty fields, trailing delimiters, lenient tokens
        @test size(@inferred P.parse(P.QFile(), UInt8[]; n_regions = 0, n_sectors = 0)) == (0, 0)
        bom = UInt8[0xef, 0xbb, 0xbf]
        @test P.parse(P.QFile(), vcat(bom, Vector{UInt8}("1.5,\nbad,0\n")); n_regions = 1, n_sectors = 1) == [1.5; 0.0;;]
        @test P.parse(P.QFile(), vcat(bom, Vector{UInt8}("1.5,0\nbad,0,\n")); n_regions = 1, n_sectors = 1) == [1.5; 0.0;;]

        # Short/long rows and negative dimensions
        @test_throws P.ParserError P.parse(P.QFile(), Vector{UInt8}("1.5,0.0\n2.5\n"); n_regions = 1, n_sectors = 1)
        @test_throws P.ParserError P.parse(P.QFile(), Vector{UInt8}("1.5,0.0\n2.5,0.0,3.5\n"); n_regions = 1, n_sectors = 1)
        @test_throws ArgumentError P.parse(P.QFile(), bytes; n_regions = -1, n_sectors = 1)
        @test_throws ArgumentError P.parse(P.QFile(), bytes; n_regions = 1, n_sectors = -1)
    end

    @testset "parse YQFile" begin
        csv_str = "1.0,2.0,3.0,4.0\n5.0,6.0,7.0,8.0\n"
        bytes = Vector{UInt8}(csv_str)
        YQ = @inferred P.parse(P.YQFile(), bytes; n_regions = 2, n_fd = 2)
        @test YQ isa Matrix{Float64}
        @test YQ == [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]

        # Delimiter variants
        bytes_alt = Vector{UInt8}("1.0;2.0;3.0;4.0\r\n5.0;6.0;7.0;8.0\r\n")
        @test (@inferred P.parse(P.YQFile(), bytes_alt; delim = ';', n_regions = 2, n_fd = 2)) == YQ

        # Empty input, BOM, empty fields, trailing delimiters, lenient tokens
        @test size(@inferred P.parse(P.YQFile(), UInt8[]; n_regions = 0, n_fd = 6)) == (0, 0)
        bom = UInt8[0xef, 0xbb, 0xbf]
        @test P.parse(P.YQFile(), vcat(bom, Vector{UInt8}("1.5,\nbad,2.5,\n")); n_regions = 1, n_fd = 2) == [1.5 0.0; 0.0 2.5]

        # Wrong column count throws ParserError naming file with expected/actual counts
        err_yq_cols = try
            P.parse(P.YQFile(), Vector{UInt8}("1.0,2.0,3.0\n4.0,5.0,6.0\n"); n_regions = 2, n_fd = 2, fname = "YQ66")
            nothing
        catch err
            err
        end
        @test err_yq_cols isa P.ParserError
        @test occursin("YQ66", err_yq_cols.msg)
        @test occursin("4", err_yq_cols.msg)
        @test occursin("3", err_yq_cols.msg)

        # Short/long subsequent rows and negative dimensions
        @test_throws P.ParserError P.parse(P.YQFile(), Vector{UInt8}("1.5,2.0\n2.5\n"); n_regions = 1, n_fd = 2)
        @test_throws P.ParserError P.parse(P.YQFile(), Vector{UInt8}("1.5,2.0\n2.5,3.0,3.5\n"); n_regions = 1, n_fd = 2)
        @test_throws ArgumentError P.parse(P.YQFile(), bytes; n_regions = -1, n_fd = 2)
        @test_throws ArgumentError P.parse(P.YQFile(), bytes; n_regions = 2, n_fd = -1)
    end

    @testset "BOM handling" begin
        bom = UInt8[0xef, 0xbb, 0xbf]
        plain_va = UInt8.(collect("6.0,0.0\n7.0,0.0\n"))
        @test P.parse(P.VAFile(), vcat(bom, plain_va); n_regions = 1, n_sectors = 1) ==
            P.parse(P.VAFile(), plain_va; n_regions = 1, n_sectors = 1) == [6.0; 7.0;;]

        S_bom, U_bom = P.parse(P.TFile(), vcat(bom, UInt8.(collect("1.0,2.0\n3.0,4.0\n"))); n_regions = 1, n_sectors = 1)
        @test S_bom == [2.0;;]
        @test U_bom == [3.0;;]
    end

    @testset "dimension validation" begin
        # T row count mismatch names the file
        e_t = try
            P.parse(P.TFile(), UInt8.(collect("1.0,2.0\n")); n_regions = 1, n_sectors = 1, fname = "T66")
            nothing
        catch err
            err
        end
        @test e_t isa P.ParserError
        @test occursin("T66", e_t.msg)
        @test occursin("expected 2 rows", e_t.msg)

        # T rows with more columns than expected throw as well
        @test_throws P.ParserError P.parse(P.TFile(), UInt8.(collect("1.0,2.0,3.0\n4.0,5.0,6.0\n")); n_regions = 1, n_sectors = 1)

        # VA column count mismatch names the file
        e_va = try
            P.parse(P.VAFile(), UInt8.(collect("1.0,2.0,3.0\n4.0,5.0,6.0\n")); n_regions = 1, n_sectors = 1, fname = "V66")
            nothing
        catch err
            err
        end
        @test e_va isa P.ParserError
        @test occursin("V66", e_va.msg)

        # Y row count mismatch names the file
        e_y = try
            P.parse(P.YFile(), UInt8.(collect("1.0,2.0\n")); n_regions = 1, n_sectors = 1, fname = "Y66")
            nothing
        catch err
            err
        end
        @test e_y isa P.ParserError
        @test occursin("Y66", e_y.msg)

        # Q column count mismatch names the file
        @test_throws P.ParserError P.parse(P.QFile(), UInt8.(collect("1.0\n2.0\n")); n_regions = 1, n_sectors = 1)
    end

    @testset "Type Stability" begin
        bytes_t = UInt8.(collect("1.0,2.0\n3.0,4.0\n"))
        @test (@inferred P.parse(P.TFile(), bytes_t; n_regions = 1, n_sectors = 1)) isa Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}}

        bytes_va = UInt8.(collect("1.0,0.0\n2.0,0.0\n"))
        @test (@inferred P.parse(P.VAFile(), bytes_va; n_regions = 1, n_sectors = 1)) isa Matrix{Float64}

        bytes_y = UInt8.(collect("0.0,0.0\n5.0,5.0\n"))
        @test (@inferred P.parse(P.YFile(), bytes_y; n_regions = 1, n_sectors = 1)) isa Matrix{Float64}

        bytes_q = UInt8.(collect("1.0,0.0\n2.0,0.0\n"))
        @test (@inferred P.parse(P.QFile(), bytes_q; n_regions = 1, n_sectors = 1)) isa Matrix{Float64}

        bytes_yq = UInt8.(collect("1.0,2.0,3.0,4.0,5.0,6.0\n"))
        @test (@inferred P.parse(P.YQFile(), bytes_yq; n_regions = 1, n_fd = 6)) isa Matrix{Float64}
    end

    @testset "GloriaSource" begin
        # Public API surface and deleted legacy symbols
        @test !(:parse_gloria in names(Juliora))
        @test :parse_gloria_sut in names(Juliora)
        @test :Gloria in names(Juliora)
        @test length(methods(Juliora.parse_gloria_sut)) == 1
        for sym in (
                :AbstractPrice, :BasePrice, :PPrice, :get_extension,
                :resolve_gloria_base_path, :_parse_sut_dir_sequence, :_parse_sut_zip_sequence,
                :read_satellites, :Zipped, :Unzipped, :find_readme_path, :base_gloria_name,
            )
            @test !isdefined(P, sym)
        end

        function write_mini_readme(path::String)
            XLSX.writetable(
                path, [
                    "Regions" => DataFrame(Region_acronyms = ["R1"], Region_names = ["Region 1"]),
                    "Sectors" => DataFrame(Sector_names = ["S1"]),
                    "Value added and final demand" => DataFrame(
                        Value_added_names = Union{String, Missing}["VA1", missing, missing, missing, missing, missing],
                        Final_demand_names = ["FD1", "FD2", "FD3", "FD4", "FD5", "FD6"],
                    ),
                    "Satellites" => DataFrame(Sat_indicator = ["CO2"], Sat_head_indicator = ["Air"], Sat_unit = ["kg"]),
                ]; overwrite = true
            )
            return path
        end

        year = 2020
        version = 60
        t_payload = "1.0,2.0\n3.0,4.0\n"
        y_payload = "0.0,0.0,0.0,0.0,0.0,0.0\n5.0,5.0,5.0,5.0,5.0,5.0\n"
        v_payload = "6.0,0.0\n7.0,0.0\n"
        q_payload = "0.25,0.0\n"
        yq_payload = "0.1,0.2,0.3,0.4,0.5,0.6\n"

        # Non-hardcoded release prefixes (different dates for MRIO vs satellites)
        t_name = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
        y_name = "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"
        v_name = "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"
        q_name = "20250901_120secMother_AllCountries_002_TQ-Results_$(year)_0$(version)_Markup001(full).csv"
        yq_name = "20250901_120secMother_AllCountries_002_YQ-Results_$(year)_0$(version)_Markup001(full).csv"

        # 1. Year folder, parent folder, direct ZIP, and identical bytes across both readers
        mktempdir() do parent_dir
            year_dir = joinpath(parent_dir, string(year))
            mkpath(year_dir)
            readme_file = write_mini_readme(joinpath(parent_dir, "GLORIA_ReadMe_0$(version).xlsx"))

            # ZIP-only layout first
            mrio_zip = joinpath(year_dir, "GLORIA_MRIOs_$(version)_$(year).zip")
            ZipArchives.ZipWriter(mrio_zip) do w
                ZipArchives.zip_newfile(w, t_name)
                write(w, t_payload)
                ZipArchives.zip_newfile(w, y_name)
                write(w, y_payload)
                ZipArchives.zip_newfile(w, v_name)
                write(w, v_payload)
            end

            sat_zip = joinpath(year_dir, "GLORIA_SatelliteAccounts_0$(version)_$(year).zip")
            ZipArchives.ZipWriter(sat_zip) do w
                ZipArchives.zip_newfile(w, "nested/" * q_name)
                write(w, q_payload)
                ZipArchives.zip_newfile(w, "nested/" * yq_name)
                write(w, yq_payload)
            end

            src_year_zip = @inferred P.GloriaSource(year_dir; year = year, version = version)
            src_parent_zip = @inferred P.GloriaSource(parent_dir; year = year, version = version)
            src_direct_zip = @inferred P.GloriaSource(mrio_zip; year = year, version = version)
            src_trailing = P.GloriaSource(year_dir * "/"; year = year, version = version)

            @test src_year_zip == src_parent_zip
            @test src_year_zip == src_direct_zip
            @test src_year_zip == src_trailing
            @test src_year_zip.mrio.kind === P.GLORIA_ZIP
            @test src_year_zip.satellites.kind === P.GLORIA_ZIP
            @test (@inferred P.readme_path(src_year_zip)) == abspath(readme_file)

            zip_bytes = Dict(k => (@inferred P.entry_bytes(src_year_zip, k)) for k in (:T, :Y, :VA, :Q, :YQ))
            @test zip_bytes[:T] == Vector{UInt8}(t_payload)
            @test zip_bytes[:Y] == Vector{UInt8}(y_payload)
            @test zip_bytes[:VA] == Vector{UInt8}(v_payload)
            @test zip_bytes[:Q] == Vector{UInt8}(q_payload)
            @test zip_bytes[:YQ] == Vector{UInt8}(yq_payload)
            @test_throws ArgumentError P.entry_bytes(src_year_zip, :X)

            # Now add unzipped folders alongside the ZIPs: unzipped folder wins for both MRIO and satellites
            mrio_dir = joinpath(year_dir, "GLORIA_MRIOs_$(version)_$(year)")
            mkpath(mrio_dir)
            write(joinpath(mrio_dir, t_name), t_payload)
            write(joinpath(mrio_dir, y_name), y_payload)
            write(joinpath(mrio_dir, v_name), v_payload)

            sat_dir = joinpath(year_dir, "GLORIA_SatelliteAccounts_0$(version)_$(year)")
            mkpath(sat_dir)
            write(joinpath(sat_dir, q_name), q_payload)
            write(joinpath(sat_dir, yq_name), yq_payload)

            src_year_dir = P.GloriaSource(year_dir; year = year, version = version)
            src_parent_dir = P.GloriaSource(parent_dir; year = year, version = version)
            @test src_year_dir == src_parent_dir
            @test src_year_dir.mrio.kind === P.GLORIA_DIR
            @test src_year_dir.satellites.kind === P.GLORIA_DIR

            # entry_bytes returns identical bytes from both readers
            for kind in (:T, :Y, :VA, :Q, :YQ)
                @test (@inferred P.entry_bytes(src_year_dir, kind)) == zip_bytes[kind]
            end

            # Even when the folder holds different bytes, unzipped folder wins for folder paths
            # while a direct ZIP path still reads the ZIP.
            write(joinpath(mrio_dir, t_name), "9.0,8.0\n7.0,6.0\n")
            @test P.entry_bytes(P.GloriaSource(year_dir; year = year, version = version), :T) == Vector{UInt8}("9.0,8.0\n7.0,6.0\n")
            @test P.entry_bytes(P.GloriaSource(mrio_zip; year = year, version = version), :T) == Vector{UInt8}(t_payload)
        end

        # 2. Invalid layouts and removed fuzzy subfolder scan
        mktempdir() do tmpdir
            # Non-existent path
            err_missing = try
                P.GloriaSource(joinpath(tmpdir, "missing"); year = year, version = version)
                nothing
            catch e
                e
            end
            @test err_missing isa P.ParserError
            @test occursin("Accepted GLORIA paths", err_missing.msg)

            # Non-ZIP file
            txt_file = joinpath(tmpdir, "not_a_zip.txt")
            write(txt_file, "hello")
            err_file = try
                P.GloriaSource(txt_file; year = year, version = version)
                nothing
            catch e
                e
            end
            @test err_file isa P.ParserError
            @test occursin("Accepted GLORIA paths", err_file.msg)

            # Fuzzy "GLORIA + year" subfolder is no longer accepted
            fuzzy_dir = joinpath(tmpdir, "GLORIA_custom_$(year)")
            mkpath(fuzzy_dir)
            write(joinpath(fuzzy_dir, t_name), t_payload)
            write(joinpath(fuzzy_dir, y_name), y_payload)
            write(joinpath(fuzzy_dir, v_name), v_payload)
            err_fuzzy = try
                P.GloriaSource(tmpdir; year = year, version = version, require_satellites = false, require_readme = false)
                nothing
            catch e
                e
            end
            @test err_fuzzy isa P.ParserError
            @test occursin("Accepted GLORIA paths", err_fuzzy.msg)
        end

        # 3. Zero or multiple suffix matches raise ParserError listing candidates (folder & ZIP)
        mktempdir() do tmpdir
            mrio_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
            mkpath(mrio_dir)
            other_t = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup005(full).csv"
            write(joinpath(mrio_dir, other_t), t_payload)

            src_dir = P.GloriaSource(tmpdir; year = year, version = version, require_satellites = false, require_readme = false)
            err_zero_dir = try
                P.entry_bytes(src_dir, :T)
                nothing
            catch e
                e
            end
            @test err_zero_dir isa P.ParserError
            @test occursin(other_t, err_zero_dir.msg)

            # Multiple matches in folder
            t_dup1 = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
            t_dup2 = "20260121_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
            write(joinpath(mrio_dir, t_dup1), t_payload)
            write(joinpath(mrio_dir, t_dup2), t_payload)
            err_multi_dir = try
                P.entry_bytes(src_dir, :T)
                nothing
            catch e
                e
            end
            @test err_multi_dir isa P.ParserError
            @test occursin(t_dup1, err_multi_dir.msg)
            @test occursin(t_dup2, err_multi_dir.msg)

            # Zero and multiple matches in ZIP
            zip_zero = joinpath(tmpdir, "zero.zip")
            ZipArchives.ZipWriter(zip_zero) do w
                ZipArchives.zip_newfile(w, other_t)
                write(w, t_payload)
            end
            src_zip_zero = P.GloriaSource(zip_zero; year = year, version = version, require_satellites = false, require_readme = false)
            err_zero_zip = try
                P.entry_bytes(src_zip_zero, :T)
                nothing
            catch e
                e
            end
            @test err_zero_zip isa P.ParserError
            @test occursin(other_t, err_zero_zip.msg)

            zip_multi = joinpath(tmpdir, "multi.zip")
            ZipArchives.ZipWriter(zip_multi) do w
                ZipArchives.zip_newfile(w, t_dup1)
                write(w, t_payload)
                ZipArchives.zip_newfile(w, t_dup2)
                write(w, t_payload)
            end
            src_zip_multi = P.GloriaSource(zip_multi; year = year, version = version, require_satellites = false, require_readme = false)
            err_multi_zip = try
                P.entry_bytes(src_zip_multi, :T)
                nothing
            catch e
                e
            end
            @test err_multi_zip isa P.ParserError
            @test occursin(t_dup1, err_multi_zip.msg)
            @test occursin(t_dup2, err_multi_zip.msg)
        end

        # 4. Readme version matching and `readme =` keyword
        mktempdir() do parent_dir
            year_dir = joinpath(parent_dir, string(year))
            mkpath(joinpath(year_dir, "GLORIA_MRIOs_$(version)_$(year)"))
            mkpath(joinpath(year_dir, "GLORIA_SatelliteAccounts_0$(version)_$(year)"))

            # Non-version readme is rejected (no non-version fallback)
            unversioned = write_mini_readme(joinpath(year_dir, "GLORIA_ReadMe.xlsx"))
            wrong_ver = write_mini_readme(joinpath(year_dir, "GLORIA_ReadMe_059.xlsx"))
            err_no_ver = try
                P.GloriaSource(year_dir; year = year, version = version)
                nothing
            catch e
                e
            end
            @test err_no_ver isa P.ParserError
            @test occursin("GLORIA_ReadMe.xlsx", err_no_ver.msg)
            @test occursin("GLORIA_ReadMe_059.xlsx", err_no_ver.msg)

            # `readme =` keyword overrides lookup (even for unversioned path)
            src_override = P.GloriaSource(year_dir; year = year, version = version, readme = unversioned)
            @test P.readme_path(src_override) == unversioned
            @test_throws P.ParserError P.GloriaSource(year_dir; year = year, version = version, readme = joinpath(year_dir, "nope.xlsx"))

            # Version-token fallback readme succeeds
            fallback_rm = write_mini_readme(joinpath(year_dir, "custom_ReadMe_0$(version)_notes.xlsx"))
            @test P.readme_path(P.GloriaSource(year_dir; year = year, version = version)) == abspath(fallback_rm)

            # Multiple fallback readmes in the same folder raise ParserError listing candidates
            fallback_rm2 = write_mini_readme(joinpath(year_dir, "extra_ReadMe_0$(version).xlsx"))
            err_multi_rm = try
                P.GloriaSource(year_dir; year = year, version = version)
                nothing
            catch e
                e
            end
            @test err_multi_rm isa P.ParserError
            @test occursin("custom_ReadMe_0$(version)_notes.xlsx", err_multi_rm.msg)
            @test occursin("extra_ReadMe_0$(version).xlsx", err_multi_rm.msg)

            # Exact `GLORIA_ReadMe_0{version}.xlsx` in parent beats fallback in year dir
            parent_exact = write_mini_readme(joinpath(parent_dir, "GLORIA_ReadMe_0$(version).xlsx"))
            @test P.readme_path(P.GloriaSource(year_dir; year = year, version = version)) == abspath(parent_exact)

            # Exact `GLORIA_ReadMe_0{version}.xlsx` in year dir beats parent exact
            year_exact = write_mini_readme(joinpath(year_dir, "GLORIA_ReadMe_0$(version).xlsx"))
            @test P.readme_path(P.GloriaSource(year_dir; year = year, version = version)) == abspath(year_exact)

            # Strict version token: version 6 must not match 060 readme
            mkpath(joinpath(year_dir, "GLORIA_MRIOs_6_$(year)"))
            mkpath(joinpath(year_dir, "GLORIA_SatelliteAccounts_06_$(year)"))
            @test_throws P.ParserError P.GloriaSource(year_dir; year = year, version = 6)
        end

        # 5. Satellite container resolution: unzipped preferred, strict version token, zero/multiple errors
        mktempdir() do tmpdir
            mkpath(joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)"))
            write_mini_readme(joinpath(tmpdir, "GLORIA_ReadMe_0$(version).xlsx"))

            # Missing satellite container
            @test_throws P.ParserError P.GloriaSource(tmpdir; year = year, version = version)

            # Wrong version satellite container (version 6 must not match 060)
            sat_060_zip = joinpath(tmpdir, "GLORIA_SatelliteAccounts_060_$(year).zip")
            ZipArchives.ZipWriter(sat_060_zip) do w
                ZipArchives.zip_newfile(w, q_name)
                write(w, q_payload)
            end
            mkpath(joinpath(tmpdir, "GLORIA_MRIOs_6_$(year)"))
            write_mini_readme(joinpath(tmpdir, "GLORIA_ReadMe_06.xlsx"))
            err_sat_ver = try
                P.GloriaSource(tmpdir; year = year, version = 6)
                nothing
            catch e
                e
            end
            @test err_sat_ver isa P.ParserError
            @test occursin("060", err_sat_ver.msg)

            # Unzipped folder preferred over ZIP even when ZIP name sorts earlier
            sat_folder = joinpath(tmpdir, "GLORIA_Satellite_060_$(year)")
            mkpath(sat_folder)
            write(joinpath(sat_folder, q_name), "4.5,0.0\n")
            src_sat = P.GloriaSource(tmpdir; year = year, version = version)
            @test src_sat.satellites.kind === P.GLORIA_DIR
            @test src_sat.satellites.path == abspath(sat_folder)
            @test P.entry_bytes(src_sat, :Q) == Vector{UInt8}("4.5,0.0\n")

            # Multiple matching satellite folders raise ParserError listing candidates
            sat_folder2 = joinpath(tmpdir, "GLORIA_SatelliteAccounts_060_$(year)")
            mkpath(sat_folder2)
            err_sat_multi = try
                P.GloriaSource(tmpdir; year = year, version = version)
                nothing
            catch e
                e
            end
            @test err_sat_multi isa P.ParserError
            @test occursin("GLORIA_Satellite_060_$(year)", err_sat_multi.msg)
            @test occursin("GLORIA_SatelliteAccounts_060_$(year)", err_sat_multi.msg)
        end
    end

    @testset "parse_gloria_sut" begin
        mktempdir() do tmpdir
            year = 2020
            version = 60

            zip_name = "GLORIA_MRIOs_$(version)_$(year).zip"
            zip_path = joinpath(tmpdir, zip_name)

            t_file = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
            y_file = "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"
            va_file = "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"

            # 1. Valid inputs from ZIP (folder path and direct ZIP path)
            ZipArchives.ZipWriter(zip_path) do w
                ZipArchives.zip_newfile(w, t_file)
                write(w, "1.0,2.0\n3.0,4.0\n")
                ZipArchives.zip_newfile(w, y_file)
                write(w, "0.0,0.0,0.0,0.0,0.0,0.0\n5.0,5.0,5.0,5.0,5.0,5.0\n")
                ZipArchives.zip_newfile(w, va_file)
                write(w, "6.0,0.0\n7.0,0.0\n")
            end

            sut = P.parse_gloria_sut(tmpdir, year; version = version)
            @test P.parse_gloria_sut(zip_path, year; version = version) == sut
            @test sut isa Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}
            V, U, Y, VA = sut
            @test V isa Diagonal{Float64, Vector{Float64}}
            @test V == Diagonal([2.0])
            @test U == [3.0;;]
            @test Y == [5.0 5.0 5.0 5.0 5.0 5.0]
            @test VA == [6.0; 7.0;;]

            # Unzipped folder wins over ZIP for directory path, while direct ZIP stays authoritative
            unzipped_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
            mkpath(unzipped_dir)
            write(joinpath(unzipped_dir, t_file), "9.0,9.0\n9.0,9.0\n")
            write(joinpath(unzipped_dir, y_file), "0.0,0.0,0.0,0.0,0.0,0.0\n9.0,9.0,9.0,9.0,9.0,9.0\n")
            write(joinpath(unzipped_dir, va_file), "9.0,0.0\n9.0,0.0\n")
            @test P.parse_gloria_sut(tmpdir, year; version = version)[1] == Diagonal([9.0])
            @test P.parse_gloria_sut(zip_path, year; version = version)[1] == Diagonal([2.0])

            # Type stability via a helper
            function run_parse()
                return P.parse_gloria_sut(tmpdir, year; version = version)
            end
            @test (@inferred run_parse()) isa Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}

            # 2. Empty inputs
            zip_path_empty = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year + 1).zip")
            ZipArchives.ZipWriter(zip_path_empty) do w
                ZipArchives.zip_newfile(w, "20240417_T-Results_$(year + 1)_0$(version)_Markup001(full).csv")
                write(w, "")
                ZipArchives.zip_newfile(w, "20240417_Y-Results_$(year + 1)_0$(version)_Markup001(full).csv")
                write(w, "")
                ZipArchives.zip_newfile(w, "20240417_V-Results_$(year + 1)_0$(version)_Markup001(full).csv")
                write(w, "")
            end

            sut_empty = P.parse_gloria_sut(tmpdir, year + 1; version = version)
            @test sut_empty isa Tuple{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}
            V_e, U_e, Y_e, VA_e = sut_empty
            @test size(V_e) == (0, 0)
            @test size(U_e) == (0, 0)
            @test size(Y_e) == (0, 0)
            @test size(VA_e) == (0, 0)

            # 3. Missing VA entry throws ParserError
            zip_path_missing = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year + 2).zip")
            ZipArchives.ZipWriter(zip_path_missing) do w
                ZipArchives.zip_newfile(w, "20240417_T-Results_$(year + 2)_0$(version)_Markup001(full).csv")
                write(w, "1.0,2.0\n3.0,4.0\n")
                ZipArchives.zip_newfile(w, "20240417_Y-Results_$(year + 2)_0$(version)_Markup001(full).csv")
                write(w, "0.0,0.0,0.0,0.0,0.0,0.0\n5.0,5.0,5.0,5.0,5.0,5.0\n")
            end
            @test_throws P.ParserError P.parse_gloria_sut(tmpdir, year + 2; version = version)

            # 4. Non-existent path throws ParserError
            @test_throws P.ParserError P.parse_gloria_sut(joinpath(tmpdir, "does_not_exist"), year; version = version)
        end
    end

    @testset "sut_to_iot! and GLORIA assembly" begin
        # 1. Valid inputs (both Vector g and Diagonal S) -> assemble_mrio!
        regions = ["USA", "CHN"]
        sectors = ["Sec1", "Sec2"]
        va_cats = ["VA1", "VA2"]
        fd_cats = ["FD1", "FD2"]

        g = [1.0, 2.0, 3.0, 4.0]
        U = [
            0.5 0.0 0.0 0.0;
            0.0 0.5 0.0 0.0;
            0.0 0.0 0.5 0.0;
            0.0 0.0 0.0 0.5
        ]
        Y = [
            1.0 0.0 0.0 0.0;
            0.0 1.0 0.0 0.0;
            0.0 0.0 1.0 0.0;
            0.0 0.0 0.0 1.0
        ]
        VA = [
            2.0 0.0 0.0 0.0;
            0.0 2.0 0.0 0.0;
            0.0 0.0 2.0 0.0;
            0.0 0.0 0.0 2.0
        ]
        Q_SUT = [
            10.0 20.0 30.0 40.0;
            1.0 2.0 3.0 4.0
        ]
        YQ_SUT = [
            0.5 1.5 2.5 3.5;
            4.5 5.5 6.5 7.5
        ]
        sat_df = DataFrame(Stressor = ["CO2", "Water"], Source = ["Air", "Fresh"], Unit = ["kg", "m3"])

        iot = @test_logs P.sut_to_iot!(
            Diagonal(g), copy(U), copy(Y), copy(VA), copy(Q_SUT), copy(YQ_SUT),
            regions, sectors, va_cats, fd_cats, sat_df,
        )
        res = @test_logs Juliora.assemble_mrio!(; Z = iot.Z, Y = iot.Y, VA = iot.VA, F = iot.F, F_Y = iot.F_Y)
        @test res isa Juliora.MRIO
        @test size(res.T.data) == (4, 4)
        @test size(res.A.data) == (4, 4)
        @test size(res.FD.data) == (4, 4)
        @test size(res.VA.data) == (4, 4)
        @test size(res.env.F.data) == (2, 4)
        @test size(res.env.A.data) == (2, 4)
        @test res.env.F_Y isa Juliora.MatrixEntry
        @test size(res.env.F_Y.data) == (2, 4)
        @test res.env.F_Y.data == YQ_SUT
        @test res.env.F_Y.col_indices == res.FD.col_indices
        @test res.env.F_Y.row_indices == sat_df
        @test res.env.F.row_indices == sat_df
        @test res.X.data ≈ [1.5, 1.5, 1.5, 1.5]
        @test res.A.data ≈ U ./ res.X.data'
        @test res.env.A.data ≈ Q_SUT ./ res.X.data'
        # Lazy L: not factored until used
        @test res.L isa Juliora.LeontiefFactorization
        @test res.L.factorization_cache[] === nothing
        @test Juliora.solve_leontief(res.L, ones(4)) ≈ (I - res.A.data) \ ones(4)
        @test res.L.factorization_cache[] !== nothing

        # 2. Empty inputs
        empty_sat_df = DataFrame(Stressor = String[], Source = String[], Unit = String[])
        iot_empty = @test_logs P.sut_to_iot!(
            Float64[],
            Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}(undef, 0, 0),
            String[], String[], String[], String[], empty_sat_df,
        )
        res_empty = Juliora.assemble_mrio!(;
            Z = iot_empty.Z, Y = iot_empty.Y, VA = iot_empty.VA, F = iot_empty.F, F_Y = iot_empty.F_Y,
        )
        @test res_empty isa Juliora.MRIO
        @test size(res_empty.T.data) == (0, 0)
        @test size(res_empty.env.F.data) == (0, 0)
        @test size(res_empty.env.F_Y.data) == (0, 0)

        # 3. Validation of g (length, non-negative) and matrix dimensions
        @test_throws DimensionMismatch P.sut_to_iot!(
            [1.0, 2.0], copy(U), copy(Y), copy(VA), copy(Q_SUT), copy(YQ_SUT),
            regions, sectors, va_cats, fd_cats, sat_df,
        )
        @test_throws ArgumentError P.sut_to_iot!(
            [1.0, -0.5, 3.0, 4.0], copy(U), copy(Y), copy(VA), copy(Q_SUT), copy(YQ_SUT),
            regions, sectors, va_cats, fd_cats, sat_df,
        )
        @test_throws DimensionMismatch P.sut_to_iot!(
            g, zeros(3, 3), copy(Y), copy(VA), copy(Q_SUT), copy(YQ_SUT),
            regions, sectors, va_cats, fd_cats, sat_df,
        )
        @test_throws DimensionMismatch P.sut_to_iot!(
            g, copy(U), copy(Y), copy(VA), copy(Q_SUT), zeros(2, 3),
            regions, sectors, va_cats, fd_cats, sat_df,
        )

        # 4. Empty country removal (g == 0 for all industries AND U rows/cols all zero)
        regions3 = ["USA", "DYE", "CHN"]
        g3 = [1.0, 2.0, 0.0, 0.0, 3.0, 4.0]
        U3 = zeros(6, 6)
        U3[1, 1] = 0.5; U3[2, 2] = 0.5; U3[5, 5] = 0.5; U3[6, 6] = 0.5
        Y3 = zeros(6, 6)
        Y3[1, 1] = 1.0; Y3[2, 2] = 1.0; Y3[5, 5] = 1.0; Y3[6, 6] = 1.0
        VA3 = zeros(6, 6)
        VA3[1, 1] = 2.0; VA3[2, 2] = 2.0; VA3[5, 5] = 2.0; VA3[6, 6] = 2.0
        Q3 = [10.0 20.0 99.0 99.0 30.0 40.0; 1.0 2.0 9.0 9.0 3.0 4.0]
        YQ3 = [0.5 1.5 99.0 99.0 2.5 3.5; 4.5 5.5 88.0 88.0 6.5 7.5]

        iot3 = @test_logs P.sut_to_iot!(
            g3, U3, Y3, VA3, Q3, YQ3,
            regions3, sectors, va_cats, fd_cats, sat_df,
        )
        m3 = @test_logs Juliora.assemble_mrio!(; Z = iot3.Z, Y = iot3.Y, VA = iot3.VA, F = iot3.F, F_Y = iot3.F_Y)
        @test Juliora.countries(m3) == ["USA", "CHN"]
        @test size(m3.T.data) == (4, 4)
        @test size(m3.FD.data) == (4, 4)
        @test size(m3.VA.data) == (4, 4)
        @test size(m3.env.F.data) == (2, 4)
        @test m3.env.F.data == Q_SUT
        @test size(m3.env.F_Y.data) == (2, 4)
        @test m3.env.F_Y.data == YQ_SUT
        @test m3.env.F_Y.col_indices == m3.FD.col_indices

        # Region with g == 0 but non-zero U row/col is NOT dropped; its columns are zeroed with one warning
        U_nonempty = copy(U3)
        U_nonempty[1, 3] = 0.25 # non-zero entry in DYE's column -> DYE not empty
        iot_ne = @test_logs (:warn, r"2 of 6 industries in non-empty regions have zero supply") P.sut_to_iot!(
            g3, U_nonempty, copy(Y3), copy(VA3), copy(Q3), copy(YQ3),
            regions3, sectors, va_cats, fd_cats, sat_df,
        )
        @test Juliora.countries(iot_ne.Z) == ["USA", "DYE", "CHN"]
        @test all(iszero, iot_ne.Z.data[:, 3:4])
        @test all(iszero, iot_ne.VA.data[:, 3:4])
        @test all(iszero, iot_ne.F.data[:, 3:4])
        # Zero-supply industry zeroing does NOT apply to YQ / F_Y
        @test iot_ne.F_Y.data == YQ3

        # 5. Zero-supply industry in a non-empty region -> zeroes Z/VA/F column with one warning,
        # and downstream assemble_mrio! zeroes A/env.A columns for any zero-output sector with one warning
        g_zs = [1.0, 0.0, 3.0, 4.0]
        U_zs = [
            0.5 0.7 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.5 0.0;
            0.0 0.0 0.0 0.5
        ]
        Y_zs = [
            1.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 1.0 0.0;
            0.0 0.0 0.0 1.0
        ]
        VA_zs = copy(VA)
        Q_zs = copy(Q_SUT)
        YQ_zs = copy(YQ_SUT)

        iot_zs = @test_logs (:warn, r"1 of 4 industries in non-empty regions have zero supply") P.sut_to_iot!(
            g_zs, U_zs, Y_zs, VA_zs, Q_zs, YQ_zs,
            regions, sectors, va_cats, fd_cats, sat_df,
        )
        @test iot_zs.Z.data[:, 2] == zeros(4)
        @test iot_zs.VA.data[:, 2] == zeros(4)
        @test iot_zs.F.data[:, 2] == zeros(2)
        @test iot_zs.F_Y.data == YQ_SUT

        m_zs = @test_logs (:warn, r"1 of 4 sectors have zero total output") Juliora.assemble_mrio!(;
            Z = iot_zs.Z, Y = iot_zs.Y, VA = iot_zs.VA, F = iot_zs.F, F_Y = iot_zs.F_Y,
        )
        @test m_zs.X.data == [1.5, 0.0, 1.5, 1.5]
        @test m_zs.A.data[:, 2] == zeros(4)
        @test m_zs.env.A.data[:, 2] == zeros(2)
        @test m_zs.env.F_Y.data == YQ_SUT
        @test !any(isnan, m_zs.A.data)
        @test !any(isnan, m_zs.env.A.data)
    end
end

@testset "GLORIA JLD2 cache" begin
    indices = DataFrame(CountryCode = ["AAA"], Sector = ["test"])
    fd_indices = DataFrame(CountryCode = ["AAA"], Category = ["final"])
    va_indices = DataFrame(CountryCode = ["AAA"], Category = ["value"])
    sat_indices = DataFrame(CountryCode = ["AAA"], Stressor = ["co2"])
    # Build via assemble_mrio with environmental flows F so the MRIO carries a
    # real environmental extension for cache round-trip coverage.
    Z_entry = Juliora.MatrixEntry([0.2;;], indices, indices)
    Y_entry = Juliora.MatrixEntry([1.0;;], fd_indices, indices)
    VA_entry = Juliora.MatrixEntry([2.0;;], indices, va_indices)
    F_entry = Juliora.MatrixEntry([3.0;;], indices, sat_indices)
    F_Y_entry = Juliora.MatrixEntry([4.5;;], fd_indices, sat_indices)
    mrio = Juliora.assemble_mrio(; Z = Z_entry, Y = Y_entry, VA = VA_entry, F = F_entry, F_Y = F_Y_entry)
    # Materialize L and its inverse before saving to verify L is never written to cache.
    @test Juliora.solve_leontief(mrio.L, [1.0]) ≈ [1.2]
    _ = mrio.L.data
    @test mrio.L.factorization_cache[] !== nothing
    @test mrio.L.inverse_cache[] !== nothing

    mktempdir() do tmpdir
        cache = joinpath(tmpdir, "nested", "mrio.jld2")
        @test Juliora.save_gloria_cache(cache, mrio) == cache

        # Verify v3 schema on disk and that L is never stored
        JLD2.jldopen(cache, "r") do file
            @test file["schema"] == P.GLORIA_CACHE_SCHEMA
            @test file["schema_version"] == 3
            @test !haskey(file, "L")
            @test !haskey(file, "mrio")
            @test all(k -> haskey(file, k), ("A", "T", "VA", "FD", "X", "env"))
        end

        loaded = Juliora.load_gloria_cache(cache)
        @test loaded isa Juliora.MRIO
        @test loaded.T.data == mrio.T.data
        @test loaded.A.data == mrio.A.data
        @test loaded.VA.data == mrio.VA.data
        @test loaded.FD.data == mrio.FD.data
        @test loaded.X.data == mrio.X.data
        @test loaded.env.F.data == mrio.env.F.data
        @test loaded.env.A.data == mrio.env.A.data
        @test loaded.env.F_Y isa Juliora.MatrixEntry
        @test loaded.env.F_Y.data == mrio.env.F_Y.data
        @test loaded.env.F_Y.col_indices == mrio.env.F_Y.col_indices
        @test loaded.env.F_Y.row_indices == mrio.env.F_Y.row_indices
        @test loaded.T.row_indices == mrio.T.row_indices
        @test haskey(loaded.T.row_lookup, (CountryCode = "AAA", Sector = "test"))
        # Loaded L must be lazy (not factored until first use)
        @test loaded.L isa Juliora.LeontiefFactorization
        @test loaded.L.factorization_cache[] === nothing
        @test loaded.L.inverse_cache[] === nothing
        @test Juliora.solve_leontief(loaded.L, [1.0]) ≈ [1.2]
        @test loaded.L.factorization_cache[] !== nothing
        @test Juliora.Gloria(cache) isa Juliora.MRIO
        @test Juliora.Gloria(cache, 60, 2019) isa Juliora.MRIO

        alias = joinpath(tmpdir, "mrio.jdl2")
        @test Juliora.save_gloria_cache(mrio, alias) == alias
        @test Juliora.load_gloria_cache(alias).T.data == mrio.T.data

        # Non-square MRIO round trip preserves L === nothing and env === nothing
        ns_col = DataFrame(CountryCode = ["AAA", "BBB"], Sector = ["s1", "s2"])
        ns_mrio = Juliora.MRIO(;
            Z = Juliora.MatrixEntry([0.2 0.3], ns_col, indices),
            Y = Y_entry,
            VA = Juliora.MatrixEntry([1.0 2.0], ns_col, va_indices),
            X = [1.0, 2.0],
        )
        ns_cache = joinpath(tmpdir, "nonsquare.jld2")
        @test Juliora.save_gloria_cache(ns_cache, ns_mrio) == ns_cache
        ns_loaded = Juliora.load_gloria_cache(ns_cache)
        @test ns_loaded.L === nothing
        @test ns_loaded.env === nothing
        @test ns_loaded.A.data ≈ ns_mrio.A.data

        # Existing valid caches are replaced, while a directory target is not.
        replacement = Juliora.MRIO(;
            Z = Juliora.MatrixEntry([0.3;;], indices, indices),
            Y = Juliora.MatrixEntry([1.0;;], fd_indices, indices),
            VA = Juliora.MatrixEntry([2.0;;], va_indices, indices)
        )
        @test Juliora.save_gloria_cache(cache, replacement) == cache
        @test Juliora.load_gloria_cache(cache).T.data == [0.3;;]
        directory_cache = joinpath(tmpdir, "protected.jld2")
        mkpath(directory_cache)
        marker = joinpath(directory_cache, "keep.txt")
        write(marker, "keep")
        @test_throws ArgumentError Juliora.save_gloria_cache(directory_cache, mrio)
        @test read(marker, String) == "keep"
        @test_throws ArgumentError Juliora.load_gloria_cache(directory_cache)

        malformed = joinpath(tmpdir, "malformed.jld2")
        write(malformed, "not a JLD2 file")
        @test_throws Exception Juliora.load_gloria_cache(malformed)
        wrong_schema = joinpath(tmpdir, "wrong.jld2")
        JLD2.jldopen(wrong_schema, "w") do file
            file["schema"] = "other"
            file["schema_version"] = 3
            file["mrio"] = 1
        end
        @test_throws ArgumentError Juliora.load_gloria_cache(wrong_schema)
        missing_fields = joinpath(tmpdir, "missing_fields.jld2")
        JLD2.jldopen(missing_fields, "w") do file
            file["schema"] = "Juliora.GLORIA.MRIO"
            file["schema_version"] = 3
        end
        @test_throws ArgumentError Juliora.load_gloria_cache(missing_fields)
        wrong_type = joinpath(tmpdir, "wrong_type.jld2")
        JLD2.jldopen(wrong_type, "w") do file
            file["schema"] = "Juliora.GLORIA.MRIO"
            file["schema_version"] = 3
            file["A"] = 1
            file["T"] = mrio.T
            file["VA"] = mrio.VA
            file["FD"] = mrio.FD
            file["X"] = mrio.X
            file["env"] = nothing
        end
        @test_throws ArgumentError Juliora.load_gloria_cache(wrong_type)
        # Version-1 and version-2 caches are rejected with the stale/re-parse error (not migrated)
        for stale_ver in (1, 2)
            stale_cache = joinpath(tmpdir, "v$(stale_ver)_cache.jld2")
            JLD2.jldopen(stale_cache, "w") do file
                file["schema"] = "Juliora.GLORIA.MRIO"
                file["schema_version"] = stale_ver
                file["mrio"] = mrio
            end
            stale_err = try
                Juliora.load_gloria_cache(stale_cache)
                nothing
            catch err
                err
            end
            @test stale_err isa ArgumentError
            @test occursin("stale or incompatible", stale_err.msg)
            @test occursin("re-parse", stale_err.msg)
        end

        wrong_version = joinpath(tmpdir, "wrong_version.jld2")
        JLD2.jldopen(wrong_version, "w") do file
            file["schema"] = "Juliora.GLORIA.MRIO"
            file["schema_version"] = 999
            file["mrio"] = mrio
        end
        @test_throws ArgumentError Juliora.load_gloria_cache(wrong_version)
        @test_throws ArgumentError Juliora.load_gloria_cache(joinpath(tmpdir, "missing.jld2"))
        @test_throws ArgumentError Juliora.Gloria(tmpdir)
        @test_throws P.ParserError Juliora.Gloria(joinpath(tmpdir, "input.csv"), 60, 2019)
    end
end

@testset "Differential & Thread Safety Testing" begin
    n_reg = 5
    n_sec = 10
    nrows = 2 * n_reg * n_sec # 100
    ncols = nrows
    Random.seed!(1234)

    tl_diff = P.t_layout(n_reg, n_sec)
    dense_mat = zeros(nrows, ncols)
    for i in 1:nrows, j in 1:ncols
        if tl_diff.row_dest[i] == 1 && tl_diff.col_local[1][j] > 0
            # Supply block is diagonal in GLORIA
            if tl_diff.row_local[i] == tl_diff.col_local[1][j]
                dense_mat[i, j] = round(rand() * 100, digits = 2)
            end
        elseif rand() < 0.2
            dense_mat[i, j] = round(rand() * 100, digits = 2)
        end
    end

    csv_io = IOBuffer()
    for i in 1:nrows
        join(csv_io, dense_mat[i, :], ",")
        write(csv_io, "\n")
    end
    csv_bytes = take!(csv_io)

    # Reference run
    S_ref, U_ref = P.parse(P.TFile(), csv_bytes; n_regions = n_reg, n_sectors = n_sec)

    # Concurrent runs (Thread safety check)
    ntasks = 8
    tasks_t = [Threads.@spawn P.parse(P.TFile(), csv_bytes; n_regions = n_reg, n_sectors = n_sec) for _ in 1:ntasks]
    results_t = fetch.(tasks_t)

    for (S_res, U_res) in results_t
        @test S_res == S_ref
        @test U_res == U_ref
    end

    # Do the same for VAFile
    va_rows = 10
    va_dense = zeros(va_rows, ncols)
    for i in 1:va_rows, j in 1:ncols
        if rand() < 0.2
            va_dense[i, j] = round(rand() * 100, digits = 2)
        end
    end
    va_csv_io = IOBuffer()
    for i in 1:va_rows
        join(va_csv_io, va_dense[i, :], ",")
        write(va_csv_io, "\n")
    end
    va_bytes = take!(va_csv_io)

    VA_ref = P.parse(P.VAFile(), va_bytes; n_regions = n_reg, n_sectors = n_sec)
    tasks_va = [Threads.@spawn P.parse(P.VAFile(), va_bytes; n_regions = n_reg, n_sectors = n_sec) for _ in 1:ntasks]
    results_va = fetch.(tasks_va)
    for VA_res in results_va
        @test VA_res == VA_ref
    end

    # Do the same for YFile
    y_cols = 10
    y_dense = zeros(nrows, y_cols)
    for i in 1:nrows, j in 1:y_cols
        if rand() < 0.2
            y_dense[i, j] = round(rand() * 100, digits = 2)
        end
    end
    y_csv_io = IOBuffer()
    for i in 1:nrows
        join(y_csv_io, y_dense[i, :], ",")
        write(y_csv_io, "\n")
    end
    y_bytes = take!(y_csv_io)

    Y_ref = P.parse(P.YFile(), y_bytes; n_regions = n_reg, n_sectors = n_sec)
    tasks_y = [Threads.@spawn P.parse(P.YFile(), y_bytes; n_regions = n_reg, n_sectors = n_sec) for _ in 1:ntasks]
    results_y = fetch.(tasks_y)
    for Y_res in results_y
        @test Y_res == Y_ref
    end

    # ZipReader concurrent read safety of matrix files
    mktempdir() do tmpdir
        zip_path = joinpath(tmpdir, "threads.zip")
        ZipArchives.ZipWriter(zip_path) do w
            ZipArchives.zip_newfile(w, "data.csv")
            write(w, csv_bytes)
        end
        zip_bytes = read(zip_path)
        zip_reader = ZipArchives.ZipReader(zip_bytes)

        st_bytes = ZipArchives.zip_readentry(zip_reader, "data.csv")
        S_st, U_st = P.parse(P.TFile(), st_bytes; n_regions = n_reg, n_sectors = n_sec)

        tasks_zip = [
            Threads.@spawn begin
                    b = ZipArchives.zip_readentry(zip_reader, "data.csv")
                    P.parse(P.TFile(), b; n_regions = n_reg, n_sectors = n_sec)
                end for _ in 1:8
        ]
        mt_zip_results = fetch.(tasks_zip)

        for (S_mt, U_mt) in mt_zip_results
            @test S_mt == S_st
            @test U_mt == U_st
        end
    end
end

@testset "Gloria readme labels" begin
    function build_mini_gloria(
            tmpdir, year, version, region_col;
            write_yq::Bool = true,
            yq_payload::String = "0.1,0.2,0.3,0.4,0.5,0.6\n",
        )
        t_file = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
        y_file = "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"
        va_file = "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"
        sut_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
        mkpath(sut_dir)
        write(joinpath(sut_dir, t_file), "1.0,2.0\n3.0,4.0\n")
        write(joinpath(sut_dir, y_file), "0.5,0.5,0.5,0.5,0.5,0.5\n0.7,0.7,0.7,0.7,0.7,0.7\n")
        write(joinpath(sut_dir, va_file), "0.3,0.0\n")

        sat_dir = joinpath(tmpdir, "GLORIA_Satellite_060_$(year)")
        mkpath(sat_dir)
        q_file = "20250101_120secMother_AllCountries_002_TQ-Results_$(year)_0$(version)_Markup001(full).csv"
        write(joinpath(sat_dir, q_file), "0.1,0.0\n")
        if write_yq
            yq_file = "20250101_120secMother_AllCountries_002_YQ-Results_$(year)_0$(version)_Markup001(full).csv"
            write(joinpath(sat_dir, yq_file), yq_payload)
        end

        readme = joinpath(tmpdir, "GLORIA_ReadMe_0$(version).xlsx")
        XLSX.writetable(
            readme, [
                "Regions" => DataFrame(Region_acronyms = region_col, Region_names = ["Region 1", "Region 2"][1:length(region_col)]),
                "Sectors" => DataFrame(Sector_names = ["S1"]),
                "Value added and final demand" => DataFrame(Value_added_names = Union{String, Missing}["VA1", missing, missing, missing, missing, missing], Final_demand_names = ["FD1", "FD2", "FD3", "FD4", "FD5", "FD6"]),
                "Satellites" => DataFrame(Sat_indicator = ["CO2"], Sat_head_indicator = ["Air"], Sat_unit = ["kg"]),
            ]; overwrite = true
        )
        return readme
    end

    mktempdir() do tmpdir
        year = 2020
        version = 60
        build_mini_gloria(tmpdir, year, version, ["R1"])
        mrio = Juliora.Gloria(tmpdir, version, year)
        @test mrio isa Juliora.MRIO
        @test size(mrio.T.data) == (1, 1)
        @test mrio.env.F_Y isa Juliora.MatrixEntry
        @test size(mrio.env.F_Y.data) == (1, 6)
        @test mrio.env.F_Y.data == [0.1 0.2 0.3 0.4 0.5 0.6]
        @test mrio.env.F_Y.col_indices == mrio.Y.col_indices
        @test mrio.env.F_Y.row_indices == mrio.env.F.row_indices
    end

    # Missing YQ file throws ParserError
    mktempdir() do tmpdir
        year = 2020
        version = 60
        build_mini_gloria(tmpdir, year, version, ["R1"]; write_yq = false)
        @test_throws P.ParserError Juliora.Gloria(tmpdir, version, year)
    end

    # Wrong YQ column count throws ParserError naming the YQ file with expected/actual counts
    mktempdir() do tmpdir
        year = 2020
        version = 60
        build_mini_gloria(tmpdir, year, version, ["R1"]; yq_payload = "0.1,0.2,0.3\n")
        err_cols = try
            Juliora.Gloria(tmpdir, version, year)
            nothing
        catch e
            e
        end
        @test err_cols isa P.ParserError
        @test occursin("YQ-Results", err_cols.msg)
        @test occursin("6", err_cols.msg)
        @test occursin("3", err_cols.msg)
    end

    # Wrong YQ row count throws ParserError
    mktempdir() do tmpdir
        year = 2020
        version = 60
        build_mini_gloria(tmpdir, year, version, ["R1"]; yq_payload = "0.1,0.2,0.3,0.4,0.5,0.6\n1.1,1.2,1.3,1.4,1.5,1.6\n")
        @test_throws P.ParserError Juliora.Gloria(tmpdir, version, year)
    end

    # End-to-end empty-region dropping also drops that region's columns from env.F_Y
    mktempdir() do tmpdir
        year = 2020
        version = 60
        t_file = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
        y_file = "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"
        va_file = "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"
        sut_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
        mkpath(sut_dir)
        # 2 regions x 1 sector => 4x4 T; R2 is completely empty (g=0, U=0)
        write(joinpath(sut_dir, t_file), "0,2,0,0\n1,0,0,0\n0,0,0,0\n0,0,0,0\n")
        write(
            joinpath(sut_dir, y_file),
            "0,0,0,0,0,0,0,0,0,0,0,0\n" *
                "1,1,1,1,1,1,0,0,0,0,0,0\n" *
                "0,0,0,0,0,0,0,0,0,0,0,0\n" *
                "0,0,0,0,0,0,0,0,0,0,0,0\n",
        )
        write(joinpath(sut_dir, va_file), "1,0,0,0\n0,0,0,0\n")

        sat_dir = joinpath(tmpdir, "GLORIA_Satellite_060_$(year)")
        mkpath(sat_dir)
        q_file = "20250101_120secMother_AllCountries_002_TQ-Results_$(year)_0$(version)_Markup001(full).csv"
        yq_file = "20250101_120secMother_AllCountries_002_YQ-Results_$(year)_0$(version)_Markup001(full).csv"
        write(joinpath(sat_dir, q_file), "0.5,0,9.9,0\n")
        write(joinpath(sat_dir, yq_file), "1,2,3,4,5,6,99,99,99,99,99,99\n")

        readme = joinpath(tmpdir, "GLORIA_ReadMe_0$(version).xlsx")
        XLSX.writetable(
            readme, [
                "Regions" => DataFrame(Region_acronyms = ["R1", "R2"], Region_names = ["Region 1", "Region 2"]),
                "Sectors" => DataFrame(Sector_names = ["S1"]),
                "Value added and final demand" => DataFrame(
                    Value_added_names = Union{String, Missing}["VA1", missing, missing, missing, missing, missing],
                    Final_demand_names = ["FD1", "FD2", "FD3", "FD4", "FD5", "FD6"],
                ),
                "Satellites" => DataFrame(Sat_indicator = ["CO2"], Sat_head_indicator = ["Air"], Sat_unit = ["kg"]),
            ]; overwrite = true,
        )

        mrio = Juliora.Gloria(tmpdir, version, year)
        @test Juliora.countries(mrio) == ["R1"]
        @test size(mrio.env.F_Y.data) == (1, 6)
        @test mrio.env.F_Y.data == [1.0 2.0 3.0 4.0 5.0 6.0]
        @test mrio.env.F_Y.col_indices == mrio.Y.col_indices
    end

    # A blank readme cell throws instead of silently shifting labels
    mktempdir() do tmpdir
        year = 2020
        version = 60
        build_mini_gloria(tmpdir, year, version, Union{String, Missing}["", "R2"])
        @test_throws P.ParserError Juliora.Gloria(tmpdir, version, year)
    end

    # Off-diagonal supply entry during full Gloria load names the readme region:sector labels
    mktempdir() do tmpdir
        year = 2020
        version = 60
        t_file = "20240417_120secMother_AllCountries_002_T-Results_$(year)_0$(version)_Markup001(full).csv"
        y_file = "20240417_120secMother_AllCountries_002_Y-Results_$(year)_0$(version)_Markup001(full).csv"
        va_file = "20240417_120secMother_AllCountries_002_V-Results_$(year)_0$(version)_Markup001(full).csv"
        sut_dir = joinpath(tmpdir, "GLORIA_MRIOs_$(version)_$(year)")
        mkpath(sut_dir)
        # 1 region, 2 sectors: industry 1 supplies product 2 with 4.25 (off-diagonal)
        write(joinpath(sut_dir, t_file), "0,0,10.0,4.25\n0,0,0,20.0\n1,2,0,0\n3,4,0,0\n")
        write(joinpath(sut_dir, y_file), "0,0,0,0,0,0\n0,0,0,0,0,0\n1,1,1,1,1,1\n1,1,1,1,1,1\n")
        write(joinpath(sut_dir, va_file), "1,1,0,0\n")

        sat_dir = joinpath(tmpdir, "GLORIA_Satellite_060_$(year)")
        mkpath(sat_dir)
        q_file = "20250101_120secMother_AllCountries_002_TQ-Results_$(year)_0$(version)_Markup001(full).csv"
        yq_file = "20250101_120secMother_AllCountries_002_YQ-Results_$(year)_0$(version)_Markup001(full).csv"
        write(joinpath(sat_dir, q_file), "0.1,0.2,0,0\n")
        write(joinpath(sat_dir, yq_file), "0.1,0.2,0.3,0.4,0.5,0.6\n")

        readme = joinpath(tmpdir, "GLORIA_ReadMe_0$(version).xlsx")
        XLSX.writetable(
            readme, [
                "Regions" => DataFrame(Region_acronyms = ["AAA"], Region_names = ["Region A"]),
                "Sectors" => DataFrame(Sector_names = ["Agri", "Energy"]),
                "Value added and final demand" => DataFrame(
                    Value_added_names = Union{String, Missing}["VA1", missing, missing, missing, missing, missing],
                    Final_demand_names = ["FD1", "FD2", "FD3", "FD4", "FD5", "FD6"],
                ),
                "Satellites" => DataFrame(Sat_indicator = ["CO2"], Sat_head_indicator = ["Air"], Sat_unit = ["kg"]),
            ]; overwrite = true
        )

        err = try
            Juliora.Gloria(tmpdir, version, year)
            nothing
        catch e
            e
        end
        @test err isa P.ParserError
        @test occursin("AAA:Agri", err.msg)
        @test occursin("AAA:Energy", err.msg)
        @test occursin("4.25", err.msg)
    end
end

@testset "Stress & Memory Constraint Testing" begin
    # 1. Stress test with large dimensions (diagonal supply, dense use)
    n_reg = 10
    n_sec = 50
    nrows = 2 * n_reg * n_sec # 1000
    tl_stress = P.t_layout(n_reg, n_sec)
    stress_io = IOBuffer()
    prod_line = join(fill("1.5", nrows), ",") * "\n"
    for i in 1:nrows
        if tl_stress.row_dest[i] == 2
            write(stress_io, prod_line)
        else
            local_i = tl_stress.row_local[i]
            for j in 1:nrows
                j > 1 && write(stress_io, ',')
                col_p = tl_stress.col_local[1][j]
                if col_p == 0 || col_p == local_i
                    write(stress_io, "1.5")
                else
                    write(stress_io, '0')
                end
            end
            write(stress_io, '\n')
        end
    end
    csv_data = take!(stress_io)

    S, U = P.parse(P.TFile(), csv_data; n_regions = n_reg, n_sectors = n_sec)
    @test S isa Diagonal{Float64, Vector{Float64}}
    @test size(S) == (500, 500)
    @test size(U) == (500, 500)
    @test S == Diagonal(fill(1.5, 500))
    @test all(U .== 1.5)

    # 2. Verify no stack overflow with massive token stream in a single line
    # (a single-row VA table: VA row counts are file-sized, so one 10000-field
    # row is valid input; single-row T/Y tables are rejected as malformed)
    large_line_io = IOBuffer()
    for j in 1:10000
        print(large_line_io, Float64(j))
        if j < 10000
            print(large_line_io, ",")
        end
    end
    print(large_line_io, "\n")
    large_line_bytes = take!(large_line_io)

    VA_long = P.parse(P.VAFile(), large_line_bytes; n_regions = 1, n_sectors = 5000)
    @test size(VA_long) == (1, 5000)
    @test VA_long[1, 1] == 1.0
    @test VA_long[1, 5000] == 5000.0
end
