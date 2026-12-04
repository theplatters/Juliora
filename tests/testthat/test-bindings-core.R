library(testthat)
library(Juliora)

# Core R-binding coverage: closures passed to Julia, S3 generics, Symbol
# construction, validation, and wrapper edge cases. Fixture style mirrors
# tests/testthat/test-dplyr_integrations.R.

make_core_entry <- function() {
  col_df <- data.frame(
    CountryCode = c("USA", "CHN", "DEU"),
    Sector = c("Agr", "Man", "Ser"),
    stringsAsFactors = FALSE
  )
  row_df <- data.frame(
    CountryCode = c("USA", "CHN", "DEU"),
    Sector = c("Agr", "Man", "Ser"),
    stringsAsFactors = FALSE
  )
  data_mat <- matrix(c(
    10.0, 20.0, 30.0,
    40.0, 50.0, 60.0,
    70.0, 80.0, 90.0
  ), nrow = 3, ncol = 3, byrow = TRUE)
  MatrixEntry(data_mat, col_df, row_df)
}

make_core_series <- function() {
  col_df <- data.frame(
    CountryCode = c("USA", "CHN", "DEU"),
    Sector = c("Agr", "Man", "Ser"),
    stringsAsFactors = FALSE
  )
  SeriesEntry(c(1.5, 2.5, 3.5), col_df)
}

make_core_mrio <- function() {
  indices <- data.frame(
    CountryCode = c("USA", "CHN"),
    Sector = c("Agr", "Man"),
    stringsAsFactors = FALSE
  )
  fd_indices <- data.frame(Category = "Households", stringsAsFactors = FALSE)
  va_indices <- data.frame(Category = "Value added", stringsAsFactors = FALSE)
  MRIO(
    MatrixEntry(matrix(c(10, 2, 3, 8), nrow = 2, byrow = TRUE), indices, indices),
    MatrixEntry(matrix(c(5, 7), nrow = 2), fd_indices, indices),
    MatrixEntry(matrix(c(4, 6), nrow = 1), indices, va_indices)
  )
}

test_that("filter_rows works with a real R closure and filters values", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  filtered <- filter_rows(me, function(row) row$CountryCode == "USA")

  expect_s3_class(filtered, "MatrixEntry")
  expect_equal(dim(filtered), c(1, 3))
  expect_equal(as.character(filtered$row_indices$CountryCode), "USA")
  expect_equal(as.vector(filtered$data), c(10, 20, 30))
})

test_that("filter_cols works with a real R closure and filters values", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  filtered <- filter_cols(me, function(col) col$Sector == "Man")

  expect_s3_class(filtered, "MatrixEntry")
  expect_equal(dim(filtered), c(3, 1))
  expect_equal(as.character(filtered$col_indices$Sector), "Man")
  expect_equal(as.vector(filtered$data), c(20, 50, 80))
})

test_that("chained filter_cols(filter_rows(...)) replaces removed filter_matrix", {
  expect_false(exists("filter_matrix", envir = asNamespace("Juliora"), inherits = FALSE))

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  filtered <- filter_cols(
    filter_rows(me, function(row) row$CountryCode %in% c("USA", "CHN")),
    function(col) col$Sector %in% c("Agr", "Ser")
  )

  expect_s3_class(filtered, "MatrixEntry")
  expect_equal(dim(filtered), c(2, 2))
  expect_equal(as.vector(filtered$data), c(10, 40, 30, 60))
})

test_that(".closure_mask enforces strict scalar non-NA logical results", {
  df <- data.frame(
    CountryCode = c("USA", "CHN", "DEU"),
    Val = c(10, NA, 30),
    stringsAsFactors = FALSE
  )

  # Normal call
  expect_identical(
    Juliora:::.closure_mask(df, function(row) row$CountryCode != "CHN"),
    c(TRUE, FALSE, TRUE)
  )

  # NA result errors with offending row index
  expect_error(
    Juliora:::.closure_mask(df, function(row) row$Val > 5),
    "row 2"
  )

  # Non-scalar logical result errors with offending row index
  expect_error(
    Juliora:::.closure_mask(df, function(row) c(TRUE, FALSE)),
    "row 1"
  )
  expect_error(
    Juliora:::.closure_mask(df, function(row) logical(0)),
    "row 1"
  )

  # Non-logical result errors with offending row index
  expect_error(
    Juliora:::.closure_mask(df, function(row) if (row$CountryCode == "USA") TRUE else 1),
    "row 2"
  )

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  expect_error(filter_rows(me, function(row) if (row$CountryCode == "CHN") NA else TRUE), "row 2")
  expect_error(filter_cols(me, function(col) c(TRUE, FALSE)), "row 1")
})

test_that("filter helpers reject non-function conditions", {
  expect_error(filter_rows(list(), "not-a-function"), "must be a MatrixEntry")
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  expect_error(filter_rows(me, "USA"), "must be a function")
  expect_error(filter_cols(me, 42), "must be a function")
})

test_that("add_calculated_column works with an R closure", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  out <- add_calculated_column(me, "Big", function(row) row$CountryCode == "USA")

  expect_s3_class(out, "MatrixEntry")
  expect_true("Big" %in% names(out$row_indices))
  expect_equal(out$row_indices$Big, c(TRUE, FALSE, FALSE))
})

test_that("aggregate dispatches on functions and strings with equal values", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  grouped <- groupby(me, "CountryCode")

  # Julia calls the aggregation function as func(block; dims = 1) and needs
  # a row-matrix back, so R closures must follow that convention (base sum
  # returns a scalar and cannot be used here).
  colsum_closure <- function(m, dims = 1) matrix(colSums(m), nrow = 1)
  from_fn <- aggregate(grouped, colsum_closure)
  from_str <- aggregate(grouped, "sum")

  expect_s3_class(from_fn, "MatrixEntry")
  expect_s3_class(from_str, "MatrixEntry")
  # One row per group; every group holds a single original row here.
  expect_equal(dim(from_fn), c(3, 3))
  expect_equal(sort(as.vector(from_fn$data)), sort(as.vector(me$data)))
  expect_equal(sort(as.vector(from_str$data)), sort(as.vector(me$data)))
  expect_error(aggregate(grouped, 42), "must be a function or a single character string")
})

test_that("groupby_matrix accepts an agg_func string", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  df <- groupby_matrix(me, "CountryCode", agg_func = "sum", rows = TRUE)

  expect_s3_class(df, "data.frame")
  expect_equal(nrow(df), 3)
  expect_equal(sum(df$value), sum(me$data))
})

test_that("groupby works with non-syntactic column names", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  col_df <- data.frame(
    CountryCode = c("USA", "CHN", "DEU"),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  col_df[["GDP per capita"]] <- c(10, 20, 30)
  row_df <- col_df
  me <- MatrixEntry(diag(3), col_df, row_df)

  grouped <- groupby(me, "GDP per capita")
  expect_s3_class(grouped, "GroupedMatrixEntry")

  agg <- aggregate(grouped, "sum")
  expect_s3_class(agg, "MatrixEntry")
  expect_equal(dim(agg), c(3, 3))

  df <- groupby_matrix(me, "GDP per capita", agg_func = "sum", rows = TRUE)
  expect_equal(nrow(df), 3)
  expect_equal(sum(df$value), 3)

  out <- add_calculated_column(me, "VA share (%)", function(row) row$CountryCode == "USA")
  expect_true("VA share (%)" %in% names(out$row_indices))
})

test_that("stats::aggregate and base::drop are not masked", {
  expect_equal(
    stats::aggregate(mtcars["mpg"], list(cyl = mtcars$cyl), mean)$mpg,
    as.vector(tapply(mtcars$mpg, mtcars$cyl, mean))
  )
  expect_identical(base::drop(matrix(1:4, 2)), matrix(1:4, 2))

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  grouped <- groupby(me, "CountryCode")

  # Unqualified calls dispatch to the Juliora S3 methods.
  agg <- aggregate(grouped, "sum")
  expect_s3_class(agg, "MatrixEntry")

  # drop is a Juliora generic; the explicit method is called here to test it
  # directly (unqualified dispatch is covered by a separate test below).
  dropped <- drop.MatrixEntry(me, list(CountryCode = "USA"))
  expect_s3_class(dropped, "MatrixEntry")
  expect_equal(dim(dropped), c(2, 3))
  expect_equal(dropped$row_indices$CountryCode, c("CHN", "DEU"))
})

test_that("drop is a Juliora generic: dispatches for entries, delegates to base::drop otherwise", {
  # base::drop behaviour is preserved for plain objects via drop.default
  expect_identical(drop(matrix(1:4, 2)), matrix(1:4, 2))
  expect_identical(drop(array(1:4, c(4, 1))), as.vector(1:4))

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  # unqualified drop() now dispatches to drop.MatrixEntry
  dropped <- drop(me, list(CountryCode = "USA"))
  expect_s3_class(dropped, "MatrixEntry")
  expect_equal(dim(dropped), c(2, 3))
  expect_equal(dropped$row_indices$CountryCode, c("CHN", "DEU"))
})

test_that("drop validates vectorized and NA dims", {
  mock <- structure(list(), class = "MatrixEntry")

  # drop is a Juliora generic; explicit method calls used here to test validation.
  expect_error(drop.MatrixEntry(mock, list(a = 1), dims = c(1, 2)), "must be 1 or 2")
  expect_error(drop.MatrixEntry(mock, list(a = 1), dims = NA), "must be 1 or 2")

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  expect_error(drop.MatrixEntry(me, list(CountryCode = "USA"), dims = c(1, 2)), "must be 1 or 2")
  expect_error(drop.MatrixEntry(me, list(CountryCode = "USA"), dims = NA), "must be 1 or 2")
  expect_error(drop_mut(me, list(CountryCode = "USA"), dims = c(1, 2)), "must be 1 or 2")
  expect_error(
    groupby(me, "CountryCode", dims = c(1, 2)),
    "must be 1 or 2"
  )
})

test_that("se[] returns the data vector", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  se <- make_core_series()

  expect_identical(as.vector(se[]), as.vector(se$data))
  expect_equal(as.vector(se[]), c(1.5, 2.5, 3.5))
})

test_that("drop_mut accepts a list of named lists and mutates in place", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()

  me <- drop_mut(me, list(list(CountryCode = "USA"), list(CountryCode = "CHN")))
  expect_s3_class(me, "MatrixEntry")
  expect_equal(dim(me), c(1, 3))
  expect_equal(as.character(me$row_indices$CountryCode), "DEU")

  me <- drop_mut(me, list(CountryCode = "DEU"))
  expect_equal(dim(me), c(0, 3))

  expect_error(drop_mut(make_core_entry(), list("USA")), "must be a named list")
})

test_that("drop_mut preserves non-syntactic index column names exactly", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  col_df <- data.frame(
    CountryCode = c("USA", "CHN"),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  col_df[["VA share (%)"]] <- c(0.1, 0.2)
  row_df <- col_df
  m <- MatrixEntry(diag(2), col_df, row_df)
  expect_identical(names(m$row_indices), c("CountryCode", "VA share (%)"))

  m <- drop_mut(m, list(CountryCode = "USA"))
  expect_s3_class(m, "MatrixEntry")
  expect_identical(names(m$row_indices), c("CountryCode", "VA share (%)"))
  expect_identical(names(m$col_indices), c("CountryCode", "VA share (%)"))
})

test_that("printing empty entries does not error", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  me <- make_core_entry()
  se <- make_core_series()

  empty_me <- filter_rows(me, function(row) FALSE)
  expect_equal(dim(empty_me), c(0, 3))
  expect_no_error(invisible(capture.output(print(empty_me))))

  empty_se <- se[c(FALSE, FALSE, FALSE)]
  expect_equal(length(empty_se), 0)
  expect_no_error(invisible(capture.output(print(empty_se))))
})

test_that("mrio field access validates names and reads fields", {
  mock <- structure(list(), julia_proxy = NULL, class = "MRIO")
  expect_error(mock$nonexistent, "Valid fields")

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  mrio <- make_core_mrio()
  expect_s3_class(mrio$Z, "MatrixEntry")
  expect_error(mrio$nonexistent, "Valid fields")
  # `$env` is an EnvironmentalExtension at HEAD but becomes NULL once MRIO
  # objects built without environmental data carry `env = nothing`.
  env <- mrio$env
  expect_true(is.null(env) || inherits(env, "EnvironmentalExtension"))
})

test_that("filter.MRIO and filter_sectors return a closed square sub-economy without warnings", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  mrio <- make_core_mrio()

  # Empty selection errors without warnings (no .dims = 2 case)
  expect_error(
    dplyr::filter(mrio, CountryCode == "ZZZ"),
    "empty selection"
  )
  expect_error(
    filter_sectors(mrio, c(FALSE, FALSE)),
    "empty selection"
  )

  # Passing .dims raises an explicit error
  expect_error(
    dplyr::filter(mrio, CountryCode == "USA", .dims = 1),
    "filter\\(\\) on an MRIO always filters sectors on both dimensions; \\.dims is no longer supported"
  )
  expect_error(
    dplyr::filter(mrio, CountryCode == "USA", .dims = 2),
    "\\.dims is no longer supported"
  )

  # Sector-column predicate works (FD/VA lack a Sector column) and emits no warnings
  sub_dplyr <- expect_no_warning(dplyr::filter(mrio, Sector == "Agr"))
  sub_mask <- expect_no_warning(filter_sectors(mrio, c(TRUE, FALSE)))

  for (sub in list(sub_dplyr, sub_mask)) {
    expect_s3_class(sub, "MRIO")
    expect_equal(dim(sub$Z), c(1, 1))
    expect_equal(dim(sub$A), c(1, 1))
    expect_equal(dim(sub$FD), c(1, 1))
    expect_equal(dim(sub$VA), c(1, 1))
    expect_equal(as.character(sub$Z$row_indices$CountryCode), "USA")
    expect_equal(as.character(sub$Z$row_indices$Sector), "Agr")
    expect_equal(as.character(sub$Z$col_indices$CountryCode), "USA")
    expect_equal(as.character(sub$Z$col_indices$Sector), "Agr")
    expect_equal(as.character(sub$FD$col_indices$Category), "Households")
    expect_equal(as.character(sub$VA$row_indices$Category), "Value added")
    expect_equal(as.vector(sub$Z$data), as.vector(mrio$Z$data[1, 1]))
    expect_equal(as.vector(sub$A$data), as.vector(mrio$A$data[1, 1]))
    expect_equal(as.vector(sub$X$data), as.vector(mrio$X$data)[1])
    expect_null(sub$env)
    expect_s3_class(sub$L, "LeontiefFactorization")
    expect_equal(
      as.numeric(solve_leontief(sub$L, matrix(10, nrow = 1, ncol = 1))),
      10 / (1 - as.numeric(sub$A$data[1, 1])),
      tolerance = 1e-10
    )
  }

  # Length-1 mask works on a 1-sector MRIO
  sub_one <- expect_no_warning(filter_sectors(sub_mask, TRUE))
  expect_s3_class(sub_one, "MRIO")
  expect_equal(dim(sub_one$Z), c(1, 1))

  # Multi-sector closed sub-economy: 4 sectors filtered to 2 sectors
  idx4 <- data.frame(
    CountryCode = c("USA", "USA", "DEU", "DEU"),
    Sector = c("Agr", "Man", "Agr", "Man"),
    stringsAsFactors = FALSE
  )
  fd_idx4 <- data.frame(
    CountryCode = c("USA", "DEU"),
    Category = c("Households", "Households"),
    stringsAsFactors = FALSE
  )
  va_idx4 <- data.frame(Category = c("Compensation", "Taxes"), stringsAsFactors = FALSE)
  mrio4 <- MRIO(
    MatrixEntry(
      matrix(c(
        10, 4, 2, 1,
        3, 12, 1, 5,
        1, 2, 8, 3,
        2, 4, 2, 14
      ), nrow = 4, byrow = TRUE),
      idx4, idx4
    ),
    MatrixEntry(
      matrix(c(20, 3, 15, 4, 2, 18, 3, 21), nrow = 4, byrow = TRUE),
      fd_idx4, idx4
    ),
    MatrixEntry(
      matrix(c(15, 10, 12, 14, 9, 9, 8, 9), nrow = 2, byrow = TRUE),
      idx4, va_idx4
    )
  )
  sub2 <- expect_no_warning(dplyr::filter(mrio4, Sector == "Agr"))
  sub2_mask <- expect_no_warning(filter_sectors(mrio4, c(TRUE, FALSE, TRUE, FALSE)))
  expect_equal(dim(sub2$Z), c(2, 2))
  expect_equal(as.character(sub2$Z$row_indices$CountryCode), c("USA", "DEU"))
  expect_equal(as.character(sub2$Z$row_indices$Sector), c("Agr", "Agr"))
  expect_equal(as.matrix(sub2$A$data), as.matrix(sub2_mask$A$data))
  y_vec <- c(10, 20)
  x_sol <- solve_leontief(sub2$L, y_vec)
  expect_equal(as.numeric((diag(2) - as.matrix(sub2$A$data)) %*% x_sol), y_vec, tolerance = 1e-10)
})

test_that("filter_sectors validates R arguments and surfaces Julia errors", {
  expect_error(filter_sectors(list(), c(TRUE, FALSE)), "must be an MRIO object")

  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  mrio <- make_core_mrio()

  expect_error(filter_sectors(mrio, c(1, 0)), "logical vector with no NA values")
  expect_error(filter_sectors(mrio, c(TRUE, NA)), "logical vector with no NA values")
  expect_error(filter_sectors(mrio, matrix(c(TRUE, FALSE), nrow = 1)), "logical vector with no NA values")
  expect_error(filter_sectors(mrio, TRUE), "mask length")
  expect_error(filter_sectors(mrio, c(TRUE, FALSE, TRUE)), "mask length")

  # Non-square MRIO rejected
  row_idx <- data.frame(CountryCode = c("USA", "CHN"), Sector = c("Agr", "Man"), stringsAsFactors = FALSE)
  col_idx <- data.frame(CountryCode = c("USA", "CHN", "DEU"), Sector = c("Agr", "Man", "Ser"), stringsAsFactors = FALSE)
  fd_idx <- data.frame(Category = "Households", stringsAsFactors = FALSE)
  va_idx <- data.frame(Category = "Value added", stringsAsFactors = FALSE)
  m_ns <- MRIO(
    MatrixEntry(matrix(c(10, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE), col_idx, row_idx),
    MatrixEntry(matrix(c(5, 6), nrow = 2), fd_idx, row_idx),
    MatrixEntry(matrix(c(2, 3, 1), nrow = 1), col_idx, va_idx),
    X = c(20, 10, 30)
  )
  expect_error(filter_sectors(m_ns, c(TRUE, FALSE)), "square MRIO")
  expect_error(dplyr::filter(m_ns, CountryCode == "USA"), "square MRIO")
})

test_that("MRIO validates X and requires X for non-square Z", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")
  row_idx <- data.frame(CountryCode = c("USA", "CHN"), Sector = c("Agr", "Man"), stringsAsFactors = FALSE)
  col_idx <- data.frame(CountryCode = c("USA", "CHN", "DEU"), Sector = c("Agr", "Man", "Ser"), stringsAsFactors = FALSE)
  fd_idx <- data.frame(Category = "Households", stringsAsFactors = FALSE)
  va_idx <- data.frame(Category = "Value added", stringsAsFactors = FALSE)
  z_ns <- MatrixEntry(matrix(c(10, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE), col_idx, row_idx)
  y_ns <- MatrixEntry(matrix(c(5, 6), nrow = 2), fd_idx, row_idx)
  va_ns <- MatrixEntry(matrix(c(2, 3, 1), nrow = 1), col_idx, va_idx)

  expect_error(MRIO(z_ns, y_ns, va_ns, X = "bad"), "NULL, a SeriesEntry, or a numeric vector")
  expect_error(MRIO(z_ns, y_ns, va_ns), "explicit total output")

  m_vec <- MRIO(z_ns, y_ns, va_ns, X = c(20, 10, 30))
  expect_s3_class(m_vec, "MRIO")
  expect_null(m_vec$L)
  expect_equal(as.vector(m_vec$X$data), c(20, 10, 30))

  x_ser <- SeriesEntry(c(20, 10, 30), col_idx)
  m_ser <- MRIO(z_ns, y_ns, va_ns, X = x_ser)
  expect_s3_class(m_ser, "MRIO")
  expect_null(m_ser$L)
  expect_equal(as.vector(m_ser$X$data), c(20, 10, 30))
})

test_that("EnvironmentalExtension exposes F_Y as MatrixEntry when present and NULL when absent", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")

  # Loaded MRIO (via Eora) carries F_Y as a MatrixEntry
  eora_dir <- tempfile("juliora_eora_fy_")
  dir.create(eora_dir, recursive = TRUE)
  on.exit(unlink(eora_dir, recursive = TRUE), add = TRUE)

  writeLines(c("1.0,2.0", "3.0,4.0"), file.path(eora_dir, "T.txt"))
  writeLines("10.0,10.0", file.path(eora_dir, "VA.txt"))
  writeLines(c("5.0,6.0", "7.0,8.0"), file.path(eora_dir, "FD.txt"))
  writeLines(c("1\tUSA\tAgr\tPrimary", "2\tCHN\tMan\tSecondary"), file.path(eora_dir, "labels_T.txt"))
  writeLines("1\tCompensation", file.path(eora_dir, "labels_VA.txt"))
  writeLines(c("1\tUSA\tHH\tC1", "2\tCHN\tHH\tC2"), file.path(eora_dir, "labels_FD.txt"))
  writeLines("0.5,0.6", file.path(eora_dir, "Q.txt"))
  writeLines("1.25,2.5", file.path(eora_dir, "QY.txt"))
  writeLines("CO2\tFossil", file.path(eora_dir, "labels_Q.txt"))

  loaded <- Eora(eora_dir)
  expect_s3_class(loaded$env, "EnvironmentalExtension")
  expect_s3_class(loaded$env$F_Y, "MatrixEntry")
  expect_equal(dim(loaded$env$F_Y), c(1, 2))
  expect_equal(as.vector(loaded$env$F_Y$data), c(1.25, 2.5))
  expect_equal(loaded$env$F_Y$col_indices, loaded$FD$col_indices)
  expect_equal(loaded$env$F_Y$row_indices, loaded$env$F$row_indices)

  printed_with_fy <- paste(capture.output(print(loaded$env)), collapse = "\n")
  expect_match(printed_with_fy, "F_Y \\(final-demand direct impacts\\)")

  # EnvironmentalExtension constructed without F_Y exposes NULL and omits F_Y in print
  env_no_fy_proxy <- JuliaConnectoR::juliaCall(
    "Juliora.EnvironmentalExtension",
    loaded$env$F$proxy,
    loaded$env$A$proxy
  )
  env_no_fy <- Juliora:::wrap_julia_object(env_no_fy_proxy)
  expect_s3_class(env_no_fy, "EnvironmentalExtension")
  expect_null(env_no_fy$F_Y)

  printed_no_fy <- paste(capture.output(print(env_no_fy)), collapse = "\n")
  expect_false(grepl("F_Y", printed_no_fy, fixed = TRUE))
})
