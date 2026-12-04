library(testthat)
library(Juliora)

make_jl_call_entry <- function() {
  col_df <- data.frame(
    CountryCode = c("USA", "CHN"),
    Sector = c("Agr", "Man"),
    stringsAsFactors = FALSE
  )
  row_df <- data.frame(
    CountryCode = c("USA", "CHN"),
    Sector = c("Agr", "Man"),
    stringsAsFactors = FALSE
  )
  MatrixEntry(matrix(c(1, 2, 3, 4), nrow = 2, byrow = TRUE), col_df, row_df)
}

test_that("unwrap_julia_object unwraps all Juliora S3 classes and recurses into plain lists", {
  unwrap <- Juliora:::unwrap_julia_object

  p_me <- structure(list(id = "me"), class = "JuliaProxy")
  p_se <- structure(list(id = "se"), class = "JuliaProxy")
  p_env <- structure(list(id = "env"), class = "JuliaProxy")
  p_lf <- structure(list(id = "lf"), class = "JuliaProxy")
  p_mrio <- structure(list(id = "mrio"), class = "JuliaProxy")
  p_g <- structure(list(id = "graph"), class = "JuliaProxy")
  p_cr <- structure(list(id = "comm"), class = "JuliaProxy")
  p_gme <- structure(list(id = "gme"), class = "JuliaProxy")
  p_gse <- structure(list(id = "gse"), class = "JuliaProxy")

  me <- structure(list(proxy = p_me), class = "MatrixEntry")
  se <- structure(list(proxy = p_se), class = "SeriesEntry")
  env <- structure(list(proxy = p_env), class = "EnvironmentalExtension")
  lf <- structure(list(proxy = p_lf), class = "LeontiefFactorization")
  mrio <- structure(list(), julia_proxy = p_mrio, class = "MRIO")
  g <- structure(list(proxy = p_g), class = "MRIOGraph")
  cr <- structure(list(proxy = p_cr), class = "CommunityResult")
  gme <- structure(list(proxy = p_gme), class = "GroupedMatrixEntry")
  gse <- structure(list(proxy = p_gse), class = "GroupedSeriesEntry")

  expect_identical(unwrap(me), p_me)
  expect_identical(unwrap(se), p_se)
  expect_identical(unwrap(env), p_env)
  expect_identical(unwrap(lf), p_lf)
  expect_identical(unwrap(mrio), p_mrio)
  expect_identical(unwrap(g), p_g)
  expect_identical(unwrap(cr), p_cr)
  expect_identical(unwrap(gme), p_gme)
  expect_identical(unwrap(gse), p_gse)

  # Plain lists (unnamed, named, and deeply nested) are unwrapped recursively
  # while preserving names and non-wrapper values.
  df <- data.frame(a = 1:2, b = c("x", "y"), stringsAsFactors = FALSE)
  nested <- list(
    first = me,
    inner = list(se, mrio = mrio, raw = 42, frame = df),
    empty = list()
  )
  unwrapped <- unwrap(nested)
  expect_identical(names(unwrapped), c("first", "inner", "empty"))
  expect_identical(unwrapped$first, p_me)
  expect_identical(unwrapped$inner[[1]], p_se)
  expect_identical(unwrapped$inner$mrio, p_mrio)
  expect_identical(unwrapped$inner$raw, 42)
  # data.frame and JuliaProxy are classed lists and must pass through intact.
  expect_identical(unwrapped$inner$frame, df)
  expect_s3_class(unwrapped$inner$frame, "data.frame")
  expect_identical(unwrapped$empty, list())
  expect_identical(unwrap(p_me), p_me)
  expect_identical(unwrap(df), df)
  expect_identical(unwrap(NULL), NULL)
  expect_identical(unwrap(as.name("sym")), as.name("sym"))
})

test_that("jl_call translates Julia errors into uniform 'Julia Error:' R errors", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")

  err <- tryCatch(
    Juliora:::jl_call("Base.error", "synthetic failure"),
    error = function(e) e
  )
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "^Julia Error: .*synthetic failure")
  expect_null(conditionCall(err))

  expect_error(
    Juliora:::jl_call("Juliora.nonexistent_function_for_test"),
    "^Julia Error: "
  )
})

test_that("jl_call unwraps top-level and list-nested arguments and respects .wrap", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")

  me <- make_jl_call_entry()
  se <- SeriesEntry(c(10, 20), me$col_indices)

  # Top-level unwrapping + .wrap = FALSE
  row_sums <- Juliora:::jl_call("Juliora.sum_rows", me, .wrap = FALSE)
  expect_equal(as.vector(row_sums), c(3, 7))

  # Default .wrap = TRUE wraps returned Julia proxies into S3 classes;
  # .wrap = FALSE returns the raw JuliaProxy.
  wrapped_res <- Juliora:::jl_call("Juliora.groupby", me, "CountryCode", dims = 1L)
  expect_s3_class(wrapped_res, "GroupedMatrixEntry")

  raw_res <- Juliora:::jl_call("Juliora.groupby", me, "CountryCode", dims = 1L, .wrap = FALSE)
  expect_s3_class(raw_res, "JuliaProxy")
  expect_false(inherits(raw_res, "GroupedMatrixEntry"))

  # Arguments wrapped inside lists are unwrapped before crossing to Julia.
  first_wrapped <- Juliora:::jl_call("Base.first", list(me, se), .wrap = TRUE)
  expect_s3_class(first_wrapped, "MatrixEntry")
  expect_equal(dim(first_wrapped), c(2, 2))
  expect_equal(as.matrix(first_wrapped$data), as.matrix(me$data))

  second_wrapped <- Juliora:::jl_call("Base.last", list(me, se), .wrap = TRUE)
  expect_s3_class(second_wrapped, "SeriesEntry")
  expect_equal(as.vector(second_wrapped$data), c(10, 20))

  # Nested lists unwrap recursively.
  nested_first <- Juliora:::jl_call("Base.first", list(list(me)), .wrap = FALSE)
  inner_me <- Juliora:::jl_call("Base.first", nested_first, .wrap = TRUE)
  expect_s3_class(inner_me, "MatrixEntry")
  expect_equal(as.matrix(inner_me$data), as.matrix(me$data))

  # R name/symbol objects are forwarded safely without evaluation.
  expect_identical(
    Juliora:::jl_call("Base.string", as.name("example_sym"), .wrap = FALSE),
    "example_sym"
  )
})

test_that("String-accepting R bindings work end-to-end without Symbol round trips", {
  skip_if_not(is_julia_available(), "Julia environment not available for testing")

  me <- make_jl_call_entry()

  # groupby with single and multi-column character vectors
  g1 <- groupby(me, "CountryCode", dims = 1)
  expect_s3_class(g1, "GroupedMatrixEntry")
  expect_equal(dim(aggregate(g1, "sum")), c(2, 2))

  g2 <- groupby(me, c("CountryCode", "Sector"), dims = 1)
  expect_s3_class(g2, "GroupedMatrixEntry")
  expect_equal(dim(aggregate(g2, "sum")), c(2, 2))

  # groupby_matrix with single and multi-column character args
  gm1 <- groupby_matrix(me, "CountryCode", agg_func = "sum", rows = TRUE)
  expect_s3_class(gm1, "data.frame")
  expect_equal(sum(gm1$value), 10)

  gm2 <- groupby_matrix(me, "CountryCode", "Sector", agg_func = "sum", rows = TRUE)
  expect_equal(nrow(gm2), 2)
  expect_equal(sum(gm2$value), 10)

  # sum_by_country and sum_by_sector for all three string dimensions
  for (d in c("both", "rows", "cols")) {
    sc <- sum_by_country(me, dimension = d)
    ss <- sum_by_sector(me, dimension = d)
    expect_equal(sum(sc$value), 10)
    expect_equal(sum(ss$value), 10)
  }

  # pivot_matrix_to_wide with single and multi-column row_vars
  wide1 <- pivot_matrix_to_wide(me, "CountryCode", "Sector")
  expect_s3_class(wide1, "data.frame")
  expect_equal(nrow(wide1), 2)

  wide2 <- pivot_matrix_to_wide(me, c("CountryCode", "Sector"), "Sector")
  expect_s3_class(wide2, "data.frame")
  expect_equal(nrow(wide2), 2)
})
