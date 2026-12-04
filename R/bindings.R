#' Check if Julia environment is available
#'
#' @title Check Julia availability
#' @description Verifies if a working Julia installation can be found by JuliaConnectoR.
#'
#' @return A logical value indicating whether Julia is available.
#' @export
#'
#' @examples
#' \dontrun{
#' is_julia_available()
#' }
is_julia_available <- function() {
  JuliaConnectoR::juliaSetupOk()
}

#' Load and construct complete Eora MRIO database
#'
#' @title Load Eora database
#' @description Load and construct complete Eora MRIO database from a file directory.
#'
#' @param path A character string representing the directory path containing Eora database files.
#'
#' @return An MRIO object wrapping the Julia MRIO database.
#' @export
#'
#' @examples
#' \dontrun{
#' eora_db <- Eora("data/2017/")
#' }
Eora <- function(path) {
  if (!is.character(path) || length(path) != 1) {
    stop("Argument 'path' must be a single character string.", call. = FALSE)
  }
  path <- normalizePath(path, mustWork = FALSE)

  jl_call("Juliora.Eora", path)
}

#' Load and construct complete Gloria MRIO database
#'
#' @title Load Gloria database
#' @description Load and construct a complete GLORIA MRIO database from a
#'   `.jld2`/`.jdl2` cache, an unzipped folder (year folder or its parent), or
#'   a direct MRIO `.zip` archive. When both an unzipped folder and a `.zip`
#'   archive exist, the unzipped folder wins. The ZIP path inflates entries
#'   serially; the fast routes are unzipping once (memory-mapped folder reads)
#'   or using the JLD2 cache.
#'
#' @param path A character string representing a `.jld2`/`.jdl2` cache file,
#'   a GLORIA year folder or its parent folder, or a direct MRIO `.zip` archive.
#' @param version An integer specifying the Gloria version (e.g. 60).
#' @param year An integer specifying the database year.
#'
#' @return An MRIO object wrapping the Julia MRIO database.
#' @export
#'
#' @examples
#' \dontrun{
#' gloria_db <- Gloria("data/GLORIA/2019/", 60, 2019)
#' }
Gloria <- function(path, version, year) {
  if (!is.character(path) || length(path) != 1) {
    stop("Argument 'path' must be a single character string.", call. = FALSE)
  }
  if (!is.numeric(version) || length(version) != 1) {
    stop("Argument 'version' must be an integer.", call. = FALSE)
  }
  if (!is.numeric(year) || length(year) != 1) {
    stop("Argument 'year' must be an integer.", call. = FALSE)
  }
  path <- normalizePath(path, mustWork = FALSE)

  jl_call("Juliora.Gloria", path, as.integer(version), as.integer(year))
}

#' Create a new MRIO object from components
#'
#' @title Construct MRIO object
#' @description Create a complete multi-region input-output (MRIO) database structure from transactions, final demand, and value added.
#'
#' @param Z A MatrixEntry representing intermediate transactions.
#' @param Y A MatrixEntry representing final demand.
#' @param VA A MatrixEntry representing value added.
#' @param X Optional SeriesEntry or numeric vector of total output per column of Z (required when Z is non-square).
#'
#' @return An MRIO object wrapping the Julia MRIO database.
#' @export
#'
#' @examples
#' \dontrun{
#' mrio_db <- MRIO(Z_matrix, Y_matrix, VA_matrix)
#' }
MRIO <- function(Z, Y, VA, X = NULL) {
  if (!inherits(Z, "MatrixEntry")) {
    stop("Argument 'Z' must be a MatrixEntry object.", call. = FALSE)
  }
  if (!inherits(Y, "MatrixEntry")) {
    stop("Argument 'Y' must be a MatrixEntry object.", call. = FALSE)
  }
  if (!inherits(VA, "MatrixEntry")) {
    stop("Argument 'VA' must be a MatrixEntry object.", call. = FALSE)
  }
  if (!is.null(X) && !inherits(X, "SeriesEntry") && !(is.numeric(X) && is.null(dim(X)))) {
    stop("Argument 'X' must be NULL, a SeriesEntry, or a numeric vector.", call. = FALSE)
  }

  if (is.null(X)) {
    return(jl_call("Juliora.MRIO", Z = Z, Y = Y, VA = VA))
  }
  x_arg <- if (inherits(X, "SeriesEntry")) X else as.numeric(X)
  jl_call("Juliora.MRIO", Z = Z, Y = Y, VA = VA, X = x_arg)
}

#' Parse Gloria Supply-Use Tables (SUT) files
#'
#' @title Parse Gloria SUT
#' @description Parse GLORIA Supply-Use Tables (SUT) files for a given year
#'   from a year folder, its parent folder, or a direct MRIO `.zip` archive.
#'   When both an unzipped folder and a `.zip` archive exist, the unzipped
#'   folder wins. The ZIP path inflates entries serially; the fast routes are
#'   unzipping once (memory-mapped folder reads) or using the JLD2 cache via
#'   [Gloria()].
#'
#' @param path A character string representing a GLORIA year folder, its parent
#'   folder, or a direct MRIO `.zip` archive.
#' @param year An integer specifying the database year.
#' @param version An integer specifying the Gloria version (default: 60).
#'
#' @return A Julia Tuple proxy of four numeric matrices: S (supply), U (use),
#'   Y (final demand), VA (value added). Julia Tuples cross the R boundary as
#'   opaque proxies (not R lists); extract element `i` with
#'   `JuliaConnectoR::juliaCall("Base.getindex", x, i)`.
#' @export
#'
#' @examples
#' \dontrun{
#' # Returns an opaque Julia Tuple proxy of four raw matrices (S, U, Y, VA),
#' # not an MRIO object. Extract element i via
#' # JuliaConnectoR::juliaCall("Base.getindex", sut, i).
#' sut <- parse_gloria_sut("data/GLORIA/", 2019, version = 60)
#' }
parse_gloria_sut <- function(path, year, version = 60) {
  if (!is.character(path) || length(path) != 1) {
    stop("Argument 'path' must be a single character string.", call. = FALSE)
  }
  if (!is.numeric(year) || length(year) != 1) {
    stop("Argument 'year' must be an integer.", call. = FALSE)
  }
  if (!is.numeric(version) || length(version) != 1) {
    stop("Argument 'version' must be an integer.", call. = FALSE)
  }
  path <- normalizePath(path, mustWork = FALSE)

  jl_call("Juliora.parse_gloria_sut", path, as.integer(year), version = as.integer(version))
}

#' Create a MatrixEntry object
#'
#' @title Construct MatrixEntry object
#' @description Create a MatrixEntry with automatic validation and lookup table generation.
#'
#' @param data A numeric matrix.
#' @param col_indices A data.frame containing column labels and metadata.
#' @param row_indices A data.frame containing row labels and metadata.
#'
#' @return A MatrixEntry object wrapping the Julia MatrixEntry struct.
#' @export
#'
#' @examples
#' \dontrun{
#' col_df <- data.frame(Country = c("USA", "CHN"), Sector = c("Agr", "Man"))
#' row_df <- data.frame(Country = c("USA", "CHN", "DEU"), Sector = c("Agr", "Man", "Ser"))
#' me <- MatrixEntry(matrix(1:6, 3, 2), col_df, row_df)
#' }
MatrixEntry <- function(data, col_indices, row_indices) {
  if (!is.matrix(data)) {
    stop("Argument 'data' must be a matrix.", call. = FALSE)
  }
  if (!is.data.frame(col_indices)) {
    stop("Argument 'col_indices' must be a data.frame.", call. = FALSE)
  }
  if (!is.data.frame(row_indices)) {
    stop("Argument 'row_indices' must be a data.frame.", call. = FALSE)
  }

  jl_call("Juliora.MatrixEntry", data, col_indices, row_indices)
}

#' Create a SeriesEntry object
#'
#' @title Construct SeriesEntry object
#' @description Create a SeriesEntry with automatic validation and lookup table generation.
#'
#' @param data A numeric vector.
#' @param col_indices A data.frame containing labels and metadata.
#'
#' @return A SeriesEntry object wrapping the Julia SeriesEntry struct.
#' @export
#'
#' @examples
#' \dontrun{
#' col_df <- data.frame(Country = c("USA", "CHN"), Sector = c("Agr", "Man"))
#' se <- SeriesEntry(c(100.0, 200.0), col_df)
#' }
SeriesEntry <- function(data, col_indices) {
  if (!is.numeric(data)) {
    stop("Argument 'data' must be a numeric vector.", call. = FALSE)
  }
  if (!is.data.frame(col_indices)) {
    stop("Argument 'col_indices' must be a data.frame.", call. = FALSE)
  }

  jl_call("Juliora.SeriesEntry", data, col_indices)
}

#' Solve a Leontief system
#'
#' @title Solve a Leontief system
#' @description Solve a Leontief system for one or more final-demand scenarios
#' using an existing LeontiefFactorization.
#'
#' @param factorization A LeontiefFactorization object.
#' @param final_demand A numeric vector, or a numeric matrix whose columns are
#'   final-demand scenarios.
#'
#' @return A numeric vector for vector input, or a numeric matrix with the same
#'   dimensions as `final_demand` for matrix input.
#' @export
#'
#' @examples
#' \dontrun{
#' production <- solve_leontief(mrio$L, c(100, 200))
#' scenario_production <- solve_leontief(mrio$L, matrix(c(100, 200, 50, 75), nrow = 2))
#' }
solve_leontief <- function(factorization, final_demand) {
  if (!inherits(factorization, "LeontiefFactorization")) {
    stop("Argument 'factorization' must be a LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.numeric(final_demand) || (!is.null(dim(final_demand)) && !is.matrix(final_demand))) {
    stop("Argument 'final_demand' must be a numeric vector or matrix.", call. = FALSE)
  }

  matrix_input <- is.matrix(final_demand)
  final_demand_arg <- if (matrix_input) final_demand else as.numeric(final_demand)
  res <- jl_call("Juliora.solve_leontief", factorization, final_demand_arg, .wrap = FALSE)

  if (matrix_input) as.matrix(res) else as.vector(res)
}

#' Sum matrix rows
#'
#' @title Sum matrix rows
#' @description Calculate the sum of every row of a numeric matrix or
#' MatrixEntry using the Julia backend.
#'
#' @param x A numeric matrix or MatrixEntry.
#'
#' @return A numeric vector with one value per row of `x`.
#' @export
#'
#' @examples
#' \dontrun{
#' sum_rows(matrix(1:6, nrow = 2))
#' }
sum_rows <- function(x) {
  matrix_entry <- inherits(x, "MatrixEntry")
  if (!matrix_entry && (!is.matrix(x) || !is.numeric(x))) {
    stop("Argument 'x' must be a numeric matrix or MatrixEntry.", call. = FALSE)
  }

  as.vector(jl_call("Juliora.sum_rows", x, .wrap = FALSE))
}

#' Sum matrix columns
#'
#' @title Sum matrix columns
#' @description Calculate the sum of every column of a numeric matrix or
#' MatrixEntry using the Julia backend.
#'
#' @param x A numeric matrix or MatrixEntry.
#'
#' @return A numeric vector with one value per column of `x`.
#' @export
#'
#' @examples
#' \dontrun{
#' sum_cols(matrix(1:6, nrow = 2))
#' }
sum_cols <- function(x) {
  matrix_entry <- inherits(x, "MatrixEntry")
  if (!matrix_entry && (!is.matrix(x) || !is.numeric(x))) {
    stop("Argument 'x' must be a numeric matrix or MatrixEntry.", call. = FALSE)
  }

  as.vector(jl_call("Juliora.sum_cols", x, .wrap = FALSE))
}

#' Group a MatrixEntry by columns in indices
#'
#' @title Group MatrixEntry
#' @description Group row or column indices of a MatrixEntry by specified columns.
#'
#' @param m A MatrixEntry object.
#' @param cols A character vector of column names to group by.
#' @param dims An integer specifying the dimension: 1 for rows, 2 for columns (default: 1).
#'
#' @return A GroupedMatrixEntry proxy object.
#' @export
#'
#' @examples
#' \dontrun{
#' gm <- groupby(me, c("Country"))
#' }
groupby <- function(m, cols, dims = 1) {
  if (!inherits(m, "MatrixEntry")) {
    stop("Argument 'm' must be a MatrixEntry object.", call. = FALSE)
  }
  if (!is.character(cols)) {
    stop("Argument 'cols' must be a character vector of column names.", call. = FALSE)
  }
  if (length(dims) != 1 || is.na(dims) || !dims %in% c(1, 2)) {
    stop("Argument 'dims' must be 1 or 2.", call. = FALSE)
  }

  jl_call("Juliora.groupby", m, cols, dims = as.integer(dims))
}

#' Aggregate a GroupedMatrixEntry using a function
#'
#' @title Aggregate GroupedMatrixEntry
#' @description Aggregate matrix data grouped by groupby.
#'
#' @param x A GroupedMatrixEntry object.
#' @param func An aggregation. Either a character string naming a Julia function
#'   (e.g. `"sum"`, `"mean"`, `"median"`, `"std"`, `"var"`, `"min"`, `"max"`), or
#'   one of the base/stats R functions `sum`, `mean`, `min`, `max`, `median`,
#'   `var`, `sd` (these are mapped to their Julia equivalents). A custom R
#'   closure is forwarded as a callback and must accept `(matrix, dims)` and
#'   return the matrix reduced along `dims`.
#' @param ... Unused, for S3 consistency with \code{\link[stats]{aggregate}}.
#'
#' @return A MatrixEntry object.
#' @exportS3Method stats::aggregate
#' @importFrom stats aggregate
#'
#' @examples
#' \dontrun{
#' aggregated <- aggregate(gm, "sum")
#' }
aggregate.GroupedMatrixEntry <- function(x, func, ...) {
  if (!inherits(x, "GroupedMatrixEntry")) {
    stop("Argument 'x' must be a GroupedMatrixEntry object.", call. = FALSE)
  }

  # Character strings are passed through to Julia's `aggregate` AbstractString
  # method (resolved via `Juliora.string_to_func`). Common R aggregation
  # functions are mapped to those same strings for correct, fast reduction;
  # any other R closure is passed directly as a JuliaConnectoR callback (it must
  # accept `(matrix, dims)` and return a matrix reduced along `dims`).
  func_jl <- if (is.character(func) && length(func) == 1 && !is.na(func)) {
    func
  } else if (is.function(func)) {
    mapped <- .julia_agg_name(func)
    if (!is.null(mapped)) mapped else func
  } else {
    stop("Argument 'func' must be a function or a single character string naming a Julia function.", call. = FALSE)
  }

  jl_call("Juliora.aggregate", x, func_jl)
}

#' Filter rows of a MatrixEntry based on a condition function
#'
#' @title Filter rows of MatrixEntry
#' @description Filter rows based on a condition function applied to row indices.
#'
#' @param m A MatrixEntry object.
#' @param condition_func A function that takes a list (row of index data.frame) and returns a logical value.
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' filtered <- filter_rows(me, function(row) row$Country == "USA")
#' }
filter_rows <- function(m, condition_func) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.function(condition_func)) {
    stop("Argument 'condition_func' must be a function.", call. = FALSE)
  }

  # The R closure is passed directly: JuliaConnectoR forwards it to Julia via
  # its callback mechanism.
  jl_call("Juliora.filter_rows", m, condition_func)
}

#' Filter columns of a MatrixEntry based on a condition function
#'
#' @title Filter columns of MatrixEntry
#' @description Filter columns based on a condition function applied to column indices.
#'
#' @param m A MatrixEntry object.
#' @param condition_func A function that takes a list (column of index data.frame) and returns a logical value.
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' filtered <- filter_cols(me, function(col) col$Country == "CHN")
#' }
filter_cols <- function(m, condition_func) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.function(condition_func)) {
    stop("Argument 'condition_func' must be a function.", call. = FALSE)
  }

  # The R closure is passed directly: JuliaConnectoR forwards it to Julia via
  # its callback mechanism.
  jl_call("Juliora.filter_cols", m, condition_func)
}

#' Drop redundant dimensions, or drop rows/columns from Juliora objects
#'
#' @title Drop
#' @description An S3 generic. For base R objects (matrices, arrays) it delegates
#'   to [base::drop] and removes length-1 dimensions. For Juliora objects
#'   (`MatrixEntry`, `LeontiefFactorization`) it drops rows or columns selected by
#'   a named list (NamedTuple) or list of named lists. Defining `drop` as a
#'   generic (with a `default` that calls [base::drop]) preserves the base R
#'   behaviour of `drop(x)` while enabling dispatch for Juliora types.
#'
#' @param x An R object, or a `MatrixEntry`/`LeontiefFactorization`.
#' @param ... Further arguments passed to methods.
#'
#' @return For base objects, the object with length-1 dimensions dropped. For
#'   Juliora objects, a new object with the selected rows/columns removed.
#' @export
drop <- function(x, ...) {
  UseMethod("drop")
}

#' @rdname drop
#' @export
drop.default <- function(x, ...) {
  base::drop(x)
}

#' Drop rows or columns from a MatrixEntry
#'
#' @title Drop rows or columns
#' @description Drop rows or columns from a MatrixEntry using a named list (NamedTuple) or list of named lists.
#'
#' @param x A MatrixEntry object.
#' @param indices A named list (representing a NamedTuple) or a list of named lists (representing a vector of NamedTuples).
#' @param dims An integer specifying the dimension: 1 for rows, 2 for columns (default: 1).
#' @param ... Unused, for S3 consistency with \code{\link[base]{drop}}.
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' dropped <- drop(me, list(Country = "USA"), dims = 1)
#' }
drop.MatrixEntry <- function(x, indices, dims = 1, ...) {
  if (!inherits(x, "MatrixEntry")) {
    stop("Argument 'x' must be a MatrixEntry object.", call. = FALSE)
  }
  if (length(dims) != 1 || is.na(dims) || !dims %in% c(1, 2)) {
    stop("Argument 'dims' must be 1 or 2.", call. = FALSE)
  }

  drop_impl(x, indices, dims)
}

#' Drop rows or columns from a LeontiefFactorization
#'
#' @title Drop LeontiefFactorization rows or columns
#' @description Drop rows or columns from a LeontiefFactorization using a named list (NamedTuple) or list of named lists.
#'
#' @param x A LeontiefFactorization object.
#' @param indices A named list (representing a NamedTuple) or a list of named lists (representing a vector of NamedTuples).
#' @param dims An integer specifying the dimension: 1 for rows, 2 for columns (default: 1).
#' @param ... Unused, for S3 consistency with \code{\link[base]{drop}}.
#'
#' @return A LeontiefFactorization object.
#' @export
#'
#' @examples
#' \dontrun{
#' dropped <- drop(lf, list(Country = "USA"), dims = 1)
#' }
drop.LeontiefFactorization <- function(x, indices, dims = 1, ...) {
  if (!inherits(x, "LeontiefFactorization")) {
    stop("Argument 'x' must be a LeontiefFactorization object.", call. = FALSE)
  }
  if (length(dims) != 1 || is.na(dims) || !dims %in% c(1, 2)) {
    stop("Argument 'dims' must be 1 or 2.", call. = FALSE)
  }

  drop_impl(x, indices, dims)
}

#' Shared implementation for drop S3 methods
#'
#' @param m A MatrixEntry or LeontiefFactorization object.
#' @param indices A named list or a list of named lists.
#' @param dims A validated dimension (1 or 2).
#' @return A wrapped Julia object.
#' @noRd
#' @keywords internal
drop_impl <- function(m, indices, dims) {
  indices_jl <- if (!is.null(names(indices))) {
    to_named_tuple(indices)
  } else {
    to_named_tuple_vector(indices)
  }

  jl_call("Juliora.drop", m, indices_jl, dims = as.integer(dims))
}

#' Drop rows or columns from a MatrixEntry in place (modifies the object)
#'
#' @title Drop rows or columns in-place
#' @description Modifies a MatrixEntry object in-place by dropping rows or columns.
#'
#' The underlying Julia object is mutated in place: ALL R references sharing
#' the same Julia proxy observe the change. Note that cached index
#' data.frames of OTHER R wrapper copies are NOT refreshed, so reassignment
#' (`m <- drop_mut(m, ...)`) is the safe idiom.
#'
#' @param m A MatrixEntry object.
#' @param indices A named list (representing a NamedTuple) or a list of named lists (representing a vector of NamedTuples).
#' @param dims An integer specifying the dimension: 1 for rows, 2 for columns (default: 1).
#'
#' @return The modified MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' m <- drop_mut(m, list(Country = "USA"), dims = 1)
#' }
drop_mut <- function(m, indices, dims = 1) {
  if (!inherits(m, "MatrixEntry")) {
    stop("Argument 'm' must be a MatrixEntry object.", call. = FALSE)
  }
  if (length(dims) != 1 || is.na(dims) || !dims %in% c(1, 2)) {
    stop("Argument 'dims' must be 1 or 2.", call. = FALSE)
  }

  # Accept the same index forms as `drop`: a single named list becomes one
  # NamedTuple, an (unnamed) list of named lists becomes one NamedTuple per
  # element. Julia's `drop!` only takes a single NamedTuple, so multiple keys
  # are applied with repeated in-place calls.
  index_list <- if (!is.null(names(indices))) {
    list(to_named_tuple(indices))
  } else if (is.list(indices) && length(indices) > 0 &&
      all(vapply(indices, function(el) is.list(el) && !is.null(names(el)), logical(1)))) {
    lapply(indices, to_named_tuple)
  } else {
    stop("Argument 'indices' must be a named list or a list of named lists.", call. = FALSE)
  }

  proxy <- m
  for (indices_jl in index_list) {
    proxy <- jl_call("Juliora.drop!", proxy, indices_jl, dims = as.integer(dims), .wrap = FALSE)
  }

  # Update R S3 object's native fields
  m$col_indices <- .julia_df_to_dataframe(jl_call("Base.getproperty", m, JuliaConnectoR::juliaEval(":col_indices"), .wrap = FALSE))
  m$row_indices <- .julia_df_to_dataframe(jl_call("Base.getproperty", m, JuliaConnectoR::juliaEval(":row_indices"), .wrap = FALSE))

  return(m)
}

#' Subset a MatrixEntry by condition functions
#'
#' @title Filter both dimensions of MatrixEntry
#' @description Filter both rows and columns using separate condition functions.
#'
#' @param m A MatrixEntry object.
#' @param row_condition A function that takes a list (row of row_indices) and returns a logical.
#' @param col_condition A function that takes a list (column of col_indices) and returns a logical.
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' filtered <- filter_matrix(me, function(r) r$Country == "USA", function(c) c$Sector == "Agr")
#' }
filter_matrix <- function(m, row_condition, col_condition) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.function(row_condition) || !is.function(col_condition)) {
    stop("Row and column conditions must be functions.", call. = FALSE)
  }

  # R closures are passed directly: JuliaConnectoR forwards them to Julia via
  # its callback mechanism.
  jl_call("Juliora.filter_matrix", m, row_condition, col_condition)
}

#' Convert a MatrixEntry to long-form DataFrame
#'
#' @title MatrixEntry to long DataFrame
#' @description Convert a MatrixEntry to long-form DataFrame suitable for R database/tidyverse operations.
#'
#' @param m A MatrixEntry object.
#' @param value_name A character string specifying the name of the value column (default: "value").
#'
#' @return A data.frame with one row per matrix element. Row metadata columns
#'   are prefixed with `row_`, column metadata columns with `col_`, and the
#'   matrix values are in the column named `value_name`.
#' @export
#'
#' @examples
#' \dontrun{
#' df <- to_long_dataframe(me)
#' }
to_long_dataframe <- function(m, value_name = "value") {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.character(value_name) || length(value_name) != 1) {
    stop("Argument 'value_name' must be a single character string.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.to_long_dataframe", m, value_name = value_name, .wrap = FALSE))
}

#' Convert a long-form DataFrame back to MatrixEntry format
#'
#' @title Long DataFrame to MatrixEntry
#' @description Convert a long-form DataFrame back to MatrixEntry format.
#'
#' @param df A data.frame.
#' @param value_col A character string specifying the name of the value column (default: "value").
#' @param row_prefix A character string specifying the row columns prefix (default: "row_").
#' @param col_prefix A character string specifying the column columns prefix (default: "col_").
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' me <- from_long_dataframe(df)
#' }
from_long_dataframe <- function(df, value_col = "value", row_prefix = "row_", col_prefix = "col_") {
  if (!is.data.frame(df)) {
    stop("Argument 'df' must be a data.frame.", call. = FALSE)
  }

  jl_call("Juliora.from_long_dataframe", df, value_col = value_col, row_prefix = row_prefix, col_prefix = col_prefix)
}

#' Group and aggregate matrix data by specified index columns
#'
#' @title Group and aggregate MatrixEntry
#' @description Group and aggregate matrix data by specified index columns.
#'
#' @param m A MatrixEntry object.
#' @param ... Column names (symbols or character strings) to group by.
#' @param agg_func An aggregation: a character string naming a Julia function
#'   (default `"sum"`; e.g. `"mean"`, `"median"`, `"std"`, `"var"`, `"min"`,
#'   `"max"`), or one of the base/stats R functions `sum`, `mean`, `min`, `max`,
#'   `median`, `var`, `sd` (mapped to their Julia equivalents). Any other R
#'   closure is forwarded as a JuliaConnectoR callback.
#' @param rows A logical value indicating whether to group rows (TRUE) or columns (FALSE) (default: TRUE).
#' @param value_name A character string specifying the name of the value column (default: "value").
#'
#' @return A data.frame.
#' @export
#'
#' @examples
#' \dontrun{
#' df <- groupby_matrix(me, "CountryCode", agg_func = "sum")
#' }
groupby_matrix <- function(m, ..., agg_func = "sum", rows = TRUE, value_name = "value") {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }

  grouping_cols <- vapply(list(...), as.character, character(1))
  if (any(!nzchar(grouping_cols))) {
    stop("Grouping columns must be non-empty strings.", call. = FALSE)
  }

  # Character aggregation names are passed straight through to Julia, whose
  # groupby_matrix resolves them via `string_to_func`. Common R aggregation
  # functions are mapped to those same names; any other closure is passed as a
  # JuliaConnectoR callback.
  agg_func_jl <- if (is.character(agg_func)) {
    if (length(agg_func) != 1 || is.na(agg_func)) {
      stop("Argument 'agg_func' must be a single function name or a function.", call. = FALSE)
    }
    agg_func
  } else if (is.function(agg_func)) {
    mapped <- .julia_agg_name(agg_func)
    if (!is.null(mapped)) mapped else agg_func
  } else {
    stop("Argument 'agg_func' must be a function or a character string naming a Julia function.", call. = FALSE)
  }

  as.data.frame(jl_call(
    "Juliora.groupby_matrix",
    m,
    grouping_cols,
    agg_func = agg_func_jl,
    rows = rows,
    value_name = value_name,
    .wrap = FALSE
  ))
}

#' Sum matrix values by country codes
#'
#' @title Sum MatrixEntry by country
#' @description Sum matrix values by country codes.
#'
#' @param m A MatrixEntry object
#' @param dimension A character string indicating the dimension to sum over: "both", "rows", or "cols" (default: "both")
#'
#' @return A data.frame containing the summed values by country
#' @export
#'
#' @examples
#' \dontrun{
#' df <- sum_by_country(me, dimension = "rows")
#' }
sum_by_country <- function(m, dimension = "both") {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (length(dimension) != 1 || is.na(dimension) || !dimension %in% c("both", "rows", "cols")) {
    stop("Argument 'dimension' must be one of 'both', 'rows', or 'cols'.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.sum_by_country", m, dimension = dimension, .wrap = FALSE))
}

#' Sum matrix values by sector codes
#'
#' @title Sum MatrixEntry by sector
#' @description Sum matrix values by sector codes.
#'
#' @param m A MatrixEntry object
#' @param dimension A character string indicating the dimension to sum over: "both", "rows", or "cols" (default: "both")
#'
#' @return A data.frame containing the summed values by sector
#' @export
#'
#' @examples
#' \dontrun{
#' df <- sum_by_sector(me, dimension = "cols")
#' }
sum_by_sector <- function(m, dimension = "both") {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (length(dimension) != 1 || is.na(dimension) || !dimension %in% c("both", "rows", "cols")) {
    stop("Argument 'dimension' must be one of 'both', 'rows', or 'cols'.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.sum_by_sector", m, dimension = dimension, .wrap = FALSE))
}

#' Add a calculated column to row or column indices
#'
#' @title Add calculated column
#' @description Add a calculated column to row or column indices based on existing index values.
#'
#' @param m A MatrixEntry object.
#' @param col_name A character string specifying the name of the new column.
#' @param calculation_func A function that takes a list (row of index data.frame) and returns a value.
#' @param to_rows A logical value indicating whether to add the column to row indices (TRUE) or column indices (FALSE) (default: TRUE).
#'
#' @return A MatrixEntry object.
#' @export
#'
#' @examples
#' \dontrun{
#' me_new <- add_calculated_column(me, "is_developed", function(row) row$Country == "USA")
#' }
add_calculated_column <- function(m, col_name, calculation_func, to_rows = TRUE) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.character(col_name) || length(col_name) != 1) {
    stop("Argument 'col_name' must be a single character string.", call. = FALSE)
  }
  if (!is.function(calculation_func)) {
    stop("Argument 'calculation_func' must be a function.", call. = FALSE)
  }

  # The R closure is passed directly: JuliaConnectoR forwards it to Julia via
  # its callback mechanism.
  jl_call("Juliora.add_calculated_column", m, col_name, calculation_func, to_rows = to_rows)
}

#' Pivot the matrix data to wide format
#'
#' @title Pivot MatrixEntry to wide
#' @description Pivot the matrix data to wide format for analysis or visualization.
#'
#' @param m A MatrixEntry object.
#' @param row_vars A character vector of row variables to keep.
#' @param col_var A character string specifying the column variable to pivot.
#' @param value_var A character string specifying the value column (default: "value").
#'
#' @return A data.frame.
#' @export
#'
#' @examples
#' \dontrun{
#' df_wide <- pivot_matrix_to_wide(me, c("Country"), "Sector")
#' }
pivot_matrix_to_wide <- function(m, row_vars, col_var, value_var = "value") {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }
  if (!is.character(row_vars)) {
    stop("Argument 'row_vars' must be a character vector.", call. = FALSE)
  }
  if (!is.character(col_var) || length(col_var) != 1) {
    stop("Argument 'col_var' must be a single character string.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.pivot_matrix_to_wide", m, row_vars, col_var, value_var, .wrap = FALSE))
}

#' Generate comprehensive summary statistics for the matrix data
#'
#' @title MatrixEntry summary
#' @description Generate comprehensive summary statistics for the matrix data.
#'
#' @param m A MatrixEntry object.
#'
#' @return A data.frame.
#' @export
#'
#' @examples
#' \dontrun{
#' summary_df <- matrix_summary(me)
#' }
matrix_summary <- function(m) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.matrix_summary", m, .wrap = FALSE))
}

#' Generate country-by-country flow summary
#'
#' @title Country summary of MatrixEntry
#' @description Generate country-by-country flow summary for bilateral analysis.
#'
#' @param m A MatrixEntry object.
#'
#' @return A data.frame.
#' @export
#'
#' @examples
#' \dontrun{
#' bilateral_flows <- country_summary(me)
#' }
country_summary <- function(m) {
  if (!is_matrix_entry(m)) {
    stop("Argument 'm' must be a MatrixEntry or LeontiefFactorization object.", call. = FALSE)
  }

  as.data.frame(jl_call("Juliora.country_summary", m, .wrap = FALSE))
}

#' Calculate environmental impact from production
#'
#' @title Environmental impact from production
#' @description Calculate direct environmental impacts for a production vector or production scenario matrix using an MRIO database or environmental extension.
#'
#' @param x An MRIO or EnvironmentalExtension object.
#' @param production A numeric production vector, numeric production matrix, SeriesEntry, or MatrixEntry. Matrix columns are treated as production scenarios.
#'
#' @return A SeriesEntry for vector input, or a MatrixEntry for matrix input.
#' @export
#'
#' @examples
#' \dontrun{
#' impact <- environmental_impact(mrio, production_vector)
#' scenario_impacts <- environmental_impact(mrio$env, production_matrix)
#' }
environmental_impact <- function(x, production) {
  if (!inherits(x, "MRIO") && !inherits(x, "EnvironmentalExtension")) {
    stop("Argument 'x' must be an MRIO or EnvironmentalExtension object.", call. = FALSE)
  }
  if (!is.numeric(production) && !inherits(production, "SeriesEntry") && !inherits(production, "MatrixEntry")) {
    stop("Argument 'production' must be numeric, a SeriesEntry, or a MatrixEntry.", call. = FALSE)
  }
  
  production_arg <- if (is.numeric(production) && !is.matrix(production)) {
    as.numeric(production)
  } else {
    production
  }

  jl_call("Juliora.environmental_impact", x, production_arg)
}

#' Calculate induced production using the Leontief Inverse
#'
#' @title Leontief induced production
#' @description Calculate the production induced by the final demand of specified consumer countries on specified producer countries.
#'
#' @param mrio An MRIO database object.
#' @param consumer_countries A character vector of consumer country codes (default: empty, meaning all consumers).
#' @param producer_countries A character vector of producer country codes (default: empty, meaning all producers).
#'
#' @return A data.frame containing columns CountryCode, Sector, and InducedProduction.
#' @export
#'
#' @examples
#' \dontrun{
#' res <- induced_production(mrio, consumer_countries = c("DEU", "FRA"), producer_countries = c("IND", "BRA"))
#' }
induced_production <- function(mrio, consumer_countries = character(), producer_countries = character()) {
  if (!inherits(mrio, "MRIO")) {
    stop("Argument 'mrio' must be an MRIO object.", call. = FALSE)
  }
  if (!is.character(consumer_countries)) {
    stop("Argument 'consumer_countries' must be a character vector.", call. = FALSE)
  }
  if (!is.character(producer_countries)) {
    stop("Argument 'producer_countries' must be a character vector.", call. = FALSE)
  }
  
  as.data.frame(jl_call(
    "Juliora.induced_production",
    mrio,
    consumer_countries = as.list(consumer_countries),
    producer_countries = as.list(producer_countries),
    .wrap = FALSE
  ))
}

# Internal helper: light validation for the metadata helpers below. Accepts
# Juliora wrapper objects and data.frames; anything else is rejected with a
# helpful native R error.
check_metadata_input <- function(x, fun_name) {
  juliora_classes <- c("MRIO", "MatrixEntry", "SeriesEntry",
    "EnvironmentalExtension", "LeontiefFactorization",
    "GroupedMatrixEntry", "GroupedSeriesEntry")
  if (!is.data.frame(x) && !inherits(x, juliora_classes)) {
    stop("Argument 'x' to '", fun_name, "' must be a Juliora wrapper object (",
      paste(juliora_classes, collapse = ", "), ") or a data.frame.", call. = FALSE)
  }
  invisible(NULL)
}

#' Get unique countries in the MRIO database or data structure
#'
#' @title Get available countries
#' @description Retrieve a character vector of unique country codes/names available in the MRIO database or data structure.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique country codes.
#' @export
#'
#' @examples
#' \dontrun{
#' countries(mrio_db)
#' }
countries <- function(x) {
  check_metadata_input(x, "countries")
  as.character(jl_call("Juliora.countries", x, .wrap = FALSE))
}

#' Get unique countries in the MRIO database or data structure (alias)
#'
#' @title Get available country codes (alias)
#' @description Retrieve a character vector of unique country codes/names available in the MRIO database or data structure.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique country codes.
#' @export
#'
#' @examples
#' \dontrun{
#' country(mrio_db)
#' }
country <- function(x) {
  countries(x)
}

#' Get unique sectors in the MRIO database or data structure
#'
#' @title Get available sectors
#' @description Retrieve the unique sector names available in an Eora or
#' Gloria MRIO database, or another supported Juliora data structure. Both
#' database loaders use the same canonical `Sector` metadata field, so the
#' result has the same representation regardless of the database source.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique sector names, in order of first
#' appearance. Missing metadata values are omitted.
#' @export
#'
#' @examples
#' \dontrun{
#' sectors(mrio_db)
#' }
sectors <- function(x) {
  check_metadata_input(x, "sectors")
  as.character(jl_call("Juliora.sectors", x, .wrap = FALSE))
}

#' Get unique sectors in the MRIO database or data structure (alias)
#'
#' @title Get available sectors (alias)
#' @description Alias for [sectors()]. It returns the same canonical character
#' representation for Eora and Gloria databases.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique sector names, in order of first
#' appearance. Missing metadata values are omitted.
#' @export
#'
#' @examples
#' \dontrun{
#' sector(mrio_db)
#' }
sector <- function(x) {
  sectors(x)
}

#' Get unique stressors in the MRIO database or environmental extension
#'
#' @title Get available stressors
#' @description Retrieve a character vector of unique stressor names available in the MRIO database or environmental extension.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique stressor names.
#' @export
#'
#' @examples
#' \dontrun{
#' stressors(mrio_db)
#' }
stressors <- function(x) {
  check_metadata_input(x, "stressors")
  as.character(jl_call("Juliora.stressors", x, .wrap = FALSE))
}

#' Get unique stressors in the MRIO database or environmental extension (alias)
#'
#' @title Get available stressors (alias)
#' @description Retrieve a character vector of unique stressor names available in the MRIO database or environmental extension.
#'
#' @param x An MRIO, MatrixEntry, SeriesEntry, EnvironmentalExtension, or data.frame object.
#'
#' @return A character vector of unique stressor names.
#' @export
#'
#' @examples
#' \dontrun{
#' stressor(mrio_db)
#' }
stressor <- function(x) {
  stressors(x)
}

#' Filter an MRIO database to a closed sub-economy
#'
#' @title Filter MRIO sectors
#' @description Filter an MRIO database to a closed sub-economy defined by a
#'   logical sector mask. The same mask is applied to both rows and columns of
#'   `A` and `T`, rows of `FD` (final-demand columns untouched), columns of `VA`
#'   (value-added rows untouched), `X`, and columns of `env$F` and `env$A`
#'   (stressor rows untouched; `NULL` is preserved when the parent has no
#'   environmental extension). Every field is sliced from the parent rather than
#'   re-derived, and `L` is a new lazy `LeontiefFactorization` of `A_sub`.
#'
#'   Excluded sectors are treated as exogenous: their supply chains leak out of
#'   the filtered system, so `X` of the filtered MRIO differs from
#'   `rowSums(Z) + rowSums(Y)` by intermediate sales to excluded sectors. If you
#'   want global multipliers restricted to a subset rather than a closed
#'   sub-economy, use [induced_production()] on the full MRIO.
#'
#' @param mrio An MRIO object.
#' @param mask A logical vector with one entry per sector (no `NA` values).
#'
#' @return A square MRIO object representing the closed sub-economy.
#' @export
#'
#' @examples
#' \dontrun{
#' mask <- mrio$Z$row_indices$Sector == "Agriculture"
#' sub_mrio <- filter_sectors(mrio, mask)
#' }
filter_sectors <- function(mrio, mask) {
  if (!inherits(mrio, "MRIO")) {
    stop("Argument 'mrio' must be an MRIO object.", call. = FALSE)
  }
  if (!is.logical(mask) || !is.null(dim(mask)) || anyNA(mask)) {
    stop("Argument 'mask' must be a logical vector with no NA values.", call. = FALSE)
  }

  # Length-1 R logicals cross JuliaConnectoR as scalar Bool rather than
  # Vector{Bool}; wrap them so Julia always receives an AbstractVector{Bool}.
  mask_jl <- if (length(mask) == 1L) {
    jl_call("Base.vect", as.logical(mask), .wrap = FALSE)
  } else {
    as.logical(mask)
  }

  jl_call("Juliora.filter_sectors", mrio, mask_jl)
}

#' Filter sectors of an MRIO database
#'
#' @title Filter MRIO sectors using dplyr syntax
#' @description Filter an MRIO database to a closed sub-economy by evaluating
#'   `dplyr::filter()` predicates on the sector label frame and applying the
#'   resulting mask to both sector dimensions via [filter_sectors()].
#'   Country-keyed category dimensions (final-demand columns and value-added
#'   rows) are never filtered, so predicates on sector-only columns such as
#'   `Sector == "Agriculture"` work directly.
#'
#'   Excluded sectors are treated as exogenous: their supply chains leak out of
#'   the filtered system, so total output `X` of the filtered MRIO differs from
#'   `rowSums(Z) + rowSums(Y)` by intermediate sales to excluded sectors. If you
#'   want global multipliers restricted to a subset rather than a closed
#'   sub-economy, use [induced_production()] on the full MRIO.
#'
#' @param .data An MRIO object.
#' @param ... Logical expressions evaluated on the sector label frame
#'   (`.data$Z$row_indices`). Passing `.dims` is no longer supported and raises
#'   an error.
#'
#' @return A square MRIO object representing the closed sub-economy.
#' @exportS3Method dplyr::filter
#'
#' @examples
#' \dontrun{
#' sub_mrio <- dplyr::filter(mrio, Sector == "Agriculture")
#' }
filter.MRIO <- function(.data, ...) {
  dots <- as.list(substitute(list(...)))[-1]
  if (".dims" %in% names(dots)) {
    stop(
      "filter() on an MRIO always filters sectors on both dimensions; .dims is no longer supported",
      call. = FALSE
    )
  }
  meta <- .data$Z$row_indices
  meta$.row_idx_temp <- seq_len(nrow(meta))
  filtered_meta <- dplyr::filter(meta, ...)
  mask <- logical(nrow(meta))
  mask[filtered_meta$.row_idx_temp] <- TRUE
  filter_sectors(.data, mask)
}
