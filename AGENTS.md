# Repository Guidelines

## Project Structure & Module Organization

Juliora is a Julia package with R bindings. Julia source lives in `src/`, with the main module in `src/Juliora.jl` and domain files such as `matrixentry.jl`, `seriesentry.jl`, `mrio.jl`, `analysis.jl`, and `aggregation.jl`. Parser code is under `src/parsers/`. Julia tests are in `test/`, with `test/runtests.jl` including the individual `test_*.jl` files.

R bindings live in `R/`, integration scripts in `R/scripts/`, testthat tests in `tests/testthat/`, and generated Rd documentation in `man/`. Keep generated documentation consistent with roxygen comments in `R/*.R`.

## Build, Test, and Development Commands

- `julia --project=. -e 'using Pkg; Pkg.instantiate()'`: install Julia dependencies from `Project.toml` and `Manifest.toml`.
- `julia --project=. -e 'using Pkg; Pkg.test(test_args = ["<group>"])'`: run selected Julia test group(s) via `test/runtests.jl` (or set `JULIORA_TEST_GROUPS="<g1> <g2>"`). **Prefer this during development.**
- `julia --project=. -e 'using Pkg; Pkg.test()'`: run all default Julia test groups (excludes opt-in `"realdata"`).
- `Rscript -e 'devtools::test(filter = "<pattern>")'`: run matching R `testthat` test file(s) only (e.g., `filter = "bindings-core"`). **Prefer this during development.**
- `Rscript -e 'devtools::test()'`: run the full R `testthat` suite.
- `Rscript -e 'devtools::document()'`: regenerate `man/` files after roxygen changes.
- `R CMD check .`: run the full R package check, including documentation and examples.

## Coding Style & Naming Conventions

Use four-space indentation for Julia and two-space indentation for R. Julia functions and variables generally use `snake_case`; types and structs use `PascalCase` such as `MatrixEntry`, `SeriesEntry`, and `MRIO`. R wrappers should keep user-facing names aligned with the Julia API where practical, and exported R functions need roxygen blocks with `@export`.

Use `runic --inplace src/*` for formatting Julia code.

Prefer small, typed Julia methods and clear R validation before calling Julia through `JuliaConnectoR`. Avoid broad refactors when touching parser or binding code; keep changes close to the feature or bug being addressed.

## Testing Guidelines

### Fast Iteration Workflow

The full test suite is large (especially `graphs` and `gloria`, plus R `JuliaConnectoR` startup). Follow a two-tier workflow:

1. **While iterating/debugging:** Run *only* the affected Julia group(s) with `Pkg.test(test_args = [...])` and/or the affected R file(s) with `devtools::test(filter = "...")`. Do not run the full suite after every edit.
2. **Skip R tests when only internal Julia code changed:** Only run R `testthat` tests if you changed `R/`, exported Julia APIs called from R, or R–Julia conversion behavior.
3. **Before finishing/committing:** Run the full default Julia suite (`Pkg.test()`) once as a final check (and full `devtools::test()` if R-facing code changed). Never run the opt-in `"realdata"` group (parses ~37 GB of GLORIA data) unless explicitly asked.

### Source-to-Test Mapping

| Area touched | Targeted test command |
| --- | --- |
| `src/selection.jl` | `Pkg.test(test_args = ["filtering", "tidier", "sectors"])` |
| `src/matrixentry.jl` | `Pkg.test(test_args = ["matrixentry", "boolean_indexing", "filtering"])` |
| `src/seriesentry.jl` | `Pkg.test(test_args = ["seriesentry"])` |
| `src/LeontiefFactorization.jl` | `Pkg.test(test_args = ["leontief"])` |
| `src/assembly.jl`, `src/mrio.jl` | `Pkg.test(test_args = ["assembly", "eora", "sectors"])` |
| `src/environmental_extension.jl` | `Pkg.test(test_args = ["environmental"])` |
| `src/parsers/*` | `Pkg.test(test_args = ["gloria"])` |
| `src/aggregation.jl` | `Pkg.test(test_args = ["aggregation"])` |
| `src/analysis.jl` | `Pkg.test(test_args = ["analysis"])` |
| `src/tidier_integrations.jl` | `Pkg.test(test_args = ["tidier"])` |
| `src/graph_interface.jl`, `ext/JulioraGraphsExt.jl`, `ext/graph/*` | `Pkg.test(test_args = ["graphs"])` |
| `R/bindings.R`, `R/zzz.R` | `devtools::test(filter = "bindings-core")` (also `"leontief-helpers"`, `"sectors"`) |
| `R/dplyr_integrations.R` | `devtools::test(filter = "dplyr_integrations")` |
| `R/graph_bindings.R` | `devtools::test(filter = "graph_bindings")` |

### Adding New Tests

Add Julia tests beside related coverage in `test/test_*.jl`, and register any new file in `TEST_GROUPS` in `test/runtests.jl`. Add R binding tests in `tests/testthat/test-*.R`. Cover both successful calls and validation or error paths, especially for wrappers that cross the R-Julia boundary.

## Commit & Pull Request Guidelines

Git history uses short, direct commit subjects such as `Aggregation fixes`, `R bindings`, and `performance improvements and simplifications`. Keep commit messages imperative or descriptive, and mention the affected area when helpful.

Pull requests should include a concise summary, the tests run, and any data or Julia/R environment assumptions. Link related issues when available. Include screenshots only for visual output or plots.

## Agent-Specific Instructions

Do not overwrite `AGENTS.md` if it already exists. Before changing generated files in `man/` or test artifacts under `tests/testthat/_problems/`, verify they are expected outputs of the current change.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues for `theplatters/Juliora`, using the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
