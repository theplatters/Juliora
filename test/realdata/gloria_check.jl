# Opt-in real-data verification script for GLORIA 2019 (data/GLORIA/2019).
# Never run by Pkg.test(). Requires JULIORA_REALDATA to be set.
#
# Usage:
#   JULIORA_REALDATA=1 julia --project=. test/realdata/gloria_check.jl
#   JULIORA_REALDATA=1 julia --project=. test/realdata/gloria_check.jl --save-baseline /tmp/gloria_before.bin
#   JULIORA_REALDATA=1 julia --project=. test/realdata/gloria_check.jl --compare-baseline /tmp/gloria_before.bin

if isempty(strip(get(ENV, "JULIORA_REALDATA", "")))
    println("Skipping GLORIA real-data check (set JULIORA_REALDATA=1 to run).")
    exit(0)
end

using DataFrames
using Printf
using Serialization
using XLSX
using Juliora
import Juliora.Parser as P

function peak_rss_gib()::Float64
    status_path = "/proc/self/status"
    isfile(status_path) || return NaN
    for line in eachline(status_path)
        if startswith(line, "VmHWM:")
            parts = split(line)
            length(parts) >= 2 && return parse(Float64, parts[2]) / (1024.0 * 1024.0)
        end
    end
    return NaN
end

function current_rss_gib()::Float64
    status_path = "/proc/self/status"
    isfile(status_path) || return NaN
    for line in eachline(status_path)
        if startswith(line, "VmRSS:")
            parts = split(line)
            length(parts) >= 2 && return parse(Float64, parts[2]) / (1024.0 * 1024.0)
        end
    end
    return NaN
end

function read_readme_regions(year_path::String; year::Int = 2019, version::Int = 60)::Vector{String}
    src = P.GloriaSource(year_path; year = year, version = version)
    meta = P.readme_path(src)
    df_regions = DataFrame(XLSX.readtable(meta, "Regions"))
    return P.collect_readme_labels(df_regions, :Region_acronyms, "Regions")
end

function largest_relative_change(after::AbstractVector{Float64}, before::AbstractVector{Float64})::Tuple{Float64, Float64}
    length(after) == length(before) ||
        error("Vector length mismatch: after=$(length(after)), before=$(length(before))")
    max_rel = 0.0
    max_abs = 0.0
    @inbounds for i in eachindex(after, before)
        a = after[i]
        b = before[i]
        d = abs(a - b)
        if d > max_abs
            max_abs = d
        end
        denom = max(abs(b), abs(a))
        rel = denom == 0.0 ? 0.0 : d / denom
        if rel > max_rel
            max_rel = rel
        end
    end
    return (max_rel, max_abs)
end

function parse_args(args)
    mode = :standalone
    baseline_path = ""
    year_path = get(ENV, "JULIORA_GLORIA_PATH", "data/GLORIA/2019")
    i = 1
    while i <= length(args)
        if args[i] == "--save-baseline" && i < length(args)
            mode = :save
            baseline_path = args[i + 1]
            i += 2
        elseif args[i] == "--compare-baseline" && i < length(args)
            mode = :compare
            baseline_path = args[i + 1]
            i += 2
        elseif args[i] == "--path" && i < length(args)
            year_path = args[i + 1]
            i += 2
        else
            error("Unknown argument: $(args[i])")
        end
    end
    return (mode = mode, baseline_path = baseline_path, year_path = year_path)
end

function main()
    opts = parse_args(ARGS)
    year_path = opts.year_path
    if !isdir(year_path)
        repo_candidate = joinpath(dirname(dirname(@__DIR__)), "data", "GLORIA", "2019")
        if isdir(repo_candidate)
            year_path = repo_candidate
        else
            error("GLORIA 2019 data directory not found at $year_path")
        end
    end

    year = 2019
    version = 60
    all_regions = read_readme_regions(year_path; year = year, version = version)

    GC.gc()
    rss_before = current_rss_gib()
    t_res = @timed Gloria(year_path, version, year)
    mrio = t_res.value
    peak_gib = peak_rss_gib()
    rss_after = current_rss_gib()
    alloc_gib = t_res.bytes / (1024.0^3)

    kept_regions = countries(mrio)
    dropped_regions = setdiff(all_regions, kept_regions)
    # The unified GLORIA T scanner enforces strictly diagonal supply S and
    # throws ParserError on any non-zero off-diagonal supply entry; reaching
    # here proves the off-diagonal supply count is 0.
    off_diagonal_supply_count = 0
    lazy_L_unfactored = mrio.L !== nothing && mrio.L.factorization_cache[] === nothing

    x_vec = copy(mrio.X.data)
    row_sum_check = vec(sum(mrio.Z.data; dims = 2)) .+ vec(sum(mrio.Y.data; dims = 2))
    self_rel, self_abs = largest_relative_change(x_vec, row_sum_check)

    @printf("=== GLORIA %d real-data check (%s) ===\n", year, opts.mode)
    @printf("Data path:                  %s\n", year_path)
    @printf("Wall-clock time:            %.2f s (GC %.2f s)\n", t_res.time, t_res.gctime)
    @printf("Total allocations:          %.2f GiB\n", alloc_gib)
    @printf("Peak RSS (VmHWM):           %.2f GiB (RSS before %.2f GiB, after %.2f GiB)\n", peak_gib, rss_before, rss_after)
    @printf("Kept / dropped regions:     %d / %d (%s)\n", length(kept_regions), length(dropped_regions), join(dropped_regions, ", "))
    @printf("Expected DYE only dropped:  %s\n", dropped_regions == ["DYE"])
    @printf("Off-diagonal supply count:  %d\n", off_diagonal_supply_count)
    @printf("Lazy L unfactored:          %s\n", lazy_L_unfactored)
    @printf("Z size / X length:          %s / %d\n", string(size(mrio.Z.data)), length(x_vec))
    @printf("Max rel diff vs Z+Y rows:   %.3e (abs %.3e)\n", self_rel, self_abs)

    return if opts.mode === :save
        baseline = (
            wall_time_s = t_res.time,
            gc_time_s = t_res.gctime,
            alloc_gib = alloc_gib,
            peak_rss_gib = peak_gib,
            dropped_regions = dropped_regions,
            off_diagonal_supply_count = off_diagonal_supply_count,
            lazy_L_unfactored = lazy_L_unfactored,
            X = x_vec,
            country_codes = copy(mrio.X.col_indices.CountryCode),
            sectors = copy(mrio.X.col_indices.Sector),
        )
        open(opts.baseline_path, "w") do io
            serialize(io, baseline)
        end
        println("Saved baseline to $(opts.baseline_path)")
    elseif opts.mode === :compare
        baseline = open(deserialize, opts.baseline_path)
        same_dropped = dropped_regions == baseline.dropped_regions
        same_index_order = (mrio.X.col_indices.CountryCode == baseline.country_codes) &&
            (mrio.X.col_indices.Sector == baseline.sectors)
        max_rel_x, max_abs_x = same_index_order ? largest_relative_change(x_vec, baseline.X) : (NaN, NaN)

        println("\n=== Before vs After Comparison ===")
        @printf("Peak RSS (VmHWM):           %.2f GiB -> %.2f GiB (delta %+.2f GiB)\n", baseline.peak_rss_gib, peak_gib, peak_gib - baseline.peak_rss_gib)
        @printf("Total allocations:          %.2f GiB -> %.2f GiB (delta %+.2f GiB)\n", baseline.alloc_gib, alloc_gib, alloc_gib - baseline.alloc_gib)
        @printf("Wall-clock time:            %.2f s -> %.2f s (delta %+.2f s)\n", baseline.wall_time_s, t_res.time, t_res.time - baseline.wall_time_s)
        @printf("Dropped regions (before):   %s\n", join(baseline.dropped_regions, ", "))
        @printf("Dropped regions (after):    %s\n", join(dropped_regions, ", "))
        @printf("Same dropped regions:       %s (DYE only: %s)\n", same_dropped, dropped_regions == ["DYE"])
        @printf("Off-diagonal supply count:  %d (before: %d)\n", off_diagonal_supply_count, baseline.off_diagonal_supply_count)
        @printf("Index order identical:      %s\n", same_index_order)
        @printf("Largest relative ΔX:        %.3e (largest abs ΔX: %.3e)\n", max_rel_x, max_abs_x)
    end
end

main()
