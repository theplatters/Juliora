"""
GLORIA data source resolution and folder/ZIP entry readers.

`GloriaSource(path; year, version, readme = nothing)` resolves the MRIO
container, satellite container, and Excel readme once into a plain value with
no open file handles. `entry_bytes(src, kind)` reads `:T`, `:Y`, `:VA`, `:Q`,
or `:YQ` on demand by opening, reading (mmap for unzipped folders, serial
inflate for ZIP archives), and closing on each call.
"""

@enum GloriaContainerKind::UInt8 begin
    GLORIA_DIR = 1
    GLORIA_ZIP = 2
end

struct GloriaContainer
    path::String
    kind::GloriaContainerKind
end

"""
    GloriaSource(path; year, version, readme = nothing)

Resolve where GLORIA data lives for `year` and `version` into a plain value
holding no open file handles.

Accepted `path` layouts:
- a year folder (e.g. `data/GLORIA/2019`) containing
  `GLORIA_MRIOs_<version>_<year>` (unzipped folder) or
  `GLORIA_MRIOs_<version>_<year>.zip`,
- its parent folder (e.g. `data/GLORIA`), resolved to `parent/<year>`, or
- a direct MRIO `.zip` archive (satellites and readme are looked up next to it).

When both an unzipped folder and a ZIP archive exist, the unzipped folder wins
because `mmap` is faster than serial ZIP inflation.
"""
struct GloriaSource
    mrio::GloriaContainer
    satellites::Union{GloriaContainer, Nothing}
    readme::Union{String, Nothing}
    year::Int
    version::Int
end

const _ACCEPTED_LAYOUTS_MSG =
    "Accepted GLORIA paths are: " *
    "(1) a year folder (e.g. data/GLORIA/<year>) containing GLORIA_MRIOs_<version>_<year>[.zip], " *
    "(2) its parent folder (e.g. data/GLORIA) containing <year>/, or " *
    "(3) a direct MRIO .zip archive."

gloria_mrios_name(version::Integer, year::Integer) = "GLORIA_MRIOs_$(version)_$(year)"
gloria_mrios_zip_name(version::Integer, year::Integer) = "$(gloria_mrios_name(version, year)).zip"

function _clean_dir_path(p::String)::String
    ap = abspath(p)
    while length(ap) > 1 && (endswith(ap, '/') || endswith(ap, '\\'))
        ap = chop(ap)
    end
    return ap
end

function mmap_file(path::String)::Vector{UInt8}
    filesize(path) == 0 && return UInt8[]
    return open(path, "r") do io
        Mmap.mmap(io)
    end
end

function _entry_suffix(kind::Symbol, year::Integer, version::Integer)::String
    prefix = if kind === :T
        "T-Results"
    elseif kind === :Y
        "Y-Results"
    elseif kind === :VA
        "V-Results"
    elseif kind === :Q
        "TQ-Results"
    elseif kind === :YQ
        "YQ-Results"
    else
        throw(ArgumentError("Unsupported GLORIA entry kind: $kind (expected :T, :Y, :VA, :Q, or :YQ)"))
    end
    return "$(prefix)_$(year)_0$(version)_Markup001(full).csv"
end

function _matches_suffix(name::AbstractString, suffix::String)::Bool
    endswith(name, "/") && return false
    lname = lowercase(name)
    lsuffix = lowercase(suffix)
    endswith(lname, lsuffix) || return false
    idx = ncodeunits(lname) - ncodeunits(lsuffix)
    idx == 0 && return true
    prev = lname[prevind(lname, idx + 1)]
    return !isletter(prev)
end

function _match_single_entry(names::Vector{String}, suffix::String, where_desc::String)::String
    matches = filter(n -> _matches_suffix(n, suffix), names)
    if length(matches) == 1
        return matches[1]
    elseif isempty(matches)
        candidates = isempty(names) ? "(none)" : join(sort(names), ", ")
        throw(ParserError("Could not find entry matching suffix '$suffix' in $where_desc; candidates: $candidates"))
    else
        found = join(sort(matches), ", ")
        throw(ParserError("Multiple entries match suffix '$suffix' in $where_desc; candidates: $found"))
    end
end

function _has_digit_bounded_token(lf::String, token::String)::Bool
    return occursin(Regex(string("(?<![0-9])", token, "(?![0-9])")), lf)
end

function _is_version_match(f::AbstractString, version::Integer)::Bool
    lf = lowercase(f)
    version_str = string(version)
    padded_version = lpad(version_str, 3, '0')
    zero_prefixed = "0" * version_str
    return _has_digit_bounded_token(lf, version_str) ||
        (padded_version != version_str && _has_digit_bounded_token(lf, padded_version)) ||
        (zero_prefixed != padded_version && _has_digit_bounded_token(lf, zero_prefixed))
end

function _is_satellite_match(f::AbstractString, year::Integer)::Bool
    lf = lowercase(f)
    return occursin("gloria", lf) &&
        (occursin("satellite", lf) || occursin("sattelite", lf)) &&
        _has_digit_bounded_token(lf, string(year))
end

function _dir_has_mrio_csv(dir::String, year::Integer, version::Integer)::Bool
    suffixes = (
        _entry_suffix(:T, year, version),
        _entry_suffix(:Y, year, version),
        _entry_suffix(:VA, year, version),
    )
    for f in readdir(dir; join = false)
        isfile(joinpath(dir, f)) || continue
        for s in suffixes
            _matches_suffix(f, s) && return true
        end
    end
    return false
end

function _resolve_mrio_in_year_dir(dir::String, year::Integer, version::Integer)::Union{GloriaContainer, Nothing}
    unzipped_dir = joinpath(dir, gloria_mrios_name(version, year))
    if isdir(unzipped_dir)
        return GloriaContainer(unzipped_dir, GLORIA_DIR)
    end
    if _dir_has_mrio_csv(dir, year, version)
        return GloriaContainer(dir, GLORIA_DIR)
    end
    zip_path = joinpath(dir, gloria_mrios_zip_name(version, year))
    if isfile(zip_path)
        return GloriaContainer(zip_path, GLORIA_ZIP)
    end
    return nothing
end

function _resolve_mrio_container(path::String, year::Integer, version::Integer)::Tuple{GloriaContainer, String, String}
    return if isfile(path)
        if is_gloria_zip_path(path)
            zip_path = abspath(path)
            year_dir = _clean_dir_path(dirname(zip_path))
            parent_dir = _clean_dir_path(dirname(year_dir))
            return (GloriaContainer(zip_path, GLORIA_ZIP), year_dir, parent_dir)
        end
        throw(ParserError("Invalid GLORIA path '$path': file is not a .zip archive. $_ACCEPTED_LAYOUTS_MSG"))
    elseif isdir(path)
        clean_path = _clean_dir_path(path)
        mrio = _resolve_mrio_in_year_dir(clean_path, year, version)
        if mrio !== nothing
            parent_dir = _clean_dir_path(dirname(clean_path))
            return (mrio, clean_path, parent_dir)
        end
        sub_year_dir = joinpath(clean_path, string(year))
        if isdir(sub_year_dir)
            mrio_sub = _resolve_mrio_in_year_dir(sub_year_dir, year, version)
            if mrio_sub !== nothing
                return (mrio_sub, sub_year_dir, clean_path)
            end
            throw(
                ParserError(
                    "Could not find GLORIA MRIO folder or ZIP for version $version, year $year in '$sub_year_dir' (resolved from '$path'). $_ACCEPTED_LAYOUTS_MSG"
                )
            )
        end
        throw(
            ParserError(
                "Could not find GLORIA MRIO folder or ZIP for version $version, year $year in '$path'. $_ACCEPTED_LAYOUTS_MSG"
            )
        )
    else
        throw(ParserError("GLORIA path does not exist: '$path'. $_ACCEPTED_LAYOUTS_MSG"))
    end
end

function _resolve_satellite_container(year_dir::String, year::Integer, version::Integer)::GloriaContainer
    entries = readdir(year_dir; join = false)
    version_dirs = String[]
    version_zips = String[]
    wrong_version = String[]

    for f in entries
        _is_satellite_match(f, year) || continue
        full_f = joinpath(year_dir, f)
        is_d = isdir(full_f)
        is_z = isfile(full_f) && is_gloria_zip_path(full_f)
        (is_d || is_z) || continue

        if _is_version_match(f, version)
            is_d ? push!(version_dirs, full_f) : push!(version_zips, full_f)
        else
            push!(wrong_version, full_f)
        end
    end

    if length(version_dirs) == 1
        return GloriaContainer(version_dirs[1], GLORIA_DIR)
    elseif length(version_dirs) > 1
        found = join(sort(version_dirs), ", ")
        throw(
            ParserError(
                "Multiple GLORIA satellite folders match version $version, year $year in '$year_dir'; candidates: $found"
            )
        )
    elseif length(version_zips) == 1
        return GloriaContainer(version_zips[1], GLORIA_ZIP)
    elseif length(version_zips) > 1
        found = join(sort(version_zips), ", ")
        throw(
            ParserError(
                "Multiple GLORIA satellite ZIP archives match version $version, year $year in '$year_dir'; candidates: $found"
            )
        )
    elseif !isempty(wrong_version)
        found = join(sort(wrong_version), ", ")
        throw(
            ParserError(
                "Could not find GLORIA satellite folder or ZIP for version $version, year $year in '$year_dir'; candidates with mismatched version: $found"
            )
        )
    else
        candidates = isempty(entries) ? "(none)" : join(sort(entries), ", ")
        throw(
            ParserError(
                "Could not find GLORIA satellite folder or ZIP for version $version, year $year in '$year_dir'; candidates: $candidates"
            )
        )
    end
end

function _resolve_readme_path(
        year_dir::String,
        parent_dir::String,
        version::Integer,
        readme::Union{Nothing, AbstractString},
    )::String
    if readme !== nothing
        rpath = String(readme)
        isfile(rpath) || throw(ParserError("Specified GLORIA readme file does not exist: '$rpath'"))
        return rpath
    end

    search_dirs = parent_dir == year_dir ? [year_dir] : [year_dir, parent_dir]
    exact_name = "GLORIA_ReadMe_0$(version).xlsx"
    for dir in search_dirs
        exact_path = joinpath(dir, exact_name)
        isfile(exact_path) && return exact_path
    end

    non_version_candidates = String[]
    for dir in search_dirs
        isdir(dir) || continue
        version_matches = String[]
        for f in readdir(dir; join = false)
            startswith(f, "~\$") && continue
            lf = lowercase(f)
            occursin("readme", lf) && endswith(lf, ".xlsx") || continue
            full_f = joinpath(dir, f)
            isfile(full_f) || continue
            if _is_version_match(f, version)
                push!(version_matches, full_f)
            else
                push!(non_version_candidates, full_f)
            end
        end
        if length(version_matches) == 1
            return version_matches[1]
        elseif length(version_matches) > 1
            found = join(sort(version_matches), ", ")
            throw(
                ParserError(
                    "Multiple GLORIA readme .xlsx files match version $version in '$dir'; candidates: $found"
                )
            )
        end
    end

    searched = join(search_dirs, ", ")
    if !isempty(non_version_candidates)
        found = join(sort(non_version_candidates), ", ")
        throw(
            ParserError(
                "Could not find GLORIA readme .xlsx file matching version $version in [$searched]; candidates without matching version token: $found"
            )
        )
    end
    throw(ParserError("Could not find GLORIA readme .xlsx file matching version $version in [$searched]"))
end

function GloriaSource(
        path::AbstractString;
        year::Integer,
        version::Integer,
        readme::Union{Nothing, AbstractString} = nothing,
        require_satellites::Bool = true,
        require_readme::Bool = true,
    )::GloriaSource
    mrio, year_dir, parent_dir = _resolve_mrio_container(String(path), year, version)
    satellites = require_satellites ? _resolve_satellite_container(year_dir, year, version) : nothing
    readme_resolved = require_readme ? _resolve_readme_path(year_dir, parent_dir, version, readme) : nothing
    return GloriaSource(mrio, satellites, readme_resolved, Int(year), Int(version))
end

"""
    readme_path(src::GloriaSource) -> String

Return the resolved Excel readme path for `src`.
"""
function readme_path(src::GloriaSource)::String
    src.readme === nothing && throw(ParserError("No readme path was resolved for this GloriaSource"))
    return src.readme
end

function _read_container_entry(container::GloriaContainer, suffix::String)::Vector{UInt8}
    if container.kind === GLORIA_DIR
        files = filter(f -> isfile(joinpath(container.path, f)), readdir(container.path; join = false))
        fname = _match_single_entry(files, suffix, "directory $(container.path)")
        return mmap_file(joinpath(container.path, fname))
    else
        return open(container.path, "r") do io
            zip_data = Mmap.mmap(io)
            zip_reader = za.ZipReader(zip_data)
            names = String[String(n) for n in za.zip_names(zip_reader) if !endswith(n, "/")]
            entry = _match_single_entry(names, suffix, "ZIP archive $(container.path)")
            return za.zip_readentry(zip_reader, entry)
        end
    end
end

"""
    entry_bytes(src::GloriaSource, kind::Symbol) -> Vector{UInt8}

Read the raw CSV bytes for `kind ∈ (:T, :Y, :VA, :Q, :YQ)` from `src`.

Opens, reads, and closes on each call: uses `Mmap.mmap` for unzipped folders
and a serial inflate via `ZipArchives` for ZIP archives.
"""
function entry_bytes(src::GloriaSource, kind::Symbol)::Vector{UInt8}
    suffix = _entry_suffix(kind, src.year, src.version)
    if kind === :T || kind === :Y || kind === :VA
        return _read_container_entry(src.mrio, suffix)
    else # :Q or :YQ (other kinds rejected in _entry_suffix)
        src.satellites === nothing &&
            throw(ParserError("Satellite container is not available on this GloriaSource"))
        return _read_container_entry(src.satellites, suffix)
    end
end
