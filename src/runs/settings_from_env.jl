public settings_from_env

# Settings surfaces. A policy declares its configurable fields and defaults once, as
# `policy_defaults(::Type{P})`, and its keyword constructor reads them through
# `policy_keyword_settings`. `settings_from_env` builds a `ReplayTrustRegion` from
# `<prefix>_<FIELD>` variables. Nothing here reads `ENV`: callers pass it as `env`.

"""Configurable fields of policy type `P` with their defaults, as a NamedTuple."""
function policy_defaults end

"""Keyword arguments of `P`'s constructor merged over its defaults; unknown keys throw."""
function policy_keyword_settings(P, kwargs)
    defaults = policy_defaults(P)
    unknown = setdiff(keys(kwargs), keys(defaults))
    isempty(unknown) || throw(ArgumentError(
        "unknown $(nameof(P)) setting(s) $(join(unknown, ", "))"))
    return merge(defaults, values(kwargs))
end

"""Parse the text of one setting as a value of type `T`; `none` is `nothing`."""
function parse_setting(T::Type, text::AbstractString)
    text = strip(text)
    if T isa Union
        Nothing <: T && text == "none" && return nothing
        # Numbers before Symbols, so that `0.5` is a number.
        members = sort(filter(!=(Nothing), Base.uniontypes(T)); by=S -> S <: Symbol)
        for S in members
            try
                return parse_setting(S, text)
            catch err
                err isa ArgumentError || rethrow()
            end
        end
        throw(ArgumentError("expected one of $(join(members, ", ")), got $(repr(text))"))
    elseif T === Bool
        lowercase(text) in ("true", "1", "yes") && return true
        lowercase(text) in ("false", "0", "no") && return false
        throw(ArgumentError("expected true/false/1/0/yes/no, got $(repr(text))"))
    elseif T <: Integer
        value = tryparse(Int, text)
        isnothing(value) && throw(ArgumentError("expected an integer, got $(repr(text))"))
        return value
    elseif T <: AbstractFloat
        value = tryparse(Float64, text)
        isnothing(value) && throw(ArgumentError("expected a number, got $(repr(text))"))
        return value
    elseif T === Symbol
        # A leading colon is accepted, as in Julia source (`:report`).
        name = lstrip(text, ':')
        isempty(name) && throw(ArgumentError("expected a name, got $(repr(text))"))
        return Symbol(name)
    elseif T <: AbstractVector{Symbol}
        return Symbol[parse_setting(Symbol, item) for item in split(text, ',')
                      if !isempty(strip(item))]
    end
    throw(ArgumentError("settings of type $T cannot be parsed"))
end

environment_variable(prefix, parts...) = uppercase(join(string.((prefix, parts...)), "_"))

"""
    settings_from_env(ReplayTrustRegion, env; prefix, defaults...) -> ReplayTrustRegion

A [`ReplayTrustRegion`](@ref) from the variables `<prefix>_<FIELD>` of `env` (the field
name upper-cased, e.g. `WATER_ALGORITHM_KL_TARGET`), then the keyword `defaults`, then the
struct's own defaults. Values are parsed as the field's type; `none` is `nothing` for
`fisher_damping`. `equilibration_report` and `jump` are not settable from `env` (pass them
in `defaults`). A variable `<prefix>_*` that names no field is an `ArgumentError`, so give the
algorithm a prefix of its own. Pass `ENV` as `env` in batch scripts; Xisto itself reads
no environment variable here.
"""
function settings_from_env(::Type{T}, env::AbstractDict; prefix::AbstractString,
                           defaults...) where {T}
    T === ReplayTrustRegion || throw(ArgumentError(
        "settings_from_env supports only ReplayTrustRegion, got $(T)"))
    names = filter(!in((:equilibration_report, :jump)), fieldnames(ReplayTrustRegion))
    unknown = setdiff(keys(defaults), fieldnames(ReplayTrustRegion))
    isempty(unknown) || throw(ArgumentError(
        "unknown ReplayTrustRegion setting(s) $(join(unknown, ", "))"))
    variables = Dict(environment_variable(prefix, name) => name for name in names)
    stem = environment_variable(prefix) * "_"
    unknown_variables = sort([String(key) for key in keys(env)
                              if startswith(key, stem) && !haskey(variables, key)])
    isempty(unknown_variables) || throw(ArgumentError(
        "unknown ReplayTrustRegion environment setting(s) $(join(unknown_variables, ", ")); " *
        "known: $(join(sort(collect(keys(variables))), ", "))"))
    settings = Dict{Symbol,Any}(pairs(defaults))
    for (variable, name) in variables
        haskey(env, variable) || continue
        settings[name] = try
            parse_setting(fieldtype(ReplayTrustRegion, name), env[variable])
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("$variable=$(repr(env[variable])): $(err.msg)"))
        end
    end
    return ReplayTrustRegion(; settings...)
end
