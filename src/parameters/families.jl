# Regularisation families and coupled bounds, keyed on Molly's interaction types and fields
#   (`parameter_key_sources` in molly_compat.jl), never on parameter names.

public parameter_family

"""
    Xisto.parameter_family(interaction_type::Type, field::Symbol) -> Symbol

The regularisation family of the parameter held in `field` of `interaction_type`. Atom
parameters are passed as Molly's `Atom` type with the field `:charge`, `:σ` or `:ϵ`; a
parameter whose key Molly forms from the suffix alone (`PeriodicTorsion`) is passed the
suffix as `field`.

Built-in families: `:charge` (atom charges, trained through a charge model), `:lj_sigma` and
`:lj_epsilon` (atom σ and ϵ), `:positive` (`DoubleExponential` α and β, which its dispersion
correction shares), `:bonded` (bonds, angles and torsions); everything else is `:fallback`,
the default. Add methods for your own interaction types, and give a new family a term in
[`RegularizationSettings`](@ref)`(terms=…)`; a family without a term uses `fallback`.
"""
parameter_family(::Type, ::Symbol) = :fallback

function parameter_family(::Type{<:Atom}, field::Symbol)
    field == :charge && return :charge
    field == :σ && return :lj_sigma
    field == :ϵ && return :lj_epsilon
    return :fallback
end

parameter_family(::Type{<:Union{DoubleExponential, DoubleExponentialSoftCore,
                                DExpDispersionCorrection, Molly.DExpDispersionCorrectionλ}},
                 field::Symbol) = field in (:α, :β) ? :positive : :fallback

parameter_family(::Type{<:Union{HarmonicBond, HarmonicAngle, PeriodicTorsion, RBTorsion,
                                HarmonicTorsion}}, ::Symbol) = :bonded

"""
The [`parameter_family`](@ref) of every parameter key of `systems` (and of the
`ParameterKeySource`s `extra_sources`), by name. Keys of interactions without Molly
metadata are absent (family `:fallback`).
"""
function parameter_families(systems; extra_sources=())
    families = Dict{String, Symbol}()
    sources = Iterators.flatten((Iterators.flatten(map(parameter_key_sources, systems)),
                                 extra_sources))
    for source in sources
        family = parameter_family(source.interaction_type, source.field)
        get!(families, source.key, family) == family || throw(ArgumentError(
            "parameter $(source.key) is in family $(families[source.key]) in one state " *
            "and $family in another"))
    end
    return families
end

"""
    Xisto.constrain_bounds!(bounds::AbstractDict, interaction_type::Type, prefix::String)

Adjust, in place, the epoch's `name => (lower, upper)` bounds of trained parameters so
that they respect a constraint between the fields of one interaction, whose keys start
with `prefix`. `bounds` holds only the bounded parameters of one ensemble, so a method must
leave it unchanged when its parameters are absent. Called once per interaction type and
prefix of the ensemble's systems (atoms excluded), after the bounds are computed and before
the latents are built. The default does nothing; the built-in method keeps
`DoubleExponential`'s α above β.
"""
constrain_bounds!(bounds::AbstractDict, ::Type, ::String) = bounds

function constrain_bounds!(bounds::AbstractDict,
                           T::Type{<:Union{DoubleExponential, DoubleExponentialSoftCore}},
                           prefix::String)
    key(field) = prefix * last(only(filter(f -> first(f) == field, Molly.parameter_fields(T))))
    alpha_name, beta_name = key(:α), key(:β)
    alpha, beta = get(bounds, alpha_name, nothing), get(bounds, beta_name, nothing)
    (isnothing(alpha) || isnothing(beta)) && return bounds
    alpha_center = sum(alpha) / 2
    beta_center = sum(beta) / 2
    alpha_center > beta_center || throw(ArgumentError(
        "$prefix epoch-start alpha must be above beta"))
    first(alpha) > last(beta) && return bounds

    separator = (alpha_center + beta_center) / 2
    clipped_alpha = (max(first(alpha), nextfloat(separator)), last(alpha))
    clipped_beta = (first(beta), min(last(beta), prevfloat(separator)))
    first(clipped_alpha) < alpha_center < last(clipped_alpha) ||
        throw(ArgumentError("cannot construct ordered $(alpha_name) bounds"))
    first(clipped_beta) < beta_center < last(clipped_beta) ||
        throw(ArgumentError("cannot construct ordered $(beta_name) bounds"))
    first(clipped_alpha) > last(clipped_beta) ||
        throw(ArgumentError("$(alpha_name) bounds must remain above $(beta_name) bounds"))
    bounds[alpha_name], bounds[beta_name] = clipped_alpha, clipped_beta
    @logmsg XISTO_VERBOSE_LEVEL "Clipped overlapping DEXP bounds" prefix requested_alpha=alpha requested_beta=beta effective_alpha=clipped_alpha effective_beta=clipped_beta
    return bounds
end

"""The distinct `(interaction type, prefix)` pairs of the interactions of `systems`."""
function interaction_prefixes(systems)
    pairs = Tuple{Type, String}[]
    for sys in systems, source in parameter_key_sources(sys)
        source.kind == :atom && continue
        pair = (source.interaction_type, source.prefix)
        pair in pairs || push!(pairs, pair)
    end
    return pairs
end
