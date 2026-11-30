export RegularizationSettings, RegularizationTerm

const REGULARIZATION_MODES = (:none, :absolute_l2, :log_ratio_l2)

"""One configurable scalar prior."""
struct RegularizationTerm{T,S}
    mode::Symbol
    lambda::T
    scale::S
end

function RegularizationTerm(mode=:none; lambda=0.01, scale=1.0)
    mode in REGULARIZATION_MODES ||
        throw(ArgumentError("regularization mode must be one of $(REGULARIZATION_MODES)"))
    lambda isa Real && isfinite(lambda) && lambda >= 0 ||
        throw(ArgumentError("regularization lambda must be finite and non-negative"))
    scale == :reference || scale isa Real && isfinite(scale) && scale > 0 ||
        throw(ArgumentError("regularization scale must be positive or :reference"))
    mode == :log_ratio_l2 && scale == :reference && throw(ArgumentError(
        "log-ratio regularization requires a numeric scale"))
    return RegularizationTerm(Symbol(mode), float(lambda), scale)
end

# Built-in families (`parameter_family`), in the order their components enter the loss;
#   other families follow by name, then `:fallback`.
const REGULARIZATION_FAMILIES = (:charge, :lj_sigma, :lj_epsilon, :positive, :bonded)

"""
    RegularizationSettings(; terms=Dict(), fallback=RegularizationTerm(:absolute_l2; scale=:reference),
                           charge, lj_sigma, lj_epsilon, positive, bonded)

One [`RegularizationTerm`](@ref) per parameter family ([`parameter_family`](@ref)); a
family without a term uses `fallback`. `terms` maps family names to terms. The keywords
`charge`, `lj_sigma`, `lj_epsilon`, `positive` and `bonded` are shorthand for entries of
`terms`, with defaults `RegularizationTerm(:absolute_l2)`, `:log_ratio_l2` for the next
three, and `RegularizationTerm(:absolute_l2; scale=:reference)` for `bonded`; a family
given both ways is an error. Charge priors must be absolute L2 with a numeric scale.
Regularisation is off unless a fit asks for it, e.g.
`FitParameters(; bounds, regularization=RegularizationSettings())`.
"""
struct RegularizationSettings{F}
    terms::Dict{Symbol, RegularizationTerm}
    fallback::F
end

function RegularizationSettings(;
        terms::AbstractDict=Dict{Symbol, RegularizationTerm}(),
        fallback=RegularizationTerm(:absolute_l2; scale=:reference),
        charge=nothing, lj_sigma=nothing, lj_epsilon=nothing, positive=nothing,
        bonded=nothing,
    )
    resolved = Dict{Symbol, RegularizationTerm}()
    for (family, term) in pairs(terms)
        term isa RegularizationTerm || throw(ArgumentError(
            "the regularization term of family $family must be a RegularizationTerm"))
        Symbol(family) == :fallback && throw(ArgumentError(
            "set the fallback term with the fallback keyword"))
        resolved[Symbol(family)] = term
    end
    defaults = (
        charge=RegularizationTerm(:absolute_l2),
        lj_sigma=RegularizationTerm(:log_ratio_l2),
        lj_epsilon=RegularizationTerm(:log_ratio_l2),
        positive=RegularizationTerm(:log_ratio_l2),
        bonded=RegularizationTerm(:absolute_l2; scale=:reference),
    )
    for (family, term) in pairs((; charge, lj_sigma, lj_epsilon, positive, bonded))
        if isnothing(term)
            get!(resolved, family, defaults[family])
        else
            term isa RegularizationTerm || throw(ArgumentError(
                "the regularization term of family $family must be a RegularizationTerm"))
            haskey(resolved, family) && throw(ArgumentError(
                "regularization family $family is given both in terms and as a keyword"))
            resolved[family] = term
        end
    end
    fallback isa RegularizationTerm ||
        throw(ArgumentError("fallback must be a RegularizationTerm"))
    charge_term = resolved[:charge]
    charge_term.mode != :log_ratio_l2 && charge_term.scale != :reference ||
        throw(ArgumentError("charge priors require absolute L2 with a numeric scale"))
    return RegularizationSettings(resolved, fallback)
end

regularization_active(term::RegularizationTerm) =
    term.mode != :none && !iszero(term.lambda)

function regularization_scale(term::RegularizationTerm, reference, ::Type{T}) where {T}
    scale = term.scale == :reference ? abs(T(reference)) : T(term.scale)
    isfinite(scale) && scale > zero(T) || throw(ArgumentError(
        "regularization scale must be finite and positive; provide an explicit scale for a zero reference"))
    return scale
end

"""Scalar regularization loss and physical-coordinate derivative."""
function regularization_value_gradient(term::RegularizationTerm, value, reference)
    T = promote_type(typeof(value), typeof(reference), typeof(term.lambda))
    regularization_active(term) || return zero(T), zero(T)
    theta, theta0 = T(value), T(reference)
    scale = regularization_scale(term, theta0, T)
    if term.mode == :absolute_l2
        residual = (theta - theta0) / scale
        return T(term.lambda) * abs2(residual) / 2,
               T(term.lambda) * residual / scale
    end
    theta > zero(T) && theta0 > zero(T) || throw(ArgumentError(
        "log-ratio regularization requires positive values and references"))
    residual = log(theta / theta0) / scale
    return T(term.lambda) * abs2(residual) / 2,
           T(term.lambda) * residual / (scale * theta)
end

family_regularization(settings::RegularizationSettings, family) =
    family == :fallback ? settings.fallback : get(settings.terms, family, settings.fallback)

regularization_component_name(family) = Symbol("regularization_", family)

"""Families in the order their regularisation components enter the loss."""
function ordered_regularization_families(families)
    families = Set{Symbol}(families)
    builtin = [family for family in REGULARIZATION_FAMILIES if family in families]
    others = sort!([family for family in families
                    if !(family in REGULARIZATION_FAMILIES) && family != :fallback])
    return vcat(builtin, others, :fallback in families ? [:fallback] : Symbol[])
end

function add_regularization!(losses, gradients, family, loss, gradient)
    name = regularization_component_name(family)
    losses[name] = get(losses, name, zero(loss)) + loss
    if haskey(gradients, name)
        gradients[name] .+= gradient
    else
        gradients[name] = collect(gradient)
    end
    return nothing
end

function regularization_components(losses, gradients, families)
    return [
        ObjectiveComponent(name, losses[name], gradients[name])
        for family in ordered_regularization_families(families)
        for name in (regularization_component_name(family),)
        if haskey(losses, name)
    ]
end
