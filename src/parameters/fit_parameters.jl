export FitParameters

"""
    FitParameters(; bounds=Dict(), charges::ChargeModel=FixedCharges(),
                  regularization=nothing)

Which force-field parameters are trained, and how. Parameters are Molly's names, matched
against the union of the parameter names of all ensembles; a parameter absent from an
ensemble contributes zero there.

- `bounds` selects the non-charge parameters: an `AbstractDict`, or a collection of
  `pattern => bound` pairs, from a pattern (an exact name, or a `Regex` matched with
  `occursin`) to a bound. Each parameter must match exactly one key. A bound is a `Real`
  `r`, the relative interval `(1 ± r)·θ`, re-centred on the current value every epoch, or
  a `Tuple` `(lower, upper)` in the parameter's stored units, fixed for the run.
- `charges` selects and trains the charge parameters ([`ChargeModel`](@ref)); charges are
  never bounded directly.
- `regularization`: `nothing` (the default) for no priors on the parameters, or a
  [`RegularizationSettings`](@ref) that adds them to the loss the optimiser minimises.

Parameters are trained in container order (names sorted), whatever the order or form of
the selection: the latents are the charge model's, then the bounded parameters in container
order. Selection errors (`ArgumentError`): an exact name absent from every ensemble or a
pattern that matches nothing, a parameter matched by two `bounds` keys, a charge parameter
matched by a `bounds` key, and a non-charge parameter selected by the charge model.
"""
struct FitParameters{C <: ChargeModel, R}
    bounds::Vector{Pair{Union{String, Regex}, Union{Float64, Tuple{Float64, Float64}}}}
    charges::C
    regularization::R
end

function FitParameters(; bounds=Dict{String, Float64}(), charges::ChargeModel=FixedCharges(),
                       regularization=nothing)
    entries = bounds isa AbstractDict ? collect(pairs(bounds)) : collect(bounds)
    checked = map(entries) do entry
        entry isa Pair || throw(ArgumentError("bounds must hold pattern => bound pairs"))
        pattern, bound = entry
        pattern isa Union{AbstractString, Regex} || throw(ArgumentError(
            "a bounds key must be a parameter name or a Regex, got $(repr(pattern))"))
        Pair{Union{String, Regex}, Union{Float64, Tuple{Float64, Float64}}}(
            pattern isa Regex ? pattern : String(pattern),
            checked_bound(bound, "bound of $pattern"))
    end
    isnothing(regularization) || regularization isa RegularizationSettings ||
        throw(ArgumentError("regularization must be a RegularizationSettings or nothing"))
    return FitParameters(checked, charges, regularization)
end

function checked_relative_radius(radius, label)
    radius isa Real || throw(ArgumentError("$label must be a real fraction"))
    value = Float64(radius)
    isfinite(value) && 0 < value < 1 ||
        throw(ArgumentError("$label must be finite and strictly between 0 and 1"))
    return value
end

checked_bound(radius::Real, label) = checked_relative_radius(radius, label)

function checked_bound(bound::Tuple, label)
    length(bound) == 2 && all(x -> x isa Real && isfinite(x), bound) || throw(ArgumentError(
        "$label must be (lower, upper) with finite real values"))
    lower, upper = Float64.(bound)
    lower < upper || throw(ArgumentError("$label must have lower < upper"))
    return (lower, upper)
end

checked_bound(bound, label) = throw(ArgumentError(
    "$label must be a relative radius (Real) or an absolute interval (lower, upper)"))

"""Numerically stable logistic transform used by bounded parameters."""
function sigmoid(x)
    if x >= zero(x)
        return inv(one(x) + exp(-x))
    end
    y = exp(x)
    return y / (one(y) + y)
end

"""Map an unconstrained latent value to the open interval `(lower, upper)`."""
function bounded_value(phi, lower, upper)
    s = sigmoid(phi)
    return clamp(lower + (upper - lower) * s, lower, upper)
end

"""Derivative of `bounded_value` with respect to the latent coordinate."""
function bounded_derivative(phi, lower, upper)
    s = sigmoid(phi)
    return (upper - lower) * s * (one(s) - s)
end

"""Inverse transform from a bounded physical value to a latent coordinate."""
function inverse_bounded_value(x, lower, upper)
    width = upper - lower
    width > zero(width) || throw(ArgumentError("upper bound must exceed lower bound"))
    lower < x < upper || throw(ArgumentError("value $x must be strictly inside ($lower, $upper)"))
    y = (x - lower) / width
    return log(y / (one(y) - y))
end

function relative_bounds(value, radius, name, ::Type{T}) where {T}
    center, fraction = T(value), T(radius)
    iszero(center) && throw(ArgumentError(
        "relative bounds for $name require a nonzero epoch-start value"))
    half_width = abs(center) * fraction
    return center - half_width, center + half_width
end

"""The epoch's `(lower, upper)` bound of parameter `name` with current value `value`."""
epoch_bounds(radius::Float64, value, name, ::Type{T}) where {T} =
    relative_bounds(value, radius, name, T)
epoch_bounds(bound::Tuple{Float64, Float64}, value, name, ::Type{T}) where {T} =
    (T(first(bound)), T(last(bound)))

pattern_matches(pattern::String, names) = pattern in names ? [pattern] : String[]
pattern_matches(pattern::Regex, names) = filter(name -> occursin(pattern, name), names)

"""
    resolve_fit_parameters(fit, names, charge_names; require_present=true)

The selection of `fit` among the parameter `names` (sorted), of which `charge_names` are
charge parameters: `(; charges, bounded)`, the selected charge names and the
`name => bound` pairs, both in container order. With `require_present=false` (one ensemble
of several) a name or pattern that matches nothing is not an error.
"""
function resolve_fit_parameters(fit::FitParameters, names, charge_names;
                                require_present=true)
    bounded = Dict{String, Any}()
    owner = Dict{String, Any}()
    for (pattern, bound) in fit.bounds
        matched = pattern_matches(pattern, names)
        require_present && isempty(matched) && throw(ArgumentError(
            "bounds key $(repr(pattern)) matches no parameter of any ensemble"))
        for name in matched
            name in charge_names && throw(ArgumentError(
                "charge parameter $name is matched by bounds key $(repr(pattern)); " *
                "charges are trained only through a charge model"))
            haskey(owner, name) && throw(ArgumentError(
                "parameter $name is matched by two bounds keys: $(repr(owner[name])) " *
                "and $(repr(pattern))"))
            owner[name] = pattern
            bounded[name] = bound
        end
    end
    selected_charges = Set{String}()
    patterns = charge_selection(fit.charges)
    patterns isa Union{AbstractString, Regex} && (patterns = (patterns,))
    for pattern in patterns
        pattern isa Union{AbstractString, Regex} || throw(ArgumentError(
            "a charge selection pattern must be a parameter name or a Regex"))
        matched = pattern_matches(pattern isa Regex ? pattern : String(pattern), names)
        require_present && isempty(matched) && throw(ArgumentError(
            "charge selection $(repr(pattern)) matches no parameter of any ensemble"))
        for name in matched
            name in charge_names || throw(ArgumentError(
                "the charge model selects $name, which is not a charge parameter"))
            push!(selected_charges, name)
        end
    end
    return (;
        charges=[name for name in names if name in selected_charges],
        bounded=[name => bounded[name] for name in names if haskey(bounded, name)],
    )
end

"""Charge parameter names of the systems of a gradient context that are in its container."""
context_charge_names(ctx) = intersect!(
    union!(Set{String}(), (charge_parameter_names(ts.system) for ts in ctx.thermo_states)...),
    keys(ctx.params))

"""
    fit_parameter_selection(fit, contexts)

The selection of `fit` over several ensembles' gradient contexts (a NamedTuple by leg),
resolved against the union of their parameter names, with every selection check.
"""
function fit_parameter_selection(fit::FitParameters, contexts)
    names = sort!(unique!(reduce(vcat, (parameter_names(ctx) for ctx in values(contexts)))))
    charge_names = union!(Set{String}(), (context_charge_names(ctx) for ctx in values(contexts))...)
    return resolve_fit_parameters(fit, names, charge_names)
end

"""
The selection of `fit` in one ensemble's gradient context: the parameters of the union
selection present there (no presence check), with their container indices.
"""
function leg_parameter_selection(fit::FitParameters, ctx)
    selection = resolve_fit_parameters(
        fit, parameter_names(ctx), context_charge_names(ctx); require_present=false)
    names = vcat(selection.charges, String[name for (name, _) in selection.bounded])
    active_indices = sort!([parameter_index(ctx.params, name) for name in names])
    return merge(selection, (; active_indices))
end

"""Return a Molly gradient context restricted to the parameters `fit` trains."""
function parameter_training_context(state, fit::FitParameters; ff=nothing,
                                    gradient_float_type=Float64)
    ctx = molly_gradient_context(
        state.state_space.thermo_states; ff, gradient_float_type)
    selection = leg_parameter_selection(fit, ctx)
    return with_active_indices(ctx, selection.active_indices), selection
end
