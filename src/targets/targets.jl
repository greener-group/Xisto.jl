using Enzyme
using LinearAlgebra
using Molly
using Unitful

export EnsembleAverage, AverageTarget, DerivedTarget
public AbstractTarget, TargetEvaluation, FreeEnergyDifference, target_entries, target_requirements,
       target_values, target_gradients, average, average_gradient, parameters, active_names

# Targets on top of observables. A target declares
#   scalar entries (label, family, reference, scale, weight, unit) and, through the target
#   interface, its requirements (ensemble averages), values and gradients at θ. Xisto
#   evaluates the requirements on the replay archives and gives the targets a
#   `TargetEvaluation`; the loss sees one residual (value − reference)/scale per entry.

"""
    AbstractTarget

Supertype of all targets. A target implements the target interface,
[`Xisto.target_entries`](@ref), [`Xisto.target_requirements`](@ref),
[`Xisto.target_values`](@ref) and [`Xisto.target_gradients`](@ref);
[`AverageTarget`](@ref), [`DerivedTarget`](@ref) and [`FreeEnergyTarget`](@ref) are built
on it.
"""
abstract type AbstractTarget end

"""
    Xisto.target_entries(t)::Vector{<:NamedTuple}

One `(label, family, reference, scale, weight)` per scalar entry of `t`, in the order of
its values. `reference` and `scale` may carry units (of one dimension); the entry's values
are in the reference's unit. The built-in targets may give `label = nothing`, which the
problem replaces by its default label.
"""
function target_entries end

"""
    Xisto.target_requirements(t)::Vector

The ensemble averages ([`EnsembleAverage`](@ref)) and free-energy differences
([`Xisto.FreeEnergyDifference`](@ref)) whose values and gradients `t` reads from the
[`TargetEvaluation`](@ref). A target without requirements depends on θ only.
"""
function target_requirements end

"""
    Xisto.target_values(t, ev::TargetEvaluation)::Vector{Float64}

The values of the entries of `t` (in their references' units). Xisto calls it at the
current parameters, at each line-search candidate, on each delete-block jackknife
replicate and on each split half.
"""
function target_values end

"""
    Xisto.target_gradients(t, ev::TargetEvaluation)::Matrix{Float64}

The parameter gradients of the entries of `t`: entries × active parameters
([`Xisto.active_names`](@ref)`(ev)`), at the current parameters only.
"""
function target_gradients end

target_requirements(t::AbstractTarget) = []

"""
Name of an observable in default labels: a function's name, a callable struct's or
logger's type name (a `GeneralObservableLogger` takes its function's name).
"""
observable_name(f::Function) = (name = nameof(f); Base.isidentifier(name) ? String(name) :
                                                       String(nameof(typeof(f))))
observable_name(logger::GeneralObservableLogger) = observable_name(logger.observable)
observable_name(obs) = String(nameof(typeof(obs)))

"""
    EnsembleAverage(ensemble, observable; state)

The average of `observable` (a function, a Molly logger or a [`ReducedPotential`](@ref))
in one state of `ensemble`, selected by index, `ThermoState` name or temperature. Its
value is a plain `Float64` or `Vector{Float64}` in the observable's unit (found once on the
state's unitful template system).
"""
struct EnsembleAverage{E,O}
    ensemble::E
    observable::O
    state::Int
    unit::Unitful.Units
    value_type::Type
    n_components::Union{Nothing,Int}
end

function EnsembleAverage(ensemble, observable; state)
    states = template_states(ensemble)
    s = state_index(states, state)
    return EnsembleAverage(ensemble, observable, s, observable_signature(observable, states[s]))
end

EnsembleAverage(ensemble, observable, state::Integer, signature) = EnsembleAverage(
    ensemble, observable, Int(state), signature.unit, signature.value_type,
    signature.n_components)

Base.:(==)(a::EnsembleAverage, b::EnsembleAverage) =
    a.ensemble === b.ensemble && isequal(a.observable, b.observable) && a.state == b.state
Base.hash(a::EnsembleAverage, h::UInt) =
    hash(a.state, hash(objectid(a.ensemble), hash(a.observable, h)))

"""
    FreeEnergyDifference(ensemble, i => j)

A target requirement: the free-energy difference `F_j − F_i` between two states of
`ensemble` (indices or `ThermoState` names) and its parameter gradient, read with
`Molly.free_energy_difference` and [`free_energy_gradient`](@ref).
"""
struct FreeEnergyDifference{E}
    ensemble::E
    from::Int
    to::Int
end

function FreeEnergyDifference(ensemble, states::Pair)
    templates = template_states(ensemble)
    return FreeEnergyDifference(ensemble, state_index(templates, first(states)),
                                state_index(templates, last(states)))
end

Base.:(==)(a::FreeEnergyDifference, b::FreeEnergyDifference) =
    a.ensemble === b.ensemble && a.from == b.from && a.to == b.to
Base.hash(a::FreeEnergyDifference, h::UInt) = hash((a.from, a.to), hash(objectid(a.ensemble), h))

"""A plain number (or array of them) in `unit`: quantities stripped, plain values as given."""
plain_in(unit, x::Unitful.Quantity) = ustrip(unit, x)
plain_in(unit, x::Number) = x
plain_in(unit, x::AbstractArray) = map(v -> plain_in(unit, v), x)

"""Entries of a target given as scalars (broadcast) or one value per entry."""
function per_entry(x, n, name)
    x isa AbstractArray || return fill(x, n)
    length(x) == n ||
        throw(ArgumentError("$(name) has $(length(x)) elements for $(n) entries"))
    return vec(collect(x))
end

"""
Plain references, scales and weights of `n` entries in the unit `unit` (the reference's,
or `observable_unit` for a unitless reference), validated.
"""
function plain_entries(reference, scale, weight, n, observable_unit)
    reference_unit = value_unit(reference)
    unit_ = reference_unit == NoUnits ? observable_unit : reference_unit
    plain(x, name) = map(per_entry(x, n, name)) do v
        v isa Unitful.Quantity && dimension(v) != dimension(unit_) && throw(ArgumentError(
            "$(name) $(v) does not match the unit $(unit_) of the target's values"))
        Float64(plain_in(unit_, v))
    end
    references, scales = plain(reference, "reference"), plain(scale, "scale")
    weights = Float64.(per_entry(weight, n, "weight"))
    all(isfinite, references) || throw(ArgumentError("target references must be finite"))
    all(s -> isfinite(s) && s > 0, scales) ||
        throw(ArgumentError("target scales must be finite and positive"))
    all(w -> isfinite(w) && w >= 0, weights) ||
        throw(ArgumentError("target weights must be finite and non-negative"))
    return (; references, scales, weights, unit=unit_)
end

checked_labels(::Nothing, n) = nothing
function checked_labels(labels, n)
    length(labels) == n ||
        throw(ArgumentError("$(length(labels)) labels for $(n) target entries"))
    return String.(collect(labels))
end

"""
    AverageTarget(ensemble, observable; states, reference, scale, weight=1.0, family,
                  labels=nothing)

Ensemble averages of `observable` (a function, a Molly logger or a
[`ReducedPotential`](@ref)) in the selected `states` of `ensemble`: one entry per state and
component of the observable, state-major. `states` is a state index, `ThermoState` name or
temperature, a vector of these, or `:all`. `reference`, `scale` and `weight` are scalars or
one value per entry; `reference` and `scale` may carry units (a unitless reference is in the
observable's unit), and the values are reported in the reference's unit. The default
label of an entry is `"<ensemble>.<observable>.<state name>[<component>]"`.
"""
struct AverageTarget{A<:EnsembleAverage,C} <: AbstractTarget
    averages::Vector{A}
    n_components::Union{Nothing,Int}
    conversion::C
    unit::Unitful.Units
    references::Vector{Float64}
    scales::Vector{Float64}
    weights::Vector{Float64}
    family::Symbol
    labels::Union{Nothing,Vector{String}}
end

function AverageTarget(ensemble, observable; states, reference, scale, weight=1.0, family,
                       labels=nothing)
    templates = template_states(ensemble)
    selected = states === :all ? collect(eachindex(templates)) :
        [state_index(templates, s) for s in (states isa AbstractVector ? states : [states])]
    isempty(selected) && throw(ArgumentError("an AverageTarget needs at least one state"))
    signature = observable_signature(observable, templates[first(selected)])
    averages = [EnsembleAverage(ensemble, observable, s, signature) for s in selected]
    n = length(selected) * something(signature.n_components, 1)
    entries = plain_entries(reference, scale, weight, n, signature.unit)
    return AverageTarget(averages, signature.n_components,
                         reference_conversion(signature.unit, reference), entries.unit,
                         entries.references, entries.scales, entries.weights, Symbol(family),
                         checked_labels(labels, n))
end

target_requirements(t::AverageTarget) = t.averages

target_entries(t::AverageTarget) = [
    (label=isnothing(t.labels) ? nothing : t.labels[i], family=t.family,
     reference=t.references[i] * t.unit, scale=t.scales[i] * t.unit, weight=t.weights[i])
    for i in eachindex(t.references)]

# The conversion applies to the raw average (a quantity for logged quantities), as the
#   value maps do.
target_values(t::AverageTarget, ev) = reduce(vcat, (
    entry_components(t.conversion(raw_average(ev, a)), t.n_components) for a in t.averages);
    init=Float64[])

function target_gradients(t::AverageTarget, ev)
    rows = map(t.averages) do a
        elements = raw_average_gradient(ev, a)
        isnothing(t.n_components) ?
            reshape(Float64[t.conversion(g) for g in elements], 1, :) :
            reduce(hcat, [Float64.(t.conversion(g)) for g in elements];
                   init=zeros(t.n_components, 0))
    end
    return reduce(vcat, rows; init=zeros(0, length(active_names(ev))))
end

entry_components(x::Number, ::Nothing) = [Float64(x)]
function entry_components(x::AbstractVector, n::Int)
    length(x) == n || throw(DimensionMismatch(
        "an observable value has $(length(x)) components, the target expects $(n)"))
    return Float64.(x)
end

"""
    DerivedTarget(f, inputs::EnsembleAverage...; reference, scale, weight=1.0, family,
                  labels=nothing, gradient=nothing)

A property computed from ensemble averages, possibly of several ensembles:
`f(a_1, a_2, …)` receives each input average as a plain `Float64` or `Vector{Float64}` in
its observable's unit and returns a number, or a vector, in the unit of `reference`. The
number of entries is the length of `labels`, else of an array `reference`, else one.

The gradient follows by the chain rule, `Σᵢ (∂f/∂aᵢ)·∇θ aᵢ`, with `∂f/∂aᵢ` from Enzyme
(forward mode) unless `gradient = (a, g) -> …` gives it directly: `a` is the tuple of
input averages, `g` the tuple of their parameter gradients (each a vector with one element
per active parameter, a number or a component vector), and it returns a vector with one
element per active parameter, the derivative of `f`'s value (a number or a vector).
"""
struct DerivedTarget{F,I<:Tuple,G} <: AbstractTarget
    f::F
    inputs::I
    gradient::G
    unit::Unitful.Units
    references::Vector{Float64}
    scales::Vector{Float64}
    weights::Vector{Float64}
    family::Symbol
    labels::Union{Nothing,Vector{String}}
end

function DerivedTarget(f, inputs::EnsembleAverage...; reference, scale, weight=1.0, family,
                       labels=nothing, gradient=nothing)
    isempty(inputs) && throw(ArgumentError("a DerivedTarget needs at least one input"))
    n = !isnothing(labels) ? length(labels) : reference isa AbstractArray ? length(reference) : 1
    entries = plain_entries(reference, scale, weight, n, NoUnits)
    return DerivedTarget(f, inputs, gradient, entries.unit, entries.references, entries.scales,
                         entries.weights, Symbol(family), checked_labels(labels, n))
end

target_requirements(t::DerivedTarget) = collect(t.inputs)

target_entries(t::DerivedTarget) = [
    (label=isnothing(t.labels) ? nothing : t.labels[i], family=t.family,
     reference=t.references[i] * t.unit, scale=t.scales[i] * t.unit, weight=t.weights[i])
    for i in eachindex(t.references)]

function derived_values(t::DerivedTarget, y)
    values = y isa Number ? [Float64(y)] : Float64.(collect(y))
    length(values) == length(t.references) || throw(DimensionMismatch(
        "the DerivedTarget function returns $(length(values)) values for " *
        "$(length(t.references)) entries"))
    return values
end

target_values(t::DerivedTarget, ev) =
    derived_values(t, t.f(map(a -> average(ev, a), t.inputs)...))

function target_gradients(t::DerivedTarget, ev)
    a = map(input -> average(ev, input), t.inputs)
    g = map(input -> plain_in(input.unit, raw_average_gradient(ev, input)), t.inputs)
    n_params = length(active_names(ev))
    derivative = isnothing(t.gradient) ? chain_rule_gradient(t.f, a, g, n_params) :
        t.gradient(a, g)
    length(derivative) == n_params || throw(DimensionMismatch(
        "the DerivedTarget gradient has $(length(derivative)) elements for $(n_params) " *
        "active parameters"))
    return reduce(hcat, [derived_values(t, d) for d in derivative];
                  init=zeros(length(t.references), 0))
end

"""
`Σᵢ (∂f/∂aᵢ)·gᵢ` per active parameter: the Jacobian of `f` in its flattened inputs from
Enzyme's forward mode (one pass per input component).
"""
function chain_rule_gradient(f, a, g, n_params)
    sizes = map(x -> x isa Number ? 0 : length(x), a)
    flat = Float64.(reduce(vcat, (x isa Number ? [x] : collect(x) for x in a)))
    unflatten(x) = begin
        offset = 0
        Tuple(map(sizes) do n
            n == 0 ? (offset += 1; x[offset]) :
                (block = x[(offset + 1):(offset + n)]; offset += n; block)
        end)
    end
    flat_f(x) = f(unflatten(x)...)
    columns = map(eachindex(flat)) do k
        dx = zeros(length(flat))
        dx[k] = 1.0
        only(Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), flat_f,
                             Enzyme.Duplicated(copy(flat), dx)))
    end
    input_gradients = reduce(vcat, (n == 0 ? [[x for x in gi]] :
                                            [[x[c] for x in gi] for c in 1:n]
                                    for (gi, n) in zip(g, sizes)))
    return [sum(columns[k] .* input_gradients[k][p] for k in eachindex(columns))
            for p in 1:n_params]
end

"""
    TargetEvaluation

What a target reads at one parameter point: the replay averages of its requirements, their
gradients (at the current parameters), the parameters and the active parameter names. Its
accessors are [`Xisto.average`](@ref), [`Xisto.average_gradient`](@ref),
`Molly.free_energy_difference`, [`free_energy_gradient`](@ref),
[`Xisto.parameters`](@ref) and [`Xisto.active_names`](@ref).
"""
struct TargetEvaluation{S,N<:NamedTuple,M<:NamedTuple}
    set::S
    states::N
    summaries::M
    active_names::Vector{String}
end

"""
    Xisto.average(ev, a::EnsembleAverage)

The replay average `a` at the evaluation's parameters: a `Float64` or `Vector{Float64}` in
the observable's unit.
"""
average(ev::TargetEvaluation, a::EnsembleAverage) = plain_in(a.unit, raw_average(ev, a))

"""
    Xisto.average_gradient(ev, a::EnsembleAverage)::Matrix{Float64}

The parameter gradient of the average `a`: components × active parameters (one row for a
scalar observable), in the observable's unit.
"""
function average_gradient(ev::TargetEvaluation, a::EnsembleAverage)
    elements = plain_in(a.unit, raw_average_gradient(ev, a))
    isnothing(a.n_components) && return reshape(Float64.(elements), 1, :)
    return reduce(hcat, [Float64.(g) for g in elements]; init=zeros(a.n_components, 0))
end

"""The replay estimate of `ensemble` in the evaluation, a leg source of Molly's cycle."""
replay_free_energies(ev::TargetEvaluation, ensemble) = ReplayFreeEnergies(
    getproperty(ev.summaries, ensemble_leg(ev.set.ensembles, ensemble)), ev.active_names,
    thermal_energies(template_states(ensemble)))

"""
    Molly.free_energy_difference(ev, ensemble, i, j)

The replay free-energy difference `F_j − F_i` between states `i` and `j` of `ensemble`
(indices or `ThermoState` names) at the evaluation's parameters, in energy units. A method
of `Molly.free_energy_difference`.
"""
function Molly.free_energy_difference(ev::TargetEvaluation, ensemble, i, j)
    states = template_states(ensemble)
    return Molly.free_energy_difference(replay_free_energies(ev, ensemble),
                                        state_index(states, i), state_index(states, j))
end

"""
    free_energy_gradient(ev, ensemble, i, j)

The parameter gradient of `Molly.free_energy_difference``(ev, ensemble, i, j)`,
one element per active parameter, in energy units (at the current parameters only).
"""
function free_energy_gradient(ev::TargetEvaluation, ensemble, i, j)
    states = template_states(ensemble)
    return free_energy_gradient(replay_free_energies(ev, ensemble), state_index(states, i),
                                state_index(states, j))
end

"""
    Xisto.parameters(ev)::FFParameterSet

The parameters θ of the evaluation: the union container over the ensembles.
"""
function parameters(ev::TargetEvaluation)
    sets = [summary.params for summary in values(ev.summaries)
            if hasproperty(summary, :params) && !isnothing(summary.params)]
    isempty(sets) && throw(ArgumentError("the evaluation has no parameters"))
    length(sets) == 1 && return only(sets)
    merged = Dict{String,Float64}()
    for set in sets, (name, value) in set
        get!(merged, name, Float64(value))
    end
    names = sort!(collect(keys(merged)))
    return FFParameterSet(ParameterSchema(names), [merged[name] for name in names])
end

"""
    Xisto.active_names(ev)::Vector{String}

The names of the trained (active) parameters, in the column order of
[`Xisto.target_gradients`](@ref).
"""
active_names(ev::TargetEvaluation) = ev.active_names

"""The name of the leg (ensemble) that `ensemble` is in `ensembles`, found by identity."""
function ensemble_leg(ensembles::NamedTuple, ensemble)
    for leg in keys(ensembles)
        getproperty(ensembles, leg) === ensemble && return leg
    end
    throw(ArgumentError("a target refers to an ensemble that is not in the problem's " *
                        "ensembles $(collect(keys(ensembles)))"))
end

function average_position(averages, state)
    i = findfirst(==(state), averages.target_states)
    isnothing(i) && throw(ArgumentError("state $(state) has no replay average"))
    return i
end

"""The raw replay average of `a` (a quantity for logged quantities)."""
function raw_average(ev::TargetEvaluation, a::EnsembleAverage)
    leg = ensemble_leg(ev.set.ensembles, a.ensemble)
    averages = getproperty(getproperty(ev.summaries, leg).observable_averages,
                           request_name(ev.set, leg, a))
    return averages.averages[average_position(averages, a.state)]
end

"""Raw parameter gradient elements of `a`, one per active name of the evaluation."""
function raw_average_gradient(ev::TargetEvaluation, a::EnsembleAverage)
    leg = ensemble_leg(ev.set.ensembles, a.ensemble)
    gradients = getproperty(getproperty(ev.summaries, leg).observable_gradients,
                            request_name(ev.set, leg, a))
    row = gradients.gradients[average_position(gradients, a.state), :]
    return align_values_by_name(collect(row), gradients.param_names, ev.active_names)
end

function align_values_by_name(values, source_names, target_names)
    isempty(values) && throw(ArgumentError("cannot align an empty value collection"))
    aligned = [false * first(values) for _ in target_names]
    target_pos = Dict(String(name) => i for (i, name) in pairs(target_names))
    for (source_i, name) in pairs(source_names)
        target_i = get(target_pos, String(name), nothing)
        isnothing(target_i) || (aligned[target_i] = values[source_i])
    end
    return aligned
end

function align_matrix_by_name(matrix, source_names, target_names)
    T = eltype(matrix)
    aligned = zeros(T, length(target_names), length(target_names))
    target_pos = Dict(String(name) => i for (i, name) in pairs(target_names))
    for (source_i, name_i) in pairs(source_names)
        target_i = get(target_pos, String(name_i), nothing)
        isnothing(target_i) && continue
        for (source_j, name_j) in pairs(source_names)
            target_j = get(target_pos, String(name_j), nothing)
            isnothing(target_j) || (aligned[target_i, target_j] = matrix[source_i, source_j])
        end
    end
    return aligned
end

# ---------------------------------------------------------------------------------------
# Observable requests: what the replay of one ensemble evaluates for the targets.

"""
One per-frame series the replay of an ensemble evaluates: `observable` for the averages in
`state` (any state for a parameter-independent observable or a `ReducedPotential` with a
fixed state), with logged values from the frame-paired logger `logger` (`nothing` for
`ReducedPotential`).
"""
struct ObservableRequest{O}
    observable::O
    state::Int
    logger::Union{Nothing,Symbol}
end

"""
The observables of one ensemble: `sources` (request name => request) for the replay,
`loggers` (logger name => `n_steps -> logger`) for the production stage, and
the requests that need gradients (`gradient_names`, those of the loss targets).
"""
struct LegObservables{S<:NamedTuple,L<:NamedTuple}
    sources::S
    loggers::L
    gradient_names::Tuple
    request_keys::Vector{Any}
end

LegObservables(sources, loggers, gradient_names) =
    LegObservables(sources, loggers, gradient_names, Any[])
LegObservables() = LegObservables((;), (;), ())

# Requests share one series when the observable (by `isequal`) and the state it is evaluated
#   in agree: parameter-independent observables and `ReducedPotential` with a fixed state
#   have one series for every state.
request_key(a::EnsembleAverage) = (observable_function(a.observable),
    a.observable isa ReducedPotential ? (isnothing(a.observable.state) ? a.state : 0) :
    depends_on_parameters(observable_function(a.observable)) ? a.state : 0)

"""
The requests of one ensemble's averages, in first-use order. Observable `i` (by
`isequal`) logs as `:observable_<i>`; a request is named `:observable_<i>`, or
`:observable_<i>_<state>` when its series depends on the averaged state.
"""
function leg_observables(averages, gradient_averages)
    observables, keys_, names = Any[], Any[], Symbol[]
    sources, loggers = Pair{Symbol,Any}[], Pair{Symbol,Any}[]
    for a in averages
        f = observable_function(a.observable)
        i = findfirst(o -> isequal(o, f), observables)
        if isnothing(i)
            push!(observables, f)
            i = length(observables)
            a.observable isa ReducedPotential || push!(loggers, Symbol("observable_", i) =>
                (n -> frame_paired_logger(a.observable, a.value_type, n)))
        end
        key = request_key(a)
        any(k -> isequal(k, key), keys_) && continue
        push!(keys_, key)
        name = last(key) == 0 ? Symbol("observable_", i) : Symbol("observable_", i, "_", last(key))
        push!(names, name)
        push!(sources, name => ObservableRequest(
            a.observable, a.state,
            a.observable isa ReducedPotential ? nothing : Symbol("observable_", i)))
    end
    gradient_names = Tuple(unique(
        names[findfirst(k -> isequal(k, request_key(a)), keys_)] for a in gradient_averages))
    return LegObservables((; sources...), (; loggers...), gradient_names, keys_)
end

# ---------------------------------------------------------------------------------------
# The target set: every target and split check of a problem, resolved against its ensembles.

"""
The targets, split checks, loss and family weights of a problem, resolved against its
named ensembles (`ensembles`, by identity): the entries (`TargetEntry`) with plain
references, scales and weights, each entry's state name (`""` if none), and per ensemble
the observable requests and loggers of the replay. `monitored` holds the monitored
targets as a `TargetSet` of their own that shares these leg observables (`nothing` if
there are none); `requirements` are those of the fitted targets and split checks only.
"""
struct TargetSet{L<:AbstractLoss,P}
    targets::Vector{AbstractTarget}
    entries::Vector{TargetEntry}
    ranges::Vector{UnitRange{Int}}
    references::Vector{Float64}
    scales::Vector{Float64}
    weights::Vector{Float64}
    entry_states::Vector{String}
    family_weights::Dict{Symbol,Float64}
    loss::L
    split::P
    split_labels::Vector{String}
    ensembles::NamedTuple
    legs::Dict{Symbol,LegObservables}
    requirements::Vector{Any}
    monitored::Union{Nothing,TargetSet}
end

"""
    TargetSet(targets; ensembles, family_weights=(;), loss=MSELoss(), split=nothing,
              monitored=[])

Resolve `targets` (a vector of `AbstractTarget`s) and the split checks `split` (a
[`SplitValidation`](@ref); default `SplitValidation(targets)`) against `ensembles`, a
`NamedTuple` of the problem's ensembles by name. `family_weights` (a `NamedTuple` or a
dictionary by family) default to 1. `monitored` targets are replayed with the others
(their loggers and observables join the legs', without gradients) but are not fitted:
they form the set's `monitored` set, whose families must differ from the fitted ones.
"""
function TargetSet(targets::AbstractVector; ensembles::NamedTuple, family_weights=(;),
                   loss::AbstractLoss=MSELoss(), split=nothing, monitored=AbstractTarget[])
    configured = AbstractTarget[targets...]
    isempty(configured) && throw(ArgumentError("at least one target is required"))
    split = something(split, SplitValidation(configured))
    table = entry_table(configured, ensembles)
    split_labels = [something(check.label, split_check_default_label(check, ensembles))
                    for check in split.checks]
    length(unique(split_labels)) == length(split_labels) ||
        throw(ArgumentError("split check labels must be unique"))
    requirements = Any[]
    for t in configured
        append!(requirements, target_requirements(t))
    end
    loss_requirements = copy(requirements)
    for check in split.checks
        append!(requirements, check_requirements(check.prediction))
    end
    monitored = AbstractTarget[monitored...]
    monitored_requirements = Any[r for t in monitored for r in target_requirements(t)]
    # Monitored averages come last, so the fitted requests keep their names.
    replayed = vcat(requirements, monitored_requirements)
    legs = Dict{Symbol,LegObservables}()
    for leg in keys(ensembles)
        on_leg(r) = r isa EnsembleAverage && ensemble_leg(ensembles, r.ensemble) == leg
        averages = unique(filter(on_leg, replayed))
        isempty(averages) && continue
        legs[leg] = leg_observables(averages, unique(filter(on_leg, loss_requirements)))
    end
    for r in replayed
        r isa Union{EnsembleAverage,FreeEnergyDifference} || throw(ArgumentError(
            "unsupported target requirement $(typeof(r)): targets require EnsembleAverages " *
            "and FreeEnergyDifferences"))
        ensemble_leg(ensembles, r.ensemble)
    end
    family_weights = checked_family_weights(family_weights)
    # The monitored set has no split checks of its own.
    no_split = SplitValidation()
    monitored_set = isempty(monitored) ? nothing : validate_target_set(
        TargetSet{typeof(loss),typeof(no_split)}(
            monitored, table_fields(entry_table(monitored, ensembles))..., family_weights,
            loss, no_split, String[], ensembles, legs, monitored_requirements, nothing))
    set = TargetSet{typeof(loss),typeof(split)}(
        configured, table_fields(table)..., family_weights, loss, split, split_labels,
        ensembles, legs, requirements, monitored_set)
    validate_target_set(set)
    isnothing(monitored_set) || check_monitored_targets(set)
    return set
end

"""The entries of `targets` with their plain references, scales, weights and states."""
function entry_table(targets, ensembles)
    entries, ranges = TargetEntry[], UnitRange{Int}[]
    references, scales, weights, states = Float64[], Float64[], Float64[], String[]
    for (i, t) in pairs(targets)
        records = entry_records(t, ensembles)
        first_i = length(entries) + 1
        for (e, record) in pairs(records)
            push!(entries, TargetEntry(record.label, record.family, i, e, record.unit,
                                       record.ensemble))
            push!(references, record.reference)
            push!(scales, record.scale)
            push!(weights, record.weight)
            push!(states, record.state)
        end
        push!(ranges, first_i:length(entries))
    end
    return (; entries, ranges, references, scales, weights, states)
end

table_fields(table) = (table.entries, table.ranges, table.references, table.scales,
                       table.weights, table.states)

"""Monitored and fitted targets share no label and no family."""
function check_monitored_targets(set::TargetSet)
    labels = intersect([entry.label for entry in set.entries],
                       [entry.label for entry in set.monitored.entries])
    isempty(labels) || throw(ArgumentError(
        "target labels must be unique; fitted and monitored: $(labels)"))
    families = intersect(target_families(set), target_families(set.monitored))
    isempty(families) || throw(ArgumentError(
        "a family is either fitted or monitored; both: $(families)"))
    return set
end

check_requirements(a::EnsembleAverage) = [a]
check_requirements(t) = target_requirements(t)

function checked_family_weights(family_weights)
    configured = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in pairs(family_weights))
    all(w -> isfinite(w) && w > 0, values(configured)) ||
        throw(ArgumentError("family weights must be finite and positive"))
    return configured
end

function validate_target_set(set::TargetSet)
    labels = [entry.label for entry in set.entries]
    length(unique(labels)) == length(labels) || throw(ArgumentError(
        "target labels must be unique; repeated: $(unique(filter(l -> count(==(l), labels) > 1, labels)))"))
    for family in target_families(set)
        startswith(String(family), "regularization") && throw(ArgumentError(
            "target family names starting with regularization are reserved"))
        sum(set.weights[i] for i in eachindex(set.entries)
            if set.entries[i].family == family) > 0 ||
            throw(ArgumentError("family $(family) must have a positive target weight sum"))
    end
    return set
end

"""
The entries of `t` as plain records: label (defaults resolved), family, reference, scale,
weight, unit, ensemble name and state name.
"""
function entry_records(t::AbstractTarget, ensembles)
    entries = target_entries(t)
    leg = only_leg(target_requirements(t), ensembles)
    return map(entries) do entry
        unit_ = value_unit(entry.reference)
        isnothing(entry.label) && throw(ArgumentError(
            "the entries of a $(nameof(typeof(t))) need labels"))
        (label=String(entry.label), family=Symbol(entry.family),
         reference=Float64(plain_in(unit_, entry.reference)),
         scale=Float64(plain_in(unit_, entry.scale)), weight=Float64(entry.weight),
         unit=unit_, ensemble=leg, state="")
    end
end

state_name(a::EnsembleAverage) = template_states(a.ensemble)[a.state].name

function entry_records(t::AverageTarget, ensembles)
    leg = ensemble_leg(ensembles, first(t.averages).ensemble)
    labels = something(t.labels, [
        "$(leg).$(observable_name(a.observable)).$(state_name(a))" *
        (isnothing(t.n_components) ? "" : "[$(c)]")
        for a in t.averages for c in 1:something(t.n_components, 1)])
    states = [state_name(a) for a in t.averages for _ in 1:something(t.n_components, 1)]
    return [(label=labels[i], family=t.family, reference=t.references[i], scale=t.scales[i],
             weight=t.weights[i], unit=t.unit, ensemble=leg, state=states[i])
            for i in eachindex(t.references)]
end

function entry_records(t::DerivedTarget, ensembles)
    leg = only_leg(t.inputs, ensembles)
    first_input = first(t.inputs)
    base = "$(ensemble_leg(ensembles, first_input.ensemble))." *
           "$(observable_name(first_input.observable)).$(state_name(first_input))"
    n = length(t.references)
    labels = something(t.labels, [n == 1 ? base : "$(base)[$(i)]" for i in 1:n])
    return [(label=labels[i], family=t.family, reference=t.references[i], scale=t.scales[i],
             weight=t.weights[i], unit=t.unit, ensemble=leg, state=state_name(first_input))
            for i in 1:n]
end

"""The one ensemble name of `requirements`, or `nothing` if they span none or several."""
function only_leg(requirements, ensembles)
    legs = unique(ensemble_leg(ensembles, r.ensemble) for r in requirements
                  if r isa Union{EnsembleAverage,FreeEnergyDifference})
    return length(legs) == 1 ? only(legs) : nothing
end

target_families(set::TargetSet) = unique(entry.family for entry in set.entries)

family_weight(set::TargetSet, family) = get(set.family_weights, family, 1.0)

leg_observables(set::TargetSet, leg::Symbol) = get(set.legs, leg, LegObservables())

"""The request that holds the series of the average `a` on `leg`."""
function request_name(set::TargetSet, leg::Symbol, a::EnsembleAverage)
    observables = leg_observables(set, leg)
    key = request_key(a)
    i = findfirst(k -> isequal(k, key), observables.request_keys)
    isnothing(i) && throw(ArgumentError(
        "no replay request for the average of $(observable_name(a.observable)) in state " *
        "$(a.state) of $(leg)"))
    return keys(observables.sources)[i]
end

"""Logger names whose frame-paired values the replay of `leg` reads."""
leg_logger_names(set::TargetSet, leg::Symbol) = keys(leg_observables(set, leg).loggers)

"""
Initial per-frame values of each request of `leg`: the logged values of its logger, or
`nothing` for a request with no logger (filled in by the replay).
"""
function request_values(set::TargetSet, leg::Symbol, logged::NamedTuple)
    sources = leg_observables(set, leg).sources
    return NamedTuple{keys(sources)}(map(values(sources)) do request
        isnothing(request.logger) ? nothing : getproperty(logged, request.logger)
    end)
end

"""
The ensembles that the gates and the replay chain use: those a fitted target or split
check reads, or that no target reads. An ensemble that only monitored targets read is
sampled and evaluated for them alone.
"""
function fitted_legs(set::TargetSet)
    isnothing(set.monitored) && return keys(set.ensembles)
    reads(requirements, leg) =
        any(r -> ensemble_leg(set.ensembles, r.ensemble) == leg, requirements)
    return Tuple(leg for leg in keys(set.ensembles)
                 if reads(set.requirements, leg) || !reads(set.monitored.requirements, leg))
end

"""
The monitored targets of `set` that read only the ensembles `legs`, as a set like
`set.monitored` (itself when all do), or `nothing` if there are none.
"""
function monitored_targets_on(set::TargetSet, legs)
    monitored = set.monitored
    isnothing(monitored) && return nothing
    reads_only(t) = all(r -> ensemble_leg(set.ensembles, r.ensemble) in legs,
                        target_requirements(t))
    kept = filter(reads_only, monitored.targets)
    length(kept) == length(monitored.targets) && return monitored
    isempty(kept) && return nothing
    return TargetSet{typeof(monitored.loss),typeof(monitored.split)}(
        kept, table_fields(entry_table(kept, set.ensembles))..., monitored.family_weights,
        monitored.loss, monitored.split, String[], set.ensembles, set.legs,
        Any[r for t in kept for r in target_requirements(t)], nothing)
end

"""States whose replay averages the targets and split checks of `leg` read (all if none)."""
function required_replay_target_states(set::TargetSet, state, leg::Symbol)
    states = reduce(vcat, (requirement_states(set, r, state, leg) for r in set.requirements);
                    init=Int[])
    return isempty(states) ? collect(1:n_states(state.state_space)) : sort(unique(states))
end

requirement_states(set::TargetSet, a::EnsembleAverage, state, leg) =
    ensemble_leg(set.ensembles, a.ensemble) == leg ? [a.state] : Int[]
requirement_states(set::TargetSet, d::FreeEnergyDifference, state, leg) =
    ensemble_leg(set.ensembles, d.ensemble) == leg ? [d.from, d.to] : Int[]

"""A `TargetEvaluation` of `set` on named replay `summaries`."""
function TargetEvaluation(set::TargetSet, states::NamedTuple, summaries::NamedTuple;
                          parameter_names=nothing)
    names = isnothing(parameter_names) ? summary_parameter_names(summaries) :
        String.(collect(parameter_names))
    return TargetEvaluation(set, states, summaries, names)
end

function summary_parameter_names(summaries)
    names = String[]
    for summary in values(summaries)
        hasproperty(summary, :free_energy_gradients) || continue
        for name in summary.free_energy_gradients.param_names
            name in names || push!(names, name)
        end
    end
    return names
end

"""The values of every entry of `set`, in entry order."""
function target_set_values(set::TargetSet, states::NamedTuple, summaries::NamedTuple;
                           parameter_names=nothing)
    ev = TargetEvaluation(set, states, summaries; parameter_names)
    values = Float64[]
    for (t, range) in zip(set.targets, set.ranges)
        target_values_ = target_values(t, ev)
        length(target_values_) == length(range) || throw(DimensionMismatch(
            "$(nameof(typeof(t))) returned $(length(target_values_)) values for " *
            "$(length(range)) entries"))
        append!(values, target_values_)
    end
    return values
end

"""Values and parameter gradients of every entry, with the loss, as `OptimisationTargets`."""
function optimisation_targets(set::TargetSet, states::NamedTuple, summaries::NamedTuple;
                              parameter_names=nothing)
    ev = TargetEvaluation(set, states, summaries; parameter_names)
    values = target_set_values(set, states, summaries; parameter_names)
    gradients = reduce(vcat, map(zip(set.targets, set.ranges)) do (t, range)
        G = target_gradients(t, ev)
        size(G) == (length(range), length(ev.active_names)) || throw(DimensionMismatch(
            "$(nameof(typeof(t))) returned gradients of size $(size(G)); expected " *
            "$((length(range), length(ev.active_names)))"))
        G
    end)
    return OptimisationTargets(
        values, gradients, set.references, set.scales;
        weights=set.weights, labels=[entry.label for entry in set.entries],
        families=[entry.family for entry in set.entries],
        family_weights=[family_weight(set, entry.family) for entry in set.entries],
        set.loss, set.entries)
end

"""
The recorded loss of `values`: each family's loss with its within-family weights,
combined as `Σ_f (F_f/ΣF)·L_f` (the family order of the recorded loss). By linearity in
`w`, `L_f(r, w/W) = L_f(r, w)/W`, so `MSELoss` keeps its plain arithmetic.
"""
function training_values_loss(set::TargetSet, values)
    residuals = [Float64((values[i] - set.references[i]) / set.scales[i])
                 for i in eachindex(set.entries)]
    families = target_families(set)
    family_weights = [family_weight(set, family) for family in families]
    return Float64(sum(zip(families, family_weights)) do (family, weight)
        members = findall(entry -> entry.family == family, set.entries)
        weight_sum = sum(set.weights[i] for i in members)
        loss = loss_value(set.loss, residuals[members], set.weights[members],
                          set.entries[members])
        weight / sum(family_weights) * loss / weight_sum
    end)
end

"""Per-family and total losses of the full target set, for monitoring only."""
function monitoring_family_losses(set::TargetSet, values)
    all(isfinite, values) || return nothing
    recorded = OptimisationTargets(
        Float64.(values), zeros(length(values), 0), set.references, set.scales;
        weights=set.weights, families=[entry.family for entry in set.entries],
        family_weights=[family_weight(set, entry.family) for entry in set.entries],
        set.loss, set.entries)
    return Dict{Symbol,Float64}(
        component.name => component.loss for component in family_objectives(recorded))
end

# ---------------------------------------------------------------------------------------
# Replay values of the requests.

"""
Per-frame values at `params` for every name of `values` that has a source: requests are
evaluated through `observable_frame_values` (one evaluation per distinct observable and
evaluation state), parameter-independent ones keep their logged values unless the frames
are mapped to the geometry of `params` (`mapped_replay_source`) or the context trains
coordinate-map parameters, and they read coordinates. `ReducedPotential` requests are
taken from `physical_reduced_potentials`, if given (those of `frames` at `params`).
"""
function replay_observable_values(values, sources, context, frames, params;
                                  worker_contexts=nothing, physical_reduced_potentials=nothing)
    frames = mapped_replay_source(context, frames, params)
    names = [name for name in keys(values) if haskey(sources, name) &&
             needs_replay_values(getproperty(sources, name), context, frames)]
    requests = [getproperty(sources, name) for name in names]
    logged = Dict{Any,Any}(observable_function(getproperty(sources, name).observable) =>
                           getproperty(values, name)
                           for name in names
                           if !depends_on_parameters(
                               observable_function(getproperty(sources, name).observable)))
    evaluated = isempty(requests) ? [] : observable_frame_values(
        context, frames, params,
        [(request.observable, evaluation_state(request.observable, context, request.state))
         for request in requests]; logged, worker_contexts, physical_reduced_potentials)
    return NamedTuple{keys(values)}(map(keys(values)) do name
        i = findfirst(==(name), names)
        isnothing(i) ? getproperty(values, name) : evaluated[i]
    end)
end

needs_replay_values(request::ObservableRequest, context, frames) =
    request.observable isa ReducedPotential ||
    depends_on_parameters(observable_function(request.observable)) ||
    reevaluated_on_coordinates(context, observable_function(request.observable), frames)

"""
Direct gradient terms of every name of `values` with a source that has one, as
`local_replay_observable_gradients` takes them (one evaluation per distinct observable
and evaluation state).
"""
function replay_observable_direct_gradients(values, sources, context, frames, params;
                                            worker_contexts=nothing)
    pairs_ = Pair{Symbol,Any}[]
    evaluated = Pair{Any,Any}[]
    for name in keys(values)
        source = get(sources, name, nothing)
        isnothing(source) && continue
        direct = source_direct_gradients(source, context, frames, params, evaluated;
                                         worker_contexts)
        isnothing(direct) || push!(pairs_, name => direct)
    end
    return (; pairs_...)
end

function source_direct_gradients(request::ObservableRequest, context, frames, params,
                                 evaluated; worker_contexts=nothing)
    f = observable_function(request.observable)
    state = evaluation_state(request.observable, context, request.state)
    i = findfirst(p -> isequal(first(p), (f, state)), evaluated)
    isnothing(i) || return last(evaluated[i])
    direct = observable_direct_gradients(context, frames, params, request.observable, state;
                                         worker_contexts)
    push!(evaluated, (f, state) => direct)
    return direct
end
