using LinearAlgebra
using Molly
using Unitful

export ReducedPotential
public observable, observable_gradient, observable_coordinate_gradient, uses_neighbors

"""
    ReducedPotential(; per=1, state=nothing)

The observable `u_k(x)/(β_k·per)` in energy units: `(U + pV)/per` in a state with a
pressure, `U/per` otherwise. `k` is the averaged state by default. `state` (a state index,
a `ThermoState` name or a temperature) evaluates every frame with that one state's
Hamiltonian instead, which only matters to reproduce a convention.

Xisto reuses the reduced potentials and their gradients it computes for replay, so the
per-frame value is `u_k/(β_k·per)` on the injected system of state `k` and the direct
gradient is the reduced-potential gradient scaled by `1/(β_k·per)`.
"""
struct ReducedPotential{P <: Real, S}
    per::P
    state::S
end

function ReducedPotential(; per::Real=1, state=nothing)
    isfinite(per) && per > 0 ||
        throw(ArgumentError("ReducedPotential per must be finite and positive, got $(per)"))
    return ReducedPotential(per, state)
end

"""
    Xisto.observable(logger)

The observable of a Molly logger: the function `f(sys, neighbors, step_n, buffers;
n_threads, kwargs...)` it calls on one configuration. Any `GeneralObservableLogger` is an
observable through its `observable` field. Another logger type opts in with a method of
this function. Loggers whose value is not a function of one configuration cannot be
reweighted and raise an `ArgumentError`.
"""
observable(logger::GeneralObservableLogger) = logger.observable

observable(logger::Union{TimeCorrelationLogger, AverageObservableLogger}) = throw(ArgumentError(
    "$(nameof(typeof(logger))) accumulates its value over a trajectory, not over one " *
    "configuration, so it cannot be reweighted; pass the observable function instead"))

observable(logger::Union{DisplacementsLogger, TrajectoryWriter}) = throw(ArgumentError(
    "$(nameof(typeof(logger))) records trajectory data, not an observable of one " *
    "configuration, so it cannot be reweighted"))

observable(logger) = throw(ArgumentError(
    "$(nameof(typeof(logger))) has no Xisto.observable method, so it cannot be " *
    "reweighted; pass the observable function itself (a function, or a callable struct " *
    "<: Function), or define Xisto.observable(::$(nameof(typeof(logger))))"))

"""
The observable a target refers to: a function or callable struct as given, a
`ReducedPotential` as given, or the `observable` of a Molly logger.
"""
observable_function(f::Function) = f
observable_function(rp::ReducedPotential) = rp
observable_function(logger) = observable(logger)

"""
    Xisto.depends_on_parameters(f)

Whether the observable `f` depends on force-field parameters (default `true`). For an
observable that does not, Xisto uses the frame-paired logged values instead of
re-evaluating it at θ, and its direct gradient term is zero. Molly's density, volume,
coordinate and box observables return `false`.
"""
depends_on_parameters(f) = true

"""
    Xisto.uses_neighbors(f)

Whether the observable `f` reads its `neighbors` argument (default `true`). When it does
not, Xisto passes `nothing` instead of building a neighbour list for each replayed
frame (e.g. a dipole moment, which needs only coordinates and charges).
"""
uses_neighbors(f) = true

"""
    Xisto.depends_on_coordinates(f)

Whether the observable `f` reads atom coordinates (default `true`). Only parameter-
independent observables ask: their logged values are used unless a coordinate map
([`CoordinateMap`](@ref)) moves the frames to a candidate's geometry, and then those that
read coordinates are re-evaluated on the mapped frames, like parameter-dependent
observables, on unitless Float64 copies (so they must return plain numbers in the unit of
their unitful value; that unit is put back). Molly's density, volume and box observables,
which read only the box and the masses, return `false`.
"""
depends_on_coordinates(f) = true

"""
    Xisto.observable_gradient(f, sys, neighbors, active_names)

A user-supplied direct derivative of the observable `f` on one configuration: a `Vector`
with one element per name in `active_names`, each the derivative of `f`'s value (a number,
or a vector for a vector-valued `f`) with respect to that parameter at fixed coordinates
(the coordinate term of constraint-geometry parameters comes from
[`observable_coordinate_gradient`](@ref)). `sys` is the unitless
CPU system with θ injected and the frame's coordinates and boundary. The default returns
`nothing`, which means that Xisto differentiates `f` with Enzyme.
"""
observable_gradient(f, sys, neighbors, active_names) = nothing

"""
    Xisto.observable_coordinate_gradient(f, sys, neighbors)

A user-supplied derivative of the observable `f` with respect to the atom coordinates of
one configuration: for a scalar `f`, a vector with one 3-vector per atom (∂f/∂xᵢ, plain
numbers in the units of `f` per nm, on the unitless CPU system `sys`); for a vector-valued
`f`, one such vector per component. Xisto needs it only when constraint-geometry
(coordinate-map) parameters are trained: the map moves the atoms, so the direct term of
`f` gains the map's pullback of ∂f/∂x (`coordinate_map_pullback`), whether `f` depends on
parameters or not (`depends_on_coordinates`). `observable_gradient` stays the derivative at
fixed coordinates. The default returns `nothing`, which means that Xisto differentiates
`f` with respect to the coordinates with Enzyme (an `ArgumentError` names `f` if it
cannot). Enzyme's derivative holds almost everywhere, which is not enough for an observable
that is piecewise constant in the coordinates (a histogram: the derivative of its average
comes from the bin edges); give such an observable a method that refuses, as the water
example's `BinnedRDF` does, or a smoothed form (`SmoothedRDF`).
"""
observable_coordinate_gradient(f, sys, neighbors) = nothing

"""
    state_index(states, selector)

The index in `states` (`ThermoState`s) of the state that `selector` names: an index, a
`ThermoState` name, or a temperature matched to `1/(R·β)` within 1e-3 K. No match, or
several, is an `ArgumentError`.
"""
function state_index(states, i::Integer)
    1 <= i <= length(states) ||
        throw(ArgumentError("state index $(i) is outside 1:$(length(states))"))
    return Int(i)
end

state_index(states, name::AbstractString) =
    only_state_match(findall(ts -> ts.name == name, states), "name \"$(name)\"")

state_index(states, temperature::Unitful.Temperature) = only_state_match(
    findall(ts -> abs(state_temperature(ts) - ustrip(u"K", temperature)) <= 1e-3, states),
    "temperature $(temperature)")

state_index(states, selector) =
    throw(ArgumentError("a state is selected by index, name or temperature, got $(selector)"))

function only_state_match(matches, description)
    length(matches) == 1 || throw(ArgumentError(
        isempty(matches) ? "no state has $(description)" :
                           "several states have $(description): $(matches)"))
    return only(matches)
end

# β is in the inverse of the system's energy units; unitless systems use kJ/mol (Molly's).
function state_temperature(ts)
    energy_unit = ts.system.energy_units == NoUnits ? u"kJ * mol^-1" : ts.system.energy_units
    return Float64(ustrip(u"K", (1 / ts.beta) * energy_unit / Unitful.R))
end

"""Unit of an observable value: a number, a quantity, or an array of either."""
value_unit(x::Number) = unit(x)

function value_unit(x::AbstractArray)
    isempty(x) && return NoUnits
    units = unique(unit.(x))
    length(units) == 1 ||
        throw(ArgumentError("observable values with mixed units $(units) are not supported"))
    return only(units)
end

evaluate_observable(f, sys) =
    f(sys, find_neighbors(sys; n_threads=1), 0, default_buffers(sys); n_threads=1)

"""
    observable_signature(obs, ts::ThermoState)

The value type and unit of the observable `obs` (a function, a Molly logger or a
`ReducedPotential`) in the state `ts`, found once when the problem is built:
- **Value type.** A Molly logger's own value type; for a function, the type of its value on
  a CPU copy of the unitful system `ts.system`, which is what Xisto's frame-paired logger
  records.
- **Unit.** The unit of that value (`NoUnits` for plain numbers). `ReducedPotential`
  is in the system's energy units.
- **Components.** `n_components` is the length of a vector value, `nothing` for a number.
- **Rule for re-evaluated values.** An observable that depends on parameters is
  re-evaluated on unitless Float64 copies, so it must return its values there as plain
  numbers in the same unit: its value on the unitless copy must agree with its value on the
  unitful system, stripped of that unit, to 1e-3 relative (the systems differ in float type
  only). Otherwise this throws an `ArgumentError`, for example for Molly's `density`, whose
  unitless value is in g mol⁻¹ nm⁻³ but whose unitful value is in kg m⁻³.
"""
observable_signature(rp::ReducedPotential, ts) =
    (; value_type=Float64, unit=ts.system.energy_units, n_components=nothing)

function observable_signature(obs, ts)
    f = observable_function(obs)
    sys = System(ts.system; array_type=Array, loggers=())
    x = evaluate_observable(f, sys)
    u = value_unit(x)
    if depends_on_parameters(f)
        x0 = evaluate_observable(f, cpu_unitless_system(ts.system, Float64))
        check_unitless_observable_values(f, x, x0, u)
    end
    return (; value_type=obs isa GeneralObservableLogger ? logger_value_type(obs) : typeof(x),
            unit=u, n_components=x isa Number ? nothing : length(x))
end

logger_value_type(::GeneralObservableLogger{T}) where {T} = T

function check_unitless_observable_values(f, x, x0, u)
    value_unit(x0) == NoUnits || throw(ArgumentError(
        "observable $(f) returns values with units on a unitless system; it is " *
        "re-evaluated on unitless systems, so return plain numbers there"))
    a, b = Float64.(collect(ustrip.(u, x))), Float64.(collect(x0))
    size(a) == size(b) || throw(ArgumentError(
        "observable $(f) returns values of different sizes on unitful and unitless systems"))
    scale = max(norm(a), norm(b))
    scale == 0 || norm(a .- b) <= 1e-3 * scale || throw(ArgumentError(
        "observable $(f) gives $(x) on the unitful system but $(x0) on its unitless copy: " *
        "re-evaluated values must be plain numbers in the unit of its unitful value ($(u)), " *
        "or the observable must be marked Xisto.depends_on_parameters(f) = false"))
    return nothing
end

"""
    reference_conversion(observable_unit, reference)

A function that converts a value of an observable whose unit is `observable_unit` (a
quantity, or a plain number in that unit) to a plain number in the unit of `reference`. A
unitless `reference` means the observable's own unit. A reference of another dimension is
an `ArgumentError`. On logged quantities the conversion is `ustrip(unit(reference), x)`.
"""
function reference_conversion(observable_unit, reference)
    reference_unit = value_unit(reference)
    target = reference_unit == NoUnits ? observable_unit : reference_unit
    dimension(target) == dimension(observable_unit) || throw(ArgumentError(
        "reference unit $(reference_unit) does not match the observable's unit " *
        "$(observable_unit)"))
    with_unit(x::Unitful.Quantity) = x
    with_unit(x::Number) = x * observable_unit
    return x -> x isa AbstractArray ? ustrip.(target, with_unit.(x)) : ustrip(target, with_unit(x))
end

"""
    frame_paired_logger(obs, value_type, n_steps)

The logger Xisto adds to production stages for a target observable: a
`GeneralObservableLogger` of `observable_function(obs)` with `value_type` (from
[`observable_signature`](@ref)) and `n_steps` equal to the frame interval, so that its
values pair one to one with the archived frames. `ReducedPotential` needs none: its values
come from the replay reduced potentials.
"""
frame_paired_logger(::ReducedPotential, value_type, n_steps) = nothing

frame_paired_logger(obs, value_type, n_steps) =
    GeneralObservableLogger(observable_function(obs), value_type, n_steps)
