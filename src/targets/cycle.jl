using Molly
using Unitful

export FreeEnergyTarget
public free_energy_gradient

# Free-energy targets through Molly's `ThermodynamicCycle`. Xisto evaluates a cycle at θ by replacing each leg
#   whose source is an ensemble of the problem with that ensemble's replay estimate
#   (`ReplayFreeEnergies`), a leg source of Molly's interface, and adds the parameter
#   gradient Molly's cycle does not have.

# Replay free energies f (in kT) and their gradients ⟨∂θ u_k⟩_k − ⟨∂θ u_ref⟩_ref, both by
#   position among the replay target states of a summary. Gradients are aligned by name,
#   so a parameter absent from the leg contributes zero.
reduced_free_energy_difference(summary, pi::Integer, pj::Integer) =
    summary.replay_free_energies.free_energies[pj] -
    summary.replay_free_energies.free_energies[pi]

function reduced_free_energy_gradient(summary, pi::Integer, pj::Integer, names)
    grads = summary.free_energy_gradients
    return align_values_by_name(grads.gradients[pj, :] .- grads.gradients[pi, :],
                                grads.param_names, names)
end

function replay_state_position(target_states, k)
    p = findfirst(==(k), target_states)
    isnothing(p) && throw(ArgumentError("state $(k) has no replay free energy"))
    return p
end

"""Thermal energy kT of each state, `inv(β)` in the system's energy units (as Molly)."""
thermal_energies(states) = [Float64(inv(ts.beta)) * ts.system.energy_units for ts in states]

"""The shared kT of states `i` and `j`; an error if their temperatures differ (as Molly)."""
function pair_thermal_energy(kT, i, j)
    for k in (i, j)
        1 <= k <= length(kT) ||
            throw(ArgumentError("state index $(k) is outside 1:$(length(kT))"))
    end
    isapprox(kT[i], kT[j]) || throw(ArgumentError(
        "states $(i) and $(j) have different temperatures (kBT $(kT[i]) and $(kT[j])); " *
        "their free-energy difference in energy units would need a single kBT"))
    return kT[i]
end

"""
    ReplayFreeEnergies(summary, active_names, kT)

The replay estimate of one ensemble at θ, as a leg source of Molly's `ThermodynamicCycle`:
`summary` is the ensemble's replay summary, `active_names` the order of the gradients and
`kT` the thermal energy of each of its states. States are indices.
"""
struct ReplayFreeEnergies{S,K}
    summary::S
    active_names::Vector{String}
    kT::Vector{K}
end

function replay_positions(src::ReplayFreeEnergies, i, j)
    target_states = src.summary.replay_free_energies.target_states
    return replay_state_position(target_states, i), replay_state_position(target_states, j)
end

function Molly.free_energy_difference(src::ReplayFreeEnergies, i::Integer, j::Integer)
    kT = pair_thermal_energy(src.kT, i, j)
    return reduced_free_energy_difference(src.summary, replay_positions(src, i, j)...) * kT
end

# The first-order standard error of self-normalised importance sampling from the archive's
#   mixture, var(f_j − f_i) ≈ Σₙ (w_nj − w_ni)², with frames taken as independent; correlated
#   frames make it too small. The delete-block jackknife errors of `target_values.csv`
#   account for the correlation.
function Molly.free_energy_difference_uncertainty(src::ReplayFreeEnergies, i::Integer,
                                                  j::Integer)
    kT = pair_thermal_energy(src.kT, i, j)
    weights = src.summary.weights
    weights isa MBARReplayWeights || throw(ArgumentError(
        "replay free-energy uncertainties need MBAR replay weights"))
    pi = replay_state_position(weights.target_states, i)
    pj = replay_state_position(weights.target_states, j)
    return sqrt(sum(abs2, @view(weights.weights[:, pj]) .- @view(weights.weights[:, pi]))) * kT
end

"""
    free_energy_gradient(source, i, j)

The parameter gradient of the free-energy difference `F_j − F_i` of a leg source,
``\\langle\\partial_\\theta u_j\\rangle_j-\\langle\\partial_\\theta u_i\\rangle_i`` in
energy units: one element per active parameter, zero for a parameter absent from the
source. Xisto implements it for its replay estimate of an ensemble at θ; a target reads
it through [`free_energy_gradient`](@ref)`(ev, ensemble, i, j)`.
"""
function free_energy_gradient(src::ReplayFreeEnergies, i::Integer, j::Integer)
    kT = pair_thermal_energy(src.kT, i, j)
    return reduced_free_energy_gradient(src.summary, replay_positions(src, i, j)...,
                                        src.active_names) .* kT
end

"""
    FreeEnergyTarget(cycle::ThermodynamicCycle; reference, scale, weight=1.0, family, label)

A free energy composed by Molly's `ThermodynamicCycle`, with one entry. Legs whose source
is an ensemble of the problem are evaluated from its replay at θ, between any pair of its
states (indices or `ThermoState` names, resolved here); other legs and the cycle's
`correction` are constants. Each leg is converted to energy units with the kT of its own
states. The gradient is ``\\sum_i c_i \\partial_\\theta \\Delta F_i``, with zero for a
parameter absent from a leg.

`reference` and `scale` may carry units; a unitless reference is in the energy unit of the
first leg.
"""
struct FreeEnergyTarget{C<:ThermodynamicCycle} <: AbstractTarget
    cycle::C
    requirements::Vector{FreeEnergyDifference}
    unit::Unitful.Units
    reference::Float64
    scale::Float64
    weight::Float64
    family::Symbol
    label::String
end

function FreeEnergyTarget(cycle::ThermodynamicCycle; reference, scale, weight=1.0, family,
                          label)
    legs = map(cycle.legs) do leg
        leg.source isa TSSEnsemble || return leg
        states = template_states(leg.source)
        i, j = state_index(states, leg.from), state_index(states, leg.to)
        pair_thermal_energy(thermal_energies(states), i, j)
        ThermodynamicCycleLeg(leg.source, i => j; coefficient=leg.coefficient, name=leg.name)
    end
    leg = first(legs)
    cycle_unit = leg.source isa TSSEnsemble ?
        template_states(leg.source)[leg.from].system.energy_units :
        value_unit(Molly.free_energy_difference(leg.source, leg.from, leg.to))
    entries = plain_entries(reference, scale, weight, 1, cycle_unit)
    dimension(entries.unit) == dimension(cycle_unit) || throw(ArgumentError(
        "the reference unit $(entries.unit) does not match the cycle's unit $(cycle_unit)"))
    requirements = FreeEnergyDifference[FreeEnergyDifference(leg.source, leg.from, leg.to)
                                        for leg in legs if leg.source isa TSSEnsemble]
    return FreeEnergyTarget(ThermodynamicCycle(legs...; correction=cycle.correction),
                            requirements, entries.unit, only(entries.references),
                            only(entries.scales), only(entries.weights), Symbol(family),
                            String(label))
end

target_requirements(t::FreeEnergyTarget) = t.requirements

target_entries(t::FreeEnergyTarget) = [(label=t.label, family=t.family,
    reference=t.reference * t.unit, scale=t.scale * t.unit, weight=t.weight)]

"""The cycle of `t` with each ensemble leg's source replaced by its replay estimate."""
function replay_cycle(t::FreeEnergyTarget, ev)
    legs = map(t.cycle.legs) do leg
        leg.source isa TSSEnsemble || return leg
        ThermodynamicCycleLeg(replay_free_energies(ev, leg.source), leg.from => leg.to;
                              coefficient=leg.coefficient, name=leg.name)
    end
    return ThermodynamicCycle(legs...; correction=t.cycle.correction)
end

target_values(t::FreeEnergyTarget, ev) =
    [Float64(plain_in(t.unit, Molly.free_energy(replay_cycle(t, ev))))]

function target_gradients(t::FreeEnergyTarget, ev)
    gradient = zeros(length(active_names(ev)))
    for leg in t.cycle.legs
        leg.source isa TSSEnsemble || continue
        gradient .+= leg.coefficient .*
            plain_in(t.unit, free_energy_gradient(ev, leg.source, leg.from, leg.to))
    end
    return reshape(gradient, 1, :)
end
