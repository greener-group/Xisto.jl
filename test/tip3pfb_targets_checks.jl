using Random
using Test

using Xisto
using Xisto: AbstractTarget
using Xisto: evaluation_state, observable_frame_values, optimisation_targets, target_set_values

include("refine_problem.jl")
include("replay_fd_helpers.jl")
include(joinpath(@__DIR__, "..", "examples", "common", "properties.jl"))

#=
Derived targets of several replayed averages (`DerivedTarget`, built by the recipes of
examples/common/properties.jl): the enthalpy of vaporisation, and the thermal expansion
coefficient and heat capacity as temperature derivatives along a ladder. Their values and
replay gradients against finite differences of the reweighted values on the tiny waters of
refine_problem.jl, and the replay summary's enthalpies.
=#

# The derived targets on the tiny three-temperature ladder (290, 300, 310 K), with the
#   per-state mean densities and enthalpies they are made of as targets of their own.
const TO_CAL = 1 / 4.184e-3                        # cal/mol per kJ/mol
const KINETIC = 5.96                               # any offset, cal/mol/K
derived_averages(ensemble, observable) =
    [EnsembleAverage(ensemble, observable; state="T$(T)") for T in TEMPERATURES]
function derived_problem()
    liquid = water_ensemble()
    enthalpy = ReducedPotential(per=3)
    targets = AbstractTarget[
        AverageTarget(liquid, enthalpy; states=:all, reference=fill(-30.0, 3) .* u"kJ/mol",
                      scale=5.0u"kJ/mol", family=:energy,
                      labels=["energy_T$(T)" for T in TEMPERATURES]),
        AverageTarget(liquid, DensityLogger(1); states=:all,
                      reference=fill(1000.0, 3) .* u"kg/m^3", scale=2.0u"kg/m^3",
                      family=:density, labels=["density_T$(T)" for T in TEMPERATURES]),
        vaporization_enthalpy_target(EnsembleAverage(liquid, enthalpy; state="T300"),
            FT(300)u"K"; reference=40.0, scale=5.0, family=:hvap, label="hvap_T300"),
        temperature_derivative_target(derived_averages(liquid, DensityLogger(1)),
            collect(TEMPERATURES); at=300, value=(_, ρ) -> ρ, gradient=(_, _, g) -> g,
            form=:log, factor=-1e4, reference=2.5, scale=1.0, family=:thermal_expansion,
            label="thermal_expansion_T300"),
        temperature_derivative_target(derived_averages(liquid, enthalpy),
            collect(TEMPERATURES); at=300, value=(_, h) -> h, gradient=(_, _, g) -> g,
            factor=TO_CAL, offset=KINETIC, reference=20.0, scale=1.0, family=:heat_capacity,
            label="heat_capacity_T300")]
    return RefinementProblem(; ensembles=(; liquid), targets,
                             parameters=FitParameters(; bounds=SELECTION),
                             split=SplitValidation(targets; tolerance_scale=1e6))
end

@testset "replay gradients of the derived targets against finite differences" begin
    problem = derived_problem()
    set = problem.target_set
    references = replay_references(problem)
    frames = (liquid=scaled_frames(first(references).liquid, 20, Xoshiro(68)),)
    (; states, contexts, base, reweighted, shifted) = density_replay_fixture(
        problem, frames; references, recompute_observables=true)
    targets = optimisation_targets(set, states, base)
    label_index(label) = findfirst(e -> e.label == label, set.entries)
    value(label) = targets.values[label_index(label)]
    energies = [value("energy_T$(T)") for T in TEMPERATURES]
    densities = [value("density_T$(T)") for T in TEMPERATURES]
    @test !allequal(energies) && !allequal(densities)
    # The values are the recipes applied to the reweighted per-state averages.
    RT = ustrip(u"kJ/mol", Unitful.R * FT(300)u"K")
    @test value("hvap_T300") ≈ RT - energies[2] rtol=1e-10
    w = derivative_weights(collect(TEMPERATURES), 300)
    @test value("thermal_expansion_T300") ≈ -1e4 * sum(w .* log.(densities)) rtol=1e-8
    @test value("heat_capacity_T300") ≈ TO_CAL * sum(w .* energies) + KINETIC rtol=1e-8
    # The gradients: central differences of the reweighted values, parameter by parameter.
    names = problem.active_names
    derived = label_index.(["hvap_T300", "thermal_expansion_T300", "heat_capacity_T300"])
    gradients = targets.gradients[derived, :]
    @test all(isfinite, gradients) && all(row -> maximum(abs, row) > 0, eachrow(gradients))
    for (i, name) in pairs(names)
        h = 1e-6 * max(abs(contexts.liquid.params[name]), 1)
        derived_values(delta) =
            target_set_values(set, states, reweighted(shifted(name, delta)))[derived]
        @test gradients[:, i] ≈ (derived_values(h) .- derived_values(-h)) ./ 2h rtol=1e-5 atol=1e-8
    end
end

# Without a precomputed matrix, the replay summary serves the enthalpies (`ReducedPotential`)
#   from its MBAR reference's energies: they equal their own evaluation on the frames.
@testset "the replay summary's enthalpies come from its MBAR energies" begin
    problem = derived_problem()
    set = problem.target_set
    states, contexts = replay_references(problem)
    state, context = states.liquid, contexts.liquid
    jittered = scaled_frames(state, 4, Xoshiro(70))
    # The archive check needs the frames' recorded reduced potentials: the replayed ones
    u = mbar_physical_reduced_potentials(context, jittered, context.params; check_archive=false)
    frames = [ReplayFrame(f.step, f.replica_index, f.coordinates, f.boundary, f.active_state,
                          f.active_window, f.state_indices, u[i, f.state_indices], f.log_den,
                          f.weights) for (i, f) in pairs(jittered)]
    names = leg_logger_names(set, :liquid)
    logged = NamedTuple{names}(map(_ -> fill(1000.0u"kg/m^3", length(frames)), names))
    observables = leg_observables(set, :liquid)
    summary = summarize_tss_replay_frames(
        state, frames; observable_values=request_values(set, :liquid, logged),
        observable_sources=observables.sources, compute_gradients=false,
        required_target_states=required_replay_target_states(set, state, :liquid),
        active_indices=context.active_indices, params=context.params, context,
        log_replay_phases=false)
    enthalpies = [name for name in keys(observables.sources)
                  if getproperty(observables.sources, name).observable isa ReducedPotential]
    @test length(enthalpies) == 3
    cache = tss_replay_cache(state, frames, Float64)
    for name in enthalpies
        request = getproperty(observables.sources, name)
        own = observable_frame_values(context, cache, context.params, request.observable,
                                      evaluation_state(request.observable, context,
                                                       request.state))
        @test getproperty(summary.observable_values, name) ≈ own rtol=1e-12
    end
end
