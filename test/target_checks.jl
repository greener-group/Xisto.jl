# Targets on observables (state selection, units, entries, values and gradients
#   through the target interface, cross-ensemble derived targets, θ-only custom targets,
#   split checks) and the loss interface (MSE, Huber, user losses).
#   Replay averages are synthetic: the replay itself is covered by the observable and
#   evaluation tests.
using LinearAlgebra
using Random
using Test

using Molly
using Unitful
using Xisto
using Xisto: AbstractTarget, free_energy_gradient
using Xisto: ConditionalKLMetric, FreeEnergyDifference, OptimisationTargets,
    OptimiserSettings, ReplayFreeEnergies, ReplayObservableAverages,
    TSSReplayObservableGradients, TargetEntry, TargetEvaluation, TargetSet, active_names,
    average, average_gradient, effective_target_weights, entry_frame_series,
    family_objectives, gauss_newton_matrix, leg_observables, molly_gradient_context,
    monitoring_family_losses, objective, optimisation_targets, optimiser_direction,
    parameters, request_name, required_replay_target_states, split_check_value,
    target_set_values, target_values, training_values_loss
import Xisto: loss_curvature, loss_gradient, loss_value

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FT = Float32
const WATER_FF = MolecularForceField(
    joinpath(DATA_DIR, "force_fields", "tip3p.xml"); units=true, float_type=FT)

water_state(T; name="T$(Int(T))") = ThermoState(
    System(joinpath(DATA_DIR, "water_3mol_cubic.pdb"), WATER_FF; float_type=FT,
           dist_cutoff=FT(0.8)u"nm", dist_buffer=FT(0.1)u"nm",
           nonbonded_method=SetupCoulombReactionField()),
    Langevin(dt=FT(2)u"fs", temperature=FT(T)u"K", friction=FT(1)u"ps^-1");
    pressure=FT(1)u"bar", name)

stage(; frames=false) = TSSStage(duration=FT(1)u"ps",
                                 frame_interval=frames ? FT(0.1)u"ps" : nothing)
ensemble(states) = TSSEnsemble(states; n_md_steps=10, adaptive=stage(),
                               production=stage(frames=true),
                               history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8))

const LIQUID = ensemble([water_state(T) for T in (290, 300, 310)])
const GAS = ensemble([water_state(T; name="gas$(Int(T))") for T in (290, 310)])
const CTX = molly_gradient_context(Xisto.template_states(LIQUID))
const NAMES = ["a", "b"]

energy(sys, neighbors, step_n, buffers; n_threads, kwargs...) =
    potential_energy(sys, neighbors, step_n; n_threads)
function dipole(sys, args...; kwargs...)
    d = sum(sys.coords .* Molly.charges(sys))
    return Vector{Float64}(unit(first(d)) == NoUnits ? d : ustrip.(u"nm", d))
end

"""
Synthetic replay summaries of `set`: per leg, request name => (averages by state, gradient
rows by state: states × parameters).
"""
function fake_summaries(set, data)
    return NamedTuple{keys(data)}(map(keys(data)) do leg
        requests = getproperty(data, leg)
        names = Tuple(keys(requests))
        averages = map(names) do name
            values = first(getproperty(requests, name))
            ReplayObservableAverages(name, collect(eachindex(values)), [values], values)
        end
        gradients = map(names) do name
            rows = last(getproperty(requests, name))
            TSSReplayObservableGradients(name, collect(axes(rows, 1)), [rows], rows,
                                         collect(axes(rows, 2)), NAMES)
        end
        (; observable_averages=NamedTuple{names}(averages),
           observable_gradients=NamedTuple{names}(gradients), params=CTX.params)
    end)
end

@testset "state selection, units and entries" begin
    density = AverageTarget(LIQUID, DensityLogger(1); states=[1, "T300", FT(310)u"K"],
                            reference=[1.0, 0.99, 0.98]u"kg/L", scale=0.01u"kg/L",
                            family=:density)
    @test [a.state for a in density.averages] == [1, 2, 3]
    @test density.unit == u"kg/L" && density.references == [1.0, 0.99, 0.98]
    @test density.scales == fill(0.01, 3)
    @test length(AverageTarget(LIQUID, DensityLogger(1); states=:all, reference=1.0u"kg/L",
                               scale=0.01u"kg/L", family=:density).averages) == 3
    # A unitless reference is in the observable's unit; a scale in another unit is converted.
    plain = AverageTarget(LIQUID, DensityLogger(1); states=1, reference=997.0,
                          scale=0.005u"kg/L", family=:density)
    @test plain.unit == u"kg * m^-3" && plain.scales ≈ [5.0]
    @test_throws ArgumentError AverageTarget(LIQUID, DensityLogger(1); states="T999",
        reference=1.0u"kg/L", scale=0.01u"kg/L", family=:density)
    @test_throws ArgumentError AverageTarget(LIQUID, DensityLogger(1); states=1,
        reference=1.0u"kJ/mol", scale=0.01u"kJ/mol", family=:density)
    @test_throws ArgumentError AverageTarget(LIQUID, DensityLogger(1); states=1,
        reference=1.0u"kg/L", scale=0.0u"kg/L", family=:density)
    @test_throws ArgumentError AverageTarget(LIQUID, DensityLogger(1); states=[1, 2],
        reference=1.0u"kg/L", scale=0.01u"kg/L", family=:density, labels=["one"])
    @test_throws ArgumentError AverageTarget(LIQUID, TimeCorrelationLogger(
        energy, energy, Float64, Float64, 1, 10); states=1, reference=1.0, scale=1.0,
        family=:x)

    # A vector observable gives one entry per state and component, state-major.
    dipoles = AverageTarget(LIQUID, dipole; states=[1, 3], reference=zeros(6), scale=1.0,
                            family=:dipole)
    set = TargetSet([density, dipoles]; ensembles=(liquid=LIQUID,))
    @test [e.component for e in set.entries] == [1, 2, 3, 1, 2, 3, 4, 5, 6]
    @test [e.target for e in set.entries] == [1, 1, 1, 2, 2, 2, 2, 2, 2]
    @test all(e -> e.ensemble == :liquid, set.entries)
    @test set.entry_states == ["T290", "T300", "T310", fill("T290", 3)..., fill("T310", 3)...]
    @test_throws ArgumentError TargetSet([density]; ensembles=(gas=GAS,))
    @test_throws ArgumentError TargetSet([density, density]; ensembles=(liquid=LIQUID,))
    @test_throws ArgumentError TargetSet([density]; ensembles=(liquid=LIQUID,),
                                         family_weights=(density=0.0,))
end

@testset "requests and frame-paired loggers per ensemble" begin
    H = ReducedPotential(state=1, per=3)
    targets = [
        AverageTarget(LIQUID, DensityLogger(1); states=:all, reference=1.0u"kg/L",
                      scale=0.01u"kg/L", family=:density),
        AverageTarget(LIQUID, energy; states=[1, 2], reference=0.0, scale=1.0,
                      family=:energy),
        DerivedTarget((h, h0) -> h - h0, EnsembleAverage(LIQUID, H; state=2),
                      EnsembleAverage(LIQUID, H; state=1); reference=0.0, scale=1.0,
                      family=:enthalpy, labels=["dh"])]
    mx = DerivedTarget(m -> m[1], EnsembleAverage(LIQUID, dipole; state=3); reference=0.0,
                       scale=1.0, family=:x, labels=["mx"])
    split = SplitValidation([SplitCheck(mx; tolerance=1.0)])
    set = TargetSet(targets; ensembles=(liquid=LIQUID, gas=GAS), split)
    observables = leg_observables(set, :liquid)
    # One logged series for density at every state, one per state for the energy, one
    #   reduced-potential series for the fixed state, and the split check's dipole.
    @test keys(observables.sources) == (:observable_1, :observable_2_1, :observable_2_2,
                                        :observable_3, :observable_4_3)
    @test keys(observables.loggers) == (:observable_1, :observable_2, :observable_4)
    @test observables.gradient_names ==
          (:observable_1, :observable_2_1, :observable_2_2, :observable_3)
    logger = observables.loggers.observable_1(25)
    @test logger isa GeneralObservableLogger && logger.n_steps == 25
    @test isempty(leg_observables(set, :gas).sources)
    @test required_replay_target_states(set, nothing, :liquid) == [1, 2, 3]
    @test request_name(set, :liquid, EnsembleAverage(LIQUID, DensityLogger(1); state=2)) ==
          :observable_1
end

@testset "values and gradients through the target interface" begin
    density = AverageTarget(LIQUID, DensityLogger(1); states=[1, 3],
                            reference=[1.0, 0.98]u"kg/L", scale=0.01u"kg/L", family=:density)
    rdf_like = AverageTarget(LIQUID, dipole; states=2, reference=zeros(3), scale=1.0,
                             weight=[0.5, 0.25, 0.25], family=:dipole)
    # A heat of vaporisation from a gas and a liquid ensemble: ⟨U_gas⟩ − ⟨U_liq⟩/3 + RT.
    RT = ustrip(u"kJ/mol", Unitful.R * 310u"K")
    hvap(ug, ul) = ug - ul / 3 + RT
    inputs = (EnsembleAverage(GAS, energy; state="gas310"),
              EnsembleAverage(LIQUID, energy; state=3))
    by_enzyme = DerivedTarget(hvap, inputs...; reference=44.0u"kJ/mol",
                              scale=0.5u"kJ/mol", family=:hvap, labels=["hvap_enzyme"])
    by_hand = DerivedTarget(hvap, inputs...; gradient=(_, g) -> g[1] .- g[2] ./ 3,
                            reference=44.0u"kJ/mol", scale=0.5u"kJ/mol", family=:hvap,
                            labels=["hvap_hand"])
    # A nonlinear function of a vector average, with Enzyme's chain rule.
    squared = DerivedTarget(m -> sum(abs2, m), EnsembleAverage(LIQUID, dipole; state=2);
                            reference=0.0, scale=1.0, family=:dipole2, labels=["m2"])
    set = TargetSet([density, rdf_like, by_enzyme, by_hand, squared];
                    ensembles=(liquid=LIQUID, gas=GAS), family_weights=(hvap=2.0,))
    @test set.entries[end - 2].ensemble === nothing
    @test set.references[1:2] == [1.0, 0.98]

    rho = [997.0, 996.0, 990.0]u"kg * m^-3"
    drho = [1.0 2.0; 3.0 4.0; 5.0 6.0]u"kg * m^-3"
    m = [[0.1, 0.2, 0.3], [0.4, -0.5, 0.6], [0.0, 0.0, 0.0]]
    dm = reshape([[1.0, 0.0, 2.0], [0.5, 1.5, 0.0], [0.0, 1.0, 0.0],
                  [2.0, 0.0, 1.0], zeros(3), zeros(3)], 3, 2)
    u_liq, du_liq = [-30.0, -29.0, -28.0], [1.0 2.0; 1.5 2.5; 2.0 3.0]
    u_gas, du_gas = [1.0, 2.0], [0.1 0.2; 0.3 0.4]
    liquid = leg_observables(set, :liquid).sources
    gas = leg_observables(set, :gas).sources
    @test length(liquid) == 3 && length(gas) == 1
    data = (liquid=NamedTuple{keys(liquid)}(map(keys(liquid)) do name
                request = getproperty(liquid, name)
                f = Xisto.observable_function(request.observable)
                f === Xisto.observable(DensityLogger(1)) ? (rho, drho) :
                f === dipole ? (m, dm) : (u_liq, du_liq)
            end),
            gas=NamedTuple{keys(gas)}(((u_gas, du_gas),)))
    states = (liquid=nothing, gas=nothing)
    summaries = fake_summaries(set, data)
    values = target_set_values(set, states, summaries)
    hvap_value = u_gas[2] - u_liq[3] / 3 + RT
    @test values ≈ [0.997, 0.990, m[2]..., hvap_value, hvap_value, sum(abs2, m[2])]
    @test values[1] === ustrip(u"kg/L", rho[1])

    targets = optimisation_targets(set, states, summaries; parameter_names=NAMES)
    G = targets.gradients
    @test G[1, :] ≈ ustrip.(u"kg/L", drho[1, :]) && G[2, :] ≈ ustrip.(u"kg/L", drho[3, :])
    @test G[3:5, :] ≈ reduce(hcat, dm[2, :])
    hvap_gradient = du_gas[2, :] .- du_liq[3, :] ./ 3
    @test G[6, :] ≈ hvap_gradient rtol=1e-12
    @test G[7, :] == hvap_gradient
    @test G[8, :] ≈ [2dot(m[2], dm[2, p]) for p in 1:2] rtol=1e-12
    @test targets.family_weights[6] == 2.0 && targets.labels[6] == "hvap_enzyme"
    @test targets.loss isa MSELoss && targets.entries == set.entries

    ev = TargetEvaluation(set, states, summaries; parameter_names=NAMES)
    @test average(ev, inputs[2]) == u_liq[3]
    @test average(ev, EnsembleAverage(LIQUID, DensityLogger(1); state=1)) == 997.0
    @test average_gradient(ev, EnsembleAverage(LIQUID, dipole; state=2)) ==
          reduce(hcat, dm[2, :])
    @test active_names(ev) == NAMES
    @test all(parameters(ev)[name] == value for (name, value) in CTX.params)

    # Split checks: one per entry at `tolerance_scale × scale`, values in the tolerance's unit.
    checks = SplitValidation([density]; tolerance_scale=2.0)
    @test [c.tolerance for c in checks.checks] == [0.02, 0.02]
    density_check = SplitCheck(EnsembleAverage(LIQUID, DensityLogger(1); state=3);
                               tolerance=0.01u"kg/L")
    @test split_check_value(density_check, ev) == ustrip(u"kg/L", rho[3])
    @test split_check_value(checks.checks[2], ev) == values[2]
    @test_throws ArgumentError SplitCheck(EnsembleAverage(LIQUID, dipole; state=1);
                                          tolerance=1.0)
end

"""A θ-only target (e.g. matching QM energies): a linear function of two parameters."""
struct ParameterTarget <: AbstractTarget end
Xisto.target_entries(::ParameterTarget) =
    [(label="theta_sum", family=:prior, reference=1.0u"kJ/mol", scale=0.1u"kJ/mol",
      weight=1.0)]
Xisto.target_values(::ParameterTarget, ev) = (θ = parameters(ev);
    [θ[active_names(ev)[1]] + 2θ[active_names(ev)[2]]])
Xisto.target_gradients(::ParameterTarget, ev) = [1.0 2.0]

@testset "a θ-only custom target" begin
    set = TargetSet([ParameterTarget()]; ensembles=(liquid=LIQUID,))
    @test set.entries[1].unit == u"kJ/mol" && set.scales == [0.1]
    @test isempty(leg_observables(set, :liquid).sources)
    names = Xisto.parameter_names(CTX)[1:2]
    summaries = (liquid=(; params=CTX.params),)
    targets = optimisation_targets(set, (liquid=nothing,), summaries; parameter_names=names)
    @test targets.values == [CTX.params[names[1]] + 2CTX.params[names[2]]]
    @test targets.gradients == [1.0 2.0]
    split = SplitValidation([ParameterTarget()])
    @test only(split.checks).tolerance == 0.1
    ev = TargetEvaluation(set, (liquid=nothing,), summaries; parameter_names=names)
    @test split_check_value(only(split.checks), ev) == only(targets.values)
end

@testset "equilibration series of averages and derived targets" begin
    density = AverageTarget(LIQUID, DensityLogger(1); states=1, reference=1.0u"kg/L",
                            scale=0.01u"kg/L", family=:density)
    H = ReducedPotential(per=3)
    derived = DerivedTarget((h, h0) -> h - h0 + 1.0, EnsembleAverage(LIQUID, energy; state=2),
                            EnsembleAverage(LIQUID, energy; state=1); reference=0.0,
                            scale=1.0, family=:dh, labels=["dh"])
    set = TargetSet([density, derived]; ensembles=(liquid=LIQUID,))
    sources = leg_observables(set, :liquid).sources
    x = [1000.0, 990.0]u"kg * m^-3"
    e1, e2 = [-1.0, -2.0], [-3.0, -5.0]
    values = NamedTuple{keys(sources)}(map(keys(sources)) do name
        name == :observable_1 ? x : name == :observable_2_2 ? e1 : e2
    end)
    archives = (liquid=(; observable_values=values),)
    policy = EquilibrationPolicy()
    @test entry_frame_series(set, 1, :liquid, archives, policy) == [1.0, 0.99]
    # The first input per frame, the others at their archive mean.
    @test entry_frame_series(set, 2, :liquid, archives, policy) == e1 .- sum(e2) / 2 .+ 1.0
    @test entry_frame_series(set, 2, :liquid, archives,
                             EquilibrationPolicy(observable_frame_values=Dict(:dh => abs))) ==
          abs.(e1)
    @test isnothing(entry_frame_series(set, 1, :gas, (gas=(; observable_values=(;)),), policy))
end

# --- free-energy targets --------------------------------------------------------

# Two λ-like ladders at one temperature each (the states share a system).
const LADDER_300 = ensemble([water_state(300; name="a$(k)") for k in 1:4])
const LADDER_310 = ensemble([water_state(310; name="b$(k)") for k in 1:3])

"""A θ-independent leg source of Molly's interface."""
struct ConstantSource end
Molly.free_energy_difference(::ConstantSource, i, j) = 1.5u"kJ/mol"

kT_of(T) = ustrip(u"kJ/mol", Unitful.R * T * u"K")

"""Synthetic replay summaries: f by target state (kT) and gradient rows by target state."""
fe_summary(target_states, f, G, names) =
    (; replay_free_energies=(; target_states, free_energies=f),
       free_energy_gradients=(; gradients=G, param_names=names), params=CTX.params)

@testset "FreeEnergyTarget: value and gradient of a cycle" begin
    # Legs between intermediate states, by index and by name, two legs on one ensemble,
    #   a constant leg and a correction; the legs have different parameters.
    cycle = ThermodynamicCycle(
        ThermodynamicCycleLeg(LADDER_300, 2 => 4; name=:a),
        ThermodynamicCycleLeg(LADDER_310, "b1" => "b3"; coefficient=-1, name=:b),
        ThermodynamicCycleLeg(LADDER_300, 1 => 2; coefficient=0.5),
        ThermodynamicCycleLeg(ConstantSource(), 1 => 2; coefficient=2);
        correction=0.25u"kJ/mol")
    target = FreeEnergyTarget(cycle; reference=-5.0u"kcal/mol", scale=0.5u"kcal/mol",
                              family=:hydration, label="dG")
    @test target.requirements == [FreeEnergyDifference(LADDER_300, 2 => 4),
                                  FreeEnergyDifference(LADDER_310, 1 => 3),
                                  FreeEnergyDifference(LADDER_300, 1 => 2)]
    set = TargetSet([target]; ensembles=(a=LADDER_300, b=LADDER_310))
    @test set.entries[1].unit == u"kcal/mol" && set.scales == [0.5]
    @test isnothing(set.entries[1].ensemble)
    @test required_replay_target_states(set, nothing, :a) == [1, 2, 4]
    @test required_replay_target_states(set, nothing, :b) == [1, 3]

    names = ["x", "y", "z"]
    fa, Ga = [0.0, 1.0, 2.5, 4.0], [0.0 0.0; 1.0 2.0; 3.0 -1.0; 5.0 4.0]  # x, y
    fb, Gb = [0.0, -2.0], [0.0 0.0; 7.0 -3.0]                             # y, z
    summaries = (a=fe_summary([1, 2, 3, 4], fa, Ga, ["x", "y"]),
                 b=fe_summary([1, 3], fb, Gb, ["y", "z"]))
    ev = TargetEvaluation(set, (a=nothing, b=nothing), summaries; parameter_names=names)
    kJ_per_kcal = ustrip(u"kJ/mol", 1.0u"kcal/mol")
    expected = ((fa[4] - fa[2]) * kT_of(300) - (fb[2] - fb[1]) * kT_of(310) +
                0.5 * (fa[2] - fa[1]) * kT_of(300) + 2 * 1.5 + 0.25) / kJ_per_kcal
    @test only(target_set_values(set, (a=nothing, b=nothing), summaries)) ≈ expected rtol=1e-12
    gradient = ([Ga[4, 1] - Ga[2, 1], Ga[4, 2] - Ga[2, 2], 0.0] .* kT_of(300) .-
                [0.0, Gb[2, 1], Gb[2, 2]] .* kT_of(310) .+
                0.5 .* [Ga[2, 1], Ga[2, 2], 0.0] .* kT_of(300)) ./ kJ_per_kcal
    targets = optimisation_targets(set, (a=nothing, b=nothing), summaries;
                                   parameter_names=names)
    @test vec(targets.gradients) ≈ gradient rtol=1e-12
    @test targets.gradients[3] ≈ -Gb[2, 2] * kT_of(310) / kJ_per_kcal rtol=1e-12

    # The accessors of the target interface, in energy units.
    @test Molly.free_energy_difference(ev, LADDER_310, "b1", "b3") ≈
          (fb[2] - fb[1]) * kT_of(310) * u"kJ/mol" rtol=1e-12
    @test ustrip.(u"kJ/mol", free_energy_gradient(ev, LADDER_310, 1, 3)) ≈
          [0.0, Gb[2, 1], Gb[2, 2]] .* kT_of(310) rtol=1e-12
    @test_throws ArgumentError Molly.free_energy_difference(ev, LADDER_310, 1, 2)

    # A unitless reference is in the cycle's unit (the first leg's, kJ/mol here).
    plain = FreeEnergyTarget(cycle; reference=-20.0, scale=1.0, family=:hydration,
                             label="dG")
    @test plain.unit == u"kJ * mol^-1"
    @test only(target_values(plain, ev)) ≈ expected * kJ_per_kcal rtol=1e-12

    # Errors at construction: a leg across temperatures, an ambiguous name, a wrong unit,
    #   an ensemble outside the problem.
    @test_throws ArgumentError FreeEnergyTarget(
        ThermodynamicCycle(ThermodynamicCycleLeg(LIQUID, 1 => 2));
        reference=0.0, scale=1.0, family=:f, label="l")
    @test_throws ArgumentError FreeEnergyTarget(
        ThermodynamicCycle(ThermodynamicCycleLeg(ensemble(
            [water_state(300; name="same") for _ in 1:2]), "same" => 1));
        reference=0.0, scale=1.0, family=:f, label="l")
    @test_throws ArgumentError FreeEnergyTarget(cycle; reference=1.0u"K", scale=1.0u"K",
                                                family=:f, label="l")
    @test_throws ArgumentError TargetSet([target]; ensembles=(a=LADDER_300,))
end

@testset "replay free-energy uncertainty" begin
    # Frames from N(0, 1), states u_k = (x − μ_k)²/2: ΔF = 0 and the self-normalised
    #   importance-sampling error of f_2 − f_1 is known only through the spread.
    rng = Xoshiro(27)
    μ, n_frames = [0.0, 0.6], 400
    differences, sigmas = Float64[], Float64[]
    for _ in 1:300
        x = randn(rng, n_frames)
        logw = [μk * xn - μk^2 / 2 for xn in x, μk in μ]
        f = [-log(sum(exp, logw[:, k])) for k in 1:2]
        w = exp.(logw .+ f')
        weights = Xisto.MBARReplayWeights(0, [1, 2], collect(1:n_frames), logw, w, f,
                                             zeros(2), zeros(1, 2), nothing)
        summary = (; replay_free_energies=(; target_states=[1, 2], free_energies=f),
                     weights)
        src = ReplayFreeEnergies(summary, String[], [2.0, 2.0])
        push!(differences, Molly.free_energy_difference(src, 1, 2))
        push!(sigmas, Molly.free_energy_difference_uncertainty(src, 1, 2))
    end
    spread = sqrt(sum(abs2, differences .- sum(differences) / length(differences)) /
                  (length(differences) - 1))
    @test sum(sigmas) / length(sigmas) ≈ spread rtol=0.15
    @test_throws ArgumentError Molly.free_energy_difference_uncertainty(
        ReplayFreeEnergies((; weights=nothing), String[], [1.0, 1.0]), 1, 2)
end

# --- losses -------------------------------------------------------------------------------

"""A user loss: a scaled MSE."""
struct ScaledMSE <: Xisto.AbstractLoss
    c::Float64
end
loss_value(l::ScaledMSE, r, w) = l.c * sum(w .* r .^ 2)
loss_gradient(l::ScaledMSE, r, w) = 2l.c .* w .* r
loss_curvature(l::ScaledMSE, r, w) = 2l.c .* w

"""A user loss: the Cauchy loss with its IRLS curvature."""
struct CauchyLoss <: Xisto.AbstractLoss
    c::Float64
end
loss_value(l::CauchyLoss, r, w) = sum(w .* l.c^2 .* log1p.((r ./ l.c) .^ 2))
loss_gradient(l::CauchyLoss, r, w) = w .* 2r ./ (1 .+ (r ./ l.c) .^ 2)
loss_curvature(l::CauchyLoss, r, w) = w .* 2 ./ (1 .+ (r ./ l.c) .^ 2)

"""A loss with only the 4-argument methods, recording the entries it receives."""
struct EntryLoss <: Xisto.AbstractLoss
    seen::Vector{Vector{String}}
end
loss_value(l::EntryLoss, r, w, entries) =
    (push!(l.seen, [e.label for e in entries]); loss_value(MSELoss(), r, w))
loss_gradient(l::EntryLoss, r, w, entries) = loss_gradient(MSELoss(), r, w)
loss_curvature(l::EntryLoss, r, w, entries) = loss_curvature(MSELoss(), r, w)

function synthetic_targets(loss=MSELoss(); rng=Xoshiro(3), values=nothing)
    n, p = 6, 3
    return OptimisationTargets(
        something(values, randn(rng, n)), randn(rng, n, p), randn(rng, n),
        [0.5, 1.0, 2.0, 1.0, 0.5, 1.5]; weights=[1.0, 2.0, 1.0, 1.0, 3.0, 1.0],
        labels=["t$(i)" for i in 1:n], families=[:a, :a, :b, :b, :b, :c],
        family_weights=[1.0, 1.0, 2.0, 2.0, 2.0, 0.5], loss)
end

const FISHER = let rng = Xoshiro(11)
    A = randn(rng, 3, 3)
    ConditionalKLMetric(A * A' + I)
end

@testset "MSE objective, gradient and Gauss-Newton matrix" begin
    targets = synthetic_targets()
    w = effective_target_weights(targets)
    loss, grad = 0.0, zeros(3)
    for i in eachindex(targets.values)
        r = (targets.values[i] - targets.references[i]) / targets.tolerances[i]
        loss += w[i] * abs2(r)
        grad .+= (2 * w[i] * r / targets.tolerances[i]) .* targets.gradients[i, :]
    end
    eval = objective(targets)
    @test eval.loss ≈ loss rtol=1e-12
    @test eval.gradient ≈ grad rtol=1e-12
    J = targets.gradients ./ targets.tolerances
    @test Matrix(gauss_newton_matrix(targets)) ≈ J' * Diagonal(2 .* w) * J rtol=1e-12
    @test sum(c.loss for c in family_objectives(targets)) ≈ eval.loss rtol=1e-14
end

@testset "HuberLoss" begin
    r, w = [0.5, -3.0, 2.0], [0.2, 0.3, 0.5]
    huber = HuberLoss(delta=1.0)
    @test loss_value(huber, r, w) ≈ 0.2 * 0.25 + 0.3 * 5 + 0.5 * 3
    @test loss_gradient(huber, r, w) ≈ [0.2, -0.6, 1.0]
    @test loss_curvature(huber, r, w) ≈ [0.4, 0.2, 0.5]
    @test loss_value(HuberLoss(delta=5.0), r, w) == loss_value(MSELoss(), r, w)
    @test loss_value(huber, r, w, TargetEntry[]) == loss_value(huber, r, w)
    @test_throws ArgumentError HuberLoss(delta=0.0)
    # On a target set: hand-computed recorded and family losses.
    t(label, family, reference) = AverageTarget(LIQUID, DensityLogger(1); states=1,
        reference=reference * u"kg/L", scale=0.01u"kg/L", family, labels=[label])
    set = TargetSet([t("x", :a, 1.0), t("y", :a, 1.0), t("z", :b, 1.0)];
                    ensembles=(liquid=LIQUID,), loss=huber, family_weights=(b=3.0,))
    values = [1.005, 0.97, 1.02]   # residuals 0.5, -3 and 2
    expected_a = (0.25 + 5) / 2
    expected_b = 3.0
    @test training_values_loss(set, values) ≈ expected_a / 4 + 3 * expected_b / 4
    family = monitoring_family_losses(set, values)
    @test family[:a] ≈ expected_a / 4 && family[:b] ≈ 3 * expected_b / 4
end

@testset "user losses reach the proposed step" begin
    settings = OptimiserSettings(kl_target=0.05)
    mse = optimiser_direction(synthetic_targets(), zeros(3), FISHER, settings)
    scaled = optimiser_direction(synthetic_targets(ScaledMSE(2.0)), zeros(3), FISHER, settings)
    @test scaled.evaluation.loss ≈ 2mse.evaluation.loss rtol=1e-12
    @test scaled.delta ≈ mse.delta rtol=1e-12

    # Cauchy: value, gradient and Gauss-Newton curvature are the loss's.
    cauchy_targets = synthetic_targets(CauchyLoss(0.7))
    w = effective_target_weights(cauchy_targets)
    r = (cauchy_targets.values .- cauchy_targets.references) ./ cauchy_targets.tolerances
    d, C = loss_gradient(CauchyLoss(0.7), r, w), loss_curvature(CauchyLoss(0.7), r, w)
    J = cauchy_targets.gradients ./ cauchy_targets.tolerances
    cauchy = optimiser_direction(cauchy_targets, zeros(3), FISHER, settings)
    @test cauchy.evaluation.loss ≈ loss_value(CauchyLoss(0.7), r, w) rtol=1e-14
    @test cauchy.evaluation.gradient ≈ J' * d rtol=1e-12
    @test Matrix(gauss_newton_matrix(cauchy_targets)) ≈ J' * Diagonal(C) * J rtol=1e-12
    # An MSE problem with the same gradient and curvature (weights C/2, residuals d/C, one
    #   family) takes the same step: the step sees the loss only through them.
    equivalent = OptimisationTargets(
        cauchy_targets.references .+ cauchy_targets.tolerances .* (d ./ C),
        cauchy_targets.gradients, cauchy_targets.references, cauchy_targets.tolerances;
        weights=C ./ 2)
    @test optimiser_direction(equivalent, zeros(3), FISHER, settings).delta ≈ cauchy.delta rtol=1e-8

    # The 4-argument form receives the entries of the residuals it is called with.
    seen = Vector{String}[]
    objective(synthetic_targets(EntryLoss(seen)))
    @test only(seen) == ["t$(i)" for i in 1:6]
    family_objectives(synthetic_targets(EntryLoss(seen)))
    @test seen[2:end] == [["t1", "t2"], ["t3", "t4", "t5"], ["t6"]]
end
