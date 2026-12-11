using Random
using Test
using TOML

using Xisto
using Xisto: AbstractTarget
using Xisto: MBARReplayESSPolicy, TSSValiditySettings, checkpoints_dir, fitted_legs,
    named_ess_baselines, named_mbar_weight_kl, named_support_diagnostics,
    optimisation_targets, select_legs, target_set_values, template_states

include("refine_problem.jl")
include("replay_fd_helpers.jl")
include(joinpath(@__DIR__, "..", "examples", "common", "properties.jl"))

#=
A target across two ensembles: the secant compressibility κ_s = ln(⟨ρ⟩_high/⟨ρ⟩_low)/ΔP
(the recipe of examples/common/properties.jl) on the tiny waters of refine_problem.jl, a
single-state ensemble at 1000 bar next to the three-temperature ensemble at 1 bar. Its
value, its replay gradient against finite differences of the reweighted value, the extra
ensemble's part in the chain's KL and ESS checks, and a `refine!` run that samples it and
resumes.
=#

const HIGH_PRESSURE = FT(1000)u"bar"
const LOW_PRESSURE = FT(1)u"bar"

# One NPT state at 300 K and HIGH_PRESSURE (no barostat: the tiny box is a gas), through the
#   example's single-state stages: adaptive, production.
high_pressure_ensemble() = TSSEnsemble(
    [ThermoState(water_state(300).system,
                 Langevin(dt=FT(2)u"fs", temperature=FT(300)u"K", friction=FT(1)u"ps^-1");
                 pressure=HIGH_PRESSURE, name="T300_P1000")]; n_md_steps=10,
    adaptive=TSSStage(duration=FT(1)u"ps"),
    production=TSSStage(duration=FT(2)u"ps", frame_interval=FT(20)u"fs", max_extensions=1,
                        extension=FT(0.4)u"ps"),
    equilibrate! = MinimizeAndSimulate(n_steps=200), gamma=[1.0],
    history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
    adaptive_gamma=nothing)

secant_target(liquid, high_pressure; reference=0.0) = secant_compressibility_target(
    EnsembleAverage(high_pressure, DensityLogger(1); state=1),
    EnsembleAverage(liquid, DensityLogger(1); state="T300");
    pressure_difference=HIGH_PRESSURE - LOW_PRESSURE, reference, scale=0.02,
    family=:secant_compressibility, label="secant_compressibility_300K")

"""The tiny problem with the secant compressibility (and, with `energy`, its energy target)."""
function secant_problem(; energy=true)
    liquid, high_pressure = water_ensemble(), high_pressure_ensemble()
    targets = AbstractTarget[secant_target(liquid, high_pressure)]
    energy && pushfirst!(targets, AverageTarget(liquid, ReducedPotential(per=3); states=:all,
        reference=fill(-30.0, 3) .* u"kJ/mol", scale=5.0u"kJ/mol", family=:energy,
        labels=["energy_T$(T)" for T in TEMPERATURES]))
    return RefinementProblem(; ensembles=(; liquid, high_pressure), targets,
                             parameters=FitParameters(; bounds=SELECTION),
                             split=SplitValidation(targets; tolerance_scale=1e6))
end

@testset "replay gradient against finite differences of the reweighted value" begin
    problem = secant_problem(energy=false)
    set = problem.target_set
    @test only(set.entries).ensemble === nothing     # one target, two ensembles
    references = replay_references(problem)
    states = first(references)
    rng = Xoshiro(67)
    frames = (liquid=scaled_frames(states.liquid, 20, rng),
              high_pressure=scaled_frames(states.high_pressure, 40, rng))
    # The logged densities: the template's, over the frame's volume ratio.
    (; contexts, base, reweighted, shifted) = density_replay_fixture(problem, frames;
                                                                     references)
    legs = keys(problem.ensembles)

    # The value: the secant of the two legs' reweighted mean densities (at θ, every frame's
    #   weight is its MBAR weight in the target state).
    targets = optimisation_targets(set, states, base)
    density(summary, state) = let averages = only(values(summary.observable_averages))
        ustrip(averages.averages[findfirst(==(state), averages.target_states)])
    end
    ρ_low = density(base.liquid, findfirst(ts -> ts.name == "T300",
                                           template_states(problem.ensembles.liquid)))
    ρ_high = density(base.high_pressure, 1)
    @test ρ_low != ρ_high
    @test only(targets.values) ≈ log(ρ_high / ρ_low) / 0.0999 rtol=1e-6
    # The gradient: central differences of the reweighted value, parameter by parameter.
    names = problem.active_names
    gradient = vec(targets.gradients)
    @test all(isfinite, gradient) && maximum(abs, gradient) > 0
    for (i, name) in pairs(names)
        h = 1e-6 * max(abs(contexts.liquid.params[name]), 1)
        value(delta) = only(target_set_values(set, states, reweighted(shifted(name, delta))))
        @test gradient[i] ≈ (value(h) - value(-h)) / 2h rtol=1e-5 atol=1e-8
    end

    # The chain's KL and ESS checks see the high-pressure leg: a trial step's KL is the
    #   maximum over the states of both legs, and an ESS below the floor in that leg alone
    #   fails the trial's support.
    step = NamedTuple{legs}(map(legs) do leg
        params = copy(getproperty(contexts, leg).params)
        params[first(names)] *= 1.02
        params
    end)
    candidate = reweighted(step)
    kl = named_mbar_weight_kl(base, candidate; states)
    per_leg = NamedTuple{legs}(map(legs) do leg
        named_mbar_weight_kl(select_legs(base, (leg,)), select_legs(candidate, (leg,));
                             states=select_legs(states, (leg,))).maximum
    end)
    @test per_leg.high_pressure > 0
    @test kl.maximum == maximum(values(per_leg))
    @test kl.leg == (per_leg.high_pressure > per_leg.liquid ? :high_pressure : :liquid)
    baselines = named_ess_baselines(states, base)
    support(floor) = named_support_diagnostics(states, candidate, TSSValiditySettings(
        ess_policy=MBARReplayESSPolicy(min_target_ess=floor, min_candidate_ess=1e-6,
                                       min_target_retention=1e-6,
                                       min_candidate_retention=1e-6)); baselines)
    high_ess = support(1e-6).legs.high_pressure.min_target_ess
    @test 0 < high_ess <= length(frames.high_pressure)
    @test support(1e-6).support_passed
    failing = support(1.01 * high_ess)
    @test !failing.legs.high_pressure.accepted && !failing.support_passed
end

csv_table(path) = (lines = split.(readlines(path), ',');
                   [Dict(zip(first(lines), line)) for line in lines[2:end]])

@testset "refine!: the high-pressure leg is sampled, gated and resumed" begin
    root = mktempdir()
    continuous = joinpath(root, "continuous")
    result = refine!(secant_problem, ALGORITHM; run_dir=continuous, n_epochs=2,
                     n_validation_epochs=0, seed=20261104)
    @test [r.epoch for r in result.epochs] == [1, 2]
    @test all(r -> r.evaluation_accepted, result.epochs)
    @test fitted_legs(secant_problem().target_set) == (:liquid, :high_pressure)

    # Sampled every epoch: its stages, its production frames' ESS at each checkpoint, and
    #   its TSS state carried to the next epoch.
    validity = filter(row -> row["leg"] == "high_pressure",
                      csv_table(joinpath(continuous, "validity_diagnostics.csv")))
    phases(epoch) = Set(row["phase"] for row in validity if row["epoch"] == string(epoch))
    @test all(e -> phases(e) == Set(["adaptive_readiness", "production_checkpoint"]), 1:2)
    checkpoint_rows = filter(row -> row["phase"] == "production_checkpoint", validity)
    @test all(row -> row["ess_accepted"] == "true" &&
                     parse(Float64, row["min_target_ess"]) > 0, checkpoint_rows)
    for epoch in 1:2
        carry = TOML.parsefile(joinpath(checkpoints_dir(continuous),
                                        "epoch-$(lpad(epoch, 3, '0'))",
                                        "ensemble-high_pressure.toml"))
        @test carry["state_names"] == ["T300_P1000"] && carry["bias_kT"] == [0.0]
    end
    # Its frames are split into training and held-out blocks like the ladder's.
    splits = filter(row -> row["event"] == "replay_test_split",
                    csv_table(joinpath(continuous, "epoch_events.csv")))
    @test Set(row["leg"] for row in splits) == Set(["liquid", "high_pressure"])

    # Interrupted after one epoch and resumed, the run writes the uninterrupted one's
    #   checkpoints and history.
    resumed = interrupted_copy(continuous, joinpath(root, "resumed"), 1)
    second = refine!(secant_problem, ALGORITHM; run_dir=resumed, n_epochs=2,
                     n_validation_epochs=0, seed=20261104, resume=true)
    @test second.parameters == result.parameters
    resumed_files, continuous_files = checkpoint_files(resumed), checkpoint_files(continuous)
    @test keys(resumed_files) == keys(continuous_files)
    @test all(without_versions(resumed_files[k]) == without_versions(continuous_files[k])
              for k in keys(continuous_files))
    @test history_rows(resumed) == history_rows(continuous)
end
