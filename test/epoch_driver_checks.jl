using Logging
using Printf
using Random
using Test

using Xisto
using Xisto: OptimisationHistoryWriter, internal_settings, run_ensemble_epoch,
    tss_free_energy_seed, active_parameter_names, initial_jump_learning, optimisation_targets,
    split_summary, subset_gradient_summary, candidate_replay_summaries,
    target_change_standard_errors, leg_change_standard_errors, leg_change_variances,
    training_values_loss
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))

#=
The generic epoch driver on the water example's targets, on a tiny CPU system: the stage
orchestration (adaptive readiness, production and their extensions), its failures,
monitored-only legs and the jump step within an epoch.

The system is 8 waters of the example's structure (and force field) on a grid in a 2 nm
box, without a barostat, so that every TSS window is visited within a few cycles.
=#

"""Write the first `n_side^3` waters of `WATER_PDB` on a grid of `spacing` Å."""
function write_tiny_water_pdb(path; n_side=2, spacing=10.0)
    atoms = filter(line -> startswith(line, "HETATM"), readlines(WATER_PDB))
    coords(line) = parse.(Float64, (line[31:38], line[39:46], line[47:54]))
    open(path, "w") do io
        box = n_side * spacing
        @printf(io, "CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n",
                box, box, box)
        for (k, cell) in enumerate(Iterators.product(0:n_side-1, 0:n_side-1, 0:n_side-1))
            molecule = atoms[(3k - 2):3k]
            shift = (collect(cell) .+ 0.5) .* spacing .- coords(first(molecule))
            for (a, line) in enumerate(molecule)
                x, y, z = coords(line) .+ shift
                println(io, line[1:6], lpad(3(k - 1) + a, 5), line[12:22], lpad(k, 4),
                        line[27:30], @sprintf("%8.3f%8.3f%8.3f", x, y, z), line[55:end])
            end
            println(io, "TER")
        end
        println(io, "END")
    end
    return path
end

const TINY_PDB = write_tiny_water_pdb(joinpath(mktempdir(), "tiny_water.pdb"))
const FF = water_force_field()

# CellListMap's threaded cell lists can order neighbours differently from run to run, so
# the trajectories are bitwise reproducible only with the distance finder and one MD thread.
tiny_water_system() = System(
    TINY_PDB, FF; array_type=Array, float_type=FT, constraints=:none,
    rigid_water=true, hydrogen_mass=3, dist_cutoff=FT(0.8)u"nm",
    dist_buffer=FT(0.1)u"nm",
    nonbonded_method=SetupCoulombReactionField(solvent_dielectric=FT(78.3)),
    neighbor_finder_type=DistanceNeighborFinder)

tiny_integrator(temperature) = Langevin(
    ; dt=DT, temperature, friction=FT(1)u"ps^-1", remove_CM_motion=100)

tiny_thermo_states(system) = [
    ThermoState(deepcopy(system), tiny_integrator(temperature); temperature, pressure=P0,
                name=state_name(c))
    for (c, temperature) in zip(TEMPERATURES_C, TEMPERATURES_K)]

function tiny_equilibrate!(states, rng; n_threads)
    system = states[MIDDLE_STATE].system
    simulate!(system, SteepestDescentMinimizer(step_size=FT(0.01)u"nm", max_steps=100))
    random_velocities!(system, RESEED_TEMPERATURE; rng)
    simulate!(system, tiny_integrator(RESEED_TEMPERATURE), 250; rng, n_threads)
    return copy_configuration!(states, MIDDLE_STATE)
end

# The example's ensemble on the tiny states gives the sampling settings that the stages
# below keep: graph, MD steps per cycle and self-adjustment steps, gamma, first states.
const N_STATES = length(TEMPERATURES_C)
const RESEED_TEMPERATURE = TEMPERATURES_K[MIDDLE_STATE]
const EXAMPLE_ENSEMBLE = water_ensemble(tiny_thermo_states(tiny_water_system());
                                        equilibrate! = tiny_equilibrate!)
const TSS_GRAPH = EXAMPLE_ENSEMBLE.graph
const N_WINDOWS = length(TSS_GRAPH.windows)

# One replica per TSS window; one TSS cycle (250 steps of 4 fs) per ps; frames every cycle;
# at most one extension of each stage, production by 5 cycles.
tiny_production(max_extensions=1) = TSSStage(
    duration=FT(40)u"ps", n_replicas=N_WINDOWS, frame_interval=FT(1)u"ps",
    max_extensions=max_extensions, extension=FT(5)u"ps")

# Production starts from the adaptive bias, so the adaptive stage is long enough that its
#   walkers cover every window in production without the readiness check (10 ps missed one
#   in 2 of 8 probed seeds, 20 ps in none of 12).
tiny_adaptive() = TSSStage(duration=FT(20)u"ps", n_replicas=N_WINDOWS, max_extensions=1)

tiny_ensemble(; adaptive=tiny_adaptive(), production=tiny_production()) = TSSEnsemble(
    tiny_thermo_states(tiny_water_system());
    graph=TSS_GRAPH, n_md_steps=EXAMPLE_ENSEMBLE.n_md_steps,
    self_adjustment_steps=EXAMPLE_ENSEMBLE.self_adjustment_steps,
    adaptive,
    production, equilibrate! = tiny_equilibrate!, first_states=initial_states,
    reseed_temperature=RESEED_TEMPERATURE,
    gamma=fill(inv(N_STATES), N_STATES),
    history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
    adaptive_gamma=nothing)

# The example's algorithm with one replay proposal, where `min_ess` decides whether the
#   checkpoint is valid; readiness accepts without a converged bias by default.
# The chain runs on the whole tiny archive (`test_fraction=0`): these tests are of the epoch
#   protocol; the held-out check is chain_diagnostics_checks.jl's.
tiny_settings(min_ess=50.0; readiness=Inf) = internal_settings(ReplayTrustRegion(
    kl_target=ALGORITHM.kl_target, fisher_damping=ALGORITHM.fisher_damping,
    eig_floor=ALGORITHM.eig_floor, max_proposals=1, line_search_trials=4,
    min_line_search_scale=0.125, kl_interior_fraction=ALGORITHM.kl_interior_fraction,
    readiness_tolerance_kT=readiness,
    fisher_min_eigenvalue_tolerance=ALGORITHM.fisher_min_eigenvalue_tolerance,
    min_target_ess=min_ess, min_target_retention=1e-6, min_candidate_ess=min_ess,
    min_candidate_retention=1e-6, equilibration_report=ALGORITHM.equilibration_report,
    md_threads=1, replay_threads=1, candidate_batch_size=16, test_fraction=0.0))

# A later epoch's inputs: changed parameters (only these names are injected).
const PARAMETER_NAMES = ["atom_O1_σ", "inter_DEXP_alpha"]
const PARAMETERS = let parameters = FFParameterSet(tiny_water_system())
    parameters["atom_O1_σ"] *= 1.01
    parameters["inter_DEXP_alpha"] *= 0.99
    parameters
end

# As `build_problem`, on the tiny ensembles. Every water family but the RDF, whose pairs
# index the full box. No split checks: whether both chronological halves of so short an
# archive cover every TSS window depends on the walkers' path (the seed), and these tests
# are of the epoch protocol (the split checks have their own tests).
const TINY_FAMILIES = (:density, :enthalpy, :dielectric)
function tiny_problem(ensembles; monitored=AbstractTarget[])
    targets = water_targets(ensembles.water, tiny_water_system(); families=TINY_FAMILIES)
    return RefinementProblem(; ensembles, targets, parameters=WATER_PARAMETERS, monitored,
        family_weights=Dict(family => 1.0 for family in TINY_FAMILIES),
        split=SplitValidation())
end

# The stage calls, in order, as (label, cycles, replicas), from the `Simulation: …` reports.
function stage_calls(logs)
    calls = Tuple{String,Int,Int}[]
    for log in logs
        m = match(r"^Simulation: (.*) \| cycles=(\d+) \| replicas=(\d+)$", string(log.message))
        isnothing(m) || push!(calls, (m[1], parse(Int, m[2]), parse(Int, m[3])))
    end
    return calls
end

# `f()`, with the info logs collected; an `ErrorException` is returned, not thrown.
function collect_logs(f)
    return Test.collect_test_logs(min_level=Logging.Info) do
        try
            f()
        catch err
            err isa ErrorException || rethrow()
            err
        end
    end
end

function epoch(rng, settings, dir; ensembles=(water=tiny_ensemble(),), parameters=nothing,
               monitored=AbstractTarget[], jump=nothing)
    problem = tiny_problem(ensembles; monitored)
    logs, outcome = collect_logs() do
        run_ensemble_epoch(
            ensembles, rng; targets=problem.target_set, parameter_training=problem.parameters,
            validity_settings=settings.validity, optimiser_settings=settings.optimiser,
            replay_settings=settings.replay, optimise=true,
            parameters=isnothing(parameters) ? nothing : (water=parameters,),
            parameter_names=isnothing(parameters) ? nothing : (water=PARAMETER_NAMES,),
            carry=nothing, equilibration_policy=settings.equilibration_policy,
            replay_tasks=settings.replay_tasks, history_writer=OptimisationHistoryWriter(dir),
            epoch=1, n_threads=1, jump)
    end
    outcome isa Exception && return (; error=outcome, calls=stage_calls(logs))
    return merge(outcome, (; calls=stage_calls(logs), problem))
end

# (phase, leg, action) of every validity row.
function validity_actions(dir)
    lines = split.(readlines(joinpath(dir, "validity_diagnostics.csv")), ',')
    phase, leg, action = (findfirst(==(name), first(lines))
                          for name in ("phase", "leg", "action"))
    return [(line[phase], line[leg], line[action]) for line in lines[2:end]]
end

csv_table(path) = (lines = split.(readlines(path), ',');
                   [Dict(zip(first(lines), line)) for line in lines[2:end]])

# Stage lengths in cycles: adaptive 20, production 40 (extensions 5); one replica per
#   window unless set otherwise.
const N = N_WINDOWS

# A later epoch's input parameters (injected), at a valid checkpoint.
const OPTIMISATION_DIR = mktempdir()
const OPTIMISATION = epoch(MersenneTwister(20261020), tiny_settings(1e-6), OPTIMISATION_DIR;
                           parameters=PARAMETERS)

@testset "optimisation epoch" begin
    out, dir = OPTIMISATION, OPTIMISATION_DIR
    # Production starts right after the readiness check passes, on the frozen adaptive
    #   bias: the first stage is the adaptive one, the next the production; the readiness
    #   row's action starts it, and every later row is a production checkpoint.
    @test [call[2:3] for call in out.calls[1:2]] == [(20, N), (40, N)]
    @test [call[1] for call in out.calls[1:2]] == ["water adaptive 1", "water production"]
    actions = validity_actions(dir)
    @test first(actions) == ("adaptive_readiness", "water", "start_production")
    @test all(a -> a[1] == "production_checkpoint", actions[2:end])
    # The valid checkpoint finishes the epoch with a chain.
    @test last(actions) == ("production_checkpoint", "water", "finish_epoch")
    # Each checkpoint row carries the replay reference's agreement with the sampled
    #   mixtures and the report-only replay/TSS parity (no TSS SE with readiness off).
    rows = filter(row -> row["phase"] == "production_checkpoint",
                  csv_table(joinpath(dir, "validity_diagnostics.csv")))
    @test all(row -> parse(Float64, row["reference_max_log_weight_difference_kbt"]) < 1e-9,
              rows)
    @test all(row -> isfinite(parse(Float64, row["parity_diagnostic_max_abs_difference_kbt"])),
              rows)
    @test all(row -> isnan(parse(Float64, row["parity_diagnostic_tss_standard_error_kbt"])),
              rows)
    @test (out.result.production_decision.action, out.result.production_decision.reason) ==
          (:finish_epoch, :optimise)
    @test !isnothing(out.result.optimisation)
    @test length(out.result.optimisation.accepted_steps) <= 1
    # The given parameters are injected into every state.
    @test all(FFParameterSet(ts.system)["atom_O1_σ"] ≈ PARAMETERS["atom_O1_σ"]
              for ts in out.runs.water.state.state_space.thermo_states)
    # The carried bias is the sampling state's reported free energies.
    @test out.carry.water["bias_kT"] == Float64.(tss_free_energy_seed(
        out.runs.water.state, :free_energy_seed; label=:water).seed)
    @test out.carry.water["state_names"] == state_name.(TEMPERATURES_C)
end

@testset "readiness never passes" begin
    mktempdir() do dir
        out = epoch(MersenneTwister(13), tiny_settings(; readiness=0.0), dir)
        @test out.error isa ErrorException
        @test occursin("failed its adaptive readiness limits", out.error.msg)
        @test [call[2:3] for call in out.calls] == [(20, N), (20, N)]
        @test validity_actions(dir) == [
            ("adaptive_readiness", "water", "extend_adaptive"),
            ("adaptive_readiness", "water", "adaptive_extensions_exhausted")]
    end
end

@testset "a monitored-only leg that fails its sampling sits out the epoch" begin
    # `copy` is read only by a monitored density and its production never covers the
    #   windows (one replica, 5 cycles, fewer frames than windows): the epoch goes on with
    #   `water` alone, `copy` is never extended and its target is not recorded; a monitored
    #   target on `water` still is.
    mktempdir() do dir
        short = TSSStage(duration=FT(5)u"ps", n_replicas=1, frame_interval=FT(1)u"ps",
                         max_extensions=1, extension=FT(5)u"ps")
        ensembles = (; water=tiny_ensemble(), copy=tiny_ensemble(production=short))
        monitored = vcat(
            water_targets(ensembles.copy, tiny_water_system(); families=(:density,),
                          label_prefix="copy", family_prefix="copy_"),
            water_targets(ensembles.water, tiny_water_system(); families=(:density,),
                          label_prefix="also", family_prefix="also_"))
        out = epoch(MersenneTwister(7), tiny_settings(1e-6), dir; ensembles, monitored)
        @test !hasproperty(out, :error)
        @test (out.result.production_decision.action,
               out.result.production_decision.reason) == (:finish_epoch, :optimise)
        @test keys(out.result.summaries) == (:water,)
        @test !isnothing(out.result.optimisation)
        @test count(call -> startswith(call[1], "copy production"), out.calls) == 1
        @test !any(call -> startswith(call[1], "copy") && occursin("extension", call[1]),
                   out.calls)
        @test [(row["leg"], row["reason"]) for row in csv_table(joinpath(dir, "epoch_events.csv"))
               if row["event"] == "monitored_leg_skipped"] ==
              [("copy", "production_coverage")]
        labels = [row["label"] for row in csv_table(joinpath(dir, "target_values.csv"))]
        @test !any(startswith("copy"), labels) && any(startswith("also"), labels)
        @test keys(out.carry) == (:water, :copy)
    end
end

@testset "a monitored-only leg that never passes readiness sits out the epoch" begin
    # `copy`'s adaptive stage is one cycle, one TSS history epoch: Molly's jackknife needs
    #   two, so its readiness SE is never finite and no tolerance accepts it. `water`'s 20
    #   cycles give an SE (0.25–0.49 kT over 8 probed seeds) that this tolerance accepts.
    mktempdir() do dir
        ensembles = (; water=tiny_ensemble(),
                     copy=tiny_ensemble(adaptive=TSSStage(duration=FT(1)u"ps",
                                                          n_replicas=N_WINDOWS)))
        monitored = water_targets(ensembles.copy, tiny_water_system(); families=(:density,),
                                  label_prefix="copy", family_prefix="copy_")
        out = epoch(MersenneTwister(7), tiny_settings(1e-6; readiness=1e6), dir;
                    ensembles, monitored)
        @test !hasproperty(out, :error)
        @test keys(out.result.summaries) == (:water,)
        @test !any(call -> startswith(call[1], "copy production"), out.calls)
        actions = validity_actions(dir)
        @test ("adaptive_readiness", "water", "start_production") in actions
        @test ("adaptive_readiness", "copy", "adaptive_extensions_exhausted") in actions
        @test [(row["leg"], row["reason"]) for row in csv_table(joinpath(dir, "epoch_events.csv"))
               if row["event"] == "monitored_leg_skipped"] ==
              [("copy", "readiness_limits_exhausted")]
    end
end

@testset "a pending jump is judged before the chain" begin
    # A pending jump whose B is far worse than the loss it started from: this epoch's fresh
    #   loss judges it before the chain, and the radius halves. Whether it is rejected also
    #   depends on the fresh loss's standard error (jump_step_checks.jl tests the rule): a
    #   rejected jump's epoch does not step; otherwise the chain runs at the halved radius.
    mktempdir() do dir
        pending = (; loss_start=0.0, loss_start_se=0.0, predicted_change=-1.0)
        out = epoch(MersenneTwister(20261020), tiny_settings(1e-6), dir;
                    jump=(; settings=JumpStep(rule=:threshold), radius=3.0, pending, blocked=nothing,
                          learning=nothing))
        judgment = out.result.jump_judgment
        @test judgment.loss == out.result.fresh_loss_diagnostic.loss
        @test judgment.radius == 1.5
        @test isnothing(out.result.optimisation) == judgment.rejected
        @test (out.result.production_decision.action, out.result.production_decision.reason) ==
              (:finish_epoch, :optimise)
    end
end

@testset "expected-loss jump step on the water archive" begin
    settings = JumpStep(rule=:expected_loss)
    mktempdir() do dir
        out = epoch(MersenneTwister(20261020), tiny_settings(1e-6), dir;
                    jump=(; settings, radius=3.0, pending=nothing, blocked=nothing,
                          learning=initial_jump_learning(settings)))
        @test !isempty(out.result.optimisation.accepted_steps)
        # Gradient replicates from the gradient cache: on every frame they are the
        #   archive's own gradients (density, enthalpy and dielectric targets).
        summary, state = out.result.summaries.water, out.references.water
        names = active_parameter_names(out.contexts.water)
        frames = collect(eachindex(summary.frames))
        whole = subset_gradient_summary(summary, split_summary(state, summary, frames), frames)
        gradients(s) = optimisation_targets(out.problem.target_set, (; water=state),
                                            (; water=s); parameter_names=names).gradients
        @test gradients(whole) ≈ gradients(summary) rtol=1e-6
        step = out.result.optimisation.jump
        @test step.rule == :expected_loss
        @test !isempty(step.check_status)
        # No jump was judged yet (no curvature weight).
        @test isempty(step.learning.curvature)
        if step.reason == :gradient_covariance_unavailable
            # So short an archive's delete-block subsets can miss a TSS window (depending
            #   on the walkers' path): no covariance, and the chain end is taken.
            @test step.decision == :take_chain_end
            @test occursin("delete_block_missing_window", step.check_status)
        elseif step.decision == :jump
            # With the gradient covariances, the held-out frames gave every family a
            #   first κ observation.
            @test Set(keys(step.learning.kappa)) == Set(TINY_FAMILIES)
            # The first jump carries no curvature (λ = 0), and its predicted change is the
            #   fresh loss of its predicted values less their noise bias (at least as large
            #   a gain).
            @test step.radius >= settings.min_radius
            @test all(iszero, step.curvature_applied)
            fresh = out.result.fresh_loss_diagnostic.values
            mean_change = training_values_loss(out.problem.target_set,
                                               fresh .+ step.predicted_value_change) -
                          training_values_loss(out.problem.target_set, fresh)
            @test step.predicted_change <= mean_change + 1e-12
            @test step.expected_gain > 0
            @test Set(keys(step.effective_weights)) == Set(TINY_FAMILIES)
            @test all(w -> 0 < w <= 1, values(step.effective_weights))
        else
            @test Set(keys(step.learning.kappa)) == Set(TINY_FAMILIES)
            @test step.reason in (:model_check_failed, :bound_saturation,
                                  :no_expected_gain_over_chain,
                                  :no_predicted_gain_on_fresh_values)
            # C is kept when B's expected realised gain does not exceed C's.
            step.reason == :no_expected_gain_over_chain &&
                @test step.expected_gain <= step.chain_score
        end
    end
end

@testset "model-check SEs when a window's held-out frames fall in one block" begin
    # Held-out frames cut into delete-block blocks can leave a TSS window whose frames all
    #   lie in one block; deleting it misses the window and the joint jackknife gives no SE.
    #   Here the held-out frames keep a single frame of one window.
    out = OPTIMISATION
    state, summary = out.references.water, out.result.summaries.water
    states, contexts = (; water=state), (; water=out.contexts.water)
    frames = summary.frames
    window = first(frames).active_window
    held = sort!(vcat([i for (i, f) in pairs(frames) if f.active_window != window],
                      [findfirst(f -> f.active_window == window, frames)]))
    held_out, whole = (; water=split_summary(state, summary, held)), (; water=summary)
    params = copy(out.contexts.water.params)
    params["atom_O1_σ"] *= 1.002
    parameters = (; water=params)
    candidate(base) = candidate_replay_summaries(
        states, base, contexts, parameters; candidate_parallel=false,
        candidate_batch_size=16)
    set = out.problem.target_set
    se(base; kwargs...) = leg_change_standard_errors(
        states, base, candidate(base), contexts, parameters, set, 10;
        candidate_batch_size=16, kwargs...)
    @test last(target_change_standard_errors(
        states, held_out, candidate(held_out), contexts, parameters, set, 10;
        candidate_batch_size=16)) == :delete_block_missing_window
    # Leg by leg: without a fallback the leg's targets have no SE, and the status says why.
    plain = se(held_out)
    @test plain.status == Dict(:water => :unavailable_delete_block_missing_window)
    @test all(isnan, plain.standard_errors)
    # The whole archive's blocks may also miss a window (so short an archive: it depends
    #   on the walkers' path). Where they can be formed, the leg-by-leg SEs are the joint
    #   jackknife's.
    variances, status = leg_change_variances(states, whole, candidate(whole), contexts,
                                             parameters, set, 10, :water;
                                             candidate_batch_size=16)
    @test status in (:estimated, :delete_block_missing_window)
    if status == :estimated
        joint, _ = target_change_standard_errors(states, whole, candidate(whole), contexts,
                                                 parameters, set, 10; candidate_batch_size=16)
        by_leg = se(whole)
        @test by_leg.status == Dict(:water => :estimated)
        @test by_leg.standard_errors ≈ joint
    end
    # With a fallback (the model check's: the training frames' variances scaled by the
    #   ratio of frame counts; here any variances) every target has an SE, and the status
    #   names it.
    fallback_variances = status == :estimated ? variances :
        fill(1.0, length(plain.standard_errors))
    ratio = length(frames) / length(held)
    rescued = se(held_out; fallback=leg -> (; variances=fallback_variances .* ratio,
                                             label=:training_frames))
    @test rescued.status == Dict(:water => :training_frames_after_delete_block_missing_window)
    @test rescued.standard_errors ≈ sqrt.(fallback_variances .* ratio)
    @test all(isfinite, rescued.standard_errors)
end
