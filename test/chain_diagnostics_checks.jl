using LinearAlgebra
using Random
using Test

using Xisto
using Xisto: OptimisationHistoryWriter, OptimisationTargets, OptimiserSettings,
    MBARReplayESSPolicy, ReplayFrame, ReplayProposalSettings,
    TSSValiditySettings, active_parameter_reference, chain_family_prediction,
    chain_step_efficiency, delete_block_replicates, delete_block_standard_error,
    fisher_factorization, fresh_archive_loss_diagnostics, leg_logger_names, leg_observables,
    mbar_physical_reduced_potentials, monitoring_family_losses, observable_function,
    optimiser_direction, optimiser_step_from_delta, parameter_names,
    optimise_replay_chain, previous_replay_calibration, record_replay_calibration!,
    replay_calibration_cumulative, replay_calibration_warning, replay_test_split,
    request_values, required_replay_target_states, summarize_candidate_tss_replay_frames,
    summarize_tss_replay_frames, target_set_values, tss_replay_cache
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))


read_history_rows(path) = begin
    lines = readlines(path)
    header = split(first(lines), ',')
    [Dict(zip(header, split(line, ','))) for line in lines[2:end]]
end

@testset "step-to-family angles" begin
    targets = OptimisationTargets(
        [1.0, 2.0, -1.0],
        [1.0 0.2 0.0; 0.1 1.0 0.3; 0.4 0.2 1.0],
        zeros(3), [1.0, 2.0, 1.0];
        families=[:density, :rdf, :dielectric])
    params = zeros(3)
    fishers = (Matrix(1.0I, 3, 3), [2.0 0.6 0.1; 0.6 1.0 0.2; 0.1 0.2 1.5])

    @testset "weighted sum uses the angle to the summed whitened gradient" for fisher in fishers
        settings = OptimiserSettings()
        direction = optimiser_direction(targets, params, fisher, settings)
        W = fisher_factorization(fisher, settings).W
        @test sum(component.gradient for component in direction.components) ≈
              direction.evaluation.gradient
        total = sum(transpose(W) * component.gradient for component in direction.components)
        # The undamped whitened descent step `-W Σ h_f`, whose whitened form is Σ h_f.
        step = optimiser_step_from_delta(
            params, targets, fisher, -(W * total); settings,
            components=direction.components)
        for (component, row) in zip(direction.components, step.aggregation.components)
            h = transpose(W) * component.gradient
            @test row.step_cosine ≈ dot(h, total) / (norm(h) * norm(total)) rtol=1e-8
        end
    end

    @testset "chain efficiency and the near-orthogonal boundary" begin
        component(name, angle) = (; name, step_cosine=cosd(angle), step_angle_deg=angle)
        chain(angles) = [(; aggregation=(; components=[
            component(:density, angle), component(:rdf, angle),
            (; name=:regularization_qeq, step_cosine=NaN, step_angle_deg=NaN),
            component(:dielectric, 10.0)])) for angle in angles]
        families = [:density, :rdf]
        below = chain_step_efficiency(chain([79.0, 79.5, 20.0]), fill(0.01, 3), families, 80.0)
        above = chain_step_efficiency(chain([81.0, 80.5, 20.0]), fill(0.01, 3), families, 80.0)
        @test below.median_step_angle_deg ≈ 79.0
        @test !below.near_orthogonal
        @test above.median_step_angle_deg ≈ 80.5
        @test above.near_orthogonal
        weighted = chain_step_efficiency(chain([60.0, acosd(0.1)]), [0.01, 0.03], families, 80.0)
        @test weighted.kl_weighted_efficiency ≈ (0.01 * 0.5 + 0.03 * 0.1) / 0.04
        @test weighted.median_step_angle_deg ≈ (60.0 + acosd(0.1)) / 2
        empty = chain_step_efficiency([], Float64[], families, 80.0)
        @test isnan(empty.median_step_angle_deg) && isnan(empty.kl_weighted_efficiency)
        @test !empty.near_orthogonal
    end
end

# Epoch `e` compares the prediction of chain `e - 1` with fresh losses `e - 1` and `e`.
function calibration_epochs(errors, fresh_se; change_se=0.001, family=:density)
    fresh = cumsum(vcat(1.0, -0.1 .* ones(length(errors))))
    predicted = map(eachindex(errors)) do i
        realised = fresh[i + 1] - fresh[i]
        (; initial=Dict(family => fresh[i]),
           final=Dict(family => fresh[i] + realised - errors[i]),
           change_standard_errors=Dict(family => change_se), accepted_proposals=3)
    end
    diagnostic(loss) = (; status=:estimated, family_losses=Dict(family => loss),
                         family_standard_errors=Dict(family => fresh_se))
    return [(; epoch=i + 1, prediction=predicted[i], parent=diagnostic(fresh[i]),
               candidate=diagnostic(fresh[i + 1])) for i in eachindex(errors)]
end

function record_calibration_epochs!(writer, history, epochs)
    for item in epochs
        record_replay_calibration!(
            writer, history; epoch=item.epoch,
            parent_checkpoint=(; epoch=item.epoch - 2), item.prediction,
            item.parent, item.candidate)
    end
    return history
end

@testset "replay calibration arithmetic" begin
    density_errors = [0.042, 0.098, 0.049, 0.063, 0.044, 0.006]

    @testset "errors, z, cumulative z and streak" begin
        mktempdir() do dir
            writer = OptimisationHistoryWriter(dir)
            epochs = calibration_epochs(density_errors, 0.02)
            history = record_calibration_epochs!(writer, Dict{Symbol,Vector{NamedTuple}}(), epochs)
            rows = read_history_rows(joinpath(dir, "replay_calibration.csv"))
            @test length(rows) == length(density_errors)
            error_se = hypot(0.02, 0.02)
            z = density_errors ./ error_se
            @test parse.(Float64, getindex.(rows, "error")) ≈ density_errors
            @test parse.(Float64, getindex.(rows, "z")) ≈ z
            @test parse.(Float64, getindex.(rows, "predicted_change")) ≈
                  -0.1 .- density_errors
            @test parse.(Int, getindex.(rows, "same_sign_streak")) == [1, 2, 3, 4, 5, 0]
            # Telescoping: first parent SE, last candidate SE, and every change SE.
            cumulative_se = [sqrt(2 * 0.02^2 + k * 0.001^2) for k in 1:6]
            @test parse.(Float64, getindex.(rows, "cumulative_se")) ≈ cumulative_se
            @test parse.(Float64, getindex.(rows, "cumulative_z")) ≈
                  cumsum(density_errors) ./ cumulative_se
            @test all(==("telescoping"), getindex.(rows, "cumulative_se_method"))
            @test all(!isempty, getindex.(rows[2:end], "warning"))
            @test rows[5]["warning"] == "cumulative_z_and_streak"
            @test rows[6]["warning"] == "cumulative_z"
        end
        loose = record_calibration_epochs!(
            nothing, Dict{Symbol,Vector{NamedTuple}}(), calibration_epochs(density_errors, 0.2))
        final = replay_calibration_cumulative(loose[:density])
        @test final.same_sign_streak == 0
        @test abs(final.cumulative_z) < 3
        @test all(isnothing, replay_calibration_warning(replay_calibration_cumulative(
            loose[:density][1:k])) for k in 1:6)
    end

    @testset "missing change SEs fall back to the conservative sum" begin
        history = record_calibration_epochs!(
            nothing, Dict{Symbol,Vector{NamedTuple}}(),
            calibration_epochs(density_errors[1:3], 0.02; change_se=NaN))
        cumulative = replay_calibration_cumulative(history[:density])
        @test cumulative.cumulative_se_method == :conservative
        @test cumulative.cumulative_se ≈ sqrt(3) * hypot(0.02, 0.02)
    end

    @testset "non-consecutive epochs start a new telescoping segment" begin
        rows = [(; epoch, error=0.0, error_se=hypot(0.1, 0.2), change_se=0.01,
                   fresh_parent_se=0.1, fresh_candidate_se=0.2, z=0.0)
                for epoch in (2, 3, 6)]
        # Segments {2,3} and {6}: 0.1² + 0.2² for each segment plus three change SEs.
        @test replay_calibration_cumulative(rows).cumulative_se ≈
              sqrt(2 * (0.1^2 + 0.2^2) + 3 * 0.01^2)
    end

    @testset "resumption reproduces cumulative values" begin
        epochs = calibration_epochs(density_errors, 0.02)
        mktempdir() do dir
            full_writer = OptimisationHistoryWriter(joinpath(dir, "full"))
            mkpath(full_writer.dir)
            record_calibration_epochs!(full_writer, Dict{Symbol,Vector{NamedTuple}}(), epochs)
            resumed_writer = OptimisationHistoryWriter(joinpath(dir, "resumed"))
            mkpath(resumed_writer.dir)
            record_calibration_epochs!(
                resumed_writer, Dict{Symbol,Vector{NamedTuple}}(), epochs[1:3])
            # A resumed run discards rows at or after its first epoch.
            record_calibration_epochs!(
                resumed_writer, Dict{Symbol,Vector{NamedTuple}}(), epochs[4:4])
            history = previous_replay_calibration(resumed_writer, epochs[4].epoch)
            @test length(history[:density]) == 3
            record_calibration_epochs!(resumed_writer, history, epochs[4:end])
            full = read_history_rows(joinpath(full_writer.dir, "replay_calibration.csv"))
            resumed = read_history_rows(joinpath(resumed_writer.dir, "replay_calibration.csv"))
            columns = ("cumulative_error", "cumulative_se", "cumulative_z",
                       "same_sign_streak", "warning")
            @test [getindex.(Ref(row), columns) for row in full] ==
                  [getindex.(Ref(row), columns) for row in vcat(resumed[1:3], resumed[5:end])]
        end
    end

    @testset "telescoping SE is calibrated without bias" begin
        rng = Xoshiro(20260928)
        n_trials, n_epochs = 20_000, 12
        fresh_se, change_se = 0.05, 0.01
        telescoping_exceed = conservative_exceed = 0
        for _ in 1:n_trials
            truth = cumsum(-0.05 .* rand(rng, n_epochs + 1))
            fresh = truth .+ fresh_se .* randn(rng, n_epochs + 1)
            rows = map(1:n_epochs) do i
                predicted = truth[i + 1] - truth[i] + change_se * randn(rng)
                error = fresh[i + 1] - fresh[i] - predicted
                error_se = hypot(fresh_se, fresh_se)
                (; epoch=i + 1, error, error_se, change_se, fresh_parent_se=fresh_se,
                   fresh_candidate_se=fresh_se, z=error / error_se)
            end
            cumulative = replay_calibration_cumulative(rows)
            telescoping_exceed += abs(cumulative.cumulative_z) > 3
            conservative_z = cumulative.cumulative_error /
                sqrt(sum(abs2(row.error_se) for row in rows))
            conservative_exceed += abs(conservative_z) > 3
        end
        telescoping_rate = telescoping_exceed / n_trials
        conservative_rate = conservative_exceed / n_trials
        @info "Cumulative |z| > 3 rate without bias (nominal 0.0027)" telescoping_rate conservative_rate n_trials n_epochs
        @test 0.0015 <= telescoping_rate <= 0.0045
        @test conservative_rate < 0.0005
    end
end

include(joinpath(@__DIR__, "water_replay_reference.jl"))

"""
The fixture's per-frame values `logged` (by `:density` or `:dielectric`) under the
frame-paired logger names of `set` on the water leg.
"""
function water_logged(set, logged)
    requests = values(leg_observables(set, :water).sources)
    names = leg_logger_names(set, :water)
    return NamedTuple{names}(map(names) do logger
        f = observable_function(first(r for r in requests if r.logger === logger).observable)
        f isa DipoleStatistics ? logged.dielectric :
        f === Xisto.observable(DensityLogger(1)) ? logged.density :
        error("the fixture logs no values for $(f)")
    end)
end

"""
`n_copies` jittered copies (jitter drawn from `rng`) of one frame per TSS window of
`state`, each at the configuration of its window's first state, copy after copy.
"""
function water_fixture_frames(state, n_copies, rng)
    sampled_energy = potential_energy(
        first(state.state_space.thermo_states).system; n_threads=1)
    base_frames = [begin
        active_state = first(estimator.state_indices)
        system = state.state_space.thermo_states[active_state].system
        reduced_potentials = zeros(Float64, length(estimator.state_indices))
        reduced_potentials[findfirst(==(active_state), estimator.state_indices)] =
            Molly.reduced_potential(
                state.state_space.thermo_states[active_state], sampled_energy,
                system.boundary)
        n_window = length(estimator.state_indices)
        ReplayFrame(
            window, 1, deepcopy(system.coords), deepcopy(system.boundary), active_state,
            window, copy(estimator.state_indices), reduced_potentials, 0.0,
            fill(1 / n_window, n_window))
    end for (window, estimator) in pairs(state.estimators)]
    # Jittered copies: identical configurations would make every parameter
    # change a frame-independent energy shift, leaving the replay weights fixed.
    jittered(frame) = ReplayFrame(
        frame.step, frame.replica_index,
        [coords + typeof(coords)(1e-3 .* randn(rng, 3) .* oneunit(eltype(coords)))
         for coords in frame.coordinates],
        frame.boundary, frame.active_state, frame.active_window,
        frame.state_indices, frame.reduced_potentials, frame.log_den, frame.weights)
    return [jittered(frame) for _ in 1:n_copies for frame in base_frames]
end

@testset "per-family fresh losses and chain prediction on a water archive" begin
    problem = build_problem(; array_type=Array, families=(:density, :dielectric))
    target_set = problem.target_set
    state, context = water_replay_reference(problem)
    rng = Xoshiro(20)
    frames = water_fixture_frames(state, 10, rng)
    cache = tss_replay_cache(state, frames, Float64)
    physical_u(params) = mbar_physical_reduced_potentials(
        context, cache, params; check_archive=false)
    logged = (
        density=[(1000.0 + 5randn(rng))u"kg/m^3" for _ in frames],
        dielectric=[let dipole = randn(rng, 3)
                        [dipole..., sum(abs2, dipole), 30.0]
                    end for _ in frames],
    )
    sources = leg_observables(target_set, :water).sources
    observable_values = request_values(target_set, :water, water_logged(target_set, logged))
    summary = summarize_tss_replay_frames(
        state, cache; observable_values, observable_sources=sources,
        compute_gradients=false, active_indices=context.active_indices,
        params=context.params, physical_reduced_potentials=physical_u(context.params),
        recompute_observables=false, log_replay_phases=false)
    states, summaries, contexts = (water=state,), (water=summary,), (water=context,)
    validity = TSSValiditySettings()

    fresh = fresh_archive_loss_diagnostics(states, summaries, target_set, validity)
    @testset "family losses share the total-loss replicates" begin
        @test fresh.status == :estimated
        @test Set(keys(fresh.family_losses)) == Set([:density, :dielectric])
        @test sum(values(fresh.family_losses)) ≈ fresh.loss rtol=1e-12
        @test length(fresh.family_replicates) == fresh.n_blocks == length(fresh.replicates)
        @test all(sum(values(family)) ≈ total
                  for (family, total) in zip(fresh.family_replicates, fresh.replicates))
        for family in keys(fresh.family_losses)
            @test fresh.family_standard_errors[family] ≈ delete_block_standard_error(
                [replicate[family] for replicate in fresh.family_replicates])
            @test isfinite(fresh.family_standard_errors[family])
        end
        unestimated = fresh_archive_loss_diagnostics(
            states, summaries, target_set,
            TSSValiditySettings(replay_tss_jackknife_blocks=10 * length(frames)))
        @test unestimated.status == :insufficient_frames
        @test unestimated.family_losses == fresh.family_losses
        @test all(isinf, values(unestimated.family_standard_errors))
        # Per-entry delete-block standard errors of the target values (report only).
        replicate_values, _ = delete_block_replicates(
                states, summaries, validity.replay_tss_jackknife_blocks) do _, split
            target_set_values(target_set, states, split)
        end
        @test fresh.values ≈ target_set_values(target_set, states, summaries) rtol=1e-8
        @test fresh.standard_errors ≈ [
            delete_block_standard_error([v[i] for v in replicate_values])
            for i in eachindex(fresh.values)] rtol=1e-8
        @test all(isfinite, fresh.standard_errors)
        @test all(isinf, unestimated.standard_errors)
    end

    candidate_summaries(params) = (water=summarize_candidate_tss_replay_frames(
        state, cache, context, params;
        observable_values, observable_sources=sources,
        mbar_reference=summary.mbar_reference,
        required_target_states=summary.required_target_states,
        candidate_parallel=false, candidate_batch_size=1,
        physical_reduced_potentials=physical_u(params),
        recompute_observables=false),)
    monitoring(subset) = monitoring_family_losses(
        target_set, target_set_values(target_set, states, subset))

    @testset "family prediction without an accepted step" begin
        prediction = chain_family_prediction(
            states, summaries, summaries, contexts, (water=context.params,), target_set,
            validity; accepted_proposals=0)
        @test prediction.final == prediction.initial
        @test Set(keys(prediction.initial)) == Set([:density, :dielectric])
        @test all(iszero, values(prediction.change_standard_errors))
        @test all(abs(prediction.initial[family] - fresh.family_losses[family]) <= 1e-12
                  for family in keys(fresh.family_losses))
    end

    @testset "family prediction and change SE after a step" begin
        same = chain_family_prediction(
            states, summaries, candidate_summaries(context.params), contexts,
            (water=context.params,), target_set, validity;
            accepted_proposals=1, candidate_batch_size=1)
        @test same.change_se_status == :estimated
        @test all(family -> same.final[family] ≈ same.initial[family], keys(same.initial))
        @test all(<(1e-8), values(same.change_standard_errors))

        params = copy(context.params)
        # A nonbonded parameter that changes the replay weights of this archive.
        params[only(findall(==("inter_DEXP_alpha"), parameter_names(context)))] *= 1.001
        final = candidate_summaries(params)
        moved = chain_family_prediction(
            states, summaries, final, contexts, (water=params,), target_set,
            validity; accepted_proposals=1, candidate_batch_size=1)
        @test moved.change_se_status == :estimated
        @test all(family -> abs(moved.final[family] - moved.initial[family]) > 1e-8,
                  keys(moved.final))
        @test moved.initial == monitoring(summaries)
        @test moved.final == monitoring(final)
        @test Set(keys(moved.final)) == Set([:density, :dielectric])
        @test all(isfinite, values(moved.change_standard_errors))
    end
end

@testset "held-out frames gate the replay chain" begin
    problem = build_problem(; array_type=Array, families=(:density,))
    set = problem.target_set
    state, context = water_replay_reference(problem)
    frames = water_fixture_frames(state, 20, Xoshiro(63))
    cache = tss_replay_cache(state, frames, Float64)
    physical_u(params) = mbar_physical_reduced_potentials(
        context, cache, params; check_archive=false)
    u = physical_u(context.params)
    # A per-frame feature the trained parameters move: the reduced-potential derivative
    #   of one of them, standardised.
    shifted = copy(context.params)
    shifted[only(findall(==("atom_O1_ϵ"), parameter_names(context)))] *= 1.001
    feature = shifted |> physical_u |> v -> v[:, 1] .- u[:, 1]
    feature = (feature .- sum(feature) / length(feature)) ./
              sqrt(sum(abs2, feature .- sum(feature) / length(feature)) / length(feature))
    offset = 0
    held_out = replay_test_split(state, frames, 10, 3, offset).test
    contexts, states = (water=context,), (water=state,)
    # Densities above every reference that follow the feature on the training frames, and
    #   either follow it on the held-out frames too (`held_out_sign = 1`: a real effect of
    #   the parameters) or the opposite way (`-1`: an effect of these training frames only).
    function summaries(held_out_sign)
        sign = ones(length(frames))
        sign[held_out] .= held_out_sign
        density = [(1030.0 + 10.0 * sign[i] * feature[i])u"kg/m^3" for i in eachindex(frames)]
        observables = leg_observables(set, :water)
        (water=summarize_tss_replay_frames(
            state, cache;
            observable_values=request_values(set, :water, water_logged(set, (; density))),
            observable_sources=observables.sources,
            gradient_observable_names=observables.gradient_names,
            required_target_states=required_replay_target_states(set, state, :water),
            active_indices=context.active_indices, params=context.params, context,
            physical_reduced_potentials=u, recompute_observables=false,
            log_replay_phases=false),)
    end
    chain(summaries; test_fraction, test_patience=0, max_proposals=2, jackknife_blocks=10,
          history_writer=nothing) =
        optimise_replay_chain(
            states, summaries, contexts; target_set=set,
            parameter_training=problem.parameters, settings=OptimiserSettings(kl_target=1e-2),
            replay_settings=ReplayProposalSettings(; max_proposals, test_fraction,
                                                   test_patience, candidate_batch_size=4),
            ess_settings=TSSValiditySettings(
                replay_tss_jackknife_blocks=jackknife_blocks,
                ess_policy=MBARReplayESSPolicy(min_target_ess=2.0, min_candidate_ess=5.0)),
            regularization_reference=active_parameter_reference(contexts),
            test_block_offset=offset, history_writer, epoch=1)
    loss_change(prediction) = sum(values(prediction.final)) - sum(values(prediction.initial))

    selected = summaries(-1.0)
    @testset "an improvement of the training frames alone is rejected" begin
        in_sample = chain(selected; test_fraction=0.0)
        @test !isempty(in_sample.accepted_steps)
        @test loss_change(in_sample.family_prediction) < 0
        @test isempty(in_sample.test_split_legs)
        mktempdir() do dir
            gated = chain(selected; test_fraction=0.3,
                          history_writer=OptimisationHistoryWriter(dir))
            @test isempty(gated.accepted_steps)
            @test gated.stop_reason == :test_loss_not_improved
            @test gated.final_phi == gated.initial_phi
            @test gated.test_split_legs == (:water,)
            events = read_history_rows(joinpath(dir, "optimizer_events.csv"))
            # The trials that passed the training frames' checks, rejected held out.
            trials = filter(row -> row["event"] == "line_search_trial" &&
                                   !isempty(row["test_loss"]), events)
            @test !isempty(trials)
            @test all(row -> row["line_search_reason"] == "test_loss_not_improved", trials)
            @test all(row -> parse(Float64, row["test_proposed_loss"]) >=
                             parse(Float64, row["test_loss"]), trials)
        end
        # Too few frames for the blocks: no split, and the chain is the one without it.
        fallback = chain(selected; test_fraction=0.3, jackknife_blocks=length(frames) + 1)
        @test isempty(fallback.test_split_legs)
        @test fallback.final_phi ≈ in_sample.final_phi rtol=1e-8
        @test fallback.stop_reason == in_sample.stop_reason
        @test length(fallback.accepted_steps) == length(in_sample.accepted_steps)
        # Best prefix: the chain runs on the training frames past the proposals that do
        #   not lower the held-out loss, then returns the start, its lowest.
        mktempdir() do dir
            prefix = chain(selected; test_fraction=0.3, test_patience=2,
                           history_writer=OptimisationHistoryWriter(dir))
            @test prefix.stop_reason == :test_patience_exhausted
            @test isempty(prefix.accepted_steps) && prefix.final_phi == prefix.initial_phi
            outcomes = filter(row -> row["event"] == "proposal_outcome",
                              read_history_rows(joinpath(dir, "optimizer_events.csv")))
            @test length(outcomes) == 2 && all(row -> row["proposal_applied"] == "true",
                                               outcomes)
            @test all(row -> parse(Float64, row["test_proposed_loss"]) >=
                             parse(Float64, row["test_loss"]), outcomes)
        end
    end

    @testset "an improvement the held-out frames share is accepted" begin
        mktempdir() do dir
            gated = chain(summaries(1.0); test_fraction=0.3,
                          history_writer=OptimisationHistoryWriter(dir))
            @test !isempty(gated.accepted_steps)
            # The prediction is the held-out frames' and shows the improvement.
            @test loss_change(gated.family_prediction) < 0
            targets = filter(row -> row["event"] == "line_search_trial" &&
                                    row["line_search_accepted"] == "true",
                             read_history_rows(joinpath(dir, "optimizer_targets.csv")))
            @test !isempty(targets)
            @test all(row -> !isempty(row["test_proposed_value"]), targets)
            finished = only(filter(row -> row["event"] == "chain_finished",
                                   read_history_rows(joinpath(dir, "optimizer_events.csv"))))
            @test parse(Float64, finished["test_final_loss"]) <
                  parse(Float64, finished["test_initial_loss"])
        end
    end
end
