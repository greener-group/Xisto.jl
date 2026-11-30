using LinearAlgebra
using Random
using Test

using Xisto
using Xisto: AcceptanceDecision, LocalReplayGradientCache, LocalReplayWeights,
    OptimisationTargets, OptimiserSettings, ReducedPotentialDirectGradientScales,
    SupportDiagnostics, TSSFisherDiagnostics, TSSFisherEstimate,
    TSSReplayFreeEnergyComparison, TSSStateFisherMoment, TSSValiditySettings,
    active_parameter_names, atom_parameter_indices, effective_target_weights,
    fisher_validity_diagnostics, injected_thermo_states, kish_ess, line_search_step,
    local_replay_observable_gradients, mbar_replay_free_energies, mbar_target_weights,
    missing_tss_replay_windows, molly_gradient_context,
    objective, optimiser_step_from_delta, overlap_components, replay_logger_values,
    replay_observable_averages, replay_tss_diagnostics, replay_tss_interval_diagnostics,
    resized_replica_seed_kwargs, solve_window_mbar_reference, stable_logsumexp,
    target_loss_for_values, tss_readiness_diagnostics, tss_replay_window_counts,
    tss_window_mixture_reduced_potentials, validate_constraint_masses,
    validate_thermo_state_parameters, weighted_observable_gradient
include(joinpath(@__DIR__, "fixtures", "ethanol_hydration.jl"))

# Explicit thresholds, so that the gate checks below do not depend on the defaults.
settings = TSSValiditySettings(
    max_tss_standard_error_kbt=0.5, fisher_min_eigenvalue_tolerance=1e-8,
    replay_tss_jackknife_blocks=10)

struct FakeMBARStateSpace
    n_states::Int
end

Molly.n_states(state_space::FakeMBARStateSpace) = state_space.n_states

@testset "window-mixture MBAR uses every replay frame" begin
    estimators = [
        (; state_indices=[1, 2], f=[0.0, 0.2], log_dens=log.([0.6, 0.4])),
        (; state_indices=[2, 3], f=[-0.1, 0.1], log_dens=log.([0.45, 0.55])),
    ]
    state = (; estimators, state_space=FakeMBARStateSpace(3))
    frames = [
        (; active_window=1),
        (; active_window=1),
        (; active_window=1),
        (; active_window=2),
        (; active_window=2),
        (; active_window=2),
    ]
    physical_u = [
        0.0 0.6 1.4
        0.2 0.4 1.1
        0.4 0.3 0.9
        0.8 0.2 0.5
        1.1 0.4 0.2
        1.4 0.7 0.0
    ]
    window_u = tss_window_mixture_reduced_potentials(state, physical_u)
    @test window_u[1, 1] ≈ -stable_logsumexp(
        estimators[1].f .+ estimators[1].log_dens .- physical_u[1, [1, 2]])

    reference = solve_window_mbar_reference(state, frames, physical_u)
    weights = mbar_target_weights(reference, physical_u)
    @test reference.convergence_residual <= 1e-8
    @test vec(sum(reference.sampled_weights; dims=1)) ≈ ones(2) atol=1e-8
    @test vec(sum(weights.weights; dims=1)) ≈ ones(3)
    @test vec(sum(weights.window_weight_mass; dims=1)) ≈ ones(3)
    @test all(>(0), weights.window_weight_mass)
    @test all(>(0), weights.ess)
    @test overlap_components(Matrix{Float64}(I, 3, 3)) == [[1], [2], [3]]
    @test_throws ArgumentError solve_window_mbar_reference(
        state, frames[1:3], physical_u[1:3, :])

    free_energies = mbar_replay_free_energies(weights; reference_state=2)
    @test free_energies.free_energies[2] == 0
    observable = replay_observable_averages(
        state, weights, collect(1.0:6.0); name=:value)
    @test length(observable.averages) == 3

    score = reshape(range(-0.3, 0.4; length=length(frames)), :, 1) .* [1.0 1.4 0.7]
    values = collect(range(0.2, 1.1; length=length(frames)))
    epsilon = 1e-6
    target(theta) = mbar_target_weights(reference, physical_u .+ theta .* score)
    plus, minus = target(epsilon), target(-epsilon)
    numeric_f = (plus.free_energies .- minus.free_energies) ./ (2epsilon)
    analytic_f = [
        dot(@view(weights.weights[:, state_i]), @view(score[:, state_i]))
        for state_i in axes(score, 2)
    ]
    @test numeric_f ≈ analytic_f rtol=1e-7 atol=1e-9
    numeric_observable = [
        (dot(@view(plus.weights[:, state_i]), values) -
         dot(@view(minus.weights[:, state_i]), values)) / (2epsilon)
        for state_i in axes(score, 2)
    ]
    analytic_observable = [
        only(weighted_observable_gradient(
            values,
            @view(score[:, state_i:state_i]),
            @view(weights.weights[:, state_i]),
        ))
        for state_i in axes(score, 2)
    ]
    @test numeric_observable ≈ analytic_observable rtol=1e-7 atol=1e-9
end

# The window free energies of a long temperature ladder span thousands of kT; the
#   solve still normalises every window's weights. A 48-state ladder (245–450 K, staggered
#   windows of four) of Gaussian enthalpies of a 887-water box (C_p,conf 13 cal/mol/K per
#   water).
@testset "window-mixture MBAR of a long temperature ladder" begin
    R = 0.00831446261815324
    T = vcat(245.15, 249.15:4:293.15, 298.15, 301.15:4:373.15, 380.0, 385.0:5:450.0)
    K = length(T)
    β = 1 ./ (R .* T)
    C = 887 * 13 * 4.184e-3                                # kJ/mol/K
    mean_h(t) = -35000.0 + C * (t - 300)
    f = cumsum([0.0; [(β[k] - β[k - 1]) * (mean_h(T[k]) + mean_h(T[k - 1])) / 2 for k in 2:K]])
    windows = vcat([[1, 2]], [collect(i:i + 3) for i in 1:2:K - 3], [[K - 1, K]])
    estimators = [(; state_indices=w, f=f[w] .- f[first(w)],
                     log_dens=fill(-log(length(w)), length(w))) for w in windows]
    rng = Xoshiro(68)
    sampled = [(w, rand(rng, windows[w])) for w in rand(rng, eachindex(windows), 12000)]
    h = [mean_h(T[k]) + sqrt(R * T[k]^2 * C) * randn(rng) for (_, k) in sampled]
    frames = [(; active_window=w) for (w, _) in sampled]
    physical_u = [β[k] * x for x in h, k in 1:K]
    state = (; estimators, state_space=FakeMBARStateSpace(K))
    reference = solve_window_mbar_reference(state, frames, physical_u)
    @test reference.convergence_residual <= 1e-8
    @test maximum(abs, vec(sum(reference.sampled_weights; dims=1)) .- 1) <= 1e-8
end

@testset "vector observable gradients" begin
    values = [[1.0, 2.0], [3.0, 5.0], [2.0, 4.0]]
    gradients = [0.1 0.2; 0.3 0.5; 0.4 0.7]
    weights = [0.2, 0.3, 0.5]
    vector_gradient = weighted_observable_gradient(values, gradients, weights)
    for component in eachindex(first(values))
        scalar_gradient = weighted_observable_gradient(
            getindex.(values, component), gradients, weights)
        @test getindex.(vector_gradient, component) ≈ scalar_gradient
    end

    energies = -log.(weights)
    average(theta) = let
        candidate_weights = exp.(-(energies .+ gradients * theta))
        candidate_weights ./= sum(candidate_weights)
        sum(candidate_weights[i] .* values[i] for i in eachindex(values))
    end
    epsilon = 1e-6
    for param_i in axes(gradients, 2)
        step = zeros(size(gradients, 2))
        step[param_i] = epsilon
        numeric = (average(step) - average(-step)) / (2epsilon)
        @test vector_gradient[param_i] ≈ numeric rtol=1e-8 atol=1e-10
    end

    local_weights = LocalReplayWeights(
        1, [1], collect(eachindex(weights)), reshape(log.(weights), :, 1),
        reshape(weights, :, 1), [kish_ess(weights)])
    cache = LocalReplayGradientCache(1, [1], collect(eachindex(weights)), [zeros(3, 2)])
    direct = reshape([
        [1.0, 0.0], [0.0, 1.0],
        [2.0, 0.0], [0.0, 2.0],
        [3.0, 0.0], [0.0, 3.0],
    ], 3, 2)
    combined = local_replay_observable_gradients(
        local_weights, values, cache; direct_gradients=direct)
    @test combined[1, 1] ≈ sum(weights .* [direct[i, 1] for i in eachindex(weights)])
    @test combined[1, 2] ≈ sum(weights .* [direct[i, 2] for i in eachindex(weights)])
    scalar_values = [1.0, 2.0, 3.0]
    covariance = local_replay_observable_gradients(
        local_weights, scalar_values, cache)
    scaled = local_replay_observable_gradients(
        local_weights, scalar_values, cache;
        direct_gradients=ReducedPotentialDirectGradientScales([0.5]))
    for param_i in axes(scaled, 2)
        @test scaled[1, param_i] ≈ covariance[1, param_i] +
              0.5dot(weights, @view(cache.state_gradients[1][:, param_i]))
    end
end

struct FakeReplayState
    estimators::Vector{Nothing}
end

struct FakeReplaySummary{F, C}
    frames::F
    parity_free_energy_comparison::C
end

Xisto.split_summary(::FakeReplayState, summary::FakeReplaySummary, idxs; kwargs...) = summary

@testset "readiness gate and replay/TSS parity diagnostic" begin
    @test tss_readiness_diagnostics([0.0, 0.4], settings).accepted
    readiness = tss_readiness_diagnostics([0.0, 0.6], settings)
    @test !readiness.accepted
    @test readiness.status == :inconclusive

    # The parity diagnostic reports the point value, its delete-block jackknife SE and the
    #   upper bound; it has no threshold and no verdict.
    replicates = [0.94, 1.13, 1.0, 1.07, 0.98, 1.09, 1.02, 1.05, 0.97, 1.08]
    parity = replay_tss_interval_diagnostics("leg", 1.035, replicates)
    mean = sum(replicates) / 10
    @test parity.standard_error_kbt ≈ sqrt(9 / 10 * sum(abs2, replicates .- mean))
    @test parity.upper_bound_kbt ≈ 1.035 + 2.262 * parity.standard_error_kbt rtol=1e-4
    @test (parity.n_blocks, parity.uncertainty_reason) == (10, :estimated)
    # The bound's t quantile follows the block count (3.182 for 3 degrees of freedom).
    four = replay_tss_interval_diagnostics("leg", 1.0, [0.9, 1.1, 1.0, 1.2])
    @test four.upper_bound_kbt ≈ 1.0 + 3.182 * four.standard_error_kbt rtol=1e-4
    # The removed parity settings are refused, not ignored.
    @test_throws MethodError TSSValiditySettings(max_replay_tss_error_kbt=1.0)
    @test_throws MethodError TSSValiditySettings(replay_tss_confidence_multiplier=2.262)
    @test_throws MethodError ReplayTrustRegion(parity_tolerance_kT=1.0)
    @test_throws MethodError ReplayTrustRegion(parity_confidence_multiplier=2.262)

    # A jackknife block that misses a window, and too few frames for the blocks.
    state = FakeReplayState(fill(nothing, 4))
    windows = [1, 1, 3, 3, 2, 2, 4, 4, 1, 3, 4, 1, 3, 4, 1, 3, 4, 1, 3, 4]
    summary = FakeReplaySummary(
        [(; active_window=window) for window in windows],
        TSSReplayFreeEnergyComparison([1], [0.0], [0.633], [-0.633], 0.633),
    )
    missing_block = replay_tss_diagnostics(state, summary, settings)
    @test missing_block.max_abs_difference_kbt == 0.633
    @test missing_block.uncertainty_reason == :delete_block_missing_window
    @test isinf(missing_block.upper_bound_kbt)

    too_short = FakeReplaySummary(summary.frames[1:9], summary.parity_free_energy_comparison)
    insufficient = replay_tss_diagnostics(state, too_short, settings)
    @test insufficient.uncertainty_reason == :insufficient_frames
end

@testset "replay window coverage gate" begin
    state = (; estimators=fill(nothing, 4))
    frames = [
        (; active_window=1),
        (; active_window=3),
        (; active_window=3),
        (; active_window=4),
    ]
    @test tss_replay_window_counts(state, frames) == [1, 0, 2, 1]
    @test missing_tss_replay_windows(state, frames) == [2]
end

# A fresh epoch injects the proposed parameters into copies of the template λ states (the
#   masses, with their hydrogen mass repartitioning, are kept), and the TSS state built on
#   them starts from the initial free energies, without any earlier bias.
@testset "fresh epoch: injected parameters and an unbiased TSS state" begin
    ff = ethanol_force_field()
    sys = base_tss_system(VACUUM_PDB, Array; ff, float_type=FT, is_vacuum=true)
    integrator, _ = tss_integrators(;
        dt=DT, temperature=T0, pressure=P0, float_type=FT, is_vacuum=true, boundary=sys.boundary)
    source_states = alchemical_tss_states(
        sys, ETHANOL_ATOMS, integrator, Array; lambda_schedule=LAMBDA_SCHEDULE)
    source_ctx = molly_gradient_context(source_states; ff, gradient_float_type=Float64)
    proposed = copy(source_ctx.params)
    charge_i = atom_parameter_indices(
        source_ctx.params, first(source_ctx.thermo_states).system).charge[first(ETHANOL_ATOMS)]
    proposed[charge_i] += 0.01

    ensemble = ethanol_ensemble(source_states, :vacuum)
    names = filter(name -> !endswith(name, "_mass"), active_parameter_names(source_ctx))
    states, injected = injected_thermo_states(ensemble, proposed; parameter_names=names)
    @test injected == names
    @test validate_thermo_state_parameters(states, proposed; parameter_names=injected)

    masses(ts) = getfield.(Molly.from_device(ts.system.atoms), :mass)
    @test all(((ts, source),) -> masses(ts) == masses(source), zip(states, source_states))
    # The base has hydrogen mass repartitioning: hydrogens above their atom type's mass.
    @test any(((m, data),) -> data.element == "H" && m > ff.atom_types[data.atom_type].mass,
              zip(masses(first(states)), Molly.from_device(sys.atoms_data)))
    @test all(ts -> validate_constraint_masses(ts.system), states)

    initial_f = FT.(0:(length(LAMBDA_SCHEDULE) - 1))
    state = TSSState(states; graph=ensemble.graph, initial_f, ensemble.tss_kwargs...)
    @test state.iteration == 0
    for (window, estimator) in zip(state.windows, state.estimators)
        @test estimator.iteration == 0
        @test Molly.tss_recent_count(estimator) == 0
        @test estimator.f == initial_f[window.state_indices] .- initial_f[first(window.state_indices)]
    end
end

@testset "Fisher PSD gate" begin
    @test fisher_validity_diagnostics([1.0 0.0; 0.0 2.0], settings).accepted
    matrix = [1.0 0.0; 0.0 2.0]
    estimate = TSSFisherEstimate{Float64,Int}(
        matrix, TSSStateFisherMoment{Float64,Int}[], matrix, zeros(2, 2),
        TSSFisherDiagnostics(1.0, 1.0, [1.0], 1.0, 2.0))
    @test fisher_validity_diagnostics(estimate, settings).accepted
    @test fisher_validity_diagnostics([1.0 0.0; 0.0 -1e-10], settings).accepted
    @test !fisher_validity_diagnostics([1.0 0.0; 0.0 -1e-3], settings).accepted
end

@testset "logger values align to replay frames" begin
    frames = [
        (; replica_index=1),
        (; replica_index=2),
        (; replica_index=1),
    ]
    values = replay_logger_values([[10, 30], [20]], :temperature, frames)
    @test values == [10, 20, 30]
    @test_throws ErrorException replay_logger_values([[10], [20]], :temperature, frames)
end

@testset "line-searched optimizer delta acceptance" begin
    targets = OptimisationTargets(
        [1.0],
        reshape([1.0], 1, 1),
        [0.0],
        [1.0],
    )
    fisher = reshape([1.0], 1, 1)
    accepted = optimiser_step_from_delta(
        [0.0],
        targets,
        fisher,
        [-0.1];
        proposed_loss=0.4,
    )
    @test accepted.acceptance.accepted
    @test accepted.proposed_params ≈ [-0.1]

    # The MSE loss is 1: a predicted increase rejects the step.
    rejected = optimiser_step_from_delta(
        [0.0],
        targets,
        fisher,
        [-0.1];
        proposed_loss=1.2,
    )
    @test !rejected.acceptance.accepted
    @test rejected.acceptance.reason == :loss_increase

    # Nonfinite results, failed support and candidate constraints also reject.
    @test optimiser_step_from_delta(
        [0.0], targets, fisher, [-0.1];
        proposed_loss=NaN).acceptance.reason == :nonfinite_proposed_loss
    low_support = SupportDiagnostics(accepted=false, reason=:low_target_ess)
    @test optimiser_step_from_delta(
        [0.0], targets, fisher, [-0.1];
        support=low_support, proposed_loss=0.6).acceptance.reason == :low_target_ess
    @test optimiser_step_from_delta(
        [0.0], targets, fisher, [-0.1]; proposed_loss=0.6,
        candidate_constraint=AcceptanceDecision(false, :empirical_step_kl_exceeded)
    ).acceptance.reason == :empirical_step_kl_exceeded
end

@testset "tolerance-normalized target MSE and Jacobian" begin
    values = [1.01, 0.98]
    gradients = [2.0 1.0; -1.0 3.0]
    mixed_targets = OptimisationTargets(
        Real[Float32(1), 2.0], Float32[1 0; 0 1],
        Real[0.0, 0.0], Real[1.0, 1.0]; weights=Real[1.0, 1.0])
    @test mixed_targets isa OptimisationTargets{Float64}
    @test objective(mixed_targets).loss ≈ 2.5

    targets = OptimisationTargets(
        values,
        gradients,
        [1.0, 1.0],
        [0.001, 0.1];
        weights=[1.0, 3.0],
    )
    eval = objective(targets)

    @test eval.loss ≈ 25.03
    @test eval.gradient ≈ [10003.0, 4991.0]
    @test eval.residuals ≈ [10.0, -0.2]
    @test target_loss_for_values(values, targets) ≈ eval.loss

    parameter_jacobian = [1.0 0.5; -2.0 3.0]
    latent_targets = OptimisationTargets(
        values,
        gradients * parameter_jacobian,
        [1.0, 1.0],
        [0.001, 0.1];
        weights=[1.0, 3.0],
    )
    latent_eval = objective(latent_targets)
    @test latent_eval.gradient ≈ parameter_jacobian' * eval.gradient

    epsilon = 1e-6
    numeric = map(axes(gradients, 2)) do j
        step = zeros(size(gradients, 2))
        step[j] = epsilon
        plus = target_loss_for_values(values + gradients * step, targets)
        minus = target_loss_for_values(values - gradients * step, targets)
        (plus - minus) / (2 * epsilon)
    end
    @test eval.gradient ≈ numeric rtol=1e-8 atol=1e-10

    changed_tolerances = OptimisationTargets(
        values, gradients, [1.0, 1.0], [1.0, 10.0]; weights=[1.0, 3.0])
    changed_eval = objective(changed_tolerances)
    @test changed_eval.loss != eval.loss
    @test changed_eval.gradient != eval.gradient

    scaled_targets = OptimisationTargets(
        1000values, 1000gradients, 1000 .* [1.0, 1.0], 1000 .* [0.001, 0.1];
        weights=[1.0, 3.0])
    scaled_eval = objective(scaled_targets)
    @test scaled_eval.loss ≈ eval.loss
    @test scaled_eval.gradient ≈ eval.gradient

    family_targets = OptimisationTargets(
        [2.0, 2.0, 2.0], ones(3, 1), zeros(3), ones(3);
        weights=[1.0, 1.0, 1.0], families=[:density, :rdf, :rdf],
        family_weights=[1.0, 1.0, 1.0])
    @test effective_target_weights(family_targets) ≈ [0.5, 0.25, 0.25]
    @test objective(family_targets).loss ≈ 4.0
    weighted_family_targets = OptimisationTargets(
        [1.0, 2.0, 2.0], ones(3, 1), zeros(3), ones(3);
        families=[:density, :rdf, :rdf], family_weights=[3.0, 1.0, 1.0])
    @test effective_target_weights(weighted_family_targets) ≈ [0.75, 0.125, 0.125]
    @test objective(weighted_family_targets).loss ≈ 1.75

    zero_weight_targets = OptimisationTargets(
        values, gradients, [1.0, 1.0], [1.0, 1.0]; weights=zeros(2))
    @test_throws ArgumentError objective(zero_weight_targets)
end

@testset "line search applies informed near-boundary retries exactly" begin
    targets = OptimisationTargets([1.0], reshape([1.0], 1, 1), [0.0], [1.0])
    scales = Float64[]
    calls = Ref(0)
    factor = 0.99724
    step, _ = line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(),
        proposed -> begin
            calls[] += 1
            accepted = calls[] > 1
            (; values=[0.0], support=SupportDiagnostics(), candidate=copy(proposed),
               constraint=AcceptanceDecision(
                   accepted, accepted ? :accepted : :empirical_step_kl_exceeded),
               retry_scale_factor=accepted ? nothing : factor)
        end;
        max_trials=2,
        trial_callback=(; scale, kwargs...) -> push!(scales, scale),
    )
    @test step.acceptance.accepted
    @test scales ≈ [1.0, factor]

    @test_throws ArgumentError line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(),
        _ -> (; values=[0.0], support=SupportDiagnostics(), candidate=nothing,
              constraint=AcceptanceDecision(false, :empirical_step_kl_exceeded),
              retry_scale_factor=1.0);
        max_trials=1,
    )
end

@testset "line search backtracks across replay support boundary" begin
    targets = OptimisationTargets([1.0], reshape([1.0], 1, 1), [0.0], [1.0])
    fisher = reshape([1.0], 1, 1)
    calls = Ref(0)
    step, _ = line_search_step(
        [0.0], targets, fisher, [-0.1], OptimiserSettings(),
        _ -> begin
            calls[] += 1
            support = calls[] == 1 ?
                SupportDiagnostics(accepted=false, reason=:target_ess_retention) :
                SupportDiagnostics(accepted=true, reason=:sufficient_ess)
            return 0.4, support, (;)
        end;
        max_trials=2,
    )
    @test calls[] == 2
    @test step.acceptance.accepted
    @test only(step.delta) ≈ -0.05
end

mutable struct FakeReplicaSystem
    velocities::Vector{Float64}
end

struct FakeReplicaState
    active_idx::Int
    active_sys::FakeReplicaSystem
end

fake_replica(active_idx, active_window, velocity) =
    (; active_state=FakeReplicaState(active_idx, FakeReplicaSystem([velocity])),
      active_window)

# The replicas carried into a stage with another replica count: fewer keep every window,
#   more copy the existing ones (randomised) and balance the windows.
@testset "resized replica seeds preserve coverage and randomize duplicates" begin
    sim = (; replicas=[
        fake_replica(1, 1, 1.0),
        fake_replica(2, 1, 2.0),
        fake_replica(3, 2, 3.0),
        fake_replica(4, 3, 4.0),
    ])
    shrunk = resized_replica_seed_kwargs(
        sim, 3; rng=MersenneTwister(11), temperature=T0,
        randomize_duplicate_fn=(active_state, rng, temperature) -> active_state)
    @test shrunk.n_replicas == 3
    @test sort(shrunk.first_windows) == [1, 2, 3]
    @test all(in(((1, 1), (2, 1), (3, 2), (4, 3))), zip(shrunk.first_states, shrunk.first_windows))

    originals = (; replicas=[
        fake_replica(5, 1, 5.0),
        fake_replica(6, 2, 6.0),
    ])
    grown = resized_replica_seed_kwargs(
        originals, 4; rng=MersenneTwister(12), temperature=T0,
        randomize_duplicate_fn=(active_state, rng, temperature) -> begin
            active_state.active_sys.velocities .*= -1
            active_state
        end,
    )
    @test grown.n_replicas == 4
    @test sort(grown.first_windows) == [1, 1, 2, 2]
    @test grown.replica_active_states[1] === originals.replicas[1].active_state
    @test grown.replica_active_states[2] === originals.replicas[2].active_state
    @test all(state -> state.active_sys.velocities[1] < 0,
              grown.replica_active_states[3:4])
    @test originals.replicas[1].active_state.active_sys.velocities == [5.0]
    @test originals.replicas[2].active_state.active_sys.velocities == [6.0]
end
