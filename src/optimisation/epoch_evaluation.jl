"""Require aligned named collections at the Xisto boundary."""
function aligned_legs(named...)
    isempty(named) && throw(ArgumentError("at least one named leg is required"))
    leg_ids = keys(first(named))
    isempty(leg_ids) && throw(ArgumentError("at least one named leg is required"))
    for value in named[2:end]
        keys(value) == leg_ids || throw(ArgumentError(
            "states, simulations, and parameter contexts must have identical ordered keys"))
    end
    return leg_ids
end

named_map(f, nt::NamedTuple) = NamedTuple{keys(nt)}(map(f, keys(nt), values(nt)))

"""The entries `legs` of a named collection, in that order."""
select_legs(nt::NamedTuple, legs) = NamedTuple{Tuple(legs)}(map(leg -> getproperty(nt, leg), Tuple(legs)))

"""Predeclared leg and physical-state weights for an extended-ensemble KL."""
struct ExtendedEnsembleKLPolicy
    leg_weights::Dict{Symbol,Float64}
    state_weights::Dict{Symbol,Vector{Float64}}
end

ExtendedEnsembleKLPolicy(; leg_weights=Dict{Symbol,Float64}(),
                         state_weights=Dict{Symbol,Vector{Float64}}()) =
    ExtendedEnsembleKLPolicy(
        Dict(Symbol(k) => Float64(v) for (k, v) in pairs(leg_weights)),
        Dict(Symbol(k) => Float64.(v) for (k, v) in pairs(state_weights)))

function normalized_configured_weights(keys_, configured, label)
    values = isempty(configured) ? fill(inv(length(keys_)), length(keys_)) :
        [get(configured, Symbol(key), NaN) for key in keys_]
    all(value -> isfinite(value) && value >= 0, values) && sum(values) > 0 ||
        throw(ArgumentError("$label weights must cover all entries with finite non-negative values"))
    return values ./ sum(values)
end

function tss_design_state_weights(state, target_states, policy, leg)
    gamma = haskey(policy.state_weights, leg) ? policy.state_weights[leg] :
        typed_reported_tss_free_energy_components(
            state, [copy(estimator.f) for estimator in state.estimators]).reported_gamma
    length(gamma) == n_states(state.state_space) ||
        throw(ArgumentError("KL state weights for $leg must match its thermodynamic ladder"))
    selected = Float64[gamma[state_i] for state_i in target_states]
    all(value -> isfinite(value) && value >= 0, selected) && sum(selected) > 0 ||
        throw(ArgumentError("KL state weights for $leg are invalid"))
    return selected ./ sum(selected)
end

function fisher_estimate_metric(estimate, leg, local_names, parameter_names;
                                leg_weight=1.0,
                                state_weights=getfield.(estimate.state_moments, :weight))
    length(state_weights) == length(estimate.state_moments) ||
        throw(ArgumentError("state weights must match Fisher state moments"))
    normalized = Float64.(state_weights) ./ sum(state_weights)
    n_params = length(parameter_names)
    fisher = zeros(Float64, n_params, n_params)
    conditions = ConditionalFisherConstraint{Float64}[]
    for (state_i, moment) in pairs(estimate.state_moments)
        aligned = align_matrix_by_name(moment.fisher, local_names, parameter_names)
        weight = Float64(leg_weight) * normalized[state_i]
        fisher .+= weight .* aligned
        push!(conditions, ConditionalFisherConstraint(
            Symbol(leg), Int(moment.state), weight, Float64.(aligned)))
    end
    frozen = Float64(leg_weight) .* align_matrix_by_name(
        estimate.frozen_bias_fisher, local_names, parameter_names)
    between = Float64(leg_weight) .* align_matrix_by_name(
        estimate.between_state_fisher, local_names, parameter_names)
    return ConditionalKLMetric(
        Matrix(Symmetric(fisher)), conditions,
        Matrix(Symmetric(frozen)), Matrix(Symmetric(between)))
end

function named_conditional_kl_metric(states, summaries, parameter_names;
                                     policy=ExtendedEnsembleKLPolicy())
    legs = collect(keys(states))
    leg_weights = normalized_configured_weights(legs, policy.leg_weights, "KL leg")
    n_params = length(parameter_names)
    fisher = zeros(Float64, n_params, n_params)
    frozen = zeros(Float64, n_params, n_params)
    between = zeros(Float64, n_params, n_params)
    conditions = ConditionalFisherConstraint{Float64}[]
    estimates = Dict{Symbol,Any}()
    for (leg_i, leg) in pairs(legs)
        summary = getproperty(summaries, leg)
        estimate = tss_candidate_fisher(getproperty(states, leg), summary)
        estimates[leg] = estimate
        local_names = summary.free_energy_gradients.param_names
        state_ids = getfield.(estimate.state_moments, :state)
        state_weights = tss_design_state_weights(
            getproperty(states, leg), state_ids, policy, leg)
        leg_weight = leg_weights[leg_i]
        leg_metric = fisher_estimate_metric(
            estimate, leg, local_names, parameter_names; leg_weight, state_weights)
        fisher .+= leg_metric.fisher
        append!(conditions, leg_metric.conditions)
        frozen .+= leg_metric.frozen_bias_fisher
        between .+= leg_metric.between_state_fisher
    end
    metric = ConditionalKLMetric(
        Matrix(Symmetric(fisher)), conditions,
        Matrix(Symmetric(frozen)), Matrix(Symmetric(between)))
    return (; metric, estimates, leg_weights=Dict(zip(Symbol.(legs), leg_weights)))
end

"""Candidate-to-reference conditional KL for every named leg and state."""
function named_mbar_weight_kl(reference, candidate;
                              states=nothing,
                              policy=ExtendedEnsembleKLPolicy())
    limiting = nothing
    average = 0.0
    legs = collect(keys(reference))
    leg_weights = normalized_configured_weights(legs, policy.leg_weights, "KL leg")
    for (leg_i, leg) in pairs(legs)
        reference_weights = getproperty(reference, leg).weights
        candidate_weights = getproperty(candidate, leg).weights
        reference_weights isa MBARReplayWeights || continue
        candidate_weights isa MBARReplayWeights || continue
        diagnostic = mbar_weight_kl_diagnostics(reference_weights, candidate_weights)
        state_weights = isnothing(states) ? fill(inv(length(diagnostic.values)),
                                                  length(diagnostic.values)) :
            tss_design_state_weights(
                getproperty(states, leg), candidate_weights.target_states, policy, leg)
        for state_i in eachindex(diagnostic.values)
            value = diagnostic.values[state_i]
            average += leg_weights[leg_i] * state_weights[state_i] * value
            if isnothing(limiting) || isless(limiting.maximum, value)
                limiting = (; maximum=value, leg,
                            state=candidate_weights.target_states[state_i])
            end
        end
    end
    isnothing(limiting) && return nothing
    return (; limiting.maximum, limiting.leg, limiting.state, average)
end

"""Original active parameter values, deduplicated by global Molly name."""
function active_parameter_reference(contexts)
    reference = Dict{String,Float64}()
    for context in values(contexts)
        for (name, value) in zip(
                active_parameter_names(context),
                values(context.params)[context.active_indices])
            converted = Float64(value)
            if haskey(reference, name) &&
               !isapprox(reference[name], converted; rtol=1e-8, atol=1e-10)
                throw(ArgumentError(
                    "initial parameter $(name) differs across thermodynamic legs"))
            end
            reference[name] = converted
        end
    end
    return reference
end

vector_cosine(a, b) = begin
    denominator = norm(a) * norm(b)
    denominator > 0 ? dot(a, b) / denominator : NaN
end

function target_subset(targets::OptimisationTargets, indices)
    return OptimisationTargets(
        targets.values[indices], targets.gradients[indices, :],
        targets.references[indices], targets.tolerances[indices];
        weights=targets.weights[indices], labels=targets.labels[indices],
        families=targets.families[indices],
        family_weights=targets.family_weights[indices])
end

"""Default `minimum_fraction` of `archive_reachability` (advisory)."""
const ARCHIVE_REACHABILITY_MIN = 0.8

function local_reachability_fraction(targets::OptimisationTargets)
    residual = (targets.references .- targets.values) ./ targets.tolerances
    norm_residual = norm(residual)
    norm_residual == 0 && return 1.0
    jacobian = targets.gradients ./ targets.tolerances
    return clamp(norm(jacobian * (jacobian \ residual))^2 / norm_residual^2, 0.0, 1.0)
end

"""
Report-only archive reachability of a checkpoint: the fraction
`local_reachability_fraction` of each target family and of all families
(`:combined`) from the physical `targets`, flagged low below
`minimum_fraction`.
"""
function archive_reachability(targets::OptimisationTargets;
                              minimum_fraction=ARCHIVE_REACHABILITY_MIN)
    row(scope, subset) = begin
        fraction = local_reachability_fraction(subset)
        (; scope, reachability=fraction, low_reachability=fraction < minimum_fraction)
    end
    rows = [row(family, target_subset(targets, findall(==(family), targets.families)))
            for family in unique(targets.families)]
    push!(rows, row(:combined, targets))
    return (; rows, minimum_fraction)
end

function replay_context_maps(contexts, parameter_training, charge_state;
                             regularization_reference=nothing)
    # Every selection check runs on the union of the legs' parameters.
    fit_parameter_selection(parameter_training, contexts)
    charge_states = charge_state isa AbstractDict ? charge_state : Dict{Symbol,Any}()
    maps = Dict{Symbol,Any}()
    for leg in keys(contexts)
        context = getproperty(contexts, leg)
        maps[leg] = latent_parameter_map(
            context,
            parameter_training;
            charge_state=get(charge_states, leg, nothing),
            regularization_reference,
        )
    end
    return MultiLegParameterMap(collect(keys(contexts)), maps)
end

delete_block_standard_error(values) = begin
    n = length(values)
    n >= 2 || return Inf
    center = sum(values) / n
    sqrt((n - 1) / n * sum(abs2, values .- center))
end

"""
The delete-block subsets of an archive, for every one of its `n_blocks` replica-stratified
blocks: `(; keep, split)` with the kept frame indices and the `split_summary` (an MBAR
solve) of each leg. Returns `(; blocks, status)`; on `:insufficient_frames` or
`:delete_block_missing_window` the blocks before the failing one. Computing them once lets
every jackknife of the same archive reuse them (`delete_block_replicates(...; splits)`).
"""
function delete_block_splits(states, summaries, n_blocks)
    blocks = NamedTuple[]
    leg_blocks = NamedTuple{keys(states)}(map(keys(states)) do leg
        replica_stratified_blocks(getproperty(summaries, leg).frames, n_blocks)
    end)
    any(isnothing, values(leg_blocks)) && return (; blocks, status=:insufficient_frames)
    for block_i in 1:n_blocks
        keep = named_map((leg, blocks) -> setdiff(
            eachindex(getproperty(summaries, leg).frames), blocks[block_i]), leg_blocks)
        all(leg -> isempty(missing_tss_replay_windows(
                getproperty(states, leg),
                getproperty(summaries, leg).frames[getproperty(keep, leg)])),
            keys(states)) || return (; blocks, status=:delete_block_missing_window)
        split = named_map((leg, leg_keep) -> split_summary(
            getproperty(states, leg), getproperty(summaries, leg), leg_keep), keep)
        push!(blocks, (; keep, split))
    end
    return (; blocks, status=:estimated)
end

"""
Delete-block jackknife replicates over every leg of an archive. For each of the
`n_blocks` replica-stratified blocks, `replicate(keep, split)` gets the kept frame
indices and the `split_summary` of each leg (from `splits`, the `delete_block_splits` of
the same `summaries`, if given). Returns `(replicates, status)`; on
`:insufficient_frames`, `:delete_block_missing_window` or `:non_finite_replicate`
(`replicate` returned `nothing`) the replicates completed so far are returned.
"""
function delete_block_replicates(replicate, states, summaries, n_blocks; splits=nothing)
    splits = isnothing(splits) ? delete_block_splits(states, summaries, n_blocks) : splits
    replicates = Any[]
    for (; keep, split) in splits.blocks
        value = replicate(keep, split)
        isnothing(value) && return replicates, :non_finite_replicate
        push!(replicates, value)
    end
    return replicates, splits.status
end

"""
Loss and delete-block uncertainty estimated directly from one fresh archive, with the
target values and their per-entry delete-block standard errors (report only; they do not
enter the loss) and the loss's `noise_floor`: the loss at residuals `SE_i / scale_i`, which
is what those errors add to the loss on average (`Σ c_i (SE_i / scale_i)²` for an MSE loss).
"""
function fresh_archive_loss_diagnostics(states, summaries, set::TargetSet, validity_settings;
                                        splits=nothing)
    full_values = target_set_values(set, states, summaries)
    loss = training_values_loss(set, full_values)
    # Full-objective per-family losses (report only); they sum to `loss`.
    family_losses = something(
        monitoring_family_losses(set, full_values), Dict{Symbol,Float64}())
    n_blocks = validity_settings.replay_tss_jackknife_blocks
    results, status = delete_block_replicates(states, summaries, n_blocks; splits) do _, split
        split_values = target_set_values(set, states, split)
        (; values=split_values, loss=training_values_loss(set, split_values),
           family_losses=something(monitoring_family_losses(set, split_values),
                                   Dict{Symbol,Float64}()))
    end
    replicates = Float64[result.loss for result in results]
    family_replicates = Dict{Symbol,Float64}[result.family_losses for result in results]
    status == :estimated || return (;
        loss, standard_error=Inf, n_blocks=length(replicates),
        requested_n_blocks=n_blocks, replicates, status, family_losses,
        family_standard_errors=Dict(family => Inf for family in keys(family_losses)),
        family_replicates, values=full_values,
        standard_errors=fill(Inf, length(full_values)), noise_floor=Inf)
    family_standard_errors = Dict(
        family => delete_block_standard_error(
            [get(replicate, family, NaN) for replicate in family_replicates])
        for family in keys(family_losses))
    standard_errors = [delete_block_standard_error([result.values[i] for result in results])
                       for i in eachindex(full_values)]
    return (; loss, standard_error=delete_block_standard_error(replicates),
            n_blocks, requested_n_blocks=n_blocks, replicates, status=:estimated,
            family_losses, family_standard_errors, family_replicates, values=full_values,
            standard_errors,
            noise_floor=training_values_loss(set, set.references .+ standard_errors))
end

"""
The delete-block subsets of two disjoint sets of legs of one archive, block by block (as
one `delete_block_splits` of all of them); estimated only when both are.
"""
function merged_block_splits(a, b)
    blocks = [(; keep=merge(x.keep, y.keep), split=merge(x.split, y.split))
              for (x, y) in zip(a.blocks, b.blocks)]
    return (; blocks, status=a.status == :estimated ? b.status : a.status)
end

"""Assess archive validity and direction readiness."""
function checkpoint_assessment(evaluation_valid, direction_ready)
    return (;
        evaluation_valid,
        evaluation_accepted=evaluation_valid,
        direction_ready,
        optimisation_ready=evaluation_valid && direction_ready,
    )
end

"""
Whether a checkpoint's archives are valid: the split checks and every leg's ESS floors
pass. The legs' replay/TSS parity (`diagnostic.parity`) is report only and never read here.
"""
checkpoint_evaluation_valid(diagnostics, split) = split.accepted && all(
    diagnostic -> diagnostic.ess.accepted, values(diagnostics))

checkpoint_fisher_valid(diagnostics) =
    all(diagnostic -> diagnostic.fisher.accepted, values(diagnostics))

"""
Candidate summaries restricted to the `keep` frames of each leg, reweighted with
the MBAR reference of the matching parent subset `split`. Stored candidate
energies and observables are reused, so nothing is recomputed per frame.
"""
function candidate_subset_summaries(states, split, candidate, contexts,
                                    candidate_parameters, keep; candidate_batch_size)
    return NamedTuple{keys(states)}(map(keys(states)) do leg
        candidate_summary = getproperty(candidate, leg)
        leg_keep = getproperty(keep, leg)
        source = (:replay_cache in keys(candidate_summary) &&
                  !isnothing(candidate_summary.replay_cache)) ?
            subset_replay_cache(candidate_summary.replay_cache, leg_keep) :
            candidate_summary.frames[leg_keep]
        observable_values = NamedTuple{keys(candidate_summary.observable_values)}(
            map(keys(candidate_summary.observable_values)) do name
                getproperty(candidate_summary.observable_values, name)[leg_keep]
            end)
        summarize_candidate_tss_replay_frames(
            getproperty(states, leg), source, getproperty(contexts, leg),
            getproperty(candidate_parameters, leg);
            observable_values,
            observable_sources=candidate_summary.observable_sources,
            mbar_reference=getproperty(split, leg).mbar_reference,
            required_target_states=candidate_summary.required_target_states,
            candidate_parallel=false,
            candidate_batch_size,
            physical_reduced_potentials=
                @view(candidate_summary.physical_reduced_potentials[leg_keep, :]),
            recompute_observables=false)
    end)
end

function named_ess_baselines(states, summaries)
    return NamedTuple{keys(states)}(map(keys(states)) do leg
        state, summary = getproperty(states, leg), getproperty(summaries, leg)
        summary.weights isa MBARReplayWeights ?
            mbar_ess_snapshot(state, summary) : nothing
    end)
end

function named_support_diagnostics(states, summaries, settings; baselines=nothing)
    legs = NamedTuple{keys(states)}(map(keys(states)) do leg
        state, summary = getproperty(states, leg), getproperty(summaries, leg)
        baseline = isnothing(baselines) ? nothing : getproperty(baselines, leg)
        ess_diagnostics(state, summary, settings; baseline, label="$(leg) proposed")
    end)
    accepted = all(d -> d.accepted, values(legs))
    ratios = [d.min_target_ess_ratio for d in values(legs)
              if !isnothing(d.min_target_ess_ratio)]
    min_ess = [d.min_target_ess for d in values(legs) if !isnothing(d.min_target_ess)]
    retentions = [
        d.min_target_ess_retention for d in values(legs)
        if !isnothing(d.min_target_ess_retention)
    ]
    candidate_ess = [d.candidate_ess for d in values(legs) if !isnothing(d.candidate_ess)]
    candidate_retentions = [
        d.candidate_ess_retention for d in values(legs)
        if !isnothing(d.candidate_ess_retention)
    ]
    max_weights = [d.max_weight for d in values(legs) if !isnothing(d.max_weight)]
    return (; legs, support_passed=accepted,
            min_ess_ratio=isempty(ratios) ? nothing : minimum(ratios),
            min_ess=isempty(min_ess) ? nothing : minimum(min_ess),
            min_ess_retention=isempty(retentions) ? nothing : minimum(retentions),
            candidate_ess=isempty(candidate_ess) ? nothing : minimum(candidate_ess),
            candidate_ess_retention=isempty(candidate_retentions) ? nothing :
                minimum(candidate_retentions),
            max_weight=isempty(max_weights) ? nothing : maximum(max_weights),
            support_reason=accepted ? :sufficient_ess :
                Symbol(join(string.(unique(ess_reason.(values(legs)))), "+")))
end

"""Terminal lines for a stage-1 equilibration report; nothing here acts on it."""
function log_equilibration_report(report; label="")
    for replica in report.replicas
        terminal_info(
            "Equilibration cut", isempty(label) ? "" : " ($label)", " (", report.mode,
            ", no frames removed): ", replica.leg, " replica ", replica.replica,
            " | t0=", replica.t0, "/", replica.n_frames, " frames",
            isnothing(replica.t0_ns) ? "" : " ($(terminal_value(replica.t0_ns)) ns)",
            " | controlling=", something(replica.controlling_series, "none"),
            " | delta=", terminal_value(replica.delta), " (", replica.delta_source,
            replica.delta_extrapolated ? ", extrapolated" : "", ")")
        replica.would_be_not_equilibrated && terminal_warning(
            "Equilibration report: ", replica.leg, " replica ", replica.replica,
            " would not be equilibrated (cut ", replica.t0, "/", replica.n_frames,
            " frames, controlling=", replica.controlling_series, "); report only")
        short = [row for row in replica.series
                 if !isnothing(row.block_to_g_ratio) &&
                    row.block_to_g_ratio < report.min_block_correlation_ratio]
        isempty(short) || terminal_warning(
            "Equilibration report: ", replica.leg, " replica ", replica.replica,
            " jackknife blocks shorter than ", report.min_block_correlation_ratio,
            " g for ", join(("$(row.series) (block/g=$(terminal_value(row.block_to_g_ratio)))"
                             for row in short), ", "), "; report only")
    end
    return nothing
end

"""
    evaluate_optimisation_epoch(states, simulations, parameter_contexts; targets, ...)

Consume completed user-owned TSS simulations. This function never calls
`simulate!`, constructs a `System`, or decides whether another macro epoch runs.

`targets` is a `TargetSet` (with its split checks).
`equilibration_policy` (`nothing` = off) adds a report-only equilibration cut
as `equilibration`; it changes no summary or downstream statistic.
`replay_tasks.outer_tasks` sets the number of replay gradient workers per leg.
`test_block_offset` places the chain's held-out blocks (`optimise_replay_chain`).
"""
function evaluate_optimisation_epoch(states::NamedTuple, simulations::NamedTuple,
                                     parameter_contexts::NamedTuple;
                                     targets::TargetSet,
                                     parameter_training::FitParameters,
                                     validity_settings=TSSValiditySettings(),
                                     optimiser_settings=OptimiserSettings(),
                                     replay_settings=ReplayProposalSettings(),
                                     charge_state=nothing,
                                     regularization_reference=nothing,
                                     optimise=true,
                                     history_writer=nothing,
                                     epoch=nothing,
                                     validation_attempt=nothing,
                                     kl_policy=ExtendedEnsembleKLPolicy(),
                                     equilibration_policy=nothing,
                                     optimisation_gate=nothing,
                                     replay_tasks::ReplayTaskSettings=ReplayTaskSettings(),
                                     test_block_offset=0,
                                     summary_kwargs...)
    aligned_legs(states, simulations, parameter_contexts)
    target_set = targets
    # The gates, the fresh loss and the chain read only these legs; legs that only
    #   monitored targets read are replayed without gradients for those targets.
    fitted = fitted_legs(target_set)
    worker_workspaces = NamedTuple{keys(parameter_contexts)}(map(
        context -> ReplayGradientWorkspace(context; n_workers=replay_tasks.outer_tasks),
        values(parameter_contexts)))
    isnothing(history_writer) || record_optimizer_controls!(
        history_writer; epoch, settings=optimiser_settings, replay_settings,
        loss=target_set.loss)
    try
    summaries = NamedTuple{keys(states)}(map(keys(states)) do leg
        state, simulation, context = getproperty(states, leg),
                                     getproperty(simulations, leg),
                                     getproperty(parameter_contexts, leg)
        observables = leg_observables(target_set, leg)
        data = leg_replay_data(simulation; observable_names=leg_logger_names(target_set, leg))
        summarize_tss_replay_frames(
            state, data.frames;
            observable_values=request_values(target_set, leg, data.observable_values),
            observable_sources=observables.sources,
            gradient_observable_names=observables.gradient_names,
            required_target_states=required_replay_target_states(target_set, state, leg),
            active_indices=context.active_indices,
            params=context.params,
            context,
            worker_contexts=getproperty(worker_workspaces, leg).contexts,
            replay_tasks,
            summary_kwargs...,
            (leg in fitted ? (;) : (; compute_gradients=false))...)
    end)
    fitted_states, fitted_summaries = select_legs(states, fitted), select_legs(summaries, fitted)
    # Report only: a failure here must never abort the checkpoint.
    equilibration = if equilibration_enabled(equilibration_policy)
        try
            timed = @timed equilibration_report(
                states, summaries, target_set, equilibration_policy;
                target_values=target_set_values(target_set, states, summaries),
                reliability_blocks=validity_settings.replay_tss_jackknife_blocks)
            log_equilibration_report(timed.value; label="checkpoint")
            if !isnothing(history_writer)
                record_equilibration!(history_writer; epoch, attempt=validation_attempt,
                                      phase=:checkpoint, report=timed.value)
                record_epoch_event!(history_writer; epoch, event=:equilibration_detection_timed,
                                    elapsed_seconds=timed.time)
            end
            timed.value
        catch err
            err isa InterruptException && rethrow()
            report_equilibration_failure(err, history_writer; epoch, phase=:checkpoint)
        end
    else
        nothing
    end
    diagnostics = NamedTuple{keys(states)}(map(keys(states)) do leg
        state, summary = getproperty(states, leg), getproperty(summaries, leg)
        # An error unless the replay reference is the sampler's window mixture.
        reference = replay_reference_consistency(state, summary.frames; label=string(leg))
        # Report only: no decision reads it (noise-limited on long ladders).
        parity = replay_tss_diagnostics(state, summary, validity_settings; label=string(leg))
        ess = ess_diagnostics(
            state, summary, validity_settings; label=string(leg))
        # A monitored-only leg has no replay gradients, so no Fisher matrix.
        fisher = leg in fitted ? fisher_validity_diagnostics(
            tss_candidate_fisher(state, summary),
            validity_settings;
            label=string(leg),
        ) : nothing
        (; parity, reference, ess, fisher,
           evaluation_valid=ess.accepted,
           accepted=ess.accepted && (isnothing(fisher) || fisher.accepted))
    end)
    fitted_diagnostics = select_legs(diagnostics, fitted)
    # The delete-block subsets serve the split checks' noise test (with a significance,
    #   on every checkpoint, so that a split failure always means a significant
    #   disagreement), the fresh-loss errors here and the chain's prediction errors
    #   (`optimise_replay_chain(...; delete_block_splits)`).
    n_blocks = validity_settings.replay_tss_jackknife_blocks
    block_splits = isnothing(target_set.split.significance) ? nothing :
        delete_block_splits(fitted_states, fitted_summaries, n_blocks)
    split = named_split_diagnostics(fitted_states, fitted_summaries, target_set; block_splits)
    isnothing(history_writer) || record_split_diagnostics!(
        history_writer; epoch, attempt=validation_attempt, split)
    evaluation_valid = checkpoint_evaluation_valid(fitted_diagnostics, split)
    fisher_valid = checkpoint_fisher_valid(fitted_diagnostics)
    block_splits = !evaluation_valid ? nothing :
        isnothing(block_splits) ? delete_block_splits(fitted_states, fitted_summaries, n_blocks) :
        block_splits
    fresh_loss_diagnostic = evaluation_valid ? fresh_archive_loss_diagnostics(
        fitted_states, fitted_summaries, target_set, validity_settings; splits=block_splits) : (;
            loss=Inf, standard_error=Inf, n_blocks=0,
            requested_n_blocks=validity_settings.replay_tss_jackknife_blocks,
            replicates=Float64[], status=:evaluation_invalid,
            family_losses=Dict{Symbol,Float64}(),
            family_standard_errors=Dict{Symbol,Float64}(),
            family_replicates=Dict{Symbol,Float64}[], values=Float64[],
            standard_errors=Float64[], noise_floor=Inf)
    evaluation_valid && !isnothing(history_writer) && record_target_values!(
        history_writer; epoch, phase=:checkpoint, attempt=validation_attempt, target_set,
        values=fresh_loss_diagnostic.values,
        standard_errors=fresh_loss_diagnostic.standard_errors)
    # Report only, on every valid evaluation, for the monitored targets whose legs this
    #   epoch sampled: values, delete-block SEs and family losses (combined over the
    #   monitored families) as `fresh_archive_loss_diagnostics` gives them; the
    #   monitored-only legs' delete-block subsets join the fitted legs' ones. A failure here
    #   must never abort the checkpoint.
    monitored_set = evaluation_valid ? monitored_targets_on(target_set, keys(states)) : nothing
    monitored = isnothing(monitored_set) ? nothing : try
        other = Tuple(leg for leg in keys(states) if !(leg in fitted))
        splits = isempty(other) ? block_splits : merged_block_splits(
            block_splits, delete_block_splits(
                select_legs(states, other), select_legs(summaries, other), n_blocks))
        diagnostic = fresh_archive_loss_diagnostics(
            states, summaries, monitored_set, validity_settings; splits)
        isnothing(history_writer) || record_target_values!(
            history_writer; epoch, phase=:checkpoint, attempt=validation_attempt,
            target_set=monitored_set, values=diagnostic.values,
            standard_errors=diagnostic.standard_errors, monitored=true)
        diagnostic
    catch err
        err isa InterruptException && rethrow()
        @warn "Evaluating the monitored targets failed" exception=(err, catch_backtrace())
        nothing
    end
    fresh_loss_diagnostic = merge(fresh_loss_diagnostic, (; monitored=isnothing(monitored) ?
        nothing : (; monitored.family_losses, monitored.family_standard_errors,
                   monitored.n_blocks, monitored.status)))
    direction_ready = evaluation_valid && fisher_valid
    archive_classification = direction_ready ? :ready : :not_evaluated
    # Report only: a failure here must never abort the checkpoint.
    if direction_ready && !isnothing(history_writer)
        try
            param_map = replay_context_maps(
                select_legs(parameter_contexts, fitted), parameter_training, charge_state;
                regularization_reference)
            record_archive_reachability!(
                history_writer; epoch, attempt=validation_attempt, archive_classification,
                reachability=archive_reachability(optimisation_targets(
                    target_set, fitted_states, fitted_summaries;
                    parameter_names=param_map.active_names)))
        catch err
            err isa InterruptException && rethrow()
            @warn "Recording archive reachability failed" exception=(err, catch_backtrace())
        end
    end
    # Compatibility: this historically represented all pre-comparison gates.
    sampling_accepted = direction_ready
    fresh_data_loss = fresh_loss_diagnostic.loss
    assessment = checkpoint_assessment(evaluation_valid, direction_ready)
    accepted = assessment.evaluation_accepted
    # A production loop decides before the chain (evaluate_and_decide), so a
    # checkpoint that extends never computes a chain it would discard.
    run_chain = isnothing(optimisation_gate) || optimisation_gate((;
        archive_classification, evaluation_valid, direction_ready,
        evaluation_accepted=assessment.evaluation_accepted,
        optimisation_ready=assessment.optimisation_ready, fresh_loss_diagnostic))
    optimisation = optimise && assessment.optimisation_ready && run_chain ?
        optimise_replay_chain(
            fitted_states, fitted_summaries, select_legs(parameter_contexts, fitted);
            target_set,
            parameter_training, settings=optimiser_settings,
            replay_settings, ess_settings=validity_settings, charge_state,
            regularization_reference,
            history_writer, epoch, worker_workspaces=select_legs(worker_workspaces, fitted),
            kl_policy, replay_tasks, delete_block_splits=block_splits, test_block_offset,
            summary_kwargs...) : nothing
    final_parameters = isnothing(optimisation) ?
        named_map((_, context) -> context.params, parameter_contexts) :
        optimisation.final_parameters
    return (; summaries, equilibration, diagnostics, split,
            archive_classification, evaluation_valid, direction_ready,
            evaluation_accepted=assessment.evaluation_accepted,
            optimisation_ready=assessment.optimisation_ready,
            sampling_accepted, accepted,
            fresh_data_loss, fresh_loss_diagnostic, optimisation, final_parameters,
            delete_block_splits=block_splits)
    finally
        foreach(release_replay_gradient_workspace!, values(worker_workspaces))
    end
end
