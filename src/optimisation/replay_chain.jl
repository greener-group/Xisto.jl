function summarize_candidate_tss_replay_frames(state, frames, ctx::MollyGradientContext,
                                               params; observable_values=(;),
                                               observable_sources=(;),
                                               mbar_reference,
                                               required_target_states=nothing,
                                               n_threads=1,
                                               candidate_parallel=true,
                                               candidate_batch_size=4 * Threads.nthreads(),
                                               worker_contexts=nothing,
                                               physical_reduced_potentials=nothing,
                                               recompute_observables=true)
    # The archive mapped once to the candidate's coordinate-map values, so that its energies
    #   and observables share the mapped geometries and their neighbour lists; the summary
    #   keeps the archive itself.
    mapped = isnothing(physical_reduced_potentials) || recompute_observables ?
        mapped_replay_source(ctx, frames, params) : frames
    physical_u = isnothing(physical_reduced_potentials) ?
        mbar_physical_reduced_potentials(
            ctx, mapped, params;
            check_archive=false, worker_contexts, parallel=candidate_parallel) :
        checked_physical_reduced_potentials(
            ctx, frames, physical_reduced_potentials)
    weights, _ = tss_mbar_replay_weights(
        ctx,
        state,
        frames,
        params;
        reference=mbar_reference,
        physical_reduced_potentials=physical_u,
        worker_contexts,
        physical_parallel=candidate_parallel,
    )
    replay_fe = mbar_replay_free_energies(weights)
    # ReducedPotential requests reuse the energies just computed on `mapped`
    values_current = recompute_observables ? replay_observable_values(
        observable_values, observable_sources, ctx, mapped, params; worker_contexts,
        physical_reduced_potentials=isnothing(physical_reduced_potentials) ?
            physical_u : nothing) :
        observable_values
    observable_averages = NamedTuple{keys(values_current)}(map(keys(values_current)) do name
        replay_observable_averages(
            state,
            weights,
            getproperty(values_current, name);
            name,
        )
    end)
    return (
        frames=replay_source_frames(frames),
        replay_cache=frames isa TSSReplayCache ? frames : nothing,
        replay_method=:mbar,
        mbar_reference,
        physical_reduced_potentials=physical_u,
        required_target_states=isnothing(required_target_states) ?
            weights.target_states : required_target_states,
        weights=weights,
        replay_free_energies=replay_fe,
        params,
        observable_sources,
        observable_values=values_current,
        observable_averages=observable_averages,
    )
end

"""Controls for replay-only proposal iterations within one simulation epoch."""
struct ReplayProposalSettings{T}
    max_proposals::Int
    kl_interior_fraction::T
    line_search_trials::Int
    min_line_search_scale::T
    min_step_norm::T
    candidate_parallel::Bool
    candidate_batch_size::Int
    # Report only: median step-to-family angle above which a chain is flagged.
    near_orthogonal_angle_deg::T
    # Fraction of each archive's delete-block blocks held out of the chain as test frames
    #   (`replay_test_split`; 0: none).
    test_fraction::T
    # 0: every trial must lower the test loss; k > 0: the chain runs on, and returns the
    #   prefix with the lowest test loss, stopping after k proposals without a new lowest.
    test_patience::Int
end

"""Validate and construct replay proposal settings."""
function ReplayProposalSettings(; max_proposals=16,
                                kl_interior_fraction=0.995,
                                line_search_trials=3,
                                min_line_search_scale=2.0^-8,
                                min_step_norm=1e-10, 
                                candidate_parallel=true,
                                candidate_batch_size=4 * Threads.nthreads(),
                                near_orthogonal_angle_deg=80.0,
                                test_fraction=0.3,
                                test_patience=2)
    T = promote_type(
        typeof(min_line_search_scale),
        typeof(kl_interior_fraction),
        typeof(min_step_norm),
    )
    max_proposals > 0 || throw(ArgumentError("max_proposals must be positive"))
    line_search_trials > 0 ||
        throw(ArgumentError("line_search_trials must be positive"))
    0 < min_line_search_scale <= 1 ||
        throw(ArgumentError("min_line_search_scale must be in (0, 1]"))
    min_step_norm > 0 || throw(ArgumentError("min_step_norm must be positive"))
    candidate_batch_size > 0 ||
        throw(ArgumentError("candidate_batch_size must be positive"))
    isfinite(kl_interior_fraction) && 0 < kl_interior_fraction <= 1 ||
        throw(ArgumentError("kl_interior_fraction must be finite and in (0, 1]"))
    0 < near_orthogonal_angle_deg < 90 ||
        throw(ArgumentError("near_orthogonal_angle_deg must be in (0, 90)"))
    # At most half: the test frames must not outnumber the training frames.
    0 <= test_fraction <= 0.5 ||
        throw(ArgumentError("test_fraction must be in [0, 0.5], got $test_fraction"))
    test_patience >= 0 ||
        throw(ArgumentError("test_patience must be non-negative, got $test_patience"))
    return ReplayProposalSettings{T}(
        Int(max_proposals),
        T(kl_interior_fraction),
        Int(line_search_trials),
        T(min_line_search_scale),
        T(min_step_norm),
        Bool(candidate_parallel),
        Int(candidate_batch_size),
        T(near_orthogonal_angle_deg),
        T(test_fraction),
        Int(test_patience),
    )
end

function proposal_stop_reason(step)
    isnothing(step) && return :line_search_too_small
    reason = step.acceptance.reason
    reason == :accepted && return :accepted
    # Rejected because the replay-predicted loss rose at every trial scale.
    reason == :loss_increase && return :no_descent
    # Rejected by the held-out (test) frames: `replay_holdout_check`.
    reason == :test_loss_not_improved && return :test_loss_not_improved
    reason == :low_test_ess && return :test_support_boundary
    support_failure = reason in (
        :low_target_ess, :target_ess_retention, :low_candidate_ess,
        :candidate_ess_retention, :low_local_ess,
        :low_local_and_candidate_ess, :missing_ess,
    ) || occursin("ess", String(reason))
    return support_failure ? :support_boundary : :line_search_too_small
end

"""
KL context of one line-search trial. `step` is the candidate's step KL that the
trial's candidate evaluation already computed (`named_mbar_weight_kl`).
"""
function replay_kl_context(original, current, candidate, step, cumulative_kl,
                           estimated_step_kl;
                           states=nothing,
                           policy=ExtendedEnsembleKLPolicy())
    current_archive = named_mbar_weight_kl(original, current; states, policy)
    archive = named_mbar_weight_kl(original, candidate; states, policy)
    empirical_step = isnothing(step) ? estimated_step_kl : step.maximum
    return (;
        cumulative_before=cumulative_kl,
        candidate_cumulative=cumulative_kl + empirical_step,
        current_empirical_archive_kl=isnothing(current_archive) ? nothing :
            current_archive.maximum,
        empirical_step_kl=isnothing(step) ? nothing : step.maximum,
        empirical_step_average_kl=isnothing(step) ? nothing : step.average,
        empirical_archive_kl=isnothing(archive) ? nothing : archive.maximum,
        empirical_archive_average_kl=isnothing(archive) ? nothing : archive.average,
        empirical_kl_leg=isnothing(archive) ? nothing : archive.leg,
        empirical_kl_state=isnothing(archive) ? nothing : archive.state,
    )
end

kl_interior_target(ceiling, settings::ReplayProposalSettings) =
    settings.kl_interior_fraction * ceiling

kl_within_ceiling(observed, ceiling) =
    observed <= ceiling * (1 + 100eps(Float64))

function step_kl_retry_factor(observed, ceiling, settings::ReplayProposalSettings)
    isfinite(observed) && observed > ceiling || return nothing
    return sqrt(kl_interior_target(ceiling, settings) / observed)
end

"""
Step-scale factor that brings an ESS retention `observed` below `threshold` back
inside it, instead of halving the step. With roughly log-normal weights
ESS/N ≈ exp(-2 KL), and √KL grows about linearly with the step scale, so √(-ln r)
is taken to be linear in the scale, from its value at the step's start (`current`)
to `observed` at the full trial step. The factor aims at the interior target
`threshold^interior_fraction` (the KL interior target in retention terms), or at
`threshold` itself when the step already starts beyond that target.
"""
function ess_retention_retry_factor(current, observed, threshold, interior_fraction)
    (isnothing(current) || isnothing(observed) || isnothing(threshold)) && return nothing
    0 < observed < threshold < current || return nothing
    root(retention) = sqrt(-log(retention))
    interior = threshold^interior_fraction
    target_root = root(current > interior ? interior : threshold)
    current_root = root(min(current, 1.0))
    factor = (target_root - current_root) / (root(observed) - current_root)
    return isfinite(factor) && 0 < factor < 1 ? factor : nothing
end

"""Retention thresholds of `policy`."""
ess_retention_thresholds(policy) = (;
    mbar_ess_thresholds(policy).target_retention,
    mbar_ess_thresholds(policy).candidate_retention)

function candidate_replay_summaries(states, summaries, contexts, param_map, phi;
                                    candidate_parallel, candidate_batch_size,
                                    worker_workspaces=nothing)
    return NamedTuple{keys(states)}(map(keys(states)) do leg
        summary = getproperty(summaries, leg)
        source = (:replay_cache in keys(summary) && !isnothing(summary.replay_cache)) ?
            summary.replay_cache : summary.frames
        summarize_candidate_tss_replay_frames(
            getproperty(states, leg), source, getproperty(contexts, leg),
            latent_to_full_params(param_map, leg, phi);
            observable_values=get(summary, :observable_values, (;)),
            observable_sources=get(summary, :observable_sources, (;)),
            mbar_reference=summary.mbar_reference,
            required_target_states=summary.required_target_states,
            n_threads=1, candidate_parallel, candidate_batch_size,
            worker_contexts=isnothing(worker_workspaces) ? nothing :
                getproperty(worker_workspaces, leg).contexts,
        )
    end)
end

"""Evaluate named full parameter sets on an existing replay archive."""
function candidate_replay_summaries(states, summaries, contexts, parameters::NamedTuple;
                                    candidate_parallel, candidate_batch_size,
                                    worker_workspaces=nothing)
    keys(parameters) == keys(states) || throw(ArgumentError(
        "candidate parameters must have the same ordered legs as the replay states"))
    return NamedTuple{keys(states)}(map(keys(states)) do leg
        summary = getproperty(summaries, leg)
        source = (:replay_cache in keys(summary) && !isnothing(summary.replay_cache)) ?
            summary.replay_cache : summary.frames
        summarize_candidate_tss_replay_frames(
            getproperty(states, leg), source, getproperty(contexts, leg),
            getproperty(parameters, leg);
            observable_values=get(summary, :observable_values, (;)),
            observable_sources=get(summary, :observable_sources, (;)),
            mbar_reference=summary.mbar_reference,
            required_target_states=summary.required_target_states,
            n_threads=1, candidate_parallel, candidate_batch_size,
            worker_contexts=isnothing(worker_workspaces) ? nothing :
                getproperty(worker_workspaces, leg).contexts,
        )
    end)
end

function add_named_candidate_gradients(states, summaries, contexts, param_map, phi,
                                       target_set::TargetSet; worker_workspaces=nothing,
                                       summary_kwargs...)
    return NamedTuple{keys(states)}(map(keys(states)) do leg
        state, summary, context = getproperty(states, leg), getproperty(summaries, leg),
                                  getproperty(contexts, leg)
        add_tss_replay_gradients(
            state, summary;
            params=latent_to_full_params(param_map, leg, phi),
            active_indices=context.active_indices,
            observable_names=leg_observables(target_set, leg).gradient_names,
            context,
            worker_contexts=isnothing(worker_workspaces) ? nothing :
                getproperty(worker_workspaces, leg).contexts,
            summary_kwargs...,
        )
    end)
end

"""
Delete-block SE of each family's replay-predicted change between the chain's start
and end, on the chain's starting archive, and of the total (the sum over the families: the
loss). Both ends use the same frames per block:
the start is `split_summary` of the archive and the end is the final candidate
restricted to those frames with the start subset's MBAR reference. Calling
`split_summary` on the candidate would re-solve the reference from candidate energies.
"""
function predicted_change_standard_errors(states, initial_summaries, final_summaries,
                                          contexts, final_parameters, target_set,
                                          n_blocks; candidate_batch_size, splits=nothing)
    families = target_families(target_set)
    changes, status = delete_block_replicates(
            states, initial_summaries, n_blocks; splits) do keep, split
        split_final = candidate_subset_summaries(
            states, split, final_summaries, contexts, final_parameters, keep;
            candidate_batch_size)
        before, after = map((split, split_final)) do subset
            monitoring_family_losses(
                target_set, target_set_values(target_set, states, subset))
        end
        (isnothing(before) || isnothing(after)) && return nothing
        Dict(family => after[family] - before[family] for family in families)
    end
    status == :estimated || return Dict(family => NaN for family in families), status, NaN
    return Dict(family => delete_block_standard_error(
                    Float64[change[family] for change in changes])
                for family in families), :estimated,
           delete_block_standard_error(Float64[sum(values(change)) for change in changes])
end

"""
Replay-predicted full-objective family losses at the start and end of a chain,
for later calibration against fresh losses, with the delete-block SEs of the predicted
changes of each family and of the loss (`loss_change_standard_error`). Report only; a
failure of the change SE is logged and leaves `NaN` SEs.
"""
function chain_family_prediction(states, initial_summaries, final_summaries, contexts,
                                 final_parameters, target_set, validity_settings;
                                 accepted_proposals,
                                 candidate_batch_size=4 * Threads.nthreads(),
                                 delete_block_splits=nothing)
    family_losses(summaries) = something(monitoring_family_losses(
        target_set, target_set_values(target_set, states, summaries)),
        Dict{Symbol,Float64}())
    initial = family_losses(initial_summaries)
    accepted_proposals == 0 && return (;
        initial, final=copy(initial), accepted_proposals,
        change_standard_errors=Dict(family => 0.0 for family in keys(initial)),
        loss_change_standard_error=0.0, change_se_status=:no_accepted_step)
    final = family_losses(final_summaries)
    change_standard_errors, change_se_status, loss_change_standard_error = try
        predicted_change_standard_errors(
            states, initial_summaries, final_summaries, contexts, final_parameters,
            target_set, validity_settings.replay_tss_jackknife_blocks;
            candidate_batch_size, splits=delete_block_splits)
    catch err
        err isa InterruptException && rethrow()
        terminal_warning("Predicted family-change SE unavailable (report only): ",
                         sprint(showerror, err))
        Dict(family => NaN for family in keys(initial)), :failed, NaN
    end
    change_se_status == :estimated || change_se_status == :failed || terminal_warning(
        "Predicted family-change SE unavailable (report only): ", change_se_status)
    return (; initial, final, accepted_proposals, change_standard_errors,
            loss_change_standard_error, change_se_status)
end

"""
Report-only step geometry of the applied proposals of one chain: the median over
proposals of the mean step-to-family angle across optimised families, and the
step-KL-weighted mean step cosine.
"""
function chain_step_efficiency(steps, step_kls, families, near_orthogonal_angle_deg)
    angles, cosines, kls = Float64[], Float64[], Float64[]
    for (step, kl) in zip(steps, step_kls)
        rows = [component for component in step.aggregation.components
                if component.name in families &&
                   isfinite(get(component, :step_cosine, NaN))]
        isempty(rows) && continue
        push!(angles, sum(row.step_angle_deg for row in rows) / length(rows))
        push!(cosines, sum(row.step_cosine for row in rows) / length(rows))
        push!(kls, Float64(kl))
    end
    median_step_angle_deg = if isempty(angles)
        NaN
    else
        sorted, n = sort(angles), length(angles)
        (sorted[(n + 1) ÷ 2] + sorted[n ÷ 2 + 1]) / 2
    end
    kl_weighted_efficiency = sum(kls) > 0 ? sum(kls .* cosines) / sum(kls) : NaN
    return (; median_step_angle_deg, kl_weighted_efficiency,
            near_orthogonal=isfinite(median_step_angle_deg) &&
                median_step_angle_deg > near_orthogonal_angle_deg)
end

"""
`summaries` without the observables that only monitored targets read: the chain evaluates
the fitted targets alone, so its candidates need not recompute them.
"""
function chain_observable_summaries(target_set::TargetSet, summaries)
    isnothing(target_set.monitored) && return summaries
    return NamedTuple{keys(summaries)}(map(keys(summaries)) do leg
        summary = getproperty(summaries, leg)
        names = unique(request_name(target_set, leg, r) for r in target_set.requirements
                       if r isa EnsembleAverage &&
                          ensemble_leg(target_set.ensembles, r.ensemble) == leg)
        keep(nt) = NamedTuple{Tuple(filter(in(names), keys(nt)))}(nt)
        merge(summary, (; observable_values=keep(summary.observable_values),
                        observable_sources=keep(summary.observable_sources),
                        observable_averages=keep(summary.observable_averages)))
    end)
end

"""
The `n_test` test blocks among `n_blocks` (1-based positions): evenly spaced around the
archive, the first at block `offset + 1`, wrapping around.
"""
test_block_positions(n_blocks, n_test, offset) =
    sort!([mod(offset + fld((j - 1) * n_blocks, n_test), n_blocks) + 1 for j in 1:n_test])

"""
The first test block (`test_block_positions`) of an epoch's replay chain, drawn from a copy
of the epoch's `rng`: a function of the run's seed and the epoch that leaves the sampling
stream of `rng` untouched.
"""
draw_test_block_offset(rng, n_blocks) = rand(copy(rng), 0:n_blocks - 1)

"""
Training and test frames of one archive for the replay chain's held-out check: of its
`n_blocks` replica-stratified blocks (the delete-block jackknife's: contiguous in time
within each replica), the `test_block_positions(n_blocks, n_test, offset)` are the test
frames and the rest the training frames. Whole blocks, not single frames, because
neighbouring frames are correlated; spread over the archive, so that a slow drift does
not set the test frames apart. Returns `(; train, test, reason)`; `train` and `test` are
`nothing` when a replica has fewer frames than blocks (`:insufficient_frames`) or either
subset misses a TSS window (`:missing_window`).
"""
function replay_test_split(state, frames, n_blocks, n_test, offset)
    blocks = replica_stratified_blocks(frames, n_blocks)
    isnothing(blocks) && return (; train=nothing, test=nothing, reason=:insufficient_frames)
    test_blocks = test_block_positions(n_blocks, n_test, offset)
    test = sort!(reduce(vcat, blocks[test_blocks]))
    train = sort!(reduce(vcat, blocks[setdiff(1:n_blocks, test_blocks)]))
    all(subset -> isempty(missing_tss_replay_windows(state, frames[subset])), (train, test)) ||
        return (; train=nothing, test=nothing, reason=:missing_window)
    return (; train, test, reason=Symbol("test_blocks_", join(test_blocks, '_')))
end

"""`settings` with its absolute MBAR ESS floors scaled by `fraction`; retentions are kept."""
function scaled_ess_settings(settings::TSSValiditySettings, fraction)
    policy = settings.ess_policy
    return TSSValiditySettings(;
        settings.max_tss_standard_error_kbt, settings.fisher_min_eigenvalue_tolerance,
        settings.replay_tss_jackknife_blocks,
        ess_policy=MBARReplayESSPolicy(;
            min_target_ess=fraction * policy.min_target_ess, policy.min_target_retention,
            min_candidate_ess=fraction * policy.min_candidate_ess,
            policy.min_candidate_retention))
end

"""
The replay chain's training and held-out (test) frames, or `nothing` without a split
(`test_fraction = 0`, or no leg can be split). Each leg is split by `replay_test_split`,
with `round(test_fraction × n_blocks)` test blocks of its `n_blocks` delete-block blocks
from `offset`. A leg that cannot be split keeps its whole archive for both, so its targets
are checked in-sample (a warning). Every leg is reported in `epoch_events.csv`
(`replay_test_split`, its test blocks or why it has none).

Returns `(; legs, train, test_base, test_ess)`: the split legs; by leg, the training
summaries, with replay gradients rebuilt on the training frames (the whole-archive summary
on a leg without a split), and the test frames' summaries at the start (the whole archive
likewise); and the test frames' ESS settings. The ESS floors apply to the frames an
estimate uses (MBAR estimates are reliable above a Kish ESS of about 50; Messerly et al.
2018), so the chain's estimates on the training frames take them as configured, with their
retentions. The test frames' floors are a sanity check, scaled by the ratio of test to
training blocks (no retention): an estimate at the training floor's ESS per frame passes
them, so they reject only a test subset much more concentrated than its training one.
"""
function replay_holdout(states, summaries, contexts, param_map, phi, target_set,
                        replay_settings, ess_settings; offset, history_writer=nothing,
                        epoch=nothing, worker_workspaces=nothing, summary_kwargs...)
    replay_settings.test_fraction == 0 && return nothing
    n_blocks = ess_settings.replay_tss_jackknife_blocks
    n_test = round(Int, replay_settings.test_fraction * n_blocks)
    n_test >= 1 || throw(ArgumentError(
        "test_fraction=$(replay_settings.test_fraction) holds out none of $n_blocks blocks"))
    splits = named_map((leg, summary) -> replay_test_split(
        getproperty(states, leg), summary.frames, n_blocks, n_test, offset), summaries)
    for (leg, split) in pairs(splits)
        if isnothing(split.test)
            terminal_warning("Replay test split unavailable for ", leg, " | reason=",
                             split.reason, " | consequence=whole_archive_in_sample")
        else
            terminal_info("Replay test split: ", leg, " | ", split.reason, " of ", n_blocks,
                          " | frames train=", length(split.train), " test=",
                          length(split.test))
        end
        isnothing(history_writer) || record_epoch_event!(
            history_writer; epoch, event=:replay_test_split, leg, reason=split.reason,
            consequence=isnothing(split.test) ? :whole_archive_in_sample : :held_out)
    end
    legs = Tuple(leg for (leg, split) in pairs(splits) if !isnothing(split.test))
    isempty(legs) && return nothing
    subsets(part) = NamedTuple{legs}(map(leg -> split_summary(
        getproperty(states, leg), getproperty(summaries, leg),
        getproperty(getproperty(splits, leg), part)), legs))
    trained = add_named_candidate_gradients(
        select_legs(states, legs), subsets(:train), select_legs(contexts, legs), param_map,
        phi, target_set; worker_workspaces=isnothing(worker_workspaces) ? nothing :
            select_legs(worker_workspaces, legs), summary_kwargs...)
    return (; legs, train=merge(summaries, trained), test_base=merge(summaries, subsets(:test)),
            test_ess=scaled_ess_settings(ess_settings, n_test / (n_blocks - n_test)))
end

"""
The held-out check of one line-search trial at the latent parameters `proposed`, whose
training-frame candidates are `candidates`: the chain's loss (with its regularization) on
the test frames of `holdout` at `proposed`, against `current` (the test values and loss
at the chain's current point). It passes if that loss decreases (`:test_loss_not_improved`
otherwise) with the test frames' ESS above their floors (`:low_test_ess`). Legs without a
split reuse their training candidates.
"""
function replay_holdout_check(holdout, current, states, contexts, param_map, proposed,
                              candidates, target_set, latent_targets, regularization;
                              replay_settings, worker_workspaces=nothing)
    legs = holdout.legs
    tested = candidate_replay_summaries(
        select_legs(states, legs), select_legs(holdout.test_base, legs),
        select_legs(contexts, legs), param_map, proposed;
        candidate_parallel=replay_settings.candidate_parallel,
        candidate_batch_size=replay_settings.candidate_batch_size,
        worker_workspaces=isnothing(worker_workspaces) ? nothing :
            select_legs(worker_workspaces, legs))
    summaries = merge(candidates, tested)
    support = named_support_diagnostics(select_legs(states, legs), tested, holdout.test_ess)
    test_values = target_set_values(target_set, states, summaries)
    loss = objective(targets_with_values(test_values, latent_targets), proposed;
                     regularization).loss
    decision = !support.support_passed ? AcceptanceDecision(false, :low_test_ess) :
        loss < current.loss ? AcceptanceDecision(true, :accepted) :
        AcceptanceDecision(false, :test_loss_not_improved)
    return (; decision, summaries, values=test_values, loss, current_values=current.values,
            current_loss=current.loss, min_ess=support.min_ess,
            candidate_ess=support.candidate_ess)
end

"""
Optimise arbitrary named replay legs without running or rebuilding simulations.
`target_set` is a `TargetSet`. `worker_workspaces` are the legs' replay worker contexts
(made here, and released at the end, when not given). `delete_block_splits`, the
`delete_block_splits` of `summaries` (as `evaluate_optimisation_epoch` returns them), are
reused by the report-only prediction errors instead of being solved again.

With `replay_settings.test_fraction > 0` the chain holds out part of each archive
(`replay_holdout`, from block `test_block_offset`): the Fisher metric, gradients, KL and
every existing trial check use the training frames. With `test_patience = 0` a trial that
passes them must also lower the loss on the test frames (`replay_holdout_check`), and a
proposal none of whose trials does stops the chain (`:test_loss_not_improved`, or
`:test_support_boundary` on the test ESS). With `test_patience = k > 0` (best prefix) the
trials are not gated: the test loss is evaluated after every accepted proposal, the chain
stops after `k` consecutive proposals without a new lowest test loss
(`:test_patience_exhausted`) or for any other reason, and returns its prefix with the
lowest test loss (with sufficient test ESS; the start if none is lower). The prediction
(`family_prediction`) is then the test frames' one, since the training frames' is biased
by the chain's own selection of the step.

`jump` (`nothing`: off), a `(; settings::JumpStep, radius, blocked, fresh_values)`, adds the
predict-and-jump step after the chain (`predict_and_jump`), returned as `jump`.
"""
function optimise_replay_chain(states::NamedTuple, summaries::NamedTuple,
                               contexts::NamedTuple;
                               target_set,
                               parameter_training::FitParameters,
                               settings=OptimiserSettings(),
                               replay_settings=ReplayProposalSettings(),
                               ess_settings=TSSValiditySettings(),
                               charge_state=nothing,
                               regularization_reference=nothing,
                               history_writer=nothing,
                               epoch=nothing,
                               worker_workspaces=nothing,
                               kl_policy=ExtendedEnsembleKLPolicy(),
                               delete_block_splits=nothing,
                               test_block_offset=0,
                               jump=nothing,
                               summary_kwargs...)
    aligned_legs(states, summaries, contexts)
    summaries = chain_observable_summaries(target_set, summaries)
    # Without them every trial's energies take Molly's serial full-system path.
    owned_workspaces = isnothing(worker_workspaces)
    if owned_workspaces
        replay_tasks = get(summary_kwargs, :replay_tasks, ReplayTaskSettings())
        worker_workspaces = NamedTuple{keys(contexts)}(map(
            context -> ReplayGradientWorkspace(context; n_workers=replay_tasks.outer_tasks),
            values(contexts)))
    end
    try
    families = target_families(target_set)
    param_map = replay_context_maps(
        contexts, parameter_training, charge_state; regularization_reference)
    for leg in keys(states)
        active_parameter_names(getproperty(contexts, leg)) ==
            getproperty(summaries, leg).free_energy_gradients.param_names ||
            throw(ArgumentError("context and replay gradient parameters differ for leg $leg"))
    end
    phi = initial_latent_params(param_map)
    initial_phi = copy(phi)
    holdout = replay_holdout(
        states, summaries, contexts, param_map, phi, target_set, replay_settings,
        ess_settings; offset=test_block_offset, history_writer, epoch, worker_workspaces,
        summary_kwargs...)
    # From here on `summaries` are the training frames'; `archive` keeps the whole archive.
    archive = summaries
    summaries = isnothing(holdout) ? summaries : holdout.train
    test_current = isnothing(holdout) ? nothing : holdout.test_base
    accepted_tests = Any[]
    best_prefix = !isnothing(holdout) && replay_settings.test_patience > 0
    # Best prefix: the lowest test loss so far and what the chain returns from it.
    best = nothing
    stale_proposals = 0
    current = summaries
    ess_baselines = named_ess_baselines(states, summaries)
    retention_thresholds = ess_retention_thresholds(ess_settings.ess_policy)
    accepted_steps = Any[]
    accepted_step_kls = Float64[]
    rejected_step = nothing
    stop_reason = :max_replay_proposals
    cumulative_kl = 0.0
    isnothing(history_writer) || record_optimizer_controls!(
        history_writer; epoch, settings, replay_settings, loss=target_set.loss)
    isnothing(history_writer) || record_parameter_state!(
        history_writer; epoch, proposal=0, trial=0, event=:initial,
        latent_names=param_map.latent_names, latent_values=phi,
        physical_names=param_map.active_names,
        physical_values=latent_to_active_params(param_map, phi), charge_map=param_map)

    for proposal in 1:replay_settings.max_proposals
        targets = optimisation_targets(target_set, states, current;
                                       parameter_names=param_map.active_names)
        physical_metric = named_conditional_kl_metric(
            states, current, param_map.active_names; policy=kl_policy).metric
        latent_targets = transform_targets_to_latent(targets, param_map, phi)
        latent_fisher = transform_fisher_to_latent(physical_metric, param_map, phi)
        regularization =
            proposed -> parameter_regularization_components(param_map, proposed)
        direction = optimiser_direction(
            latent_targets, phi, latent_fisher, settings; regularization)
        delta, diagnostics = direction.delta, direction.diagnostics
        if diagnostics.n_kept_modes == 0 || !all(isfinite, delta)
            stop_reason = :fisher_degenerate
            break
        elseif norm(delta) < replay_settings.min_step_norm
            stop_reason = :step_too_small
            break
        end
        # The step-norm cap and KL bound the removed momentum mixing applied
        # (at momentum_beta = 0); kept so the proposed step is unchanged.
        delta = limit_step_norm!(copy(delta), settings.max_step_norm)
        delta, _, _ = scaled_to_kl(delta, latent_fisher, settings.kl_target)
        current_support = named_support_diagnostics(
            states, current, ess_settings; baselines=ess_baselines)
        step_ceiling = settings.kl_target
        delta, _, _ = scaled_to_kl(
            delta, latent_fisher, kl_interior_target(step_ceiling, replay_settings))
        if !all(isfinite, delta) || norm(delta) < replay_settings.min_step_norm
            stop_reason = :step_too_small
            break
        end
        current_values = isnothing(history_writer) ? nothing :
            target_set_values(target_set, states, current)
        current_test = if isnothing(holdout)
            nothing
        else
            test_values = target_set_values(target_set, states, test_current)
            (; values=test_values, loss=objective(
                targets_with_values(test_values, latent_targets), phi; regularization).loss)
        end
        best_prefix && isnothing(best) && (best = (;
            loss=current_test.loss, accepted=0, phi=copy(phi), current, test_current,
            cumulative_kl))

        # The trial callback reads the step KL of the candidate just evaluated, and the
        #   held-out check of the trial (`nothing` if it did not reach it).
        last_exact_step = Ref{Any}(nothing)
        last_test = Ref{Any}(nothing)
        holdout_check = isnothing(holdout) || best_prefix ? nothing :
                        (proposed, candidates) -> begin
            last_test[] = replay_holdout_check(
                holdout, current_test, states, contexts, param_map, proposed, candidates,
                target_set, latent_targets, regularization; replay_settings,
                worker_workspaces)
            last_test[].decision
        end
        candidate_eval = proposed -> begin
            last_test[] = nothing
            candidates = candidate_replay_summaries(
                states, current, contexts, param_map, proposed;
                candidate_parallel=replay_settings.candidate_parallel,
                candidate_batch_size=replay_settings.candidate_batch_size,
                worker_workspaces)
            target_values = target_set_values(target_set, states, candidates)
            proposal_support = named_support_diagnostics(
                states, candidates, ess_settings; baselines=ess_baselines)
            support = SupportDiagnostics(
                min_ess=proposal_support.min_ess,
                min_ess_ratio=proposal_support.min_ess_ratio,
                min_ess_retention=proposal_support.min_ess_retention,
                candidate_ess=proposal_support.candidate_ess,
                candidate_ess_retention=proposal_support.candidate_ess_retention,
                max_weight=proposal_support.max_weight,
                label="candidate named-leg TSS replay",
                accepted=proposal_support.support_passed,
                reason=proposal_support.support_reason)
            exact_step = named_mbar_weight_kl(current, candidates;
                                              states, policy=kl_policy)
            last_exact_step[] = exact_step
            step_ok = isnothing(exact_step) ||
                kl_within_ceiling(exact_step.maximum, step_ceiling)
            constraint = step_ok ? AcceptanceDecision(true, :accepted) :
                AcceptanceDecision(false, :empirical_step_kl_exceeded)
            factors = Float64[]
            step_factor = isnothing(exact_step) ? nothing :
                step_kl_retry_factor(
                    exact_step.maximum, step_ceiling, replay_settings)
            isnothing(step_factor) || push!(factors, step_factor)
            if !isnothing(current_support)
                for (before, after, threshold) in (
                        (current_support.min_ess_retention,
                         proposal_support.min_ess_retention,
                         retention_thresholds.target_retention),
                        (current_support.candidate_ess_retention,
                         proposal_support.candidate_ess_retention,
                         retention_thresholds.candidate_retention))
                    factor = ess_retention_retry_factor(
                        before, after, threshold, replay_settings.kl_interior_fraction)
                    isnothing(factor) || push!(factors, factor)
                end
            end
            retry_scale_factor = isempty(factors) ? nothing : minimum(factors)
            return (; values=target_values, support, candidate=candidates,
                    constraint, retry_scale_factor)
        end
        last_kl_context = Ref{Any}(nothing)
        trial_callback = ((; trial, scale, step, support, candidate, elapsed_seconds,
                             retry_scale_factor, applied_retry_scale_factor) -> begin
                kl_context = replay_kl_context(
                    summaries, current, candidate, last_exact_step[], cumulative_kl,
                    step.estimated_kl; states, policy=kl_policy)
                last_kl_context[] = kl_context
                report_optimisation_kl(
                    (; epoch, proposal); step, kl_context,
                    kl_target=settings.kl_target,
                    kl_interior_fraction=replay_settings.kl_interior_fraction,
                    retry_scale_factor,
                    applied_retry_scale_factor)
                test = last_test[]
                isnothing(test) || terminal_info(
                    "Replay test split: epoch ", something(epoch, "?"), " proposal ", proposal,
                    " trial ", trial, " | test loss=", terminal_value(test.current_loss),
                    " -> ", terminal_value(test.loss), " | ", test.decision.reason)
                isnothing(history_writer) && return nothing
                current_physical = latent_to_active_params(param_map, step.params)
                proposed_physical = latent_to_active_params(param_map, step.proposed_params)
                proposed_values = target_set_values(target_set, states, candidate)
                record_optimizer_trial!(
                    history_writer; epoch, proposal, trial, event=:line_search_trial,
                    scale, step, support, targets=latent_targets, proposed_values,
                    physical_names=param_map.active_names, current_physical,
                    proposed_physical, settings, replay_settings, kl_context,
                    retry_scale_factor, applied_retry_scale_factor,
                    charge_map=param_map, test)
                record_monitoring_losses!(
                    history_writer; epoch, proposal, trial, event=:line_search_trial,
                    step, target_set, current_values, proposed_values)
                isnothing(test) || record_monitoring_losses!(
                    history_writer; epoch, proposal, trial, event=:line_search_trial,
                    step, target_set, current_values=test.current_values,
                    proposed_values=test.values, objective=:test_split)
                return nothing
            end)
        step, candidates = line_search_step(
            phi, latent_targets, latent_fisher, delta, settings, candidate_eval;
            max_trials=replay_settings.line_search_trials,
            min_scale=replay_settings.min_line_search_scale,
            param_names=param_map.latent_names, label="named-leg replay proposal",
            context=(; epoch, proposal),
            report_progress=true,
            trial_callback,
            regularization,
            components=direction.components,
            holdout_check)
        if isnothing(step) || !step.acceptance.accepted
            rejected_step = step
            stop_reason = proposal_stop_reason(step)
            isnothing(history_writer) || record_optimizer_kl_outcome!(
                history_writer; epoch, proposal, event=:proposal_outcome,
                settings, replay_settings,
                cumulative_before=cumulative_kl,
                cumulative_after=cumulative_kl, step,
                kl_context=last_kl_context[], proposal_applied=false, stop_reason,
                test=last_test[])
            break
        end
        cumulative_before = cumulative_kl
        phi = copy(step.proposed_params)
        push!(accepted_steps, step)
        push!(accepted_step_kls, isnothing(last_kl_context[]) ||
                                 isnothing(last_kl_context[].empirical_step_kl) ?
                                 step.estimated_kl : last_kl_context[].empirical_step_kl)
        cumulative_kl += last(accepted_step_kls)
        if !isnothing(holdout)
            best_prefix && (last_test[] = replay_holdout_check(
                holdout, current_test, states, contexts, param_map, phi, candidates,
                target_set, latent_targets, regularization; replay_settings,
                worker_workspaces))
            push!(accepted_tests, last_test[])
            test_current = last_test[].summaries
        end
        if best_prefix
            held_out = last_test[]
            if held_out.decision.reason != :low_test_ess && held_out.loss < best.loss
                best = (; held_out.loss, accepted=length(accepted_steps), phi=copy(phi),
                        current=candidates, test_current, cumulative_kl)
                stale_proposals = 0
            else
                stale_proposals += 1
            end
            terminal_info(
                "Replay test split: epoch ", something(epoch, "?"), " proposal ", proposal,
                " | test loss=", terminal_value(held_out.current_loss), " -> ",
                terminal_value(held_out.loss), " | lowest=", terminal_value(best.loss),
                " after ", best.accepted, " proposals | without a new lowest ",
                stale_proposals, "/", replay_settings.test_patience)
            stale_proposals >= replay_settings.test_patience &&
                (stop_reason = :test_patience_exhausted)
        end
        isnothing(history_writer) || record_optimizer_kl_outcome!(
            history_writer; epoch, proposal, event=:proposal_outcome,
            settings, replay_settings,
            cumulative_before,
            cumulative_after=cumulative_kl, step,
            kl_context=last_kl_context[], proposal_applied=true, stop_reason=nothing,
            test=last_test[])
        stop_reason == :test_patience_exhausted && break
        progress_context = (; epoch, proposal)
        report_replay_gradient(progress_context, :started)
        isnothing(history_writer) || record_epoch_event!(
            history_writer; epoch, proposal, event=:replay_gradient_started)
        current = add_named_candidate_gradients(
            states, candidates, contexts, param_map, phi, target_set;
            worker_workspaces, summary_kwargs...)
        collect_after_threaded_chunk()
        isnothing(history_writer) || record_epoch_event!(
            history_writer; epoch, proposal, event=:replay_gradient_finished)
        report_replay_gradient(progress_context, :finished)
    end

    if best_prefix && !isnothing(best) && best.accepted < length(accepted_steps)
        terminal_info("Replay test split: epoch ", something(epoch, "?"), " | returning ",
                      best.accepted, " of ", length(accepted_steps),
                      " proposals (lowest test loss ", terminal_value(best.loss), ")")
        isnothing(history_writer) || record_epoch_event!(
            history_writer; epoch, event=:replay_best_prefix, proposal=best.accepted,
            reason=Symbol("lowest_test_loss_of_", length(accepted_steps)),
            consequence=:parameters_of_best_prefix)
        foreach(v -> resize!(v, best.accepted), (accepted_steps, accepted_step_kls,
                                                 accepted_tests))
        phi, current, test_current, cumulative_kl =
            best.phi, best.current, best.test_current, best.cumulative_kl
    end
    final_parameters = NamedTuple{keys(states)}(map(keys(states)) do leg
        latent_to_full_params(param_map, leg, phi)
    end)
    final_empirical = named_mbar_weight_kl(summaries, current; states, policy=kl_policy)
    initial_loss = isempty(accepted_steps) ? nothing : first(accepted_steps).loss
    final_loss = isempty(accepted_steps) ? nothing : last(accepted_steps).proposed_loss
    # Report only: nothing below changes the chain or its parameters. With a test split
    #   the prediction is the test frames' (their delete-block subsets are solved here).
    family_prediction = isnothing(holdout) ? chain_family_prediction(
        states, summaries, current, contexts, final_parameters, target_set,
        ess_settings; accepted_proposals=length(accepted_steps),
        candidate_batch_size=replay_settings.candidate_batch_size, delete_block_splits) :
        chain_family_prediction(
            states, holdout.test_base, test_current, contexts, final_parameters, target_set,
            ess_settings; accepted_proposals=length(accepted_steps),
            candidate_batch_size=replay_settings.candidate_batch_size)
    chain_efficiency = chain_step_efficiency(
        accepted_steps, accepted_step_kls, families,
        replay_settings.near_orthogonal_angle_deg)
    # The jump (`predict_and_jump`) reads the training summaries at A and the prediction's
    #   frames at A and C.
    jump_outcome = isnothing(jump) ? nothing : predict_and_jump(
        jump, states, contexts, param_map, summaries, initial_phi, phi,
        isnothing(holdout) ? summaries : holdout.test_base,
        isnothing(holdout) ? current : test_current, target_set; settings, replay_settings,
        ess_settings, kl_policy, family_prediction,
        accepted_proposals=length(accepted_steps), train_final=current, archive,
        archive_splits=delete_block_splits, worker_workspaces, epoch)
    !isnothing(jump_outcome) && jump_outcome.decision == :jump && !isnothing(history_writer) &&
        record_parameter_state!(
            history_writer; epoch, proposal=length(accepted_steps), trial=0, event=:jump,
            latent_names=param_map.latent_names, latent_values=jump_outcome.phi,
            physical_names=param_map.active_names,
            physical_values=latent_to_active_params(param_map, jump_outcome.phi),
            charge_map=param_map)
    chain_efficiency.near_orthogonal && terminal_warning(
        "Near-orthogonal replay chain at epoch ", something(epoch, "?"),
        " | median step-to-family angle=",
        terminal_value(chain_efficiency.median_step_angle_deg), " deg > ",
        replay_settings.near_orthogonal_angle_deg,
        " | KL-weighted efficiency=",
        terminal_value(chain_efficiency.kl_weighted_efficiency), "; report only")
    isnothing(history_writer) || record_optimizer_kl_outcome!(
        history_writer; epoch, proposal=length(accepted_steps), event=:chain_finished,
        settings, replay_settings,
        cumulative_before=cumulative_kl,
        cumulative_after=cumulative_kl,
        kl_context=(; empirical_archive_kl=isnothing(final_empirical) ? nothing :
                        final_empirical.maximum,
                    empirical_archive_average_kl=isnothing(final_empirical) ? nothing :
                        final_empirical.average,
                    empirical_kl_leg=isnothing(final_empirical) ? nothing :
                        final_empirical.leg,
                    empirical_kl_state=isnothing(final_empirical) ? nothing :
                        final_empirical.state),
        proposal_applied=nothing, stop_reason,
        accepted_proposals=length(accepted_steps), initial_loss, final_loss,
        chain_efficiency,
        test_initial_loss=isempty(accepted_tests) ? nothing : first(accepted_tests).current_loss,
        test_final_loss=isempty(accepted_tests) ? nothing : last(accepted_tests).loss)
    isnothing(history_writer) || record_parameter_state!(
        history_writer; epoch, proposal=length(accepted_steps), trial=0, event=:final,
        latent_names=param_map.latent_names, latent_values=phi,
        physical_names=param_map.active_names,
        physical_values=latent_to_active_params(param_map, phi), charge_map=param_map)
    return (; accepted_steps, rejected_step, stop_reason, cumulative_kl,
            empirical_archive_kl=isnothing(final_empirical) ? nothing :
                final_empirical.maximum,
            empirical_archive_average_kl=isnothing(final_empirical) ? nothing :
                final_empirical.average,
            kl_target=settings.kl_target,
            initial_phi,
            final_phi=copy(phi), final_parameters,
            family_prediction, test_split_legs=isnothing(holdout) ? () : holdout.legs,
            chain_efficiency.median_step_angle_deg,
            chain_efficiency.kl_weighted_efficiency, chain_efficiency.near_orthogonal,
            summaries=named_map((_, summary) -> release_replay_gradient_caches(summary), current),
            latent_map=param_map, charge_state=current_charge_state(param_map, phi),
            jump=jump_outcome)
    finally
        owned_workspaces && foreach(release_replay_gradient_workspace!, values(worker_workspaces))
    end
end
