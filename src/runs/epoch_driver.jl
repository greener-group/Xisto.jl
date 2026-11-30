leg_value(values, leg) = isnothing(values) ? nothing : getproperty(values, leg)

"""
    run_ensemble_epoch(ensembles::NamedTuple, rng; targets, parameter_training,
                       validity_settings, optimiser_settings, replay_settings,
                       optimise, parameters=nothing, parameter_names=nothing, carry=nothing,
                       charge_state=nothing, regularization_reference=nothing,
                       equilibration_policy=nothing, replay_tasks=ReplayTaskSettings(),
                       history_writer=nothing, epoch=nothing,
                       n_threads=Threads.nthreads(), show_progress=false,
                       on_evaluation=nothing, max_target_standard_error=Inf, jump=nothing,
                       leg_devices=nothing, max_concurrent_legs=nothing)

One epoch over named ensembles (legs). `targets` is the `TargetSet` of the targets and
split checks (resolved against `ensembles`); its observables give each leg's frame-paired
loggers. Per leg: inject `parameters` (a NamedTuple by leg of `FFParameterSet`s, only
`parameter_names` if given), equilibrate, adapt until ready ([`prepare!`](@ref)) and run
production with archive capture ([`sample!`](@ref)). Then, jointly over the legs:

1. a leg whose production misses a TSS window is extended;
2. otherwise the archives are evaluated (`evaluate_optimisation_epoch`: an error if a
   replay reference does not reproduce its sampled window mixtures; valid when the ESS
   floors and split checks pass, the replay/TSS parity being report only) and
   `production_decision` decides, before the replay chain;
3. an invalid evaluation extends the legs whose own diagnostics failed (every leg after a
   failed split check, or when none failed on its own); a valid one with a fitted target
   value whose delete-block standard error exceeds `max_target_standard_error` times its
   scale (one limit, or a `NamedTuple` by family) extends the legs that target reads (those
   with at least two production extensions left, while the loop has two rounds left: the
   last is kept for an invalid evaluation; `Inf`, the default, never extends for
   precision); else the chain runs
   (`optimise_replay_chain`) or, in validation, the epoch finishes.

A leg that only monitored targets read (not in `fitted_legs`) never stops or extends the
epoch: one that exhausts its adaptive readiness attempts, or whose production misses a TSS
window, sits out the rest of the epoch (an `epoch_events.csv` row `monitored_leg_skipped`
and a warning; its monitored targets are not recorded this epoch), and otherwise its
evaluation diagnostics are recorded but gate nothing. It is never extended and stays out of
the chain. A replay reference mismatch (`replay_reference_consistency`) is a code bug and
aborts the epoch on any leg, monitored-only or fitted.

The joint loop allows the largest `production.max_extensions` of the fitted legs and never
extends a leg beyond its own; coverage and production extensions share that budget, and
a fitted leg's coverage failure without budget is an error.

Each leg prepares and samples its production from its own child of `rng`, drawn in leg order
before any leg runs; each extension round draws one child per extended leg, in leg order.
`leg_devices` (`nothing`: serial, every leg in this task) is the placement of every leg (a
`NamedTuple` by leg, from [`leg_placements`](@ref); the ensembles already placed): each leg
then prepares and samples its production in its own task under its device, at most
`max_concurrent_legs` (`nothing`: all) at a time, without progress bars, and each extension
round samples its legs likewise; the joint decisions wait for every leg. The legs sample
alike either way (on CPU arrays, bitwise). A leg's failure is rethrown as in
[`run_leg_tasks`](@ref).

`on_evaluation(result, references, contexts)`, if given, is called after each archive
evaluation and before the chain (report-only hooks; its return value is ignored).

`jump` (`nothing`: off) is the [`JumpStep`](@ref) state of the epoch, `(; settings, radius,
pending, blocked, learning)`: before the chain, a `pending` jump (this epoch sampled at its B) is
judged by the fresh loss (`judge_jump`, `jump_judgment` in the result); a rejected one
skips the chain. Otherwise the chain runs with the (judged) radius, and with the jump step
unless `blocked` (`nothing`, or why the epoch may not jump).

Returns `(; result, contexts, regularization_reference, references, carry, runs)`:
`result` merges the evaluation (with the chain, if run) and its `production_decision`;
`references` are the replay reference states and `carry` each leg's
[`carry_state`](@ref).
"""
function run_ensemble_epoch(ensembles::NamedTuple, rng;
                            targets::TargetSet,
                            parameter_training::FitParameters,
                            validity_settings::TSSValiditySettings,
                            optimiser_settings::OptimiserSettings,
                            replay_settings::ReplayProposalSettings,
                            optimise::Bool,
                            parameters=nothing,
                            parameter_names=nothing,
                            carry=nothing,
                            charge_state=nothing,
                            regularization_reference=nothing,
                            equilibration_policy=nothing,
                            replay_tasks::ReplayTaskSettings=ReplayTaskSettings(),
                            history_writer=nothing,
                            epoch=nothing,
                            n_threads::Integer=Threads.nthreads(),
                            show_progress::Bool=false,
                            on_evaluation=nothing,
                            max_target_standard_error::Union{Real,NamedTuple}=Inf,
                            jump=nothing, leg_devices=nothing, max_concurrent_legs=nothing)
    isempty(ensembles) && throw(ArgumentError("at least one ensemble is required"))
    legs = keys(ensembles)
    fitted = fitted_legs(targets)
    test_block_offset = draw_test_block_offset(
        rng, validity_settings.replay_tss_jackknife_blocks)
    # Each leg prepares and samples production from its own RNG, drawn in leg order before
    #   any leg runs, so that serial and concurrent legs sample alike.
    leg_rngs = NamedTuple{legs}(map(_ -> random_child_rng(rng), legs))
    logger_factories = NamedTuple{legs}(map(leg -> leg_observables(targets, leg).loggers, legs))
    concurrent = !isnothing(leg_devices)
    prepare_leg(leg) = prepare!(
        getproperty(ensembles, leg), leg_value(parameters, leg), leg_value(carry, leg),
        getproperty(leg_rngs, leg); leg, validity_settings,
        parameter_names=leg_value(parameter_names, leg),
        logger_factories=getproperty(logger_factories, leg), history_writer, epoch, n_threads,
        # Progress bars of concurrent legs would interleave.
        show_progress=show_progress && !concurrent, required=leg in fitted)
    runs = if concurrent
        run_leg_tasks(legs, leg_devices; max_concurrent=max_concurrent_legs) do leg
            run = prepare_leg(leg)
            isnothing(run.ready) || sample!(run, getproperty(leg_rngs, leg))
            run
        end
    else
        NamedTuple{legs}(map(prepare_leg, legs))
    end
    # Only a monitored-only leg can be left not ready.
    for leg in legs
        isnothing(getproperty(runs, leg).ready) && skip_monitored_leg(
            leg, :readiness_limits_exhausted, history_writer, epoch)
    end
    sampled = select_legs(runs, Tuple(leg for leg in legs
                                      if !isnothing(getproperty(runs, leg).ready)))
    concurrent || foreach(run -> sample!(run, getproperty(leg_rngs, run.leg)), sampled)
    # On the leg's device: the reference shares the sampled systems (and copies their
    #   integrator); its `TSSState` and the context's CPU conversion read them there.
    on_device(f, leg) = with_leg_device(f, leg_value(leg_devices, leg))
    references = map(run -> on_device(() -> replay_reference(run), run.leg), sampled)
    contexts = NamedTuple{keys(sampled)}(map(keys(sampled)) do leg
        on_device(leg) do
            first(parameter_training_context(
                getproperty(references, leg), parameter_training; gradient_float_type=Float64))
        end
    end)
    reference = isnothing(regularization_reference) ?
        active_parameter_reference(contexts) : regularization_reference
    result = production_loop!(
        sampled, references, contexts, rng; targets, parameter_training, validity_settings,
        optimiser_settings, replay_settings, optimise, charge_state,
        regularization_reference=reference, equilibration_policy, replay_tasks,
        history_writer, epoch, on_evaluation, max_target_standard_error, test_block_offset,
        jump, leg_devices, max_concurrent_legs)
    return (; result, contexts, regularization_reference=reference, references,
            carry=map(carry_state, runs), runs)
end

"""
Report that the monitored-only leg `leg` sits out the rest of the epoch (`reason`): its
monitored targets are not evaluated or recorded.
"""
function skip_monitored_leg(leg, reason, history_writer, epoch)
    terminal_warning("Monitored-only ensemble ", leg, " skipped for this epoch | reason=",
                     reason, " | consequence=monitored_targets_not_recorded")
    isnothing(history_writer) || record_epoch_event!(
        history_writer; epoch, event=:monitored_leg_skipped, leg, reason,
        consequence=:monitored_targets_not_recorded)
    return nothing
end

"""
Report-only equilibration cut on the logged production archives, before their coverage
check. A failure is reported and never aborts the epoch.
"""
function record_production_equilibration(runs, data, targets, policy, settings,
                                         history_writer; epoch, attempt)
    equilibration_enabled(policy) || return nothing
    try
        archives = NamedTuple{keys(data)}(map(keys(data)) do leg
            leg_data = getproperty(data, leg)
            (frames=leg_data.frames,
             observable_values=request_values(targets, leg, leg_data.observable_values))
        end)
        report = equilibration_report(
            map(run -> run.state, runs), archives, targets, policy;
            reliability_blocks=settings.replay_tss_jackknife_blocks)
        for replica in report.replicas
            @logmsg XISTO_VERBOSE_LEVEL "Production-data equilibration report" attempt replica=replica.replica t0=replica.t0 n_frames=replica.n_frames controlling=replica.controlling_series would_be_not_equilibrated=replica.would_be_not_equilibrated
        end
        isnothing(history_writer) || record_equilibration!(
            history_writer; epoch, attempt, phase=:production_data, report)
        return report
    catch err
        err isa InterruptException && rethrow()
        report_equilibration_failure(err, history_writer; epoch, phase=:production_data)
    end
end

"""
Evaluate the production archives; run the replay chain only if `optimisation_gate`
accepts the evaluated checkpoint (see `evaluate_and_decide`).
"""
function evaluate_ensembles(optimisation_gate, runs, references, contexts;
                            targets, parameter_training, validity_settings,
                            optimiser_settings, replay_settings, optimise, charge_state,
                            regularization_reference, equilibration_policy, replay_tasks,
                            history_writer, epoch, validation_attempt, on_evaluation,
                            test_block_offset=0, jump=nothing)
    result = evaluate_optimisation_epoch(
        references, map(run -> run.production, runs), contexts;
        targets, parameter_training, validity_settings,
        optimiser_settings, replay_settings, charge_state, regularization_reference,
        optimise=false, history_writer, epoch, validation_attempt,
        equilibration_policy, replay_tasks)
    isnothing(on_evaluation) || on_evaluation(result, references, contexts)
    run_chain = optimisation_gate(result)
    optimise && result.optimisation_ready && run_chain || return result
    # A rejected jump's epoch does not step: the next one samples at the chain end it left.
    jump_judgment = isnothing(jump) || isnothing(jump.pending) ? nothing :
        judge_jump(jump.settings, jump.radius, jump.pending, result.fresh_loss_diagnostic;
                   jump.learning, families=[entry.family for entry in targets.entries])
    !isnothing(jump_judgment) && jump_judgment.rejected &&
        return merge(result, (; jump_judgment))
    fitted = fitted_legs(targets)
    optimisation = optimise_replay_chain(
        select_legs(references, fitted), select_legs(result.summaries, fitted),
        select_legs(contexts, fitted);
        target_set=targets, parameter_training, settings=optimiser_settings,
        replay_settings, ess_settings=validity_settings, charge_state,
        regularization_reference, history_writer, epoch, replay_tasks,
        result.delete_block_splits, test_block_offset,
        jump=isnothing(jump) ? nothing : (; jump.settings, jump.blocked,
            radius=isnothing(jump_judgment) ? jump.radius : jump_judgment.radius,
            fresh_values=result.fresh_loss_diagnostic.values,
            learning=isnothing(jump_judgment) ? jump.learning : jump_judgment.learning))
    return merge(result, (; optimisation, final_parameters=optimisation.final_parameters,
                          jump_judgment))
end

"""
The fitted target entries of `set` whose delete-block standard error in `diagnostic` (a
fresh-loss diagnostic) exceeds `max_standard_error` (one limit, or a `NamedTuple` by family)
times their scale, as `(label, ratio)`, and the legs of `runs` that those targets read and
that have at least two production extensions left: a precision extension never takes a
leg's last one, which stays for the recovery of an invalid evaluation.
"""
function imprecise_target_legs(diagnostic, set::TargetSet, runs, max_standard_error)
    entries, legs = NamedTuple[], Symbol[]
    errors = diagnostic.standard_errors
    length(errors) == length(set.entries) || return (; entries, legs)
    limit(family) = max_standard_error isa NamedTuple ?
        get(max_standard_error, family, Inf) : max_standard_error
    for (t, target) in pairs(set.targets), i in set.ranges[t]
        ratio = errors[i] / set.scales[i]
        ratio > limit(set.entries[i].family) || continue
        push!(entries, (; label=set.entries[i].label, ratio))
        for requirement in target_requirements(target)
            leg = ensemble_leg(set.ensembles, requirement.ensemble)
            leg in keys(runs) || continue
            run = getproperty(runs, leg)
            run.production_extensions < run.ensemble.schedules.production.max_extensions - 1 &&
                !(leg in legs) && push!(legs, leg)
        end
    end
    return (; entries, legs)
end

"""
One production extension of each of `legs`, each from a child of `rng` drawn here in leg
order; concurrently, each under its device, when `leg_devices` places the legs.
"""
function extend_production!(runs, legs, rng; label, leg_devices=nothing,
                            max_concurrent_legs=nothing)
    legs = Tuple(legs)
    leg_rngs = NamedTuple{legs}(map(_ -> random_child_rng(rng), legs))
    extend(leg) = sample!(getproperty(runs, leg), getproperty(leg_rngs, leg); extension=true,
                          label="$leg $label")
    isnothing(leg_devices) ? foreach(extend, legs) :
        run_leg_tasks(extend, legs, leg_devices; max_concurrent=max_concurrent_legs)
    return nothing
end

function production_loop!(runs, references, contexts, rng; targets, parameter_training,
                          validity_settings, optimiser_settings,
                          replay_settings, optimise, charge_state, regularization_reference,
                          equilibration_policy, replay_tasks, history_writer, epoch,
                          on_evaluation, max_target_standard_error=Inf,
                          test_block_offset=0, jump=nothing, leg_devices=nothing,
                          max_concurrent_legs=nothing)
    legs = keys(runs)
    fitted = fitted_legs(targets)
    max_extensions = maximum(
        leg -> getproperty(runs, leg).ensemble.schedules.production.max_extensions, fitted)
    observable_names = NamedTuple{legs}(map(leg -> leg_logger_names(targets, leg), legs))
    for extension in 0:max_extensions
        data = NamedTuple{legs}(map(legs) do leg
            leg_replay_data(getproperty(runs, leg).production;
                            observable_names=getproperty(observable_names, leg))
        end)
        record_production_equilibration(
            runs, data, targets, equilibration_policy, validity_settings, history_writer;
            epoch, attempt=extension)
        missing = [leg for leg in legs if !isempty(missing_tss_replay_windows(
            getproperty(runs, leg).state, getproperty(data, leg).frames))]
        # A monitored-only leg that misses a window sits out the epoch, unextended.
        skipped = filter(!in(fitted), missing)
        if !isempty(skipped)
            foreach(leg -> skip_monitored_leg(leg, :production_coverage, history_writer, epoch),
                    skipped)
            legs = Tuple(filter(!in(skipped), collect(legs)))
            runs, references, contexts = select_legs(runs, legs), select_legs(references, legs),
                                         select_legs(contexts, legs)
            missing = filter(in(fitted), missing)
        end
        if !isempty(missing)
            (extension == max_extensions ||
             !all(leg -> can_extend(getproperty(runs, leg)), missing)) &&
                error("production replay never covered every TSS window: $missing")
            terminal_warning(
                "Production replay coverage failed on extension ", extension,
                " for ", join(string.(missing), ", "), " | next=extend_production")
            extend_production!(runs, missing, rng;
                               label="coverage extension $(extension + 1)", leg_devices,
                               max_concurrent_legs)
            continue
        end
        result, decision = evaluate_and_decide(
            optimisation_gate -> evaluate_ensembles(
                optimisation_gate, runs, references, contexts;
                targets, parameter_training, validity_settings,
                optimiser_settings, replay_settings, optimise, charge_state,
                regularization_reference, equilibration_policy, replay_tasks,
                history_writer, epoch, validation_attempt=extension, on_evaluation,
                test_block_offset, jump),
            extension, max_extensions; optimise, extension_time=nothing,
            imprecise=evaluated -> !isempty(imprecise_target_legs(
                evaluated.fresh_loss_diagnostic, targets, runs,
                max_target_standard_error).legs))
        extended = Symbol[]
        if decision.reason == :target_precision
            imprecise = imprecise_target_legs(
                result.fresh_loss_diagnostic, targets, runs, max_target_standard_error)
            extended = imprecise.legs
            terminal_info("Target precision: ", join(
                ("$(e.label) SE=$(terminal_value(e.ratio)) scales" for e in imprecise.entries),
                ", "), " | limit=", terminal_value(max_target_standard_error),
                " scales | next=extend ", join(string.(extended), ", "))
        elseif decision.action == :extend_production
            # Only the gated legs (`fitted_legs`) can have failed the evaluation.
            gated = collect(fitted_legs(targets))
            failed = result.split.accepted ?
                [leg for leg in gated if !getproperty(result.diagnostics, leg).accepted] :
                gated
            failed = isempty(failed) ? gated : failed
            extended = filter(leg -> can_extend(getproperty(runs, leg)), failed)
            # The failed legs have used their own extensions.
            isempty(extended) && (decision = (;
                action=:stop_rejected, reason=:evaluation_invalid, extra_time=nothing))
        end
        report_production_decision(result, decision, legs)
        if !isnothing(history_writer)
            for leg in legs
                diagnostics = getproperty(result.diagnostics, leg)
                record_validity_diagnostic!(
                    history_writer;
                    epoch,
                    phase=:production_checkpoint,
                    leg,
                    attempt=extension + 1,
                    frozen_extension=extension,
                    status=result.evaluation_accepted ? :accepted : :rejected,
                    action=decision.action,
                    ess=diagnostics.ess,
                    fisher=diagnostics.fisher,
                    split=result.split,
                    archive_classification=result.archive_classification,
                    evaluation_valid=result.evaluation_valid,
                    evaluation_accepted=result.evaluation_accepted,
                    direction_ready=result.direction_ready,
                    decision_reason=decision.reason,
                    reference=diagnostics.reference,
                    parity=diagnostics.parity,
                    tss_standard_error_kbt=
                        getproperty(runs, leg).ready.readiness.max_standard_error_kbt,
                )
            end
        end
        decision.action == :extend_production ||
            return merge(result, (; production_decision=decision))
        extend_production!(runs, extended, rng;
                           label="production extension $(extension + 1) ($(decision.reason))",
                           leg_devices, max_concurrent_legs)
    end
    error("unreachable production loop")
end

function report_production_decision(result, decision, legs)
    split_checks = result.split.aggregation == :family_rms ?
        result.split.family_checks : result.split.checks
    failed_split = [get(check, :label, String(check.family))
                    for check in split_checks if !check.accepted]
    leg_summary(d) = "ESS=$(d.ess.reason) " *
        "parity_diagnostic=$(terminal_value(d.parity.max_abs_difference_kbt)) kT"
    legs_summary = join(("$leg $(leg_summary(getproperty(result.diagnostics, leg)))"
                         for leg in legs), " | ")
    terminal_info(
        "Checkpoint evaluation: ",
        result.evaluation_accepted ? "passed" : "failed",
        " | ", legs_summary,
        " | split=", result.split.reason,
        " | archive_direction=", result.archive_classification,
        " | optimisation_ready=", result.optimisation_ready,
        isempty(failed_split) ? "" : " ($(length(failed_split)) failed checks)",
        " | next=", decision.action, " (", decision.reason, ")")
    @logmsg XISTO_VERBOSE_LEVEL "Production validity details" diagnostics=result.diagnostics split=result.split failed_split next_action=decision.action
    return result
end
