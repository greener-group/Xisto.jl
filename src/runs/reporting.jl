using Logging

# More detailed than Info, but less noisy than Julia's Debug level. This lets a
# pipeline expose Xisto diagnostics without also enabling dependency debug logs.
const XISTO_VERBOSE_LEVEL = LogLevel(-500)

terminal_value(x::AbstractFloat) = isfinite(x) ? string(round(x; sigdigits=4)) : string(x)
terminal_value(x) = string(x)

function terminal_info(parts...)
    @info join(string.(parts))
    return nothing
end

function terminal_warning(parts...; io=stderr)
    println(io, "Warning: ", join(string.(parts)))
    return nothing
end

function report_gate(name; accepted, status=nothing, metric=nothing, threshold=nothing,
                     next_action=nothing)
    parts = String["$name: ", accepted ? "passed" : "failed"]
    isnothing(status) || push!(parts, " ($status)")
    isnothing(metric) || push!(parts, " | observed=$(terminal_value(metric))")
    isnothing(threshold) || push!(parts, " | threshold=$(terminal_value(threshold))")
    isnothing(next_action) || push!(parts, " | next=$(next_action)")
    return terminal_info(parts...)
end

function report_optimisation(epoch, optimisation; parameters_changed, next_action)
    steps = optimisation.accepted_steps
    parts = Any[
        "Epoch ", epoch, " optimisation: accepted proposals=", length(steps),
        " | stop=", optimisation.stop_reason,
    ]
    isempty(steps) || append!(
        parts,
        (" | loss=", terminal_value(first(steps).loss),
         " -> ", terminal_value(last(steps).proposed_loss)))
    hasproperty(optimisation, :cumulative_kl) && append!(parts, (
        " | cumulative_KL=", terminal_value(optimisation.cumulative_kl),
        " | step_KL_target=", terminal_value(optimisation.kl_target)))
    hasproperty(optimisation, :empirical_archive_kl) &&
        !isnothing(optimisation.empirical_archive_kl) && append!(parts, (
            " | empirical_archive_KL=",
            terminal_value(optimisation.empirical_archive_kl)))
    append!(parts, (
        " | parameters=", parameters_changed ? :changed : :unchanged,
        " | next=", next_action,
    ))
    return terminal_info(parts...)
end

function report_optimisation_kl(context; step, kl_context, kl_target,
                                kl_interior_fraction=1.0,
                                retry_scale_factor=nothing,
                                applied_retry_scale_factor=nothing)
    diagnostics = step.kl_diagnostics
    parts = Any[
        optimisation_progress_label(context),
        " KL audit: max_state=", terminal_value(diagnostics.maximum),
        " | step_interior=", terminal_value(kl_target * kl_interior_fraction),
        " | step_ceiling=", terminal_value(kl_target),
        " | average=", terminal_value(diagnostics.average),
        " | limiting=", diagnostics.limiting_leg, ":", diagnostics.limiting_state,
        " | frozen_joint=", terminal_value(diagnostics.joint),
        " | between=", terminal_value(diagnostics.between),
        " | summed_step_KL=",
        terminal_value(kl_context.candidate_cumulative),
    ]
    isnothing(kl_context.empirical_step_kl) || append!(parts, (
        " | empirical_step=", terminal_value(kl_context.empirical_step_kl),
        " | current_archive=",
        terminal_value(kl_context.current_empirical_archive_kl),
        " | empirical_archive=", terminal_value(kl_context.empirical_archive_kl),
        " | limiting=", kl_context.empirical_kl_leg, ":",
        kl_context.empirical_kl_state))
    isnothing(retry_scale_factor) || append!(parts, (
        " | retry_requested=", terminal_value(retry_scale_factor),
        " | retry_applied=", terminal_value(applied_retry_scale_factor)))
    return terminal_info(parts...)
end

function optimisation_progress_label(context)
    epoch = get(context, :epoch, nothing)
    proposal = get(context, :proposal, nothing)
    label = isnothing(epoch) ? "Optimisation" : "Epoch $(epoch) optimisation"
    return isnothing(proposal) ? label : "$(label) proposal $(proposal)"
end

function report_optimisation_proposal(context; current_loss, max_trials)
    return terminal_info(
        optimisation_progress_label(context),
        ": loss=", terminal_value(current_loss),
        " | evaluating up to ", max_trials, " trials",
    )
end

function report_replay_gradient(context, phase::Symbol)
    message = phase === :started ? "rebuilding replay gradients" :
              phase === :finished ? "replay gradients ready" :
              throw(ArgumentError("unknown replay-gradient phase $(phase)"))
    return terminal_info(optimisation_progress_label(context), ": ", message)
end

function report_optimisation_trial(context; trial, max_trials, scale, step, support,
                                   elapsed_seconds)
    status = step.acceptance.accepted ? :accepted : :rejected
    parts = Any[
        optimisation_progress_label(context),
        " trial ", trial, "/", max_trials,
        ": scale=", terminal_value(scale),
        " | loss=", terminal_value(step.loss),
        " -> ", terminal_value(step.proposed_loss),
        " | line_search=", status, " (", step.acceptance.reason, ")",
    ]
    isnothing(support.min_ess_ratio) ||
        append!(parts, (" | min_ess_ratio=", terminal_value(support.min_ess_ratio)))
    isnothing(support.candidate_ess) ||
        append!(parts, (" | candidate_ess=", terminal_value(support.candidate_ess)))
    append!(parts, (
        " | max_state_KL=", terminal_value(step.estimated_kl),
        " | average_KL=", terminal_value(step.kl_diagnostics.average),
        " | limiting=", step.kl_diagnostics.limiting_leg, ":",
        step.kl_diagnostics.limiting_state,
        " | elapsed=", terminal_value(elapsed_seconds), " s",
    ))
    return terminal_info(parts...)
end
