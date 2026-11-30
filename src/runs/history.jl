using Dates

struct OptimisationHistorySettings
    enabled::Bool
    output_dir::String
    run_id::String
end

function OptimisationHistorySettings(; enabled=true,
                                     output_dir,
                                     run_id=Dates.format(now(), "yyyymmdd-HHMMSS"))
    return OptimisationHistorySettings(Bool(enabled), String(output_dir), String(run_id))
end

struct OptimisationHistoryWriter
    dir::String
    # Paths whose header this writer has already checked (`check_history_header`).
    checked_headers::Set{String}
    lock::ReentrantLock
end

OptimisationHistoryWriter(dir) =
    OptimisationHistoryWriter(String(dir), Set{String}(), ReentrantLock())

const OPTIMISATION_HISTORY_SCHEMA_VERSION = 53

"""The records of a CSV text: lines, except that a newline inside a quoted cell continues
the record."""
function csv_records(text)
    records = String[]
    start, quoted = 1, false
    for i in eachindex(text)
        c = text[i]
        if c == '"'
            quoted = !quoted
        elseif c == '\n' && !quoted
            push!(records, text[start:prevind(text, i)])
            start = nextind(text, i)
        end
    end
    start <= lastindex(text) && push!(records, text[start:end])
    return records
end

"""
Remove the rows of epochs after `last_epoch` from every history CSV of `dir` whose first
column is `epoch`: on resume, the rows that an epoch interrupted before its commit wrote, so
that its rerun does not add a second set. A file left with no rows is removed, so that it
starts again as a fresh run's would (`identifiability.csv`, say).
"""
function trim_history!(dir, last_epoch)
    for file in readdir(dir)
        endswith(file, ".csv") || continue
        path = joinpath(dir, file)
        records = csv_records(read(path, String))
        isempty(records) || first(split(first(records), ',')) == "epoch" || continue
        epoch_of(record) = tryparse(Int, first(split(record, ',')))
        kept = filter(r -> (e = epoch_of(r); isnothing(e) || e <= last_epoch), records[2:end])
        length(kept) == length(records) - 1 && continue
        terminal_info("Resume: removed ", length(records) - 1 - length(kept), " rows of epochs ",
                      "after ", last_epoch, " from ", file)
        isempty(kept) ? rm(path) :
            atomic_write(path, join([first(records); kept], '\n') * '\n')
    end
    return nothing
end

"""Fail before any simulation when resuming into a history of another schema."""
function check_history_schema(dir)
    schema_path = joinpath(dir, "history_schema.csv")
    if isfile(schema_path) && countlines(schema_path) >= 2
        previous = parse(Int, first(split(last(readlines(schema_path)), ',')))
        previous == OPTIMISATION_HISTORY_SCHEMA_VERSION || error(
            "history in $(dir) uses schema $(previous), not " *
            "$(OPTIMISATION_HISTORY_SCHEMA_VERSION); resume into a new run_id")
    end
    return nothing
end

function optimisation_history_writer(settings::OptimisationHistorySettings)
    settings.enabled || return nothing
    dir = joinpath(settings.output_dir, settings.run_id)
    mkpath(dir)
    check_history_schema(dir)
    writer = OptimisationHistoryWriter(dir)
    append_csv_row(writer, "history_schema.csv", (:schema_version, :run_id),
                   (; schema_version=OPTIMISATION_HISTORY_SCHEMA_VERSION, settings.run_id))
    return writer
end

csv_cell(x::Nothing) = ""
csv_cell(x::Missing) = ""
csv_cell(x::Symbol) = string(x)
csv_cell(x::AbstractFloat) = isfinite(x) ? repr(x) : string(x)
csv_cell(x) = string(x)

function csv_escape(x)
    s = csv_cell(x)
    if occursin(',', s) || occursin('"', s) || occursin('\n', s) || occursin('\r', s)
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

row_value(row, key::Symbol) = key in keys(row) ? getproperty(row, key) : nothing

"""
Refuse to append rows under a different header, e.g. when resuming a run
written by an older history schema, instead of silently misaligning columns.
"""
function check_history_header(writer::OptimisationHistoryWriter, path, headers)
    lock(writer.lock) do
        path in writer.checked_headers && return nothing
        if isfile(path) && filesize(path) > 0
            existing = readline(path)
            expected = join(String.(headers), ",")
            existing == expected || error(
                "history file $(path) has a header from a different schema " *
                "(current schema $(OPTIMISATION_HISTORY_SCHEMA_VERSION)); " *
                "resume into a new run_id instead of appending to it")
        end
        push!(writer.checked_headers, path)
        return nothing
    end
end

function append_csv_row(writer::OptimisationHistoryWriter, filename, headers, row)
    path = joinpath(writer.dir, filename)
    line = join((csv_escape(row_value(row, h)) for h in headers), ",")
    # Concurrent legs (`leg_devices`) write rows from several tasks.
    lock(writer.lock) do
        check_history_header(writer, path, headers)
        new_file = !isfile(path) || filesize(path) == 0
        open(path, "a") do io
            new_file && println(io, join(String.(headers), ","))
            println(io, line)
        end
    end
    return path
end

const MEMORY_HEADERS = (
    :epoch, :process_id, :phase, :frame_count, :gc_live_bytes, :current_rss_bytes,
    :max_rss_bytes,
)

function current_rss_bytes(pid=getpid())
    Sys.islinux() || return nothing
    status_path = "/proc/$(pid)/status"
    isfile(status_path) || return nothing
    for line in eachline(status_path)
        startswith(line, "VmRSS:") || continue
        return parse(Int, split(line)[2]) * 1024
    end
    return nothing
end

"""Host memory of this process at `phase` of `epoch` (`memory.csv`; no device memory)."""
record_memory!(writer::OptimisationHistoryWriter; epoch, phase, frame_count=nothing) =
    append_csv_row(writer, "memory.csv", MEMORY_HEADERS, (;
        epoch, process_id=getpid(), phase, frame_count, gc_live_bytes=Base.gc_live_bytes(),
        current_rss_bytes=current_rss_bytes(), max_rss_bytes=Sys.maxrss()))

"""
Free an in-process epoch's memory before the next one: a full collection, then glibc's
`malloc_trim`, which returns the freed heap to the OS (the collector alone leaves it with the
allocator). Records `memory.csv` rows before (`:epoch_returned`), after the collection
(`:after_gc`) and after the trim (`:after_trim`).
"""
function reclaim_epoch_memory!(writer::OptimisationHistoryWriter, epoch)
    record_memory!(writer; epoch, phase=:epoch_returned)
    GC.gc(true)
    record_memory!(writer; epoch, phase=:after_gc)
    # glibc only: elsewhere (musl, macOS, Windows) there is no `libc.so.6` to trim.
    libc = Sys.islinux() ? Libc.Libdl.dlopen("libc.so.6"; throw_error=false) : nothing
    trim = isnothing(libc) ? nothing :
        Libc.Libdl.dlsym(libc, :malloc_trim; throw_error=false)
    isnothing(trim) || ccall(trim, Cint, (Csize_t,), 0)
    record_memory!(writer; epoch, phase=:after_trim)
    return nothing
end

# One row per value: `fisher_*` per ensemble (no family or parameter), `gradient_norm` per
#   target family and trained parameter (no ensemble).
const IDENTIFIABILITY_HEADERS = (:epoch, :ensemble, :quantity, :family, :parameter, :value)

function record_identifiability!(writer::OptimisationHistoryWriter; epoch, rows)
    for row in rows
        append_csv_row(writer, "identifiability.csv", IDENTIFIABILITY_HEADERS,
                       merge((; epoch), row))
    end
    return nothing
end

# `test_*`: the replay chain's held-out frames (`replay_holdout_check`), empty without a test
#   split or for a trial that failed another check first: the loss at the current and the
#   proposed point and the test frames' ESS; on `chain_finished`, the test loss at the start
#   and the end of the chain (as `initial_loss` and `final_loss` on the training frames).
const OPTIMISER_EVENT_HEADERS = (
    :epoch, :proposal, :trial, :event, :scale, :line_search_accepted, :line_search_reason,
    :loss, :data_loss, :prior_loss, :proposed_loss, :proposed_data_loss,
    :proposed_prior_loss, :loss_change,
    :estimated_kl,
    :conditional_average_kl, :conditional_maximum_kl,
    :limiting_kl_leg, :limiting_kl_state,
    :frozen_bias_joint_kl, :between_state_kl, :raw_estimated_kl,
    :kl_scale, :raw_step_norm, :final_step_norm, :max_abs_gradient,
    :max_abs_delta, :gradient_norm, :min_ess_ratio, :min_ess,
    :min_ess_retention, :candidate_ess, :candidate_ess_retention, :max_weight,
    :support_label, :n_params, :n_fisher_modes, :n_kept_modes,
    :n_truncated_modes, :min_fisher_eigenvalue, :max_fisher_eigenvalue,
    :kl_target, :kl_interior_fraction,
    :step_kl_interior_target, :max_proposals,
    :cumulative_kl_before, :candidate_cumulative_kl,
    :cumulative_kl_after,
    :empirical_step_kl, :empirical_step_average_kl,
    :empirical_archive_kl, :empirical_archive_average_kl,
    :current_empirical_archive_kl, :empirical_kl_leg, :empirical_kl_state,
    :retry_scale_factor, :applied_retry_scale_factor, :proposal_applied,
    :stop_reason, :accepted_proposals,
    :initial_loss, :final_loss, :loss_improvement, :loss_improvement_per_kl,
    :regressed_families,
    :median_step_angle_deg, :kl_weighted_efficiency, :near_orthogonal,
    :test_loss, :test_proposed_loss, :test_min_ess, :test_candidate_ess,
    :test_initial_loss, :test_final_loss,
)

const OPTIMISER_CONTROL_HEADERS = (
    :epoch, :kl_target,
    :kl_interior_fraction, :max_proposals, :line_search_trials,
    :min_line_search_scale, :min_step_norm,
    :fisher_regularization, :eig_floor, :fisher_damping_gamma, :test_fraction,
    :test_patience, :loss,
)

# One row per target entry of each valid checkpoint evaluation (`attempt` counts its
#   production extensions). `standard_error` is the entry's delete-block jackknife error
#   (report only); `unit` is the unit of `value`, `reference` and `scale`; `monitored`
#   marks the entries of monitored (recorded, not fitted) targets.
const TARGET_VALUE_HEADERS = (
    :epoch, :phase, :attempt, :ensemble, :label, :family, :state, :value, :reference,
    :scale, :unit, :standard_error, :residual, :monitored,
)

const OPTIMISER_PARAMETER_HEADERS = (
    :epoch, :proposal, :trial, :event, :space, :parameter_name,
    :current_value, :proposed_value, :delta, :line_search_accepted, :line_search_reason,
)

# `test_*_value`: the target on the chain's held-out frames, as in OPTIMISER_EVENT_HEADERS.
const OPTIMISER_TARGET_HEADERS = (
    :epoch, :proposal, :trial, :event, :target_label, :current_value,
    :proposed_value, :reference, :tolerance, :family, :family_weight,
    :weight, :base_weight, :effective_weight, :current_residual,
    :proposed_residual, :line_search_accepted, :line_search_reason,
    :test_current_value, :test_proposed_value,
)

const OPTIMISER_EIGENVALUE_HEADERS = (
    :epoch, :proposal, :trial, :event, :mode, :eigenvalue, :gain, :kept,
    :eig_floor, :fisher_damping_gamma, :hard_floor_applied,
)

const EPOCH_EVENT_HEADERS = (
    :epoch, :previous_epoch, :event, :reason, :consequence, :parameter_source,
    :proposal, :trial, :leg, :step_count, :timestep,
    :bias_seed_policy, :bias_seed_status, :bias_seed_source,
    :bias_seed_reason, :bias_seed_max_abs, :bias_seed_norm,
    :atom_mass_signature, :constraint_masses_valid, :elapsed_seconds,
)

# One row per adaptive readiness check (`adaptive_readiness`) and per leg of each production
#   checkpoint evaluation (`production_checkpoint`). On checkpoint rows, `reference_*` is the
#   replay reference's largest log-weight difference from the sampled window mixtures (above
#   the tolerance the evaluation is an error) and `parity_diagnostic_*` the replay/TSS
#   parity of the production frames with its delete-block jackknife SE and upper bound
#   (point + t·SE, t the 95 % two-sided Student t quantile of n_blocks - 1 degrees of
#   freedom, which assumes independent blocks),
#   `uncertainty_reason` and `tss_standard_error_kbt` (the readiness check's largest TSS
#   free-energy SE of the bias frozen for production; NaN with readiness off): report only,
#   no decision reads them. Schema 53 (2026-11-23) dropped the parity gate: the
#   `parity_probe` and `replay_reference` rows, the parity threshold and lower bound, and
#   renamed the parity columns.
const VALIDITY_DIAGNOSTIC_HEADERS = (
    :epoch, :phase, :leg, :attempt, :frozen_extension, :status, :action,
    :max_tss_standard_error_kbt, :max_tss_standard_error_threshold_kbt,
    :ess_reason, :ess_accepted, :min_target_ess, :min_target_ess_retention,
    :candidate_ess, :candidate_ess_retention, :max_weight,
    :fisher_accepted, :fisher_min_eigenvalue, :fisher_max_eigenvalue,
    :fisher_condition_estimate, :split_reason, :split_accepted,
    :archive_classification, :evaluation_valid, :evaluation_accepted,
    :direction_ready, :decision_reason,
    :reference_max_log_weight_difference_kbt, :reference_tolerance_kbt,
    :parity_diagnostic_max_abs_difference_kbt, :parity_diagnostic_standard_error_kbt,
    :parity_diagnostic_upper_bound_kbt, :parity_diagnostic_n_blocks,
    :parity_diagnostic_requested_n_blocks, :parity_diagnostic_uncertainty_reason,
    :parity_diagnostic_tss_standard_error_kbt,
)

const SPLIT_DIAGNOSTIC_HEADERS = (
    :epoch, :attempt, :scope, :label, :family, :first_value, :second_value,
    :difference, :tolerance, :normalized_difference, :difference_standard_error,
    :weight, :score, :threshold, :noise_threshold, :significance, :noise_status,
    :n_targets, :accepted,
)

const OPTIMISER_MONITORING_HEADERS = (
    :epoch, :proposal, :trial, :event, :objective, :family,
    :current_loss, :proposed_loss, :loss_change,
    :line_search_accepted, :line_search_reason,
)

const ARCHIVE_REACHABILITY_HEADERS = (
    :epoch, :attempt, :scope, :reachability_fraction, :minimum_fraction,
    :low_reachability, :gates_optimisation, :classification,
)

# `phase` is `checkpoint` (evaluate_optimisation_epoch, sensitivity weighting)
# or `production_data` (water production loop, before any replay summary).
const EQUILIBRATION_HEADERS = (
    :epoch, :attempt, :phase, :leg, :replica, :series, :series_type, :family,
    :n_frames, :t0_frames, :t0_ns, :fraction, :g_full, :g_kept, :g_late,
    :neff_0, :neff_t0, :neff_gain, :material, :delta, :delta_source,
    :delta_extrapolated, :weighting, :controls_cut, :anticorrelation_flag,
    :block_frames, :block_to_g_ratio, :replica_t0, :would_be_not_equilibrated, :mode,
)

record_epoch_event!(writer::OptimisationHistoryWriter; epoch, event,
                    previous_epoch=nothing, reason=nothing, consequence=nothing,
                    parameter_source=nothing, proposal=nothing, trial=nothing,
                    leg=nothing, step_count=nothing, timestep=nothing,
                    bias_seed_policy=nothing, bias_seed_status=nothing,
                    bias_seed_source=nothing,
                    bias_seed_reason=nothing,
                    bias_seed_max_abs=nothing, bias_seed_norm=nothing,
                    atom_mass_signature=nothing, constraint_masses_valid=nothing,
                    elapsed_seconds=nothing) =
    append_csv_row(writer, "epoch_events.csv", EPOCH_EVENT_HEADERS,
                   (; epoch, previous_epoch, event, reason, consequence,
                      parameter_source, proposal, trial, leg, step_count, timestep,
                      bias_seed_policy, bias_seed_status, bias_seed_source,
                      bias_seed_reason, bias_seed_max_abs, bias_seed_norm,
                      atom_mass_signature, constraint_masses_valid, elapsed_seconds))

# One row per jump step (`event = step`, after the chain: B or the chain end C, and why) and
#   per judgement of a jump by the next epoch's fresh loss (`event = judgement`). Losses are
#   fresh-archive losses over every fitted family; `predicted_loss` is the loss of A's fresh
#   target values moved by the model's change at B, without the noise bias of that loss
#   under `expected_loss` (`predicted_change` = it − `loss_start`).
#   `model_change` and `model_change_at_c` are the model's loss changes at B and C on its own
#   (training-frame) base, which decide B; `chain_change` is the chain's predicted change
#   (report only). `delta_s` is B's physical Fisher–Rao distance, `latent_delta_s` the
#   solve's. `steering`, `guarded` and `family_snr` (`family=snr` pairs) are joined with `;`.
#   `rule` is the `JumpStep` rule; with `expected_loss`, `effective_weights` (`family=weight`),
#   `expected_gain` (B's expected realised gain, the predicted gain less the shortfall) and
#   `shortfall` (S at B) describe the step, and `kappa` (`family=κ`), `curvature`
#   (`family=λ`, the curvature weights) and the shortfall fraction's coefficients β
#   (`shortfall_linear`) and γ (`shortfall_distance`, per unit Δs) with their SDs are the
#   learnt state after the row's update (a judgement's, or the step's held-out frames').
#   Schema 52 added `curvature`, renamed `shortfall_quadratic` and dropped the
#   unused `gain_slope`. `check_status` is each leg's status in the
#   model check at C (`leg_change_standard_errors`: `estimated`,
#   `training_frames_after_<status>` or `unavailable_<status>`).
const JUMP_STEP_HEADERS = (
    :epoch, :event, :decision, :reason, :consequence, :radius, :next_radius, :delta_s,
    :latent_delta_s, :chain_delta_s, :loss_start, :loss_start_se, :predicted_loss,
    :predicted_change, :model_change, :model_change_at_c, :chain_change, :actual_loss,
    :actual_loss_se, :rho, :median_abs_z, :guard_ratio, :steering, :guarded, :family_snr,
    :rule, :effective_weights, :expected_gain, :shortfall, :kappa, :curvature,
    :shortfall_linear, :shortfall_distance, :shortfall_linear_sd, :shortfall_distance_sd,
    :check_status,
)

"""Append one row to `jump_steps.csv` (`JUMP_STEP_HEADERS`)."""
function record_jump_step!(writer::OptimisationHistoryWriter; epoch, event, row...)
    joined(x) = x isa AbstractDict ?
        join(("$(k)=$(csv_cell(Float64(x[k])))" for k in sort!(collect(keys(x)))), ';') :
        x isa AbstractVector ? join(string.(x), ';') : x
    return append_csv_row(writer, "jump_steps.csv", JUMP_STEP_HEADERS,
                          merge((; epoch, event), map(joined, values(row))))
end

function record_validity_diagnostic!(writer::OptimisationHistoryWriter;
                                     epoch, phase, leg, attempt, status, action,
                                     frozen_extension=nothing, readiness=nothing,
                                     reference=nothing, parity=nothing,
                                     tss_standard_error_kbt=nothing,
                                     ess=nothing, fisher=nothing, split=nothing,
                                     archive_classification=nothing,
                                     evaluation_valid=nothing,
                                     evaluation_accepted=nothing,
                                     direction_ready=nothing,
                                     decision_reason=nothing)
    append_csv_row(writer, "validity_diagnostics.csv", VALIDITY_DIAGNOSTIC_HEADERS, (;
        epoch, phase, leg, attempt, frozen_extension, status, action,
        max_tss_standard_error_kbt=maybe_get(readiness, :max_standard_error_kbt),
        max_tss_standard_error_threshold_kbt=maybe_get(readiness, :threshold_kbt),
        ess_reason=maybe_get(ess, :reason),
        ess_accepted=maybe_get(ess, :accepted),
        min_target_ess=maybe_get(ess, :min_target_ess),
        min_target_ess_retention=maybe_get(ess, :min_target_ess_retention),
        candidate_ess=maybe_get(ess, :candidate_ess),
        candidate_ess_retention=maybe_get(ess, :candidate_ess_retention),
        max_weight=maybe_get(ess, :max_weight),
        fisher_accepted=maybe_get(fisher, :accepted),
        fisher_min_eigenvalue=maybe_get(fisher, :min_eigenvalue),
        fisher_max_eigenvalue=maybe_get(fisher, :max_eigenvalue),
        fisher_condition_estimate=maybe_get(fisher, :condition_estimate),
        split_reason=maybe_get(split, :reason),
        split_accepted=maybe_get(split, :accepted),
        archive_classification,
        evaluation_valid,
        evaluation_accepted,
        direction_ready,
        decision_reason,
        reference_max_log_weight_difference_kbt=maybe_get(reference, :max_abs_difference_kbt),
        reference_tolerance_kbt=maybe_get(reference, :threshold_kbt),
        parity_diagnostic_max_abs_difference_kbt=maybe_get(parity, :max_abs_difference_kbt),
        parity_diagnostic_standard_error_kbt=maybe_get(parity, :standard_error_kbt),
        parity_diagnostic_upper_bound_kbt=maybe_get(parity, :upper_bound_kbt),
        parity_diagnostic_n_blocks=maybe_get(parity, :n_blocks),
        parity_diagnostic_requested_n_blocks=maybe_get(parity, :requested_n_blocks),
        parity_diagnostic_uncertainty_reason=maybe_get(parity, :uncertainty_reason),
        parity_diagnostic_tss_standard_error_kbt=tss_standard_error_kbt,
    ))
end

function record_split_diagnostics!(writer::OptimisationHistoryWriter;
                                   epoch, attempt, split)
    significance = get(split, :significance, nothing)
    noise_status = get(split, :noise_status, nothing)
    isempty(split.checks) && append_csv_row(
        writer, "split_diagnostics.csv", SPLIT_DIAGNOSTIC_HEADERS, (;
            epoch, attempt, scope=:summary, label=split.reason, family=nothing,
            threshold=nothing, significance, noise_status, n_targets=0,
            accepted=split.accepted))
    for check in split.checks
        append_csv_row(writer, "split_diagnostics.csv", SPLIT_DIAGNOSTIC_HEADERS, (;
            epoch, attempt, scope=:target, label=check.label, family=check.family,
            check.first_value, check.second_value, check.difference, check.tolerance,
            check.normalized_difference,
            difference_standard_error=get(check, :difference_standard_error, nothing),
            check.weight, score=nothing, threshold=1.0,
            noise_threshold=get(check, :noise_threshold, nothing), significance,
            noise_status, n_targets=1,
            accepted=split.aggregation == :per_target ? check.accepted : nothing))
    end
    for check in split.family_checks
        append_csv_row(writer, "split_diagnostics.csv", SPLIT_DIAGNOSTIC_HEADERS, (;
            epoch, attempt, scope=:family, label=String(check.family),
            family=check.family, first_value=nothing, second_value=nothing,
            difference=nothing, tolerance=nothing, normalized_difference=nothing,
            difference_standard_error=nothing, weight=nothing, check.score,
            check.threshold, noise_threshold=get(check, :noise_threshold, nothing),
            significance, noise_status, check.n_targets, check.accepted))
    end
    return nothing
end

family_list(families) = isnothing(families) ? nothing : join(string.(families), ';')

"""
Report-only archive reachability of one checkpoint (`archive_reachability`).
`gates_optimisation` is always `false`: reachability gates nothing.
"""
function record_archive_reachability!(writer::OptimisationHistoryWriter;
                                      epoch, attempt, archive_classification,
                                      reachability)
    for row in reachability.rows
        append_csv_row(writer, "archive_reachability.csv",
                       ARCHIVE_REACHABILITY_HEADERS, (;
            epoch, attempt, row.scope,
            reachability_fraction=row.reachability,
            minimum_fraction=reachability.minimum_fraction,
            row.low_reachability, gates_optimisation=false,
            classification=archive_classification))
    end
    return nothing
end

"""One row per replica and series of a stage-1 equilibration report."""
function record_equilibration!(writer::OptimisationHistoryWriter;
                               epoch, attempt, phase, report)
    for replica in report.replicas, row in replica.series
        append_csv_row(writer, "equilibration.csv", EQUILIBRATION_HEADERS, (;
            epoch, attempt, phase, replica.leg, replica.replica,
            row.series, row.series_type, row.family, row.n_frames,
            t0_frames=row.t0, row.t0_ns, row.fraction, row.g_full, row.g_kept, row.g_late,
            row.neff_0, row.neff_t0, row.neff_gain, row.material,
            replica.delta, replica.delta_source, replica.delta_extrapolated,
            row.weighting, row.controls_cut, row.anticorrelation_flag,
            row.block_frames, row.block_to_g_ratio, replica_t0=replica.t0,
            replica.would_be_not_equilibrated, report.mode))
    end
    return nothing
end

function optimiser_fisher_modes(fisher, settings::OptimiserSettings)
    factor = fisher_factorization(fisher, settings)
    return factor.eigenvalues, factor.gains, factor.keep
end

function record_parameter_rows!(writer::OptimisationHistoryWriter; epoch, proposal,
                                trial, event, space, names, current, proposed,
                                accepted=nothing, reason=nothing)
    for (name, current_value, proposed_value) in zip(names, current, proposed)
        append_csv_row(
            writer,
            "optimizer_parameters.csv",
            OPTIMISER_PARAMETER_HEADERS,
            (;
                epoch, proposal, trial, event, space,
                parameter_name=name,
                current_value,
                proposed_value,
                delta=proposed_value - current_value,
                line_search_accepted=accepted,
                line_search_reason=reason,
            ),
        )
    end
end

function record_charge_parameter_rows!(writer::OptimisationHistoryWriter; epoch, proposal,
                                       trial, event, charge_map, current, proposed,
                                       accepted=nothing, reason=nothing)
    current_rows = charge_history_rows(charge_map, current)
    proposed_rows = charge_history_rows(charge_map, proposed)
    # One block per space, in the order the spaces first appear.
    for space in unique(row.space for row in current_rows)
        in_space = findall(row -> row.space == space, current_rows)
        record_parameter_rows!(
            writer; epoch, proposal, trial, event, space,
            names=[current_rows[i].name for i in in_space],
            current=[current_rows[i].value for i in in_space],
            proposed=[proposed_rows[i].value for i in in_space], accepted, reason)
    end
end

function record_parameter_state!(writer::OptimisationHistoryWriter; epoch, proposal,
                                 trial, event, latent_names, latent_values,
                                 physical_names, physical_values, charge_map=nothing)
    record_parameter_rows!(
        writer;
        epoch, proposal, trial, event,
        space=:latent,
        names=latent_names,
        current=latent_values,
        proposed=latent_values,
    )
    record_parameter_rows!(
        writer;
        epoch, proposal, trial, event,
        space=:physical_active,
        names=physical_names,
        current=physical_values,
        proposed=physical_values,
    )
    isnothing(charge_map) || record_charge_parameter_rows!(
        writer; epoch, proposal, trial, event, charge_map,
        current=latent_values, proposed=latent_values)
end

function record_optimizer_trial!(writer::OptimisationHistoryWriter; epoch, proposal,
                                 trial, event, scale, step::OptimiserStep,
                                 support::SupportDiagnostics,
                                 targets::OptimisationTargets, proposed_values,
                                 physical_names, current_physical,
                                 proposed_physical, settings::OptimiserSettings,
                                 replay_settings=nothing, kl_context=nothing,
                                 retry_scale_factor=nothing,
                                 applied_retry_scale_factor=nothing,
                                 charge_map=nothing, test=nothing)
    accepted = step.acceptance.accepted
    reason = step.acceptance.reason
    proposed_loss = step.proposed_loss
    loss_change = isnothing(proposed_loss) ? nothing : proposed_loss - step.loss
    data_loss = objective(targets).loss
    prior_loss = sum(
        (loss for (name, loss) in step.component_losses
         if startswith(String(name), "regularization"));
        init=zero(data_loss))
    proposed_data_loss = target_loss_for_values(proposed_values, targets)
    proposed_prior_loss = isnothing(step.proposed_component_losses) ?
        zero(proposed_data_loss) :
        sum(
            (loss for (name, loss) in step.proposed_component_losses
             if startswith(String(name), "regularization"));
            init=zero(proposed_data_loss))
    effective_weights = effective_target_weights(targets)
    d = step.diagnostics
    kl = step.kl_diagnostics
    append_csv_row(
        writer,
        "optimizer_events.csv",
        OPTIMISER_EVENT_HEADERS,
        (;
            epoch, proposal, trial, event, scale,
            line_search_accepted=accepted, line_search_reason=reason,
            loss=step.loss,
            data_loss,
            prior_loss,
            proposed_loss,
            proposed_data_loss,
            proposed_prior_loss,
            loss_change,
            estimated_kl=step.estimated_kl,
            conditional_average_kl=kl.average,
            conditional_maximum_kl=kl.maximum,
            limiting_kl_leg=kl.limiting_leg,
            limiting_kl_state=kl.limiting_state,
            frozen_bias_joint_kl=kl.joint,
            between_state_kl=kl.between,
            raw_estimated_kl=d.raw_estimated_kl,
            kl_scale=d.kl_scale,
            raw_step_norm=d.raw_step_norm,
            final_step_norm=d.final_step_norm,
            max_abs_gradient=d.max_abs_gradient,
            max_abs_delta=d.max_abs_delta,
            gradient_norm=norm(step.gradient),
            min_ess_ratio=support.min_ess_ratio,
            min_ess=support.min_ess,
            min_ess_retention=support.min_ess_retention,
            candidate_ess=support.candidate_ess,
            candidate_ess_retention=support.candidate_ess_retention,
            max_weight=support.max_weight,
            support_label=support.label,
            n_params=d.n_params,
            n_fisher_modes=d.n_fisher_modes,
            n_kept_modes=d.n_kept_modes,
            n_truncated_modes=d.n_truncated_modes,
            min_fisher_eigenvalue=d.min_fisher_eigenvalue,
            max_fisher_eigenvalue=d.max_fisher_eigenvalue,
            kl_target=settings.kl_target,
            kl_interior_fraction=maybe_get(replay_settings, :kl_interior_fraction),
            step_kl_interior_target=isnothing(replay_settings) ? nothing :
                settings.kl_target * replay_settings.kl_interior_fraction,
            max_proposals=maybe_get(replay_settings, :max_proposals),
            cumulative_kl_before=maybe_get(kl_context, :cumulative_before),
            candidate_cumulative_kl=maybe_get(kl_context, :candidate_cumulative),
            cumulative_kl_after=nothing,
            empirical_step_kl=maybe_get(kl_context, :empirical_step_kl),
            empirical_step_average_kl=maybe_get(
                kl_context, :empirical_step_average_kl),
            empirical_archive_kl=maybe_get(kl_context, :empirical_archive_kl),
            empirical_archive_average_kl=maybe_get(
                kl_context, :empirical_archive_average_kl),
            current_empirical_archive_kl=maybe_get(
                kl_context, :current_empirical_archive_kl),
            empirical_kl_leg=maybe_get(kl_context, :empirical_kl_leg),
            empirical_kl_state=maybe_get(kl_context, :empirical_kl_state),
            retry_scale_factor,
            applied_retry_scale_factor,
            proposal_applied=nothing, stop_reason=nothing,
            regressed_families=family_list(
                get(step.aggregation, :regressed_components, nothing)),
            test_loss=maybe_get(test, :current_loss),
            test_proposed_loss=maybe_get(test, :loss),
            test_min_ess=maybe_get(test, :min_ess),
            test_candidate_ess=maybe_get(test, :candidate_ess),
        ),
    )
    record_parameter_rows!(
        writer;
        epoch, proposal, trial, event,
        space=:latent,
        names=step.param_names,
        current=step.params,
        proposed=step.proposed_params,
        accepted,
        reason,
    )
    record_parameter_rows!(
        writer;
        epoch, proposal, trial, event,
        space=:physical_active,
        names=physical_names,
        current=current_physical,
        proposed=proposed_physical,
        accepted,
        reason,
    )
    isnothing(charge_map) || record_charge_parameter_rows!(
        writer; epoch, proposal, trial, event, charge_map,
        current=step.params, proposed=step.proposed_params, accepted, reason)

    for i in eachindex(targets.values)
        append_csv_row(
            writer,
            "optimizer_targets.csv",
            OPTIMISER_TARGET_HEADERS,
            (;
                epoch, proposal, trial, event,
                target_label=targets.labels[i],
                current_value=targets.values[i],
                proposed_value=proposed_values[i],
                reference=targets.references[i],
                tolerance=targets.tolerances[i],
                family=targets.families[i],
                family_weight=targets.family_weights[i],
                weight=targets.weights[i],
                base_weight=targets.weights[i],
                effective_weight=effective_weights[i],
                current_residual=step.residuals[i],
                proposed_residual=(proposed_values[i] - targets.references[i]) / targets.tolerances[i],
                line_search_accepted=accepted,
                line_search_reason=reason,
                test_current_value=isnothing(test) ? nothing : test.current_values[i],
                test_proposed_value=isnothing(test) ? nothing : test.values[i],
            ),
        )
    end

    values, gains, keep = optimiser_fisher_modes(step.fisher, settings)
    for mode in eachindex(values)
        append_csv_row(
            writer,
            "optimizer_eigenvalues.csv",
            OPTIMISER_EIGENVALUE_HEADERS,
            (; epoch, proposal, trial, event, mode, eigenvalue=values[mode],
               gain=gains[mode], kept=keep[mode], eig_floor=settings.eig_floor,
               settings.fisher_damping_gamma,
               hard_floor_applied=isnothing(settings.fisher_damping_gamma)),
        )
    end
end

function record_optimizer_controls!(writer::OptimisationHistoryWriter; epoch,
                                    settings::OptimiserSettings,
                                    replay_settings, loss::AbstractLoss)
    path = joinpath(writer.dir, "optimizer_controls.csv")
    isfile(path) && any(line -> first(split(line, ','; limit=2)) == string(epoch),
                        Iterators.drop(eachline(path), 1)) && return path
    return append_csv_row(writer, "optimizer_controls.csv", OPTIMISER_CONTROL_HEADERS, (;
        epoch, settings.kl_target,
        replay_settings.kl_interior_fraction, replay_settings.max_proposals,
        replay_settings.line_search_trials, replay_settings.min_line_search_scale,
        replay_settings.min_step_norm,
        settings.fisher_regularization, settings.eig_floor,
        settings.fisher_damping_gamma, replay_settings.test_fraction,
        replay_settings.test_patience, loss=repr(loss)))
end

"""
Rows of `target_values.csv`: every entry's value and standard error at one evaluation
(`monitored=true` for the entries of a problem's monitored targets).
"""
function record_target_values!(writer::OptimisationHistoryWriter; epoch, phase, attempt,
                               target_set, values, standard_errors, monitored=false)
    for (i, entry) in pairs(target_set.entries)
        append_csv_row(writer, "target_values.csv", TARGET_VALUE_HEADERS, (;
            epoch, phase, attempt, entry.ensemble, entry.label, entry.family,
            state=target_set.entry_states[i], value=values[i],
            reference=target_set.references[i], scale=target_set.scales[i],
            unit=entry.unit == NoUnits ? "" : string(entry.unit),
            standard_error=standard_errors[i],
            residual=(values[i] - target_set.references[i]) / target_set.scales[i],
            monitored))
    end
    return nothing
end

function record_optimizer_kl_outcome!(writer::OptimisationHistoryWriter; epoch,
                                      proposal, event, settings,
                                      replay_settings, cumulative_before,
                                      cumulative_after, step=nothing,
                                      kl_context=nothing, proposal_applied=nothing,
                                      stop_reason=nothing,
                                      accepted_proposals=nothing, initial_loss=nothing,
                                      final_loss=nothing, chain_efficiency=nothing,
                                      test=nothing, test_initial_loss=nothing,
                                      test_final_loss=nothing)
    candidate_kl = isnothing(step) ? nothing : step.estimated_kl
    diagnostics = isnothing(step) ? nothing : step.kl_diagnostics
    candidate_cumulative = maybe_get(kl_context, :candidate_cumulative)
    isnothing(candidate_cumulative) && (candidate_cumulative = cumulative_after)
    loss_improvement = isnothing(initial_loss) || isnothing(final_loss) ? nothing :
        initial_loss - final_loss
    loss_improvement_per_kl = isnothing(loss_improvement) || cumulative_after <= 0 ?
        nothing : loss_improvement / cumulative_after
    return append_csv_row(writer, "optimizer_events.csv", OPTIMISER_EVENT_HEADERS, (;
        epoch, proposal, trial=nothing, event, scale=nothing,
        line_search_accepted=isnothing(step) ? nothing : step.acceptance.accepted,
        line_search_reason=isnothing(step) ? nothing : step.acceptance.reason,
        loss=isnothing(step) ? nothing : step.loss,
        proposed_loss=isnothing(step) ? nothing : step.proposed_loss,
        loss_change=isnothing(step) || isnothing(step.proposed_loss) ? nothing :
            step.proposed_loss - step.loss,
        estimated_kl=candidate_kl,
        conditional_average_kl=maybe_get(diagnostics, :average),
        conditional_maximum_kl=maybe_get(diagnostics, :maximum),
        limiting_kl_leg=maybe_get(diagnostics, :limiting_leg),
        limiting_kl_state=maybe_get(diagnostics, :limiting_state),
        frozen_bias_joint_kl=maybe_get(diagnostics, :joint),
        between_state_kl=maybe_get(diagnostics, :between),
        kl_target=settings.kl_target,
        kl_interior_fraction=replay_settings.kl_interior_fraction,
        step_kl_interior_target=
            settings.kl_target * replay_settings.kl_interior_fraction,
        max_proposals=replay_settings.max_proposals,
        cumulative_kl_before=cumulative_before,
        candidate_cumulative_kl=candidate_cumulative,
        cumulative_kl_after=cumulative_after,
        empirical_step_kl=maybe_get(kl_context, :empirical_step_kl),
        empirical_step_average_kl=maybe_get(
            kl_context, :empirical_step_average_kl),
        empirical_archive_kl=maybe_get(kl_context, :empirical_archive_kl),
        empirical_archive_average_kl=maybe_get(
            kl_context, :empirical_archive_average_kl),
        current_empirical_archive_kl=maybe_get(
            kl_context, :current_empirical_archive_kl),
        empirical_kl_leg=maybe_get(kl_context, :empirical_kl_leg),
        empirical_kl_state=maybe_get(kl_context, :empirical_kl_state),
        retry_scale_factor=nothing, applied_retry_scale_factor=nothing,
        proposal_applied, stop_reason, accepted_proposals,
        initial_loss, final_loss, loss_improvement, loss_improvement_per_kl,
        regressed_families=isnothing(step) ? nothing : family_list(
            get(step.aggregation, :regressed_components, nothing)),
        median_step_angle_deg=maybe_get(chain_efficiency, :median_step_angle_deg),
        kl_weighted_efficiency=maybe_get(chain_efficiency, :kl_weighted_efficiency),
        near_orthogonal=maybe_get(chain_efficiency, :near_orthogonal),
        test_loss=maybe_get(test, :current_loss), test_proposed_loss=maybe_get(test, :loss),
        test_min_ess=maybe_get(test, :min_ess),
        test_candidate_ess=maybe_get(test, :candidate_ess),
        test_initial_loss, test_final_loss))
end

"""
Per-family losses for one trial, for monitoring only; they never enter an
acceptance decision. `objective` is `:full_monitoring` (the chain's frames) or
`:test_split` (its held-out frames).
"""
function record_monitoring_losses!(writer::OptimisationHistoryWriter; epoch, proposal,
                                   trial, event, step, target_set, current_values,
                                   proposed_values, objective=:full_monitoring)
    current = monitoring_family_losses(target_set, current_values)
    proposed = monitoring_family_losses(target_set, proposed_values)
    isnothing(current) && return nothing
    row(family, current_loss, proposed_loss) = append_csv_row(
        writer, "optimizer_monitoring.csv", OPTIMISER_MONITORING_HEADERS, (;
            epoch, proposal, trial, event, objective, family,
            current_loss, proposed_loss,
            loss_change=isnothing(proposed_loss) ? nothing : proposed_loss - current_loss,
            line_search_accepted=step.acceptance.accepted,
            line_search_reason=step.acceptance.reason))
    for family in target_families(target_set)
        row(family, current[family], isnothing(proposed) ? nothing : proposed[family])
    end
    row(:total, sum(values(current)),
        isnothing(proposed) ? nothing : sum(values(proposed)))
    return nothing
end

maybe_get(x, key::Symbol) =
    isnothing(x) ? nothing : hasproperty(x, key) ? getproperty(x, key) : nothing
