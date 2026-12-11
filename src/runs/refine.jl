export refine!
public RefinementResult, EpochRecord

# Supervisor-side history: fresh-archive losses, replay calibration, epoch outcomes.

const FRESH_LOSS_HEADERS = (
    :epoch, :evaluated_checkpoint_epoch, :loss, :standard_error,
    :n_blocks, :requested_n_blocks, :status,
)
# `monitored` rows are the families of monitored targets, combined over the monitored
#   families alone; the fitted rows sum to the fresh loss.
const FRESH_FAMILY_LOSS_HEADERS = (
    :epoch, :evaluated_checkpoint_epoch, :family, :loss, :standard_error,
    :n_blocks, :status, :monitored,
)
const REPLAY_CALIBRATION_HEADERS = (
    :epoch, :parent_checkpoint_epoch, :family, :predicted_initial,
    :predicted_final, :predicted_change, :change_se, :fresh_parent,
    :fresh_candidate, :fresh_parent_se, :fresh_candidate_se, :realised_change,
    :error, :error_se, :z, :cumulative_error, :cumulative_se,
    :cumulative_se_method, :cumulative_z, :same_sign_streak,
    :accepted_proposals, :warning,
)
function record_fresh_loss!(writer; epoch, checkpoint, diagnostic)
    isnothing(writer) && return nothing
    return append_csv_row(writer, "fresh_losses.csv", FRESH_LOSS_HEADERS, (;
        epoch,
        evaluated_checkpoint_epoch=isnothing(checkpoint) ? nothing : checkpoint.epoch,
        diagnostic.loss,
        diagnostic.standard_error,
        diagnostic.n_blocks,
        diagnostic.requested_n_blocks,
        diagnostic.status,
    ))
end

function record_fresh_family_losses!(writer; epoch, checkpoint, diagnostic)
    isnothing(writer) && return nothing
    monitored = get(diagnostic, :monitored, nothing)
    for (is_monitored, losses) in ((false, diagnostic), (true, monitored))
        isnothing(losses) && continue
        family_losses = get(losses, :family_losses, Dict{Symbol,Float64}())
        for family in sort!(collect(keys(family_losses)))
            append_csv_row(writer, "fresh_family_losses.csv", FRESH_FAMILY_LOSS_HEADERS, (;
                epoch,
                evaluated_checkpoint_epoch=isnothing(checkpoint) ? nothing : checkpoint.epoch,
                family,
                loss=family_losses[family],
                standard_error=losses.family_standard_errors[family],
                losses.n_blocks,
                losses.status,
                monitored=is_monitored,
            ))
        end
    end
    return nothing
end

"""Rows of a history CSV written before `first_epoch`, as header => cell dicts."""
function previous_history_rows(writer, filename, first_epoch)
    isnothing(writer) && return Dict{String,String}[]
    path = joinpath(writer.dir, filename)
    isfile(path) || return Dict{String,String}[]
    lines = readlines(path)
    length(lines) >= 2 || return Dict{String,String}[]
    header = split(first(lines), ',')
    rows = [Dict(zip(header, split(line, ','))) for line in lines[2:end]]
    return filter(row -> parse(Int, row["epoch"]) < first_epoch, rows)
end

parse_history_float(cell) = isempty(cell) ? NaN : parse(Float64, cell)

"""
One family's replay calibration after the chain of epoch `epoch - 1`: its replay-
predicted change against the change between the fresh archives of epochs
`epoch - 1` and `epoch`.
"""
function replay_calibration_row(family, epoch, prediction, parent, candidate)
    predicted_initial = prediction.initial[family]
    predicted_final = prediction.final[family]
    predicted_change = predicted_final - predicted_initial
    fresh_parent = parent.family_losses[family]
    fresh_candidate = candidate.family_losses[family]
    fresh_parent_se = parent.family_standard_errors[family]
    fresh_candidate_se = candidate.family_standard_errors[family]
    realised_change = fresh_candidate - fresh_parent
    error = realised_change - predicted_change
    error_se = hypot(fresh_parent_se, fresh_candidate_se)
    return (; epoch, family, predicted_initial, predicted_final, predicted_change,
            change_se=Float64(get(prediction.change_standard_errors, family, NaN)),
            fresh_parent, fresh_candidate, fresh_parent_se, fresh_candidate_se,
            realised_change, error, error_se, z=error / error_se,
            accepted_proposals=prediction.accepted_proposals)
end

"""
Cumulative calibration of one family over its rows, oldest first. Realised changes
telescope over consecutive epochs, so each run of consecutive rows contributes the
variance of its first parent and last candidate fresh loss plus its predicted-change
variances. Without every change SE, fall back to `sqrt(Σ error_se²)`.
"""
function replay_calibration_cumulative(rows)
    cumulative_error = sum(row.error for row in rows)
    conservative = any(row -> !isfinite(row.change_se), rows)
    variance = if conservative
        sum(abs2(row.error_se) for row in rows)
    else
        sum(pairs(rows)) do (i, row)
            starts = i == 1 || rows[i - 1].epoch != row.epoch - 1
            ends = i == length(rows) || rows[i + 1].epoch != row.epoch + 1
            abs2(row.change_se) + (starts ? abs2(row.fresh_parent_se) : 0.0) +
                (ends ? abs2(row.fresh_candidate_se) : 0.0)
        end
    end
    cumulative_se = sqrt(variance)
    current = last(rows)
    same_sign_streak = 0
    if abs(current.z) > 1
        for row in Iterators.reverse(rows)
            abs(row.z) > 1 && sign(row.error) == sign(current.error) || break
            same_sign_streak += 1
        end
    end
    return (; cumulative_error, cumulative_se,
            cumulative_se_method=conservative ? :conservative : :telescoping,
            cumulative_z=cumulative_error / cumulative_se, same_sign_streak)
end

function replay_calibration_warning(cumulative)
    large_z = abs(cumulative.cumulative_z) > 3
    streak = cumulative.same_sign_streak >= 4
    return large_z && streak ? :cumulative_z_and_streak :
           large_z ? :cumulative_z : streak ? :same_sign_streak : nothing
end

"""Per-family calibration rows already recorded before `first_epoch`, oldest first."""
function previous_replay_calibration(writer, first_epoch)
    history = Dict{Symbol,Vector{NamedTuple}}()
    for row in previous_history_rows(writer, "replay_calibration.csv", first_epoch)
        push!(get!(history, Symbol(row["family"]), NamedTuple[]), (;
            epoch=parse(Int, row["epoch"]),
            (Symbol(name) => parse_history_float(row[name]) for name in (
                "error", "error_se", "change_se", "fresh_parent_se",
                "fresh_candidate_se", "z"))...))
    end
    foreach(rows -> sort!(rows; by=row -> row.epoch), values(history))
    return history
end

"""
Report-only calibration of the previous chain's replay prediction against the
fresh losses; rows are recorded only when both fresh archives were estimated.
"""
function record_replay_calibration!(writer, history; epoch, parent_checkpoint,
                                    prediction, parent, candidate)
    parent.status == :estimated && candidate.status == :estimated || return nothing
    families = sort!(collect(intersect(
        keys(prediction.initial), keys(parent.family_losses),
        keys(candidate.family_losses))))
    for family in families
        row = replay_calibration_row(family, epoch, prediction, parent, candidate)
        rows = push!(get!(history, family, NamedTuple[]), row)
        cumulative = replay_calibration_cumulative(rows)
        warning = replay_calibration_warning(cumulative)
        if !isnothing(warning)
            terminal_warning(
                "Replay calibration drift at epoch ", epoch, " | family=", family,
                " | cumulative error=", terminal_value(cumulative.cumulative_error),
                " (z=", terminal_value(cumulative.cumulative_z), ")",
                " | same-sign streak=", cumulative.same_sign_streak,
                " | consequence=reported_only")
            isnothing(writer) || record_epoch_event!(
                writer; epoch, event=:replay_calibration_warning, reason=family,
                consequence=:reported_only)
        end
        isnothing(writer) || append_csv_row(
            writer, "replay_calibration.csv", REPLAY_CALIBRATION_HEADERS, merge(row, (;
                parent_checkpoint_epoch=isnothing(parent_checkpoint) ? nothing :
                    parent_checkpoint.epoch,
                cumulative..., warning)))
    end
    return nothing
end

function continue_after_epoch(result, validation_only)
    validation_only && return false
    result.optimisation_ready || return false
    optimisation = result.optimisation
    isnothing(optimisation) && return false
    return !isempty(optimisation.accepted_steps)
end

"""
Whether training continues after an epoch whose chain kept no step, given the consecutive
no-step epochs before it (`previous`) and `max_no_step_epochs`: `(; no_step, count, action)`
with `count` the consecutive no-step epochs including this one and `action` `:resample`
(keep the parameters, sample afresh) or `:no_step_limit` (end training); `action` is
`nothing` for an epoch that kept a step, ran no chain or is a validation epoch.
"""
function no_step_outcome(result, validation_only, previous, max_no_step_epochs)
    optimisation = validation_only ? nothing : result.optimisation
    no_step = !isnothing(optimisation) && isempty(optimisation.accepted_steps)
    count = no_step ? previous + 1 : 0
    action = !no_step ? nothing : count <= max_no_step_epochs ? :resample : :no_step_limit
    return (; no_step, count, action)
end

function report_epoch_outcome(epoch, result, validation_only; no_step_action=nothing)
    validation_only && return false
    optimisation = result.optimisation
    if isnothing(optimisation)
        terminal_info(
            "Epoch ", epoch, " complete | no optimisation",
            " | checkpoint=", result.evaluation_accepted ? :accepted : :rejected,
            " | direction=", result.direction_ready ? :ready : :unready,
            " | next=stop")
        return false
    end
    changed = continue_after_epoch(result, false)
    report_optimisation(
        epoch, optimisation;
        parameters_changed=changed,
        next_action=changed ? :start_fresh_macro_epoch :
                    no_step_action == :resample ? :resample_unchanged_parameters :
                    something(no_step_action, :stop),
    )
    return changed || no_step_action == :resample
end

"""
Outcome of one epoch of [`refine!`](@ref): whether its archive evaluation was accepted and
direction-ready, its fresh-archive loss and standard error, the replay chain's accepted
proposals and stop reason (`:no_chain` without a chain), and the production decision.
"""
struct EpochRecord
    epoch::Int
    validation::Bool
    evaluation_accepted::Bool
    direction_ready::Bool
    fresh_loss::Float64
    fresh_loss_se::Float64
    accepted_proposals::Int
    stop_reason::Symbol
    decision::Symbol
end

"""
What [`refine!`](@ref) returns: the run directory, the records of the epochs this call ran,
the latest trained parameters (the union container of every ensemble's parameters; the run's
result, which `checkpoints/final.toml` points to) and, as a diagnostic, the
checkpoint with the lowest fresh-archive loss (`best_epoch`, `best_parameters`, `best_loss`;
`nothing`, `nothing`, `Inf` when no evaluation was accepted).
"""
struct RefinementResult
    run_dir::String
    epochs::Vector{EpochRecord}
    parameters::FFParameterSet{Float64}
    best_epoch::Union{Nothing,Int}
    best_parameters::Union{Nothing,FFParameterSet{Float64}}
    best_loss::Float64
end

"""
The RNG of `epoch` of a run with `seed`: a deterministic function of `(seed, epoch)`, stable
within a Julia minor version, so a resumed run samples as the uninterrupted one would.
"""
epoch_rng(seed::Integer, epoch::Integer) = MersenneTwister(
    UInt32[UInt64(seed) & 0xffffffff, UInt64(seed) >> 32, UInt32(epoch)])

"""
    refine!(build_problem, algorithm::ReplayTrustRegion; run_dir, n_epochs,
            n_validation_epochs=1, seed, resume=false, show_progress=false,
            validation=nothing, convergence=nothing, leg_devices=nothing,
            max_concurrent_legs=nothing, initial_parameters=nothing,
            initial_parameters_source=nothing) -> RefinementResult

Refine the parameters of the [`RefinementProblem`](@ref) that `build_problem()` returns.
Up to `n_epochs` training epochs run; the run stops early when an epoch's evaluation is
invalid or not direction-ready, when more than `algorithm.max_no_step_epochs` epochs in a
row keep no step of their chain (until then such an epoch keeps its parameters and the next
one samples afresh), or, with `convergence` (a [`ConvergenceRule`](@ref); `nothing`, the
default, is off), when training has converged. Then `n_validation_epochs`
validation epochs evaluate the latest trained parameters. Each epoch samples every ensemble
at the current parameters, evaluates the archives and, in training epochs, runs the replay
chain. With `n_epochs = 0` nothing is trained: the validation epochs evaluate the starting
parameters (`epoch-000`).
Resuming with `n_epochs` at or below the run's last training epoch ends training there: the
validation epochs follow at once, and a later resume keeps that end (a larger `n_epochs`
then has no effect), so an interrupted validation does not restart training. A run that
reached the `n_epochs` it was started (or last resumed) with trains on when resumed with
a larger one.

- `run_dir` (required) holds the history, `metadata.toml` and the checkpoints (plain TOML
  and CSV). A fresh run needs it absent or empty; `resume=true` continues after its latest
  committed checkpoint and refuses a checkpoint whose schema, seed, ensembles, state
  counts, parameter names or loss differ. Changed algorithm settings and epoch counts are
  allowed and recorded in `metadata.toml`. A resume removes what an interrupted epoch left:
  its history rows and temporary checkpoint. Only one `refine!` call works on a `run_dir` at
  a time (`.supervisor.lock`).
- `seed`: each epoch's RNG is a function of `(seed, epoch)`.
- Every epoch runs in this process. `build_problem` is called once, and the validation's
  `build_problem`, if it has its own, once; both problems stay in memory for the run. After
  each epoch a full collection runs and the freed heap is returned to the OS (`memory.csv`
  phases `epoch_returned`, `after_gc`, `after_trim`), so the next epoch starts with the
  memory the run had before the previous one.
- `validation`, if given, is a NamedTuple with `build_problem` and/or `algorithm` used for
  the validation epochs instead of the training ones (each defaults to the training one):
  training epochs can sample little, validation epochs, whose numbers are the run's
  results, at full precision. The validation problem must have the training problem's
  ensembles (their states and settings other than stage lengths and frame intervals),
  targets, monitored targets, family weights and parameters; this is checked at setup, and
  the validation algorithm and problem are recorded in `metadata.toml` (`validation`).
- `initial_parameters`, if given, are the values (by name: a dictionary or an
  `FFParameterSet`, or a zero-argument function returning them, called only by the setup of
  a fresh run) that a fresh run starts from instead of the force field's: one per
  parameter of the problem's union container, and equal to the problem's own for every
  parameter it does not train. They become `epoch-000`. The regularisation reference stays
  the problem's own (force-field) values of the trained parameters; `epoch-000` records it
  (`regularization_reference.csv`), so that the first epoch does not take the starting
  values as the reference. Ignored on resume. `initial_parameters_source` (text, e.g. the
  checkpoint they came from) is recorded with them in `metadata.toml`
  (`run.initial_parameters`).
- `leg_devices` (`nothing`, the default: the legs are sampled one after the other, on the
  arrays `build_problem` made) samples the legs of each epoch concurrently, one task per
  leg, each on its own device. It maps leg names to placements (a `NamedTuple` or a
  dictionary): `:cpu` (CPU arrays), a CUDA device ordinal (0-based, as `CuDevice(i)`; needs
  `using CUDA`, which loads Xisto's CUDA extension) or `:keep` (the arrays `build_problem`
  made); a `default` entry places the legs not listed (otherwise `:keep`), e.g.
  `(complex=0, guest_liquid=1, vacuum=:cpu, default=1)`. Several legs may share a GPU (each
  task has its own CUDA stream). Unknown legs or devices are an `ArgumentError`. Each leg's
  template systems are converted once per run (Molly's `System(sys; array_type)`), for the
  validation problem too; each leg then equilibrates, adapts until ready and samples its
  production in its task, under its device, and each production extension round samples
  its legs likewise; the joint decisions and the replay wait for every leg. At most
  `max_concurrent_legs` (`nothing`: all) legs run at once. Concurrent legs show no progress
  bars. A leg's failure stops the legs not yet started; the running ones finish, then the
  first failure (in leg order) is rethrown as the original exception. Placement does not
  change the sampling: on CPU arrays, concurrent and serial runs are identical. Run Julia
  with enough threads for the concurrent legs and each leg's `md_threads`.
"""
function refine!(build_problem, algorithm::ReplayTrustRegion; run_dir::AbstractString,
                 n_epochs::Integer, n_validation_epochs::Integer=1, seed::Integer,
                 resume::Bool=false, show_progress::Bool=false,
                 validation=nothing, initial_parameters=nothing,
                 initial_parameters_source=nothing,
                 convergence::Union{Nothing,ConvergenceRule}=nothing,
                 leg_devices=nothing, max_concurrent_legs::Union{Nothing,Integer}=nothing)
    check_leg_devices(leg_devices, max_concurrent_legs)
    validation = validation_settings(validation, build_problem, algorithm)
    start = (; initial_parameters, initial_parameters_source)
    n_epochs >= 0 || throw(ArgumentError("n_epochs must be non-negative, got $n_epochs"))
    n_validation_epochs >= 0 || throw(ArgumentError(
        "n_validation_epochs must be non-negative, got $n_validation_epochs"))
    0 <= seed <= typemax(UInt64) ||
        throw(ArgumentError("seed must be a non-negative 64-bit integer, got $seed"))
    run_dir = String(rstrip(normpath(abspath(run_dir)), '/'))
    refuse_pre_package_run(run_dir)
    if resume
        isfile(joinpath(checkpoints_dir(run_dir), "latest.toml")) || throw(ArgumentError(
            "cannot resume: $(run_dir) has no committed checkpoint (checkpoints/latest.toml)"))
    else
        isdir(run_dir) && !isempty(readdir(run_dir)) && throw(ArgumentError(
            "run_dir $(run_dir) is not empty; pass resume=true to continue its run"))
    end
    mkpath(run_dir)
    return with_supervisor_lock(run_dir) do
        resume && remove_interrupted_leftovers(run_dir)
        if resume
            # Training that a resume ended (an example's --stop-training) stays ended;
            #   only its validation epochs are left.
            recorded = recorded_n_epochs(run_dir)
            latest = read_checkpoint_header(run_dir, latest_checkpoint_epoch(run_dir))
            if recorded.stopped && latest.validation_index == 0 &&
               recorded.n_epochs <= latest.epoch < n_epochs
                terminal_warning("Resume: training was stopped at epoch ", latest.epoch,
                                 " (n_epochs=", recorded.n_epochs, "); n_epochs=", n_epochs,
                                 " has no effect")
                n_epochs = recorded.n_epochs
            end
        end
        # Before setup, which records metadata changes on resume.
        check_history_schema(run_dir)
        problem = built_problem(build_problem)
        # Before the setup writes anything: unknown legs are refused, and a failed
        #   conversion leaves the run directory untouched.
        placements = leg_placements(keys(problem.ensembles), leg_devices)
        ensembles = placed_ensembles(problem.ensembles, placements)
        # Built once; without a validation `build_problem` of its own, the training problem.
        validation = isnothing(validation) ? nothing :
            (; validation.algorithm,
             problem=validation.build_problem === build_problem ? problem :
                     built_problem(validation.build_problem))
        setup_run!(run_dir, problem, algorithm; resume, seed, n_epochs, n_validation_epochs,
                   validation, start, convergence)
        # The rows of an epoch interrupted before its commit; it runs again.
        resume && trim_history!(run_dir, latest_checkpoint_epoch(run_dir))
        writer = optimisation_history_writer(OptimisationHistorySettings(
            ; output_dir=dirname(run_dir), run_id=basename(run_dir)))
        # Placed once for the run; the validation problem has the training problem's legs
        #   (`setup_run!`) and, if it is the training problem, its placed ensembles.
        training_run = epoch_worker_run(problem, algorithm; run_dir, seed, show_progress,
                                        writer, ensembles, max_concurrent_legs,
                                        leg_devices=run_devices(ensembles, placements))
        validation_ensembles = isnothing(validation) || validation.problem === problem ?
            ensembles : placed_ensembles(validation.problem.ensembles, placements)
        validation_run = isnothing(validation) ? training_run :
            epoch_worker_run(validation.problem, validation.algorithm; run_dir, seed,
                             show_progress, writer, max_concurrent_legs,
                             ensembles=validation_ensembles,
                             leg_devices=run_devices(validation_ensembles, placements))
        execute = request -> begin
            response = run_epoch_worker(
                request.validation_index > 0 ? validation_run : training_run, request)
            reclaim_epoch_memory!(writer, request.epoch)
            response
        end
        supervise_run!(execute, run_dir; seed, writer, resume, n_epochs, n_validation_epochs,
                       convergence)
    end
end

"""
`validation` as `(; build_problem, algorithm)` with the training ones as defaults, or
`nothing`.
"""
function validation_settings(validation, build_problem, algorithm)
    isnothing(validation) && return nothing
    validation isa NamedTuple && issubset(keys(validation), (:build_problem, :algorithm)) ||
        throw(ArgumentError("validation must be a NamedTuple with build_problem and/or " *
                            "algorithm, got $(repr(validation))"))
    validation_algorithm = get(validation, :algorithm, algorithm)
    validation_algorithm isa ReplayTrustRegion || throw(ArgumentError(
        "validation.algorithm must be a ReplayTrustRegion, got $(typeof(validation_algorithm))"))
    return (; build_problem=get(validation, :build_problem, build_problem),
            algorithm=validation_algorithm)
end

"""
Throw an `ArgumentError` unless `validation_problem` matches `problem` in everything but the
ensembles' stages (lengths, frame intervals, replicas) and the split tolerances: ensembles
and their states, targets, monitored targets, family weights and parameters.
"""
function check_validation_problem(problem, validation_problem)
    training = problem_metadata(problem)
    validation = problem_metadata(validation_problem)
    without_stages(ensembles) = Dict(leg => filter(p -> first(p) != "stages", m)
                                     for (leg, m) in ensembles)
    differing = String[]
    without_stages(training["ensembles"]) == without_stages(validation["ensembles"]) ||
        push!(differing, "ensembles")
    for key in ("targets", "monitored_targets", "family_weights", "parameters")
        training[key] == validation[key] || push!(differing, key)
    end
    isempty(differing) || throw(ArgumentError(
        "the validation problem must match the training problem except in stage settings " *
        "and split tolerances; it differs in $(join(differing, ", "))"))
    return nothing
end

"""
The state of `epoch-000`: the problem's own parameters, or `initial_parameters` (checked by
name against the problem's container) with the problem's trained values as the
regularisation reference.
"""
function initial_checkpoint_state(problem, initial_parameters)
    container = problem.container
    isnothing(initial_parameters) && return checkpoint_state(; epoch=0, parameters=copy(container))
    given = Dict{String,Float64}(String(name) => Float64(value)
                                 for (name, value) in pairs(initial_parameters))
    names = collect(keys(container))
    missing_names = setdiff(names, keys(given))
    unknown = setdiff(keys(given), names)
    isempty(missing_names) && isempty(unknown) || throw(ArgumentError(
        "initial_parameters must name every parameter of the problem and no other; " *
        "missing: $(sort!(missing_names)), unknown: $(sort!(collect(unknown)))"))
    fixed = sort!([name for name in names
                   if !(name in problem.active_names) && given[name] != container[name]])
    isempty(fixed) || throw(ArgumentError(
        "initial_parameters differ from the problem's values of parameters it does not " *
        "train: $(fixed)"))
    parameters = FFParameterSet(container.schema, [given[name] for name in names])
    reference = Dict{String,Float64}(name => container[name] for name in problem.active_names)
    return checkpoint_state(; epoch=0, parameters, regularization_reference=reference)
end

function built_problem(build_problem)
    problem = build_problem()
    problem isa RefinementProblem || throw(ArgumentError(
        "build_problem must return a RefinementProblem, got $(typeof(problem))"))
    return problem
end

"""
Prepare `run_dir` for the epochs of `problem`: on resume, check the latest checkpoint
against the problem (before anything is written) and record changed settings in
`metadata.toml`; on a fresh run, write `metadata.toml` and commit the initial parameters
(`start.initial_parameters`, see [`refine!`](@ref), or the problem's own) as `epoch-000`.
`validation` is `nothing` or `(; algorithm, problem)` with the problem already built.
"""
function setup_run!(run_dir, problem, algorithm; resume, seed, n_epochs, n_validation_epochs,
                    validation=nothing,
                    start=(; initial_parameters=nothing, initial_parameters_source=nothing),
                    convergence=nothing)
    isnothing(validation) || check_validation_problem(problem, validation.problem)
    if resume
        latest = read_latest_checkpoint(run_dir, problem; seed)
        record_metadata_changes!(
            run_dir, algorithm, problem; epoch=latest.epoch + 1, n_epochs, n_validation_epochs,
            convergence,
            training_finished=latest.validation_index > 0 || !latest.continue_training)
    else
        given = start.initial_parameters isa Function ? start.initial_parameters() :
                                                         start.initial_parameters
        initial = initial_checkpoint_state(problem, given)
        mkpath(checkpoints_dir(run_dir))
        write_run_metadata(run_dir, problem, algorithm; seed, n_epochs, n_validation_epochs,
                           convergence,
                           validation,
                           initial_parameters=isnothing(given) ? nothing :
                               something(start.initial_parameters_source, ""))
        commit_checkpoint!(run_dir, 0, write_temporary_checkpoint(run_dir, problem, initial;
                                                                  seed))
    end
    return nothing
end

"""
The supervisor's epoch loop over committed checkpoints, which it reads without the problem:
`execute(request)` runs one epoch and returns its
response; the supervisor records the fresh losses, the replay calibration, the convergence
evidence and `best.toml`, commits the epoch's checkpoint and decides whether to continue
(`convergence`: a [`ConvergenceRule`](@ref) or `nothing`).
"""
function supervise_run!(execute, run_dir; seed, writer, resume, n_epochs, n_validation_epochs,
                        convergence=nothing)
    state = read_checkpoint_header(run_dir, latest_checkpoint_epoch(run_dir))
    terminal_info("Xisto run: ", run_dir, " | mode=", resume ? :resumed : :fresh,
                  " | next epoch=", state.epoch + 1)
    run = (; execute, run_dir, seed, writer, convergence, n_epochs,
           calibration_history=previous_replay_calibration(writer, state.epoch + 1),
           convergence_evidence=previous_convergence_evidence(writer, state.epoch + 1))
    records = EpochRecord[]
    best = read_best(run_dir)
    best_loss = Ref(isnothing(best) ? Inf : Float64(best["loss"]))

    if state.validation_index == 0
        # A resumed run that trains further has no result yet.
        rm(joinpath(checkpoints_dir(run_dir), "final.toml"); force=true)
        converged = training_converged(run.convergence_evidence, convergence)
        while state.continue_training && state.epoch < n_epochs && isnothing(converged)
            state, record = refinement_epoch!(run, state; epoch=state.epoch + 1,
                                              validation_index=0, best_loss)
            push!(records, record)
            converged = training_converged(run.convergence_evidence, convergence)
        end
        # Only when the rule ended training, not a chain without a step or `n_epochs`.
        isnothing(converged) || !state.continue_training || state.epoch >= n_epochs ||
            record_training_converged!(writer, converged)
        training = state
    else
        training = read_checkpoint_header(run_dir, state.evaluated_epoch)
    end
    # Training that ended on a jump's B, which no epoch judged, ends on its C: the result's
    #   parameters and the validation epochs (`run_epoch_worker`) take C.
    training.jump_pending && record_unjudged_jump!(writer, training.epoch)
    for validation_index in (state.validation_index + 1):n_validation_epochs
        terminal_info("Epoch ", state.epoch + 1, " | final validation ", validation_index,
                      "/", n_validation_epochs, " of the parameters of epoch ", training.epoch)
        validated, record = refinement_epoch!(run, training; epoch=state.epoch + 1,
                                              validation_index, best_loss)
        push!(records, record)
        state = validated
    end

    best = read_best(run_dir)
    best_epoch = isnothing(best) ? nothing : Int(best["epoch"])
    best_parameters = isnothing(best_epoch) ? nothing :
        read_checkpoint_parameters(run_dir, best_epoch)
    terminal_info("Xisto run complete: ", run_dir, " | epochs this call=",
                  length(records), " | latest checkpoint=", checkpoint_dirname(state.epoch))
    final_file = training.jump_pending ? "jump_fallback_parameters.csv" : "parameters.csv"
    parameters = read_checkpoint_parameters(run_dir, training.epoch; file=final_file)
    commit_final!(run_dir, training.epoch, final_file)
    return RefinementResult(run_dir, records, parameters, best_epoch, best_parameters,
                            best_loss[])
end

"""
One epoch from the committed checkpoint `input` (its header): run it through `run.execute`,
record the supervisor-side history, update `best.toml` and commit the epoch's checkpoint.
Returns the committed checkpoint's header and the epoch's record.
"""
function refinement_epoch!(run, input; epoch, validation_index, best_loss)
    validation = validation_index > 0
    # No jump is taken in the last training epoch: no later epoch would judge it.
    response = run.execute((; kind=:epoch, epoch, run.run_dir, run.seed, validation_index,
                            input_epoch=input.epoch,
                            last_training_epoch=!validation && epoch >= run.n_epochs))
    (; writer) = run
    diagnostic = response.diagnostic
    evaluated = (; epoch=input.epoch)
    try
        record_fresh_loss!(writer; epoch, checkpoint=evaluated, diagnostic)
        record_fresh_family_losses!(writer; epoch, checkpoint=evaluated, diagnostic)
        if !validation
            # A rejected jump's fresh loss evaluates parameters the run abandons: no evidence.
            push!(run.convergence_evidence, convergence_evidence(
                epoch, input.epoch, get(response, :jump_rejected, false) ?
                    merge(diagnostic, (; status=:jump_rejected)) : diagnostic,
                response.prediction))
            record_convergence!(writer, run.convergence_evidence, run.convergence)
        end
        calibration = input.calibration
        if !validation && !isnothing(calibration)
            record_replay_calibration!(
                writer, run.calibration_history; epoch,
                parent_checkpoint=(; epoch=calibration.evaluated_epoch),
                prediction=calibration.prediction, parent=calibration.fresh,
                candidate=diagnostic)
        end
        # best.toml first: it points at the already committed input, and a rerun of this
        #   epoch after a crash repeats it.
        loss = Float64(diagnostic.loss)
        if !validation && response.record.evaluation_accepted && isfinite(loss) &&
           loss < best_loss[]
            best_loss[] = loss
            commit_best!(run.run_dir, input.epoch, loss; epoch)
        end
    catch
        # The epoch stays uncommitted; a resume repeats it.
        rm(response.checkpoint; recursive=true, force=true)
        rethrow()
    end
    commit_checkpoint!(run.run_dir, epoch, response.checkpoint)
    return read_checkpoint_header(run.run_dir, epoch), response.record
end

"""
The union container `input` with each ensemble's trained values of `result` (the chain's
ensembles: the ones `fitted_legs` names).
"""
function trained_container(input, problem, result, contexts)
    parameters = copy(input)
    for leg in keys(result.final_parameters)
        final = getproperty(result.final_parameters, leg)
        for name in active_parameter_names(getproperty(contexts, leg))
            parameters[name] = Float64(final[name])
        end
    end
    return parameters
end

function epoch_record(epoch, validation, result)
    optimisation = result.optimisation
    diagnostic = result.fresh_loss_diagnostic
    return EpochRecord(
        epoch, validation, result.evaluation_accepted, result.direction_ready,
        Float64(diagnostic.loss), Float64(diagnostic.standard_error),
        isnothing(optimisation) ? 0 : length(optimisation.accepted_steps),
        isnothing(optimisation) ? :no_chain : Symbol(something(optimisation.stop_reason, :none)),
        result.production_decision.action)
end

"""
Fisher rank and condition of each ensemble's replay Fisher matrix, and the norm of each
target family's scaled gradients (`∂value/∂θ / scale`) for every trained parameter, from one
evaluated archive; fitted targets and their ensembles only. Report only.
"""
function identifiability_rows(problem, result, references, tolerance)
    rows = NamedTuple[]
    for leg in fitted_legs(problem.target_set)
        summary = getproperty(result.summaries, leg)
        summary.weights isa MBARReplayWeights || continue
        fisher = tss_candidate_fisher(getproperty(references, leg), summary).fisher
        eigenvalues = abs.(Float64.(eigvals(Symmetric(Matrix(fisher)))))
        above = filter(>(tolerance), eigenvalues)
        condition = isempty(above) ? Inf : maximum(eigenvalues) / minimum(above)
        for (quantity, value) in (:fisher_n_parameters => length(eigenvalues),
                                  :fisher_rank => length(above),
                                  :fisher_condition_number => condition,
                                  :fisher_max_eigenvalue => maximum(eigenvalues; init=0.0))
            push!(rows, (; ensemble=leg, quantity, family=nothing, parameter=nothing, value))
        end
    end
    targets = optimisation_targets(problem.target_set, references, result.summaries;
                                   parameter_names=problem.active_names)
    for family in unique(targets.families)
        members = findall(==(family), targets.families)
        for (k, name) in pairs(problem.active_names)
            value = norm(targets.gradients[i, k] / targets.tolerances[i] for i in members)
            push!(rows, (; ensemble=nothing, quantity=:gradient_norm, family, parameter=name,
                         value=Float64(value)))
        end
    end
    return rows
end

"""The identifiability report of the run's first evaluated archive, before its chain."""
function record_first_identifiability!(run, epoch, result, references)
    run.identifiability_pending[] && result.evaluation_valid || return nothing
    run.identifiability_pending[] = false
    try
        rows = identifiability_rows(run.problem, result, references,
                                    run.settings.validity.fisher_min_eigenvalue_tolerance)
        record_identifiability!(run.writer; epoch, rows)
        for row in rows
            row.quantity in (:fisher_rank, :fisher_condition_number) && terminal_info(
                "Identifiability: ", row.ensemble, " ", row.quantity, "=",
                terminal_value(row.value), " | consequence=reported_only")
        end
    catch err
        err isa InterruptException && rethrow()
        @warn "Recording the identifiability report failed" exception=(err, catch_backtrace())
    end
    return nothing
end

"""
What [`run_epoch_worker`](@ref) needs to run the epochs of `problem`: `ensembles` are the
ones it samples (the problem's, placed by `leg_devices`).
"""
epoch_worker_run(problem, algorithm; run_dir, seed, show_progress, writer,
                 ensembles=problem.ensembles, leg_devices=nothing,
                 max_concurrent_legs=nothing) =
    (; problem, settings=internal_settings(algorithm), run_dir, seed, writer, show_progress,
     identifiability_pending=Ref(false), ensembles, leg_devices, max_concurrent_legs)

"""
The worker side of one epoch (`request`): from the committed checkpoint
`request.input_epoch`, sample, evaluate and (training only) run the chain; record the
epoch's history; write its checkpoint into a temporary directory. Returns the response:
the epoch's record, its fresh-loss diagnostic and the temporary checkpoint.
"""
function run_epoch_worker(run, request)
    (; problem, settings, writer) = run
    (; epoch, validation_index) = request
    input = read_epoch_checkpoint(run.run_dir, request.input_epoch, problem; seed=run.seed)
    validation = validation_index > 0
    # Training that ended on a jump's B, which no epoch judged, is validated at its C.
    if validation && !isnothing(input.jump) && !isnothing(input.jump.pending)
        terminal_info("Epoch ", epoch, " | validating the chain end C of epoch ", input.epoch,
                      " (its jump to B was never judged)")
        input = merge(input, (; parameters=input.jump.pending.fallback_parameters,
                              charge_state=input.jump.pending.fallback_charge_state,
                              jump=merge(input.jump, (; pending=nothing))))
    end
    # Decided per epoch.
    run.identifiability_pending[] = !isfile(joinpath(run.run_dir, "identifiability.csv"))
    validation || terminal_info("Epoch ", epoch, " | optimisation")
    legs = keys(problem.ensembles)
    # The force field's own values need no injection; given `initial_parameters` do.
    initial = input.epoch == 0 && values(input.parameters) == values(problem.container)
    record_epoch_event!(
        writer; epoch, event=validation ? :validation_epoch_started : :epoch_started,
        parameter_source=initial ? :initial_force_field : :checkpoint_parameters)
    record_memory!(writer; epoch, phase=:epoch_started)
    # The jump step's state (`JumpStep`): its radius and a pending jump, from the checkpoint.
    #   `learning` is the learnt state of `rule = :expected_loss` (κ_f, λ_f, β, γ).
    jump_state = something(input.jump,
        (; radius=settings.jump.initial_radius, pending=nothing, learning=nothing))
    jump = validation ? nothing :
        (; settings=settings.jump, jump_state.radius, jump_state.pending,
         learning=something(jump_state.learning, initial_jump_learning(settings.jump),
                            Some(nothing)),
         blocked=input.no_step_epochs > 0 ? :after_no_step_resample :
                 get(request, :last_training_epoch, false) ? :last_training_epoch : nothing)
    started = time()
    out = run_ensemble_epoch(
        run.ensembles, epoch_rng(run.seed, epoch);
        targets=problem.target_set, parameter_training=problem.parameters,
        validity_settings=settings.validity, optimiser_settings=settings.optimiser,
        replay_settings=settings.replay, optimise=!validation,
        parameters=initial ? nothing : NamedTuple{legs}(map(_ -> input.parameters, legs)),
        parameter_names=initial ? nothing :
            NamedTuple{legs}(map(leg -> problem.ensemble_active_names[leg], legs)),
        carry=input.carry, charge_state=input.charge_state,
        regularization_reference=input.regularization_reference,
        equilibration_policy=settings.equilibration_policy,
        replay_tasks=settings.replay_tasks, history_writer=writer, epoch,
        n_threads=settings.md_threads, show_progress=run.show_progress,
        on_evaluation=(result, references, _) ->
            record_first_identifiability!(run, epoch, result, references),
        settings.max_target_standard_error, jump, run.leg_devices, run.max_concurrent_legs)
    result = out.result
    record_memory!(writer; epoch, phase=:result_ready,
                   frame_count=sum(summary -> length(summary.frames), result.summaries))
    record_epoch_event!(
        writer; epoch, elapsed_seconds=time() - started, event=:epoch_finished,
        reason=!result.evaluation_accepted ? :evaluation_failed :
               result.direction_ready ? :accepted : :accepted_direction_unready,
        consequence=validation ? :finish_validation :
                    !result.optimisation_ready ? :stop :
                    isnothing(result.optimisation) ? :no_proposal : :evaluate_optimizer)

    diagnostic = result.fresh_loss_diagnostic
    # The judgement of the jump whose B this epoch sampled: before the chain
    #   (`evaluate_ensembles`), or here when the evaluation ran none.
    judgment = isnothing(jump) || isnothing(jump.pending) ? nothing :
        something(get(result, :jump_judgment, nothing),
                  judge_jump(jump.settings, jump.radius, jump.pending, diagnostic;
                             jump.learning,
                             families=[entry.family for entry in problem.target_set.entries]))
    rejected = !isnothing(judgment) && judgment.rejected
    jump_step = isnothing(result.optimisation) ? nothing : get(result.optimisation, :jump, nothing)
    jumped = !isnothing(jump_step) && jump_step.decision == :jump
    isnothing(judgment) || record_jump_judgment!(writer, epoch, jump, judgment, diagnostic)
    no_step = no_step_outcome(result, validation, input.no_step_epochs,
                              settings.max_no_step_epochs)
    continue_run = if rejected
        terminal_info("Epoch ", epoch, " complete | jump rejected: fresh loss ",
                      terminal_value(judgment.loss), " > ", terminal_value(judgment.loss_start),
                      " + 2×", terminal_value(judgment.difference_se),
                      " | next=resample_at_chain_end (this epoch does not step)")
        true
    else
        report_epoch_outcome(epoch, result, validation; no_step_action=no_step.action)
    end
    no_step.no_step && record_epoch_event!(
        writer; epoch, event=no_step.action == :resample ? :no_step_resample : :no_step_limit,
        reason=result.optimisation.stop_reason,
        consequence=no_step.action == :resample ? :resample_unchanged_parameters :
                    :end_training)
    chain_end = isnothing(result.optimisation) || no_step.no_step ? nothing :
        trained_container(input.parameters, problem, result, out.contexts)
    isnothing(jump_step) || record_jump_step_outcome!(writer, epoch, jump_step, diagnostic)
    # A chain without a step predicts nothing to calibrate against the next fresh loss; a
    #   jump's prediction is its model's at B (on A's fresh target values).
    epoch_prediction = jumped ? jump_step.model_prediction :
        isnothing(result.optimisation) ? nothing :
        get(result.optimisation, :family_prediction, nothing)
    prediction = continue_run && !no_step.no_step ? epoch_prediction : nothing
    state = checkpoint_state(;
        epoch, evaluated_epoch=input.epoch, validation_index,
        parameters=rejected ? copy(jump.pending.fallback_parameters) :
            no_step.no_step ? copy(input.parameters) :
            jumped ? trained_container(input.parameters, problem, jump_step, out.contexts) :
            trained_container(input.parameters, problem, result, out.contexts),
        continue_training=continue_run, no_step_epochs=no_step.count,
        regularization_reference=out.regularization_reference,
        charge_state=rejected ? jump.pending.fallback_charge_state :
                     isnothing(result.optimisation) || no_step.no_step ? input.charge_state :
                     jumped ? jump_step.charge_state : result.optimisation.charge_state,
        carry=out.carry,
        calibration=isnothing(prediction) ? nothing :
            (; fresh=diagnostic, prediction, evaluated_epoch=input.epoch),
        jump=isnothing(jump) ? (validation ? input.jump : nothing) : (;
            # The expected-loss rule chooses R at each jump; the threshold rule's judgement
            #   sets the next one.
            radius=jumped && jump.settings.rule == :expected_loss ? jump_step.radius :
                   isnothing(judgment) ? jump.radius : judgment.radius,
            pending=!jumped ? nothing : (;
                loss_start=diagnostic.loss, loss_start_se=diagnostic.standard_error,
                jump_step.predicted_change, jump_step.delta_s, fallback_parameters=chain_end,
                fallback_charge_state=result.optimisation.charge_state,
                targets=isnothing(jump_step.predicted_se) ? nothing : (;
                    value_start=diagnostic.values, se_start=diagnostic.standard_errors,
                    predicted_change=jump_step.predicted_value_change,
                    jump_step.predicted_se,
                    curvature_change=something(jump_step.curvature_change,
                                               zero(jump_step.predicted_se)),
                    curvature_applied=something(jump_step.curvature_applied,
                                                zero(jump_step.predicted_se)))),
            learning=!isnothing(jump_step) ? jump_step.learning :
                     !isnothing(judgment) ? judgment.learning : jump.learning))
    return (; kind=:epoch, epoch, record=epoch_record(epoch, validation, result), diagnostic,
            prediction=epoch_prediction, jump_rejected=rejected,
            checkpoint=write_temporary_checkpoint(run.run_dir, problem, state; seed=run.seed))
end

"""
Report that training ended on the unjudged jump of checkpoint `epoch`: an `epoch_events.csv`
row `jump_unjudged` (once; a resumed run finds it) and a terminal line.
"""
function record_unjudged_jump!(writer, epoch)
    terminal_info("Training ended on the jump of epoch ", epoch, ", which no epoch judged",
                  " | final parameters and validation=its chain end C")
    isnothing(writer) && return nothing
    path = joinpath(writer.dir, "epoch_events.csv")
    # `epoch` and `event` are the first and third columns (EPOCH_EVENT_HEADERS).
    recorded = isfile(path) && any(csv_records(read(path, String))) do record
        cells = split(record, ',')
        length(cells) >= 3 && tryparse(Int, cells[1]) == epoch && cells[3] == "jump_unjudged"
    end
    recorded || record_epoch_event!(writer; epoch, event=:jump_unjudged,
                                    reason=:training_ended,
                                    consequence=:final_parameters_chain_end)
    return nothing
end

"""
Record the judgement of the jump whose B epoch `epoch` sampled (`judge_jump`): a
`jump_steps.csv` row and, for a rejection, an `epoch_events.csv` row `jump_rejected`.
"""
function record_jump_judgment!(writer, epoch, jump, judgment, diagnostic)
    reason = !isfinite(judgment.loss) ? :jump_evaluation_invalid :
        judgment.rejected ? :loss_increase :
        # The expected-loss rule records ρ only.
        jump.settings.rule == :expected_loss ? :within_loss_margin :
        judgment.rho > 0.75 ? :rho_above_0_75 : judgment.rho >= 0.25 ? :rho_within_0_25_0_75 :
        :rho_below_0_25
    consequence = judgment.rejected ? :resample_at_chain_end : :continue_from_jump_point
    judgment.rejected && terminal_warning(
        "Jump rejected at epoch ", epoch, " | reason=", reason, " | consequence=", consequence,
        " (the epoch's chain is not run; the fallback costs one epoch)")
    isnothing(writer) && return nothing
    record_jump_step!(
        writer; epoch, event=:judgement, decision=judgment.rejected ? :reject : :accept, reason,
        consequence, radius=judgment.radius_before, next_radius=judgment.radius,
        delta_s=jump.pending.delta_s, judgment.loss_start, loss_start_se=jump.pending.loss_start_se,
        judgment.predicted_loss, predicted_change=jump.pending.predicted_change,
        actual_loss=judgment.loss, actual_loss_se=Float64(diagnostic.standard_error),
        judgment.rho, rule=jump.settings.rule, learning_columns(judgment.learning)...)
    judgment.rejected && record_epoch_event!(writer; epoch, event=:jump_rejected, reason,
                                             consequence)
    return nothing
end

"""The `jump_steps.csv` and `epoch_events.csv` rows of an epoch's jump step (`predict_and_jump`)."""
function record_jump_step_outcome!(writer, epoch, step, diagnostic)
    isnothing(writer) && return nothing
    consequence = step.decision == :jump ? :sample_jump_point : :sample_chain_end
    record_jump_step!(
        writer; epoch, event=:step, step.decision, step.reason, consequence, step.radius,
        step.delta_s, step.latent_delta_s, step.chain_delta_s,
        loss_start=Float64(diagnostic.loss), loss_start_se=Float64(diagnostic.standard_error),
        predicted_loss=Float64(diagnostic.loss) + step.predicted_change, step.predicted_change,
        step.model_change, step.model_change_at_c, step.chain_change, step.median_abs_z,
        step.guard_ratio, step.steering, step.guarded, step.family_snr, step.rule,
        step.effective_weights, step.expected_gain, step.shortfall,
        step.check_status,
        learning_columns(step.learning)...)
    record_epoch_event!(writer; epoch, event=:jump_step, reason=step.reason, consequence)
    return nothing
end

"""
The `jump_steps.csv` columns of the expected-loss rule's learnt state: κ_f, the curvature
weights λ_f and the shortfall fraction's coefficients.
"""
learning_columns(learning) = isnothing(learning) ? (;) : (;
    kappa=Dict(family => sqrt(state.scale) for (family, state) in learning.kappa),
    curvature=Dict(family => curvature_weight(learning, family)
                   for family in keys(learning.curvature)),
    shortfall_linear=learning.shortfall.mean[1], shortfall_distance=learning.shortfall.mean[2],
    shortfall_linear_sd=sqrt(learning.shortfall.covariance[1, 1]),
    shortfall_distance_sd=sqrt(learning.shortfall.covariance[2, 2]))
