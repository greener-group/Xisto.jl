using TOML

# Plain-format run directories: TOML and CSV only, written with the standard library;
#   `Serialization` is never used for resumable state.

"""Bumped whenever a file in `checkpoints/epoch-NNN/` changes meaning."""
const CHECKPOINT_SCHEMA_VERSION = 1
const METADATA_SCHEMA_VERSION = 1

checkpoint_dirname(epoch) = "epoch-$(lpad(epoch, 3, '0'))"
checkpoints_dir(run_dir) = joinpath(run_dir, "checkpoints")

"""Write `text` to `path` through a temporary file and a rename."""
function atomic_write(path, text)
    temp_path = "$(path).tmp-$(getpid())"
    try
        write(temp_path, text)
        mv(temp_path, path; force=true)
    finally
        isfile(temp_path) && rm(temp_path)
    end
    return path
end

toml_string(data) = sprint(io -> TOML.print(io, data; sorted=true))

"""`name,value` rows, values as Julia's shortest round-trip `Float64` text."""
function write_named_values(path, names, values)
    open(path, "w") do io
        println(io, "name,value")
        for (name, value) in zip(names, values)
            println(io, csv_escape(String(name)), ",", csv_cell(Float64(value)))
        end
    end
    return path
end

function read_named_values(path)
    lines = readlines(path)
    first(lines) == "name,value" || error("$(path) is not a name,value table")
    rows = Pair{String,Float64}[]
    for line in lines[2:end]
        isempty(line) && continue
        # Values never contain a comma; a name may be quoted (csv_escape).
        cut = findlast(==(','), line)
        name = line[1:prevind(line, cut)]
        if startswith(name, '"')
            name = replace(name[2:prevind(name, lastindex(name))], "\"\"" => "\"")
        end
        push!(rows, name => parse(Float64, line[nextind(line, cut):end]))
    end
    return rows
end

molly_metadata() = begin
    data = Dict{String,Any}("version" => string(something(pkgversion(Molly), "unknown")))
    manifest = joinpath(dirname(Base.active_project()), "Manifest.toml")
    if isfile(manifest)
        entries = get(get(TOML.parsefile(manifest), "deps", Dict()), "Molly", nothing)
        if entries isa AbstractVector && !isempty(entries)
            for key in ("repo-url", "repo-rev", "git-tree-sha1")
                haskey(first(entries), key) && (data[key] = first(entries)[key])
            end
        end
    end
    data
end

xisto_version() = string(something(pkgversion(@__MODULE__), "unknown"))

metadata_text(x::Nothing) = "none"
metadata_text(x::AbstractString) = String(x)
metadata_text(x::Symbol) = String(x)
# Long representations (structs holding systems, say) are replaced by the type name.
metadata_text(x) = (text = repr(x); length(text) <= 200 ? text : string(nameof(typeof(x))))
# The jump step's settings in full, whatever their length.
metadata_text(x::JumpStep) = repr(x)

"""Every field of `algorithm`, as TOML values."""
function algorithm_metadata(algorithm::ReplayTrustRegion)
    return Dict{String,Any}(String(name) => begin
        value = getfield(algorithm, name)
        value isa Union{Real,Bool} ? value : metadata_text(value)
    end for name in fieldnames(ReplayTrustRegion))
end

function stage_metadata(stage::TSSStage, schedule::TSSStageSchedule)
    return Dict{String,Any}(
        "duration" => string(stage.duration), "extension" => string(stage.extension),
        "frame_interval" => metadata_text(stage.frame_interval),
        "n_replicas" => stage.n_replicas, "max_extensions" => stage.max_extensions,
        "n_cycles" => schedule.n_cycles, "extension_cycles" => schedule.extension_cycles,
        "frame_interval_steps" => something(schedule.frame_interval, 0))
end

function ensemble_metadata(ens::TSSEnsemble, observables::LegObservables)
    states = template_states(ens)
    temperature(ts) = hasproperty(ts.integrator, :temperature) ?
        string(ts.integrator.temperature) : "none"
    metadata = Dict{String,Any}(
        "type" => string(nameof(typeof(ens))),
        "state_names" => [ts.name for ts in states],
        "temperatures" => temperature.(states),
        # Molly keeps a state's pressure in the system's energy units per nm³.
        "pressures" => [isnothing(ts.p) ? "none" : "$(ts.p) $(ts.system.energy_units) nm^-3"
                        for ts in states],
        "n_md_steps" => ens.n_md_steps,
        "self_adjustment_steps" => ens.self_adjustment_steps,
        "stages" => Dict{String,Any}(
            String(name) => stage_metadata(getproperty(ens, name),
                                           getproperty(ens.schedules, name))
            for name in (:adaptive, :production)),
        "graph" => isnothing(ens.graph) ? "Molly default" : string(nameof(typeof(ens.graph))),
        "tss_kwargs" => Dict{String,Any}(String(k) => metadata_text(v)
                                         for (k, v) in pairs(ens.tss_kwargs)),
        "monitoring_loggers" => Dict{String,Any}(String(k) => string(nameof(typeof(v)))
                                                 for (k, v) in pairs(ens.loggers)),
        "target_observables" => [observable_name(request.observable)
                                 for request in values(observables.sources)],
        "equilibrate!" => metadata_text(ens.equilibrate!),
        "first_states" => metadata_text(ens.first_states),
        "reseed_temperature" => metadata_text(ens.reseed_temperature),
        "carry_bias" => ens.carry_bias)
    # The states' general interactions by type (e.g. a dispersion correction), only when
    #   there are any, so that runs without them keep their earlier metadata.
    general = sort!(unique(string(nameof(typeof(inter)))
                           for ts in states for inter in ts.system.general_inters))
    isempty(general) || (metadata["general_interactions"] = general)
    # The couplers of the states' integrators (barostats, thermostats) by type and interval,
    #   only when there are any, as above (runs written by earlier versions have
    #   barostats but recorded none).
    couplers(integrator) =
        !hasproperty(integrator, :coupling) || isnothing(integrator.coupling) ? () :
        integrator.coupling isa Union{Tuple, NamedTuple} ? values(integrator.coupling) :
        (integrator.coupling,)
    coupler_text(c) = string(nameof(typeof(c))) *
        (hasproperty(c, :n_steps) ? "(n_steps=$(c.n_steps))" : "")
    couplings = sort!(unique(coupler_text(c) for ts in states
                             for c in couplers(ts.integrator)))
    isempty(couplings) || (metadata["couplings"] = couplings)
    return metadata
end

function target_metadata(set)
    isnothing(set) && return Dict{String,Any}[]
    return map(eachindex(set.entries)) do i
        entry = set.entries[i]
        Dict{String,Any}(
            "label" => entry.label, "family" => String(entry.family),
            "ensemble" => metadata_text(entry.ensemble), "state" => set.entry_states[i],
            "reference" => set.references[i], "scale" => set.scales[i],
            "weight" => set.weights[i], "unit" => string(entry.unit))
    end
end

function problem_metadata(problem::RefinementProblem)
    set = problem.target_set
    checks = map(zip(problem.split.checks, set.split_labels)) do (check, label)
        Dict{String,Any}("label" => label, "family" => String(check.family),
                         "tolerance" => check.tolerance, "weight" => check.weight)
    end
    fit = problem.parameters
    bounds = [Dict{String,Any}("pattern" => metadata_text(pattern),
                               "bound" => bound isa Tuple ? collect(bound) : bound)
              for (pattern, bound) in fit.bounds]
    return Dict{String,Any}(
        "ensembles" => Dict{String,Any}(
            String(leg) => ensemble_metadata(getproperty(problem.ensembles, leg),
                                             leg_observables(set, leg))
            for leg in keys(problem.ensembles)),
        "targets" => target_metadata(set),
        "monitored_targets" => target_metadata(set.monitored),
        "family_weights" => Dict{String,Any}(String(k) => v
                                             for (k, v) in problem.family_weights),
        "split" => Dict{String,Any}("aggregation" => String(problem.split.aggregation),
                                    "threshold" => problem.split.threshold,
                                    "significance" => metadata_text(problem.split.significance),
                                    "checks" => checks),
        "parameters" => Dict{String,Any}(
            "bounds" => bounds, "charge_model" => metadata_text(fit.charges),
            "regularization" => metadata_text(fit.regularization),
            "active_names" => problem.active_names, "latent_names" => problem.latent_names,
            "ensemble_active_names" => Dict{String,Any}(
                String(leg) => names for (leg, names) in problem.ensemble_active_names)),
        "identifiability" => Dict{String,Any}(
            "parameter_ensembles" => problem.identifiability.presence,
            "targets_without_trained_parameters" => problem.identifiability.unreachable))
end

"""
`metadata.toml` of a fresh run: schema and package versions, the run settings (with
where its initial parameters came from), every `ReplayTrustRegion` field and
every resolved setting of the problem.
"""
function write_run_metadata(run_dir, problem, algorithm; seed, n_epochs,
                            n_validation_epochs, validation=nothing,
                            initial_parameters=nothing, convergence=nothing)
    run = run_metadata(; seed, n_epochs, n_validation_epochs, loss=problem.loss, convergence)
    run["initial_parameters"] = isnothing(initial_parameters) ? "force field" :
        "given (checkpoints/epoch-000)" * (isempty(initial_parameters) ? "" :
                                           ", from $(initial_parameters)")
    data = Dict{String,Any}(
        "schema_version" => METADATA_SCHEMA_VERSION,
        "checkpoint_schema_version" => CHECKPOINT_SCHEMA_VERSION,
        "history_schema_version" => OPTIMISATION_HISTORY_SCHEMA_VERSION,
        "xisto_version" => xisto_version(), "molly" => molly_metadata(),
        "run" => run,
        "algorithm" => algorithm_metadata(algorithm),
        "problem" => problem_metadata(problem))
    isnothing(validation) || (data["validation"] = Dict{String,Any}(
        "algorithm" => algorithm_metadata(validation.algorithm),
        "problem" => problem_metadata(validation.problem)))
    return atomic_write(joinpath(run_dir, "metadata.toml"), toml_string(data))
end

run_metadata(; seed, n_epochs, n_validation_epochs, loss, convergence=nothing) =
    Dict{String,Any}(
        "seed" => seed, "n_epochs" => n_epochs, "n_validation_epochs" => n_validation_epochs,
        "loss" => repr(loss),
        "convergence" => metadata_text(convergence))

"""
The `n_epochs` in effect for the run in `run_dir` (its `metadata.toml` and changes), and
whether a resume set it below the epoch it took effect at (`stopped`: a resume that ended
training, as the examples' `--stop-training`).
"""
function recorded_n_epochs(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    n_epochs, stopped = metadata["run"]["n_epochs"], false
    for change in get(metadata, "changes", [])
        changed = get(get(change, "run", Dict()), "n_epochs", nothing)
        isnothing(changed) && continue
        n_epochs, stopped = changed, changed < change["epoch"]
    end
    return (; n_epochs, stopped)
end

"""
On resume, append a `[[changes]]` entry to `metadata.toml` for the algorithm fields, run
settings and top-level problem settings (`ensembles`, `targets`, `parameters`, …) that
differ from those in effect, taking effect at `epoch`. With `training_finished`, a changed
`n_epochs` has no effect: it is reported, not recorded.
"""
function record_metadata_changes!(run_dir, algorithm, problem; epoch, n_epochs,
                                  n_validation_epochs, training_finished, convergence=nothing)
    path = joinpath(run_dir, "metadata.toml")
    metadata = TOML.parsefile(path)
    get(metadata, "schema_version", nothing) == METADATA_SCHEMA_VERSION || throw(ArgumentError(
        "metadata.toml schema $(get(metadata, "schema_version", "missing")) differs from " *
        "this Xisto's $(METADATA_SCHEMA_VERSION)"))
    now = Dict(key => copy(metadata[key]) for key in ("algorithm", "run", "problem"))
    for change in get(metadata, "changes", []), key in keys(now)
        merge!(now[key], get(change, key, Dict()))
    end
    if training_finished && !isequal(now["run"]["n_epochs"], n_epochs)
        terminal_warning("Resume: training finished at an earlier epoch; n_epochs=",
                         n_epochs, " has no effect")
        n_epochs = now["run"]["n_epochs"]
    end
    # Compared as TOML values, as stored.
    requested = Dict(
        "algorithm" => algorithm_metadata(algorithm),
        "run" => Dict{String,Any}("n_epochs" => n_epochs,
                                  "n_validation_epochs" => n_validation_epochs,
                                  "convergence" => metadata_text(convergence)),
        "problem" => TOML.parse(toml_string(problem_metadata(problem))))
    change = Dict{String,Any}("epoch" => epoch)
    for (key, values) in requested
        changed = Dict{String,Any}(k => v for (k, v) in values
                                   if !isequal(get(now[key], k, nothing), v))
        isempty(changed) || (change[key] = changed)
    end
    length(change) == 1 && return nothing
    open(io -> (println(io); TOML.print(io, Dict("changes" => [change]); sorted=true)),
         path, "a")
    return change
end

"""
The state a run carries from one epoch to the next, as committed in a checkpoint:
- `parameters`: the union container to sample the next epoch with;
- `evaluated_epoch`: the checkpoint whose parameters this epoch evaluated (`nothing` for 0);
- `validation_index`: 0 for training epochs, else the validation epoch's number;
- `continue_training`: whether a training epoch should follow;
- `no_step_epochs`: the training epochs in a row, up to this one, whose chain kept no step
  (0 in checkpoints written by earlier versions);
- `regularization_reference`, `charge_state` (by ensemble) and `carry` (by ensemble);
- `calibration`: this epoch's fresh family losses and chain prediction, kept only when the
  run continues, for the next epoch's replay-calibration row;
- `jump`: with a [`JumpStep`](@ref), `(; radius, pending)`: the radius of the next jump and,
  when `parameters` are a jump's B, `pending` (`judge_jump`): `loss_start`,
  `loss_start_se` (this epoch's fresh loss at A), `predicted_change` (the model's loss
  change at B), `delta_s` and the chain end C to fall back to (`fallback_parameters`,
  `fallback_charge_state`); `nothing` without a jump step.
"""
checkpoint_state(; epoch, parameters, evaluated_epoch=nothing, validation_index=0,
                 continue_training=true, no_step_epochs=0, regularization_reference=nothing,
                 charge_state=nothing, carry=nothing, calibration=nothing, jump=nothing) =
    (; epoch, parameters, evaluated_epoch, validation_index, continue_training,
     no_step_epochs, regularization_reference, charge_state, carry, calibration, jump)

const JUMP_PENDING_FIELDS = ("loss_start", "loss_start_se", "predicted_change", "delta_s")

function jump_metadata(jump)
    isnothing(jump) && return nothing
    data = Dict{String,Any}("radius" => Float64(jump.radius))
    isnothing(jump.pending) || (data["pending"] = Dict{String,Any}(
        name => Float64(get(jump.pending, Symbol(name), NaN)) for name in JUMP_PENDING_FIELDS))
    learning = get(jump, :learning, nothing)
    isnothing(learning) || (data["learning"] = Dict{String,Any}(
        "shortfall_form" => JUMP_SHORTFALL_FORM,
        "shortfall_mean" => learning.shortfall.mean,
        "shortfall_covariance" => vec(learning.shortfall.covariance),
        "kappa" => Dict{String,Any}(String(family) => Dict{String,Any}(
            "scale" => state.scale, "count" => state.count)
            for (family, state) in learning.kappa),
        "curvature" => Dict{String,Any}(String(family) => Dict{String,Any}(
            String(name) => getproperty(state, name) for name in keys(state))
            for (family, state) in learning.curvature)))
    return data
end

# The shortfall's form in a checkpoint's learnt state: a fraction of the predicted gain,
#   β + γ·Δs. Earlier checkpoints (no entry) hold `β·G + c·Δs²`, whose
#   coefficients do not carry over.
const JUMP_SHORTFALL_FORM = "gain_fraction_linear_in_distance"

"""
The learnt state of a checkpoint's jump (`jump_metadata`), or `nothing` without one or
with a shortfall of an earlier form: the run then starts from the settings' priors.
"""
function read_jump_learning(data)
    isnothing(data) && return nothing
    get(data, "shortfall_form", nothing) == JUMP_SHORTFALL_FORM || return nothing
    return (;
        kappa=Dict{Symbol,NamedTuple{(:scale, :count),Tuple{Float64,Float64}}}(
            Symbol(family) => (; scale=Float64(state["scale"]), count=Float64(state["count"]))
            for (family, state) in data["kappa"]),
        shortfall=(; mean=Float64.(data["shortfall_mean"]),
                   covariance=reshape(Float64.(data["shortfall_covariance"]), 2, 2)),
        curvature=Dict{Symbol,CurvatureSums}(
            Symbol(family) => (; num=Float64(state["num"]), den=Float64(state["den"]),
                               see=Float64(state["see"]), count=Float64(state["count"]))
            for (family, state) in get(data, "curvature", Dict{String,Any}())))
end

const JUMP_PENDING_TARGET_COLUMNS = (:value_start, :se_start, :predicted_change, :predicted_se,
                                     :curvature_change, :curvature_applied)

"""
`jump_pending_targets.csv`: by fitted target (`labels`), A's fresh value and SE, the
model's predicted change at B and its SE, and the curvature correction in that change
before and after the family's weight (`rule = :expected_loss`).
"""
function write_jump_pending_targets(path, labels, targets)
    open(path, "w") do io
        println(io, join(("label", String.(JUMP_PENDING_TARGET_COLUMNS)...), ','))
        for (i, label) in pairs(labels)
            println(io, csv_escape(label), ",", join(
                (csv_cell(Float64(getproperty(targets, c)[i])) for c in JUMP_PENDING_TARGET_COLUMNS),
                ','))
        end
    end
    return path
end

function read_jump_pending_targets(path, labels)
    isfile(path) || return nothing
    lines = readlines(path)
    # The file's own columns: one written by an earlier version has no curvature columns (0).
    columns = Symbol.(split(first(lines), ',')[2:end])
    rows = map(lines[2:end]) do line
        cells = split(line, ',')
        label = join(cells[1:(end - length(columns))], ',')
        startswith(label, '"') && (label = replace(label[2:prevind(label, lastindex(label))],
                                                   "\"\"" => "\""))
        (label, parse.(Float64, cells[(end - length(columns) + 1):end]))
    end
    first.(rows) == labels || throw(ArgumentError(
        "$(path) does not list the problem's fitted targets in order"))
    return NamedTuple{JUMP_PENDING_TARGET_COLUMNS}(Tuple(
        (k = findfirst(==(c), columns); isnothing(k) ? zeros(length(rows)) :
                                        [last(row)[k] for row in rows])
        for c in JUMP_PENDING_TARGET_COLUMNS))
end

charge_model_table(charge_state) = isnothing(charge_state) ? Dict{String,Any}() :
    Dict{String,Any}(String(leg) => saved for (leg, saved) in charge_state if !isnothing(saved))

read_charge_model(path) = isfile(path) ?
    Dict{Symbol,Any}(Symbol(leg) => saved for (leg, saved) in TOML.parsefile(path)) : nothing

symbol_table(d) = Dict{String,Any}(String(k) => Float64(v) for (k, v) in d)
symbol_keys(d) = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in d)

function calibration_metadata(calibration)
    isnothing(calibration) && return nothing
    (; fresh, prediction, evaluated_epoch) = calibration
    return Dict{String,Any}(
        "evaluated_epoch" => evaluated_epoch, "fresh_status" => String(fresh.status),
        "family_losses" => symbol_table(fresh.family_losses),
        "family_standard_errors" => symbol_table(fresh.family_standard_errors),
        "predicted_initial" => symbol_table(prediction.initial),
        "predicted_final" => symbol_table(prediction.final),
        "change_standard_errors" => symbol_table(prediction.change_standard_errors),
        "accepted_proposals" => prediction.accepted_proposals)
end

function read_calibration(data)
    isnothing(data) && return nothing
    fresh = (; status=Symbol(data["fresh_status"]),
             family_losses=symbol_keys(data["family_losses"]),
             family_standard_errors=symbol_keys(data["family_standard_errors"]))
    prediction = (; initial=symbol_keys(data["predicted_initial"]),
                  final=symbol_keys(data["predicted_final"]),
                  change_standard_errors=symbol_keys(data["change_standard_errors"]),
                  accepted_proposals=Int(data["accepted_proposals"]))
    return (; fresh, prediction, evaluated_epoch=Int(data["evaluated_epoch"]))
end

"""The checkpoint header that resume compares with the problem (`checkpoint.toml`)."""
function checkpoint_header(problem::RefinementProblem, state; seed)
    header = Dict{String,Any}(
        "schema_version" => CHECKPOINT_SCHEMA_VERSION,
        "xisto_version" => xisto_version(),
        "molly_version" => molly_metadata()["version"],
        "epoch" => state.epoch, "validation" => state.validation_index > 0,
        "validation_index" => state.validation_index,
        "continue_training" => state.continue_training,
        "no_step_epochs" => state.no_step_epochs, "seed" => seed,
        "loss" => repr(problem.loss),
        "ensembles" => [String(leg) for leg in keys(problem.ensembles)],
        "state_counts" => [length(template_states(ens)) for ens in values(problem.ensembles)],
        "parameter_names" => collect(keys(problem.container)),
        "active_names" => problem.active_names, "latent_names" => problem.latent_names)
    isnothing(state.evaluated_epoch) || (header["evaluated_epoch"] = state.evaluated_epoch)
    calibration = calibration_metadata(state.calibration)
    isnothing(calibration) || (header["calibration"] = calibration)
    jump = jump_metadata(state.jump)
    isnothing(jump) || (header["jump"] = jump)
    return header
end

"""Write the files of one checkpoint into the directory `dir`."""
function write_checkpoint_files(dir, problem::RefinementProblem, state; seed)
    mkpath(dir)
    write(joinpath(dir, "checkpoint.toml"), toml_string(checkpoint_header(problem, state; seed)))
    write_named_values(joinpath(dir, "parameters.csv"), keys(state.parameters),
                       values(state.parameters))
    reference = state.regularization_reference
    isnothing(reference) || write_named_values(
        joinpath(dir, "regularization_reference.csv"), sort!(collect(keys(reference))),
        [reference[name] for name in sort!(collect(keys(reference)))])
    charges = charge_model_table(state.charge_state)
    isempty(charges) || write(joinpath(dir, "charge_model.toml"), toml_string(charges))
    pending = isnothing(state.jump) ? nothing : state.jump.pending
    if !isnothing(pending)
        write_named_values(joinpath(dir, "jump_fallback_parameters.csv"),
                           keys(pending.fallback_parameters), values(pending.fallback_parameters))
        fallback_charges = charge_model_table(pending.fallback_charge_state)
        isempty(fallback_charges) || write(joinpath(dir, "jump_fallback_charge_model.toml"),
                                           toml_string(fallback_charges))
        targets = get(pending, :targets, nothing)
        isnothing(targets) || write_jump_pending_targets(
            joinpath(dir, "jump_pending_targets.csv"),
            [entry.label for entry in problem.target_set.entries], targets)
    end
    if !isnothing(state.carry)
        for leg in keys(state.carry)
            write(joinpath(dir, "ensemble-$(leg).toml"),
                  toml_string(getproperty(state.carry, leg)))
        end
    end
    return dir
end

"""
Write the checkpoint of `state` into `checkpoints/epoch-NNN.tmp-<pid>/` for
[`commit_checkpoint!`](@ref); a failed write leaves nothing behind.
"""
function write_temporary_checkpoint(run_dir, problem::RefinementProblem, state; seed)
    temp = joinpath(checkpoints_dir(run_dir),
                    "$(checkpoint_dirname(state.epoch)).tmp-$(getpid())")
    try
        write_checkpoint_files(temp, problem, state; seed)
    catch
        ispath(temp) && rm(temp; recursive=true)
        rethrow()
    end
    return temp
end

"""
Commit epoch `epoch`: rename its temporary checkpoint `temp` to `epoch-NNN/`, then point
`latest.toml` at it (written last, atomically).
"""
function commit_checkpoint!(run_dir, epoch, temp)
    dir = checkpoints_dir(run_dir)
    name = checkpoint_dirname(epoch)
    try
        mv(temp, joinpath(dir, name); force=true)
    finally
        ispath(temp) && rm(temp; recursive=true)
    end
    atomic_write(joinpath(dir, "latest.toml"),
                 toml_string(Dict("epoch" => epoch, "path" => name)))
    return joinpath(dir, name)
end

"""Point `best.toml` at the checkpoint `evaluated_epoch`, whose fresh loss is `loss`."""
commit_best!(run_dir, evaluated_epoch, loss; epoch) = atomic_write(
    joinpath(checkpoints_dir(run_dir), "best.toml"),
    toml_string(Dict("epoch" => evaluated_epoch, "path" => checkpoint_dirname(evaluated_epoch),
                     "loss" => loss, "evaluated_in_epoch" => epoch)))

read_best(run_dir) = begin
    path = joinpath(checkpoints_dir(run_dir), "best.toml")
    isfile(path) ? TOML.parsefile(path) : nothing
end

"""
Point `final.toml` at the result of the run: the parameters `file` of the checkpoint of the
last training epoch `epoch`. `best.toml` is a diagnostic; this is what the run produced.
"""
commit_final!(run_dir, epoch, file) = atomic_write(
    joinpath(checkpoints_dir(run_dir), "final.toml"),
    toml_string(Dict("epoch" => epoch, "path" => checkpoint_dirname(epoch),
                     "parameters" => file)))

"""An `ArgumentError` for a pre-package run directory (`.jls` checkpoints)."""
function refuse_pre_package_run(run_dir)
    isdir(run_dir) && any(endswith(".jls"), readdir(run_dir)) && throw(ArgumentError(
        "$(run_dir) holds .jls checkpoints: runs from before the package cannot be " *
        "resumed; start a new run in an empty run_dir"))
    return nothing
end

function check_resume_field(header, field, expected)
    actual = get(header, field, nothing)
    isequal(actual, expected) || throw(ArgumentError(
        "cannot resume: checkpoint $(field) $(repr(actual)) differs from the problem's " *
        "$(repr(expected))"))
    return nothing
end

"""
Read the checkpoint at `path` (an `epoch-NNN` directory) for `problem`, refusing a schema,
seed, ensemble, state-count, parameter-name or loss mismatch. Returns its `checkpoint_state`.
"""
function read_checkpoint(path, problem::RefinementProblem; seed)
    header = TOML.parsefile(joinpath(path, "checkpoint.toml"))
    schema = get(header, "schema_version", nothing)
    schema == CHECKPOINT_SCHEMA_VERSION || throw(ArgumentError(
        "cannot resume: checkpoint schema_version $(repr(schema)) in $(path) differs from " *
        "this Xisto's $(CHECKPOINT_SCHEMA_VERSION)"))
    expected = checkpoint_header(problem, checkpoint_state(;
        epoch=header["epoch"], parameters=problem.container); seed)
    for field in ("seed", "ensembles", "state_counts", "parameter_names", "active_names",
                  "latent_names", "loss")
        check_resume_field(header, field, expected[field])
    end
    values_by_name = Dict(read_named_values(joinpath(path, "parameters.csv")))
    parameters = FFParameterSet(problem.container.schema,
                                [values_by_name[name] for name in keys(problem.container)])
    reference_path = joinpath(path, "regularization_reference.csv")
    reference = isfile(reference_path) ?
        Dict{String,Float64}(read_named_values(reference_path)) : nothing
    charge_state = read_charge_model(joinpath(path, "charge_model.toml"))
    container(file) = let named = Dict(read_named_values(joinpath(path, file)))
        FFParameterSet(problem.container.schema, [named[name] for name in keys(problem.container)])
    end
    jump = get(header, "jump", nothing)
    jump = isnothing(jump) ? nothing : (; radius=Float64(jump["radius"]),
        pending=haskey(jump, "pending") ? (;
            (Symbol(name) => Float64(get(jump["pending"], name, NaN))
             for name in JUMP_PENDING_FIELDS)...,
            fallback_parameters=container("jump_fallback_parameters.csv"),
            fallback_charge_state=read_charge_model(
                joinpath(path, "jump_fallback_charge_model.toml")),
            targets=read_jump_pending_targets(
                joinpath(path, "jump_pending_targets.csv"),
                [entry.label for entry in problem.target_set.entries])) : nothing,
        learning=read_jump_learning(get(jump, "learning", nothing)))
    legs = keys(problem.ensembles)
    carry_paths = [joinpath(path, "ensemble-$(leg).toml") for leg in legs]
    # Every ensemble's carry, or none (the initial checkpoint).
    any(isfile, carry_paths) && !all(isfile, carry_paths) && throw(ArgumentError(
        "checkpoint $(path) lacks $(join(filter(!isfile, carry_paths), ", "))"))
    carry = all(isfile, carry_paths) ?
        NamedTuple{legs}(Tuple(Dict{String,Any}(TOML.parsefile(p)) for p in carry_paths)) :
        nothing
    return checkpoint_state(;
        epoch=Int(header["epoch"]), parameters,
        evaluated_epoch=get(header, "evaluated_epoch", nothing),
        validation_index=Int(header["validation_index"]),
        continue_training=header["continue_training"],
        no_step_epochs=Int(get(header, "no_step_epochs", 0)),
        regularization_reference=reference, charge_state, carry,
        calibration=read_calibration(get(header, "calibration", nothing)), jump)
end

"""The checkpoint `latest.toml` points to, read for `problem`."""
function read_latest_checkpoint(run_dir, problem; seed)
    latest = joinpath(checkpoints_dir(run_dir), "latest.toml")
    isfile(latest) || throw(ArgumentError(
        "cannot resume: $(run_dir) has no committed checkpoint (checkpoints/latest.toml)"))
    return read_checkpoint(
        joinpath(checkpoints_dir(run_dir), TOML.parsefile(latest)["path"]), problem; seed)
end

"""The checkpoint of epoch `epoch` of `run_dir`, read for `problem`."""
read_epoch_checkpoint(run_dir, epoch, problem; seed) =
    read_checkpoint(joinpath(checkpoints_dir(run_dir), checkpoint_dirname(epoch)), problem; seed)

"""
What the supervisor needs of the checkpoint of epoch `epoch`, read without the problem: its
`epoch`, `evaluated_epoch`, `validation_index`, `continue_training`, `calibration` and
whether its parameters are a jump's B still to be judged (`jump_pending`).
"""
function read_checkpoint_header(run_dir, epoch)
    header = TOML.parsefile(joinpath(checkpoints_dir(run_dir), checkpoint_dirname(epoch),
                                     "checkpoint.toml"))
    return (; epoch=Int(header["epoch"]),
            evaluated_epoch=get(header, "evaluated_epoch", nothing),
            validation_index=Int(header["validation_index"]),
            continue_training=header["continue_training"],
            calibration=read_calibration(get(header, "calibration", nothing)),
            jump_pending=haskey(get(header, "jump", Dict()), "pending"))
end

latest_checkpoint_epoch(run_dir) =
    Int(TOML.parsefile(joinpath(checkpoints_dir(run_dir), "latest.toml"))["epoch"])

"""
The union container of the checkpoint of epoch `epoch` (its `file`, `parameters.csv` by
default), in its stored name order.
"""
function read_checkpoint_parameters(run_dir, epoch; file="parameters.csv")
    rows = read_named_values(joinpath(checkpoints_dir(run_dir), checkpoint_dirname(epoch),
                                      file))
    return FFParameterSet(ParameterSchema(first.(rows)), last.(rows))
end
