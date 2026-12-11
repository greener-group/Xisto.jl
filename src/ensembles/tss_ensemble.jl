export TSSEnsemble
public template_states

"""
    TSSEnsemble(thermo_states; n_md_steps, self_adjustment_steps=1, adaptive, production,
                graph=nothing, loggers=(;), equilibrate! = MinimizeAndSimulate(),
                first_states=nothing, reseed_temperature=nothing, carry_bias=true,
                tss_kwargs...)

A set of user-built `ThermoState`s sampled with Molly's TSS through the epoch protocol:
adaptive stages until the readiness check passes, then frozen production with archive
capture, seeded from the end of the accepted adaptive stage. The two stages are
[`TSSStage`](@ref)s in physical time, converted with the states' common `dt`.

- `thermo_states` are templates: each epoch starts from a `deepcopy` of every system, with
  the epoch's parameters injected, and calls `equilibrate!(states, rng; n_threads)` on the
  copies (any callable; see [`copy_configuration!`](@ref)).
- `graph` and `tss_kwargs` (any `TSSState` keyword except `initial_f`) are passed to every
  `TSSState` Xisto builds; Xisto adds no TSS defaults of its own.
- `history_forgetting` (a `tss_kwargs` keyword) is required: a
  `Molly.TSSHistoryForgetting`, e.g. `Molly.TSSHistoryForgetting(alpha=0.2, n_epochs=8)`.
  The readiness check of the adaptive stage estimates the uncertainty of the free energies
  from the forgetting history, and several replicas need it too; without it a
  `TSSEnsemble` cannot be built (`ArgumentError`).
- `carry_bias=true` starts each epoch from the previous epoch's reported free energies.
- `loggers` are monitoring-only Molly loggers, one `deepcopy` per replica of the
  production stage.
- `first_states(n_replicas)` gives the initial states of a fresh stage's replicas (default:
  spread evenly; one replica starts in state 1).
- `reseed_temperature` is the velocity temperature of replicas duplicated when the replica
  count grows between stages (default: the temperature of the replica's active state).
"""
struct TSSEnsemble{S<:ThermoState,G,L<:NamedTuple,E,F,R,K<:NamedTuple}
    thermo_states::Vector{S}
    n_md_steps::Int
    self_adjustment_steps::Int
    adaptive::TSSStage
    production::TSSStage
    graph::G
    loggers::L
    equilibrate!::E
    first_states::F
    reseed_temperature::R
    carry_bias::Bool
    tss_kwargs::K
    schedules::NamedTuple{(:adaptive, :production),NTuple{2,TSSStageSchedule}}
end

function TSSEnsemble(thermo_states::AbstractVector{<:ThermoState}; n_md_steps,
                     self_adjustment_steps=1, adaptive::TSSStage,
                     production::TSSStage, graph=nothing, loggers::NamedTuple=(;),
                     equilibrate! = MinimizeAndSimulate(), first_states=nothing,
                     reseed_temperature=nothing, carry_bias::Bool=true, tss_kwargs...)
    states = collect(thermo_states)
    isempty(states) && throw(ArgumentError("a TSSEnsemble needs at least one ThermoState"))
    haskey(tss_kwargs, :initial_f) && throw(ArgumentError(
        "initial_f is managed by Xisto (carry_bias) and is not a TSSEnsemble keyword"))
    # Would otherwise reach TSSState only after the first equilibration.
    haskey(tss_kwargs, :parity) && throw(ArgumentError(
        "TSSEnsemble has no parity stage: production starts once the adaptive " *
        "readiness check passes; drop the parity keyword"))
    get(tss_kwargs, :history_forgetting, nothing) isa Molly.TSSHistoryForgetting ||
        throw(ArgumentError(
            "a TSSEnsemble needs history_forgetting=Molly.TSSHistoryForgetting(...), e.g. " *
            "Molly.TSSHistoryForgetting(alpha=0.2, n_epochs=8): the readiness check of the " *
            "adaptive stage estimates the free-energy uncertainties from that history"))
    n_md_steps > 0 || throw(ArgumentError("n_md_steps must be positive, got $(n_md_steps)"))
    self_adjustment_steps > 0 || throw(ArgumentError(
        "self_adjustment_steps must be positive, got $(self_adjustment_steps)"))
    foreach(ts -> check_parameter_key_collisions(ts.system), states)
    dt = ensemble_time_step(states)
    schedule(stage, frozen) =
        stage_schedule(stage, dt, n_md_steps, self_adjustment_steps; frozen)
    schedules = (adaptive=schedule(adaptive, false), production=schedule(production, true))
    return TSSEnsemble(states, Int(n_md_steps), Int(self_adjustment_steps), adaptive,
                       production, graph, loggers, equilibrate!, first_states,
                       reseed_temperature, carry_bias, values(tss_kwargs), schedules)
end

"""The common integrator time step of `states`; an `ArgumentError` if they differ."""
function ensemble_time_step(states)
    dts = map(states) do ts
        hasproperty(ts.integrator, :dt) || throw(ArgumentError(
            "the integrator of state $(repr(ts.name)) " *
            "($(nameof(typeof(ts.integrator)))) has no time step dt"))
        ts.integrator.dt
    end
    all(==(first(dts)), dts) || throw(ArgumentError(
        "every state of a TSSEnsemble must use the same dt, got $(unique(dts))"))
    return first(dts)
end

# Internal ensemble boundary: `template_states`, `prepare!`,
# `sample!`, `archive`, `replay_reference`, `carry_state`. `TSSEnsemble` is its only
# implementation.

"""
    Xisto.template_states(ensemble::TSSEnsemble)

The `ThermoState`s the ensemble was built from, in state order. They are templates: each
epoch samples copies of them, so they keep their initial configurations.
"""
template_states(ens::TSSEnsemble) = ens.thermo_states

"""
One epoch of one `TSSEnsemble`: the injected states, the TSS state and its stages. `ready`
is `(; simulation, readiness)`, the accepted adaptive stage and its readiness diagnostic,
once [`prepare!`](@ref) has passed the readiness check (else `nothing`).
"""
mutable struct TSSEnsembleRun{E<:TSSEnsemble,T,L<:NamedTuple}
    ensemble::E
    leg::Symbol
    state::T
    logger_factories::L
    ready::Any
    production::Any
    production_extensions::Int
    n_threads::Int
    show_progress::Bool
end

"""
Copies of the template states with `parameters` injected through each state's own
system, and the names injected into at least one state (names absent from a state are
skipped there). The templates are never mutated.
"""
function injected_thermo_states(ens::TSSEnsemble, parameters; parameter_names=nothing)
    requested = isnothing(parameters) ? String[] :
        String.(collect(something(parameter_names, keys(parameters))))
    injected = Set{String}()
    states = map(ens.thermo_states) do template
        sys = deepcopy(template.system)
        if !isnothing(parameters)
            present = FFParameterSet(sys)
            names = filter(name -> haskey(present, name), requested)
            union!(injected, names)
            sys = rebuild_base_system_with_parameters(sys, parameters; parameter_names=names)
        end
        validate_constraint_masses(sys)
        thermo_state_with_system(template, sys)
    end
    return states, filter(in(injected), requested)
end

"""The bias carried into this epoch, in the systems' float type, or `nothing`."""
function carried_bias(ens::TSSEnsemble, carry)
    ens.carry_bias && !isnothing(carry) && haskey(carry, "bias_kT") || return nothing
    names = [ts.name for ts in ens.thermo_states]
    String.(carry["state_names"]) == names || throw(ArgumentError(
        "the carried bias is for states $(carry["state_names"]), the ensemble has $(names)"))
    FT = Molly.float_type(first(ens.thermo_states).system)
    return FT.(carry["bias_kT"])
end

adaptive_readiness_action(accepted, attempt, max_extensions) = accepted ?
    :start_production : attempt > max_extensions ?
    :adaptive_extensions_exhausted : :extend_adaptive

"""
    prepare!(ens, parameters, carry, rng; leg, validity_settings, parameter_names=nothing,
             logger_factories=(;), history_writer=nothing, epoch=nothing,
             n_threads=Threads.nthreads(), show_progress=false,
             required=true) -> TSSEnsembleRun

Inject `parameters` (an `FFParameterSet` or `nothing`; only `parameter_names` if given),
equilibrate and adapt until ready. `carry` is the previous epoch's [`carry_state`](@ref) or
`nothing`. `logger_factories` are the frame-paired target loggers (name => `n_steps ->
logger`) of the production stage. When the adaptive attempts are exhausted, a `required`
ensemble is an error; otherwise the run is returned not ready (`run.ready === nothing`),
not to be sampled.
"""
function prepare!(ens::TSSEnsemble, parameters, carry, rng; leg::Symbol,
                  validity_settings::TSSValiditySettings, parameter_names=nothing,
                  logger_factories::NamedTuple=(;), history_writer=nothing, epoch=nothing,
                  n_threads::Integer=Threads.nthreads(), show_progress::Bool=false,
                  required::Bool=true)
    clash = intersect(keys(ens.loggers), keys(logger_factories))
    isempty(clash) || throw(ArgumentError(
        "monitoring logger names $(collect(clash)) are used by the targets' loggers"))
    states, injected_names = injected_thermo_states(ens, parameters; parameter_names)
    ens.equilibrate!(states, random_child_rng(rng); n_threads)
    isnothing(parameters) || validate_thermo_state_parameters(
        states, parameters; parameter_names=injected_names)
    state = TSSState(states; graph=ens.graph, initial_f=carried_bias(ens, carry),
                     ens.tss_kwargs...)
    run = TSSEnsembleRun(ens, leg, state, logger_factories, nothing, nothing, 0,
                         Int(n_threads), show_progress)
    run.ready = adapt_until_ready!(run, random_child_rng(rng), validity_settings;
                                   history_writer, epoch, required)
    return run
end

function initial_replica_states(ens::TSSEnsemble, n_replicas)
    isnothing(ens.first_states) &&
        return tss_initial_states(n_replicas, length(ens.thermo_states))
    return collect(Int, ens.first_states(n_replicas))
end

"""Per-replica loggers of a frozen stage: the target loggers plus the monitoring loggers."""
function frozen_replica_loggers(run::TSSEnsembleRun, n_replicas, frame_interval)
    targets = tss_replica_loggers(
        n_replicas; logger_factories=run.logger_factories, frame_interval)
    return [merge(loggers, deepcopy(run.ensemble.loggers)) for loggers in targets]
end

"""A fresh `TSSSimulation` of stage `name` (`:adaptive` or `:production`)."""
function stage_simulation(run::TSSEnsembleRun, name::Symbol; seeds=(;))
    stage = getproperty(run.ensemble.schedules, name)
    frozen = name != :adaptive
    n_replicas = stage.n_replicas
    replica_loggers = frozen ?
        frozen_replica_loggers(run, n_replicas, stage.frame_interval) :
        tss_replica_loggers(n_replicas; frame_interval=stage.frame_interval)
    # log_freq=1 keeps per-cycle TSS statistics; frozen stages log none.
    return tss_simulation(;
        state=run.state, stage, frozen,
        first_states=initial_replica_states(run.ensemble, n_replicas),
        replica_loggers,
        replay_frame_interval=frozen ? stage.frame_interval : nothing,
        log_freq=1,
        seeds...)
end

function active_state_temperature(ens::TSSEnsemble, active_state)
    integrator = ens.thermo_states[active_state.active_idx].integrator
    hasproperty(integrator, :temperature) || throw(ArgumentError(
        "the integrator of state $(active_state.active_idx) has no temperature; " *
        "pass reseed_temperature to the TSSEnsemble"))
    return integrator.temperature
end

"""Initial replica states of the next stage from a finished simulation."""
function replica_seeds(run::TSSEnsembleRun, finished, n_replicas, rng)
    ens = run.ensemble
    seeds = if isnothing(ens.reseed_temperature)
        resized_replica_seed_kwargs(
            finished, n_replicas; rng, temperature=nothing,
            randomize_duplicate_fn=(active_state, rng, _) -> randomize_duplicate_active_state!(
                active_state, rng, active_state_temperature(ens, active_state)))
    else
        resized_replica_seed_kwargs(finished, n_replicas; rng,
                                    temperature=ens.reseed_temperature)
    end
    return replica_seed_state_kwargs(seeds)
end

function run_stage!(run::TSSEnsembleRun, simulation, rng; label, n_cycles=nothing)
    isnothing(n_cycles) || set_tss_cycles!(simulation, n_cycles)
    terminal_info(
        "Simulation: ", label, " | cycles=", simulation.n_cycles,
        " | replicas=", length(simulation.replicas))
    elapsed = @elapsed simulate!(
        simulation; rng, n_threads=run.n_threads,
        replica_parallel=:serial, show_progress=run.show_progress)
    terminal_info("Simulation complete: ", label, " | elapsed=", terminal_value(elapsed), " s")
    return simulation
end

"""
Adaptive attempts until the readiness check passes; each failed attempt seeds the next.
Returns `(; simulation, readiness)` of the accepted attempt; when the attempts are
exhausted, an error, or `nothing` unless `required`.
"""
function adapt_until_ready!(run::TSSEnsembleRun, rng, settings::TSSValiditySettings;
                            history_writer, epoch, required=true)
    leg, state, stages = run.leg, run.state, run.ensemble.schedules
    label = string(leg)
    seeds = (;)
    for attempt in 1:(stages.adaptive.max_extensions + 1)
        adaptive = stage_simulation(run, :adaptive; seeds)
        run_stage!(run, adaptive, random_child_rng(rng); label="$leg adaptive $attempt")
        readiness = tss_readiness_diagnostics(state, settings; label)
        next_action = adaptive_readiness_action(
            readiness.accepted, attempt, stages.adaptive.max_extensions)
        report_gate(
            "$leg adaptive readiness";
            accepted=readiness.accepted,
            status=readiness.status,
            metric=readiness.max_standard_error_kbt,
            threshold=readiness.threshold_kbt,
            next_action,
        )
        isnothing(history_writer) || record_validity_diagnostic!(
            history_writer; epoch, phase=:adaptive_readiness, leg,
            attempt, status=readiness.status, action=next_action, readiness)
        readiness.accepted && return (; simulation=adaptive, readiness)
        seeds = replica_seeds(
            run, adaptive, stages.adaptive.n_replicas, random_child_rng(rng))
    end
    required || return nothing
    error("$leg failed its adaptive readiness limits")
end

"""
    sample!(run, rng; extension=false, label=…) -> run

Production with archive capture, seeded from the end of the accepted adaptive stage, or
(with `extension=true`) one production extension of `production.extension`, at most
`production.max_extensions` times.
"""
function sample!(run::TSSEnsembleRun, rng; extension::Bool=false,
                 label=extension ? "$(run.leg) production extension" :
                                   "$(run.leg) production")
    stage = run.ensemble.schedules.production
    if !extension
        isnothing(run.production) || throw(ArgumentError("production has already run"))
        isnothing(run.ready) && throw(ArgumentError("prepare! has not passed readiness"))
        production_rng = random_child_rng(rng)
        seeds = replica_seeds(
            run, run.ready.simulation, stage.n_replicas, random_child_rng(production_rng))
        run.production = stage_simulation(run, :production; seeds)
        run_stage!(run, run.production, random_child_rng(production_rng); label)
        return run
    end
    isnothing(run.production) && throw(ArgumentError("production has not run"))
    run.production_extensions < stage.max_extensions || throw(ArgumentError(
        "$(run.leg) production is already extended $(stage.max_extensions) times"))
    run.production_extensions += 1
    run_stage!(run, run.production, random_child_rng(rng); label,
               n_cycles=stage.extension_cycles)
    return run
end

can_extend(run::TSSEnsembleRun) =
    run.production_extensions < run.ensemble.schedules.production.max_extensions

"""The production frames so far (CPU copies)."""
archive(run::TSSEnsembleRun) = replay_archive(run.production)

"""
The replay estimators' reference: a fresh `TSSState` over the sampled states, seeded with
the epoch's reported free energies, whose windows carry the sampler's own bias (each
window's free energies and visit-control log densities, [`window_sampling_bias`](@ref)),
frozen since the end of adaptation. Its window mixtures are then the distributions the
production frames were drawn from; [`replay_reference_consistency`](@ref) checks that.
"""
function replay_reference(run::TSSEnsembleRun)
    thermo_states = [thermo_state_with_system(ts, ts.system)
                     for ts in run.state.state_space.thermo_states]
    seed = tss_free_energy_seed(run.state, :free_energy_seed; label=run.leg).seed
    reference = TSSState(thermo_states; graph=run.ensemble.graph, initial_f=seed,
                         run.ensemble.tss_kwargs...)
    return set_window_sampling_bias!(reference, window_sampling_bias(run.state))
end

"""
TOML-serialisable state carried to the next epoch: `"state_names"` and, when the TSS bias
is available, `"bias_kT"` (the reported free energies relative to state 1).
"""
function carry_state(run::TSSEnsembleRun)
    carry = Dict{String,Any}("state_names" => [ts.name for ts in run.ensemble.thermo_states])
    seed = tss_free_energy_seed(run.state, :free_energy_seed; label=run.leg).seed
    isnothing(seed) || (carry["bias_kT"] = Float64.(seed))
    return carry
end
