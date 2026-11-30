using LinearAlgebra

"""Set the next run of a TSS simulation to `n_cycles` complete cycles."""
function set_tss_cycles!(simulation, n_cycles)
    n_cycles > 0 || throw(ArgumentError(
        "TSS simulation duration must contain at least one complete cycle"))
    simulation.n_cycles = n_cycles
    return simulation
end

"""Spread initial replica states across the `n_states` ladder states when multiple replicas are used."""
tss_initial_states(n_replicas, n_states) =
    n_replicas == 1 ? [1] : round.(Int, range(1, stop=n_states, length=n_replicas))

"""Construct one named logger set for a TSS replica, logging every `frame_interval` MD steps."""
function tss_logger_set(; logger_factories=(;), frame_interval)
    loggers = (;)
    for (name, factory) in pairs(logger_factories)
        loggers = merge(loggers, NamedTuple{(name,)}((factory(frame_interval),)))
    end
    return loggers
end

"""Construct per-replica loggers used by Molly's TSS simulation machinery."""
function tss_replica_loggers(n_replicas; logger_factories=(;), frame_interval)
    return [
        tss_logger_set(; logger_factories, frame_interval)
        for _ in 1:n_replicas
    ]
end

"""
Create a Molly `TSSSimulation` for one adaptive or production `stage` (a
[`TSSStageSchedule`](@ref)). A frozen stage given `replay_frame_interval` records a
[`ReplayFrameLogger`](@ref) per replica, read back with [`replay_archive`](@ref).
"""
function tss_simulation(;
    state,
    stage::TSSStageSchedule,
    frozen,
    n_replicas=stage.n_replicas,
    first_states=tss_initial_states(n_replicas, n_states(state.state_space)),
    first_windows=nothing,
    replica_active_states=nothing,
    loggers=(),
    replica_loggers=nothing,
    replay_frame_interval=nothing,
    log_freq=100,
)
    replica_sample_loggers = nothing
    if !isnothing(replay_frame_interval)
        frozen || throw(ArgumentError("replay frames are recorded only in frozen TSS stages"))
        replica_sample_loggers = [
            (replay_frames=ReplayFrameLogger(replay_frame_interval),) for _ in 1:n_replicas]
    end
    return TSSSimulation(
        state;
        n_md_steps=stage.n_md_steps,
        n_cycles=stage.n_cycles,
        self_adjustment_steps=stage.self_adjustment_steps,
        log_freq,
        n_replicas,
        first_states,
        first_windows,
        replica_active_states,
        frozen,
        loggers,
        replica_loggers,
        replica_sample_loggers,
    )
end

"""Choose an initial TSS bias for a rebuilt state according to restart policy."""
function tss_free_energy_seed(state, policy::Symbol; label=nothing)
    policy == :none && return (seed=nothing, status=:none, reason=:disabled)
    policy == :free_energy_seed ||
        throw(ArgumentError("unknown restart_bias_policy $(policy)"))
    if isnothing(state.coupling)
        terminal_warning("Skipping TSS restart bias for ", label,
                         ": visit-control coupling is unavailable")
        return (seed=nothing, status=:skipped_unavailable, reason=:no_coupling)
    end
    seed = Molly.float_type(first(state.state_space.thermo_states).system).(
        state.coupling.reported_f)
    n_tss_states = n_states(state.state_space)
    if length(seed) != n_tss_states
        terminal_warning("Skipping TSS restart bias for ", label,
                         ": cached vector length ", length(seed),
                         " does not match ", n_tss_states, " states")
        return (seed=nothing, status=:skipped_incompatible, reason=:state_count_mismatch)
    end
    if !all(isfinite, seed)
        terminal_warning("Skipping TSS restart bias for ", label,
                         ": cached values are non-finite")
        return (seed=nothing, status=:skipped_nonfinite, reason=:nonfinite_seed)
    end
    seed .-= seed[1]
    return (seed=seed, status=:applied, reason=:cached_reported_free_energy)
end

"""Derive an independent child RNG from a parent RNG."""
function random_child_rng(rng)
    return MersenneTwister(rand(rng, UInt))
end

function stratified_replica_indices(replicas, n_replicas::Integer)
    n_replicas > 0 || throw(ArgumentError("n_replicas must be positive"))
    n_replicas <= length(replicas) ||
        throw(ArgumentError("cannot select $(n_replicas) replicas from $(length(replicas))"))

    selected = Int[]
    for window in sort(unique(replica.active_window for replica in replicas))
        length(selected) == n_replicas && return selected
        push!(selected, findfirst(replica -> replica.active_window == window, replicas))
    end
    for replica_i in eachindex(replicas)
        length(selected) == n_replicas && return selected
        replica_i in selected || push!(selected, replica_i)
    end
    return selected
end

function randomize_duplicate_active_state!(active_state, rng, temperature)
    random_velocities!(active_state.active_sys, temperature; rng=random_child_rng(rng))
    return active_state
end

function resized_replica_seed_kwargs(finished_sim, n_replicas::Integer;
                                     rng,
                                     temperature,
                                     randomize_duplicate_fn=randomize_duplicate_active_state!)
    replicas = collect(finished_sim.replicas)
    isempty(replicas) && throw(ArgumentError("finished TSS simulation has no replicas"))
    n_replicas > 0 || throw(ArgumentError("n_replicas must be positive"))

    active_states = Any[]
    active_windows = Int[]
    if n_replicas <= length(replicas)
        for replica_i in stratified_replica_indices(replicas, n_replicas)
            replica = replicas[replica_i]
            push!(active_states, replica.active_state)
            push!(active_windows, replica.active_window)
        end
    else
        for replica in replicas
            push!(active_states, replica.active_state)
            push!(active_windows, replica.active_window)
        end
        source_by_window = Dict(
            window => findall(replica -> replica.active_window == window, replicas)
            for window in sort(unique(replica.active_window for replica in replicas))
        )
        counts = Dict(window => count(==(window), active_windows) for window in keys(source_by_window))
        while length(active_states) < n_replicas
            min_count = minimum(values(counts))
            candidate_windows = sort([window for (window, count) in counts if count == min_count])
            window = rand(rng, candidate_windows)
            source_i = rand(rng, source_by_window[window])
            copied_active_state = deepcopy(replicas[source_i].active_state)
            randomize_duplicate_fn(copied_active_state, rng, temperature)
            push!(active_states, copied_active_state)
            push!(active_windows, window)
            counts[window] += 1
        end
    end

    return (;
        n_replicas=Int(n_replicas),
        first_states=[active_state.active_idx for active_state in active_states],
        first_windows=active_windows,
        replica_active_states=active_states,
    )
end

function replica_seed_state_kwargs(replica_seeds)
    isnothing(replica_seeds) && return (;)
    return (;
        first_states=replica_seeds.first_states,
        first_windows=replica_seeds.first_windows,
        replica_active_states=replica_seeds.replica_active_states,
    )
end

function leg_replay_data(frozen_sim; observable_names=())
    names = Tuple(unique(Symbol.(collect(observable_names))))
    validation = isempty(names) ?
        validate_tss_replay_archive(frozen_sim) :
        validate_tss_replay_archive(frozen_sim; logger_names=names)
    frames = isempty(names) ? validation : validation.frames
    logger_values = isempty(names) ? Dict{Symbol, Any}() : validation.logger_values
    logger_pairs = collect(pairs(logger_values))
    observable_values = NamedTuple{Tuple(first.(logger_pairs))}(Tuple(last.(logger_pairs)))
    return (; frames, observable_values)
end
