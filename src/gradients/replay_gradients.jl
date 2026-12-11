using Enzyme
using LinearAlgebra
using Molly
using ProgressMeter

"""
Thermodynamic states as unitless CPU copies, the parameter container spanning them, and per
state the `Molly.ParameterPlan`. Plans are built once and are read-only, so worker copies
share them. The container also holds the states' constraint-geometry parameters, which the
copies (built without constraints) do not have; `coordinate_map` maps the archived frames,
sampled at the states' constraint geometry, to a candidate's (`mapped_replay_source`), or
is `nothing` when the states have no such parameters.
"""
struct MollyGradientContext{P <: FFParameterSet}
    thermo_states::Vector
    params::P
    plans::Vector
    gradient_float_type::Type
    atom_charge_storage_type::Type
    active_indices::Vector{Int}
    # A `ReplayPartition` of the states (energies and gradients as a shared part plus a
    #   small per-state part), or `nothing`: see `replay_partition`.
    partition::Any
    coordinate_map::Union{Nothing, CoordinateMap}
end

MollyGradientContext(ctx::MollyGradientContext; thermo_states=ctx.thermo_states,
                     active_indices=ctx.active_indices,
                     partition=thermo_states === ctx.thermo_states ? ctx.partition : nothing) =
    MollyGradientContext(thermo_states, ctx.params, ctx.plans, ctx.gradient_float_type,
                         ctx.atom_charge_storage_type, active_indices, partition,
                         ctx.coordinate_map)

struct TSSReplayFreeEnergyGradients{T, I}
    target_states::Vector{I}
    local_gradients::Vector{Matrix{T}}
    gradients::Matrix{T}
    active_indices::Vector{Int}
    param_names::Vector{String}
    reference_state::I
end

struct TSSReplayObservableGradients{T, I}
    name::Symbol
    target_states::Vector{I}
    local_gradients::Vector{Matrix{T}}
    gradients::Matrix{T}
    active_indices::Vector{Int}
    param_names::Vector{String}
end

struct TSSReplayGradients{F, O}
    free_energies::F
    observables::O
    gradient_caches::Union{Nothing,Vector}
end

struct LocalReplayGradientCache{T, I}
    window::Int
    target_states::Vector{I}
    frame_indices::Vector{Int}
    state_gradients::Vector{Matrix{T}}
end

"""
Direct gradient of an observable that is a scaled reduced potential: averaged in state `s`,
its derivative is `scales[s]` times the reduced-potential gradient of state `rows[s]`
(default `rows[s] = s`).
"""
struct ReducedPotentialDirectGradientScales{T}
    scales::Vector{T}
    rows::Vector{Int}
end

ReducedPotentialDirectGradientScales(scales::Vector) =
    ReducedPotentialDirectGradientScales(scales, collect(eachindex(scales)))

"""Thread partitioning and neighbour reuse of replay and gradient calculations."""
struct ReplayTaskSettings
    outer_tasks::Int
    recompute_neighbors::Bool
end

ReplayTaskSettings(outer_tasks::Integer) = ReplayTaskSettings(Int(outer_tasks), true)

"""
    ReplayTaskSettings(; outer_tasks=Threads.nthreads(), available_threads=Threads.nthreads(),
                       recompute_neighbors=true)

Validated replay threading: `outer_tasks` frame workers, using at most
`available_threads` threads. With `recompute_neighbors=false` each frame's neighbour list
is built once and kept in the replay cache, for every later energy, gradient and
observable evaluation of that frame (memory: one list per frame); with `true` it is built
at every evaluation.
"""
function ReplayTaskSettings(; outer_tasks=Threads.nthreads(),
                            available_threads=Threads.nthreads(),
                            recompute_neighbors::Bool=true)
    available_threads > 0 || throw(ArgumentError("available_threads must be positive"))
    outer_tasks > 0 ||
        throw(ArgumentError("outer_tasks must be positive, got $(outer_tasks)"))
    outer_tasks <= available_threads || throw(ArgumentError(
        "outer_tasks must not exceed $(available_threads) Julia threads, got $(outer_tasks)"))
    return ReplayTaskSettings(Int(outer_tasks), recompute_neighbors)
end

struct TSSReplayCache{F, G, N}
    frames::F
    geometries::G
    frame_indices_by_window::Vector{Vector{Int}}
    # Per-frame neighbour lists, filled on first use (`cached_frame_neighbors`; one entry
    #   per frame, a list per kind), or `nothing` when they are rebuilt at every evaluation.
    neighbors::N
end

TSSReplayCache(frames, geometries, frame_indices_by_window) =
    TSSReplayCache(frames, geometries, frame_indices_by_window, nothing)

replay_source_frames(frames) = frames
replay_source_frames(cache::TSSReplayCache) = cache.frames

"""
Archived frames mapped to a candidate's values of the coordinate-map parameters
(`mapped_replay_source`): `source` is the archived replay source, `values` the values the
geometries are mapped to, `log_jacobians` the map's log|J| per frame, and `neighbors` the
per-frame neighbour lists of the mapped geometries (filled on first use) when `source`
keeps them, never the archived frames' lists.
"""
struct MappedReplaySource{S, G, N}
    source::S
    values::Vector{Float64}
    geometries::G
    log_jacobians::Vector{Float64}
    neighbors::N
end

replay_source_frames(mapped::MappedReplaySource) = replay_source_frames(mapped.source)

"""The per-frame neighbour lists `source` keeps, or `nothing`."""
frame_neighbor_cache(source) = nothing
frame_neighbor_cache(cache::TSSReplayCache) = cache.neighbors
frame_neighbor_cache(mapped::MappedReplaySource) = mapped.neighbors

function replay_source_geometry(ctx::MollyGradientContext, source, frame_i::Integer)
    return context_frame_geometry(ctx, replay_source_frames(source)[frame_i])
end

function replay_source_geometry(ctx::MollyGradientContext, cache::TSSReplayCache,
                                frame_i::Integer)
    return cache.geometries[frame_i]
end

replay_source_geometry(::MollyGradientContext, mapped::MappedReplaySource, frame_i::Integer) =
    mapped.geometries[frame_i]

"""
    mapped_replay_source(ctx, source, params)

The replay source whose geometries are the archived frames of `source` mapped by the
context's coordinate map to the values of its parameters in `params`: `source` itself when
the context has no map or `params` hold the map's reference values (the archive's own
geometry), otherwise a `MappedReplaySource` with fresh neighbour lists. Always mapped from
the archived frames, so a source already mapped to `params` is returned as it is and one
mapped elsewhere is mapped again from its archive.
"""
mapped_replay_source(ctx::MollyGradientContext, source, params) =
    mapped_replay_source(ctx.coordinate_map, ctx, source, params)

# No context: nothing is evaluated on the frames (only logged values are used)
mapped_replay_source(::Nothing, source, params) = source

mapped_replay_source(::Nothing, ctx, source, params) = source

function mapped_replay_source(cmap::CoordinateMap, ctx, source, params)
    values = coordinate_map_values(cmap, params)
    archived = source isa MappedReplaySource ? source.source : source
    source isa MappedReplaySource && source.values == values && return source
    values == coordinate_map_reference(cmap) && return archived
    n_frames = length(replay_source_frames(archived))
    geometries = Vector{Any}(undef, n_frames)
    log_jacobians = Vector{Float64}(undef, n_frames)
    Threads.@threads for frame_i in 1:n_frames
        coords, boundary = replay_source_geometry(ctx, archived, frame_i)
        geometries[frame_i] = (map_coordinates(cmap, coords, boundary, values), boundary)
        log_jacobians[frame_i] = coordinate_map_log_jacobian(cmap, coords, boundary, values)
    end
    geometries = n_frames == 0 ? geometries : [g for g in geometries]
    neighbors = isnothing(frame_neighbor_cache(archived)) ? nothing :
        Vector{Any}(nothing, n_frames)
    return MappedReplaySource(archived, values, geometries, log_jacobians, neighbors)
end

function tss_replay_cache(state, frames, ::Type{T};
                          cache_neighbors::Bool=false) where {T <: AbstractFloat}
    geometries = [frame_geometry(frame, T) for frame in frames]
    frame_indices_by_window = [
        findall(frame -> frame.active_window == window_i, frames)
        for window_i in eachindex(state.estimators)
    ]
    neighbors = cache_neighbors ? Vector{Any}(nothing, length(frames)) : nothing
    return TSSReplayCache(frames, geometries, frame_indices_by_window, neighbors)
end

function subset_replay_cache(cache::TSSReplayCache, idxs)
    frames = cache.frames[idxs]
    return TSSReplayCache(
        frames,
        cache.geometries[idxs],
        [
            findall(frame -> frame.active_window == window_i, frames)
            for window_i in eachindex(cache.frame_indices_by_window)
        ],
        isnothing(cache.neighbors) ? nothing : cache.neighbors[idxs],
    )
end

"""
The neighbours of frame `frame_i` of `source` for state `state_index`: from the replay
cache when it keeps neighbour lists and every state of `ctx` shares one neighbour
signature (built on first use), otherwise built now.
"""
function replay_frame_neighbors(ctx::MollyGradientContext, source, state_index::Integer,
                                frame_i::Integer, coords, boundary)
    build() = last(streaming_frame_neighbors(ctx, state_index, coords, boundary))
    shared_neighbor_signature(ctx.thermo_states, eachindex(ctx.thermo_states)) ||
        return build()
    return cached_frame_neighbors(build, source, frame_i, :whole)
end

"""
The list `kind` of frame `frame_i`, kept in the replay cache when it keeps neighbour lists
(built by `build()` on first use), otherwise `build()`.
"""
function cached_frame_neighbors(build, source, frame_i::Integer, kind::Symbol)
    cache = frame_neighbor_cache(source)
    isnothing(cache) && return build()
    # Each frame is processed by one worker per pass, so no two tasks write one entry.
    entry = cache[frame_i]
    isnothing(entry) && (entry = cache[frame_i] = Dict{Symbol,Any}())
    return get!(() -> kept_neighbors(build()), entry, kind)
end

# A list rebuilt in place belongs to its finder, whose next build overwrites it
#   (`system_frame_neighbors`): the cache keeps a copy of its pairs.
kept_neighbors(neighbors::Molly.NeighborList) =
    Molly.NeighborList(neighbors.n, neighbors.list[1:neighbors.n])
kept_neighbors(neighbors) = neighbors

"""`(finder, neighbors)` for `frame = (source, frame_i)` (cached as above), or built now."""
frame_neighbors(ctx, frame, state_index, coords, boundary) = isnothing(frame) ?
    streaming_frame_neighbors(ctx, state_index, coords, boundary) :
    (nothing, replay_frame_neighbors(ctx, first(frame), state_index, last(frame),
                                     coords, boundary))

"""The (master, λ-part) neighbour lists of a frame (`frame = (source, frame_i)`, cached)."""
function partition_frame_neighbors(partition, frame, coords, boundary)
    isnothing(frame) && return partition_neighbors(partition, coords, boundary)
    source, frame_i = frame
    # Only the split is kept: the parts' lists together hold every pair of the whole list.
    return cached_frame_neighbors(source, frame_i, :partition) do
        cache = frame_neighbor_cache(source)
        entry = isnothing(cache) ? nothing : cache[frame_i]
        whole = !isnothing(entry) && haskey(entry, :whole) ? entry[:whole] :
            last(system_frame_neighbors(partition.neighbor_system, coords, boundary))
        split_partition_neighbors(partition, whole)
    end
end

function tss_local_replay_weights(state, cache::TSSReplayCache, window_i::Integer)
    return tss_local_replay_weights(
        state,
        cache.frames,
        window_i;
        frame_indices=cache.frame_indices_by_window[window_i],
    )
end

function tss_replay_weights(state, cache::TSSReplayCache)
    isempty(cache.frames) && error("cannot compute replay weights from an empty archive")
    return [
        tss_local_replay_weights(state, cache, window_i)
        for window_i in eachindex(state.estimators)
    ]
end

function tss_replay_free_energies(state, cache::TSSReplayCache; reference_state=1,
                                  visited_only=false)
    return tss_replay_free_energies(
        state,
        tss_replay_weights(state, cache);
        reference_state,
        visited_only,
    )
end

"""
`process_frame(row, worker_i)` for every row, on `n_outer` tasks; worker `worker_i` runs in
its own task with the scratch `scratch[worker_i]` (`with_replay_scratch`), new ones unless
given (so that a pass in batches keeps its workers' finders).
"""
function run_replay_frame_workers!(process_frame, rows;
                                   parallel=true,
                                   max_outer_tasks=typemax(Int),
                                   tasks::ReplayTaskSettings=ReplayTaskSettings(),
                                   scratch=nothing)
    n_outer = min(replay_frame_worker_count(rows; parallel, tasks), max_outer_tasks)
    isnothing(scratch) && (scratch = [ReplayWorkerScratch() for _ in 1:n_outer])
    if n_outer == 1
        with_replay_scratch(scratch[1]) do
            for row_i in rows
                process_frame(row_i, 1)
            end
        end
        return nothing
    end
    @sync for worker_i in 1:n_outer
        Threads.@spawn with_replay_scratch(scratch[worker_i]) do
            for row_pos in worker_i:n_outer:length(rows)
                process_frame(rows[row_pos], worker_i)
            end
        end
    end
    return nothing
end

function replay_frame_worker_count(rows; parallel=true,
                                   tasks::ReplayTaskSettings=ReplayTaskSettings())
    settings = parallel ? tasks : ReplayTaskSettings(1)
    return min(settings.outer_tasks, length(rows))
end

struct TSSFisherDiagnostics{T}
    ess::T
    ess_ratio::T
    window_ess_ratios::Vector{T}
    min_eigenvalue::T
    max_eigenvalue::T
end

"""Centered score moments for one physical thermodynamic state."""
struct TSSStateFisherMoment{T, I}
    state::I
    weight::T
    mean_score::Vector{T}
    second_moment::Matrix{T}
    fisher::Matrix{T}
    ess::T
end

"""Conditional Fisher geometry plus the frozen-bias mixture decomposition."""
struct TSSFisherEstimate{T, I}
    fisher::Matrix{T}
    state_moments::Vector{TSSStateFisherMoment{T, I}}
    frozen_bias_fisher::Matrix{T}
    between_state_fisher::Matrix{T}
    diagnostics::TSSFisherDiagnostics{T}
end

function collect_after_threaded_chunk()
    GC.enable(true)
    GC.gc(true)
    return nothing
end

function logged_replay_phase(f, phase::Symbol)
    live_before = Base.gc_live_bytes()
    timing = @timed f()
    @logmsg XISTO_VERBOSE_LEVEL "Replay phase complete" phase elapsed_seconds=timing.time allocated_bytes=timing.bytes gc_seconds=timing.gctime gc_live_before_bytes=live_before gc_live_after_bytes=Base.gc_live_bytes() max_rss_bytes=Int(Sys.maxrss())
    return timing.value
end

logged_replay_phase(f, phase::Symbol, enabled::Bool) =
    enabled ? logged_replay_phase(f, phase) : f()

release_replay_gradient_caches(x) = x

function release_replay_gradient_caches(gradients::TSSReplayGradients)
    return TSSReplayGradients(gradients.free_energies, gradients.observables, nothing)
end

function release_replay_gradient_caches(summary::NamedTuple)
    :direct_observable_gradients in keys(summary) &&
        (summary = merge(summary, (; direct_observable_gradients=nothing)))
    (:gradients in keys(summary) && summary.gradients isa TSSReplayGradients) ||
        return summary
    return merge(summary, (; gradients=release_replay_gradient_caches(summary.gradients)))
end

checked_gradient_float_type(::Type{T}) where {T <: AbstractFloat} = T
checked_gradient_float_type(T) =
    throw(ArgumentError("gradient_float_type must be an AbstractFloat type, got $(T)"))

function validate_active_indices(params, active_indices)
    active = sort!(unique!(Int.(collect(active_indices))))
    all(i -> 1 <= i <= length(params), active) ||
        throw(ArgumentError("active parameter indices must be in 1:$(length(params))"))
    return active
end

function validate_gradient_pme_safety(thermo_states)
    for state in thermo_states, inter in state.system.general_inters
        inter isa Molly.PME && !inter.grad_safe &&
            throw(ArgumentError(
                "PME replay gradients require System(...; grad_safe=true)"))
    end
    return true
end

"""
Check that every system of `systems` holds, for each parameter of `params` it has, the
container's value, and so does every system of `constraint_systems` for its
constraint-geometry parameters (`constraint_geometry_parameters`): the replay injects those
values into every state and maps every state's frames with that constraint geometry, so a
state whose own differ (another dielectric, scaled charges, another constrained bond
length) would be replayed with another Hamiltonian than the one it was sampled with.
"""
function check_state_parameter_values(systems, params::FFParameterSet; ff=nothing,
                                      constraint_systems=())
    function check(k, name, value)
        i = schema_slot(params.schema, name)
        i == 0 && return nothing
        expected = Float64(params.values[i])
        isapprox(Float64(value), expected; rtol=1e-6, atol=1e-8) || throw(ArgumentError(
            "state $k has $name = $value, but the replay would use $expected (the " *
            "first state's value that has it): the replay needs states whose parameter " *
            "values are the same"))
        return nothing
    end
    for (k, sys) in pairs(systems), (name, value) in Molly.extract_parameters(sys, ff)
        check(k, name, value)
    end
    for (k, sys) in pairs(constraint_systems),
            (name, value) in constraint_geometry_parameters(sys)
        check(k, name, value)
    end
    return true
end

# The unitless copies are converted with grad_safe=true, so the source states need not be
function molly_gradient_context(thermo_states; ff=nothing, active_indices=nothing,
                                gradient_float_type=Float64)
    T = checked_gradient_float_type(gradient_float_type)
    states = collect(thermo_states)
    atom_charge_storage_type = fieldtype(eltype(first(states).system.atoms), :charge)
    cpu_states = [cpu_unitless_thermo_state(ts, T) for ts in states]
    validate_gradient_pme_safety(cpu_states)
    systems = [ts.system for ts in states]
    params = parameter_set([ts.system for ts in cpu_states], systems; ff)
    check_state_parameter_values([ts.system for ts in cpu_states], params; ff,
                                 constraint_systems=systems)
    # One plan per state: a plan keeps its own system's atoms (λ, alchemical role) and
    #   interaction lists. The container has no `*_mass` keys, so atoms keep their masses.
    plans = [Molly.ParameterPlan(ts.system, params) for ts in cpu_states]
    active = isnothing(active_indices) ? collect(eachindex(values(params))) :
        validate_active_indices(params, active_indices)
    return MollyGradientContext(cpu_states, params, plans, T, atom_charge_storage_type, active,
                                replay_partition(cpu_states, params, plans),
                                context_coordinate_map(systems))
end

"""
Molly's alchemical partition of the replay states, with an injection plan per part: each
state's energy is E(master) + E(lambda[k]), where `master` holds the interactions that
every state shares (pairs between unperturbed atoms) and `lambda[k]` the pairs that involve
a perturbed atom and state k's own interactions. A replayed frame then evaluates (and
differentiates) the large shared part once instead of once per state.
"""
struct ReplayPartition{M, L, PM, PL, S}
    master::M
    lambda::L
    master_plan::PM
    lambda_plans::PL
    # The atoms the partition treats as perturbed, and a state system whose neighbour list
    #   splits into the parts' lists (`split_partition_neighbors`).
    perturbed::BitVector
    neighbor_system::S
end

"""
The `ReplayPartition` of `thermo_states`, or `nothing` where it does not apply or would not
pay: fewer than two distinct Hamiltonians (a temperature or pressure ladder), general
interactions other than `ReplaySeparableGeneral` (Ewald sums, dispersion corrections and
bias potentials; another's energy may not split into parts), states whose neighbour finders
differ, or as many perturbed atoms as half the system. With an Ewald sum whose charges vary between the states (decoupled electrostatics),
Molly's partition keeps it in every state's part: only the real-space pairs are then
shared; likewise a dispersion correction that differs between the states (λ-scaled sterics).
A bias potential (a restraint) has the same energy in every state, in whichever part.
The partition is checked once: for every state, at its own coordinates, E(master) +
E(lambda[k]) must equal the state's energy to round-off, or the states are evaluated whole.
"""
function replay_partition(thermo_states, params, plans)
    n_distinct_hamiltonians(thermo_states) > 1 || return nothing
    all(ts -> all(inter -> inter isa ReplaySeparableGeneral, ts.system.general_inters),
        thermo_states) || return nothing
    shared_neighbor_signature(thermo_states, eachindex(thermo_states)) || return nothing
    neighbor_system = first(thermo_states).system
    nf = neighbor_system.neighbor_finder
    isnothing(nf) || isfinite(nf.dist_cutoff) || return nothing
    parts = alchemical_partition_systems(thermo_states)
    2 * count(parts.perturbed) < length(neighbor_system) || return nothing
    parts = (; parts..., master=replay_general_inters_system(parts.master),
             lambda=map(replay_general_inters_system, parts.lambda))
    partition = ReplayPartition(parts.master, parts.lambda,
        Molly.ParameterPlan(parts.master, params),
        [Molly.ParameterPlan(sys, params) for sys in parts.lambda],
        parts.perturbed, neighbor_system)
    for (state_i, ts) in pairs(thermo_states)
        coords, boundary = ts.system.coords, ts.system.boundary
        whole = injected_system(ts.system, plans[state_i], params, coords, boundary, nothing)
        expected = potential_energy(whole, last(system_frame_neighbors(whole, coords, boundary));
                                    n_threads=1)
        energy = partition_energy(partition, params, state_i, coords, boundary,
                                  partition_neighbors(partition, coords, boundary)...)
        abs(energy - expected) <= 1e-8 * max(abs(expected), 1) || begin
            @logmsg XISTO_VERBOSE_LEVEL "Alchemical partition disagrees with the whole system; replaying states whole" state=state_i whole=expected partitioned=energy
            return nothing
        end
    end
    return partition
end

function n_distinct_hamiltonians(thermo_states)
    distinct = []
    for ts in thermo_states
        any(sys -> same_energy_hamiltonian(ts.system, sys), distinct) || push!(distinct, ts.system)
    end
    return length(distinct)
end

"""The (master, λ-part) neighbour lists of one geometry."""
partition_neighbors(partition::ReplayPartition, coords, boundary) = split_partition_neighbors(
    partition, last(system_frame_neighbors(partition.neighbor_system, coords, boundary)))

"""
The (master, λ-part) lists from the whole system's list: the partition's master excludes
every pair with a perturbed atom and its λ parts keep only those, with the same eligible and
special pairs otherwise, so filtering one list equals building the parts' own (which, from
their dense masks, costs several times more).
"""
function split_partition_neighbors(partition::ReplayPartition, neighbors)
    neighbors isa Molly.NeighborList || return neighbors, neighbors
    pairs = @view neighbors.list[1:neighbors.n]
    involves_perturbed((i, j, _)) = partition.perturbed[i] || partition.perturbed[j]
    master = filter(!involves_perturbed, pairs)
    lambda = filter(involves_perturbed, pairs)
    return Molly.NeighborList(length(master), master), Molly.NeighborList(length(lambda), lambda)
end

"""E(master) + E(lambda[state_i]) with `params` injected, given both neighbour lists."""
partition_energy(partition::ReplayPartition, params, state_i, coords, boundary,
                 master_neighbors, lambda_neighbors) =
    partition_part_energy(partition.master, partition.master_plan, params, coords, boundary,
                          master_neighbors) +
    partition_part_energy(partition.lambda[state_i], partition.lambda_plans[state_i], params,
                          coords, boundary, lambda_neighbors)

partition_part_energy(sys, plan, params, coords, boundary, neighbors,
                      general_inters=nothing) = potential_energy(
    injected_system(sys, plan, params, coords, boundary, general_inters), neighbors;
    n_threads=1)

# The function Enzyme differentiates for one part (as `state_reduced_potential_values`).
partition_part_energy_values(θ, schema::ParameterSchema, sys, plan, coords, boundary,
                             neighbors, general_inters) =
    partition_part_energy(sys, plan, FFParameterSet(schema, θ), coords, boundary, neighbors,
                          general_inters)

"""∂E(part)/∂θ of the active parameters, as `reduced_potential_gradient` for a state."""
function partition_part_gradient(ctx::MollyGradientContext, sys, plan, coords, boundary,
                                 neighbors; params=ctx.params)
    θ = values(params)
    dθ = zero(θ)
    # As `reduced_potential_gradient`: PME needs shadows of the grids it writes.
    general_arg = any(inter -> inter isa Molly.PME, sys.general_inters) ?
        Enzyme.Duplicated(sys.general_inters, pme_shadow(sys.general_inters)) :
        Enzyme.Const(nothing)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse),
        partition_part_energy_values,
        Enzyme.Active,
        Enzyme.Duplicated(θ, dθ),
        Enzyme.Const(params.schema),
        Enzyme.Const(sys),
        Enzyme.Const(plan),
        Enzyme.Const(coords),
        Enzyme.Const(boundary),
        Enzyme.Const(neighbors),
        general_arg,
    )
    return dθ[ctx.active_indices]
end

tss_gradient_context(state; kwargs...) =
    molly_gradient_context(state.state_space.thermo_states; kwargs...)

function selected_tss_gradient_context(state; ff=nothing, active_indices=nothing,
                                       gradient_float_type=Float64)
    return tss_gradient_context(state; ff, active_indices, gradient_float_type)
end

function with_active_indices(ctx::MollyGradientContext, active_indices)
    return MollyGradientContext(
        ctx; active_indices=validate_active_indices(ctx.params, active_indices))
end

parameter_names(ctx::MollyGradientContext) = collect(keys(ctx.params))
active_parameter_names(ctx::MollyGradientContext) = parameter_names(ctx)[ctx.active_indices]

"""
    injected_system(ctx, params, state_index, coords, boundary[, general_inters])

The state's system with the parameters of `params` (charges included) injected through the
state's plan, and the given geometry. Every field that is not a parameter
comes from the state's own system. `general_inters`, if given, is the state's own
tuple of general interactions, passed so that a differentiated PME can be `Duplicated`: the
injection goes through it, so its PMEs (which have no injectable parameters) are the ones
evaluated, and a dispersion correction gets the factors of the injected parameters.
"""
injected_system(ctx::MollyGradientContext, params, state_index::Integer, coords, boundary,
                general_inters=nothing) =
    injected_system(ctx.thermo_states[state_index].system, ctx.plans[state_index],
                    params, coords, boundary, general_inters)

# Molly's injection builds the general interactions' tuple itself; assembling one here from
#   the given PMEs and the injected corrections is not typeable by Enzyme.
function injected_system(sys_ref::System, plan, params, coords, boundary, general_inters)
    sys = isnothing(general_inters) ? sys_ref : rebuild_system_like(sys_ref; general_inters)
    injected = Molly.inject_gradients(sys, params, plan, coords)
    return rebuild_system_like(
        sys_ref;
        atoms=injected.atoms,
        coords,
        boundary,
        pairwise_inters=injected.pairwise_inters,
        specific_inter_lists=injected.specific_inter_lists,
        general_inters=injected.general_inters,
    )
end

function injected_system_template(ctx::MollyGradientContext, params, state_index::Integer)
    sys_ref = ctx.thermo_states[state_index].system
    return injected_system(ctx, params, state_index, sys_ref.coords, sys_ref.boundary)
end

function injected_system_templates(ctx::MollyGradientContext, params)
    return [
        injected_system_template(ctx, params, state_index)
        for state_index in eachindex(ctx.thermo_states)
    ]
end

"""
The distance within which a replay frame needs its neighbours: the largest cutoff of the
pairwise interactions that use the neighbour list (plus a margin of 1e-4 nm, so that a pair
at the cutoff is never lost to rounding), capped at the finder's own `dist_cutoff`, whose
skin only matters between list rebuilds in MD. The finder's cutoff if any of those
interactions has no finite distance cutoff, or if the system has general interactions
other than `ReplaySeparableGeneral`, none of which reads the neighbour list.
"""
function replay_neighbor_cutoff(sys)
    nf = sys.neighbor_finder
    all(inter -> inter isa ReplaySeparableGeneral, sys.general_inters) ||
        return nf.dist_cutoff
    cutoffs = Float64[]
    for inter in sys.pairwise_inters
        Molly.use_neighbors(inter) || continue
        cutoff = interaction_distance_cutoff(inter)
        isnothing(cutoff) && return nf.dist_cutoff
        push!(cutoffs, cutoff)
    end
    isempty(cutoffs) && return nf.dist_cutoff
    return min(nf.dist_cutoff, maximum(cutoffs) + 1e-4)
end

function interaction_distance_cutoff(inter)
    cutoff = hasproperty(inter, :cutoff) ? inter.cutoff :
             hasproperty(inter, :dist_cutoff) ? inter.dist_cutoff : nothing
    cutoff isa Molly.AbstractCutoff && (cutoff = hasproperty(cutoff, :dist_cutoff) ?
        cutoff.dist_cutoff : nothing)
    cutoff isa Real && isfinite(cutoff) && cutoff > 0 || return nothing
    return Float64(cutoff)
end

streaming_frame_neighbors(ctx::MollyGradientContext, state_index::Integer, coords,
                          boundary) =
    system_frame_neighbors(ctx.thermo_states[state_index].system, coords, boundary)

"""
`(finder, neighbors)` of the system `sys_ref` at one geometry, at `replay_neighbor_cutoff`.
In a replay frame worker (`with_replay_scratch`) the list is rebuilt in place by the
worker's own finder for that neighbour system, so it is valid only until the worker's next
build for it (`cached_frame_neighbors` keeps copies); elsewhere a new finder builds it.
"""
function system_frame_neighbors(sys_ref, coords, boundary)
    nf = sys_ref.neighbor_finder
    if isnothing(nf) || !isfinite(nf.dist_cutoff)
        sys = rebuild_system_like(sys_ref; coords, boundary)
        return nothing, Molly.find_neighbors(sys; n_threads=1)
    end
    cutoff = replay_neighbor_cutoff(sys_ref)
    scratch = current_replay_scratch()
    finder = isnothing(scratch) ? replay_cell_list_finder(nf, cutoff, coords, boundary) :
        scratch_frame_finder!(scratch, nf, cutoff, coords, boundary)
    sys = rebuild_system_like(sys_ref; coords, boundary)
    return finder, rebuild_frame_neighbors!(finder, sys)
end

"""
Scratch of one replay frame worker, owned by one task at a time (`with_replay_scratch`):
neighbour finders whose lists are rebuilt in place frame after frame, one per neighbour
system (eligible and special matrices, cutoff, geometry types), and the zero shadow of the
general interactions with a PME it differentiated last (`pme_shadow`), as
`general_inters => shadow`.
"""
mutable struct ReplayWorkerScratch
    const finders::Vector{Any}
    pme_shadow::Union{Nothing,Pair}
end

ReplayWorkerScratch() = ReplayWorkerScratch(Any[], nothing)

const REPLAY_SCRATCH_KEY = :xisto_replay_worker_scratch

"""`f()` with `scratch` as the current task's replay worker scratch."""
with_replay_scratch(f, scratch::ReplayWorkerScratch) =
    task_local_storage(f, REPLAY_SCRATCH_KEY, scratch)

"""The current task's replay worker scratch, or `nothing` outside the frame workers."""
current_replay_scratch() = get(task_local_storage(), REPLAY_SCRATCH_KEY, nothing)

function scratch_frame_finder!(scratch::ReplayWorkerScratch, nf, cutoff, coords, boundary)
    geometry_type = typeof((coords, boundary))
    for entry in scratch.finders
        entry.eligible === nf.eligible && entry.special === nf.special &&
            entry.cutoff == cutoff && entry.geometry_type === geometry_type &&
            return entry.finder
    end
    finder = replay_cell_list_finder(nf, cutoff, coords, boundary)
    push!(scratch.finders,
          (; eligible=nf.eligible, special=nf.special, cutoff, geometry_type, finder))
    return finder
end

"""
A zero shadow of `general_inters` for a differentiated PME (whose Enzyme rules write into
the shadows of its grids): the current replay worker's own, zeroed again, if it last
differentiated the same general interactions, otherwise a new one (which it keeps instead).
"""
function pme_shadow(general_inters)
    scratch = current_replay_scratch()
    isnothing(scratch) && return Enzyme.make_zero(general_inters)
    last_shadow = scratch.pme_shadow
    if isnothing(last_shadow) || first(last_shadow) !== general_inters
        shadow = Enzyme.make_zero(general_inters)
        scratch.pme_shadow = general_inters => shadow
        return shadow
    end
    shadow = last(last_shadow)
    # Zeroes the arrays, the adjoints of the grids that carry the derivatives through the
    #   PME; fields it cannot reset in place hold only derivatives with respect to the PME's
    #   own inputs, which nothing reads.
    Enzyme.remake_zero!(shadow)
    return shadow
end

function injected_reduced_potential(params, ctx::MollyGradientContext,
                                    state_index::Integer, coords, boundary,
                                    neighbors, n_threads::Integer, general_inters=nothing)
    return injected_reduced_potential(
        params, ctx.thermo_states[state_index], ctx.plans[state_index], coords, boundary,
        neighbors, n_threads, general_inters)
end

function injected_reduced_potential(params, ts::ThermoState, plan, coords, boundary,
                                    neighbors, n_threads::Integer, general_inters)
    sys = injected_system(ts.system, plan, params, coords, boundary, general_inters)
    energy = potential_energy(sys, neighbors; n_threads)
    return reduced_potential(ts, energy, boundary)
end

# The function Enzyme differentiates: the container is rebuilt around the values vector θ.
#   It takes one state's parts, not the context, whose states are not concretely typed:
#   behind that dynamic dispatch Enzyme failed in Molly's `inject_atoms`
#   (EnzymeNoDerivativeError, "cannot handle unknown binary operator").
state_reduced_potential_values(θ, schema::ParameterSchema, args...) =
    injected_reduced_potential(FFParameterSet(schema, θ), args...)

function injected_template_reduced_potential(ctx::MollyGradientContext,
                                             state_index::Integer, template,
                                             coords, boundary, neighbors,
                                             n_threads::Integer)
    ts = ctx.thermo_states[state_index]
    sys = rebuild_system_like(template; coords, boundary)
    energy = potential_energy(sys, neighbors; n_threads)
    return reduced_potential(ts, energy, boundary)
end

function thermo_state_with_system(ts, sys)
    return ThermoState{typeof(sys), typeof(ts.integrator), typeof(ts.beta), typeof(ts.p)}(
        sys,
        deepcopy(ts.integrator),
        ts.beta,
        ts.p,
        ts.name,
    )
end

function minimum_frame_separation(coords, boundary)
    minimum_distance = Inf
    for i in eachindex(coords), j in firstindex(coords):(i - 1)
        distance = norm(Molly.vector(coords[i], coords[j], boundary))
        minimum_distance = min(minimum_distance, Float64(ustrip(distance)))
    end
    return minimum_distance
end

function archived_active_reduced_potential(frame)
    local_state = findfirst(==(frame.active_state), frame.state_indices)
    isnothing(local_state) && throw(ArgumentError(
        "replay frame active state $(frame.active_state) is absent from its local states"))
    return frame.reduced_potentials[local_state]
end

function replay_parity_tolerances(archived, recomputed;
                                  soft_atol=0.5, soft_rtol=1e-4,
                                  hard_atol=5.0, hard_rtol=1e-3)
    scale = max(abs(archived), abs(recomputed), 1)
    return (
        scale=scale,
        soft=soft_atol + soft_rtol * scale,
        hard=hard_atol + hard_rtol * scale,
    )
end

function serial_sampled_state_reduced_potential(ctx, source, templates, frame_i)
    frame = replay_source_frames(source)[frame_i]
    coords, boundary = replay_source_geometry(ctx, source, frame_i)
    finder, neighbors = streaming_frame_neighbors(
        ctx, frame.active_state, coords, boundary)
    value = injected_template_reduced_potential(
        ctx,
        frame.active_state,
        templates[frame.active_state],
        coords,
        boundary,
        neighbors,
        1,
    )
    finder = nothing
    neighbors = nothing
    return value
end

"""Validate reference-Hamiltonian energies against the stored replay archive."""
function validate_replay_archive_parity(ctx, source, physical_u, templates;
                                        soft_atol_kbt=0.5,
                                        soft_rtol=1e-4,
                                        hard_atol_kbt=5.0,
                                        hard_rtol=1e-3,
                                        direct_atol_kbt=1e-4,
                                        direct_rtol=1e-8)
    frames = replay_source_frames(source)
    max_difference, max_relative_difference = 0.0, 0.0
    worst_frame, verified_frames = 0, 0
    max_direct_difference = 0.0
    for (frame_i, frame) in pairs(frames)
        archived = archived_active_reduced_potential(frame)
        recomputed = physical_u[frame_i, frame.active_state]
        all(isfinite, (archived, recomputed)) || throw(DomainError(
            recomputed,
            "sampled-state replay parity requires finite archived and recomputed values " *
            "at frame $frame_i",
        ))
        difference = abs(recomputed - archived)
        tolerances = replay_parity_tolerances(
            archived,
            recomputed;
            soft_atol=soft_atol_kbt,
            soft_rtol,
            hard_atol=hard_atol_kbt,
            hard_rtol,
        )
        relative_difference = difference / tolerances.scale
        max_relative_difference = max(max_relative_difference, relative_difference)
        if difference > max_difference
            max_difference = difference
            worst_frame = frame_i
        end
        difference <= tolerances.soft && continue

        coords, boundary = replay_source_geometry(ctx, source, frame_i)
        isnothing(templates) && throw(DomainError(
            recomputed,
            "sampled-state replay parity requires serial verification above its " *
            "scale-aware tolerance at frame $frame_i",
        ))
        direct = serial_sampled_state_reduced_potential(
            ctx, source, templates, frame_i)
        direct_difference = abs(recomputed - direct)
        direct_scale = max(abs(recomputed), abs(direct), 1)
        direct_tolerance = direct_atol_kbt + direct_rtol * direct_scale
        max_direct_difference = max(max_direct_difference, direct_difference)
        diagnostic = (
            frame=frame_i,
            state=frame.active_state,
            window=frame.active_window,
            archived=archived,
            recomputed,
            difference_kbt=difference,
            relative_difference,
            soft_tolerance_kbt=tolerances.soft,
            hard_tolerance_kbt=tolerances.hard,
            direct,
            direct_difference_kbt=direct_difference,
            direct_tolerance_kbt=direct_tolerance,
            volume=Float64(ustrip(Molly.volume(boundary))),
            box_sides=Float64.(ustrip.(boundary.side_lengths)),
            minimum_separation=minimum_frame_separation(coords, boundary),
        )
        isfinite(direct) && direct_difference <= direct_tolerance ||
            throw(DomainError(
                recomputed,
                "partitioned sampled-state reduced potential disagrees with serial " *
                "full-system evaluation: $diagnostic",
            ))
        difference <= tolerances.hard || throw(DomainError(
            recomputed,
            "serially verified reduced potential disagrees with replay archive: " *
            "$diagnostic",
        ))
        verified_frames += 1
    end
    worst = iszero(worst_frame) ? nothing : frames[worst_frame]
    if !iszero(verified_frames)
        @logmsg XISTO_VERBOSE_LEVEL "Replay archive drift required serial full-system verification" serially_verified_frames=verified_frames max_difference_kbt=max_difference max_relative_difference max_partitioned_serial_difference_kbt=max_direct_difference
    end
    @logmsg XISTO_VERBOSE_LEVEL "Replay sampled-state potential parity" max_difference_kbt=max_difference max_relative_difference worst_frame worst_state=isnothing(worst) ? nothing : worst.active_state worst_window=isnothing(worst) ? nothing : worst.active_window serially_verified_frames=verified_frames max_partitioned_serial_difference_kbt=max_direct_difference
    return nothing
end

function validate_physical_reduced_potentials(ctx, source, physical_u;
                                              templates=nothing,
                                              check_archive=true,
                                              soft_atol_kbt=0.5,
                                              soft_rtol=1e-4,
                                              hard_atol_kbt=5.0,
                                              hard_rtol=1e-3,
                                              direct_atol_kbt=1e-4,
                                              direct_rtol=1e-8)
    frames = replay_source_frames(source)
    length(frames) == size(physical_u, 1) ||
        throw(DimensionMismatch("replay frames and physical reduced potentials differ"))
    # Molly's MBAR rejects non-finite reduced potentials (reading +Inf as zero support would hide the failure)
    invalid = findfirst(!isfinite, physical_u)
    if !isnothing(invalid)
        frame_i, state_i = Tuple(invalid)
        frame = frames[frame_i]
        coords, boundary = replay_source_geometry(ctx, source, frame_i)
        diagnostic = (
            frame=frame_i,
            target_state=state_i,
            sampled_state=frame.active_state,
            window=frame.active_window,
            volume=Float64(ustrip(Molly.volume(boundary))),
            box_sides=Float64.(ustrip.(boundary.side_lengths)),
            minimum_separation=minimum_frame_separation(coords, boundary),
        )
        throw(DomainError(
            physical_u[invalid],
            "physical reduced potentials must be finite for MBAR: $diagnostic",
        ))
    end

    check_archive && validate_replay_archive_parity(
        ctx,
        source,
        physical_u,
        templates;
        soft_atol_kbt,
        soft_rtol,
        hard_atol_kbt,
        hard_rtol,
        direct_atol_kbt,
        direct_rtol,
    )
    return physical_u
end

"""
Whether Molly's `assemble_mbar_inputs` gives every state of `ctx` its own energy. Its
alchemical partition shares only the interactions that every state has identically, gives
each state only the pairs of changed atoms beyond them, and uses the first state's neighbour
finder: exact when the states share one Hamiltonian and neighbour signature, or when the
context's own partition (the same construction, checked against each state's whole energy)
holds. Otherwise a state with, say, another pairwise interaction would lose it.
"""
molly_mbar_assembly_exact(ctx::MollyGradientContext) =
    shared_neighbor_signature(ctx.thermo_states, eachindex(ctx.thermo_states)) &&
    (n_distinct_hamiltonians(ctx.thermo_states) == 1 || !isnothing(ctx.partition))

function mbar_physical_reduced_potentials(ctx::MollyGradientContext, source, params;
                                          check_archive=true,
                                          worker_contexts=nothing,
                                          parallel=true)
    source = mapped_replay_source(ctx, source, params)
    frames = replay_source_frames(source)
    n_states = length(ctx.thermo_states)
    frame_indices = [
        findall(frame -> frame.active_state == state_i, frames)
        for state_i in 1:n_states
    ]
    ordered_indices = reduce(vcat, frame_indices; init=Int[])
    length(ordered_indices) == length(frames) ||
        throw(ArgumentError("every replay frame must have a valid active thermodynamic state"))

    coords = [[replay_source_geometry(ctx, source, frame_i)[1] for frame_i in indices]
              for indices in frame_indices]
    boundaries = [[replay_source_geometry(ctx, source, frame_i)[2] for frame_i in indices]
                  for indices in frame_indices]
    # Molly's `assemble_mbar_inputs` threads over frames with every thread on the states' own
    #   PME, whose grids are mutable: PME energies go through private worker copies instead.
    #   States it would not give their own energies (`molly_mbar_assembly_exact`) go through
    #   the replay's Hamiltonian groups as well.
    if isnothing(worker_contexts) &&
       (gradient_context_has_pme(ctx) || !molly_mbar_assembly_exact(ctx))
        worker_contexts = replay_gradient_worker_contexts(
            ctx, replay_frame_worker_count(eachindex(frames); parallel))
    end
    templates = injected_system_templates(ctx, params)
    states = [
        thermo_state_with_system(ctx.thermo_states[state_i], templates[state_i])
        for state_i in 1:n_states
    ]
    physical_u = if isnothing(worker_contexts)
        grouped_u = Molly.assemble_mbar_inputs(coords, boundaries, states).u
        values = similar(grouped_u)
        for (grouped_i, frame_i) in pairs(ordered_indices)
            @views values[frame_i, :] .= grouped_u[grouped_i, :]
        end
        values
    else
        values = Matrix{valtype(params)}(undef, length(frames), n_states)
        worker_templates = candidate_replay_worker_templates(
            ctx, worker_contexts, params, templates)
        target_states = collect(1:n_states)
        hamiltonian_groups = mbar_hamiltonian_groups(ctx, target_states)
        shared = shared_neighbor_signature(ctx.thermo_states, target_states)
        run_replay_frame_workers!(
            eachindex(frames);
            parallel,
            max_outer_tasks=length(worker_contexts)
        ) do frame_i, worker_i
            worker_ctx = worker_contexts[worker_i]
            frame_coords, frame_boundary =
                replay_source_geometry(worker_ctx, source, frame_i)
            reduced = candidate_geometry_mbar_reduced_potentials(
                worker_ctx,
                frame_coords,
                frame_boundary,
                target_states,
                params,
                hamiltonian_groups;
                templates=worker_templates[worker_i],
                frame=(source, frame_i),
                shared,
            )
            @views values[frame_i, :] .= reduced
        end
        values
    end
    # A mapped frame's density at the candidate carries the map's Jacobian:
    #   u_k(M(x)) − log|J_M(x)| in every state.
    source isa MappedReplaySource && (physical_u .-= source.log_jacobians)
    return validate_physical_reduced_potentials(
        ctx, source, physical_u; templates, check_archive)
end

function checked_physical_reduced_potentials(ctx, source, physical_u)
    expected = (length(replay_source_frames(source)), length(ctx.thermo_states))
    size(physical_u) == expected || throw(DimensionMismatch(
        "physical reduced potentials have size $(size(physical_u)), expected $expected"))
    all(isfinite, physical_u) ||
        throw(DomainError(physical_u, "precomputed physical reduced potentials must be finite"))
    return physical_u
end

function tss_mbar_replay_weights(ctx::MollyGradientContext, state, source, params;
                                 reference=nothing,
                                 physical_reduced_potentials=nothing,
                                 worker_contexts=nothing,
                                 physical_parallel=true,
                                 log_phases=true)
    physical_u = if isnothing(physical_reduced_potentials)
        logged_replay_phase(:mbar_physical_reduced_potentials, log_phases) do
            mbar_physical_reduced_potentials(
                ctx, source, params; check_archive=isnothing(reference),
                worker_contexts, parallel=physical_parallel)
        end
    else
        checked_physical_reduced_potentials(
            ctx, source, physical_reduced_potentials)
    end
    if isnothing(reference)
        reference = logged_replay_phase(:mbar_reference, log_phases) do
            solve_window_mbar_reference(state, replay_source_frames(source), physical_u)
        end
    end
    length(reference.frame_windows) == length(replay_source_frames(source)) ||
        throw(DimensionMismatch("MBAR reference and replay source have different frame counts"))
    weights = logged_replay_phase(:mbar_target_weights, log_phases) do
        mbar_target_weights(reference, physical_u)
    end
    return weights, reference
end

gradient_context_has_pme(ctx::MollyGradientContext) = thermo_states_have_pme(ctx.thermo_states)

mutable struct ReplayGradientWorkspace
    contexts::Vector
end

function replay_gradient_worker_state(state)
    return thermo_state_with_system(state, replay_general_inters_system(state.system))
end

"""The partition with its own copies of the parts' general interactions (PME grids)."""
replay_partition_worker_copy(::Nothing) = nothing
function replay_partition_worker_copy(partition::ReplayPartition)
    return ReplayPartition(replay_general_inters_system(partition.master),
                           map(replay_general_inters_system, partition.lambda),
                           partition.master_plan, partition.lambda_plans, partition.perturbed,
                           partition.neighbor_system)
end

function replay_gradient_worker_contexts(ctx::MollyGradientContext, n_workers::Integer)
    n_workers > 0 || throw(ArgumentError("replay gradient worker count must be positive"))
    (n_workers == 1 || !gradient_context_has_pme(ctx)) &&
        return fill(ctx, n_workers)
    # The copies plan their FFTs, so they are made here, before any task is spawned
    return [
        MollyGradientContext(
            ctx; thermo_states=replay_gradient_worker_state.(ctx.thermo_states),
            partition=replay_partition_worker_copy(ctx.partition))
        for _ in 1:n_workers
    ]
end

ReplayGradientWorkspace(ctx::MollyGradientContext;
                        n_workers=ReplayTaskSettings().outer_tasks) =
    ReplayGradientWorkspace(replay_gradient_worker_contexts(ctx, n_workers))

function release_replay_gradient_workspace!(workspace::ReplayGradientWorkspace)
    empty!(workspace.contexts)
    return nothing
end

function candidate_replay_worker_templates(ctx, contexts, params, templates)
    return [
        worker_ctx === ctx ? templates : injected_system_templates(worker_ctx, params)
        for worker_ctx in contexts
    ]
end

function reduced_potential_gradient(ctx::MollyGradientContext, state_index::Integer,
                                    coords, boundary;
                                    params=ctx.params,
                                    active_only=true,
                                    n_threads::Integer=1,
                                    neighbors)
    n_threads == 1 || throw(ArgumentError("differentiated energy n_threads must be 1"))
    θ = values(params)
    dθ = zero(θ)
    args = (
        Enzyme.Const(ctx.thermo_states[state_index]),
        Enzyme.Const(ctx.plans[state_index]),
        Enzyme.Const(coords),
        Enzyme.Const(boundary),
        Enzyme.Const(neighbors),
        Enzyme.Const(Int(n_threads)),
    )
    general_inters = ctx.thermo_states[state_index].system.general_inters
    # PME writes its grids in place, and its Enzyme rules need shadows of them. The shadow is
    #   the replay worker's own (`pme_shadow`), so concurrent calls never share one.
    general_arg = any(inter -> inter isa Molly.PME, general_inters) ?
        Enzyme.Duplicated(general_inters, pme_shadow(general_inters)) :
        Enzyme.Const(nothing)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse),
        state_reduced_potential_values,
        Enzyme.Active,
        Enzyme.Duplicated(θ, dθ),
        Enzyme.Const(params.schema),
        args...,
        general_arg,
    )
    return active_only ? dθ[ctx.active_indices] : FFParameterSet(params, dθ)
end

function frame_geometry(frame, ::Type{T}) where {T <: AbstractFloat}
    return cpu_unitless_coords(frame.coordinates, T), cpu_unitless_boundary(frame.boundary, T)
end

context_frame_geometry(ctx::MollyGradientContext, frame) =
    frame_geometry(frame, ctx.gradient_float_type)

function weighted_observable_gradient(values, gradients::AbstractMatrix, weights::AbstractVector)
    avg = weighted_average(values, weights)
    zero_value = zero((first(values) - avg) * one(eltype(gradients)))
    out = [zero(zero_value) for _ in axes(gradients, 2)]
    for param_i in axes(gradients, 2)
        for row_i in axes(gradients, 1)
            out[param_i] = subtract_weighted_deviation(
                out[param_i], weights[row_i], values[row_i], avg, gradients[row_i, param_i])
        end
    end
    return out
end

# out − w (value − avg) g, in place for an array (a vector observable), same arithmetic
subtract_weighted_deviation(out, w, value, avg, g) = out - w * (value - avg) * g
subtract_weighted_deviation(out::Array, w, value, avg, g) =
    (out .-= w .* (value .- avg) .* g; out)

# Molly's dispersion corrections hold arrays (their pairs of atom groups) and have no `==`
#   of their own, so the default (`===` on the fields) tells equal corrections of copied
#   systems apart; they are compared field by field.
same_general_interaction(a, b) = a == b
same_general_interaction(a::DispersionCorrection, b::DispersionCorrection) =
    typeof(a) == typeof(b) &&
    all(name -> getfield(a, name) == getfield(b, name), fieldnames(typeof(a)))

function same_energy_hamiltonian(a, b)
    return a.atoms == b.atoms &&
           a.pairwise_inters == b.pairwise_inters &&
           a.specific_inter_lists == b.specific_inter_lists &&
           length(a.general_inters) == length(b.general_inters) &&
           all(map(same_general_interaction, a.general_inters, b.general_inters)) &&
           a.virtual_sites == b.virtual_sites &&
           a.k == b.k &&
           a.force_units == b.force_units &&
           a.energy_units == b.energy_units &&
           Molly.float_type_high(a) == Molly.float_type_high(b)
end

function mbar_hamiltonian_groups(ctx::MollyGradientContext, target_states)
    groups = Vector{Int}[]
    for local_state in eachindex(target_states)
        sys = ctx.thermo_states[target_states[local_state]].system
        group_i = findfirst(groups) do group
            representative = first(group)
            representative_sys =
                ctx.thermo_states[target_states[representative]].system
            # One energy serves the group: its states must also share their neighbour pairs
            same_energy_hamiltonian(sys, representative_sys) &&
                same_neighbor_signature(sys.neighbor_finder,
                                        representative_sys.neighbor_finder)
        end
        if isnothing(group_i)
            push!(groups, [local_state])
        else
            push!(groups[group_i], local_state)
        end
    end
    return groups
end

"""
Reduced potentials u_k = β_k (E + p_k V) of one geometry in every target state: the energy
E once per group of `hamiltonian_groups` (`mbar_hamiltonian_groups`), with each member's
own β and pressure.
"""
function candidate_geometry_mbar_reduced_potentials(
        ctx::MollyGradientContext, coords, boundary, target_states, params,
        hamiltonian_groups; templates=nothing, frame=nothing,
        shared=shared_neighbor_signature(ctx.thermo_states, target_states))
    values = Vector{valtype(params)}(undef, length(target_states))
    partition = ctx.partition
    if !isnothing(partition)
        master_neighbors, lambda_neighbors =
            partition_frame_neighbors(partition, frame, coords, boundary)
        master_energy = partition_part_energy(partition.master, partition.master_plan, params,
                                              coords, boundary, master_neighbors)
        for group in hamiltonian_groups
            state_i = target_states[first(group)]
            energy = master_energy + partition_part_energy(
                partition.lambda[state_i], partition.lambda_plans[state_i], params, coords,
                boundary, lambda_neighbors)
            for member in group
                values[member] = reduced_potential(
                    ctx.thermo_states[target_states[member]], energy, boundary)
            end
        end
        return values
    end
    finder, neighbors = shared ?
        frame_neighbors(ctx, frame, first(target_states), coords, boundary) :
        (nothing, nothing)
    for group in hamiltonian_groups
        local_state = first(group)
        state_i = target_states[local_state]
        local_finder, local_neighbors = shared ? (finder, neighbors) :
            streaming_frame_neighbors(ctx, state_i, coords, boundary)
        sys = isnothing(templates) ? injected_system(ctx, params, state_i, coords, boundary) :
            rebuild_system_like(templates[state_i]; coords, boundary)
        energy = potential_energy(sys, local_neighbors; n_threads=1)
        for member in group
            values[member] = reduced_potential(
                ctx.thermo_states[target_states[member]], energy, boundary)
        end
        local_finder = nothing
        local_neighbors = nothing
    end
    finder = nothing
    neighbors = nothing
    return values
end

"""
The active columns of `ctx` that hold its coordinate map's parameters, as
`(map parameter index, column)` pairs; empty without a map or with none of them active.
"""
map_gradient_columns(::Nothing) = Tuple{Int,Int}[]
function map_gradient_columns(ctx::MollyGradientContext)
    isnothing(ctx.coordinate_map) && return Tuple{Int,Int}[]
    active = active_parameter_names(ctx)
    return [(j, column) for (j, name) in pairs(coordinate_map_parameters(ctx.coordinate_map))
            for column in findall(==(name), active)]
end

"""
The archived geometry of the frame whose (possibly mapped) geometry is `coords`, `boundary`:
from the archive behind a `MappedReplaySource` (`frame = (source, frame_i)`), otherwise the
geometry itself (the frame is at the map's reference).
"""
function archived_frame_geometry(ctx::MollyGradientContext, frame, coords, boundary)
    isnothing(frame) && return coords, boundary
    source, frame_i = frame
    source isa MappedReplaySource || return coords, boundary
    return replay_source_geometry(ctx, source.source, frame_i)
end

"""
`columns`-shaped row (over the active parameters) of the pullback through the coordinate
map of a cotangent of the mapped coordinates, `coords_bar` (e.g. ∂E/∂x′ = −F).
"""
function map_pullback_row(ctx::MollyGradientContext, columns, archived, params, coords_bar)
    cmap = ctx.coordinate_map
    coords, boundary = archived
    pullback = coordinate_map_pullback(cmap, coords, boundary,
                                       coordinate_map_values(cmap, params), coords_bar)
    row = zeros(valtype(params), length(ctx.active_indices))
    for (j, column) in columns
        row[column] += pullback[j]
    end
    return row
end

"""The row of −∂ log|J| / ∂θ of the coordinate map at a frame (zero by default)."""
function map_log_jacobian_row(ctx::MollyGradientContext, columns, archived, params)
    cmap = ctx.coordinate_map
    coords, boundary = archived
    gradient = coordinate_map_log_jacobian_gradient(
        cmap, coords, boundary, coordinate_map_values(cmap, params))
    row = zeros(valtype(params), length(ctx.active_indices))
    for (j, column) in columns
        row[column] -= gradient[j]
    end
    return row
end

"""∂E/∂x′ (minus the forces) of `sys` with `params` injected through `plan` at a geometry."""
energy_coordinate_gradient(sys, plan, params, coords, boundary, neighbors,
                           general_inters=nothing) = .-forces(
    injected_system(sys, plan, params, coords, boundary, general_inters), neighbors;
    n_threads=1)

"""
Rows of ∂u_k/∂θ (active parameters) of one frame for every target state, into row `row_i`
of `state_gradients`. With coordinate-map parameters active these are total derivatives
through the map: ∂u_k/∂θ at the (mapped) coordinates `coords` plus the map's pullback of
∂u_k/∂x′ = −β_k F_k(x′) (the forces of each Hamiltonian group, or of the partition's master
and λ parts, at `coords`), minus ∂ log|J|/∂θ; `frame` gives the archived geometry.
"""
function geometry_mbar_gradient_rows!(state_gradients, row_i::Integer,
                                      ctx::MollyGradientContext, coords, boundary,
                                      target_states, params, hamiltonian_groups;
                                      shared_neighbors::Bool=true, frame=nothing)
    columns = map_gradient_columns(ctx)
    archived = isempty(columns) ? nothing :
        archived_frame_geometry(ctx, frame, coords, boundary)
    log_jacobian = isempty(columns) ? nothing :
        map_log_jacobian_row(ctx, columns, archived, params)
    partition = ctx.partition
    if !isnothing(partition)
        # ∂u_k/∂θ = β_k (∂E(master)/∂θ + ∂E(lambda[k])/∂θ): the shared part once per frame.
        master_neighbors, lambda_neighbors =
            partition_frame_neighbors(partition, frame, coords, boundary)
        master_gradient = partition_part_gradient(
            ctx, partition.master, partition.master_plan, coords, boundary,
            master_neighbors; params)
        isempty(columns) || (master_gradient = master_gradient .+ map_pullback_row(
            ctx, columns, archived, params, energy_coordinate_gradient(
                partition.master, partition.master_plan, params, coords, boundary,
                master_neighbors)))
        for group in hamiltonian_groups
            state_index = target_states[first(group)]
            gradient = master_gradient .+ partition_part_gradient(
                ctx, partition.lambda[state_index], partition.lambda_plans[state_index],
                coords, boundary, lambda_neighbors; params)
            isempty(columns) || (gradient .+= map_pullback_row(
                ctx, columns, archived, params, energy_coordinate_gradient(
                    partition.lambda[state_index], partition.lambda_plans[state_index],
                    params, coords, boundary, lambda_neighbors)))
            for local_state in group
                beta = ctx.thermo_states[target_states[local_state]].beta
                state_gradients[local_state][row_i, :] .= beta .* gradient
                isnothing(log_jacobian) ||
                    (state_gradients[local_state][row_i, :] .+= log_jacobian)
            end
        end
        return state_gradients
    end
    finder, common_neighbors = shared_neighbors ?
        frame_neighbors(ctx, frame, first(target_states), coords, boundary) :
        (nothing, nothing)
    for group in hamiltonian_groups
        representative = first(group)
        state_index = target_states[representative]
        local_finder, neighbors = shared_neighbors ?
            (finder, common_neighbors) :
            streaming_frame_neighbors(ctx, state_index, coords, boundary)
        grad = reduced_potential_gradient(
            ctx,
            state_index,
            coords,
            boundary;
            params,
            n_threads=1,
            neighbors,
        )
        beta = ctx.thermo_states[state_index].beta
        isempty(columns) || (grad = grad .+ beta .* map_pullback_row(
            ctx, columns, archived, params, energy_coordinate_gradient(
                ctx.thermo_states[state_index].system, ctx.plans[state_index], params,
                coords, boundary, neighbors)))
        for local_state in group
            state_beta = ctx.thermo_states[target_states[local_state]].beta
            state_gradients[local_state][row_i, :] .= (state_beta / beta) .* grad
            isnothing(log_jacobian) ||
                (state_gradients[local_state][row_i, :] .+= log_jacobian)
        end
        local_finder = nothing
        neighbors = nothing
    end
    finder = nothing
    common_neighbors = nothing
    return state_gradients
end

function streaming_local_state_gradient_rows!(state_gradients, rows, ctx::MollyGradientContext,
                                              source, weights::MBARReplayWeights, params;
                                              parallel=true,
                                              shared_neighbors::Bool=true,
                                              worker_contexts,
                                              scratch=nothing)
    hamiltonian_groups = mbar_hamiltonian_groups(ctx, weights.target_states)
    run_replay_frame_workers!(
        rows;
        parallel,
        max_outer_tasks=length(worker_contexts),
        scratch,
    ) do row_i, worker_i
        worker_ctx = worker_contexts[worker_i]
        frame_i = weights.frame_indices[row_i]
        coords, boundary = replay_source_geometry(worker_ctx, source, frame_i)
        geometry_mbar_gradient_rows!(
            state_gradients,
            row_i,
            worker_ctx,
            coords,
            boundary,
            weights.target_states,
            params,
            hamiltonian_groups;
            shared_neighbors,
            frame=(source, frame_i),
        )
    end
    return state_gradients
end

function fill_local_replay_gradient_rows!(state_gradients, ctx, frames, local_weights, params;
                                          gradient_parallel, gradient_batch_size,
                                          shared_neighbors, progress,
                                          worker_contexts=nothing,
                                          replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    n_frames = length(local_weights.frame_indices)
    parallel = gradient_parallel && Threads.nthreads() > 1 && n_frames > 1
    parallel && gradient_batch_size <= 0 &&
        throw(ArgumentError("gradient_batch_size must be positive"))
    max_batch_size = parallel ? min(gradient_batch_size, n_frames) : n_frames
    contexts = isnothing(worker_contexts) ?
        replay_gradient_worker_contexts(
            ctx, replay_frame_worker_count(1:max_batch_size; parallel, tasks=replay_tasks)) :
        worker_contexts
    if parallel
        # One scratch per worker for the whole pass, not per batch
        scratch = [ReplayWorkerScratch() for _ in contexts]
        for batch_start in 1:gradient_batch_size:n_frames
            rows = batch_start:min(batch_start + gradient_batch_size - 1, n_frames)
            streaming_local_state_gradient_rows!(
                state_gradients, rows, ctx, frames, local_weights, params;
                parallel=true, shared_neighbors, worker_contexts=contexts, scratch)
            !isnothing(progress) && next!(progress; step=length(rows))
        end
    else
        streaming_local_state_gradient_rows!(
            state_gradients, eachindex(local_weights.frame_indices), ctx, frames,
            local_weights, params;
            parallel=false, shared_neighbors, worker_contexts=contexts)
        !isnothing(progress) && next!(progress; step=n_frames)
    end
    return nothing
end

function local_replay_gradient_cache(ctx::MollyGradientContext, frames, local_weights;
                                     params=ctx.params,
                                     n_threads::Integer=1,
                                     gradient_parallel::Bool=true,
                                     gradient_batch_size::Integer=4 * Threads.nthreads(),
                                     show_progress::Bool=false,
                                     progress_desc::AbstractString="replay gradients",
                                     worker_contexts=nothing,
                                     replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    n_threads == 1 || throw(ArgumentError("replay gradient inner n_threads must be 1"))
    frames = mapped_replay_source(ctx, frames, params)
    T = valtype(params)
    state_gradients = [
        Matrix{T}(undef, length(local_weights.frame_indices), length(ctx.active_indices))
        for _ in eachindex(local_weights.target_states)
    ]
    shared_neighbors = shared_neighbor_signature(ctx.thermo_states, local_weights.target_states)
    progress = show_progress ?
        Progress(length(local_weights.frame_indices); desc=progress_desc) :
        nothing
    private_workspaces = gradient_parallel && Threads.nthreads() > 1 &&
                         length(local_weights.frame_indices) > 1 &&
                         gradient_context_has_pme(ctx) && isnothing(worker_contexts)
    fill_local_replay_gradient_rows!(
        state_gradients, ctx, frames, local_weights, params;
        gradient_parallel, gradient_batch_size, shared_neighbors, progress,
        worker_contexts, replay_tasks)
    private_workspaces && collect_after_threaded_chunk()
    return LocalReplayGradientCache(
        local_weights.window,
        local_weights.target_states,
        local_weights.frame_indices,
        state_gradients,
    )
end

function local_replay_free_energy_gradients(local_weights, cache::LocalReplayGradientCache)
    n_params = size(first(cache.state_gradients), 2)
    T = eltype(first(cache.state_gradients))
    grads = zeros(T, length(local_weights.target_states), n_params)
    for local_state_i in eachindex(local_weights.target_states)
        weights = @view local_weights.weights[:, local_state_i]
        frame_grads = cache.state_gradients[local_state_i]
        for param_i in 1:n_params
            grads[local_state_i, param_i] = dot(weights, @view frame_grads[:, param_i])
        end
    end
    return grads
end

function local_replay_observable_gradients(local_weights, observable_values,
                                           cache::LocalReplayGradientCache;
                                           direct_gradients=nothing)
    grads = nothing
    local_values = observable_values[local_weights.frame_indices]
    for local_state_i in eachindex(local_weights.target_states)
        grad = weighted_observable_gradient(
            local_values,
            cache.state_gradients[local_state_i],
            (@view local_weights.weights[:, local_state_i]),
        )
        if !isnothing(direct_gradients)
            weights = @view local_weights.weights[:, local_state_i]
            if direct_gradients isa ReducedPotentialDirectGradientScales
                state_i = local_weights.target_states[local_state_i]
                scale = direct_gradients.scales[state_i]
                row_i = findfirst(==(direct_gradients.rows[state_i]),
                                  local_weights.target_states)
                isnothing(row_i) && throw(ArgumentError(
                    "state $(direct_gradients.rows[state_i]) has no replay gradients"))
                for param_i in eachindex(grad)
                    grad[param_i] += scale * dot(
                        weights, @view(cache.state_gradients[row_i][:, param_i]))
                end
            else
                for param_i in eachindex(grad)
                    for (row_i, frame_i) in pairs(local_weights.frame_indices)
                        grad[param_i] = add_weighted(grad[param_i], weights[row_i],
                                                     direct_gradients[frame_i, param_i])
                    end
                end
            end
        end
        if isnothing(grads)
            grads = Matrix{typeof(first(grad))}(
                undef,
                length(local_weights.target_states),
                size(cache.state_gradients[local_state_i], 2),
            )
        end
        grads[local_state_i, :] .= grad
    end
    return grads
end

function weighted_gradient_moments(local_weights, cache::LocalReplayGradientCache,
                                   candidate_weights)
    n_params = size(first(cache.state_gradients), 2)
    T = promote_type(eltype(first(cache.state_gradients)), eltype(candidate_weights))
    mean_score = zeros(T, n_params)
    second_moment = zeros(T, n_params, n_params)
    for local_state_i in eachindex(local_weights.target_states)
        frame_grads = cache.state_gradients[local_state_i]
        for row_i in axes(frame_grads, 1)
            w = T(candidate_weights[row_i, local_state_i])
            grad = @view frame_grads[row_i, :]
            mean_score .+= w .* grad
            second_moment .+= w .* (grad * grad')
        end
    end
    return mean_score, second_moment
end

function covariance_from_moments(mean_score, second_moment)
    fisher = second_moment .- mean_score * mean_score'
    return Symmetric((fisher .+ fisher') ./ 2)
end

function state_gradient_moments(frame_gradients, weights)
    T = promote_type(eltype(frame_gradients), eltype(weights))
    total = sum(T, weights)
    isfinite(total) && total > zero(T) ||
        throw(ArgumentError("state weights must have positive finite total"))
    w = T.(weights) ./ total
    scores = eltype(frame_gradients) === T ? frame_gradients : T.(frame_gradients)
    mean_score = vec(transpose(w) * scores)
    second_moment = zeros(T, length(mean_score), length(mean_score))
    for row_i in axes(scores, 1)
        gradient = @view scores[row_i, :]
        second_moment .+= T(w[row_i]) .* (gradient * gradient')
    end
    fisher = Matrix(covariance_from_moments(mean_score, second_moment))
    return (; mean_score, second_moment, fisher, ess=T(kish_ess(w)))
end

function tss_fisher_estimate(state_moments, frozen_bias_fisher, diagnostics)
    T = eltype(frozen_bias_fisher)
    conditional = zeros(T, size(frozen_bias_fisher))
    for moment in state_moments
        conditional .+= moment.weight .* moment.fisher
    end
    conditional = Matrix(Symmetric((conditional .+ conditional') ./ 2))
    joint = Matrix(Symmetric((frozen_bias_fisher .+ frozen_bias_fisher') ./ 2))
    between = Matrix(Symmetric(((joint .- conditional) .+
                                (joint .- conditional)') ./ 2))
    I = typeof(first(state_moments).state)
    return TSSFisherEstimate{T,I}(
        conditional, state_moments, joint, between, diagnostics)
end

function tss_candidate_fisher(state, summary)
    caches = summary.gradients.gradient_caches
    isnothing(caches) &&
        error("replay gradient caches have been released; recompute gradients before estimating Fisher")
    weights = summary.weights::MBARReplayWeights
    cache = only(caches)
    T = promote_type(eltype(weights.weights), eltype(first(cache.state_gradients)))
    gamma = typed_reported_tss_free_energy_components(
        state,
        [copy(estimator.f) for estimator in state.estimators],
    ).reported_gamma
    selected_gamma = T[gamma[state_i] for state_i in weights.target_states]
    selected_gamma ./= sum(selected_gamma)
    state_moments = TSSStateFisherMoment{T,eltype(weights.target_states)}[]
    for state_i in eachindex(weights.target_states)
        moments = state_gradient_moments(
            cache.state_gradients[state_i], @view(weights.weights[:, state_i]))
        push!(state_moments, TSSStateFisherMoment(
            weights.target_states[state_i], selected_gamma[state_i],
            moments.mean_score, moments.second_moment, moments.fisher, moments.ess))
    end
    candidate_weights = weights.weights .* reshape(selected_gamma, 1, :)
    mean_score, second_moment = weighted_gradient_moments(
        weights,
        cache,
        candidate_weights,
    )
    frozen_bias_fisher = Matrix(covariance_from_moments(mean_score, second_moment))
    conditional_fisher = zeros(T, size(frozen_bias_fisher))
    for moment in state_moments
        conditional_fisher .+= moment.weight .* moment.fisher
    end
    fisher_eigenvalues = eigvals(Symmetric(conditional_fisher))
    frame_weights = vec(sum(candidate_weights; dims=2))
    ess = kish_ess(frame_weights)
    ratios = weights.ess ./ length(weights.frame_indices)
    diagnostics = TSSFisherDiagnostics(
        ess,
        ess / length(frame_weights),
        ratios,
        minimum(fisher_eigenvalues),
        maximum(fisher_eigenvalues),
    )
    return tss_fisher_estimate(state_moments, frozen_bias_fisher, diagnostics)
end

function tss_replay_gradients(state, frames, weights::MBARReplayWeights;
                              observables=(;),
                              direct_observable_gradients=(;),
                              ff=nothing,
                              active_indices=nothing,
                              gradient_float_type=Float64,
                              reference_state=1,
                              visited_only=false,
                              params=nothing,
                              n_threads::Integer=1,
                              gradient_parallel::Bool=true,
                              gradient_batch_size::Integer=4 * Threads.nthreads(),
                              show_progress::Bool=false,
                              context=nothing,
                              worker_contexts=nothing,
                              replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    ctx = isnothing(context) ? selected_tss_gradient_context(
        state; ff, active_indices, gradient_float_type) : context
    params = isnothing(params) ? ctx.params : params
    cache = local_replay_gradient_cache(
        ctx,
        frames,
        weights;
        params,
        n_threads,
        gradient_parallel,
        gradient_batch_size,
        show_progress,
        progress_desc="MBAR replay gradients",
        worker_contexts,
        replay_tasks,
    )
    cache.target_states == weights.target_states || throw(ArgumentError(
        "MBAR weights and gradient cache target states differ"))
    length(cache.frame_indices) == length(weights.frame_indices) ||
        throw(DimensionMismatch("MBAR weights and gradient cache frames differ"))
    raw_free_energy_gradients = local_replay_free_energy_gradients(weights, cache)
    ref_i = findfirst(==(reference_state), weights.target_states)
    isnothing(ref_i) &&
        throw(ArgumentError("reference state $(reference_state) is not an MBAR target"))
    free_energy_gradients = raw_free_energy_gradients .-
        @view raw_free_energy_gradients[ref_i:ref_i, :]
    free_energies = TSSReplayFreeEnergyGradients(
        weights.target_states,
        [raw_free_energy_gradients],
        free_energy_gradients,
        ctx.active_indices,
        active_parameter_names(ctx),
        reference_state,
    )
    # One task per observable: each reads the shared cache and weights and writes only its
    #   own result
    tasks = map(keys(observables)) do name
        Threads.@spawn local_replay_observable_gradients(
            weights,
            getproperty(observables, name),
            cache,
            direct_gradients=get(direct_observable_gradients, name, nothing),
        )
    end
    observable_gradients = NamedTuple{keys(observables)}(map(keys(observables), tasks) do name, task
        # The error of a failed task as it was thrown, not wrapped in TaskFailedException
        gradients = try
            fetch(task)
        catch err
            err isa TaskFailedException ? throw(err.task.exception) : rethrow()
        end
        TSSReplayObservableGradients(
            name,
            weights.target_states,
            [gradients],
            gradients,
            ctx.active_indices,
            active_parameter_names(ctx),
        )
    end)
    return TSSReplayGradients(free_energies, observable_gradients, [cache])
end
