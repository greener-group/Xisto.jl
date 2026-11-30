using Enzyme
using Molly

# Observables on archived frames. For an average
#   in state s at θ,
#       ∂θ⟨A⟩_s = ⟨∂θ A⟩_s − Cov_s(A, ∂θ u_s);
#   `local_replay_observable_gradients` forms it from the per-frame values below, the replay
#   gradient cache (∂θ u_s) and the direct term ⟨∂θ A⟩_s from `observable_direct_gradients`.

"""
The state whose system evaluates the observable `obs` averaged in state `s`:
`ReducedPotential`'s fixed `state` if it has one, otherwise the first state whose system
is the same as `s`'s (same energy function and neighbour finder type and cutoff), so that
states of a temperature or pressure ladder share one evaluation; the values are those of
`s`'s own system.
"""
function evaluation_state(obs, ctx::MollyGradientContext, s::Integer)
    sys = ctx.thermo_states[s].system
    return findfirst(k -> same_observable_system(ctx.thermo_states[k].system, sys), 1:s)
end
evaluation_state(rp::ReducedPotential, ctx::MollyGradientContext, s::Integer) =
    isnothing(rp.state) ? Int(s) : state_index(ctx.thermo_states, rp.state)

finder_cutoff(finder) = hasproperty(finder, :dist_cutoff) ? finder.dist_cutoff : nothing
same_observable_system(a, b) = a === b || (same_energy_hamiltonian(a, b) &&
    typeof(a.neighbor_finder) == typeof(b.neighbor_finder) &&
    isequal(finder_cutoff(a.neighbor_finder), finder_cutoff(b.neighbor_finder)))

"""
The injected system of `template`'s state with the geometry of frame `frame_i` of `source`,
and its neighbours from that state's finder (`nothing` unless `neighbors`).
"""
function frame_system(ctx::MollyGradientContext, template, state::Integer, source, frame_i;
                      neighbors::Bool=true)
    coords, boundary = replay_source_geometry(ctx, source, frame_i)
    frame_neighbors = neighbors ?
        replay_frame_neighbors(ctx, source, state, frame_i, coords, boundary) : nothing
    return rebuild_system_like(template; coords, boundary), frame_neighbors
end

"""
The contexts the frame workers of `map_frames` evaluate on: `ctx` alone unless it has PME,
whose grids are mutable, in which case each worker needs its own copy (`worker_contexts`,
as the replay's other frame passes use; without them the frames run serially on `ctx`).
"""
frame_worker_contexts(ctx::MollyGradientContext, worker_contexts) =
    gradient_context_has_pme(ctx) && !isnothing(worker_contexts) ?
        collect(worker_contexts) : [ctx]

"""
`f(frame_i, worker_i)` for every frame index, on the contexts of
`frame_worker_contexts(ctx, worker_contexts)` (worker `worker_i` uses its own): the first
frame serially (it fixes the element type), the rest on threads.
"""
function map_frames(f, ctx::MollyGradientContext, n_frames::Integer; worker_contexts=nothing)
    n_frames == 0 && return Any[]
    contexts = frame_worker_contexts(ctx, worker_contexts)
    first_value = f(1, 1)
    values = Vector{typeof(first_value)}(undef, n_frames)
    values[1] = first_value
    if gradient_context_has_pme(ctx)
        run_replay_frame_workers!(2:n_frames; max_outer_tasks=length(contexts)) do frame_i, worker_i
            values[frame_i] = f(frame_i, worker_i)
        end
    else
        # On the frame workers (not `Threads.@threads`) for their reused neighbour finders
        run_replay_frame_workers!(2:n_frames) do frame_i, _
            values[frame_i] = f(frame_i, 1)
        end
    end
    return values
end

"""
    observable_frame_values(ctx, source, params, obs, state; logged=nothing)

The value of the observable `obs` (a function, a Molly logger or a `ReducedPotential`) on
every frame of `source`, for the average in state `state`:
- **Parameter-dependent observables** are evaluated on the unitless Float64 copy of the
  state's system with `params` injected (its plan) and each frame's coordinates and
  boundary, with neighbours from the copy's finder and Molly's default buffers.
- **`ReducedPotential`** values are `u_k/(β_k·per)` in its evaluation state `k`.
- **Parameter-independent observables** (`depends_on_parameters(f) == false`) are not
  re-evaluated: the result is `logged`, the frame-paired logged values, unchanged (units
  included). Those that read coordinates (`depends_on_coordinates`) are re-evaluated as
  above, with the unit of `logged` put back on their plain values, on frames the context's
  coordinate map moves to the geometry of `params` (`mapped_replay_source`) and whenever
  coordinate-map parameters are trained, so that the archive's own geometry is evaluated
  on the same copies as the candidates'.
"""
function observable_frame_values(ctx::MollyGradientContext, source, params, obs,
                                 state::Integer; logged=nothing, worker_contexts=nothing)
    source = mapped_replay_source(ctx, source, params)
    obs isa ReducedPotential && return reduced_potential_frame_values(
        ctx, source, params, obs, evaluation_state(obs, ctx, state); worker_contexts)
    f = observable_function(obs)
    frames = replay_source_frames(source)
    if !depends_on_parameters(f) && !reevaluated_on_coordinates(ctx, f, source)
        isnothing(logged) && throw(ArgumentError(
            "observable $(f) does not depend on parameters: its frame-paired logged " *
            "values are required"))
        length(logged) == length(frames) || throw(DimensionMismatch(
            "$(length(logged)) logged values for $(length(frames)) frames"))
        return logged
    end
    contexts = frame_worker_contexts(ctx, worker_contexts)
    templates = [injected_system_template(c, params, state) for c in contexts]
    with_neighbors = uses_neighbors(f)
    values = map_frames(ctx, length(frames); worker_contexts) do frame_i, worker_i
        sys, neighbors = frame_system(contexts[worker_i], templates[worker_i], state, source,
                                      frame_i; neighbors=with_neighbors)
        f(sys, neighbors, frames[frame_i].step, default_buffers(sys); n_threads=1)
    end
    return depends_on_parameters(f) ? values : with_logged_unit(values, logged)
end

"""
Whether the parameter-independent observable `f` is re-evaluated on `source` rather than
taken from its logged values: if it reads coordinates and the frames are mapped, or the
context trains coordinate-map parameters (then also at the archive's own geometry, so that
its values at θ0 and at the candidates come from the same unitless copies).
"""
reevaluated_on_coordinates(ctx, f, source) = depends_on_coordinates(f) &&
    (source isa MappedReplaySource || !isempty(map_gradient_columns(ctx)))

"""Re-evaluated plain `values` in the unit of the `logged` values (none if they have none)."""
function with_logged_unit(values, logged)
    (isnothing(logged) || isempty(logged)) && return values
    u = value_unit(first(logged))
    u == NoUnits && return values
    return [x isa AbstractArray ? x .* u : x * u for x in values]
end

function reduced_potential_frame_values(ctx::MollyGradientContext, source, params,
                                        rp::ReducedPotential, k::Integer;
                                        worker_contexts=nothing)
    source = mapped_replay_source(ctx, source, params)
    contexts = frame_worker_contexts(ctx, worker_contexts)
    templates = [injected_system_template(c, params, k) for c in contexts]
    beta = ctx.thermo_states[k].beta
    return map_frames(ctx, length(replay_source_frames(source)); worker_contexts) do frame_i, worker_i
        worker_ctx = contexts[worker_i]
        coords, boundary = replay_source_geometry(worker_ctx, source, frame_i)
        neighbors = replay_frame_neighbors(worker_ctx, source, k, frame_i, coords, boundary)
        reduced = injected_template_reduced_potential(
            worker_ctx, k, templates[worker_i], coords, boundary, neighbors, 1)
        return Float64(reduced / (beta * rp.per))
    end
end

"""
`ReducedPotential` values `u_k/(β_k·per)` from `physical_u`, the physical reduced potentials
of the frames of `source` at the same parameters (`mbar_physical_reduced_potentials`), with
the coordinate map's log-Jacobian, which those subtract, added back.
"""
function served_reduced_potential_values(ctx::MollyGradientContext, source,
                                         rp::ReducedPotential, k::Integer, physical_u)
    beta = ctx.thermo_states[k].beta
    u = source isa MappedReplaySource ? @view(physical_u[:, k]) .+ source.log_jacobians :
        @view(physical_u[:, k])
    return [Float64(u_frame / (beta * rp.per)) for u_frame in u]
end

"""
    observable_frame_values(ctx, source, params, requests; logged=Dict(),
                            physical_reduced_potentials=nothing)

Per-frame values for each `(obs, state)` of `requests`, in order. Requests that need the
same evaluation share one, evaluated in that state: two observables are the same when their
`observable_function`s are `isequal`, and they are evaluated in the same state
(`evaluation_state`; every state for a parameter-independent observable). `logged` maps an
observable function to its frame-paired logged values. `ReducedPotential` requests are
taken from `physical_reduced_potentials` (of the frames of `source` at `params`) if given,
without evaluating the frames again.
"""
function observable_frame_values(ctx::MollyGradientContext, source, params,
                                 requests::AbstractVector; logged=Dict(),
                                 worker_contexts=nothing, physical_reduced_potentials=nothing)
    source = mapped_replay_source(ctx, source, params)
    isnothing(physical_reduced_potentials) ||
        checked_physical_reduced_potentials(ctx, source, physical_reduced_potentials)
    seen, results = Any[], Any[]
    return map(requests) do (obs, state)
        f = observable_function(obs)
        evaluated = depends_on_parameters(f) ? evaluation_state(obs, ctx, state) : 0
        key = (f, evaluated)
        i = findfirst(k -> isequal(k, key), seen)
        if isnothing(i)
            push!(seen, key)
            push!(results, obs isa ReducedPotential && !isnothing(physical_reduced_potentials) ?
                served_reduced_potential_values(ctx, source, obs, evaluated,
                                                physical_reduced_potentials) :
                observable_frame_values(
                    ctx, source, params, obs, evaluated == 0 ? state : evaluated;
                    logged=get(logged, f, nothing), worker_contexts))
            i = length(results)
        end
        results[i]
    end
end

"""
    observable_direct_gradients(ctx, source, params, obs, state)

The direct term of the observable `obs` averaged in state `state`, in the form that
`local_replay_observable_gradients` takes:
- `nothing` for a parameter-independent observable (no direct term), unless coordinate-map
  parameters are active and it reads coordinates (below);
- for `ReducedPotential`, a `ReducedPotentialDirectGradientScales` over the replay
  gradient cache (no extra evaluation; with coordinate-map parameters active the cache rows
  are total derivatives through the map);
- otherwise a frames × active-parameters matrix of per-frame derivatives (numbers, or
  vectors for a vector observable): ∂A/∂θ at the frame's coordinates, from the user's
  `observable_gradient` method if `obs` has one and from Enzyme through the observable if
  not, plus, with coordinate-map parameters active and `depends_on_coordinates(f)`, the
  map's pullback of ∂A/∂x′ (`observable_coordinate_gradient`, or Enzyme with respect to the
  coordinates if `obs` has no method).
"""
function observable_direct_gradients(ctx::MollyGradientContext, source, params, obs,
                                     state::Integer; worker_contexts=nothing)
    obs isa ReducedPotential && return reduced_potential_direct_term(ctx, obs)
    f = observable_function(obs)
    columns = map_gradient_columns(ctx)
    coordinate_term = !isempty(columns) && depends_on_coordinates(f)
    depends_on_parameters(f) || coordinate_term || return nothing
    source = mapped_replay_source(ctx, source, params)
    contexts = frame_worker_contexts(ctx, worker_contexts)
    templates = [injected_system_template(c, params, state) for c in contexts]
    frames = replay_source_frames(source)
    names = active_parameter_names(ctx)
    with_neighbors = uses_neighbors(f)
    gradients = map_frames(ctx, length(frames); worker_contexts) do frame_i, worker_i
        worker_ctx = contexts[worker_i]
        sys, neighbors = frame_system(worker_ctx, templates[worker_i], state, source, frame_i;
                                      neighbors=with_neighbors)
        step_n = frames[frame_i].step
        gradient = if depends_on_parameters(f)
            observable_gradient(f, sys, neighbors, names)
        else
            zero_value = zero(f(sys, neighbors, step_n, default_buffers(sys); n_threads=1))
            [copy(zero_value) for _ in names]
        end
        if isnothing(gradient)
            gradient = enzyme_observable_gradient(
                worker_ctx, params, state, f, sys, neighbors, step_n)
        end
        length(gradient) == length(names) || throw(DimensionMismatch(
            "the direct gradient of $(f) has $(length(gradient)) entries for " *
            "$(length(names)) active parameters"))
        coordinate_term || return gradient
        archived = archived_frame_geometry(worker_ctx, (source, frame_i), sys.coords,
                                           sys.boundary)
        coordinate_gradient = observable_coordinate_gradient(f, sys, neighbors)
        isnothing(coordinate_gradient) && (coordinate_gradient =
            enzyme_observable_coordinate_gradient(f, sys, neighbors, step_n))
        add_map_term(gradient, [map_pullback_row(worker_ctx, columns, archived, params, g)
                                for g in component_coordinate_gradients(coordinate_gradient)])
    end
    isempty(gradients) && return nothing
    direct = Matrix{eltype(first(gradients))}(undef, length(frames), length(names))
    for frame_i in eachindex(frames), param_i in eachindex(names)
        direct[frame_i, param_i] = gradients[frame_i][param_i]
    end
    return direct
end

# ∂A/∂x′ of a scalar observable is one per-atom vector of 3-vectors, of a vector observable
#   one such vector per component.
component_coordinate_gradients(g::AbstractVector{<:AbstractVector{<:Number}}) = (g,)
component_coordinate_gradients(g::AbstractVector{<:AbstractVector{<:AbstractVector}}) = g

"""`gradient` (one entry per active parameter) plus the map rows, one per component."""
function add_map_term(gradient, rows)
    return map(eachindex(gradient)) do param_i
        entry = gradient[param_i]
        entry isa Number ? entry + only(rows)[param_i] :
            [entry[k] + rows[k][param_i] for k in eachindex(entry)]
    end
end

# The function Enzyme differentiates for ∂A/∂x′: one component of the observable on the
#   frame's system with the given coordinates.
function observable_component_of_coordinates(coords, f, component::Integer, sys, neighbors,
                                             step_n::Integer)
    frame_sys = rebuild_system_like(sys; coords)
    value = f(frame_sys, neighbors, step_n, default_buffers(frame_sys); n_threads=1)
    return Float64(component == 0 ? value : value[component])
end

"""
Enzyme derivative of the observable `f` with respect to the coordinates of `sys` (one
reverse pass per component), for observables without an `observable_coordinate_gradient`
method; an `ArgumentError` if Enzyme cannot differentiate it.
"""
function enzyme_observable_coordinate_gradient(f, sys, neighbors, step_n::Integer)
    value = f(sys, neighbors, step_n, default_buffers(sys); n_threads=1)
    components = value isa Number ? (0,) : eachindex(value)
    by_component = map(components) do component
        dcoords = zero(sys.coords)
        try
            Enzyme.autodiff(
                Enzyme.set_runtime_activity(Enzyme.Reverse),
                observable_component_of_coordinates,
                Enzyme.Active,
                Enzyme.Duplicated(copy(sys.coords), dcoords),
                Enzyme.Const(f),
                Enzyme.Const(component),
                Enzyme.Const(sys),
                Enzyme.Const(neighbors),
                Enzyme.Const(Int(step_n)),
            )
        catch err
            # Only Enzyme's own failures (not an interrupt or an error of `f` itself)
            parentmodule(typeof(err)) in (Enzyme, Enzyme.Compiler) || rethrow()
            throw(ArgumentError(
                "observable $(f) reads coordinates, and the replay gradients of " *
                "coordinate-map (constraint-geometry) parameters need its derivative with " *
                "respect to them, which Enzyme could not compute " *
                "($(first(sprint(showerror, err), 300))); define " *
                "Xisto.observable_coordinate_gradient for it"))
        end
        dcoords
    end
    return value isa Number ? only(by_component) : collect(by_component)
end

"""
Direct term of a `ReducedPotential` averaged in each state `s`: the gradient of
`u_k/(β_k·per)`. Where `k` and `s` have the same energy function and pressure the two
reduced potentials divided by β are equal, so state `s`'s own gradient row is used (scaled by
`1/(β_s·per)`); otherwise state `k`'s.
"""
function reduced_potential_direct_term(ctx::MollyGradientContext, rp::ReducedPotential)
    states = ctx.thermo_states
    k = isnothing(rp.state) ? nothing : state_index(states, rp.state)
    rows = map(eachindex(states)) do s
        isnothing(k) || (same_energy_hamiltonian(states[s].system, states[k].system) &&
                         states[s].p == states[k].p) ? s : k
    end
    scales = [inv(states[row].beta * rp.per) for row in rows]
    return ReducedPotentialDirectGradientScales(scales, rows)
end

# The function Enzyme differentiates: one component of the observable (component 0 for a
#   scalar observable) on the system with the parameter values θ injected.
function observable_component(θ, schema::ParameterSchema, f, component::Integer, sys_ref,
                              plan, coords, boundary, neighbors, step_n::Integer,
                              general_inters)
    sys = injected_system(sys_ref, plan, FFParameterSet(schema, θ), coords, boundary,
                          general_inters)
    value = f(sys, neighbors, step_n, default_buffers(sys); n_threads=1)
    return Float64(component == 0 ? value : value[component])
end

"""
Enzyme derivative of the observable `f` on one frame (`sys`, the injected system with the
frame's geometry) with respect to the active parameters: one reverse pass per component.
"""
function enzyme_observable_gradient(ctx::MollyGradientContext, params, state::Integer, f,
                                    sys, neighbors, step_n::Integer)
    value = f(sys, neighbors, step_n, default_buffers(sys); n_threads=1)
    components = value isa Number ? (0,) : eachindex(value)
    ts = ctx.thermo_states[state]
    general_inters = ts.system.general_inters
    θ = values(params)
    by_component = map(components) do component
        dθ = zero(θ)
        # As `reduced_potential_gradient`: PME needs shadows of the grids it writes.
        general_arg = any(inter -> inter isa Molly.PME, general_inters) ?
            Enzyme.Duplicated(general_inters, pme_shadow(general_inters)) :
            Enzyme.Const(nothing)
        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            observable_component,
            Enzyme.Active,
            Enzyme.Duplicated(θ, dθ),
            Enzyme.Const(params.schema),
            Enzyme.Const(f),
            Enzyme.Const(component),
            Enzyme.Const(ts.system),
            Enzyme.Const(ctx.plans[state]),
            Enzyme.Const(sys.coords),
            Enzyme.Const(sys.boundary),
            Enzyme.Const(neighbors),
            Enzyme.Const(Int(step_n)),
            general_arg,
        )
        dθ[ctx.active_indices]
    end
    value isa Number && return only(by_component)
    return [[g[param_i] for g in by_component] for param_i in eachindex(ctx.active_indices)]
end
