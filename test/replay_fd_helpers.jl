# Replay of hand-made frames for checking target gradients against finite differences of the
#   reweighted value (secant_compressibility_checks.jl, tip3pfb_targets_checks.jl), on the
#   tiny waters of refine_problem.jl.
using Xisto: ReplayFrame, TSSEnsembleRun, leg_logger_names, leg_observables,
    mbar_physical_reduced_potentials, parameter_training_context, replay_reference,
    request_values, required_replay_target_states, summarize_candidate_tss_replay_frames,
    summarize_tss_replay_frames, template_states, tss_replay_cache

"""
The replay reference and gradient context of every leg of `problem`, as the epoch driver
builds them after sampling, without injection or equilibration.
"""
function replay_references(problem)
    states, contexts = Pair{Symbol,Any}[], Pair{Symbol,Any}[]
    for leg in keys(problem.ensembles)
        ens = getproperty(problem.ensembles, leg)
        state = TSSState(template_states(ens); graph=ens.graph, ens.tss_kwargs...)
        reference = replay_reference(TSSEnsembleRun(ens, leg, state, (;), nothing, nothing,
                                                    0, 1, false))
        context = first(parameter_training_context(reference, problem.parameters;
                                                   gradient_float_type=Float64))
        push!(states, leg => reference)
        push!(contexts, leg => context)
    end
    return (; states...), (; contexts...)
end

"""
`n_copies` frames per TSS window of `state`, each at its window's first state: the template
configuration with jittered atoms, scaled with its box by a random factor around 1, so that
the volume (and the density) varies from frame to frame together with the energies.
"""
function scaled_frames(state, n_copies, rng)
    return [begin
        active = first(estimator.state_indices)
        system = state.state_space.thermo_states[active].system
        scale = FT(1 + 0.02 * randn(rng))
        coords = [scale * c + typeof(c)(1e-3 .* randn(rng, 3) .* oneunit(eltype(c)))
                  for c in system.coords]
        n = length(estimator.state_indices)
        ReplayFrame(window + length(state.estimators) * (k - 1), 1, coords,
                    CubicBoundary(scale * system.boundary.side_lengths[1]), active, window,
                    copy(estimator.state_indices), zeros(n), 0.0, fill(1 / n, n))
    end for k in 1:n_copies for (window, estimator) in pairs(state.estimators)]
end

"""
The replay of `frames` (a frame vector per leg of `problem`, made from `references`, its
[`replay_references`](@ref)) at the problem's parameters and at others:
`(; states, contexts, base, reweighted, shifted)`. `base` are the legs' replay summaries at
θ (with gradients), `reweighted(params)` their summaries at the parameters `params` (a
vector per leg), and `shifted(name, delta)` those parameters with `name` moved by `delta`
in every leg. Every logged observable of the targets must be a density (`DensityLogger`):
its values are the template's density over each frame's volume ratio. With
`recompute_observables`, the parameter-dependent observables (e.g. a `ReducedPotential`)
are evaluated on the frames at each parameter set, as the chain does.
"""
function density_replay_fixture(problem, frames; references=replay_references(problem),
                                recompute_observables=false)
    set = problem.target_set
    states, contexts = references
    legs = keys(problem.ensembles)
    caches = NamedTuple{legs}(map(leg -> tss_replay_cache(getproperty(states, leg),
                                                          getproperty(frames, leg), Float64),
                                  legs))
    physical_u(leg, params) = mbar_physical_reduced_potentials(
        getproperty(contexts, leg), getproperty(caches, leg), params; check_archive=false)
    template(leg) = first(template_states(getproperty(problem.ensembles, leg))).system
    logged(leg) = let names = leg_logger_names(set, leg), ρ = Molly.density(template(leg)),
                      V0 = volume(template(leg).boundary)
        NamedTuple{names}(map(_ -> [ρ * (V0 / volume(f.boundary))
                                    for f in getproperty(frames, leg)], names))
    end
    observable_values = NamedTuple{legs}(map(leg -> request_values(set, leg, logged(leg)), legs))
    base = NamedTuple{legs}(map(legs) do leg
        state, context = getproperty(states, leg), getproperty(contexts, leg)
        observables = leg_observables(set, leg)
        summarize_tss_replay_frames(
            state, getproperty(caches, leg);
            observable_values=getproperty(observable_values, leg),
            observable_sources=observables.sources,
            gradient_observable_names=observables.gradient_names,
            required_target_states=required_replay_target_states(set, state, leg),
            active_indices=context.active_indices, params=context.params, context,
            physical_reduced_potentials=physical_u(leg, context.params),
            recompute_observables, log_replay_phases=false)
    end)
    reweighted(parameters) = NamedTuple{legs}(map(legs) do leg
        summary = getproperty(base, leg)
        summarize_candidate_tss_replay_frames(
            getproperty(states, leg), getproperty(caches, leg), getproperty(contexts, leg),
            getproperty(parameters, leg);
            observable_values=getproperty(observable_values, leg),
            observable_sources=leg_observables(set, leg).sources,
            mbar_reference=summary.mbar_reference,
            required_target_states=summary.required_target_states,
            candidate_parallel=false, candidate_batch_size=1,
            physical_reduced_potentials=physical_u(leg, getproperty(parameters, leg)),
            recompute_observables)
    end)
    shifted(name, delta) = NamedTuple{legs}(map(legs) do leg
        params = copy(getproperty(contexts, leg).params)
        params[name] += delta
        params
    end)
    return (; states, contexts, base, reweighted, shifted)
end
