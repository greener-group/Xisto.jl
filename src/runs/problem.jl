export RefinementProblem

"""
    RefinementProblem(; ensembles::NamedTuple, targets, parameters::FitParameters,
                      loss::AbstractLoss=MSELoss(), family_weights=(;),
                      split::SplitValidation=SplitValidation(targets), monitored=[])

What to refine: named ensembles (their names are the `leg`s of every history file and
checkpoint), the targets and their split checks, the trained parameters and the loss.
`family_weights` is a `NamedTuple` or a dictionary by family; a family not listed has
weight 1.

`monitored` targets are evaluated on every valid checkpoint evaluation and recorded
(`target_values.csv` and `fresh_family_losses.csv`, with `monitored=true`), but never
fitted: they enter no loss, gradient, replay chain, split check, identifiability report or
validity gate. Their observables are logged and replayed with the fitted ones (without
gradients). An ensemble that only monitored targets read is sampled and replayed for them
alone, without gradients; its evaluation diagnostics are recorded but gate nothing, and it
never stops or extends the epoch: if it exhausts its adaptive readiness attempts, or its
production misses a TSS window, it sits out the rest of the epoch and its monitored
targets are not recorded for that epoch (`epoch_events.csv`: `monitored_leg_skipped`). The
exception is a replay reference that does not reproduce the sampled window mixtures
(`replay_reference_consistency`): that is a code bug, and it aborts the epoch whatever the
leg's role. A family is either fitted or monitored.

Construction checks, all `ArgumentError`s: every target's ensemble is in `ensembles`,
target labels are unique (with the target and split-check checks of the observables and
units), the parameter selection resolves on the union of the ensembles' parameters
without prefix collisions, and the charge model reproduces the current charges. A
dispersion correction does not restrict the selection: Molly's injection recomputes its
factors from the injected σ, ϵ (and the double exponential's α and β), with their gradients.

Construction also reports which selected parameters exist in which ensemble and warns about
any target whose ensembles contain none of them (report only; `identifiability`).
"""
struct RefinementProblem{E<:NamedTuple,P<:FitParameters,L<:AbstractLoss,S<:SplitValidation,
                         T<:TargetSet}
    ensembles::E
    targets::Vector{AbstractTarget}
    parameters::P
    loss::L
    family_weights::Dict{Symbol,Float64}
    split::S
    monitored::Vector{AbstractTarget}
    target_set::T
    # The union container of the templates (Float64, container order), the trained names
    #   (all ensembles and per ensemble) and the latent names of the first epoch's map.
    container::FFParameterSet{Float64}
    active_names::Vector{String}
    ensemble_active_names::Dict{Symbol,Vector{String}}
    latent_names::Vector{String}
    identifiability::NamedTuple
end

function RefinementProblem(; ensembles::NamedTuple, targets::AbstractVector,
                           parameters::FitParameters, loss::AbstractLoss=MSELoss(),
                           family_weights=(;), split=nothing, monitored=AbstractTarget[])
    isempty(ensembles) && throw(ArgumentError("a RefinementProblem needs an ensemble"))
    configured = AbstractTarget[targets...]
    monitored = AbstractTarget[monitored...]
    split = something(split, SplitValidation(configured))
    split isa SplitValidation || throw(ArgumentError("split must be a SplitValidation"))
    target_set = TargetSet(configured; ensembles, family_weights, loss, split, monitored)
    contexts = NamedTuple{keys(ensembles)}(map(values(ensembles)) do ens
        foreach(ts -> check_parameter_key_collisions(ts.system), template_states(ens))
        ctx = molly_gradient_context(template_states(ens); gradient_float_type=Float64)
        with_active_indices(ctx, leg_parameter_selection(parameters, ctx).active_indices)
    end)
    # Every selection check, and the charge model's reproduction of the current charges.
    param_map = replay_context_maps(contexts, parameters, nothing)
    ensemble_active_names = Dict{Symbol,Vector{String}}(
        leg => active_parameter_names(getproperty(contexts, leg)) for leg in keys(contexts))
    check_coordinate_observables(configured, monitored, ensembles, contexts,
                                 param_map.active_names)
    container = union_container(contexts)
    identifiability = structural_identifiability(
        target_set, param_map.active_names, ensemble_active_names)
    report_structural_identifiability(identifiability)
    return RefinementProblem(
        ensembles, configured, parameters, loss, target_set.family_weights, split,
        monitored, target_set, container, copy(param_map.active_names), ensemble_active_names,
        copy(param_map.latent_names), identifiability)
end

"""
Checks, when the problem is built, of the observables that read coordinates in an ensemble
whose coordinate-map (constraint-geometry) parameters are trained, so that they fail now
rather than after the first epoch's sampling:
- a parameter-independent one (fitted or monitored) is re-evaluated on unitless copies
  instead of its logged values, so its value there must be the unitful one in plain
  numbers (`check_unitless_observable_values`, as for parameter-dependent observables);
- a fitted one's coordinate gradient must not refuse (`observable_coordinate_gradient`, e.g.
  the water example's binned RDF). Observables without a method are left to Enzyme, which
  is tried only when the gradients are computed.
"""
function check_coordinate_observables(targets, monitored, ensembles, contexts, active_names)
    for (fitted, t) in Iterators.flatten((((true, t) for t in targets),
                                          ((false, t) for t in monitored)))
        for r in target_requirements(t)
            r isa EnsembleAverage && !(r.observable isa ReducedPotential) || continue
            ctx = getproperty(contexts, ensemble_leg(ensembles, r.ensemble))
            cmap = ctx.coordinate_map
            (isnothing(cmap) || !any(in(active_names), coordinate_map_parameters(cmap))) &&
                continue
            f = observable_function(r.observable)
            depends_on_coordinates(f) || continue
            context = "$(fitted ? "a fitted" : "a monitored") target averages $(f), which " *
                "reads coordinates, in an ensemble whose constraint-geometry parameters " *
                "are trained: "
            sys = ctx.thermo_states[r.state].system
            if !depends_on_parameters(f)
                template = template_states(r.ensemble)[r.state].system
                x = evaluate_observable(f, System(template; array_type=Array, loggers=()))
                try
                    check_unitless_observable_values(f, x, evaluate_observable(f, sys),
                                                     value_unit(x))
                catch err
                    err isa ArgumentError || rethrow()
                    throw(ArgumentError(context * err.msg * " (or, if it reads only the " *
                        "box, mark Xisto.depends_on_coordinates(f) = false)"))
                end
            end
            fitted || continue
            neighbors = uses_neighbors(f) ? find_neighbors(sys; n_threads=1) : nothing
            try
                observable_coordinate_gradient(f, sys, neighbors)
            catch err
                err isa ArgumentError || rethrow()
                throw(ArgumentError(context * err.msg))
            end
        end
    end
    return nothing
end

"""The union by name of the contexts' containers (first ensemble's value), in name order."""
function union_container(contexts)
    merged = Dict{String,Float64}()
    for ctx in values(contexts), (name, value) in pairs(ctx.params)
        get!(merged, name, Float64(value))
    end
    names = sort!(collect(keys(merged)))
    return FFParameterSet(ParameterSchema(names), [merged[name] for name in names])
end

"""The ensemble names a target's requirements refer to."""
target_ensembles(t, ensembles) = unique(
    ensemble_leg(ensembles, r.ensemble) for r in target_requirements(t)
    if r isa Union{EnsembleAverage,FreeEnergyDifference})

"""
Which trained parameters exist in which ensemble, and the labels of the targets whose
ensembles contain none of them. Report only.
"""
function structural_identifiability(set::TargetSet, active_names, ensemble_active_names)
    presence = Dict(name => sort!([String(leg) for (leg, names) in ensemble_active_names
                                   if name in names])
                    for name in active_names)
    unreachable = String[]
    for (t, range) in zip(set.targets, set.ranges)
        legs = target_ensembles(t, set.ensembles)
        isempty(legs) && continue
        any(leg -> !isempty(ensemble_active_names[leg]), legs) && continue
        append!(unreachable, [set.entries[i].label for i in range])
    end
    return (; presence, unreachable)
end

function report_structural_identifiability(report)
    for name in sort!(collect(keys(report.presence)))
        @logmsg XISTO_VERBOSE_LEVEL "Trained parameter presence" name ensembles=report.presence[name]
    end
    isempty(report.unreachable) || terminal_warning(
        "Identifiability: no trained parameter exists in the ensembles of target(s) ",
        join(report.unreachable, ", "), " | consequence=reported_only")
    return report
end
