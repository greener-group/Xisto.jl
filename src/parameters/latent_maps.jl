using LinearAlgebra

"""Mapping between unconstrained optimiser coordinates and physical parameters."""
struct LatentParameterMap{T,P,R,C,S}
    active_indices::Vector{Int}
    active_names::Vector{String}
    # Regularisation family of each active parameter (`parameter_family`)
    families::Vector{Symbol}
    base_full_params::P
    base_active_params::Vector{T}
    reference_active_params::Vector{T}
    regularization::R
    charge_model::C
    # The charge model's state; `nothing` when the ensemble trains no charge
    charge_state::S
    charge_positions::Vector{Int}
    initial_charge_latents::Vector{T}
    bounded_positions::Vector{Int}
    bounded_lower::Vector{T}
    bounded_upper::Vector{T}
    latent_names::Vector{String}
end

"""Global latent parameter map assembled from arbitrary thermodynamic legs."""
struct MultiLegParameterMap{T,R,M}
    leg_ids::Vector{Symbol}
    maps::M
    latent_names::Vector{String}
    active_names::Vector{String}
    initial_phi::Vector{T}
    reference_active_params::Vector{T}
    regularization::R
end

function active_position_map(active_indices)
    return Dict(idx => pos for (pos, idx) in pairs(active_indices))
end

function charge_reproduction_atol(ctx, representatives, predicted, charges, ::Type{T}) where {T}
    base_atol = max(1, length(representatives)) * sqrt(eps(T))
    system = first(ctx.thermo_states).system
    atoms = from_device(system.atoms)
    system_charges = [Molly.charge(atoms[i]) for i in representatives]
    charge_type = ctx.atom_charge_storage_type
    charge_type <: AbstractFloat || return base_atol
    scale = maximum(abs, vcat(T.(system_charges), T.(predicted), T.(charges)); init=one(T))
    return max(base_atol, max(1, length(representatives)) * T(eps(charge_type(1))) * scale)
end

"""
    latent_parameter_map(ctx, fit::FitParameters; charge_state=nothing,
                         regularization_reference=nothing)

The latent map of one ensemble's gradient context: the parameters of `fit` present there,
the charge model's latents (initialised from its saved `charge_state`, a `Dict`) and the
sigmoid latents of the bounded parameters, with this epoch's bounds.
"""
function latent_parameter_map(ctx::MollyGradientContext, fit::FitParameters;
                              charge_state=nothing,
                              regularization_reference=nothing)
    T = valtype(ctx.params)
    selection = leg_parameter_selection(fit, ctx)
    ctx = with_active_indices(ctx, selection.active_indices)
    active_by_index = active_position_map(ctx.active_indices)
    full = copy(ctx.params)
    active_names = active_parameter_names(ctx)
    base_active = copy(values(full)[ctx.active_indices])
    reference_active = if isnothing(regularization_reference)
        copy(base_active)
    else
        missing = setdiff(active_names, keys(regularization_reference))
        isempty(missing) || throw(ArgumentError(
            "regularization reference is missing parameters: $(join(missing, ", "))"))
        T[regularization_reference[name] for name in active_names]
    end
    all(isfinite, reference_active) ||
        throw(ArgumentError("regularization reference values must be finite"))
    systems = [ts.system for ts in ctx.thermo_states]
    # The replay copies have no constraints: the constraint-geometry keys come from the map.
    family_by_name = parameter_families(
        systems; extra_sources=coordinate_map_key_sources(ctx.coordinate_map))
    families = [get(family_by_name, name, :fallback) for name in active_names]

    position(name) = active_by_index[parameter_index(full, name)]
    charge_positions = position.(selection.charges)
    model_state, charge_latents, charge_phi = nothing, String[], T[]
    if !isempty(selection.charges)
        setup = charge_setup(ctx, selection.charges)
        model_state, charge_latents, charge_phi = charge_model_init(
            fit.charges, setup, charge_state)
        allunique(charge_latents) ||
            throw(ArgumentError("the charge model's latent names are not unique"))
        predicted = first(charge_model_eval(fit.charges, model_state, charge_phi))
        atol = charge_reproduction_atol(
            ctx, setup.representative_atoms, predicted, setup.values, T)
        isapprox(predicted, setup.values; atol) || throw(ArgumentError(
            "the charge model does not reproduce the current charges"))
    end

    bounds = Dict{String, Tuple{T, T}}(
        name => epoch_bounds(bound, full[name], name, T) for (name, bound) in selection.bounded)
    for (interaction_type, prefix) in interaction_prefixes(systems)
        constrain_bounds!(bounds, interaction_type, prefix)
    end
    bounded_names = String[name for (name, _) in selection.bounded]
    for name in bounded_names
        first(bounds[name]) < full[name] < last(bounds[name]) || throw(ArgumentError(
            "the value $(full[name]) of $name is not inside its bounds $(bounds[name])"))
    end
    return LatentParameterMap(
        ctx.active_indices, active_names, families, full, base_active, reference_active,
        fit.regularization, fit.charges, model_state, charge_positions, T.(charge_phi),
        position.(bounded_names), T[first(bounds[name]) for name in bounded_names],
        T[last(bounds[name]) for name in bounded_names],
        vcat(charge_latents, bounded_names),
    )
end

n_charge_latents(map::LatentParameterMap) = length(map.initial_charge_latents)
n_bounded_latents(map::LatentParameterMap) = length(map.bounded_positions)
n_latents(map::LatentParameterMap) = n_charge_latents(map) + n_bounded_latents(map)

charge_range(map::LatentParameterMap) = 1:n_charge_latents(map)
bounded_range(map::LatentParameterMap) = (n_charge_latents(map) + 1):n_latents(map)

"""Latent vector corresponding to the current physical parameters."""
function initial_latent_params(map::LatentParameterMap)
    phi = zeros(eltype(map.base_active_params), n_latents(map))
    phi[charge_range(map)] .= map.initial_charge_latents
    for (local_i, pos) in pairs(map.bounded_positions)
        phi[bounded_range(map)[local_i]] = inverse_bounded_value(
            map.base_active_params[pos],
            map.bounded_lower[local_i],
            map.bounded_upper[local_i],
        )
    end
    return phi
end

"""Map latent coordinates to Molly's active physical parameter vector."""
function latent_to_active_params(map::LatentParameterMap, phi)
    length(phi) == n_latents(map) ||
        throw(ArgumentError("latent vector length must be $(n_latents(map))"))
    active = copy(map.base_active_params)
    if !isnothing(map.charge_state)
        active[map.charge_positions] .= first(charge_model_eval(
            map.charge_model, map.charge_state, phi[charge_range(map)]))
    end

    for (local_i, pos) in pairs(map.bounded_positions)
        active[pos] = bounded_value(
            phi[bounded_range(map)[local_i]],
            map.bounded_lower[local_i],
            map.bounded_upper[local_i],
        )
    end
    return active
end

"""The charge model's state to carry to the next epoch, or `nothing`."""
current_charge_state(map::LatentParameterMap, phi) = isnothing(map.charge_state) ? nothing :
    charge_model_save(map.charge_model, map.charge_state, phi[charge_range(map)])

charge_history_rows(map::LatentParameterMap, phi) = isnothing(map.charge_state) ?
    charge_history_rows(map.charge_model, nothing, phi) :
    charge_history_rows(map.charge_model, map.charge_state, phi[charge_range(map)])

"""The charge model's history rows of every leg, names prefixed by the leg."""
function charge_history_rows(map::MultiLegParameterMap, phi)
    rows = NamedTuple{(:space, :name, :value), Tuple{Symbol, String, Float64}}[]
    for leg in map.leg_ids
        for row in charge_history_rows(map.maps[leg], project_latent_params(map, leg, phi))
            push!(rows, (space=row.space, name="$(leg)_" * row.name, value=Float64(row.value)))
        end
    end
    return rows
end

function add_physical_regularization!(losses, gradients, map, phi, families)
    settings = map.regularization
    current = latent_to_active_params(map, phi)
    physical_gradient = zeros(promote_type(eltype(phi), eltype(current)), length(current))
    family_losses = Dict{Symbol,eltype(physical_gradient)}()
    family_gradients = Dict{Symbol,Vector{eltype(physical_gradient)}}()
    for (i, name) in pairs(map.active_names)
        family = families[name]
        term = family_regularization(settings, family)
        regularization_active(term) || continue
        loss, gradient = regularization_value_gradient(
            term, current[i], map.reference_active_params[i])
        family_losses[family] = get(family_losses, family, zero(loss)) + loss
        family_gradient = get!(
            () -> zeros(eltype(physical_gradient), length(current)),
            family_gradients, family)
        family_gradient[i] = gradient
    end
    J = isempty(family_gradients) ? nothing : latent_jacobian(map, phi)
    for family in keys(family_gradients)
        add_regularization!(
            losses, gradients, family, family_losses[family],
            transpose(J) * family_gradients[family])
    end
    return nothing
end

physical_regularization_families(map::LatentParameterMap) =
    Dict(zip(map.active_names, map.families))

"""Named regularization components in latent coordinates."""
function parameter_regularization_components(map::LatentParameterMap, phi)
    isnothing(map.regularization) && return ObjectiveComponent[]
    T = promote_type(eltype(phi), eltype(map.base_active_params))
    losses = Dict{Symbol,T}()
    gradients = Dict{Symbol,Vector{T}}()
    families = physical_regularization_families(map)
    add_physical_regularization!(losses, gradients, map, phi, families)
    return regularization_components(losses, gradients, values(families))
end

function parameter_regularization_components(map::MultiLegParameterMap, phi)
    isnothing(map.regularization) && return ObjectiveComponent[]
    T = promote_type(eltype(phi), eltype(map.initial_phi))
    losses = Dict{Symbol,T}()
    gradients = Dict{Symbol,Vector{T}}()
    families = Dict{String,Symbol}()
    for leg in map.leg_ids
        for (name, family) in physical_regularization_families(map.maps[leg])
            if haskey(families, name) && families[name] != family
                throw(ArgumentError(
                    "regularization family for $(name) differs across legs"))
            end
            families[name] = family
        end
    end
    add_physical_regularization!(losses, gradients, map, phi, families)
    return regularization_components(losses, gradients, values(families))
end

"""The charge models' states to carry to the next epoch, by leg."""
function current_charge_state(map::MultiLegParameterMap, phi)
    return Dict(
        leg => current_charge_state(map.maps[leg], project_latent_params(map, leg, phi))
        for leg in map.leg_ids
    )
end

"""Map latent coordinates to a full Molly parameter set."""
function latent_to_full_params(map::LatentParameterMap, phi)
    full = copy(map.base_full_params)
    values(full)[map.active_indices] .= latent_to_active_params(map, phi)
    return full
end

function stable_union_names(named_collections)
    names = String[]
    seen = Set{String}()
    for collection in named_collections, name in collection
        str = String(name)
        str in seen && continue
        push!(names, str)
        push!(seen, str)
    end
    return names
end

"""
Latents over several legs: the charge models' latents merged
(`merged_charge_latent_names`), then the bounded parameters in container order.
"""
function multi_leg_latent_names(maps, ids)
    model = maps[first(ids)].charge_model
    charge_names = merged_charge_latent_names(
        model, [maps[id].latent_names[charge_range(maps[id])] for id in ids])
    bounded_names = sort!(stable_union_names(
        maps[id].latent_names[bounded_range(maps[id])] for id in ids))
    return vcat(charge_names, bounded_names)
end

function MultiLegParameterMap(leg_ids, maps)
    ids = Symbol.(collect(leg_ids))
    isempty(ids) && throw(ArgumentError("at least one thermodynamic leg is required"))
    length(unique(ids)) == length(ids) || throw(ArgumentError("leg ids must be unique"))
    all(id -> haskey(maps, id), ids) || throw(ArgumentError("missing parameter map for a leg"))
    typed_maps = Dict(id => maps[id] for id in ids)
    T = promote_type((eltype(typed_maps[id].base_active_params) for id in ids)...)
    latent_names = multi_leg_latent_names(typed_maps, ids)
    active_names = sort!(stable_union_names((typed_maps[id].active_names for id in ids)))
    regularization = typed_maps[first(ids)].regularization
    all(id -> typed_maps[id].regularization == regularization, ids) ||
        throw(ArgumentError("regularization settings differ across legs"))
    phi = zeros(T, length(latent_names))
    filled = falses(length(phi))
    global_pos = Dict(name => i for (i, name) in pairs(latent_names))
    for id in ids
        local_phi = initial_latent_params(typed_maps[id])
        for (local_i, name) in pairs(typed_maps[id].latent_names)
            global_i = global_pos[name]
            if filled[global_i] && !isapprox(phi[global_i], local_phi[local_i]; rtol=1e-8, atol=1e-10)
                throw(ArgumentError("latent parameter $(name) has inconsistent initial values across legs"))
            end
            phi[global_i] = T(local_phi[local_i])
            filled[global_i] = true
        end
    end
    references = zeros(T, length(active_names))
    reference_filled = falses(length(references))
    active_pos = Dict(name => i for (i, name) in pairs(active_names))
    for id in ids
        leg_map = typed_maps[id]
        for (local_i, name) in pairs(leg_map.active_names)
            global_i = active_pos[name]
            reference = T(leg_map.reference_active_params[local_i])
            if reference_filled[global_i] &&
               !isapprox(references[global_i], reference; rtol=1e-8, atol=1e-10)
                throw(ArgumentError(
                    "regularization reference for $(name) differs across legs"))
            end
            references[global_i] = reference
            reference_filled[global_i] = true
        end
    end
    return MultiLegParameterMap(
        ids, typed_maps, latent_names, active_names, phi, references, regularization)
end

initial_latent_params(map::MultiLegParameterMap) = copy(map.initial_phi)
n_latents(map::MultiLegParameterMap) = length(map.latent_names)

function project_latent_params(map::MultiLegParameterMap, leg_id, phi)
    leg = Symbol(leg_id)
    haskey(map.maps, leg) || throw(ArgumentError("unknown leg $(leg)"))
    leg_map = map.maps[leg]
    length(phi) == n_latents(map) ||
        throw(ArgumentError("latent vector length must be $(n_latents(map))"))
    global_pos = Dict(name => i for (i, name) in pairs(map.latent_names))
    return [phi[global_pos[name]] for name in leg_map.latent_names]
end

latent_to_full_params(map::MultiLegParameterMap, leg_id, phi) =
    latent_to_full_params(map.maps[Symbol(leg_id)], project_latent_params(map, leg_id, phi))

function latent_to_active_params(map::MultiLegParameterMap, phi)
    T = promote_type(eltype(phi), eltype(map.initial_phi))
    values = zeros(T, length(map.active_names))
    filled = falses(length(values))
    global_pos = Dict(name => i for (i, name) in pairs(map.active_names))
    for leg in map.leg_ids
        leg_map = map.maps[leg]
        active = latent_to_active_params(leg_map, project_latent_params(map, leg, phi))
        for (local_i, name) in pairs(leg_map.active_names)
            global_i = global_pos[name]
            if filled[global_i] && !isapprox(values[global_i], active[local_i]; rtol=1e-6, atol=1e-8)
                throw(ArgumentError("active parameter $(name) has inconsistent values across legs"))
            end
            values[global_i] = T(active[local_i])
            filled[global_i] = true
        end
    end
    return values
end

"""Jacobian from latent coordinates to active physical parameters."""
function latent_jacobian(map::LatentParameterMap, phi)
    T = promote_type(eltype(map.base_active_params), eltype(phi))
    J = zeros(T, length(map.base_active_params), n_latents(map))
    if !isnothing(map.charge_state)
        J[map.charge_positions, charge_range(map)] .= last(charge_model_eval(
            map.charge_model, map.charge_state, phi[charge_range(map)]))
    end
    for (local_i, pos) in pairs(map.bounded_positions)
        J[pos, bounded_range(map)[local_i]] = bounded_derivative(
            phi[bounded_range(map)[local_i]],
            map.bounded_lower[local_i],
            map.bounded_upper[local_i],
        )
    end
    return J
end

function latent_jacobian(map::MultiLegParameterMap, phi)
    T = promote_type(eltype(phi), eltype(map.initial_phi))
    J = zeros(T, length(map.active_names), n_latents(map))
    active_pos = Dict(name => i for (i, name) in pairs(map.active_names))
    latent_pos = Dict(name => i for (i, name) in pairs(map.latent_names))
    for leg in map.leg_ids
        leg_map = map.maps[leg]
        local_phi = project_latent_params(map, leg, phi)
        local_J = latent_jacobian(leg_map, local_phi)
        for (local_row, active_name) in pairs(leg_map.active_names)
            row = active_pos[active_name]
            for (local_col, latent_name) in pairs(leg_map.latent_names)
                col = latent_pos[latent_name]
                value = T(local_J[local_row, local_col])
                if !iszero(J[row, col]) && !isapprox(J[row, col], value; rtol=1e-6, atol=1e-8)
                    throw(ArgumentError("Jacobian entry for $(active_name), $(latent_name) differs across legs"))
                end
                J[row, col] = value
            end
        end
    end
    return J
end

"""Apply the latent Jacobian to target gradients."""
function transform_targets_to_latent(targets::OptimisationTargets,
                                     map::LatentParameterMap, phi)
    J = latent_jacobian(map, phi)
    return OptimisationTargets(
        targets.values,
        targets.gradients * J,
        targets.references,
        targets.tolerances;
        weights=targets.weights,
        labels=targets.labels,
        families=targets.families,
        family_weights=targets.family_weights,
        targets.loss,
        targets.entries,
    )
end

function transform_targets_to_latent(targets::OptimisationTargets,
                                     map::MultiLegParameterMap, phi)
    J = latent_jacobian(map, phi)
    return OptimisationTargets(
        targets.values,
        targets.gradients * J,
        targets.references,
        targets.tolerances;
        weights=targets.weights,
        labels=targets.labels,
        families=targets.families,
        family_weights=targets.family_weights,
        targets.loss,
        targets.entries,
    )
end

"""Project a physical-parameter Fisher matrix into latent coordinates."""
function transform_fisher_to_latent(fisher, map::LatentParameterMap, phi)
    J = latent_jacobian(map, phi)
    return Matrix(Symmetric((J' * fisher * J .+ (J' * fisher * J)') ./ 2))
end

function transform_fisher_to_latent(fisher, map::MultiLegParameterMap, phi)
    J = latent_jacobian(map, phi)
    return Matrix(Symmetric((J' * fisher * J .+ (J' * fisher * J)') ./ 2))
end

function transform_conditional_fisher_to_latent(metric, map, phi)
    transform(matrix) = transform_fisher_to_latent(matrix, map, phi)
    conditions = [ConditionalFisherConstraint(
        condition.leg, condition.state, condition.weight, transform(condition.fisher))
        for condition in metric.conditions]
    return ConditionalKLMetric(
        transform(metric.fisher), conditions,
        transform(metric.frozen_bias_fisher), transform(metric.between_state_fisher))
end

transform_fisher_to_latent(metric::ConditionalKLMetric,
                           map::LatentParameterMap, phi) =
    transform_conditional_fisher_to_latent(metric, map, phi)

transform_fisher_to_latent(metric::ConditionalKLMetric,
                           map::MultiLegParameterMap, phi) =
    transform_conditional_fisher_to_latent(metric, map, phi)

function target_loss_for_values(values, targets::OptimisationTargets)
    value_targets = targets_with_values(values, targets)
    return objective(value_targets).loss
end
