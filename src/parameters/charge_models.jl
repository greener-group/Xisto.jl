using LinearAlgebra

export FixedCharges, QEqCharges
public ChargeModel, ChargeSetup, ChargeConstraint, charge_model_init, charge_model_eval,
       charge_model_save, charge_history_rows

"""
    abstract type ChargeModel end

A map from latent parameters to the values of selected charge parameters, with its exact
Jacobian. A charge model implements, as qualified methods:

    Xisto.charge_model_init(model, setup::ChargeSetup, saved::Union{Nothing,Dict{String,Any}})
        # -> (state, latent_names::Vector{String}, φ0::Vector)
    Xisto.charge_model_eval(model, state, φ::AbstractVector)
        # -> (charges::Vector, jacobian::Matrix)
    Xisto.charge_model_save(model, state, φ::AbstractVector)::Dict{String,Any}

and optionally `Xisto.charge_history_rows(model, state, φ)`, rows `(space, name, value)`
for `optimizer_parameters.csv`. `init` builds an ensemble's state for one epoch from the
previous epoch's saved `Dict` (`nothing` in the first epoch) and returns latents `φ0` that
reproduce `setup.values`. `eval` returns the charges in `setup.parameter_names` order and
`jacobian[i, k] = ∂charges[i]/∂φ[k]` (dense, analytic or AD), for unconstrained `φ`.
`save` returns the state to carry to the next epoch: plain numbers, strings and arrays of
them, so that it survives a TOML checkpoint. A charge model selects its charges with a
`select` field holding patterns (exact names or `Regex`es, as `QEqCharges`), matched
against the charge parameters only.
"""
abstract type ChargeModel end

"""Patterns of the charge parameters a charge model trains."""
charge_selection(model::ChargeModel) = model.select

"""
    FixedCharges()

The default [`ChargeModel`](@ref): no charge is trained.
"""
struct FixedCharges <: ChargeModel end

charge_selection(::FixedCharges) = ()

"""A group of charge parameters whose atoms carry a fixed total charge, `target`."""
struct ChargeConstraint{T}
    parameter_names::Vector{String}
    target::T
end

ChargeConstraint(parameter_names, target) =
    ChargeConstraint(String.(collect(parameter_names)), target)

"""
    ChargeSetup

What a [`ChargeModel`](@ref) is given for one ensemble, read-only: the selected charge
parameters present in the ensemble (`parameter_names`, container order) with their current
`values`, the atoms carrying each one (`atoms`), one representative atom and its element per
parameter, and the molecular `constraints` (one [`ChargeConstraint`](@ref) per molecule
holding selected atoms; a parameter appears once per atom).
"""
struct ChargeSetup{T}
    parameter_names::Vector{String}
    values::Vector{T}
    atoms::Vector{Vector{Int}}
    representative_atoms::Vector{Int}
    elements::Vector{String}
    constraints::Vector{ChargeConstraint{T}}
end

"""Rows `(space, name, value)` that a charge model adds to the parameter history."""
charge_history_rows(model::ChargeModel, state, phi) =
    NamedTuple{(:space, :name, :value), Tuple{Symbol, String, Float64}}[]

"""
The [`ChargeSetup`](@ref) of the charge parameters `names` in the gradient context `ctx`,
from the atoms of its first state.
"""
function charge_setup(ctx, names)
    sys = first(ctx.thermo_states).system
    T = valtype(ctx.params)
    atom_charge_indices = atom_parameter_indices(ctx.params, sys).charge
    atoms_data = from_device(sys.atoms_data)
    atoms = map(names) do name
        carrying = findall(==(parameter_index(ctx.params, name)), atom_charge_indices)
        isempty(carrying) && throw(ArgumentError("no atom carries the charge parameter $name"))
        carrying
    end
    representatives = first.(atoms)
    elements = String[atoms_data[i].element for i in representatives]
    values = T[ctx.params[name] for name in names]
    return ChargeSetup(collect(String, names), values, atoms, representatives, elements,
                       charge_constraints(sys, names, atoms, T))
end

"""Per-molecule total-charge constraints over the atoms carrying the charge parameters."""
function charge_constraints(sys, names, atoms, ::Type{T}) where {T}
    isnothing(sys.topology) &&
        throw(ArgumentError("charge constraints require molecular topology"))
    system_atoms = from_device(sys.atoms)
    mol_ids = sys.topology.atom_molecule_inds
    atom_names = Dict(atom => name for (name, carrying) in zip(names, atoms)
                      for atom in carrying)
    constraints = ChargeConstraint{T}[]
    selected_atoms = sort!(collect(keys(atom_names)))
    for mol_id in unique(mol_ids[selected_atoms])
        group_atoms = filter(atom -> haskey(atom_names, atom), findall(==(mol_id), mol_ids))
        target = sum((T(Molly.charge(system_atoms[i])) for i in group_atoms); init=zero(T))
        push!(constraints, ChargeConstraint([atom_names[i] for i in group_atoms], target))
    end
    isempty(constraints) && !isempty(names) &&
        throw(ArgumentError("charge constraints cannot be empty when charges are trained"))
    return constraints
end

"""
    QEqCharges(; select, radius=0.25)

The QEq [`ChargeModel`](@ref): every charge parameter that `select` matches (an exact name, a
`Regex`, or a collection of them) gets an electronegativity and a hardness latent, and the
charges are the QEq solution under the molecular total-charge constraints. Both latents are
bounded to `(1 ± radius)` times their values at the start of each epoch. `radius` is a
`Real` (both), a NamedTuple `(electronegativity=…, hardness=…)`, or an `AbstractDict` from
charge-parameter name to either. Latent names are `qeq_e_<charge type>` and
`qeq_log_hardness_<charge type>`. The hardness is not gauge-fixed.
"""
struct QEqCharges{R} <: ChargeModel
    select::Vector{Union{String, Regex}}
    radius::R
end

function QEqCharges(; select, radius=0.25)
    patterns = select isa Union{AbstractString, Regex} ? [select] : collect(select)
    isempty(patterns) && throw(ArgumentError("QEqCharges needs at least one select pattern"))
    all(p -> p isa Union{AbstractString, Regex}, patterns) || throw(ArgumentError(
        "QEqCharges select patterns must be names or regular expressions"))
    radii = radius isa AbstractDict ?
        Dict(String(name) => checked_qeq_radius(r, "QEq radius of $name")
             for (name, r) in pairs(radius)) :
        checked_qeq_radius(radius, "QEq radius")
    return QEqCharges(Union{String, Regex}[p isa Regex ? p : String(p) for p in patterns],
                      radii)
end

function checked_qeq_radius(radius, label)
    radius isa Real && return (electronegativity=checked_relative_radius(radius, label),
                               hardness=checked_relative_radius(radius, label))
    radius isa NamedTuple && Set(keys(radius)) == Set((:electronegativity, :hardness)) ||
        throw(ArgumentError(
            "$label must be a real fraction or (electronegativity=…, hardness=…)"))
    return (electronegativity=checked_relative_radius(
                radius.electronegativity, "$label (electronegativity)"),
            hardness=checked_relative_radius(radius.hardness, "$label (hardness)"))
end

qeq_radius(radius::NamedTuple, name) = radius
function qeq_radius(radius::AbstractDict, name)
    haskey(radius, name) || throw(ArgumentError("QEqCharges has no radius for $name"))
    return radius[name]
end

"""QEq state of one ensemble for one epoch: the current coefficients and the epoch's bounds."""
struct QEqState{T}
    parameter_names::Vector{String}
    charge_types::Vector{String}
    atom_indices::Vector{Int}
    molecule_groups::Vector{Vector{Int}}
    molecule_group_counts::Vector{Vector{T}}
    molecule_charge_targets::Vector{T}
    base_electronegativity::Vector{T}
    base_hardness::Vector{T}
    electronegativity_coefficients::Vector{T}
    log_hardness_coefficients::Vector{T}
    e_lower::Vector{T}
    e_upper::Vector{T}
    h_lower::Vector{T}
    h_upper::Vector{T}
end

"""Charge type of a Molly charge parameter `atom_<charge type>_charge`."""
charge_type_of(name) = String(chopsuffix(chopprefix(name, "atom_"), "_charge"))

"""
Distinct molecular constraints as position groups into `setup.parameter_names`, with the
multiplicity of each position and the total charge.
"""
function representative_charge_constraints(setup::ChargeSetup{T}) where {T}
    parameter_position = Dict(name => i for (i, name) in pairs(setup.parameter_names))
    groups = Vector{Vector{Int}}()
    group_counts = Vector{Vector{T}}()
    targets = T[]
    seen = Dict{Any,T}()
    for constraint in setup.constraints
        missing = setdiff(constraint.parameter_names, keys(parameter_position))
        isempty(missing) || throw(ArgumentError(
            "charge constraint parameters not selected for QEq: $(join(missing, ", "))"))
        positions = sort!([parameter_position[name] for name in constraint.parameter_names])
        group = unique(positions)
        counts = T[count(==(position), positions) for position in group]
        signature = (Tuple(group), Tuple(counts))
        target = T(constraint.target)
        if haskey(seen, signature)
            seen[signature] == target || throw(ArgumentError(
                "equivalent molecular templates have inconsistent charge targets",
            ))
            continue
        end
        seen[signature] = target
        push!(groups, group)
        push!(group_counts, counts)
        push!(targets, target)
    end
    covered = sort!(unique!(reduce(vcat, groups; init=Int[])))
    covered == collect(eachindex(setup.parameter_names)) || throw(ArgumentError(
        "representative charge constraints must cover every shared charge parameter",
    ))
    return groups, group_counts, targets
end

"""The saved coefficients of a previous epoch, checked against the current setup."""
function checked_qeq_coefficients(saved, setup, groups, group_counts, targets, ::Type{T}) where {T}
    n = length(setup.parameter_names)
    String.(saved["parameter_names"]) == setup.parameter_names ||
        throw(ArgumentError("QEq charge parameters changed"))
    Int.(saved["atom_indices"]) == setup.representative_atoms ||
        throw(ArgumentError("QEq atom indices changed"))
    [Int.(group) for group in saved["molecule_groups"]] == groups ||
        throw(ArgumentError("QEq charge groups changed"))
    [T.(counts) for counts in saved["molecule_group_counts"]] == group_counts ||
        throw(ArgumentError("QEq charge group multiplicities changed"))
    isapprox(T.(saved["molecule_charge_targets"]), targets; atol=n * sqrt(eps(T))) ||
        throw(ArgumentError("QEq molecular charge targets changed"))
    base_e, base_h = T.(saved["base_electronegativity"]), T.(saved["base_hardness"])
    e_coeff = T.(saved["electronegativity_coefficients"])
    h_coeff = T.(saved["log_hardness_coefficients"])
    all(v -> length(v) == n, (base_e, base_h, e_coeff, h_coeff)) ||
        throw(ArgumentError("invalid QEq coefficient count"))
    all(isfinite, base_e) ||
        throw(ArgumentError("QEq baseline electronegativities must be finite"))
    all(x -> isfinite(x) && x > 0, base_h) ||
        throw(ArgumentError("QEq baseline hardnesses must be finite and positive"))
    return base_e, base_h, e_coeff, h_coeff
end

"""Epoch bounds of the QEq coefficients: `(1 ± radius)` around the current values."""
function qeq_epoch_bounds(model, names, base_e, base_h, e_coeff, h_coeff, ::Type{T}) where {T}
    current_e = base_e + e_coeff
    current_h = base_h .* exp.(h_coeff)
    e_lower, e_upper, h_lower, h_upper = T[], T[], T[], T[]
    for (i, name) in pairs(names)
        radius = qeq_radius(model.radius, name)
        lower, upper = relative_bounds(
            current_e[i], radius.electronegativity, "QEq electronegativity for $name", T)
        push!(e_lower, lower - base_e[i])
        push!(e_upper, upper - base_e[i])
        lower, upper = relative_bounds(
            current_h[i], radius.hardness, "QEq hardness for $name", T)
        push!(h_lower, log(lower / base_h[i]))
        push!(h_upper, log(upper / base_h[i]))
        e_lower[end] < e_coeff[i] < e_upper[end] || throw(ArgumentError(
            "QEq electronegativity bounds for $name do not overlap"))
        h_lower[end] < h_coeff[i] < h_upper[end] || throw(ArgumentError(
            "QEq hardness bounds for $name do not overlap"))
    end
    return e_lower, e_upper, h_lower, h_upper
end

function charge_model_init(model::QEqCharges, setup::ChargeSetup{T}, saved) where {T}
    n = length(setup.parameter_names)
    groups, group_counts, targets = representative_charge_constraints(setup)
    base_e, base_h, e_coeff, h_coeff = isnothing(saved) ?
        (-copy(setup.values), ones(T, n), zeros(T, n), zeros(T, n)) :
        checked_qeq_coefficients(saved, setup, groups, group_counts, targets, T)
    e_lower, e_upper, h_lower, h_upper = qeq_epoch_bounds(
        model, setup.parameter_names, base_e, base_h, e_coeff, h_coeff, T)
    charge_types = charge_type_of.(setup.parameter_names)
    state = QEqState(
        copy(setup.parameter_names), charge_types, copy(setup.representative_atoms),
        groups, group_counts, targets, base_e, base_h, e_coeff, h_coeff,
        e_lower, e_upper, h_lower, h_upper)
    latent_names = vcat("qeq_e_" .* charge_types, "qeq_log_hardness_" .* charge_types)
    phi0 = vcat(inverse_bounded_value.(e_coeff, e_lower, e_upper),
                inverse_bounded_value.(h_coeff, h_lower, h_upper))
    return state, latent_names, phi0
end

electronegativity_range(state::QEqState) = 1:length(state.parameter_names)
hardness_range(state::QEqState) =
    (length(state.parameter_names) + 1):2length(state.parameter_names)

function qeq_coefficients(state::QEqState, phi)
    e = bounded_value.(phi[electronegativity_range(state)], state.e_lower, state.e_upper)
    h = bounded_value.(phi[hardness_range(state)], state.h_lower, state.h_upper)
    return e, h
end

function qeq_atom_parameters(state::QEqState, phi)
    e_coeff, h_coeff = qeq_coefficients(state, phi)
    return state.base_electronegativity + e_coeff,
           state.base_hardness .* exp.(h_coeff)
end

function qeq_constraint_matrix(state::QEqState, ::Type{T}) where {T}
    A = zeros(T, length(state.molecule_groups), length(state.atom_indices))
    for (group_i, group) in pairs(state.molecule_groups)
        A[group_i, group] .= state.molecule_group_counts[group_i]
    end
    return A
end

function qeq_constraint_matrices(state::QEqState, ::Type{T}) where {T}
    A = qeq_constraint_matrix(state, T)
    multiplicities = vec(sum(A; dims=1))
    all(>(zero(T)), multiplicities) ||
        throw(ArgumentError("every QEq parameter must occur in a charge constraint"))
    return A, A * Diagonal(inv.(multiplicities))
end

"""Constrained QEq charges at `phi`, and the pieces of the solve the Jacobian reuses."""
function qeq_solve(state::QEqState, phi)
    electronegativity, hardness = qeq_atom_parameters(state, phi)
    T = promote_type(eltype(electronegativity), eltype(hardness))
    A, normalized_A = qeq_constraint_matrices(state, T)
    inv_hardness = inv.(hardness)
    gram = A * Diagonal(inv_hardness) * transpose(normalized_A)
    rhs = state.molecule_charge_targets + A * (electronegativity .* inv_hardness)
    multipliers = gram \ rhs
    base = transpose(normalized_A) * multipliers .- electronegativity
    return (; charges=base .* inv_hardness, electronegativity, hardness, A, normalized_A,
            inv_hardness, gram, multipliers, base)
end

function charge_model_eval(::QEqCharges, state::QEqState, phi)
    solve = qeq_solve(state, phi)
    (; electronegativity, hardness, A, normalized_A, gram, multipliers, base) = solve
    inv_h = solve.inv_hardness
    n = length(state.parameter_names)
    T = promote_type(eltype(phi), eltype(electronegativity))
    J = zeros(T, n, 2n)
    e_scale = bounded_derivative.(phi[electronegativity_range(state)],
                                  state.e_lower, state.e_upper)
    h_scale = bounded_derivative.(phi[hardness_range(state)], state.h_lower, state.h_upper)
    for i in 1:n
        unit_feature = zeros(T, n)
        unit_feature[i] = one(T)
        for (column, de, dh) in (
            (electronegativity_range(state)[i], unit_feature .* e_scale[i], zeros(T, n)),
            (hardness_range(state)[i], zeros(T, n),
             hardness .* unit_feature .* h_scale[i]),
        )
            d_inv_h = -dh .* inv_h .^ 2
            d_gram = A * Diagonal(d_inv_h) * transpose(normalized_A)
            d_rhs = A * (de .* inv_h .+ electronegativity .* d_inv_h)
            d_multipliers = gram \ (d_rhs - d_gram * multipliers)
            J[:, column] .= d_inv_h .* base .+
                            inv_h .* (transpose(normalized_A) * d_multipliers .- de)
        end
    end
    return solve.charges, J
end

function charge_model_save(::QEqCharges, state::QEqState, phi)
    e_coeff, h_coeff = qeq_coefficients(state, phi)
    return Dict{String, Any}(
        "parameter_names" => copy(state.parameter_names),
        "atom_indices" => copy(state.atom_indices),
        "molecule_groups" => deepcopy(state.molecule_groups),
        "molecule_group_counts" => [Float64.(counts) for counts in state.molecule_group_counts],
        "molecule_charge_targets" => Float64.(state.molecule_charge_targets),
        "base_electronegativity" => Float64.(state.base_electronegativity),
        "base_hardness" => Float64.(state.base_hardness),
        "electronegativity_coefficients" => Float64.(e_coeff),
        "log_hardness_coefficients" => Float64.(h_coeff),
    )
end

function charge_history_rows(::QEqCharges, state::QEqState, phi)
    e_coeff, h_coeff = qeq_coefficients(state, phi)
    solve = qeq_solve(state, phi)
    labels = string.(state.atom_indices)
    row(space, name, value) = (space=space, name=name, value=Float64(value))
    return vcat(
        row.(:qeq_coefficient, "electronegativity_coefficient_" .* state.charge_types, e_coeff),
        row.(:qeq_coefficient, "log_hardness_coefficient_" .* state.charge_types, h_coeff),
        row.(:qeq_atom, "electronegativity_atom_" .* labels, solve.electronegativity),
        row.(:qeq_atom, "hardness_atom_" .* labels, solve.hardness),
        row.(:qeq_atom, "charge_atom_" .* labels, solve.charges),
    )
end

"""
Latent names of several ensembles' charge models merged into one order: QEq's
electronegativity block, then its hardness block, each by charge-parameter name.
"""
merged_charge_latent_names(::ChargeModel, names) = stable_union_names(names)

function merged_charge_latent_names(::QEqCharges, names)
    qeq_key(name) = startswith(name, "qeq_e_") ?
        (0, "atom_" * chopprefix(name, "qeq_e_") * "_charge") :
        (1, "atom_" * chopprefix(name, "qeq_log_hardness_") * "_charge")
    return sort!(stable_union_names(names); by=qeq_key)
end
