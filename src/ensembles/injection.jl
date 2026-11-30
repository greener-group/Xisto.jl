"""Merge proposed parameters by name while preserving a fresh system's layout."""
function merged_parameter_values(target::FFParameterSet, source::FFParameterSet;
                                 parameter_names=collect(keys(source)))
    all(isfinite, values(source)) ||
        throw(ArgumentError("proposed parameters must be finite"))
    names = String.(collect(parameter_names))
    length(names) == length(unique(names)) ||
        throw(ArgumentError("parameter update names must be unique"))
    missing_source = setdiff(names, collect(keys(source)))
    isempty(missing_source) ||
        throw(ArgumentError("proposed parameters are missing $(missing_source)"))
    any(name -> endswith(name, "_mass"), names) &&
        throw(ArgumentError("atomic masses cannot be updated without rebuilding constraints"))
    missing_names = setdiff(names, collect(keys(target)))
    isempty(missing_names) ||
        throw(ArgumentError("fresh base system is missing parameters $(missing_names)"))
    merged = copy(target)
    for name in names
        merged[name] = source[name]
    end
    return merged
end

"""
Check that mass-dependent LINCS data agrees with the system atoms. SHAKE_RATTLE and SETTLE
cache no masses: they read them from the system at each step.
"""
function validate_constraint_masses(sys)
    inverse_masses = inv.(Float64.(ustrip.(getfield.(from_device(sys.atoms), :mass))))
    for constraint in sys.constraints
        constraint isa Molly.LINCS || continue
        cached = Float64.(from_device(constraint.lincs_data.invmass))
        all(isapprox.(cached, inverse_masses; rtol=1e-6, atol=1e-8)) ||
            throw(ArgumentError("LINCS cached masses differ from the system atom masses"))
    end
    return true
end

"""
Check that a parameter rebuild changed only the requested force-field values. A change of
constraint geometry also changes the constraints (the same constrained atoms) and the
coordinates (`with_constraint_geometry`).
"""
function validate_base_system_rebuild(base, rebuilt, expected::FFParameterSet)
    observed = FFParameterSet(rebuilt)
    collect(keys(observed)) == collect(keys(expected)) ||
        throw(ArgumentError("rebuilt system parameter layout differs from the base system"))
    all(isapprox.(values(observed), values(expected); rtol=1e-6, atol=1e-8)) ||
        throw(ArgumentError("rebuilt system parameters differ from the requested values"))
    typeof.((rebuilt.atoms, rebuilt.pairwise_inters, rebuilt.specific_inter_lists,
             rebuilt.general_inters)) ==
        typeof.((base.atoms, base.pairwise_inters, base.specific_inter_lists,
                 base.general_inters)) ||
        throw(ArgumentError("rebuilt system force-field structure differs from the base system"))

    base_masses = getfield.(from_device(base.atoms), :mass)
    rebuilt_masses = getfield.(from_device(rebuilt.atoms), :mass)
    rebuilt_masses == base_masses ||
        throw(ArgumentError("rebuilt system atomic masses differ from the base system"))
    rebuilt.masses == base.masses && rebuilt.total_mass == base.total_mass ||
        throw(ArgumentError("rebuilt system cached masses differ from the base system"))

    geometry = constraint_geometry_parameters(base)
    geometry_changed = any(name -> geometry[name] != expected[name], keys(geometry))
    preserved_fields = (
        :coords, :boundary, :velocities, :atoms_data, :topology, :constraints,
        :virtual_sites, :virtual_site_flags, :neighbor_finder, :loggers, :df,
        :force_units, :energy_units, :k, :data, :grad_safe, :launch_config,
    )
    geometry_changed && (preserved_fields = filter(∉((:coords, :constraints)), preserved_fields))
    all(name -> getfield(rebuilt, name) === getfield(base, name), preserved_fields) ||
        throw(ArgumentError("rebuilt system configuration differs from the base system"))
    constrained_atoms(sys) = (map(c -> c[1:2], constrained_geometry(sys).distances),
                              map(c -> c[1:3], constrained_geometry(sys).angles))
    !geometry_changed || (typeof(rebuilt.constraints) == typeof(base.constraints) &&
                          constrained_atoms(rebuilt) == constrained_atoms(base)) ||
        throw(ArgumentError("rebuilt system constraints differ from the base system's"))
    validate_constraint_masses(rebuilt)
    any(inter -> inter isa PME, values(base.general_inters)) &&
        validate_pme_system(rebuilt)
    return true
end

"""
Rebuild a fresh base system with only explicitly trainable parameters changed. The system
may have units and live on the GPU: Molly's parameter API injects in the units each field is
stored with, charges included, and refreshes the charge sums a fixed-charge PME caches.
"""
function rebuild_base_system_with_parameters(sys::System, parameters::FFParameterSet;
                                             parameter_names)
    target = FFParameterSet(sys)
    merged = merged_parameter_values(target, parameters; parameter_names)
    injected = Molly.inject_gradients(sys, merged, Molly.ParameterPlan(sys, merged))
    rebuilt = rebuild_system_like(
        sys;
        atoms=injected.atoms,
        pairwise_inters=injected.pairwise_inters,
        specific_inter_lists=injected.specific_inter_lists,
        general_inters=injected.general_inters,
    )
    rebuilt = with_constraint_geometry(rebuilt, merged)
    validate_base_system_rebuild(sys, rebuilt, merged)
    return rebuilt
end

"""
    with_constraint_geometry(sys, parameters)

`sys` at the constraint geometry of `parameters` (its constraint-geometry parameters,
`constraint_geometry_parameters`): the constraint algorithms rebuilt through Molly's
constructors at the new lengths and angles, and the coordinates mapped from the current
geometry by the constraint-geometry map (`ConstraintGeometryMap`), so that sampling starts
from configurations that satisfy the new constraints up to the old ones' residuals. `sys`
itself when the geometry does not change.
"""
function with_constraint_geometry(sys, parameters)
    cmap = ConstraintGeometryMap(sys)
    isnothing(cmap) && return sys
    values = coordinate_map_values(cmap, parameters)
    values == coordinate_map_reference(cmap) && return sys
    new = Dict(zip(coordinate_map_parameters(cmap), values))
    atoms_data = sys.atoms_data
    length_of(i, j, d) = get(new, constraint_bond_key(atoms_data, i, j), ustrip(d))
    angle(i, j, k, d_ij, d_jk, d_ik) = (
        get(new, constraint_angle_key(atoms_data, i, j, k),
            triangle_angle(Float64.(ustrip.((d_ij, d_jk, d_ik)))...)),
        length_of(i, j, d_ij), length_of(j, k, d_jk))
    coords = map_coordinates(cmap, from_device(sys.coords), sys.boundary, values)
    rebuilt = rebuild_system_like(
        sys; coords=to_device(coords, system_array_type(sys)),
        constraints=constraints_with_geometry(sys, length_of, angle))
    # Each angle reads back as injected (`record_injected_angle!`), changed or not
    for (i, j, k, d_ij, d_jk, d_ik) in constrained_geometry(rebuilt).angles
        θ_key = constraint_angle_key(atoms_data, i, j, k)
        haskey(new, θ_key) && record_injected_angle!(θ_key, (d_ij, d_jk, d_ik), new[θ_key])
    end
    return rebuilt
end

"""Check that rebuilt alchemical states contain the proposed parameters."""
function validate_thermo_state_parameters(thermo_states, parameters::FFParameterSet;
                                          parameter_names=collect(keys(parameters)))
    ctx = molly_gradient_context(thermo_states; gradient_float_type=Float64)
    observed = ctx.params
    names = String.(collect(parameter_names))
    missing_names = setdiff(names, collect(keys(observed)))
    isempty(missing_names) ||
        throw(ArgumentError("reconstructed alchemical states are missing parameters $(missing_names)"))
    mismatched = filter(
        name -> !isapprox(observed[name], parameters[name]; rtol=1e-6, atol=1e-8),
        names,
    )
    isempty(mismatched) ||
        throw(ArgumentError("reconstructed alchemical parameters differ for $(mismatched)"))
    return true
end
