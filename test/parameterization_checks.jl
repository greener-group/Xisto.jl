using LinearAlgebra
using Test

using Xisto
using Xisto: MultiLegParameterMap, atom_parameter_indices, charge_range,
    current_charge_state, initial_latent_params, injected_thermo_states, latent_jacobian,
    latent_parameter_map, latent_to_active_params, latent_to_full_params,
    molly_gradient_context, n_latents, parameter_names, parameter_regularization_components,
    parameter_training_context, qeq_atom_parameters, template_states, with_active_indices
include(joinpath(@__DIR__, "fixtures", "ethanol_hydration.jl"))

function synthetic_gradient_context(atom_range=1:5)
    atoms = [
        Atom(index=1, atom_type=1, mass=12.0u"g/mol", charge=-0.4,
             σ=0.22u"nm", ϵ=0.2u"kJ/mol"),
        Atom(index=2, atom_type=2, mass=14.0u"g/mol", charge=0.1,
             σ=0.38u"nm", ϵ=1.2u"kJ/mol"),
        Atom(index=3, atom_type=3, mass=35.0u"g/mol", charge=0.3,
             σ=0.62u"nm", ϵ=3.5u"kJ/mol"),
        Atom(index=4, atom_type=1, mass=12.0u"g/mol", charge=-0.4,
             σ=0.22u"nm", ϵ=0.2u"kJ/mol"),
        Atom(index=5, atom_type=4, mass=1.0u"g/mol", charge=-1.0,
             σ=1.0u"nm", ϵ=0.0u"kJ/mol"),
    ]
    atoms_data = [
        AtomData(atom_type="A", atom_name="A1", res_name="MOL", element="C"),
        AtomData(atom_type="B", atom_name="B1", res_name="MOL", element="N"),
        AtomData(atom_type="C", atom_name="C1", res_name="MOL", element="Cl"),
        AtomData(atom_type="A", atom_name="A2", res_name="ION", element="C"),
        AtomData(atom_type="Z", atom_name="Z1", res_name="ION", element="H"),
    ]
    molecules = [1, 1, 1, 2, 3][atom_range]
    sys = System(
        atoms=atoms[atom_range],
        atoms_data=atoms_data[atom_range],
        coords=[SVector(0.2i, 0.0, 0.0)u"nm" for i in eachindex(atom_range)],
        boundary=CubicBoundary(4.0u"nm"),
        topology=MolecularTopology(molecules, [count(==(m), molecules) for m in 1:maximum(molecules)]),
        pairwise_inters=(CoulombReactionField(dist_cutoff=1.0u"nm", use_neighbors=false),),
        force_units=u"kJ * mol^-1 * nm^-1",
        energy_units=u"kJ * mol^-1",
    )
    integrator = Langevin(
        dt=0.001u"ps",
        temperature=300.0u"K",
        friction=1.0u"ps^-1",
        coupling=nothing,
    )
    ctx = molly_gradient_context(
        [ThermoState(sys, integrator)];
        gradient_float_type=Float64,
    )
    atom_idxs = atom_parameter_indices(ctx.params, sys)
    return with_active_indices(ctx, vcat(atom_idxs.charge, atom_idxs.σ, atom_idxs.ϵ))
end

"""QEq on the charges of `atoms` and radius 0.05 on their σ and ϵ, except where ϵ is 0."""
function exact_training(ctx, atoms)
    idxs = atom_parameter_indices(ctx.params, first(ctx.thermo_states).system)
    names = parameter_names(ctx)
    lj_atoms = filter(i -> !iszero(ctx.params[idxs.ϵ[i]]), atoms)
    bounded = Dict(names[j] => 0.05 for i in lj_atoms for j in (idxs.σ[i], idxs.ϵ[i]))
    return FitParameters(bounds=bounded,
                         charges=QEqCharges(select=unique(names[idxs.charge[atoms]]), radius=0.05),
                         regularization=RegularizationSettings())
end

@testset "latent parameter map and its chain rule" begin
    ctx = synthetic_gradient_context()
    training = exact_training(ctx, 1:5)
    map = latent_parameter_map(ctx, training)
    phi = initial_latent_params(map)
    @test latent_to_active_params(map, phi) ≈ map.base_active_params

    # Far from the start the bounded parameters stay within their bounds and every molecule
    #   keeps its total charge.
    shifted = latent_to_active_params(map, phi .+ range(-80, stop=80, length=n_latents(map)))
    @test all((map.bounded_lower .<= shifted[map.bounded_positions]) .&
              (shifted[map.bounded_positions] .<= map.bounded_upper))
    qeq = map.charge_state
    for (group, counts, target) in zip(qeq.molecule_groups, qeq.molecule_group_counts,
                                       qeq.molecule_charge_targets)
        @test dot(counts, shifted[map.charge_positions[group]]) ≈ target atol=1e-12
    end

    # The Jacobian and the regularisation gradient against central differences.
    phi_mid = phi .+ range(-0.5, stop=0.5, length=n_latents(map))
    J = latent_jacobian(map, phi_mid)
    regularization(p) = let components = parameter_regularization_components(map, p)
        (sum(c.loss for c in components), sum(c.gradient for c in components))
    end
    loss, gradient = regularization(phi_mid)
    @test loss > 0
    for i in eachindex(phi_mid)
        step = zeros(length(phi_mid))
        step[i] = 1e-6
        numeric = (latent_to_active_params(map, phi_mid .+ step) .-
                   latent_to_active_params(map, phi_mid .- step)) ./ 2e-6
        @test J[:, i] ≈ numeric rtol=1e-5 atol=1e-6
        numeric_loss = (first(regularization(phi_mid .+ step)) -
                        first(regularization(phi_mid .- step))) / 2e-6
        @test gradient[i] ≈ numeric_loss rtol=1e-5 atol=1e-8
    end

    # Two legs, the second without atom 5 (molecule 3): at any latents the parameters both
    #   legs have take the same values in both.
    leg_map(states) = latent_parameter_map(first(parameter_training_context(
        (; state_space=(; thermo_states=states)), training)), training)
    alpha_map = leg_map(ctx.thermo_states)
    beta_map = leg_map(synthetic_gradient_context(1:4).thermo_states)
    multi_map = MultiLegParameterMap((:alpha, :beta),
                                     Dict(:alpha => alpha_map, :beta => beta_map))
    phi_multi = initial_latent_params(multi_map) .+
                range(-0.5, stop=0.5, length=n_latents(multi_map))
    alpha_params = latent_to_full_params(multi_map, :alpha, phi_multi)
    beta_params = latent_to_full_params(multi_map, :beta, phi_multi)
    @test !isempty(beta_map.active_names)
    @test all(name -> alpha_params[name] ≈ beta_params[name], beta_map.active_names)
end

# A fresh epoch rebuilds the latent map on the states with the proposed parameters, from the
#   charge state persisted at the end of the last epoch: it starts at those parameters, keeps
#   the QEq atom parameters, and centres every bound on the new values.
@testset "a fresh epoch's latent map continues from the persisted charge state" begin
    ff = ethanol_force_field()
    ensemble = ethanol_ensemble(ethanol_thermo_states(ff, :solvated; array_type=Array),
                                :solvated)
    training_context(states) = first(parameter_training_context(
        (; state_space=(; thermo_states=states)), ETHANOL_PARAMETERS;
        ff, gradient_float_type=Float64))
    map = latent_parameter_map(training_context(template_states(ensemble)), ETHANOL_PARAMETERS)
    phi = initial_latent_params(map) .+ range(-0.1, stop=0.1, length=n_latents(map))
    states, _ = injected_thermo_states(
        ensemble, latent_to_full_params(map, phi); parameter_names=map.active_names)
    updated_map = latent_parameter_map(training_context(states), ETHANOL_PARAMETERS;
                                       charge_state=current_charge_state(map, phi))
    updated_phi = initial_latent_params(updated_map)
    updated_active = latent_to_active_params(updated_map, updated_phi)
    @test updated_map.active_names == map.active_names
    @test updated_active ≈ latent_to_active_params(map, phi) rtol=1e-5
    @test !isapprox(updated_active, map.base_active_params; rtol=1e-5)

    qeq(m, p) = qeq_atom_parameters(m.charge_state, p[charge_range(m)])
    e, h = qeq(updated_map, updated_phi)
    old_e, old_h = qeq(map, phi)
    @test e ≈ old_e
    @test h ≈ old_h
    n = n_latents(updated_map)
    (low_e, low_h), (high_e, high_h) = qeq(updated_map, fill(-100.0, n)),
                                       qeq(updated_map, fill(100.0, n))
    @test (low_e .+ high_e) ./ 2 ≈ e
    @test (low_h .+ high_h) ./ 2 ≈ h
    @test (updated_map.bounded_lower .+ updated_map.bounded_upper) ./ 2 ≈
          updated_active[updated_map.bounded_positions]
end
