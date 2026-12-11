using LinearAlgebra
using Test
using TOML

using Molly
using Xisto
using Xisto: ChargeSetup, MultiLegParameterMap,
    charge_model_eval, charge_model_init, charge_model_save, charge_range, charge_setup,
    fit_parameter_selection, initial_latent_params, latent_jacobian, latent_parameter_map,
    latent_to_active_params, leg_parameter_selection, molly_gradient_context, n_latents,
    parameter_families, parameter_names, parameter_regularization_components,
    qeq_coefficients

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FF_DIR = joinpath(DATA_DIR, "force_fields")
const FF = MolecularForceField(
    joinpath(FF_DIR, "testing", "ethanol_garnet.xml");
    custom_residue_templates=joinpath(FF_DIR, "testing", "ethanol_garnet_residues.xml"),
    float_type=Float64)
const INTEGRATOR = Langevin(dt=0.001u"ps", temperature=300.0u"K", friction=1.0u"ps^-1")

ethanol_system(pdb) = System(joinpath(DATA_DIR, pdb), FF; grad_safe=true, center_coords=false)
context_of(sys) = molly_gradient_context([ThermoState(sys, INTEGRATOR)])

const VACUUM = ethanol_system("ethanol_vac.pdb")
const SOLVATED = ethanol_system("ethanol_solv.pdb")
const VACUUM_CTX = context_of(VACUUM)
const SOLVATED_CTX = context_of(SOLVATED)

# A user interaction type with one parameter, `inter_TOY_k`, and no energy.
struct ToyPair{T} <: Molly.PairwiseInteraction
    k::T
end
Molly.parameter_prefix(::ToyPair) = "inter_TOY_"
Molly.parameter_fields(::Type{<:ToyPair}) = ((:k, "k"),)
Molly.use_neighbors(::ToyPair) = true
Molly.force(::ToyPair, dr, args...) = zero(dr)
Molly.potential_energy(::ToyPair, dr, args...) = zero(eltype(dr))

# The same without a family method, and a ToyPair-like type with the family `:toy`
struct PlainToyPair{T} <: Molly.PairwiseInteraction
    k::T
end
Molly.parameter_prefix(::PlainToyPair) = "inter_PLAIN_"
Molly.parameter_fields(::Type{<:PlainToyPair}) = ((:k, "k"),)
Molly.use_neighbors(::PlainToyPair) = true
Molly.force(::PlainToyPair, dr, args...) = zero(dr)
Molly.potential_energy(::PlainToyPair, dr, args...) = zero(eltype(dr))

Xisto.parameter_family(::Type{<:ToyPair}, ::Symbol) = :toy

with_pairwise(sys, inters...) = System(sys; pairwise_inters=(sys.pairwise_inters..., inters...))

const BOUNDED = ["atom_C1_σ", "atom_O1_ϵ", "atom_H1_σ", "inter_DEXP_alpha", "inter_DEXP_beta",
                 "inter_HB_C1/C2_k"]
const CHARGES = ["atom_O1_charge", "atom_C1_charge", "atom_H6_charge", "atom_C2_charge"]

map_summary(map) = (map.active_indices, map.active_names, map.latent_names,
                    initial_latent_params(map))

@testset "selection order does not depend on how it is written" begin
    forms = [
        FitParameters(bounds=Dict(name => 0.1 for name in BOUNDED),
                      charges=QEqCharges(select=CHARGES, radius=0.1)),
        FitParameters(bounds=[name => 0.1 for name in reverse(BOUNDED)],
                      charges=QEqCharges(select=reverse(CHARGES), radius=0.1)),
        FitParameters(bounds=[r"^atom_(C1|H1)_σ$" => 0.1, r"^inter_DEXP_(beta|alpha)$" => 0.1,
                              "atom_O1_ϵ" => 0.1, r"^inter_HB_C1/C2_k$" => 0.1],
                      charges=QEqCharges(select=r"^atom_(C1|C2|O1|H6)_charge$", radius=0.1)),
        FitParameters(bounds=Dict{Any,Float64}(r"^atom_(H1|C1)_σ$" => 0.1,
                                               r"^atom_O1_ϵ$" => 0.1,
                                               r"^inter_(DEXP_(alpha|beta)|HB_C1/C2_k)$" => 0.1),
                      charges=QEqCharges(select=[r"^atom_C[12]_charge$", "atom_H6_charge",
                                                 r"^atom_O1_charge$"], radius=0.1)),
    ]
    for ctx in (VACUUM_CTX, SOLVATED_CTX)
        summaries = [map_summary(latent_parameter_map(ctx, fit)) for fit in forms]
        @test all(==(first(summaries)), summaries)
        active_indices, active_names, latent_names, _ = first(summaries)
        @test active_names == sort(vcat(BOUNDED, CHARGES))
        @test issorted(active_indices)
        charge_types = ["C1", "C2", "H6", "O1"]
        @test latent_names == vcat("qeq_e_" .* charge_types,
                                   "qeq_log_hardness_" .* charge_types, sort(BOUNDED))
        @test all(==(leg_parameter_selection(first(forms), ctx).active_indices),
                  [leg_parameter_selection(fit, ctx).active_indices for fit in forms])
    end
    # Over several legs, also independent of the leg order
    multi(fit, legs) = MultiLegParameterMap(
        keys(legs), Dict(leg => latent_parameter_map(ctx, fit) for (leg, ctx) in pairs(legs)))
    legs = (vacuum=VACUUM_CTX, solvated=SOLVATED_CTX)
    reversed = (solvated=SOLVATED_CTX, vacuum=VACUUM_CTX)
    reference = multi(first(forms), legs)
    for fit in forms, order in (legs, reversed)
        map = multi(fit, order)
        @test map.active_names == reference.active_names
        @test map.latent_names == reference.latent_names
        @test initial_latent_params(map) == initial_latent_params(reference)
    end
end

@testset "selection errors" begin
    legs = (vacuum=VACUUM_CTX, solvated=SOLVATED_CTX)
    message(f) = try
        f()
        ""
    catch err
        err isa ArgumentError || rethrow()
        sprint(showerror, err)
    end
    select(; kwargs...) = fit_parameter_selection(FitParameters(; kwargs...), legs)
    @test occursin("atom_XX_σ", message(() -> select(bounds=Dict("atom_XX_σ" => 0.1))))
    @test occursin("matches no parameter",
                   message(() -> select(bounds=Dict(r"^nothing_" => 0.1))))
    @test occursin("two bounds keys", message(() -> select(
        bounds=["atom_C1_σ" => 0.1, r"^atom_C1_[σϵ]$" => 0.1])))
    @test occursin("charges are trained only through a charge model",
                   message(() -> select(bounds=Dict("atom_O1_charge" => 0.1))))
    @test occursin("atom_C1_charge", message(() -> select(bounds=Dict(r"^atom_C1_" => 0.1))))
    @test occursin("not a charge parameter", message(() -> select(
        charges=QEqCharges(select=["atom_O1_charge", "atom_O1_σ"]))))
    @test occursin("matches no parameter", message(() -> select(
        charges=QEqCharges(select=r"^atom_none_"))))
    # Present in one leg only: selected there, contributes nothing to the other
    water_names = setdiff(filter(endswith("_charge"), parameter_names(SOLVATED_CTX)),
                          parameter_names(VACUUM_CTX))
    @test sort(water_names) == ["atom_H7_charge", "atom_H8_charge", "atom_O2_charge"]
    water_fit = FitParameters(charges=QEqCharges(select=water_names))
    @test fit_parameter_selection(water_fit, legs).charges == sort(water_names)
    @test isempty(leg_parameter_selection(water_fit, VACUUM_CTX).active_indices)
    @test n_latents(latent_parameter_map(VACUUM_CTX, water_fit)) == 0
end

@testset "relative and absolute bounds" begin
    ctx = VACUUM_CTX
    bond = "inter_HB_C1/C2_r0"
    value = ctx.params[bond]
    map = latent_parameter_map(ctx, FitParameters(
        bounds=Dict(bond => (value - 0.01, value + 0.02), "inter_HB_C1/C2_k" => 0.1)))
    @test map.active_names == ["inter_HB_C1/C2_k", bond]
    @test (map.bounded_lower[2], map.bounded_upper[2]) == (value - 0.01, value + 0.02)
    k = ctx.params["inter_HB_C1/C2_k"]
    @test (map.bounded_lower[1], map.bounded_upper[1]) == (0.9k, 1.1k) ||
          all(isapprox.((map.bounded_lower[1], map.bounded_upper[1]), (0.9k, 1.1k)))
    @test latent_to_active_params(map, initial_latent_params(map)) ≈ [k, value]
    # A zero-valued parameter needs an absolute interval
    zero_name = first(name for name in parameter_names(ctx)
                      if startswith(name, "inter_PT_") && iszero(ctx.params[name]))
    @test_throws ArgumentError latent_parameter_map(
        ctx, FitParameters(bounds=Dict(zero_name => 0.1)))
    zero_map = latent_parameter_map(ctx, FitParameters(bounds=Dict(zero_name => (-0.5, 0.5))))
    @test latent_to_active_params(zero_map, initial_latent_params(zero_map)) ≈ [0.0] atol=1e-15
    @test_throws ArgumentError latent_parameter_map(
        ctx, FitParameters(bounds=Dict(bond => (value + 0.01, value + 0.02))))
end

@testset "families from Molly metadata" begin
    families = parameter_families([VACUUM])
    @test families["atom_C1_σ"] == :lj_sigma
    @test families["atom_C1_ϵ"] == :lj_epsilon
    @test families["atom_C1_charge"] == :charge
    @test families["inter_DEXP_alpha"] == families["inter_DEXP_beta"] == :positive
    @test families["inter_DEXP_weight_14"] == :fallback
    @test families["inter_CO_solvent_dielectric"] == :fallback
    @test families["inter_HB_C1/C2_k"] == families["inter_HA_C1/C2/O1_θ0"] == :bonded
    @test families["inter_PT_C1/C2/O1/H6_phase_1"] == families["inter_PT_C1/C2/O1/H6_k_1"] ==
          :bonded
    @test !haskey(families, "atom_C1_mass") || families["atom_C1_mass"] == :fallback
end

@testset "user interaction family and regularization term" begin
    sys = with_pairwise(VACUUM, ToyPair(2.0), PlainToyPair(3.0))
    ctx = context_of(sys)
    @test parameter_families([sys])["inter_TOY_k"] == :toy
    @test parameter_families([sys])["inter_PLAIN_k"] == :fallback
    toy_term = RegularizationTerm(:absolute_l2; lambda=4.0, scale=0.5)
    fit = FitParameters(
        bounds=Dict("inter_TOY_k" => 0.1, "inter_PLAIN_k" => 0.1, "atom_C1_σ" => 0.1),
        regularization=RegularizationSettings(terms=Dict(:toy => toy_term)))
    map = latent_parameter_map(ctx, fit)
    @test map.active_names == ["atom_C1_σ", "inter_PLAIN_k", "inter_TOY_k"]
    @test map.families == [:lj_sigma, :fallback, :toy]
    phi = initial_latent_params(map) .+ [0.0, 0.0, 0.5]
    components = parameter_regularization_components(map, phi)
    # Built-in families first, then user families by name, then the fallback
    @test getproperty.(components, :name) ==
          [:regularization_lj_sigma, :regularization_toy, :regularization_fallback]
    k = latent_to_active_params(map, phi)[3]
    toy = only(filter(c -> c.name == :regularization_toy, components))
    @test toy.loss ≈ 4.0 * abs2((k - 2.0) / 0.5) / 2
    @test toy.gradient ≈ latent_jacobian(map, phi)' * [0.0, 0.0, 4.0 * (k - 2.0) / 0.25]
    # Without a term the family uses `fallback`
    fallback = RegularizationTerm(:absolute_l2; lambda=3.0, scale=0.25)
    fallback_map = latent_parameter_map(ctx, FitParameters(
        bounds=Dict("inter_TOY_k" => 0.1), regularization=RegularizationSettings(; fallback)))
    fallback_component = only(parameter_regularization_components(fallback_map, phi[3:3]))
    @test fallback_component.name == :regularization_toy
    @test fallback_component.loss ≈ 3.0 * abs2((k - 2.0) / 0.25) / 2
end

@testset "prefix collisions" begin
    # Two interactions forming the same parameter keys are refused.
    for extra in (Coulomb(use_neighbors=true),
                  CoulombReactionField(dist_cutoff=1.0u"nm", use_neighbors=true))
        @test_throws ArgumentError FFParameterSet(with_pairwise(VACUUM, extra))
        @test_throws ArgumentError context_of(with_pairwise(VACUUM, extra))
    end
    # Distinct prefixes and shared specific-interaction keys are not collisions
    @test FFParameterSet(with_pairwise(VACUUM, ToyPair(1.0))) isa FFParameterSet
    @test Xisto.check_parameter_key_collisions(SOLVATED) === SOLVATED
end

@testset "QEq charge model" begin
    ctx = SOLVATED_CTX
    names = filter(name -> endswith(name, "_charge"), parameter_names(ctx))
    setup = charge_setup(ctx, names)
    model = QEqCharges(select=names, radius=0.1)
    state, latent_names, phi0 = charge_model_init(model, setup, nothing)
    @test latent_names[1:length(names)] ==
          "qeq_e_" .* chopsuffix.(chopprefix.(names, "atom_"), "_charge")
    charges, J = charge_model_eval(model, state, phi0)
    @test charges ≈ setup.values atol=1e-12
    phi = phi0 .+ range(-0.4, 0.4; length=length(phi0))
    charges, J = charge_model_eval(model, state, phi)
    numeric = similar(J)
    for k in eachindex(phi)
        step = zeros(length(phi))
        step[k] = 1e-6
        numeric[:, k] = (first(charge_model_eval(model, state, phi .+ step)) -
                         first(charge_model_eval(model, state, phi .- step))) / 2e-6
    end
    @test J ≈ numeric rtol=1e-6 atol=1e-9
    # Molecular totals are kept: ethanol and every water stay neutral
    total(q) = sum(q[i] * length(setup.atoms[i]) for i in eachindex(q))
    @test total(charges) ≈ total(setup.values) atol=1e-10

    # The saved state is plain data and survives a TOML round trip exactly
    saved = charge_model_save(model, state, phi)
    path = tempname()
    open(io -> TOML.print(io, saved), path, "w")
    reloaded = TOML.parsefile(path)
    from_memory = charge_model_init(model, setup, saved)
    from_toml = charge_model_init(model, setup, reloaded)
    for field in fieldnames(typeof(state))
        @test getfield(first(from_memory), field) == getfield(first(from_toml), field)
    end
    @test from_memory[3] == from_toml[3]
    # Re-centring the bounds round-trips the coefficients through the sigmoid (ulp level)
    @test all(isapprox.(qeq_coefficients(first(from_memory), from_memory[3]),
                        qeq_coefficients(state, phi); rtol=1e-12, atol=1e-15))
    @test_throws ArgumentError charge_model_init(
        model, setup, merge(saved, Dict("parameter_names" => reverse(names))))
end

@testset "QEq on a charge type spanning several atom types" begin
    # Molly's charge types: the two methyl hydrogen types share one charge parameter
    data = map(VACUUM.atoms_data) do d
        d.atom_type in ("H1", "H2", "H3") ?
            AtomData(atom_type=d.atom_type, atom_name=d.atom_name, res_number=d.res_number,
                     res_name=d.res_name, chain_id=d.chain_id, element=d.element,
                     hetero_atom=d.hetero_atom, charge_type="HC") : d
    end
    q = VACUUM.atoms[findfirst(d -> d.atom_type == "H1", VACUUM.atoms_data)].charge
    atoms = map(VACUUM.atoms, data) do a, d
        d.charge_type == "HC" ? Atom(a.index, a.atom_type, a.mass, q, a.σ, a.ϵ, a.λ,
                                     a.alch_role) : a
    end
    sys = System(VACUUM; atoms, atoms_data=data)
    ctx = context_of(sys)
    @test "atom_HC_charge" in parameter_names(ctx)
    fit = FitParameters(charges=QEqCharges(select=r"^atom_(HC|C1)_charge$"))
    charge_map = latent_parameter_map(ctx, fit)
    @test charge_map.latent_names == ["qeq_e_C1", "qeq_e_HC", "qeq_log_hardness_C1",
                               "qeq_log_hardness_HC"]
    setup = charge_setup(ctx, ["atom_C1_charge", "atom_HC_charge"])
    @test length(setup.atoms[2]) == 3
    @test latent_to_active_params(charge_map, initial_latent_params(charge_map)) ≈
          [ctx.params["atom_C1_charge"], ctx.params["atom_HC_charge"]]
end

# A user charge model: each selected charge shifted by its own latent.
struct ShiftCharges <: Xisto.ChargeModel
    select::Vector{String}
    offset::Float64
end
Xisto.charge_model_init(model::ShiftCharges, setup::ChargeSetup, saved) =
    (setup, "shift_" .* setup.parameter_names, fill(model.offset, length(setup.values)))
Xisto.charge_model_eval(::ShiftCharges, setup, phi) =
    (setup.values .+ phi, Matrix(1.0I, length(phi), length(phi)))
Xisto.charge_model_save(::ShiftCharges, setup, phi) =
    Dict{String,Any}("shift" => collect(Float64, phi))

@testset "user charge model" begin
    ctx = VACUUM_CTX
    names = ["atom_C1_charge", "atom_O1_charge"]
    fit = FitParameters(charges=ShiftCharges(names, 0.0), bounds=Dict("atom_O1_σ" => 0.1))
    map = latent_parameter_map(ctx, fit)
    @test map.latent_names == ["shift_atom_C1_charge", "shift_atom_O1_charge", "atom_O1_σ"]
    phi = initial_latent_params(map) .+ [0.1, -0.2, 0.0]
    active = latent_to_active_params(map, phi)
    @test active[map.charge_positions] ≈ [ctx.params[name] for name in names] .+ [0.1, -0.2]
    @test latent_jacobian(map, phi)[map.charge_positions, charge_range(map)] == I(2)
    @test Xisto.current_charge_state(map, phi) == Dict("shift" => [0.1, -0.2])
    # The model must reproduce the current charges at its initial latents
    @test_throws ArgumentError latent_parameter_map(
        ctx, FitParameters(charges=ShiftCharges(names, 0.5)))
    @test_throws ArgumentError latent_parameter_map(
        ctx, FitParameters(charges=ShiftCharges(["atom_O1_σ"], 0.0)))
end
