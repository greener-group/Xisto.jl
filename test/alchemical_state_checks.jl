using Test

using Xisto
using Xisto: cpu_unitless_system
include(joinpath(@__DIR__, "fixtures", "ethanol_hydration.jl"))

const CHECK_LAMBDAS = FT.((1.0, 0.75, 0.5, 0.25, 0.0))
const UNCHANGED_RTOL = 1e-10

# The replay evaluates the λ states of a decoupling leg through Molly's alchemical
# partition (the shared part once per frame): every state's reduced potential and its
# gradient must equal the whole system's, with the reaction field and with PME (whose
# reciprocal sum and Ewald exclusions, with charges that vary between the states, the
# partition keeps in every state's part), with and without the per-frame neighbour cache.
function partition_replay_checks(states)
    ctx = Xisto.molly_gradient_context(states)
    @test !isnothing(ctx.partition)
    whole = Xisto.MollyGradientContext(ctx; partition=nothing)
    targets = collect(eachindex(states))
    groups = Xisto.mbar_hamiltonian_groups(ctx, targets)
    template = ctx.thermo_states[1].system
    # Two geometries: the template, and the template with small displacements.
    shifted = [c .+ 0.01 .* SVector(sin(i), sin(2i), sin(3i))
               for (i, c) in pairs(template.coords)]
    for coords in (template.coords, shifted)
        # A one-frame replay cache that keeps its neighbour lists.
        cached = Xisto.TSSReplayCache([nothing], [(coords, template.boundary)], [[1]],
                                         Vector{Any}(nothing, 1))
        expected = Xisto.candidate_geometry_mbar_reduced_potentials(
            whole, coords, template.boundary, targets, ctx.params, groups)
        G_whole = [zeros(1, length(ctx.active_indices)) for _ in targets]
        Xisto.geometry_mbar_gradient_rows!(G_whole, 1, whole, coords, template.boundary,
                                              targets, ctx.params, groups)
        for frame in (nothing, (cached, 1), (cached, 1))   # build, fill the cache, reuse it
            u = Xisto.candidate_geometry_mbar_reduced_potentials(
                ctx, coords, template.boundary, targets, ctx.params, groups; frame)
            @test isapprox(u, expected; rtol=1e-11)
            G = [zeros(1, length(ctx.active_indices)) for _ in targets]
            Xisto.geometry_mbar_gradient_rows!(G, 1, ctx, coords, template.boundary,
                                                  targets, ctx.params, groups; frame)
            for (g, g_whole) in zip(G, G_whole)
                @test isapprox(g, g_whole; rtol=1e-10, atol=1e-12 * maximum(abs, g_whole))
            end
        end
    end
end

@testset "alchemical partition reproduces the whole-system replay" begin
    ff = ethanol_force_field()
    rf_base = base_tss_system(SOLVATED_PDB, Array; ff, float_type=FT)
    integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                    is_vacuum=false, rf_base.boundary)
    partition_replay_checks(alchemical_tss_states(rf_base, ETHANOL_ATOMS, integrator, Array;
                                                  lambda_schedule=collect(CHECK_LAMBDAS)))
    pme_base = base_tss_system(SOLVATED_PDB, Array; ff, float_type=FT,
                               nonbonded_method=SetupPME())
    partition_replay_checks(alchemical_tss_states(pme_base, ETHANOL_ATOMS, integrator, Array;
                                                  lambda_schedule=collect(CHECK_LAMBDAS)))
end

# The λ builder with PME. Each state is the base PME system with the solute's
#   charges scaled by the electrostatic coupling c = max(2λ − 1, 0), in the mesh, the
#   real-space pairs and the Ewald exclusions alike, and with the sterics of the reaction-field
#   states: it equals the base system with those charges (built independently of Molly's
#   alchemical code), and the states Molly's `AbsoluteFESystem` builds with the same
#   scheduler (whose λ runs the other way). Ethanol has intramolecular pairs, scaled by c²
#   (by c with the reaction field); the rigid water has none.
@testset "PME λ states" begin
    function energy(sys)
        s = sys.energy_units == NoUnits ? sys : cpu_unitless_system(sys, Float64)
        return potential_energy(s, find_neighbors(s; n_threads=1); n_threads=1)
    end
    coupling(λ) = max(2 * Float64(λ) - 1, 0)
    # The base system (as the Float64 copy) with the solute's charges times `q` and ϵ times `ϵ`
    function scaled_base(base, solute; q, ϵ=1)
        base64 = cpu_unitless_system(base, Float64)
        atoms = [i in solute ? Atom(a.index, a.atom_type, a.mass, q * a.charge, a.σ, ϵ * a.ϵ,
                                    a.λ, a.alch_role) : a
                 for (i, a) in pairs(from_device(base64.atoms))]
        return System(base64; atoms)
    end
    λs = collect(CHECK_LAMBDAS)
    water_ff = MolecularForceField(joinpath(INPUT_DIR, "ffields", "water_garnet.xml");
        float_type=FT, units=true,
        custom_residue_templates=joinpath(INPUT_DIR, "ffields", "water_residues_garnet.xml"))
    water_pdb = joinpath(INPUT_DIR, "structures", "water_garnet.pdb")
    cases = (
        water=(ff=water_ff, pdb=water_pdb, solute=1:3, constraints=:none,
               rf=SetupCoulombReactionField(solvent_dielectric=FT(78.3))),
        ethanol=(ff=ethanol_force_field(), pdb=SOLVATED_PDB, solute=ETHANOL_ATOMS,
                 constraints=:hbonds, rf=SetupCoulombReactionField()),
    )
    for (name, case) in pairs(cases)
        base = base_tss_system(case.pdb, Array; case.ff, float_type=FT, case.constraints,
                               nonbonded_method=SetupPME())
        integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                        is_vacuum=false, base.boundary)
        states = alchemical_tss_states(base, case.solute, integrator, Array;
                                       lambda_schedule=λs)
        rf_base = base_tss_system(case.pdb, Array; case.ff, float_type=FT, case.constraints,
                                  nonbonded_method=case.rf)
        rf_states = alchemical_tss_states(rf_base, case.solute, integrator, Array;
                                          lambda_schedule=λs)
        E = energy.(getfield.(states, :system))
        @test isapprox(first(E), energy(base); rtol=UNCHANGED_RTOL)
        for (λ, e) in zip(λs, E)
            λ >= 0.5 || continue
            @test isapprox(e, energy(scaled_base(base, case.solute; q=coupling(λ)));
                           rtol=UNCHANGED_RTOL)
        end
        # Below λ = 0.5 the solute has no charges: the states differ from the reaction-field
        #   ones by the electrostatics of the rest only, so their sterics are the same.
        E_rf = energy.(getfield.(rf_states, :system))
        uncharged = findall(<=(0.5), λs)
        offsets = E[uncharged] .- E_rf[uncharged]
        @test all(o -> isapprox(o, first(offsets); atol=1e-10 * abs(first(E))), offsets)
        @test !isapprox(E[2] - E_rf[2], first(offsets); atol=1e-3)
        if name == :water
            @test isapprox(last(E), energy(scaled_base(base, case.solute; q=0, ϵ=0));
                           rtol=UNCHANGED_RTOL)
            for (λ, e) in zip(λs, E)
                reference = AbsoluteFESystem(base, FT(1 - λ), collect(case.solute);
                                             scheduler=ALCHEMICAL_SCHEDULER, coulomb_softcore=:scaled)
                @test isapprox(e, energy(reference); rtol=UNCHANGED_RTOL)
            end
        end
    end
end

# The λ builder on Lennard-Jones 12-6 sterics (the TIP3P-FB water): the Garnet
#   water box with its double exponential replaced by a Lennard-Jones on the same atoms.
#   At λ = 1 the states have the plain system's energy; at λ = 0 the decoupled water's
#   charges and sterics are gone (as in the system with its charges and ϵ set to zero);
#   the replay partition holds for the soft core. With a dispersion correction
#   each state carries it λ-scaled, pair by pair, as the soft core couples the pairs.
@testset "Lennard-Jones λ states" begin
    ff = MolecularForceField(joinpath(INPUT_DIR, "ffields", "water_garnet.xml");
        float_type=FT, units=true,
        custom_residue_templates=joinpath(INPUT_DIR, "ffields", "water_residues_garnet.xml"))
    dexp_base = base_tss_system(joinpath(INPUT_DIR, "structures", "water_garnet.pdb"), Array;
                                ff, float_type=FT, constraints=:none,
                                nonbonded_method=SetupCoulombReactionField(
                                    solvent_dielectric=FT(78.3)))
    dexp, coul = dexp_base.pairwise_inters
    lj = LennardJones(cutoff=dexp.cutoff, use_neighbors=dexp.use_neighbors,
                      shortcut=dexp.shortcut, σ_mixing=dexp.σ_mixing,
                      ϵ_mixing=dexp.ϵ_mixing, weight_special=dexp.weight_special)
    base = System(dexp_base; pairwise_inters=(lj, coul))
    water = 1:3
    integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                    is_vacuum=false, base.boundary)
    states = alchemical_tss_states(base, water, integrator, Array;
                                   lambda_schedule=collect(CHECK_LAMBDAS))
    energy(sys) = let s = cpu_unitless_system(sys, Float64)
        potential_energy(s, find_neighbors(s; n_threads=1); n_threads=1)
    end
    @test isapprox(energy(first(states).system), energy(base); rtol=UNCHANGED_RTOL)
    switched_off = [i in water ? Atom(a.index, a.atom_type, a.mass, zero(a.charge), a.σ,
                                      zero(a.ϵ), a.λ, a.alch_role) : a
                    for (i, a) in pairs(from_device(base.atoms))]
    @test isapprox(energy(last(states).system), energy(System(base; atoms=switched_off));
                   rtol=UNCHANGED_RTOL)
    partition_replay_checks(states)

    # The dispersion correction. Molly's correction of the pairs i ≤ j (self pairs
    #   included) with weights w among n atoms at volume V is
    #   8π n²/V (⟨w ϵσ¹²⟩/(9r_c⁹) − ⟨w ϵσ⁶⟩/(3r_c³)), the means over n(n+1)/2 pairs.
    #   In a λ state a pair of the water with the liquid has the weight of the steric
    #   coupling s = min(2λ, 1) of the water's atoms (the scheduler's), its own pairs keep
    #   weight 1 (`intraLJ=true`), and n = N − (1 − s)·3: λ = 1 is the plain correction and
    #   λ = 0 the correction of the liquid without the water plus the water's own pairs.
    atoms = from_device(base.atoms)
    @test (lj.σ_mixing, lj.ϵ_mixing) == (Molly.LorentzMixing(), Molly.GeometricMixing())
    dc = LJDispersionCorrection(atoms, lj.cutoff.dist_cutoff, lj.σ_mixing, lj.ϵ_mixing)
    corrected = System(base; general_inters=(dc,))
    corrected_states = alchemical_tss_states(corrected, water, integrator, Array;
                                             lambda_schedule=collect(CHECK_LAMBDAS))
    σs = Float64.(ustrip.(u"nm", getfield.(atoms, :σ)))
    ϵs = Float64.(ustrip.(u"kJ/mol", getfield.(atoms, :ϵ)))
    rc = Float64(ustrip(u"nm", lj.cutoff.dist_cutoff))
    V = Float64(ustrip(u"nm^3", volume(base.boundary)))
    function tail(weight, n)
        s6 = s12 = 0.0
        for i in eachindex(σs), j in 1:i
            w = weight(i, j)
            iszero(w) && continue
            σ, ϵ = (σs[i] + σs[j]) / 2, sqrt(ϵs[i] * ϵs[j])
            s6 += w * ϵ * σ^6
            s12 += w * ϵ * σ^12
        end
        n_pairs = n * (n + 1) / 2
        return 8π * n^2 / V * (s12 / n_pairs / (9rc^9) - s6 / n_pairs / (3rc^3))
    end
    N, n_water = length(atoms), length(water)
    coupling(λ) = min(2λ, 1)
    with_liquid(i, j) = (i in water) != (j in water)
    lambda_tail(s) = tail((i, j) -> with_liquid(i, j) ? s : 1.0, N - (1 - s) * n_water)
    # Each state's correction as its energy has it, at the system's volume.
    corrections = energy.(getfield.(corrected_states, :system)) .-
                  energy.(getfield.(states, :system))
    @test isapprox(first(corrections), energy(corrected) - energy(base); rtol=1e-6)
    for (λ, correction) in zip(CHECK_LAMBDAS, corrections)
        @test isapprox(correction, lambda_tail(coupling(λ)); rtol=1e-6)
    end
end

# The λ builder on the double exponential with its dispersion correction: each
#   state carries Molly's `DExpDispersionCorrectionλ` with the soft core's λ mixing and
#   scheduler, as part of its Hamiltonian. Its energy is the tail beyond the cutoff of the
#   state's own soft-core pair potential (the steric coupling times the potential with the
#   coupling-softened α and β), summed over the pairs of the box (self pairs included) and
#   normalised as Molly's plain correction: 2π N²/V Σ_pairs ∫_rc^∞ r² V_ij(r) dr / (N(N+1)/2).
#   So λ = 1 is the plain correction, and at λ = 0 only the decoupled water's pairs with the
#   liquid are gone (its own pairs stay coupled, `intraLJ=true`).
@testset "double exponential λ states with the dispersion correction" begin
    ff = MolecularForceField(joinpath(INPUT_DIR, "ffields", "water_garnet.xml");
        float_type=FT, units=true,
        custom_residue_templates=joinpath(INPUT_DIR, "ffields", "water_residues_garnet.xml"))
    box(dispersion_correction) = base_tss_system(
        joinpath(INPUT_DIR, "structures", "water_garnet.pdb"), Array; ff, float_type=FT,
        constraints=:none, nonbonded_method=SetupCoulombReactionField(
            solvent_dielectric=FT(78.3)), dispersion_correction)
    corrected, plain = box(true), box(false)
    water = 1:3
    integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                    is_vacuum=false, corrected.boundary)
    ladder(base) = alchemical_tss_states(base, water, integrator, Array;
                                         lambda_schedule=collect(CHECK_LAMBDAS))
    states, plain_states = ladder(corrected), ladder(plain)
    energy(sys) = let s = cpu_unitless_system(sys, Float64)
        potential_energy(s, find_neighbors(s; n_threads=1); n_threads=1)
    end
    corrections = energy.(getfield.(states, :system)) .- energy.(getfield.(plain_states, :system))
    @test isapprox(first(corrections), energy(corrected) - energy(plain); rtol=1e-6)
    for (ts, correction) in zip(states, corrections)
        s = cpu_unitless_system(ts.system, Float64)
        sc = first(s.pairwise_inters)
        tail_sc = DoubleExponentialSoftCore(cutoff=NoCutoff(), use_neighbors=false, α=sc.α,
            β=sc.β, shortcut=sc.shortcut, σ_mixing=sc.σ_mixing, ϵ_mixing=sc.ϵ_mixing,
            λ_mixing=sc.λ_mixing, scheduler=sc.scheduler, weight_special=sc.weight_special)
        atoms = s.atoms
        # Atoms with the same type and role have the same pair potentials.
        classes = Dict{Any,Vector{Int}}()
        for i in eachindex(atoms)
            push!(get!(classes, (i in water, atoms[i].atom_type), Int[]), i)
        end
        members = collect(values(classes))
        rc = sc.cutoff.dist_cutoff
        n_nodes = 6001                     # Simpson's rule on [r_c, r_c + 3 nm]
        rs = range(rc, rc + 3; length=n_nodes)
        weights = [i in (1, n_nodes) ? 1 : iseven(i) ? 4 : 2 for i in 1:n_nodes] .* step(rs) ./ 3
        pair_tail(i, j) = sum(weights[k] * r^2 * Molly.potential_energy(
            tail_sc, SVector(r, 0.0, 0.0), atoms[i], atoms[j], NoUnits) for (k, r) in pairs(rs))
        total = 0.0
        for a in eachindex(members), b in 1:a
            n_pairs = a == b ? length(members[a]) * (length(members[a]) + 1) / 2 :
                               length(members[a]) * length(members[b])
            total += n_pairs * pair_tail(first(members[a]), first(members[b]))
        end
        n = length(atoms)
        expected = 2π * n^2 / volume(s.boundary) * total / (n * (n + 1) / 2)
        @test isapprox(correction, expected; rtol=1e-6)
    end
    partition_replay_checks(states)
end
