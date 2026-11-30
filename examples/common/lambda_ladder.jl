# The λ ladder: the base systems, alchemical states and integrators of the solvated and
# vacuum legs that decouple one molecule. Example code, shared by the examples
# and `self_solvation.jl`; it stays example code until Molly's
# `AbsoluteFESystem` can replace it.
using Xisto
using Xisto: from_device, to_device
using Molly
using Unitful

"""
λ scheduler of every alchemical interaction. `intraLJ=true` keeps the sterics between solute
atoms on at every λ (steric decoupling); solute electrostatics, including solute–solute
pairs, are annihilated: with the reaction field or plain Coulomb the pair energy is scaled by
the λ coupling, with PME each solute charge is (so solute–solute pairs go as its square).
"""
const ALCHEMICAL_SCHEDULER = Molly.DefaultLambdaScheduler(intraLJ=true)

"""
Replace the steric interaction with its λ soft-core form: a double exponential with
`DoubleExponentialSoftCore`, a Lennard-Jones 12-6 with `LennardJonesSoftCoreGapsys` (the
soft core and `α` that Molly's `AbsoluteFESystem` uses by default).
"""
function alchemical_lj end

function alchemical_lj(dexp::DoubleExponential{C,T}) where {C, T}
    return DoubleExponentialSoftCore(
        cutoff=dexp.cutoff,
        use_neighbors=dexp.use_neighbors,
        α=T(dexp.α),
        β=T(dexp.β),
        shortcut=dexp.shortcut,
        σ_mixing=dexp.σ_mixing,
        ϵ_mixing=dexp.ϵ_mixing,
        λ_mixing=Molly.MinimumMixing(),
        scheduler=ALCHEMICAL_SCHEDULER,
        weight_special=dexp.weight_special,
    )
end

function alchemical_lj(lj::LennardJones{C,H,S,E,W}) where {C, H, S, E, W}
    return LennardJonesSoftCoreGapsys(
        cutoff=lj.cutoff,
        α=float(W)(0.85),
        use_neighbors=lj.use_neighbors,
        shortcut=lj.shortcut,
        σ_mixing=lj.σ_mixing,
        ϵ_mixing=lj.ϵ_mixing,
        λ_mixing=Molly.MinimumMixing(),
        scheduler=ALCHEMICAL_SCHEDULER,
        weight_special=lj.weight_special,
    )
end

"""Replace reaction-field Coulomb interactions with lambda-scaled Coulomb."""
function alchemical_coulomb(coul::CoulombReactionField)
    return Molly.CoulombReactionFieldScaled(
        dist_cutoff=coul.dist_cutoff,
        solvent_dielectric=coul.solvent_dielectric,
        solute_dielectric=coul.solute_dielectric,
        use_neighbors=coul.use_neighbors,
        scheduler=ALCHEMICAL_SCHEDULER,
        weight_special=coul.weight_special,
        coulomb_const=coul.coulomb_const,
    )
end

"""
Replace the real-space part of PME with its λ form: the pair energy with the charges the
scheduler scales, as the PME mesh and the Ewald exclusions scale them.
"""
function alchemical_coulomb(coul::CoulombEwald)
    return Molly.CoulombEwaldScaled(
        dist_cutoff=coul.dist_cutoff,
        error_tol=coul.error_tol,
        use_neighbors=coul.use_neighbors,
        scheduler=ALCHEMICAL_SCHEDULER,
        weight_special=coul.weight_special,
        coulomb_const=coul.coulomb_const,
        approximate_erfc=Molly.uses_approximate_erfc(coul),
    )
end

"""Replace vacuum Coulomb interactions with lambda-scaled Coulomb."""
function alchemical_coulomb(coul::Coulomb)
    return Molly.CoulombScaled(
        cutoff=coul.cutoff,
        use_neighbors=coul.use_neighbors,
        scheduler=ALCHEMICAL_SCHEDULER,
        weight_special=coul.weight_special,
        coulomb_const=coul.coulomb_const,
    )
end

"""
Return atoms with selected solute atoms assigned insertion role and lambda `λ`.
`λ` is stored in the atoms' own λ type, so the vector stays homogeneous.
"""
function alchemical_atoms(atoms, solute_indices, λ)
    return [
        a.index in solute_indices ?
        Atom(a.index, a.atom_type, a.mass, a.charge, a.σ, a.ϵ, oftype(a.λ, λ),
             Molly.InsertRole) :
        Atom(a.index, a.atom_type, a.mass, a.charge, a.σ, a.ϵ, a.λ, a.alch_role)
        for a in atoms
    ]
end

"""
    base_tss_system(pdb_file, AT; ff, float_type, is_vacuum=false, nonbonded_method=nothing,
                    constraints=:hbonds, rigid_water=true, dispersion_correction=nothing)

Load the physical system with force field `ff` before alchemical states are
built. Solvated systems use Molly's `nonbonded_method` setup object (default
`SetupCoulombReactionField()`) and have the long-range dispersion correction if
`dispersion_correction` (`nothing`: as the force field says; dispersion_correction.jl);
vacuum systems use `NoCutoff()` and disable nonbonded setup features that assume a finite
box (they have no correction). `constraints` and `rigid_water` are Molly's `System`
keywords, the same in both legs (LINCS for the constraints). `float_type` must be the float
type `ff` was loaded with.
"""
function base_tss_system(pdb_file, AT; ff, float_type, is_vacuum=false,
                         nonbonded_method=nothing, constraints=:hbonds, rigid_water=true,
                         dispersion_correction=nothing)
    if is_vacuum
        isnothing(nonbonded_method) ||
            throw(ArgumentError("vacuum systems do not accept a nonbonded method"))
        isnothing(dispersion_correction) || throw(ArgumentError(
            "vacuum systems have no dispersion correction to choose"))
        return System(
            pdb_file,
            ff;
            array_type=AT,
            boundary=CubicBoundary(float_type(Inf) * u"nm"),
            dist_cutoff=float_type(Inf) * u"nm",
            dist_buffer=float_type(0) * u"nm",
            neighbor_finder_type=DistanceNeighborFinder,
            nonbonded_method=NoCutoff(),
            constraints,
            rigid_water,
            hydrogen_mass=3,
            float_type,
            # The neighbor finder is kept so that bonded exclusions apply
            strictness=:nowarn,
        )
    end
    return System(
        pdb_file,
        isnothing(dispersion_correction) ? ff :
            dispersion_correction_force_field(ff, dispersion_correction);
        array_type=AT,
        nonbonded_method=something(nonbonded_method, SetupCoulombReactionField()),
        constraints,
        rigid_water,
        hydrogen_mass=3,
        float_type,
    )
end

base_solvated_system(pdb_file, AT; ff, float_type, nonbonded_method=nothing) =
    base_tss_system(pdb_file, AT; ff, float_type, is_vacuum=false, nonbonded_method)

"""
Build the `ThermoState`s used by the TSS state, one per λ in `lambda_schedule`, named `lambda_<λ>`.
Solvation runs DEXP or Lennard-Jones 12-6 sterics with reaction-field or PME (solvated) or
plain (vacuum) Coulomb only.

With PME each state has its own PME (Molly's scheme for a scheduler without two grids, as in
`AbsoluteFESystem`): the solute charges are scaled by the electrostatic coupling
c = max(2λ − 1, 0) of the scheduler in the mesh, the real-space pairs and the Ewald
exclusions alike, so each state is the base PME system with the solute's charges times c.
Solute–environment pairs go as c, as with the reaction field; solute–solute pairs (and the
solute's periodic images and self term) as c², where the reaction field scales them by c
(none for rigid water, whose pairs are all excluded). The end states are the same either
way: λ = 1 is the base system, λ ≤ 0.5 has no solute charges. The solute must be neutral
(to 0.01 e): a charged one would change the net charge of the box with λ (PME's
neutralising background), which needs finite-size corrections this builder does not make.

A long-range dispersion correction (`LJDispersionCorrection` with Lennard-Jones sterics,
`DExpDispersionCorrection` with the double exponential) becomes Molly's λ form
(`LJDispersionCorrectionλ`, `DExpDispersionCorrectionλ`) in each state, with the soft core's
λ mixing and scheduler: each pair's tail is that of the pair's soft-core term, so the
correction is part of each state's Hamiltonian. For Lennard-Jones the tail is scaled by the
steric coupling (linearly, as the soft core beyond its core radius); the double
exponential's soft core also softens its shape (α and β) with the coupling, at every
distance, and so does its tail. At λ = 1 it is the base system's correction. At λ = 0
the solute–environment pairs are gone: the correction is that of the environment atoms
alone plus the solute's own pairs (intramolecular and self pairs, which the plain
correction counts too). Those stay coupled as the solute's intramolecular sterics do
(`intraLJ=true`); they stand for the solute's interactions with its own periodic images
beyond the cutoff. Molly divides by the steric-coupling-weighted atom count, which moves
the correction by a relative O(n_solute/N²) beyond the linear pair weights.
"""
function alchemical_tss_states(sys_base, solute_indices, integrator, AT; lambda_schedule)
    lj = only(filter(inter -> inter isa Union{DoubleExponential, LennardJones},
                     sys_base.pairwise_inters))
    coul = only(filter(inter -> inter isa Union{CoulombReactionField, Coulomb, CoulombEwald},
                       sys_base.pairwise_inters))
    atoms_cpu = from_device(sys_base.atoms)
    if coul isa CoulombEwald
        net_charge = sum(atom -> atom.charge, atoms_cpu[solute_indices])
        # Force fields round their charges (Garnet ethanol, for instance: 1e-4 e)
        abs(net_charge) <= 0.01 || throw(ArgumentError(
            "PME decouples neutral molecules only, the solute's net charge is $(net_charge)"))
    end
    lj_sc = alchemical_lj(lj)
    coul_scaled = alchemical_coulomb(coul)
    # The Ewald exclusions get the alchemical scheduler, as in `AbsoluteFESystem` (Molly's
    #   default one scales charges the same way today, but only by its own internals)
    specific_inter_lists = map(Tuple(sys_base.specific_inter_lists)) do list
        list isa InteractionList2Atoms && list.data isa Molly.EwaldExclusionData || return deepcopy(list)
        d = list.data
        return InteractionList2Atoms(deepcopy(list.is), deepcopy(list.js), deepcopy(list.inters),
            deepcopy(list.types), Molly.EwaldExclusionData(d.dist_cutoff; error_tol=d.error_tol,
                ϵr=d.ϵr, coulomb_const=d.coulomb_const, scheduler=ALCHEMICAL_SCHEDULER,
                λ_mix=d.λ_mixing))
    end
    for dc in filter(inter -> inter isa Union{LJDispersionCorrection, DExpDispersionCorrection},
                     sys_base.general_inters)
        dc isa (lj isa LennardJones ? LJDispersionCorrection : DExpDispersionCorrection) ||
            throw(ArgumentError("$(nameof(typeof(dc))) does not correct the " *
                                "$(nameof(typeof(lj))) sterics"))
        (dc.cutoff, dc.σ_mix, dc.ϵ_mix) == (lj.cutoff, lj.σ_mixing, lj.ϵ_mixing) &&
            (lj isa LennardJones || (dc.α, dc.β) == (lj.α, lj.β)) || throw(ArgumentError(
            "the dispersion correction must have the sterics' cutoff, mixing rules and shape"))
    end
    # A PME of the state's atoms, with the base PME's settings (and its fixed-charge cache,
    #   whose sums are then the state's) and thread count, as Molly's own PME conversion.
    #   The charge sums use PME's default Float64 accumulation, as the base PME's.
    lambda_general_inters(atoms) = map(sys_base.general_inters) do inter
        inter isa LJDispersionCorrection ?
            Molly.LJDispersionCorrectionλ(atoms, inter.cutoff, lj_sc.λ_mixing,
                                          inter.σ_mix, inter.ϵ_mix; scheduler=lj_sc.scheduler) :
        inter isa DExpDispersionCorrection ?
            Molly.DExpDispersionCorrectionλ(atoms, inter.cutoff, inter.α, inter.β,
                                            lj_sc.λ_mixing, inter.σ_mix, inter.ϵ_mix;
                                            scheduler=lj_sc.scheduler) :
        inter isa PME ?
            PME(inter.dist_cutoff, atoms, sys_base.boundary; error_tol=inter.error_tol,
                order=inter.order, ϵr=inter.ϵr, coulomb_const=inter.coulomb_const,
                fixed_charges=!isnothing(inter.pc_sum),
                mesh_dims=inter.mesh_dims, scheduler=ALCHEMICAL_SCHEDULER,
                grad_safe=inter.grad_safe, n_threads=Molly.pme_n_threads(inter)) :
            deepcopy(inter)
    end

    return [
        begin
            atoms = to_device(
                alchemical_atoms(atoms_cpu, solute_indices, λ), AT)
            system = System(
                deepcopy(sys_base);
                atoms,
                pairwise_inters=(lj_sc, coul_scaled),
                specific_inter_lists,
                general_inters=lambda_general_inters(atoms),
            )
            ThermoState(system, deepcopy(integrator); name="lambda_$(round(λ; digits=4))")
        end
        for λ in lambda_schedule
    ]
end

"""
Return production (time step `dt`) and half-time-step equilibration integrators
for a leg at `temperature`; the solvated leg is coupled to `campaign_barostat` (barostat.jl)
at `pressure` and `temperature`, its first trial volume step from the box's `boundary`.
"""
function tss_integrators(; dt, temperature, pressure, float_type, is_vacuum=false,
                         boundary=nothing)
    friction = float_type(1)u"ps^-1"
    if is_vacuum
        return (
            Langevin(; dt, temperature, friction,
                     coupling=nothing, remove_CM_motion=100),
            Langevin(; dt=dt/2, temperature, friction,
                     coupling=nothing, remove_CM_motion=100),
        )
    end
    isnothing(boundary) && throw(ArgumentError("the solvated leg's barostat needs a boundary"))
    # Two barostats: each keeps its own adapted trial step.
    return (
        Langevin(; dt, temperature, friction, remove_CM_motion=100,
                 coupling=(campaign_barostat(pressure, temperature, boundary),)),
        Langevin(; dt=dt/2, temperature, friction, remove_CM_motion=100,
                 coupling=(campaign_barostat(pressure, temperature, boundary),)),
    )
end
