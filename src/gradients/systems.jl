using Molly
using LinearAlgebra
using Unitful

cpu_unitless_coords(coords, ::Type{T}) where {T <: AbstractFloat} =
    cpu_unitless_component(coords, T)
cpu_unitless_boundary(boundary, ::Type{T}) where {T <: AbstractFloat} =
    cpu_unitless_component(boundary, T)

# Replay evaluates single frames, so the copy uses a DistanceNeighborFinder updated every step
function cpu_unitless_system(sys, ::Type{T}) where {T <: AbstractFloat}
    converted = System(
        sys;
        float_type=T,
        units=false,
        array_type=Array,
        grad_safe=true,
        constraints=(),
        loggers=(),
    )
    converted = replay_general_inters_system(converted)
    nf = converted.neighbor_finder
    isnothing(nf) && return converted
    return System(
        converted;
        neighbor_finder=DistanceNeighborFinder(
            eligible=nf.eligible,
            special=nf.special,
            dist_cutoff=nf.dist_cutoff,
            n_steps=1,
        ),
    )
end

"""`sys` with its own copies of the general interactions (`replay_general_inter`)."""
replay_general_inters_system(sys) = rebuild_system_like(
    sys; general_inters=map(replay_general_inter, sys.general_inters))

function cpu_unitless_thermo_state(ts, ::Type{T}) where {T <: AbstractFloat}
    sys = cpu_unitless_system(ts.system, T)
    beta = T(ts.beta)
    p = isnothing(ts.p) ? nothing : T(ts.p)
    return ThermoState{typeof(sys), typeof(ts.integrator), typeof(beta), typeof(p)}(
        sys,
        deepcopy(ts.integrator),
        beta,
        p,
        ts.name,
    )
end

function rebuild_system_like(sys_ref::System;
                             atoms=sys_ref.atoms,
                             coords=sys_ref.coords,
                             boundary=sys_ref.boundary,
                             velocities=sys_ref.velocities,
                             atoms_data=sys_ref.atoms_data,
                             topology=sys_ref.topology,
                             pairwise_inters=sys_ref.pairwise_inters,
                             specific_inter_lists=sys_ref.specific_inter_lists,
                             general_inters=sys_ref.general_inters,
                             constraints=sys_ref.constraints,
                             virtual_sites=sys_ref.virtual_sites,
                             neighbor_finder=sys_ref.neighbor_finder,
                             loggers=sys_ref.loggers,
                             force_units=sys_ref.force_units,
                             energy_units=sys_ref.energy_units,
                             k=sys_ref.k,
                             data=sys_ref.data,
                             grad_safe=sys_ref.grad_safe,
                             launch_config=sys_ref.launch_config)
    return typeof(sys_ref)(
        atoms,
        coords,
        boundary,
        velocities,
        atoms_data,
        topology,
        pairwise_inters,
        specific_inter_lists,
        general_inters,
        constraints,
        virtual_sites,
        sys_ref.virtual_site_flags,
        neighbor_finder,
        loggers,
        sys_ref.df,
        force_units,
        energy_units,
        k,
        sys_ref.masses,
        sys_ref.total_mass,
        data,
        grad_safe,
        launch_config,
    )
end

function validate_pme_system(sys; require_grad_safe=false)
    # The λ states of a decoupling leg have the real-space part's λ form
    pairwise = filter(inter -> inter isa Union{CoulombEwald, Molly.CoulombEwaldScaled},
                      values(sys.pairwise_inters))
    pmes = filter(inter -> inter isa PME, values(sys.general_inters))
    exclusions = filter(is_ewald_exclusion_list, values(sys.specific_inter_lists))
    length(pairwise) == length(pmes) == length(exclusions) == 1 ||
        throw(ArgumentError("PME systems require one CoulombEwald (or CoulombEwaldScaled), " *
                            "PME and EwaldExclusion component"))

    pme = only(pmes)
    require_grad_safe && !pme.grad_safe &&
        throw(ArgumentError("PME must be constructed with grad_safe=true for replay gradients"))
    if !isnothing(pme.pc_sum)
        T = typeof(pme.pc_sum)
        charges = pme_effective_charges(pme, sys.atoms, T)
        isapprox(pme.pc_sum, sum(charges); rtol=1e-6, atol=1e-7) &&
            isapprox(pme.pc_abs2_sum, sum(abs2, charges); rtol=1e-6, atol=1e-7) ||
            throw(ArgumentError("PME cached charge sums do not match the system atoms"))
    end
    return true
end

function same_neighbor_signature(a, b)
    typeof(a) === typeof(b) || return false
    isnothing(a) && return true
    all(name -> hasproperty(a, name) && hasproperty(b, name),
        (:dist_cutoff, :eligible, :special)) || return false
    getproperty(a, :dist_cutoff) == getproperty(b, :dist_cutoff) || return false
    return same_pair_matrix(getproperty(a, :eligible), getproperty(b, :eligible)) &&
           same_pair_matrix(getproperty(a, :special), getproperty(b, :special))
end

# Molly's `SparsePairMatrix` has no `==` of its own, so the generic `AbstractMatrix`
#   comparison looks up all n² entries (about 1 s for 2661 atoms, once per frame in the
#   replay). Equal CSR arrays (each atom's partners ascending) mean equal matrices; the
#   converse can fail only for one matrix stored both ways (`listed` true and false), which
#   then counts as two signatures: slower, never wrong.
same_pair_matrix(a, b) = a === b || a == b
same_pair_matrix(a::Molly.SparsePairMatrix, b::Molly.SparsePairMatrix) =
    a === b || (a.n_atoms == b.n_atoms && a.listed == b.listed &&
                a.starts == b.starts && a.partners == b.partners)

function shared_neighbor_signature(thermo_states, target_states)
    isempty(target_states) && return true
    nf = thermo_states[first(target_states)].system.neighbor_finder
    return all(state_i -> same_neighbor_signature(
        nf,
        thermo_states[state_i].system.neighbor_finder,
    ), target_states)
end

thermo_states_have_pme(thermo_states) = any(thermo_states) do state
    any(inter -> inter isa Molly.PME, state.system.general_inters)
end

"""
Molly's long-range dispersion corrections, of Lennard-Jones and of the double exponential,
plain and λ-scaled: general interactions whose energy depends on the volume only, through
factors computed from the atoms' σ and ϵ (and the double exponential's α and β, whose keys
they share with the pairwise interaction). Molly's `inject_gradients` recomputes the factors
from the injected values, differentiably.
"""
const DispersionCorrection = Union{LJDispersionCorrection, Molly.LJDispersionCorrectionλ,
                                   DExpDispersionCorrection, Molly.DExpDispersionCorrectionλ}

"""
The general interactions that leave the replay's shortcuts valid: Ewald sums (whose
real-space part is a pairwise interaction with its own cutoff), dispersion corrections (a
function of the volume) and bias potentials (a function of a collective variable of the
coordinates, the same in every alchemical state). None reads the neighbour list, and each
is an additive term that Molly's alchemical partition places whole, in the shared part or in
every state's.
"""
const ReplaySeparableGeneral = Union{Molly.AbstractEwald, DispersionCorrection,
                                     Molly.BiasPotential}
