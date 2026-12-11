# The only file that uses Molly internals (names Molly neither exports nor marks public):
# Xisto's parameter container and the per-atom parameter indices, which depend on Molly's
# parameter naming; the parameter-independence of Molly's logger observables; the binned
# RDF, which Molly master no longer has; the wrappers below,
# through which the rest of Xisto reaches Molly internals; and the TSS internals the
# replay archive and the parity diagnostic read (end of file). The wrappers are Xisto
# functions, not methods of Molly's (two marked exceptions: the λ dispersion corrections'
# `convert_component` and the parameter container's `dict_get`).

import Enzyme

export FFParameterSet
public depends_on_parameters, depends_on_coordinates, parameter_atoms

"""Host (CPU) copy of `x`, which may live on a device."""
from_device(x) = Molly.from_device(x)

"""`x` on the array type `AT`."""
to_device(x, AT) = Molly.to_device(x, AT)

"""Number of thermodynamic states of an extended state space."""
n_states(state_space) = Molly.n_states(state_space)

"""Reduced potential of the potential `energy` in the thermodynamic state `ts`."""
reduced_potential(ts, energy, boundary) = Molly.reduced_potential(ts, energy, boundary)

"""
A copy of a general interaction for the replay: its own buffers and, for a PME on the CPU,
its own single-threaded FFT plans. Molly plans the transforms of a CPU PME with every Julia
thread, also when it copies or converts one, and FFTW then spawns tasks inside every
transform. The replay already runs one evaluation per thread, and with those plans a fit
crashed inside FFTW's threaded transform.
"""
replay_general_inter(inter) = deepcopy(inter)
function replay_general_inter(pme::Union{Molly.PME, Molly.PME_λ})
    pme.charge_grid isa Array || return deepcopy(pme)
    copied = NamedTuple(f => deepcopy(getfield(pme, f)) for f in fieldnames(typeof(pme))
                        if f ∉ (:fft_plan, :bfft_plan))
    fft_plan = Molly.plan_rfft(copied.charge_grid, 1:3; flags=Molly.FFTW.MEASURE,
                               num_threads=1)
    bfft_plan = Molly.plan_brfft(copied.recip_grid, pme.mesh_dims[3], 1:3;
                                 flags=Molly.FFTW.MEASURE, num_threads=1)
    # Planning with FFTW.MEASURE overwrites the grids
    fill!(copied.charge_grid, 0)
    fill!(copied.recip_grid, 0)
    return Molly.replace_fields(pme, merge(copied, (; fft_plan, bfft_plan)))
end

"""Whether `list` is the Ewald exclusion list of a PME system."""
is_ewald_exclusion_list(list) =
    list isa InteractionList2Atoms && list.data isa Molly.EwaldExclusionData

"""Charges of `atoms` as `pme` sums them (through its λ scheduler), in type `T`."""
pme_effective_charges(pme, atoms, ::Type{T}) where {T} =
    [Molly.effective_charge(pme.scheduler, atom, Val(T)) for atom in from_device(atoms)]

# Frame geometry is converted by the same rules as `System(sys; float_type=T, units=false,
#   array_type=Array)` uses for a system's coordinates and boundary
cpu_unitless_component(x, ::Type{T}) where {T <: AbstractFloat} =
    Molly.convert_component(Molly.SystemConversion{T, Array, T}(true, true), x)

# Workaround for a Molly bug (present at 38fc9250 and on master 8620935a), and the one Molly
#   method Xisto adds, until a Molly PR fixes it there: the λ dispersion corrections store
#   `n_eff::Float64`, which the generic field-by-field conversion turns into the target float
#   type, so their constructor rejects it and no alchemical system with a dispersion
#   correction converts (for instance a GPU state copied to the CPU). Keep `n_eff` as is.
function Molly.convert_component(c::Molly.SystemConversion,
        x::X) where {X <: Union{Molly.LJDispersionCorrectionλ, Molly.DExpDispersionCorrectionλ}}
    fields = ntuple(i -> fieldname(X, i) === :n_eff ? x.n_eff :
                         Molly.convert_component(c, getfield(x, i)), Val(fieldcount(X)))
    return X.name.wrapper(fields...)
end

"""
Fixed key schema of an [`FFParameterSet`](@ref): the parameter names in container order
and the index of each name. Built once and shared by every copy, so it is never mutated.
"""
struct ParameterSchema
    names::Vector{String}
    index::Dict{String, Int}
end

ParameterSchema(names::Vector{String}) =
    ParameterSchema(names, Dict(name => i for (i, name) in pairs(names)))

"""
    FFParameterSet(systems; ff=nothing)
    FFParameterSet(sys; ff=nothing)
    FFParameterSet(p::FFParameterSet, θ::Vector)

A fixed-key dictionary of force-field parameters, backed by a values vector.

Built from one or more systems (with or without units): the union by name of `Molly.extract_parameters`
over the systems, without any `*_mass` key, and of the constraint-geometry parameters of
their constraints ([`constraint_geometry_parameters`](@ref): the `r0` and `θ0` keys of the
bonds and angles that Molly's setup turned into constraints). Charges are Molly's
`atom_<charge type>_charge` entries (`atom_<type>_charge` for the garnet force fields). A
name keeps the value of the first system that has it (Molly's own keys before constraint
geometry). Keys are sorted by name and cannot be added or removed. A system
in which two pairwise or general interactions form the same key is refused
([`check_parameter_key_collisions`](@ref)).

`values(p)` is the values vector itself and may be written in place. `copy`, `zero` and
`FFParameterSet(p, θ)` share the key schema and wrap a new values vector; the last form
wraps `θ` without copying it, so a loss can differentiate with respect to `θ`.
"""
struct FFParameterSet{T} <: AbstractDict{String, T}
    schema::ParameterSchema
    values::Vector{T}

    function FFParameterSet(schema::ParameterSchema, values::Vector{T}) where {T}
        length(values) == length(schema.names) || throw(DimensionMismatch(
            "got $(length(values)) values for $(length(schema.names)) parameters"))
        return new{T}(schema, values)
    end
end

FFParameterSet(p::FFParameterSet, θ::Vector) = FFParameterSet(p.schema, θ)
FFParameterSet(sys::System; ff=nothing) = FFParameterSet((sys,); ff)

FFParameterSet(systems; ff=nothing) = parameter_set(systems, systems; ff)

"""
The container of the Molly parameters of `systems` and the constraint-geometry parameters
of `constraint_systems` (the same systems, or the ones the unitless constraint-free replay
copies `systems` were made from).
"""
function parameter_set(systems, constraint_systems; ff=nothing)
    isempty(systems) && throw(ArgumentError("at least one system is required"))
    T = promote_type(map(Molly.float_type, collect(systems))...)
    merged = Dict{String, T}()
    for sys in systems
        check_parameter_key_collisions(sys)
        for (name, value) in Molly.extract_parameters(sys, ff)
            endswith(name, "_mass") || get!(merged, name, value)
        end
    end
    for sys in constraint_systems, (name, value) in constraint_geometry_parameters(sys)
        get!(merged, name, value)
    end
    names = sort!(collect(keys(merged)))
    return FFParameterSet(ParameterSchema(names), [merged[name] for name in names])
end

Base.length(p::FFParameterSet) = length(p.values)
Base.values(p::FFParameterSet) = p.values
Base.haskey(p::FFParameterSet, name::AbstractString) = haskey(p.schema.index, name)
Base.haskey(::FFParameterSet, name) = false

function Base.get(p::FFParameterSet, name::AbstractString, default)
    i = get(p.schema.index, name, 0)
    return i == 0 ? default : p.values[i]
end
Base.get(::FFParameterSet, name, default) = default

function parameter_index(p::FFParameterSet, name::AbstractString)
    i = get(p.schema.index, name, 0)
    i == 0 && throw(KeyError(name))
    return i
end

Base.getindex(p::FFParameterSet, name::AbstractString) = p.values[parameter_index(p, name)]
Base.getindex(p::FFParameterSet, i::Integer) = p.values[i]

function Base.setindex!(p::FFParameterSet{T}, value, name::AbstractString) where {T}
    p.values[parameter_index(p, name)] = convert(T, value)
    return p
end

function Base.setindex!(p::FFParameterSet{T}, value, i::Integer) where {T}
    p.values[i] = convert(T, value)
    return p
end

function Base.iterate(p::FFParameterSet, i::Int=1)
    i > length(p) && return nothing
    return p.schema.names[i] => p.values[i], i + 1
end

Base.copy(p::FFParameterSet) = FFParameterSet(p.schema, copy(p.values))
Base.zero(p::FFParameterSet) = FFParameterSet(p.schema, zero(p.values))

# The container slot of `name`, 0 when the schema has none. Inactive for Enzyme: the slot
#   depends only on the fixed schema, never on the values.
schema_slot(schema::ParameterSchema, name::AbstractString) = get(schema.index, name, 0)
schema_slot(::ParameterSchema, name) = 0
Enzyme.EnzymeRules.inactive(::typeof(schema_slot), args...) = nothing

# A marked exception to "wrappers, not methods of Molly's": Molly's `inject_gradients` reads
#   every parameter through `dict_get`, and Molly's Enzyme rule for it covers only `Dict`.
#   Without this method Enzyme differentiated the generic `haskey`/`getindex` path, a
#   string-keyed `Dict` lookup per key on every call, and epoch workers segfaulted in
#   the GC inside that path with concurrent replay gradient tasks. Here Enzyme sees only a read of the values vector.
function Molly.dict_get(p::FFParameterSet, key, default::T) where {T}
    i = schema_slot(p.schema, key)
    return i == 0 ? default : T(p.values[i])
end

"""
    atom_parameter_indices(p::FFParameterSet, sys)

The container indices of each atom's charge, σ and ϵ, as a named tuple of vectors
`(charge, σ, ϵ)`, with 0 where the container has no such entry. Computed from the atom and
charge types in `sys.atoms_data` with Molly's own key names, so store the result if it is
needed on a hot path.
"""
function atom_parameter_indices(p::FFParameterSet, sys)
    length(sys.atoms_data) == length(sys.atoms) ||
        throw(ArgumentError("atom parameters require atom metadata"))
    atom_keys = map(Molly.atom_parameter_keys, Molly.from_device(sys.atoms_data))
    index(name) = get(p.schema.index, name, 0)
    return (
        charge=[index(k[2]) for k in atom_keys],
        σ=[index(k[3]) for k in atom_keys],
        ϵ=[index(k[4]) for k in atom_keys],
    )
end

const ATOM_PARAMETER_FIELDS = (:mass, :charge, :σ, :ϵ)

"""
    Xisto.parameter_atoms(sys, name; field=nothing)

The atoms of `sys` whose charge, σ or ϵ is the parameter `name` (Molly's key, e.g.
`atom_O1_charge`), from the atom metadata in `sys.atoms_data`; empty for other parameters.
`field` (`:charge`, `:σ` or `:ϵ`) restricts the match to that atom field, so that an
observable that depends only on charges can ask for the atoms of charge parameters only.
"""
function parameter_atoms(sys, name::AbstractString; field::Union{Nothing,Symbol}=nothing)
    length(sys.atoms_data) == length(sys.atoms) ||
        throw(ArgumentError("parameter_atoms requires atom metadata (sys.atoms_data)"))
    isnothing(field) || field in (:charge, :σ, :ϵ) ||
        throw(ArgumentError("field must be :charge, :σ or :ϵ, got :$(field)"))
    positions = isnothing(field) ? (2, 3, 4) : (findfirst(==(field), ATOM_PARAMETER_FIELDS),)
    # The keys depend only on the atom and charge types: built once per pair of them
    matches = Dict{Tuple{String,String},Bool}()
    return [i for (i, data) in pairs(from_device(sys.atoms_data))
            if get!(matches, (data.atom_type, data.charge_type)) do
                atom_keys = Molly.atom_parameter_keys(data)
                any(p -> atom_keys[p] == name, positions)
            end]
end

"""Molly's force and virial buffers for `sys`, as its simulators pass them to loggers."""
default_buffers(sys) = Molly.init_buffers!(sys, 1)

"""
A serial CellListMap finder of the `eligible` and `special` pairs of the finder `nf` at
`cutoff`, whose list is rebuilt at each new geometry (`rebuild_frame_neighbors!`) rather
than updated by simulation steps.
"""
replay_cell_list_finder(nf, cutoff, coords, boundary) = CellListMapNeighborFinder(
    eligible=nf.eligible, special=nf.special, dist_cutoff=cutoff, boundary=boundary,
    x0=coords, number_of_batches=(1, 1), auto_update=false)

"""
The neighbour list of `finder` (`replay_cell_list_finder`) at the geometry of `sys`, rebuilt
in place: the finder's own list, which its next rebuild overwrites.
"""
rebuild_frame_neighbors!(finder::CellListMapNeighborFinder, sys) = Molly.find_neighbors(
    sys, finder, finder.clm_particlesystem.neighbors, 0, true; n_threads=1)

# Molly's logger observables that read only coordinates, the box and masses: their values
#   do not depend on force-field parameters, so Xisto uses their logged values.
depends_on_parameters(::typeof(Molly.density_wrapper)) = false
depends_on_parameters(::typeof(Molly.volume_wrapper)) = false
depends_on_parameters(::typeof(Molly.coordinates_wrapper)) = false
depends_on_parameters(::typeof(Molly.box_wrapper)) = false
# Of those, density, volume and box read no atom coordinates, so a coordinate map leaves them
#   unchanged (`depends_on_coordinates`).
depends_on_coordinates(::typeof(Molly.density_wrapper)) = false
depends_on_coordinates(::typeof(Molly.volume_wrapper)) = false
depends_on_coordinates(::typeof(Molly.box_wrapper)) = false

"""
Where a parameter key of a system comes from: the type of the interaction (Molly's `Atom`
type for atom keys) and the field that holds the value, the key's prefix, and `kind`,
which is `:atom`, `:specific` (a specific interaction list), `:interaction` (a pairwise or
general interaction) or `:constraint` (a constraint-geometry key).
"""
struct ParameterKeySource
    key::String
    interaction_type::Type
    field::Symbol
    prefix::String
    kind::Symbol
end

# (field, key suffix) pairs of an interaction type. Types that give Molly's key suffixes
#   directly (`PeriodicTorsion`) have no field per key; the suffix then names the field.
function parameter_key_fields(T)
    fields = Molly.parameter_fields(T)
    suffixes = Molly.parameter_keys(T)
    map(last, fields) == suffixes && return fields
    return map(suffix -> (Symbol(suffix), suffix), suffixes)
end

"""
    parameter_key_sources(sys)

The [`ParameterKeySource`](@ref) of every parameter key that `Molly.extract_parameters` forms
for `sys`, from Molly's metadata (`Molly.atom_parameter_keys`, `Molly.parameter_prefix`,
`Molly.parameter_fields`), and the constraint-geometry keys Xisto adds (kind
`:constraint`, as the `HarmonicBond` `r0` or `HarmonicAngle` `θ0` they reuse; see
[`constraint_geometry_parameters`](@ref)). Atom, specific-interaction and constraint keys
are listed once; pairwise and general interactions are listed once per interaction, so that
a key they share shows twice. Keys of interactions without a prefix (a custom
`extract_parameters!`) are not listed.
"""
function parameter_key_sources(sys)
    sources = ParameterKeySource[]
    seen = Set{String}()
    atoms = from_device(sys.atoms)
    if length(sys.atoms_data) == length(atoms)
        for data in from_device(sys.atoms_data)
            atom_keys = Molly.atom_parameter_keys(data)
            for (key, field, suffix) in zip(atom_keys, ATOM_PARAMETER_FIELDS,
                                            ("mass", "charge", "σ", "ϵ"))
                key in seen && continue
                push!(seen, key)
                push!(sources, ParameterKeySource(
                    key, eltype(atoms), field, chopsuffix(key, suffix), :atom))
            end
        end
    end
    for list in values(sys.specific_inter_lists)
        inters = from_device(list.inters)
        fields = parameter_key_fields(eltype(inters))
        for (inter, inter_type) in zip(inters, list.types)
            prefix = Molly.parameter_prefix(inter, inter_type)
            isnothing(prefix) && continue
            for (field, suffix) in fields
                key = prefix * suffix
                key in seen && continue
                push!(seen, key)
                push!(sources, ParameterKeySource(
                    key, eltype(inters), field, prefix, :specific))
            end
        end
    end
    for inter in (values(sys.pairwise_inters)..., values(sys.general_inters)...)
        prefix = Molly.parameter_prefix(inter)
        isnothing(prefix) && continue
        for (field, suffix) in parameter_key_fields(typeof(inter))
            push!(sources, ParameterKeySource(
                prefix * suffix, typeof(inter), field, prefix, :interaction))
        end
    end
    append!(sources, constraint_geometry_layout(sys).sources)
    return sources
end

"""
    check_parameter_key_collisions(sys)

Throw an `ArgumentError` if two pairwise or general interactions of `sys` form the same
parameter key. Interactions of one family share a prefix (every Coulomb variant uses
`inter_CO_`), so two such terms in one system would be trained as one parameter. Keys that
specific interactions share by interaction type are intended and are not checked, nor are
those of a dispersion correction, which shares the double exponential's α and β by design
(Molly injects them into both).
"""
function check_parameter_key_collisions(sys)
    owners = Dict{String, Vector{Type}}()
    for source in parameter_key_sources(sys)
        source.kind == :interaction && !(source.interaction_type <: DispersionCorrection) ||
            continue
        push!(get!(owners, source.key, Type[]), source.interaction_type)
    end
    shared = sort!([key for (key, types) in owners if length(types) > 1])
    isempty(shared) && return sys
    described = ["$key ($(join(nameof.(owners[key]), ", ")))" for key in shared]
    throw(ArgumentError("several pairwise or general interactions of one system form the " *
        "same parameter keys, which would train them as one parameter: " *
        join(described, "; ")))
end

# Constraint geometry (`parameters/coordinate_maps.jl`): the distances and angles that a
#   system's constraint algorithms hold, the keys Molly would give them as bond and angle
#   parameters, and the algorithms rebuilt at new geometry. Molly's setup turns constrained
#   bonds and angles into constraints and drops their interactions, and the constraint
#   structs keep only atom indices and distances.

"""
    constrained_geometry(sys)

The constraints of the `LINCS`, `SHAKE_RATTLE` and `SETTLE` algorithms of `sys`, as host
data: `distances`, a vector of `(i, j, d)`, and `angles`, a vector of
`(i, j, k, d_ij, d_jk, d_ik)` with `j` the central atom, the distances as the algorithms
store them (with units on a system with units). The distances an angle constraint implies
are listed with the angle only. Any other constraint algorithm is an `ArgumentError`, so
that its geometry is not lost silently from the trainable parameters.
"""
function constrained_geometry(sys)
    distances, angles = Tuple{Int, Int, Any}[], NTuple{6, Any}[]
    foreach(ca -> algorithm_geometry!(distances, angles, ca), sys.constraints)
    return (; distances, angles)
end

algorithm_geometry!(distances, angles, ca) = throw(ArgumentError(
    "Xisto can not read the constraint geometry of $(nameof(typeof(ca))); only LINCS, " *
    "SHAKE_RATTLE and SETTLE are supported"))

function algorithm_geometry!(distances, angles, ca::Molly.LINCS)
    # Molly appends the three distances of each angle constraint to `dist_constraints`
    n_angle = isnothing(ca.angle_constraints) ? 0 : length(ca.angle_constraints)
    for dc in ca.dist_constraints[1:(length(ca.dist_constraints) - 3 * n_angle)]
        push!(distances, (Int(dc.i), Int(dc.j), dc.dist))
    end
    n_angle > 0 && for ac in ca.angle_constraints
        push!(angles, (Int(ac.i), Int(ac.j), Int(ac.k), ac.dist_ij, ac.dist_jk, ac.dist_ik))
    end
    return nothing
end

function algorithm_geometry!(distances, angles, ca::Molly.SHAKE_RATTLE)
    host(clusters) = isempty(clusters) ? () : from_device(clusters)
    for cluster in (host(ca.clusters12)..., host(ca.clusters23)..., host(ca.clusters34)...)
        for (i, j, d) in Molly.cluster_interactions(cluster)
            push!(distances, (Int(i), Int(j), d))
        end
    end
    # An angle cluster's central atom is k1 (the angle constraint's j)
    for cl in host(ca.angle_clusters)
        push!(angles, (Int(cl.k2), Int(cl.k1), Int(cl.k3), cl.dist12, cl.dist13, cl.dist23))
    end
    return nothing
end

# SETTLE keeps each molecule as an angle cluster with central atom k1, as SHAKE_RATTLE does,
#   with the distances of its angle constraint as Molly's setup computed them (those LINCS
#   keeps for the same constraint)
function algorithm_geometry!(distances, angles, ca::Molly.SETTLE)
    for cl in from_device(ca.clusters)
        push!(angles, (Int(cl.k2), Int(cl.k1), Int(cl.k3), cl.dist12, cl.dist13, cl.dist23))
    end
    return nothing
end

"""Suffix of `field` in Molly's parameter keys of the interaction type `T`."""
parameter_field_suffix(T, field::Symbol) =
    last(only(filter(f -> first(f) == field, Molly.parameter_fields(T))))

"""
    constraint_bond_key(atoms_data, i, j)
    constraint_angle_key(atoms_data, i, j, k)

The key Molly gives the `r0` of a `HarmonicBond` between atoms `i` and `j`, or the `θ0` of
a `HarmonicAngle` with central atom `j`, with the atom types in the order Molly's setup
lists them (bonds by increasing atom index, angles with the outer atoms so), e.g.
`inter_HB_O2/H4_r0` and `inter_HA_H4/O2/H4_θ0`.
"""
function constraint_bond_key(atoms_data, i, j)
    a, b = minmax(i, j)
    types = Molly.atom_types_to_string(atoms_data[a].atom_type, atoms_data[b].atom_type)
    return Molly.parameter_prefix(zero(HarmonicBond{Float64, Float64}), types) *
           parameter_field_suffix(HarmonicBond, :r0)
end

function constraint_angle_key(atoms_data, i, j, k)
    a, c = minmax(i, k)
    types = Molly.atom_types_to_string(atoms_data[a].atom_type, atoms_data[j].atom_type,
                                       atoms_data[c].atom_type)
    return Molly.parameter_prefix(zero(HarmonicAngle{Float64, Float64}), types) *
           parameter_field_suffix(HarmonicAngle, :θ0)
end

system_array_type(::System{<:Any, AT}) where {AT} = AT

"""A plain number `x` in the units and type of the stored value `d`."""
stored_like(d, x) = Molly.convert_parameter(typeof(d), x)

"""
    constraints_with_geometry(sys, distance, angle)

The constraints of `sys`, with each `LINCS`, `SHAKE_RATTLE` and `SETTLE` algorithm rebuilt
through Molly's constructor with its own settings at new geometry, on the device of `sys`:
`distance(i, j, d)` is the new length (a plain number in the units of `d`) of the distance
constraint between `i` and `j` of stored length `d`, `angle(i, j, k, d_ij, d_jk, d_ik)` the
new `(angle_ijk, d_ij, d_jk)` of an angle constraint (radians and plain lengths). The
constrained pairs are the same, so the neighbour finder's exclusions stay valid. Any other
constraint algorithm is an `ArgumentError`.
"""
function constraints_with_geometry(sys, distance, angle)
    AT = system_array_type(sys)
    # The constraints keep their own index types, so that the rebuilt algorithm (and with
    #   it the system) has the type of the old one.
    new_distance(dc) = DistanceConstraint(
        dc.i, dc.j, stored_like(dc.dist, distance(Int(dc.i), Int(dc.j), dc.dist)))
    function new_angle(ac)
        θ, r_ij, r_jk = angle(Int(ac.i), Int(ac.j), Int(ac.k), ac.dist_ij, ac.dist_jk,
                              ac.dist_ik)
        return AngleConstraint(ac.i, ac.j, ac.k, oftype(ustrip(ac.dist_ij), θ),
                               stored_like(ac.dist_ij, r_ij), stored_like(ac.dist_jk, r_jk))
    end
    return map(sys.constraints) do ca
        rebuilt = if ca isa Molly.LINCS
            n_angle = isnothing(ca.angle_constraints) ? 0 : length(ca.angle_constraints)
            n_dist = length(ca.dist_constraints) - 3 * n_angle
            Molly.LINCS(;
                masses=Molly.mass.(from_device(sys.atoms)),
                dist_constraints=n_dist == 0 ? nothing :
                    map(new_distance, ca.dist_constraints[1:n_dist]),
                angle_constraints=n_angle == 0 ? nothing : map(new_angle, ca.angle_constraints),
                dist_tolerance=ca.dist_tolerance, vel_tolerance=ca.vel_tolerance,
                n_rec=ca.lincs_data.n_rec, n_iter=ca.lincs_data.n_iter,
                iter_vel_correction=ca.iter_vel_correction, gpu_block_size=ca.gpu_block_size)
        elseif ca isa Molly.SHAKE_RATTLE
            distances, angles = Tuple{Int, Int, Any}[], NTuple{6, Any}[]
            algorithm_geometry!(distances, angles, ca)
            Molly.SHAKE_RATTLE(;
                n_atoms=length(sys),
                dist_constraints=isempty(distances) ? nothing :
                    [new_distance(DistanceConstraint(i, j, d)) for (i, j, d) in distances],
                angle_constraints=isempty(angles) ? nothing :
                    [new_angle(AngleConstraint(i, j, k, triangle_angle(
                         Float64.(ustrip.((d_ij, d_jk, d_ik)))...), d_ij, d_jk))
                     for (i, j, k, d_ij, d_jk, d_ik) in angles],
                dist_tolerance=ca.dist_tolerance, vel_tolerance=ca.vel_tolerance,
                gpu_block_size=ca.gpu_block_size, max_iters=ca.max_iters)
        elseif ca isa Molly.SETTLE
            # From the stored distances, as for LINCS: `Molly.settle_angle_constraints`
            #   recomputes the third from the angle
            Molly.SETTLE(;
                masses=Molly.mass.(from_device(sys.atoms)),
                angle_constraints=[new_angle((; i=Int(cl.k2), j=Int(cl.k1), k=Int(cl.k3),
                        dist_ij=cl.dist12, dist_jk=cl.dist13, dist_ik=cl.dist23))
                    for cl in from_device(ca.clusters)],
                dist_tolerance=ca.dist_tolerance, vel_tolerance=ca.vel_tolerance,
                gpu_block_size=ca.gpu_block_size)
        else
            throw(ArgumentError("Xisto can not rebuild $(nameof(typeof(ca))) at new " *
                                "constraint geometry"))
        end
        # No neighbour finder: the constrained pairs are already excluded
        Molly.setup_constraints!(rebuilt, nothing, AT)
    end
end

"""Names of the charge parameters (`atom_<charge type>_charge`) of `sys`."""
charge_parameter_names(sys) = Set(source.key for source in parameter_key_sources(sys)
                                  if source.kind == :atom && source.field == :charge)

# TSS internals: the replay archive's access to a simulation's replica sample loggers, the
#   window bookkeeping the parity diagnostic (`replay.jl`) needs from Molly's TSS
#   estimators, and the window sampling bias the replay reference takes from the sampler.

"""
    replay_archive(sim)

The [`ReplayArchive`](@ref) of a frozen TSS simulation built by `tss_simulation` with a
`replay_frame_interval`, or `nothing` if its replicas carry no replay frame loggers.
"""
function replay_archive(sim)
    loggers = map(sim.replicas) do replica
        sample_loggers = Tuple(replica.sample_loggers)
        logger_i = findfirst(logger -> logger isa ReplayFrameLogger, sample_loggers)
        isnothing(logger_i) ? nothing : sample_loggers[logger_i]
    end
    all(isnothing, loggers) && return nothing
    any(isnothing, loggers) && error("only some TSS replicas have a replay frame logger")
    return ReplayArchive(collect(ReplayFrameLogger, loggers))
end

"""Local index of `global_state` in the window of TSS `estimator`."""
window_local_index(estimator, global_state) = Molly.tss_local_index(estimator, global_state)

"""
The log state bias `f .+ log_dens` with which the TSS window `estimator` samples its states:
its free energies plus its visit-control log sampling densities.
"""
window_log_state_bias(estimator) = estimator.f .+ estimator.log_dens

"""
    window_sampling_bias(state)

Copies of the free energies `f` and visit-control log densities `log_dens` of every window
estimator of the TSS `state`, as `(; state_indices, f, log_dens)` per window. In a frozen
stage Molly updates neither, so after production they are the bias the frames were sampled
with.
"""
window_sampling_bias(state) = [
    (; state_indices=copy(e.state_indices), f=copy(e.f), log_dens=copy(e.log_dens))
    for e in state.estimators]

"""
    set_window_sampling_bias!(state, bias)

Give every window estimator of the TSS `state` the free energies and log sampling densities
of `bias` (as [`window_sampling_bias`](@ref) returns them, for the same windows), so that it
weighs its states as the sampler that `bias` comes from.
"""
function set_window_sampling_bias!(state, bias)
    length(bias) == length(state.estimators) && all(
        b.state_indices == e.state_indices for (b, e) in zip(bias, state.estimators)) ||
        throw(ArgumentError("the sampling bias is for other TSS windows"))
    for (b, e) in zip(bias, state.estimators)
        e.f .= b.f
        e.log_dens .= b.log_dens
        e.density .= exp.(e.log_dens)
    end
    return state
end

"""Molly's reported window probabilities of `state`, without tilts, converted to `T`."""
function typed_window_probability_components(state, ::Type{T}; visited_only=false) where {T <: AbstractFloat}
    native_T = eltype(first(state.estimators).f)
    n_windows = length(state.windows)
    active_mask = Molly.reported_active_mask(state, visited_only)
    reported_window_probs = zeros(native_T, n_windows)
    Molly.solve_window_probability_eigenvector!(
        state;
        use_tilts=false,
        visited_mask=active_mask,
        output=reported_window_probs,
        transition=zeros(native_T, n_windows, n_windows),
    )
    return T.(reported_window_probs)
end

"""
The systems of Molly's `AlchemicalPartition` of `thermo_states`: `master`, the interactions
every state shares with the perturbed atoms' pairs excluded, and `lambda`, one system per
state holding the rest (the pairs that involve a perturbed atom, and the state's own
listed and general interactions), so that state k's energy is E(master) + E(lambda[k]).
Also `perturbed`, the mask of the atoms the partition treats as perturbed. Uses the
partition's fields (Molly internals).
"""
function alchemical_partition_systems(thermo_states)
    partition = Molly.AlchemicalPartition(thermo_states; reuse_neighbors=false)
    state_atoms = [Molly.from_device(ts.system.atoms) for ts in thermo_states]
    ref_atoms = first(state_atoms)
    perturbed = BitVector(map(eachindex(ref_atoms)) do atom_i
        any(atoms -> Molly.alchemical_atom_changed(atoms[atom_i], ref_atoms[atom_i]),
            state_atoms)
    end)
    return (; master=partition.master_sys, lambda=collect(partition.λ_systems), perturbed)
end
