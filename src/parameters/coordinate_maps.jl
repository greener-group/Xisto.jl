# Coordinate maps: parameters that the sampled configurations satisfy exactly, rather than
#   through the energy, such as the constrained bond lengths and angles of rigid water or
#   of X–H bonds under `constraints=:hbonds`. Archived frames sampled at the epoch's values
#   θ0 of such parameters are replayed at a candidate θ through a map M from θ0 to θ: the
#   candidate's reduced potential of frame x is u_θ(M(x)) − log|J_M(x)|, and observables are
#   evaluated at M(x). The map is the identity at θ0, so the epoch's own replay is unchanged.
#   Its application to replay sources is in `gradients/replay_gradients.jl`
#   (`mapped_replay_source`).

public constraint_geometry_parameters

using LinearAlgebra
using Unitful

"""
    Xisto.CoordinateMap

A map of configurations sampled at the map's reference values θ0 of some parameters to
configurations valid at other values θ of the same parameters. A map implements:

- [`coordinate_map_parameters`](@ref)`(m)`: the parameter names, in a fixed order;
- [`coordinate_map_reference`](@ref)`(m)`: θ0, a `Vector{Float64}` in that order;
- [`map_coordinates`](@ref)`(m, coords, boundary, values)`: the coordinates mapped to θ =
  `values`; exactly `coords` when `values == coordinate_map_reference(m)`;
- [`coordinate_map_at`](@ref)`(m, values)`: the same map with reference `values` (its
  inverse from θ back to θ0 is `coordinate_map_at(m, θ)` applied with θ0);
- [`coordinate_map_pullback`](@ref)`(m, coords, boundary, values, coords_bar)`: the map's
  vector-Jacobian product in its parameters, for replay gradients with respect to them;
- optionally [`coordinate_map_log_jacobian`](@ref) and
  [`coordinate_map_log_jacobian_gradient`](@ref) (default 0: a Jacobian that is constant
  over configurations, which cancels in every normalised replay weight) and
  [`coordinate_map_key_sources`](@ref) (the parameters' regularisation families).

Xisto's one map is the constraint-geometry map, derived from a system's constraints
([`constraint_geometry_parameters`](@ref)).
"""
abstract type CoordinateMap end

"""
    Xisto.coordinate_map_parameters(m::CoordinateMap) -> Vector{String}

The names of the parameters the map `m` depends on, in the order of its values.
"""
function coordinate_map_parameters end

"""
    Xisto.coordinate_map_reference(m::CoordinateMap) -> Vector{Float64}

The values θ0 at which the configurations `m` maps were sampled.
"""
function coordinate_map_reference end

"""
    Xisto.map_coordinates(m::CoordinateMap, coords, boundary, values)

Host coordinates `coords` (sampled at the reference of `m`, in a box `boundary`) mapped to
the parameter values `values` (in the order of `coordinate_map_parameters(m)`), with the
element type of `coords`. Returns `coords` itself when `values` equal the reference.
"""
function map_coordinates end

"""
    Xisto.coordinate_map_at(m::CoordinateMap, values)

The map `m` with reference values `values`.
"""
function coordinate_map_at end

"""
    Xisto.coordinate_map_log_jacobian(m::CoordinateMap, coords, boundary, values)

log |J| of the map at `coords` (the reference configuration) for the target values
`values`, in the measure the configurations are sampled in. The default, 0, is for maps
whose Jacobian does not depend on the configuration: a constant cancels in every replay
weight and in every free-energy difference between states that share the map.
"""
coordinate_map_log_jacobian(::CoordinateMap, coords, boundary, values) = 0.0

"""
    Xisto.coordinate_map_key_sources(m) -> Vector{ParameterKeySource}

Where the map's parameters come from, for their regularisation families
([`parameter_family`](@ref)); none by default (family `:fallback`).
"""
coordinate_map_key_sources(::Nothing) = ParameterKeySource[]
coordinate_map_key_sources(::CoordinateMap) = ParameterKeySource[]

"""
    Xisto.coordinate_map_pullback(m::CoordinateMap, coords, boundary, values, coords_bar)

The vector-Jacobian product `Σᵢ coords_bar[i] · ∂M(coords; values)ᵢ/∂values`, a
`Vector{Float64}` with one entry per parameter of `m`: `coords` are the reference
configuration (as for [`map_coordinates`](@ref)) and `coords_bar` the cotangent of the
mapped coordinates, plain numbers (e.g. ∂u/∂x′, minus β times the forces of the candidate
at the mapped frame). It is also defined at `values` equal to the reference, where the map
is the identity. Replay gradients with respect to the map's parameters use it: the total
derivative of a reduced potential at a mapped frame is ∂u/∂θ at fixed mapped coordinates
plus the pullback of ∂u/∂x′, minus [`coordinate_map_log_jacobian_gradient`](@ref).
"""
function coordinate_map_pullback end

"""
    Xisto.coordinate_map_log_jacobian_gradient(m::CoordinateMap, coords, boundary, values)

∂ log|J| / ∂values at `coords` (one entry per parameter of `m`); zeros by default, as for
the default constant `coordinate_map_log_jacobian`.
"""
coordinate_map_log_jacobian_gradient(m::CoordinateMap, coords, boundary, values) =
    zeros(length(coordinate_map_parameters(m)))

"""The values of the map's parameters in the parameter container `params`, as `Float64`."""
coordinate_map_values(m::CoordinateMap, params) =
    Float64[params[name] for name in coordinate_map_parameters(m)]

# ---------------------------------------------------------------------------------------
# The constraint-geometry map.

"""
Distance constraints around one central atom (a single constrained bond, or an X–Hₙ group
under `constraints=:hbonds`): each leaf moves along its bond to the new length.
`parameters` holds the index, in the map's names, of each leaf's bond length (0: a length
that is not a parameter and stays as it is).
"""
struct StarCluster
    center::Int
    leaves::Vector{Int}
    parameters::Vector{Int}
    anchor::Int
end

"""
An angle constraint (rigid water, or `constraints=:hangles`): the two arms and the angle
change in the plane of the three atoms, keeping that plane and the bisector of the arms.
`parameters` indexes the first arm's length, the second's and the angle in the map's names
(0: not a parameter; `fixed` then holds the cluster's own value).
"""
struct AngleCluster
    center::Int
    arms::NTuple{2, Int}
    parameters::NTuple{3, Int}
    fixed::NTuple{3, Float64}
    anchor::Int
end

same_cluster(a, b) = typeof(a) == typeof(b) &&
    all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))

"""
The constraint-geometry map of a system (`ConstraintGeometryMap(sys)`): each constraint
cluster is rebuilt at the new geometry as a rigid body whose heaviest atom (its `anchor`)
stays fixed, so the cluster keeps its position and orientation:
- around a central atom (X–H bonds), each bonded atom moves along its bond, all other
  internal coordinates unchanged;
- an angle constraint (rigid water) keeps its plane and the bisector of its arms.

Displacements are computed along minimum-image vectors and added to each atom where it is,
so a molecule split across a periodic boundary stays split as it was. The map scales each
length by new/reference and the in-plane components of an angle cluster's arms, so it is a
bijection (its inverse is `coordinate_map_at(m, θ)` applied with θ0) that keeps the small
deviations of sampled frames from their constraints.

**Jacobian.** Within the constraint manifold, the map moves every cluster by a shape
change at fixed anchor position and orientation: in rigid-body (or bond-direction)
coordinates it is the identity on positions and orientations and changes only the
cluster's fixed internal geometry. The Jacobian is therefore taken as constant over
configurations (log-Jacobian 0, the default): it depends on θ but cancels in every
normalised replay weight and in free-energy differences between states that share the
geometry. Validated for rigid Garnet water: replayed
density, energy, ε, κ_T and RDFs at bond-only, angle-only and combined steps agree with
direct sampling there within their errors.
"""
struct ConstraintGeometryMap <: CoordinateMap
    names::Vector{String}
    reference::Vector{Float64}
    stars::Vector{StarCluster}
    angles::Vector{AngleCluster}
    sources::Vector{ParameterKeySource}
end

coordinate_map_parameters(m::ConstraintGeometryMap) = m.names
coordinate_map_reference(m::ConstraintGeometryMap) = m.reference
coordinate_map_key_sources(m::ConstraintGeometryMap) = m.sources
coordinate_map_at(m::ConstraintGeometryMap, values) = ConstraintGeometryMap(
    m.names, Float64.(collect(values)), m.stars, m.angles, m.sources)

same_coordinate_map(a, b) = a === b || (
    a isa ConstraintGeometryMap && b isa ConstraintGeometryMap &&
    a.names == b.names && a.reference == b.reference &&
    length(a.stars) == length(b.stars) && all(map(same_cluster, a.stars, b.stars)) &&
    length(a.angles) == length(b.angles) && all(map(same_cluster, a.angles, b.angles)))

"""Angle of a triangle with sides `d_ij`, `d_jk` (at the central atom j) and `d_ik`."""
triangle_angle(d_ij, d_jk, d_ik) = acos(clamp(
    (d_ij^2 + d_jk^2 - d_ik^2) / (2 * d_ij * d_jk), -1.0, 1.0))

"""Connected components of the graph of `edges` (`(i, j, …)` tuples), as edge lists."""
function edge_components(edges)
    atom_edges = Dict{Int, Vector{Int}}()
    for (e, edge) in pairs(edges), atom in edge[1:2]
        push!(get!(atom_edges, atom, Int[]), e)
    end
    seen = falses(length(edges))
    components = Vector{Vector{eltype(edges)}}()
    for start in eachindex(edges)
        seen[start] && continue
        component, stack = eltype(edges)[], [start]
        seen[start] = true
        while !isempty(stack)
            e = pop!(stack)
            push!(component, edges[e])
            for atom in edges[e][1:2], next in atom_edges[atom]
                seen[next] || (seen[next] = true; push!(stack, next))
            end
        end
        push!(components, component)
    end
    return components
end

"""
The central atom of distance constraints `edges` that all share one atom (the heavier atom
of a single constraint), or `nothing` for any other topology (a chain or a ring).
"""
function star_center(edges, masses)
    if length(edges) == 1
        i, j = edges[1][1:2]
        return masses[i] >= masses[j] ? i : j
    end
    shared = intersect((Set(edge[1:2]) for edge in edges)...)
    return length(shared) == 1 ? only(shared) : nothing
end

"""
    constraint_geometry_layout(sys)

The constraint-geometry parameters of `sys` and the clusters of its constraints that a
`ConstraintGeometryMap` moves: `values` (name => value in the float type of `sys`, in the
units the constraints store), their `sources`, and the `stars` and `angles` (cluster
templates with parameter names instead of indices). See
[`constraint_geometry_parameters`](@ref).
"""
function constraint_geometry_layout(sys)
    T = Molly.float_type(sys)
    layout = (; values=Dict{String, T}(), sources=ParameterKeySource[],
              stars=Tuple{Int, Vector{Int}, Vector{String}, Int}[],
              angles=Tuple{Int, NTuple{2, Int}, NTuple{3, String}, NTuple{3, Float64}, Int}[])
    isempty(sys.constraints) && return layout
    length(sys.atoms_data) == length(sys.atoms) || return layout
    geometry = constrained_geometry(sys)
    isempty(geometry.distances) && isempty(geometry.angles) && return layout
    atoms_data = sys.atoms_data
    masses = Float64.(ustrip.(Molly.mass.(from_device(sys.atoms))))
    observed, excluded, kinds = Dict{String, T}(), Set{String}(), Dict{String, Symbol}()
    function observe!(key, value, kind)
        get!(observed, key, value) == value || push!(excluded, key)
        kinds[key] = kind
        return key
    end
    heaviest(atoms) = atoms[argmax(masses[atoms])]

    for edges in edge_components(geometry.distances)
        center = star_center(edges, masses)
        keys = [observe!(constraint_bond_key(atoms_data, i, j), T(ustrip(d)), :bond)
                for (i, j, d) in edges]
        # A chain or ring of constraints has no map that keeps its other internal
        #   coordinates: its lengths are not parameters.
        isnothing(center) && (union!(excluded, keys); continue)
        leaves = [i == center ? j : i for (i, j, _) in edges]
        push!(layout.stars, (center, leaves, keys, heaviest([center; leaves])))
    end
    for (i, j, k, d_ij, d_jk, d_ik) in geometry.angles
        lengths = T(ustrip(d_ij)), T(ustrip(d_jk))
        angle_key = constraint_angle_key(atoms_data, i, j, k)
        θ = T(something(injected_angle(angle_key, (d_ij, d_jk, d_ik)), Some(
            triangle_angle(Float64.(ustrip.((d_ij, d_jk, d_ik)))...))))
        keys = (observe!(constraint_bond_key(atoms_data, i, j), lengths[1], :bond),
                observe!(constraint_bond_key(atoms_data, j, k), lengths[2], :bond),
                observe!(angle_key, θ, :angle))
        push!(layout.angles, (j, (i, k), keys, Float64.((lengths..., θ)),
                              heaviest([j, i, k])))
    end
    for (key, value) in observed
        key in excluded && continue
        layout.values[key] = value
        T_inter, field = kinds[key] == :bond ? (HarmonicBond, :r0) : (HarmonicAngle, :θ0)
        prefix = chopsuffix(key, parameter_field_suffix(T_inter, field))
        push!(layout.sources, ParameterKeySource(key, T_inter, field, prefix, :constraint))
    end
    sort!(layout.sources; by=source -> source.key)
    return layout
end

# An angle constraint stores three distances, the third computed by Molly from the angle in
#   the system's float type; reading the angle back with acos recovers it only to a few ulps
#   (Float32: up to 1e-7 relative), so a rebuild that changed only the arms (r0 trained, θ0
#   not) would move θ0, and a rebuild from that system again. The angles that
#   `with_constraint_geometry` injected are therefore recorded by key and stored distances
#   (their exact bits), and read back as given.
const INJECTED_ANGLES = Dict{Tuple{String, NTuple{3, Float64}}, Float64}()
const INJECTED_ANGLES_LOCK = ReentrantLock()

angle_record_key(key, distances) = (String(key), Float64.(ustrip.(distances)))

"""Record `angle` as the value of `key` of an angle constraint with stored `distances`."""
record_injected_angle!(key, distances, angle) = lock(INJECTED_ANGLES_LOCK) do
    INJECTED_ANGLES[angle_record_key(key, distances)] = Float64(angle)
end

"""The angle recorded for `key` with stored `distances`, or `nothing`."""
injected_angle(key, distances) = lock(INJECTED_ANGLES_LOCK) do
    get(INJECTED_ANGLES, angle_record_key(key, distances), nothing)
end

"""
    constraint_geometry_parameters(sys) -> Dict{String, T}

The constraint-geometry parameters of `sys`: the bond lengths and angles that Molly's setup
turned into constraints (rigid water, `constraints=:hbonds`, `:hangles`), under the keys
Molly gives the same `HarmonicBond` `r0` and `HarmonicAngle` `θ0` when they are not
constrained (e.g. `inter_HB_O2/H4_r0`, `inter_HA_H4/O2/H4_θ0`), in the system's float type
and stored length units (angles in radians). The `LINCS`, `SHAKE_RATTLE` and `SETTLE`
algorithms are read (any other is an `ArgumentError`), and only constraints that form clusters around one central atom or isolated angle
constraints (a chain or ring of constraints, e.g. `:allbonds`, has no keys). A key whose
constraints have different values is left out, as Molly does for interactions. Empty without
atom metadata (`atoms_data`).
"""
constraint_geometry_parameters(sys) = constraint_geometry_layout(sys).values

"""
    ConstraintGeometryMap(sys)

The constraint-geometry map of `sys`, with the system's current constraint geometry as its
reference, or `nothing` if `sys` has no constraint-geometry parameters.
"""
function ConstraintGeometryMap(sys::System)
    layout = constraint_geometry_layout(sys)
    isempty(layout.values) && return nothing
    names = sort!(collect(keys(layout.values)))
    index = Dict(name => i for (i, name) in pairs(names))
    position(key) = get(index, key, 0)
    stars = [StarCluster(center, leaves, position.(keys), anchor)
             for (center, leaves, keys, anchor) in layout.stars if any(in(names), keys)]
    angles = [AngleCluster(center, arms, position.(keys), fixed, anchor)
              for (center, arms, keys, fixed, anchor) in layout.angles if any(in(names), keys)]
    return ConstraintGeometryMap(names, Float64[layout.values[name] for name in names],
                                 stars, angles, layout.sources)
end

"""
The coordinate map of the systems of one ensemble's states: `nothing` if they have no
constraint-geometry parameters. The states must share their constraint geometry (the same
clusters and values), since one archive mixes their frames.
"""
function context_coordinate_map(systems)
    maps = [ConstraintGeometryMap(sys) for sys in systems]
    all(m -> same_coordinate_map(m, first(maps)), maps) || throw(ArgumentError(
        "the states of one ensemble have different constraint geometry; " *
        "constraint-geometry parameters need the same constraints in every state"))
    return first(maps)
end

add_length(c, Δ, L) = c + map(x -> x * L, Δ)

function map_coordinates(m::ConstraintGeometryMap, coords, boundary, values)
    length(values) == length(m.names) || throw(DimensionMismatch(
        "$(length(values)) values for the $(length(m.names)) parameters of the map"))
    values == m.reference && return coords
    L = unit(eltype(eltype(coords)))
    C = eltype(coords)
    mapped = copy(coords)
    displacement(i, j) = Float64.(ustrip.(L, Molly.vector(coords[i], coords[j], boundary)))
    move!(atom, Δ) = (mapped[atom] = convert(C, add_length(coords[atom], Δ, L)))
    new_value(p, fixed) = p == 0 ? fixed : Float64(values[p])
    old_value(p, fixed) = p == 0 ? fixed : m.reference[p]

    for star in m.stars
        scales = [p == 0 ? 1.0 : Float64(values[p]) / m.reference[p] for p in star.parameters]
        all(==(1), scales) && continue
        Δ = [(s - 1) * displacement(star.center, leaf) for (leaf, s) in zip(star.leaves, scales)]
        shift = star.anchor == star.center ? zero(first(Δ)) :
            -Δ[findfirst(==(star.anchor), star.leaves)]
        star.anchor == star.center || move!(star.center, shift)
        for (leaf, Δ_leaf) in zip(star.leaves, Δ)
            move!(leaf, Δ_leaf + shift)
        end
    end
    for cluster in m.angles
        old = map(old_value, cluster.parameters, cluster.fixed)
        new = map(new_value, cluster.parameters, cluster.fixed)
        new == old && continue
        (ℓ1₀, ℓ2₀, θ₀), (ℓ1, ℓ2, θ) = old, new
        j, (i, k) = cluster.center, cluster.arms
        v1, v2 = displacement(j, i), displacement(j, k)
        u1, u2 = v1 / ℓ1₀, v2 / ℓ2₀
        # The frame (bisector, in-plane normal to it) is the same for the mapped arms, so the
        #   map from θ back to θ0 inverts this one.
        e_b = normalize(u1 + u2)
        w = u1 - u2
        e_p = normalize(w - dot(w, e_b) * e_b)
        a, b = cos(θ / 2) / cos(θ₀ / 2), sin(θ / 2) / sin(θ₀ / 2)
        reshaped(u) = u + (a - 1) * dot(u, e_b) * e_b + (b - 1) * dot(u, e_p) * e_p
        Δ_i = ℓ1 * reshaped(u1) - v1
        Δ_k = ℓ2 * reshaped(u2) - v2
        shift = cluster.anchor == j ? zero(Δ_i) : cluster.anchor == i ? -Δ_i : -Δ_k
        cluster.anchor == j || move!(j, shift)
        move!(i, Δ_i + shift)
        move!(k, Δ_k + shift)
    end
    return mapped
end

# The derivative of the map with respect to its parameters, as a pullback. Each atom of a
#   cluster ends at x′ = x + Δ(x; values) − Δ_anchor (Δ_center = 0), so the cotangent ḡ_q
#   of parameter q collects Σᵢ x̄ᵢ · (∂Δᵢ/∂q − ∂Δ_anchor/∂q) over the cluster's atoms.
#   Stars: Δ_leaf = (v_new/v_ref − 1)·v, so ∂Δ_leaf/∂v_new = v/v_ref. Angle clusters:
#   Δ = ℓ·R(u) − v with R(u) = u + (a − 1)(u·e_b)e_b + (b − 1)(u·e_p)e_p, so ∂Δ/∂ℓ = R(u)
#   and ∂Δ/∂θ = ℓ (a′(u·e_b)e_b + b′(u·e_p)e_p), a′ = −sin(θ/2)/(2cos(θ0/2)),
#   b′ = cos(θ/2)/(2sin(θ0/2)).
function coordinate_map_pullback(m::ConstraintGeometryMap, coords, boundary, values,
                                 coords_bar)
    length(values) == length(m.names) || throw(DimensionMismatch(
        "$(length(values)) values for the $(length(m.names)) parameters of the map"))
    L = unit(eltype(eltype(coords)))
    displacement(i, j) = Float64.(ustrip.(L, Molly.vector(coords[i], coords[j], boundary)))
    bar(i) = Float64.(coords_bar[i])
    gradient = zeros(length(m.names))
    for star in m.stars
        anchor_leaf = findfirst(==(star.anchor), star.leaves)
        # The cotangent the anchor's shift carries: every atom of the cluster moves with it
        total_bar = isnothing(anchor_leaf) ? nothing :
            bar(star.center) + sum(bar, star.leaves)
        for (k, (leaf, p)) in enumerate(zip(star.leaves, star.parameters))
            p == 0 && continue
            tangent = displacement(star.center, leaf) / m.reference[p]
            gradient[p] += dot(bar(leaf), tangent)
            k == anchor_leaf && (gradient[p] -= dot(total_bar, tangent))
        end
    end
    for cluster in m.angles
        (p1, p2, pθ) = cluster.parameters
        reference_value(p, fixed) = p == 0 ? fixed : m.reference[p]
        target_value(p, fixed) = p == 0 ? fixed : Float64(values[p])
        ℓ1₀, ℓ2₀, θ₀ = map(reference_value, cluster.parameters, cluster.fixed)
        ℓ1, ℓ2, θ = map(target_value, cluster.parameters, cluster.fixed)
        j, (i, k) = cluster.center, cluster.arms
        u1, u2 = displacement(j, i) / ℓ1₀, displacement(j, k) / ℓ2₀
        e_b = normalize(u1 + u2)
        w = u1 - u2
        e_p = normalize(w - dot(w, e_b) * e_b)
        a, b = cos(θ / 2) / cos(θ₀ / 2), sin(θ / 2) / sin(θ₀ / 2)
        da, db = -sin(θ / 2) / (2cos(θ₀ / 2)), cos(θ / 2) / (2sin(θ₀ / 2))
        reshaped(u) = u + (a - 1) * dot(u, e_b) * e_b + (b - 1) * dot(u, e_p) * e_p
        turned(u) = da * dot(u, e_b) * e_b + db * dot(u, e_p) * e_p
        # ∂Δ/∂q of the two arms (the central atom's Δ is zero)
        tangents = ((p1, reshaped(u1), zero(u1)), (p2, zero(u2), reshaped(u2)),
                    (pθ, ℓ1 * turned(u1), ℓ2 * turned(u2)))
        bar_i, bar_k = bar(i), bar(k)
        total_bar = bar(j) + bar_i + bar_k
        for (q, t_i, t_k) in tangents
            q == 0 && continue
            gradient[q] += dot(bar_i, t_i) + dot(bar_k, t_k)
            anchor_tangent = cluster.anchor == i ? t_i : cluster.anchor == k ? t_k : nothing
            isnothing(anchor_tangent) || (gradient[q] -= dot(total_bar, anchor_tangent))
        end
    end
    return gradient
end
