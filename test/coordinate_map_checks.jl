using LinearAlgebra
using Test

using Xisto
using Xisto: ConstraintGeometryMap, MappedReplaySource, MollyGradientContext,
    ObservableRequest, ReplayFrame, TSSReplayCache,
    constrained_geometry, constraint_geometry_parameters, coordinate_map_at, coordinate_map_parameters,
    coordinate_map_reference, coordinate_map_values, cpu_unitless_system, frame_geometry,
    injected_system, injected_thermo_states, map_coordinates, mapped_replay_source,
    mbar_physical_reduced_potentials, molly_gradient_context, observable_frame_values,
    parameter_index, rebuild_base_system_with_parameters, reduced_potential,
    replay_observable_values, validate_thermo_state_parameters, with_active_indices
using Molly
using Unitful
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))

# Constraint-geometry parameters and their coordinate map: the map from archived frames to
#   a candidate geometry (identity at the archive's, exact constraints at the candidate's,
#   anchors fixed, periodic images kept, invertible); sampling at a new geometry (rigid
#   water, :hbonds hexane); and replay values on mapped frames (reduced potentials, reaction
#   field and PME, a λ partition; observables) against direct evaluation of the mapped
#   coordinates. Gradients through the map: coordinate_map_gradient_checks.jl. The water
#   boxes use SETTLE (Molly's default); a twin with LINCS, and ethanol in water with SETTLE
#   plus LINCS or SHAKE_RATTLE, check that SETTLE gives the geometry of one algorithm.

const R0, THETA0 = "inter_HB_O1/H1_r0", "inter_HA_H1/O1/H1_θ0"
const WATER_FF = water_force_field()
const BOX = water_system(WATER_FF; array_type=Array,
                         nonbonded_method=SetupCoulombReactionField())
const PME_BOX = water_system(WATER_FF; array_type=Array, nonbonded_method=SetupPME())

"""Copies of `sys` after `n` constrained MD steps per frame, unitful Float32."""
function constrained_frames(sys, n_frames; n_steps=10)
    sys = deepcopy(sys)
    random_velocities!(sys, FT(300)u"K")
    integrator = VelocityVerlet(dt=FT(0.5)u"fs")
    simulate!(sys, integrator, 20; n_threads=Threads.nthreads())
    return map(1:n_frames) do _
        simulate!(sys, integrator, n_steps; n_threads=Threads.nthreads())
        (Array(sys.coords), deepcopy(sys.boundary))
    end
end

replay_frame(coords, boundary, n_states) = ReplayFrame(
    0, 1, coords, boundary, 1, 1, collect(1:n_states), zeros(Float64, n_states), 0.0,
    zeros(Float64, n_states))

"""The largest deviation of the water clusters of the map `cmap` from (r, θ) at `coords`."""
function water_geometry_error(cmap, coords, boundary, r, θ)
    error_r, error_θ = 0.0, 0.0
    for cluster in cmap.angles
        j, (i, k) = cluster.center, cluster.arms
        v1 = Float64.(ustrip.(vector(coords[j], coords[i], boundary)))
        v2 = Float64.(ustrip.(vector(coords[j], coords[k], boundary)))
        error_r = max(error_r, abs(norm(v1) - r), abs(norm(v2) - r))
        error_θ = max(error_θ, abs(acos(dot(v1, v2) / (norm(v1) * norm(v2))) - θ))
    end
    return error_r, error_θ
end

const FRAMES = constrained_frames(BOX, 3)

@testset "constraint-geometry map on water frames" begin
    cmap = ConstraintGeometryMap(BOX)
    θ0 = coordinate_map_reference(cmap)
    r0, a0 = θ0[findfirst(==(R0), cmap.names)], θ0[findfirst(==(THETA0), cmap.names)]
    # Rigid water: every molecule is an angle cluster anchored at its oxygen.
    @test length(cmap.angles) == length(BOX) ÷ 3 && isempty(cmap.stars)
    @test all(c -> c.anchor == c.center, cmap.angles)
    new = θ0 .* [0.97, 1.03]
    r_new, a_new = new[findfirst(==(R0), cmap.names)], new[findfirst(==(THETA0), cmap.names)]
    for (coords, boundary) in FRAMES
        x, b = frame_geometry(replay_frame(coords, boundary, 1), Float64)
        @test map_coordinates(cmap, x, b, θ0) === x
        error_r, error_θ = water_geometry_error(cmap, x, b, r0, a0)
        @test error_r < 1e-4 && error_θ < 1e-3
        y = map_coordinates(cmap, x, b, new)
        mapped_r, mapped_θ = water_geometry_error(cmap, y, b, r_new, a_new)
        @test mapped_r <= 2 * error_r + 1e-12 && mapped_θ <= 2 * error_θ + 1e-12
        @test all(c -> y[c.center] == x[c.center], cmap.angles)
        # Each atom moves by the geometry change only, in its own periodic image.
        @test maximum(norm.(y .- x)) < 0.01
        # Inverse map
        z = map_coordinates(coordinate_map_at(cmap, new), y, b, θ0)
        @test maximum(norm.(z .- x)) < 1e-12
    end

    # A molecule split across the boundary: moving one hydrogen by a box vector moves its
    #   mapped position by the same vector and changes nothing else.
    x, b = frame_geometry(replay_frame(FRAMES[1]..., 1), Float64)
    cluster = first(cmap.angles)
    h = first(cluster.arms)
    shift = SVector(b.side_lengths[1], 0.0, 0.0)
    split = copy(x)
    split[h] += shift
    @test norm(split[h] - split[cluster.center]) > b.side_lengths[1] / 2
    y, y_split = map_coordinates(cmap, x, b, new), map_coordinates(cmap, split, b, new)
    @test y_split[h] ≈ y[h] + shift atol=1e-12
    @test all(i -> i == h || y_split[i] == y[i], eachindex(y))
end

@testset "sampling at a new constraint geometry" begin
    θ = FFParameterSet(BOX)
    template = deepcopy(BOX)
    unchanged = rebuild_base_system_with_parameters(template, θ; parameter_names=[R0, THETA0])
    @test unchanged.constraints === template.constraints && unchanged.coords === template.coords
    moved = copy(θ)
    moved[R0] *= FT(1.02)
    moved[THETA0] *= FT(0.97)
    rebuilt = rebuild_base_system_with_parameters(deepcopy(BOX), moved;
                                                  parameter_names=[R0, THETA0])
    rebuilt_start = deepcopy(rebuilt)
    @test typeof(rebuilt) == typeof(BOX)
    @test constraint_geometry_parameters(rebuilt)[R0] ≈ moved[R0]
    @test constraint_geometry_parameters(rebuilt)[THETA0] ≈ moved[THETA0] rtol=1e-6
    cmap = ConstraintGeometryMap(rebuilt)
    # The coordinates are mapped (oxygens fixed), then constrained MD keeps the new geometry.
    @test all(c -> rebuilt.coords[c.center] == BOX.coords[c.center], cmap.angles)
    @test rebuilt.coords != BOX.coords
    random_velocities!(rebuilt, FT(300)u"K")
    simulate!(rebuilt, VelocityVerlet(dt=FT(0.5)u"fs"), 20; n_threads=Threads.nthreads())
    error_r, error_θ = water_geometry_error(cmap, rebuilt.coords, rebuilt.boundary,
                                            moved[R0], moved[THETA0])
    @test error_r < 1e-4 && error_θ < 1e-3
    # Far below the change itself
    @test error_r < 0.1 * abs(moved[R0] - θ[R0]) && error_θ < 0.1 * abs(moved[THETA0] - θ[THETA0])

    # Through an ensemble's injection: every state at the new geometry, checked by name.
    ensemble = water_ensemble(water_thermo_states(BOX))
    states, injected = injected_thermo_states(ensemble, moved; parameter_names=[R0, THETA0])
    @test injected == [R0, THETA0]
    @test validate_thermo_state_parameters(states, moved; parameter_names=injected)
    @test all(ts -> ConstraintGeometryMap(ts.system).reference ≈ cmap.reference, states)
    @test all(ts -> ts.system.coords == rebuilt_start.coords, states)

    # Training r0 only, across two rebuilds (the second from the first's system): the
    #   untrained angle reads back bit-identical, although its constraint's third distance
    #   changed with the arms (an acos of it alone drifts by an ulp).
    once = copy(θ)
    once[R0] *= FT(1.01)
    first_rebuild = rebuild_base_system_with_parameters(deepcopy(BOX), once;
                                                        parameter_names=[R0])
    twice = copy(FFParameterSet(first_rebuild))
    twice[R0] = θ[R0] * FT(1.02)
    second_rebuild = rebuild_base_system_with_parameters(deepcopy(first_rebuild), twice;
                                                         parameter_names=[R0])
    for sys in (first_rebuild, second_rebuild)
        @test constraint_geometry_parameters(sys)[THETA0] === θ[THETA0]
        @test FFParameterSet(sys)[THETA0] === θ[THETA0]
    end
    @test constraint_geometry_parameters(second_rebuild)[R0] === twice[R0]
end

@testset "sampling at new C–H lengths (:hbonds, LINCS and SHAKE_RATTLE)" begin
    hexane_ff = MolecularForceField(
        joinpath(INPUT_DIR, "ffields", "hexane_garnet.xml"); float_type=FT, units=true,
        custom_residue_templates=joinpath(INPUT_DIR, "ffields", "hexane_garnet_resides.xml"))
    for algorithm in (SetupLINCS(), SetupSHAKE_RATTLE())
        sys = System(joinpath(INPUT_DIR, "structures", "hexane_garnet_vac.pdb"), hexane_ff;
                     boundary=CubicBoundary(FT(3)u"nm"), hydrogen_mass=3, float_type=FT,
                     constraints=:hbonds, constraint_algorithm=algorithm)
        hbonds = constraint_geometry_parameters(sys)
        @test !isempty(hbonds)
        # The algorithm is rebuilt with its own type and settings, and the bonds hold after
        #   constrained MD from the mapped coordinates.
        moved = copy(FFParameterSet(sys))
        foreach(name -> moved[name] *= FT(1.04), keys(hbonds))
        rebuilt = rebuild_base_system_with_parameters(deepcopy(sys), moved;
                                                      parameter_names=collect(keys(hbonds)))
        @test typeof(rebuilt.constraints) == typeof(sys.constraints)
        cmap = ConstraintGeometryMap(rebuilt)
        @test coordinate_map_reference(cmap) ≈ [moved[name] for name in cmap.names]
        random_velocities!(rebuilt, FT(300)u"K")
        simulate!(rebuilt, VelocityVerlet(dt=FT(0.5)u"fs"), 20; n_threads=1)
        for star in cmap.stars, (leaf, p) in zip(star.leaves, star.parameters)
            d = norm(ustrip.(vector(rebuilt.coords[star.center], rebuilt.coords[leaf],
                                    rebuilt.boundary)))
            @test abs(d - moved[cmap.names[p]]) < 1e-5
        end
    end
end

"""Whether `sys` satisfies its constraints, to each algorithm's tolerance, after one step."""
function constrained_after_step(sys)
    sys = deepcopy(sys)
    random_velocities!(sys, FT(300)u"K")
    simulate!(sys, VelocityVerlet(dt=FT(0.5)u"fs"), 1; n_threads=1)
    return check_position_constraints(sys)
end

@testset "SETTLE gives the constraint geometry of LINCS (rigid water)" begin
    lincs_box = System(WATER_MODELS[WATER_MODEL].box,
        dispersion_correction_force_field(WATER_FF, DISPERSION_CORRECTION); array_type=Array,
        nonbonded_method=SetupCoulombReactionField(), constraints=:none, rigid_water=true,
        hydrogen_mass=3, float_type=FT, constraint_algorithm=SetupLINCS())
    @test BOX.constraints isa Tuple{Molly.SETTLE} && lincs_box.constraints isa Tuple{Molly.LINCS}
    θ = FFParameterSet(BOX)
    @test constraint_geometry_parameters(BOX) == constraint_geometry_parameters(lincs_box)
    @test keys(θ) == keys(FFParameterSet(lincs_box)) && values(θ) == values(FFParameterSet(lincs_box))
    # Both, only the arms or only the angle moved: the same stored geometry and mapped
    #   coordinates as LINCS, the untrained value read back exactly, and the new constraints
    #   held by SETTLE after one step.
    for names in ([R0, THETA0], [R0], [THETA0])
        moved = copy(θ)
        R0 in names && (moved[R0] *= FT(1.02))
        THETA0 in names && (moved[THETA0] *= FT(0.97))
        settle, lincs = (rebuild_base_system_with_parameters(deepcopy(sys), moved;
                                                             parameter_names=names)
                         for sys in (BOX, lincs_box))
        @test typeof(settle.constraints) == typeof(BOX.constraints)
        @test constrained_geometry(settle) == constrained_geometry(lincs)
        geometry = constraint_geometry_parameters(settle)
        @test geometry == constraint_geometry_parameters(lincs)
        @test geometry[R0] === moved[R0] && geometry[THETA0] === moved[THETA0]
        @test settle.coords == lincs.coords != BOX.coords
        @test constrained_after_step(settle)
    end
end

@testset "SETTLE with $(nameof(typeof(inner))): the geometry of $(nameof(typeof(inner))) alone (ethanol in water)" for inner in (SetupLINCS(), SetupSHAKE_RATTLE())
    data_dir = joinpath(dirname(pathof(Molly)), "..", "data")
    ff = MolecularForceField(joinpath(data_dir, "force_fields", "testing", "ethanol_garnet.xml");
        custom_residue_templates=joinpath(data_dir, "force_fields", "testing",
                                          "ethanol_garnet_residues.xml"),
        units=true, float_type=FT)
    build(constraint_algorithm) = System(joinpath(data_dir, "ethanol_solv.pdb"), ff;
        array_type=Array, nonbonded_method=SetupCoulombReactionField(), constraints=:hbonds,
        rigid_water=true, hydrogen_mass=3, float_type=FT, constraint_algorithm)
    plain, settle = build(inner), build(SetupSETTLE(constraint_algorithm=inner))
    algorithm_names(sys) = map(ca -> nameof(typeof(ca)), sys.constraints)
    @test algorithm_names(settle) == (:SETTLE, only(algorithm_names(plain)))
    geometry = constraint_geometry_parameters(plain)
    # The water's arms and angle and the ethanol's X–H lengths
    @test count(endswith("_θ0"), keys(geometry)) == 1 && length(geometry) > 2
    @test constraint_geometry_parameters(settle) == geometry
    moved = copy(FFParameterSet(settle))
    foreach(name -> moved[name] *= FT(1.03), keys(geometry))
    rebuilt_settle, rebuilt_plain = (
        rebuild_base_system_with_parameters(deepcopy(sys), moved;
                                            parameter_names=collect(keys(geometry)))
        for sys in (settle, plain))
    @test typeof(rebuilt_settle.constraints) == typeof(settle.constraints)
    new_geometry = constraint_geometry_parameters(rebuilt_settle)
    @test new_geometry == constraint_geometry_parameters(rebuilt_plain)
    @test all(name -> isapprox(new_geometry[name], moved[name]; rtol=1e-6), keys(geometry))
    @test rebuilt_settle.coords == rebuilt_plain.coords
    @test constrained_after_step(rebuilt_settle)
end

# Every reading of a system's constraint geometry (parameters, map, rebuild checks) goes
#   through `constrained_geometry`; Molly's `System` would need its whole constraint
#   interface from a new algorithm, so it is checked on the constraints alone.
struct UnknownConstraints end

@testset "a constraint algorithm Xisto does not know is refused" begin
    @test_throws ArgumentError constrained_geometry(
        (; constraints=(only(BOX.constraints), UnknownConstraints())))
end

"""u_k at frame `frame` evaluated directly: a unitless Float64 copy of `ts`'s system at the
mapped coordinates with `params` injected through a fresh plan and fresh neighbours."""
function direct_reduced_potential(ts, params, coords, boundary)
    sys = System(cpu_unitless_system(ts.system, Float64); coords, boundary)
    sys = Molly.inject_gradients(sys, params, Molly.ParameterPlan(sys, params), coords)
    energy = potential_energy(sys, find_neighbors(sys; n_threads=1); n_threads=1)
    return reduced_potential(ts, energy, boundary)
end

@testset "replay values on mapped frames: $label" for (label, box, lambda) in (
        ("reaction field", BOX, false), ("PME", PME_BOX, false),
        ("reaction field λ partition", BOX, true))
    states = if lambda
        integrator = first(tss_integrators(; dt=DT, temperature=SOLVATION_TEMPERATURE,
            pressure=P0, float_type=FT, boundary=box.boundary))
        alchemical_tss_states(box, SOLUTE_ATOMS, integrator, Array;
                              lambda_schedule=FT[1, 0.4, 0])
    else
        water_thermo_states(box)[1:2]
    end
    # A copy of the last state at another temperature and pressure: the same Hamiltonian,
    #   whose reduced potentials share the energy of the other's
    last_state = states[end]
    states = [states; ThermoState(last_state.system, last_state.integrator;
                                  temperature=FT(320)u"K", pressure=FT(4000)u"bar",
                                  name="$(last_state.name)_4kbar")]
    ctx = molly_gradient_context(states)
    lambda && @test !isnothing(ctx.partition)
    cmap = ctx.coordinate_map
    @test cmap isa ConstraintGeometryMap && coordinate_map_reference(cmap) ==
          [ctx.params[name] for name in coordinate_map_parameters(cmap)]
    frames = [replay_frame(coords, boundary, length(states)) for (coords, boundary) in FRAMES]
    params = copy(ctx.params)
    params["atom_O1_σ"] *= 1.01
    # Archive geometry: no map, the same values as a context without a map
    plain = MollyGradientContext(ctx.thermo_states, ctx.params, ctx.plans,
        ctx.gradient_float_type, ctx.atom_charge_storage_type, ctx.active_indices,
        ctx.partition, nothing)
    @test mapped_replay_source(ctx, frames, params) === frames
    @test mbar_physical_reduced_potentials(ctx, frames, params; check_archive=false) ==
          mbar_physical_reduced_potentials(plain, frames, params; check_archive=false)

    params[R0] *= 1.02
    params[THETA0] *= 0.98
    mapped = mapped_replay_source(ctx, frames, params)
    @test mapped isa MappedReplaySource && mapped.source === frames
    @test mapped_replay_source(ctx, mapped, params) === mapped
    @test mapped_replay_source(ctx, mapped, ctx.params) === frames
    u = mbar_physical_reduced_potentials(ctx, frames, params; check_archive=false)
    # Through Xisto's frame workers (also the λ partition's), not only Molly's assembly
    u_workers = mbar_physical_reduced_potentials(ctx, frames, params; check_archive=false,
                                                 worker_contexts=[ctx])
    values = coordinate_map_values(cmap, params)
    for (frame_i, frame) in pairs(frames), (k, ts) in pairs(ctx.thermo_states)
        x, b = frame_geometry(frame, Float64)
        expected = direct_reduced_potential(ts, params, map_coordinates(cmap, x, b, values), b)
        @test isapprox(u[frame_i, k], expected; rtol=1e-10)
        @test isapprox(u_workers[frame_i, k], expected; rtol=1e-10)
        @test !isapprox(u[frame_i, k], direct_reduced_potential(ts, params, x, b); rtol=1e-6)
    end
    # ReducedPotential requests served from those values (the map's log-Jacobian added
    #   back) equal their own evaluation on the mapped frames.
    requests = [[(ReducedPotential(per=3), k) for k in eachindex(states)];
                (ReducedPotential(per=3, state=1), length(states))]
    evaluated = observable_frame_values(ctx, frames, params, requests)
    for physical_u in (u, u_workers)
        served = observable_frame_values(ctx, frames, params, requests;
                                         physical_reduced_potentials=physical_u)
        @test all(isapprox.(served, evaluated; rtol=1e-12))
    end
    # A cache that keeps neighbour lists gets fresh ones for the mapped geometry.
    geometries = [frame_geometry(frame, Float64) for frame in frames]
    cache = TSSReplayCache(frames, geometries, [collect(eachindex(frames))],
                           Vector{Any}(nothing, length(frames)))
    @test mbar_physical_reduced_potentials(ctx, cache, ctx.params; check_archive=false) ≈
          mbar_physical_reduced_potentials(ctx, frames, ctx.params; check_archive=false) rtol=1e-12
    mapped_cache = mapped_replay_source(ctx, cache, params)
    @test mapped_cache.neighbors !== cache.neighbors && all(isnothing, mapped_cache.neighbors)
    @test mbar_physical_reduced_potentials(ctx, cache, params; check_archive=false) ≈ u rtol=1e-12

    # Observables: the parameter-dependent dipole and the parameter-independent RDF.
    # Pairs of atoms of different molecules (oxygens stay where they are)
    pairs_ = [(i, j) for i in 1:300 for j in (i + 1):300 if (i - 1) ÷ 3 != (j - 1) ÷ 3]
    rdf = BinnedRDF(pairs_, collect(range(0.1, 0.6; length=101)))
    logged = [rdf(System(cpu_unitless_system(BOX, Float64); coords=x, boundary=b))
              for (x, b) in geometries]
    # Geometry not trained: at θ0 the logged values; trained (every parameter of `ctx` is
    #   active): re-evaluated there too, on the same copies as the candidates
    untrained = with_active_indices(ctx, [parameter_index(ctx.params, "atom_O1_σ")])
    recomputed = observable_frame_values(ctx, frames, params, rdf, 1; logged)
    dipoles = observable_frame_values(ctx, frames, params, DipoleStatistics(), 1)
    for (frame_i, (x, b)) in pairs(geometries)
        y = map_coordinates(cmap, x, b, values)
        sys = injected_system(ctx, params, 1, y, b)
        @test recomputed[frame_i] == rdf(sys)
        @test dipoles[frame_i] ≈ dielectric_statistics(sys) rtol=1e-12
    end
    @test recomputed != logged
    sources = (rdf=ObservableRequest(rdf, 1, :observable_1),
               dipole=ObservableRequest(DipoleStatistics(), 1, :observable_2))
    observed = (rdf=logged, dipole=observable_frame_values(ctx, frames, ctx.params,
                                                             DipoleStatistics(), 1))
    @test replay_observable_values(observed, sources, untrained, frames,
                                   ctx.params).rdf === logged
    replayed = replay_observable_values(observed, sources, ctx, frames, params)
    @test replayed.rdf == recomputed
    @test replayed.dipole ≈ dipoles rtol=1e-12

end
