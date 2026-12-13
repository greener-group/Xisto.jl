using LinearAlgebra
using Random
using Test

using Xisto
using Xisto: AngleCluster, ConstraintGeometryMap, ObservableRequest, ParameterKeySource,
    ReplayFrame, StarCluster,
    active_parameter_names, add_tss_replay_gradients, coordinate_map_at,
    coordinate_map_pullback, coordinate_map_reference,
    cpu_unitless_system, enzyme_observable_coordinate_gradient, frame_geometry,
    geometry_mbar_gradient_rows!, map_coordinates, mapped_replay_source,
    mbar_hamiltonian_groups, mbar_physical_reduced_potentials, molly_gradient_context,
    observable_direct_gradients, observable_frame_values, parameter_index,
    replay_source_geometry, summarize_candidate_tss_replay_frames,
    summarize_tss_replay_frames, tss_replay_cache, with_active_indices
using Molly
using Unitful
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))

# Replay gradients through the constraint-geometry map. The total
#   derivative of a replayed reduced potential, ∂u/∂θ at the mapped coordinates plus the
#   map's pullback of ∂u/∂x′ = −βF, against fourth-order central differences of the
#   replayed reduced potentials themselves, for the geometry (O–H length, H–O–H angle) and,
#   at the same mapped candidate, an O σ and an H charge. On a water cluster in vacuum (no
#   cutoff, a smooth energy) they agree to round-off; in the periodic boxes the energy is
#   not smooth along a geometry step (pairs cross the cutoffs, where the reaction field's
#   force and the double exponential are discontinuous, and PME's real space jumps by
#   erfc(βr_c)), which limits the differences there (PME with Molly's default tolerance:
#   not usable; with a tight one and exact erfc: 1e-5). Then replayed averages and free
#   energies on the cluster, and the observables' coordinate terms (dipole
#   statistics, the smoothed RDF) on the box.

const R0, THETA0 = "inter_HB_O1/H1_r0", "inter_HA_H1/O1/H1_θ0"
const NAMES = [R0, THETA0, "atom_O1_σ", "atom_H1_charge"]
const GEOMETRY_RTOL = 1e-5          # periodic boxes: cutoff kinks (see above)
const SMOOTH_RTOL = 1e-8            # the vacuum cluster and non-geometry parameters

"""
A cluster of the `n` waters of the Garnet box nearest to its first water: in vacuum, or with
`nonbonded_method` in a periodic 3 nm box.
"""
function cluster_system(n; nonbonded_method=nothing)
    lines = filter(l -> startswith(l, "HETATM"), readlines(WATER_PDB))
    xyz(l) = parse.(Float64, (l[31:38], l[39:46], l[47:54]))
    oxygens = 1:3:length(lines)
    distances = [norm(xyz(lines[i]) .- xyz(lines[1])) for i in oxygens]
    chosen = sort(oxygens[sortperm(distances)[1:n]])
    return mktempdir() do dir
        path = joinpath(dir, "cluster.pdb")
        open(path, "w") do io
            isnothing(nonbonded_method) ||
                println(io, "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1")
            for (k, i) in enumerate(chosen), a in 0:2
                l = lines[i + a]
                println(io, l[1:6], lpad(3(k - 1) + a + 1, 5), l[12:22], lpad(k, 4), l[27:end])
            end
            println(io, "END")
        end
        ff = water_force_field(; dispersion_correction=false)
        isnothing(nonbonded_method) ? base_tss_system(path, Array; ff, float_type=FT,
            is_vacuum=true, constraints=:none, rigid_water=true) :
            System(path, ff; array_type=Array, nonbonded_method, constraints=:none,
                   rigid_water=true, float_type=FT)
    end
end

const BOX = water_system(water_force_field(); array_type=Array,
                         nonbonded_method=SetupCoulombReactionField())
# BOX with LINCS instead of Molly's default SETTLE for its rigid water
const LINCS_BOX = System(WATER_MODELS[WATER_MODEL].box,
    dispersion_correction_force_field(water_force_field(), DISPERSION_CORRECTION);
    array_type=Array, nonbonded_method=SetupCoulombReactionField(), constraints=:none,
    rigid_water=true, hydrogen_mass=3, float_type=FT, constraint_algorithm=SetupLINCS())
const CLUSTER = cluster_system(12)

frame(sys, coords, n_states; active_state=1, reduced_potentials=zeros(n_states)) =
    ReplayFrame(0, 1, Array(coords), deepcopy(sys.boundary), active_state, 1,
                collect(1:n_states), reduced_potentials, 0.0, fill(1 / n_states, n_states))

"""Coordinates of `sys` moved at random by about 0.003 nm (a frame off its constraints)."""
perturbed(sys, rng) =
    [c .+ FT(0.003) .* randn(rng, SVector{3, FT}) .* oneunit(c[1]) for c in sys.coords]

function training_context(states)
    ctx = molly_gradient_context(states)
    return with_active_indices(ctx, sort([parameter_index(ctx.params, n) for n in NAMES]))
end

"""A candidate: the geometry moved (and so the frames mapped)."""
function candidate(ctx)
    params = copy(ctx.params)
    params[R0] *= 1.01
    params[THETA0] *= 0.995
    return params
end

# One NPT state at 25 °C on `sys` itself (`water_thermo_states` deep-copies the box into 28
#   states, and every copy of a PME re-plans its FFTs)
box_state(sys) = ThermoState(sys, temperature_integrator(TEMPERATURES_K[12], sys.boundary);
                             temperature=TEMPERATURES_K[12], pressure=P0, name="25C")

fourth_order(f, h) = (-f(2h) .+ 8f(h) .- 8f(-h) .+ f(-2h)) ./ 12h

"""The pullback of `m` at `x` against central differences of `map_coordinates`."""
function check_pullback(m, x, b, rng)
    for values in (coordinate_map_reference(m),
                   coordinate_map_reference(m) .* (0.98 .+ 0.04 .* rand(rng, length(m.names))))
        x̄ = [randn(rng, SVector{3, Float64}) for _ in x]
        pullback = coordinate_map_pullback(m, x, b, values, x̄)
        for j in eachindex(values)
            h = 1e-6 * values[j]
            shifted(d) = map_coordinates(m, x, b, setindex!(copy(values), values[j] + d, j))
            fd = sum(dot.(x̄, (shifted(h) .- shifted(-h)) ./ 2h))
            @test isapprox(pullback[j], fd; rtol=1e-6)
        end
    end
end

const HEXANE = System(joinpath(INPUT_DIR, "structures", "hexane_garnet.pdb"),
    MolecularForceField(joinpath(INPUT_DIR, "ffields", "hexane_garnet.xml"); float_type=FT,
        units=true,
        custom_residue_templates=joinpath(INPUT_DIR, "ffields", "hexane_garnet_resides.xml"));
    array_type=Array, constraints=:hbonds, constraint_algorithm=SetupLINCS(),
    hydrogen_mass=3, float_type=FT)

@testset "map pullback against finite differences" begin
    rng = Xoshiro(1)
    # Rigid water (angle clusters anchored at the centre) and :hbonds hexane (stars of one
    #   to three hydrogens anchored at the carbon)
    for sys in (BOX, CLUSTER, HEXANE)
        m = ConstraintGeometryMap(sys)
        @test !isempty(m.angles) || !isempty(m.stars)
        x, b = frame_geometry(frame(sys, perturbed(sys, rng), 1), Float64)
        check_pullback(m, x, b, rng)
    end
    # Anchors other than the centre and unequal arms: a star anchored at a leaf and an angle
    #   cluster anchored at an arm, with different arm parameters.
    b = CubicBoundary(3.0)
    x = [SVector(1.0, 1.0, 1.0), SVector(1.1, 1.0, 1.0), SVector(1.0, 1.11, 1.02),
         SVector(2.0, 2.0, 2.0), SVector(2.11, 2.01, 2.0), SVector(1.96, 2.11, 2.02)]
    names = ["a", "b", "c", "θ"]
    reference = [0.1, 0.11, 0.12, 1.9]
    m = ConstraintGeometryMap(names, reference, [StarCluster(1, [2, 3], [1, 2], 3)],
                              [AngleCluster(4, (5, 6), (2, 3, 4), (0.11, 0.12, 1.9), 6)],
                              ParameterKeySource[])
    check_pullback(m, x, b, rng)
    values = [0.105, 0.115, 0.118, 1.95]
    y = map_coordinates(m, x, b, values)
    @test y[3] == x[3] && y[6] == x[6]                   # the anchors stay
    @test norm(y[2] - y[1]) ≈ norm(x[2] - x[1]) * values[1] / reference[1]
    @test norm(y[3] - y[1]) ≈ norm(x[3] - x[1]) * values[2] / reference[2]
    @test maximum(norm.(map_coordinates(coordinate_map_at(m, values), y, b, reference) .- x)) <
          1e-12
end

"""
The total-derivative rows of the replay at one mapped frame against central differences of
the replayed reduced potentials, every state and active parameter.
"""
function check_rows(states, coords; geometry_rtol)
    ctx = training_context(states)
    names = active_parameter_names(ctx)
    params = candidate(ctx)
    n = length(states)
    frames = [frame(first(states).system, coords, n)]
    source = mapped_replay_source(ctx, frames, params)
    @test source isa Xisto.MappedReplaySource
    rows = [zeros(1, length(names)) for _ in 1:n]
    x, b = replay_source_geometry(ctx, source, 1)
    geometry_mbar_gradient_rows!(rows, 1, ctx, x, b, collect(1:n), params,
                                 mbar_hamiltonian_groups(ctx, collect(1:n)); frame=(source, 1))
    for (j, name) in pairs(names)
        value = params[name]
        replayed(d) = mbar_physical_reduced_potentials(
            ctx, frames, setindex!(copy(params), value + d, name); check_archive=false)[1, :]
        fd = fourth_order(replayed, 1e-4 * abs(value))
        rtol = name in (R0, THETA0) ? geometry_rtol : SMOOTH_RTOL
        for k in 1:n
            @test isapprox(rows[k][1, j], fd[k]; rtol)
        end
    end
    return rows
end

@testset "total derivatives of replayed reduced potentials through the map" begin
    rng = Xoshiro(2)
    cluster_state = ThermoState(CLUSTER, VelocityVerlet(dt=FT(1)u"fs");
                                temperature=FT(298.15)u"K", name="cluster")
    check_rows([cluster_state], perturbed(CLUSTER, rng); geometry_rtol=SMOOTH_RTOL)
    coords = perturbed(BOX, rng)
    @test BOX.constraints isa Tuple{Molly.SETTLE}
    rows = check_rows(water_thermo_states(BOX)[[1, 12]], coords; geometry_rtol=GEOMETRY_RTOL)
    # The LINCS box gives the same rows at the same configuration.
    lincs_rows = check_rows(water_thermo_states(LINCS_BOX)[[1, 12]], coords;
                            geometry_rtol=GEOMETRY_RTOL)
    @test all(k -> isapprox(lincs_rows[k], rows[k]; rtol=1e-12), eachindex(rows))
    integrator = first(tss_integrators(; dt=DT, temperature=SOLVATION_TEMPERATURE, pressure=P0,
                                       float_type=FT, boundary=BOX.boundary))
    lambda_states = alchemical_tss_states(BOX, SOLUTE_ATOMS, integrator, Array;
                                          lambda_schedule=FT[1, 0.4, 0])
    @test !isnothing(molly_gradient_context(lambda_states).partition)
    check_rows(lambda_states, coords; geometry_rtol=GEOMETRY_RTOL)
    # PME on a periodic cluster (few pairs near the cutoff, so no jump of erfc(βr_c) inside
    #   the differences), with exact erfc: to round-off.
    cluster = cluster_system(12; nonbonded_method=SetupPME(approximate_erfc=false))
    check_rows([box_state(cluster)], perturbed(cluster, rng); geometry_rtol=1e-7)
end

@testset "replayed averages and free energies through the map (PME cluster)" begin
    rng = Xoshiro(3)
    cluster = cluster_system(12; nonbonded_method=SetupPME(approximate_erfc=false))
    states = [ThermoState(deepcopy(cluster), temperature_integrator(T, cluster.boundary);
                          temperature=T, pressure=P0, name="$(T)")
              for T in (FT(290)u"K", FT(310)u"K")]
    state = TSSState(states)
    ctx = training_context(states)
    names = active_parameter_names(ctx)
    raw = [frame(cluster, perturbed(cluster, rng), 2; active_state=1 + i % 2) for i in 1:12]
    physical_u = mbar_physical_reduced_potentials(ctx, raw, ctx.params; check_archive=false)
    frames = [frame(cluster, f.coordinates, 2; active_state=f.active_state,
                    reduced_potentials=physical_u[i, :]) for (i, f) in pairs(raw)]
    cache = tss_replay_cache(state, frames, Float64)
    sources = (energy=ObservableRequest(ReducedPotential(), 1, nothing),
               dipole=ObservableRequest(DipoleStatistics(), 1, :dipole))
    reference = summarize_tss_replay_frames(
        state, cache; observable_values=(energy=nothing, dipole=nothing),
        observable_sources=sources, compute_gradients=false, context=ctx,
        params=ctx.params, physical_reduced_potentials=physical_u, log_replay_phases=false)
    replayed(params) = summarize_candidate_tss_replay_frames(
        state, cache, ctx, params; observable_values=reference.observable_values,
        observable_sources=sources, mbar_reference=reference.mbar_reference)
    params = candidate(ctx)
    summary = add_tss_replay_gradients(state, replayed(params); params, context=ctx,
        active_indices=ctx.active_indices, observable_names=(:energy, :dipole),
        log_replay_phases=false)
    for (j, name) in pairs(names)
        value = params[name]
        shifted(d) = replayed(setindex!(copy(params), value + d, name))
        h = 1e-5 * abs(value)
        fd(f) = fourth_order(d -> f(shifted(d)), h)
        g_energy = summary.observable_gradients.energy.gradients[:, j]
        g_dipole = summary.observable_gradients.dipole.gradients[:, j]
        g_F = summary.free_energy_gradients.gradients[:, j]
        @test isapprox(g_energy, fd(s -> s.observable_averages.energy.averages); rtol=1e-6)
        @test isapprox(reduce(vcat, g_dipole),
                       reduce(vcat, fd(s -> s.observable_averages.dipole.averages));
                       rtol=1e-6, atol=1e-9)
        @test isapprox(g_F[2], fd(s -> s.replay_free_energies.free_energies)[2]; rtol=1e-6)
    end
end

@testset "observable coordinate terms through the map" begin
    rng = Xoshiro(4)
    ctx = training_context([box_state(BOX)])
    names = active_parameter_names(ctx)
    params = candidate(ctx)
    frames = [frame(BOX, perturbed(BOX, rng), 1) for _ in 1:2]
    pairs_ = intermolecular_pairs(BOX, "H", "O")[1:20_000]
    edges = collect(rdf_bin_edges(EXPERIMENTAL_RDFS.ho, FT))[1:61]
    rdf = SmoothedRDF(pairs_, edges)
    logged_rdf = [rdf(System(cpu_unitless_system(BOX, Float64);
                             coords=frame_geometry(f, Float64)[1])) for f in frames]
    # Enzyme's coordinate gradient (used for observables without a hand-written one) against
    #   the dipole statistics' hand-written one.
    sys = System(cpu_unitless_system(BOX, Float64); coords=frame_geometry(frames[1], Float64)[1])
    hand = Xisto.observable_coordinate_gradient(DipoleStatistics(), sys, nothing)
    enzyme = enzyme_observable_coordinate_gradient(DipoleStatistics(), sys, nothing, 0)
    @test all(k -> isapprox(reduce(vcat, hand[k]), reduce(vcat, enzyme[k]); rtol=1e-10,
                            atol=1e-10), 1:5)
    for (label, obs, logged) in (("dipole", DipoleStatistics(), nothing),
                                 ("smoothed RDF", rdf, logged_rdf))
        direct = observable_direct_gradients(ctx, frames, params, obs, 1)
        @test size(direct) == (length(frames), length(names))
        for (j, name) in pairs(names)
            value = params[name]
            replayed_values(d) = observable_frame_values(
                ctx, frames, setindex!(copy(params), value + d, name), obs, 1; logged)
            fd = fourth_order(replayed_values, 1e-6 * abs(value))
            for f in eachindex(frames)
                scale = max(maximum(abs, fd[f]), 1e-12)
                # The absolute floor sits above the finite-difference rounding noise
                #   (about 1e-9 here) for entries whose true derivative is zero.
                @test maximum(abs, direct[f, j] .- fd[f]) <= 1e-6 * scale + 1e-8
            end
        end
    end
end

# With the geometry trained, coordinate-reading observables are evaluated at the archive's
#   own geometry on the same unitless copies as at the candidates (not taken from the
#   logged values, which differ by rounding), so that a geometry step has no spurious jump.
@testset "coordinate observables at the archive's geometry when the geometry is trained" begin
    rng = Xoshiro(6)
    ts = box_state(BOX)
    trained = training_context([ts])
    untrained = let ctx = molly_gradient_context([ts])
        with_active_indices(ctx, [parameter_index(ctx.params, "atom_O1_σ")])
    end
    frames = [frame(BOX, perturbed(BOX, rng), 1) for _ in 1:2]
    pairs_ = intermolecular_pairs(BOX, "O", "O")[1:5_000]
    rdf = BinnedRDF(pairs_, collect(rdf_bin_edges(EXPERIMENTAL_RDFS.oo, FT)))
    logged = [fill(-1.0, length(EXPERIMENTAL_RDFS.oo)) for _ in frames]
    @test observable_frame_values(untrained, frames, untrained.params, rdf, 1; logged) === logged
    direct = [rdf(System(cpu_unitless_system(BOX, Float64); coords=frame_geometry(f, Float64)[1]))
              for f in frames]
    @test observable_frame_values(trained, frames, trained.params, rdf, 1; logged) == direct
end

# A problem that trains the geometry refuses, when it is built, a fitted target whose
#   observable has no coordinate term (the binned RDF), rather than after a sampled epoch.
@testset "fitted binned RDF with the geometry trained is refused when the problem is built" begin
    fit = FitParameters(bounds=Dict(R0 => 0.05, THETA0 => 0.05),
                        regularization=RegularizationSettings())
    @test_throws ArgumentError build_problem(; array_type=Array, families=(:rdf,),
        parameters=fit, nonbonded_method=SetupCoulombReactionField())
    # Monitored, the binned RDF needs no gradient: only its values on unitless copies, which
    #   agree with the unitful ones
    @test build_problem(; array_type=Array, families=(:density,), monitored_families=(:rdf,),
                        parameters=fit, nonbonded_method=SetupCoulombReactionField()) isa
          RefinementProblem
end
