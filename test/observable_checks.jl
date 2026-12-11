using LinearAlgebra
using Random
using Test

using Molly
using Unitful
using Xisto
using Xisto: MBARReplayWeights, ObservableRequest, ReducedPotentialDirectGradientScales,
    ReplayFrame, active_parameter_names, candidate_geometry_mbar_reduced_potentials,
    depends_on_parameters, frame_geometry, frame_paired_logger, injected_reduced_potential,
    injected_system, local_replay_gradient_cache, local_replay_observable_gradients,
    mbar_hamiltonian_groups, mbar_physical_reduced_potentials, molly_gradient_context,
    observable, observable_direct_gradients, observable_frame_values, observable_signature,
    parameter_atoms, parameter_names, reduced_potential_gradient, reference_conversion,
    replay_observable_values, state_index, streaming_frame_neighbors, TSSReplayCache

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FT = Float32
const WATER_FF = MolecularForceField(
    joinpath(DATA_DIR, "force_fields", "tip3p.xml"); units=true, float_type=FT)

# Three TIP3P waters in a 2 nm box (Molly's bundled data), NPT states at three temperatures.
#   `lennard_jones=false` drops the Lennard-Jones term: another energy function with the same
#   parameter values.
function water_box(; solvent_dielectric=FT(78.3), lennard_jones=true, rigid_water=false)
    sys = System(
        joinpath(DATA_DIR, "water_3mol_cubic.pdb"), WATER_FF; float_type=FT,
        dist_cutoff=FT(0.8)u"nm", dist_buffer=FT(0.1)u"nm",
        nonbonded_method=SetupCoulombReactionField(; solvent_dielectric), rigid_water)
    lennard_jones && return sys
    return System(sys; pairwise_inters=filter(!(inter -> inter isa LennardJones),
                                              sys.pairwise_inters))
end

water_state(T; name="T$(Int(T))", kwargs...) = ThermoState(
    water_box(; kwargs...), Langevin(dt=FT(2)u"fs", temperature=FT(T)u"K",
                                     friction=FT(1)u"ps^-1");
    pressure=FT(1)u"bar", name)

const STATES = [water_state(T) for T in (290, 300, 310)]
const CTX = molly_gradient_context(STATES)

# Frames: the template configuration with displaced atoms and a slightly scaled box.
function test_frames(n=4; rng=Xoshiro(7))
    sys = first(STATES).system
    side = sys.boundary.side_lengths[1]
    return map(1:n) do i
        coords = [c + FT(0.01)u"nm" * SVector{3}(randn(rng, FT, 3)) for c in sys.coords]
        boundary = CubicBoundary(side * FT(1 + 0.01 * (i - 2)))
        ReplayFrame(10i, 1, coords, boundary, 1, 1, [1, 2, 3], zeros(3), 0.0, fill(1 / 3, 3))
    end
end

const FRAMES = test_frames()

# Observables used below: a vector observable that depends on charges, a scalar one that
#   depends on every energy parameter, and Molly's density as a plain function.
# The dipole is in nm·e: plain numbers on unitful and unitless systems alike.
function dipole(sys, args...; kwargs...)
    d = sum(sys.coords .* Molly.charges(sys))
    return Vector{Float64}(unit(first(d)) == NoUnits ? d : ustrip.(u"nm", d))
end
energy(sys, neighbors, step_n, buffers; n_threads, kwargs...) =
    potential_energy(sys, neighbors, step_n; n_threads)
density_function(sys, args...; kwargs...) = density(sys)
always_nm(sys, args...; kwargs...) = 1.0u"nm"

struct HandGradient <: Function end
(::HandGradient)(sys, args...; kwargs...) = 1.0
Xisto.observable_gradient(::HandGradient, sys, neighbors, names) = fill(2.0, length(names))

struct NotALogger end

frame_neighbors(ctx, state, frame) =
    last(streaming_frame_neighbors(ctx, state, frame_geometry(frame, Float64)...))

function frame_injected(ctx, params, state, frame)
    coords, boundary = frame_geometry(frame, Float64)
    return injected_system(ctx, params, state, coords, boundary)
end

@testset "observable contract" begin
    f(sys, args...; kwargs...) = 1.0
    @test observable(GeneralObservableLogger(f, Float64, 7)) === f
    @test depends_on_parameters(f)
    @test depends_on_parameters(observable(PotentialEnergyLogger(1)))
    for logger in (DensityLogger(1), VolumeLogger(1), CoordinatesLogger(1), BoxLogger(1))
        @test !depends_on_parameters(observable(logger))
    end
    path = tempname() * ".pdb"
    not_reweightable = (
        TimeCorrelationLogger(f, f, Float64, Float64, 1, 10),
        AverageObservableLogger(f, Float64, 1),
        DisplacementsLogger(10, first(STATES).system.coords),
        TrajectoryWriter(1, path),
        NotALogger(),
    )
    for logger in not_reweightable
        err = try
            observable(logger)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(nameof(typeof(logger))), err.msg)
    end
    rm(path; force=true)
end

@testset "state selection" begin
    states = CTX.thermo_states
    @test state_index(states, 2) == 2
    @test state_index(states, "T310") == 3
    @test state_index(states, 300u"K") == 2
    @test state_index(states, FT(290)u"K") == 1
    @test state_index(states, 26.85u"°C") == 2
    for bad in (0, 4, "T400", 305u"K", :T300)
        @test_throws ArgumentError state_index(states, bad)
    end
    twins = [water_state(300; name="same"), water_state(310; name="same")]
    @test_throws ArgumentError state_index(twins, "same")
end

@testset "units and value types" begin
    ts = first(STATES)
    density_signature = observable_signature(DensityLogger(1), ts)
    @test density_signature.unit == u"kg * m^-3"
    @test density_signature.value_type == typeof(1.0u"kg * m^-3")
    energy_signature = observable_signature(energy, ts)
    @test energy_signature.unit == u"kJ * mol^-1"
    # Molly sums energies in the high-precision type, Float64 for a Float32 system.
    @test energy_signature.value_type == typeof(1.0u"kJ * mol^-1")
    @test observable_signature(dipole, ts) ==
        (; value_type=Vector{Float64}, unit=NoUnits, n_components=3)
    @test observable_signature(ReducedPotential(per=3), ts).unit == u"kJ * mol^-1"
    # Re-evaluated values must be plain numbers in the unitful value's unit: Molly's
    #   density is in g mol⁻¹ nm⁻³ on unitless systems but kg m⁻³ on unitful ones.
    @test_throws ArgumentError observable_signature(density_function, ts)
    @test_throws ArgumentError observable_signature(always_nm, ts)

    to_kgl = reference_conversion(u"kg * m^-3", 1.0u"kg/L")
    @test to_kgl(997.0u"kg * m^-3") === ustrip(u"kg/L", 997.0u"kg * m^-3")
    @test to_kgl(997.0) ≈ 0.997
    @test to_kgl([997.0, 1000.0]) ≈ [0.997, 1.0]
    @test reference_conversion(u"kg * m^-3", 997.0)(997.0u"kg * m^-3") === 997.0
    @test reference_conversion(u"kg * m^-3", [997.0])(997.0) === 997.0
    @test reference_conversion(NoUnits, 80.0)(78.0) === 78.0
    @test reference_conversion(u"kJ * mol^-1", 1.0u"kcal/mol")(4.184) ≈ 1.0
    @test_throws ArgumentError reference_conversion(u"kg * m^-3", 1.0u"kJ/mol")

    logger = frame_paired_logger(DensityLogger(5), density_signature.value_type, 10)
    @test logger isa GeneralObservableLogger{typeof(1.0u"kg * m^-3")}
    @test logger.n_steps == 10 && observable(logger) === observable(DensityLogger(5))
    @test frame_paired_logger(dipole, Vector{Float64}, 10) isa GeneralObservableLogger{Vector{Float64}}
    @test isnothing(frame_paired_logger(ReducedPotential(), Float64, 10))
end

@testset "parameter-independent observables use logged values" begin
    logged = [997.0u"kg * m^-3" + i * u"kg * m^-3" for i in eachindex(FRAMES)]
    @test observable_frame_values(CTX, FRAMES, CTX.params, DensityLogger(1), 2;
                                  logged) === logged
    @test_throws ArgumentError observable_frame_values(
        CTX, FRAMES, CTX.params, DensityLogger(1), 2)
    @test_throws DimensionMismatch observable_frame_values(
        CTX, FRAMES, CTX.params, DensityLogger(1), 2; logged=logged[1:2])
    @test isnothing(observable_direct_gradients(CTX, FRAMES, CTX.params, DensityLogger(1), 2))
end

@testset "evaluation on frames at θ" begin
    params = copy(CTX.params)
    for name in keys(params)
        endswith(name, "_charge") && (params[name] *= 1.1)
    end
    values = observable_frame_values(CTX, FRAMES, params, dipole, 2)
    for (frame, value) in zip(FRAMES, values)
        sys = frame_injected(CTX, params, 2, frame)
        @test value == Vector{Float64}(sum(sys.coords .* Molly.charges(sys)))
    end
    @test values ≈ 1.1 .* observable_frame_values(CTX, FRAMES, CTX.params, dipole, 2)

    # ReducedPotential: u_k/(β_k·per) in the averaged state, or in a fixed state.
    for (rp, k) in ((ReducedPotential(per=3), 2), (ReducedPotential(per=3, state="T310"), 3))
        values = observable_frame_values(CTX, FRAMES, params, rp, 2)
        for (frame, value) in zip(FRAMES, values)
            coords, boundary = frame_geometry(frame, Float64)
            u = injected_reduced_potential(params, CTX, k, coords, boundary,
                                           frame_neighbors(CTX, k, frame), 1)
            @test value == Float64(u / (CTX.thermo_states[k].beta * 3))
            sys = frame_injected(CTX, params, k, frame)
            enthalpy = potential_energy(sys, frame_neighbors(CTX, k, frame); n_threads=1) +
                       CTX.thermo_states[k].p * Molly.volume(boundary)
            @test value ≈ enthalpy / 3 rtol=1e-12
        end
    end

    # Equal observables (by isequal of their functions) in the same evaluation state share
    #   one evaluation; states with the same system (here a temperature ladder) share their
    #   first state's evaluation.
    logged = Dict(observable(DensityLogger(1)) => fill(1.0u"kg * m^-3", length(FRAMES)))
    requests = [(dipole, 1), (GeneralObservableLogger(dipole, Vector{Float64}, 3), 1),
                (dipole, 2), (ReducedPotential(state=1), 2), (ReducedPotential(state=1), 3),
                (ReducedPotential(), 2), (ReducedPotential(), 3),
                (DensityLogger(1), 1), (DensityLogger(5), 3)]
    results = observable_frame_values(CTX, FRAMES, params, requests; logged)
    @test results[1] === results[2] === results[3]
    @test results[4] === results[5] && results[6] !== results[7]
    @test results[8] === results[9] === logged[observable(DensityLogger(1))]
    # States whose parameter values differ are refused: the replay injects one value of
    #   each parameter into every state, so it would replay this one at dielectric 78.3.
    eps10 = water_state(300; name="eps10", solvent_dielectric=FT(10))
    refused = try
        molly_gradient_context([first(STATES), eps10])
    catch err
        err
    end
    @test refused isa ArgumentError &&
          occursin("inter_CO_solvent_dielectric", sprint(showerror, refused))
    # A state with another energy function is evaluated on its own system.
    other = molly_gradient_context([first(STATES), water_state(300; name="noLJ",
                                                               lennard_jones=false)])
    @test Xisto.evaluation_state(dipole, other, 2) == 2
    @test Xisto.evaluation_state(dipole, CTX, 3) == 1
    split_results = observable_frame_values(other, FRAMES, other.params,
                                            [(energy, 1), (energy, 2)])
    @test split_results[1] !== split_results[2]
    # The replayed energies are those of each state's own Hamiltonian.
    for state_i in 1:2, (frame_i, frame) in pairs(FRAMES)
        coords, boundary = frame_geometry(frame, Float64)
        sys = System(other.thermo_states[state_i].system; coords, boundary)
        @test split_results[state_i][frame_i] ≈
              potential_energy(sys, find_neighbors(sys); n_threads=1) rtol=1e-10
    end
end

# The replay maps every state's frames with one constraint geometry: states whose
#   constrained geometry differs (here the rigid waters' O–H length) are refused, by name.
@testset "states with another constrained geometry are refused" begin
    r0 = "inter_HB_tip3p-O/tip3p-H_r0"
    rigid = water_state(300; name="rigid", rigid_water=true)
    geometry = FFParameterSet(rigid.system)
    geometry[r0] *= 1.01
    stretched = Xisto.thermo_state_with_system(
        rigid, Xisto.with_constraint_geometry(rigid.system, geometry))
    @test molly_gradient_context([rigid, water_state(310; rigid_water=true)]) isa
          Xisto.MollyGradientContext
    refused = try
        molly_gradient_context([rigid, stretched])
    catch err
        err
    end
    @test refused isa ArgumentError && occursin(r0, sprint(showerror, refused))
end

# A general interaction with no energy that counts the energy evaluations.
struct EnergyCounter end
const ENERGY_EVALUATIONS = Threads.Atomic{Int}(0)
Molly.AtomsCalculators.potential_energy(sys, ::EnergyCounter; kwargs...) =
    (Threads.atomic_add!(ENERGY_EVALUATIONS, 1); zero(Molly.float_type(sys)) * sys.energy_units)

"""`f()` and the number of energy evaluations it made."""
function counted_evaluations(f)
    ENERGY_EVALUATIONS[] = 0
    value = f()
    return value, ENERGY_EVALUATIONS[]
end

# The replay evaluates each frame's energy once per Hamiltonian and gives every state its own
#   β and pressure: here a ladder of one Hamiltonian at three pressures and without one
#   (NVT), a state of another, and one of the same Hamiltonian whose neighbour finder
#   excludes one more pair (so it has its own energy); `ReducedPotential` requests are then
#   served from those values, not evaluated.
@testset "one energy per Hamiltonian and frame, every state at its own pressure" begin
    counted_state(T, P; name, excluded=nothing, kwargs...) = ThermoState(
        counted_box(water_box(; kwargs...), excluded),
        Langevin(dt=FT(2)u"fs", temperature=FT(T)u"K", friction=FT(1)u"ps^-1");
        pressure=isnothing(P) ? nothing : FT(P)u"bar", name)
    counted_box(box, ::Nothing) = System(box; general_inters=(EnergyCounter(),))
    # The two oxygens 0.45 nm apart (within the cutoff) excluded as well
    function counted_box(box, pair)
        nf, n = box.neighbor_finder, length(box)
        excluded = [(i, j) for i in 1:n for j in (i + 1):n if !nf.eligible[i, j]]
        return System(box; general_inters=(EnergyCounter(),),
                      neighbor_finder=DistanceNeighborFinder(
                          eligible=SparsePairMatrix(n, [excluded; pair]; listed=false),
                          special=nf.special, dist_cutoff=nf.dist_cutoff))
    end
    ctx = molly_gradient_context([
        counted_state(290, 1; name="T290"), counted_state(300, 1; name="T300"),
        counted_state(300, 5000; name="T300_5kbar"), counted_state(310, 9000; name="T310"),
        counted_state(305, nothing; name="T305_NVT"),
        counted_state(300, 1; name="noLJ", lennard_jones=false),
        counted_state(300, 1; name="T300_excluded", excluded=(1, 7))])
    @test isnothing(ctx.thermo_states[5].p)
    targets = collect(eachindex(ctx.thermo_states))
    groups = mbar_hamiltonian_groups(ctx, targets)
    @test groups == [[1, 2, 3, 4, 5], [6], [7]] && isnothing(ctx.partition)
    params = copy(ctx.params)
    for name in keys(params)
        endswith(name, "_charge") && (params[name] *= 1.1)
    end
    direct = [begin
        coords, boundary = frame_geometry(frame, Float64)
        injected_reduced_potential(params, ctx, k, coords, boundary,
                                   frame_neighbors(ctx, k, frame), 1)
    end for frame in FRAMES, k in targets]
    for (frame_i, frame) in pairs(FRAMES)
        u, n = counted_evaluations() do
            candidate_geometry_mbar_reduced_potentials(
                ctx, frame_geometry(frame, Float64)..., targets, params, groups)
        end
        @test n == length(groups)
        @test u ≈ direct[frame_i, :] rtol=1e-12
    end
    # The whole archive, through the frame workers that every context with PME uses.
    physical_u, n = counted_evaluations() do
        mbar_physical_reduced_potentials(ctx, FRAMES, params; check_archive=false,
                                         worker_contexts=[ctx])
    end
    @test n == length(groups) * length(FRAMES)
    @test physical_u ≈ direct rtol=1e-12
    # Without workers or PME as well: Molly's `assemble_mbar_inputs` would evaluate every
    #   state with the interactions all states share and the first state's neighbour finder.
    @test mbar_physical_reduced_potentials(ctx, FRAMES, params; check_archive=false) ≈
          direct rtol=1e-12

    requests = [[(ReducedPotential(per=3), k) for k in targets];
                (ReducedPotential(per=3, state="T310"), 1)]
    evaluated = observable_frame_values(ctx, FRAMES, params, requests)
    served, n = counted_evaluations() do
        observable_frame_values(ctx, FRAMES, params, requests;
                                physical_reduced_potentials=physical_u)
    end
    @test n == 0
    @test all(isapprox.(served, evaluated; rtol=1e-12))
    # (U + pV)/per: equal at equal pressures, whatever the temperature
    @test served[1] ≈ served[2] && !isapprox(served[2], served[3]) && served[end] == served[4]
    @test !isapprox(served[7], served[2])
    # Through the targets' requests, from the matrix of physical reduced potentials (no PME).
    sources = (h1=ObservableRequest(ReducedPotential(), 3, nothing),
               h2=ObservableRequest(ReducedPotential(), 6, nothing))
    logged = (h1=zeros(length(FRAMES)), h2=zeros(length(FRAMES)))
    replayed = replay_observable_values(
        logged, sources, ctx, FRAMES, params; physical_reduced_potentials=
            mbar_physical_reduced_potentials(ctx, FRAMES, params; check_archive=false))
    @test replayed.h1 ≈ observable_frame_values(ctx, FRAMES, params, ReducedPotential(), 3) rtol=1e-12
    @test replayed.h2 ≈ observable_frame_values(ctx, FRAMES, params, ReducedPotential(), 6) rtol=1e-12
    # A matrix of other frames or states is refused, not misaligned.
    @test_throws DimensionMismatch observable_frame_values(
        ctx, FRAMES, params, requests; physical_reduced_potentials=physical_u[2:end, :])
    @test_throws DimensionMismatch observable_frame_values(
        ctx, FRAMES, params, requests; physical_reduced_potentials=physical_u[:, 1:3])
end

# The frame workers rebuild their lists in place, frame after frame: the lists a replay
#   cache keeps (`recompute_neighbors=false`) must be the frames' own, not the list a worker
#   built last.
@testset "neighbour lists kept by the replay cache while workers rebuild theirs" begin
    rng = Xoshiro(11)
    sys = first(STATES).system
    frames = map(1:12) do i
        coords = [c + FT(0.1)u"nm" * SVector{3}(randn(rng, FT, 3)) for c in sys.coords]
        boundary = CubicBoundary(sys.boundary.side_lengths[1] * FT(1 + 0.02 * (i - 6)))
        ReplayFrame(10i, 1, coords, boundary, 1, 1, [1, 2, 3], zeros(3), 0.0, fill(1 / 3, 3))
    end
    fresh = [frame_neighbors(CTX, 1, frame) for frame in frames]
    pairs_of(nl) = sort(nl.list[1:nl.n])
    @test length(unique(pairs_of.(fresh))) > 2
    params = copy(CTX.params)
    for name in keys(params)
        endswith(name, "_charge") && (params[name] *= 1.1)
    end
    workers = fill(CTX, 2)
    streamed = mbar_physical_reduced_potentials(CTX, frames, params; check_archive=false,
                                                worker_contexts=workers)
    cache = TSSReplayCache(frames, [frame_geometry(f, Float64) for f in frames],
                           [collect(eachindex(frames))], Vector{Any}(nothing, length(frames)))
    filled = mbar_physical_reduced_potentials(CTX, cache, params; check_archive=false,
                                              worker_contexts=workers)
    @test all(i -> pairs_of(cache.neighbors[i][:whole]) == pairs_of(fresh[i]), eachindex(frames))
    reread = mbar_physical_reduced_potentials(CTX, cache, params; check_archive=false,
                                              worker_contexts=workers)
    @test filled ≈ streamed rtol=1e-12
    @test reread ≈ streamed rtol=1e-12
end

@testset "direct gradients" begin
    params = CTX.params
    names = active_parameter_names(CTX)

    # Enzyme through a vector observable: ∂(Σ qᵢ rᵢ)/∂q_type = Σ over that type's atoms rᵢ.
    direct = observable_direct_gradients(CTX, FRAMES, params, dipole, 1)
    @test size(direct) == (length(FRAMES), length(names))
    for (frame_i, frame) in pairs(FRAMES)
        sys = frame_injected(CTX, params, 1, frame)
        for (param_i, name) in pairs(names)
            atoms = parameter_atoms(sys, name; field=:charge)
            expected = isempty(atoms) ? zeros(3) : Vector{Float64}(sum(sys.coords[atoms]))
            @test direct[frame_i, param_i] ≈ expected rtol=1e-12 atol=1e-14
        end
    end
    @test any(name -> !isempty(parameter_atoms(first(CTX.thermo_states).system, name;
                                               field=:charge)), names)
    @test parameter_atoms(first(CTX.thermo_states).system, "atom_tip3p-O_σ") ==
          parameter_atoms(first(CTX.thermo_states).system, "atom_tip3p-O_σ"; field=:σ) == [1, 4, 7]
    @test isempty(parameter_atoms(first(CTX.thermo_states).system, "atom_tip3p-O_σ"; field=:charge))
    @test_throws ArgumentError parameter_atoms(
        first(CTX.thermo_states).system, "atom_tip3p-O_σ"; field=:mass)

    # Enzyme through a scalar observable: ∂U = ∂u/β (the volume is fixed per frame).
    direct = observable_direct_gradients(CTX, FRAMES, params, energy, 2)
    for (frame_i, frame) in pairs(FRAMES)
        coords, boundary = frame_geometry(frame, Float64)
        expected = reduced_potential_gradient(
            CTX, 2, coords, boundary; neighbors=frame_neighbors(CTX, 2, frame)) ./
            CTX.thermo_states[2].beta
        @test direct[frame_i, :] ≈ expected rtol=1e-10
    end

    # A user method replaces Enzyme.
    @test all(==(2.0), observable_direct_gradients(CTX, FRAMES, params, HandGradient(), 1))

    # ReducedPotential reuses the replay gradient rows, scaled by 1/(β·per).
    term = observable_direct_gradients(CTX, FRAMES, params, ReducedPotential(per=3), 2)
    @test term isa ReducedPotentialDirectGradientScales
    @test term.rows == [1, 2, 3]
    @test term.scales == [inv(ts.beta * 3) for ts in CTX.thermo_states]
    # With a fixed state of the same energy function and pressure, each state keeps its
    #   own row; a state with another energy function takes the fixed state's.
    mixed = molly_gradient_context(
        [STATES[1], STATES[2], water_state(300; name="noLJ", lennard_jones=false)])
    term = observable_direct_gradients(mixed, FRAMES, mixed.params,
                                       ReducedPotential(per=3, state=1), 2)
    @test term.rows == [1, 2, 1]
    @test term.scales == [inv(mixed.thermo_states[row].beta * 3) for row in (1, 2, 1)]
    @test observable_direct_gradients(CTX, FRAMES, params, ReducedPotential(state=1), 2).rows ==
          [1, 2, 3]
end

# MBAR-style weights of the frames in every state: w ∝ exp(−u_s(x; θ) + cᵢ) with fixed cᵢ.
function frame_reduced_potentials(ctx, params, frames)
    return [begin
        coords, boundary = frame_geometry(frame, Float64)
        injected_reduced_potential(params, ctx, s, coords, boundary,
                                   frame_neighbors(ctx, s, frame), 1)
    end for frame in frames, s in eachindex(ctx.thermo_states)]
end

function frame_weights(ctx, params, frames, offsets)
    logw = -frame_reduced_potentials(ctx, params, frames) .+ offsets
    logw .-= log.(sum(exp.(logw); dims=1))
    weights = exp.(logw)
    n_states = size(weights, 2)
    return MBARReplayWeights(0, collect(1:n_states), collect(eachindex(frames)), logw,
                             weights, zeros(n_states), vec(1 ./ sum(abs2, weights; dims=1)),
                             zeros(1, n_states), nothing)
end

reweighted_average(ctx, params, frames, offsets, obs, s) =
    sum(frame_weights(ctx, params, frames, offsets).weights[:, s] .*
        observable_frame_values(ctx, frames, params, obs, s))

@testset "gradient of an average against finite differences" begin
    params = CTX.params
    offsets = [0.3, -0.2, 0.5, 0.0]
    weights = frame_weights(CTX, params, FRAMES, offsets)
    cache = local_replay_gradient_cache(CTX, FRAMES, weights; params, gradient_parallel=false)
    names = parameter_names(CTX)
    probes = [findfirst(==("atom_tip3p-O_charge"), names), findfirst(==("atom_tip3p-O_σ"), names)]
    for (obs, s) in ((dipole, 2), (ReducedPotential(per=3), 3),
                     (ReducedPotential(per=3, state=1), 2))
        values = observable_frame_values(CTX, FRAMES, params, obs, s)
        direct = observable_direct_gradients(CTX, FRAMES, params, obs, s)
        gradients = local_replay_observable_gradients(
            weights, values, cache; direct_gradients=direct)
        for param_i in probes
            h = 1e-6 * max(abs(params[param_i]), 1)
            plus, minus = copy(params), copy(params)
            plus[param_i] += h
            minus[param_i] -= h
            finite_difference = (reweighted_average(CTX, plus, FRAMES, offsets, obs, s) .-
                                 reweighted_average(CTX, minus, FRAMES, offsets, obs, s)) ./ 2h
            @test gradients[s, findfirst(==(param_i), CTX.active_indices)] ≈
                  finite_difference rtol=1e-5 atol=1e-8
        end
    end
end
