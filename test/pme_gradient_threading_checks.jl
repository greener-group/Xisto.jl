using Test

using Xisto
using Xisto: MBARReplayWeights, ReplayGradientWorkspace, TSSReplayCache,
    atom_parameter_indices, local_replay_gradient_cache, mbar_physical_reduced_potentials,
    molly_gradient_context, reduced_potential_gradient, streaming_frame_neighbors,
    with_active_indices
using Molly

function tiny_pme_context(; grad_safe)
    boundary = CubicBoundary(2.5u"nm")
    cutoff = 1.0u"nm"
    atoms = [
        Atom(index=1, mass=16.0u"g/mol", charge=-0.8,
             σ=0.30u"nm", ϵ=0.2u"kJ/mol"),
        Atom(index=2, mass=1.0u"g/mol", charge=0.4,
             σ=0.20u"nm", ϵ=0.1u"kJ/mol"),
        Atom(index=3, mass=1.0u"g/mol", charge=0.4,
             σ=0.20u"nm", ϵ=0.1u"kJ/mol"),
    ]
    system = System(
        atoms=atoms,
        # One atom type per atom, so that each atom has its own charge parameter
        atoms_data=[AtomData(atom_type=type) for type in ("O1", "H1", "H2")],
        coords=[
            SVector(0.30, 0.30, 0.30)u"nm",
            SVector(0.40, 0.36, 0.31)u"nm",
            SVector(0.25, 0.39, 0.34)u"nm",
        ],
        boundary=boundary,
        pairwise_inters=(CoulombEwald(dist_cutoff=cutoff, use_neighbors=true),),
        general_inters=(PME(cutoff, atoms, boundary; grad_safe, n_threads=1),),
        neighbor_finder=DistanceNeighborFinder(
            eligible=trues(3, 3),
            special=falses(3, 3),
            dist_cutoff=cutoff,
        ),
    )
    integrator = Langevin(
        dt=0.001u"ps", temperature=298.0u"K", friction=1.0u"ps^-1")
    context = molly_gradient_context(
        [ThermoState(system, integrator)]; gradient_float_type=Float64)
    charge_indices = atom_parameter_indices(
        context.params, only(context.thermo_states).system).charge
    return with_active_indices(context, unique(charge_indices))
end

function repeated_geometry_weights(context, n_frames)
    system = only(context.thermo_states).system
    geometries = [(copy(system.coords), system.boundary) for _ in 1:n_frames]
    cache = TSSReplayCache(fill(nothing, n_frames), geometries, [collect(1:n_frames)])
    weights = fill(inv(n_frames), n_frames, 1)
    local_weights = MBARReplayWeights(
        1, [1], collect(1:n_frames), log.(weights), weights, [0.0],
        [Float64(n_frames)], ones(1, 1), nothing)
    return cache, local_weights
end

# The replay differentiates PME systems in parallel on worker copies of the gradient context,
#   each with its own PME buffers and FFT plans, and gets the serial gradients. The sampling
#   system's PME need not be gradient safe: the gradient context's copies are.
@testset "PME replay-gradient worker isolation" begin
    context = tiny_pme_context(; grad_safe=false)
    @test only(context.thermo_states[1].system.general_inters).grad_safe
    workspace = ReplayGradientWorkspace(context; n_workers=4)
    workers = workspace.contexts
    pmes = [only(worker.thermo_states[1].system.general_inters) for worker in workers]
    @test all(worker -> worker !== context, workers)
    @test all(pme -> pme.grad_safe, pmes)
    for pme in pmes[2:end]
        @test pme.charge_grid !== pmes[1].charge_grid
        @test pme.grid_indices !== pmes[1].grid_indices
        @test pme.bsplines_θ !== pmes[1].bsplines_θ
        @test pme.fft_plan !== pmes[1].fft_plan
        @test pme.bfft_plan !== pmes[1].bfft_plan
    end
    # FFTW names its threaded solvers "-thr-": no replay PME may spawn tasks in a transform
    threaded(pme) = occursin("-thr-", string(pme.fft_plan) * string(pme.bfft_plan))
    @test !threaded(only(context.thermo_states[1].system.general_inters))
    @test !any(threaded, pmes)

    cache, weights = repeated_geometry_weights(context, 5)
    serial = local_replay_gradient_cache(
        context, cache, weights; gradient_parallel=false)
    for _ in 1:2
        parallel = local_replay_gradient_cache(
            context, cache, weights;
            gradient_parallel=true, gradient_batch_size=3)
        @test only(parallel.state_gradients) ≈ only(serial.state_gradients)
        GC.gc(true)
    end
    workspace_cache = local_replay_gradient_cache(
        context, cache, weights;
        gradient_parallel=true, gradient_batch_size=3,
        worker_contexts=workspace.contexts)
    @test only(workspace_cache.state_gradients) ≈ only(serial.state_gradients)
    mbar_frames = fill((active_state=1, active_window=1), 5)
    mbar_cache = TSSReplayCache(
        mbar_frames, cache.geometries, cache.frame_indices_by_window)
    serial_u = mbar_physical_reduced_potentials(
        context, mbar_cache, context.params; check_archive=false)
    workspace_u = mbar_physical_reduced_potentials(
        context, mbar_cache, context.params; check_archive=false,
        worker_contexts=workspace.contexts)
    @test workspace_u ≈ serial_u
end

# A frame worker reuses one PME shadow from frame to frame, zeroed in place: its gradients
#   must be those of a fresh shadow (`reduced_potential_gradient` outside the workers), on
#   distinct geometries in sequence.
@testset "PME shadows reused by a frame worker" begin
    context = tiny_pme_context(; grad_safe=true)
    system = only(context.thermo_states).system
    n_frames = 6
    geometries = [([c .+ 0.02 .* SVector(sin(3f + k), cos(2f + k), sin(f * k))
                    for (k, c) in enumerate(system.coords)], system.boundary)
                  for f in 1:n_frames]
    cache = TSSReplayCache(fill(nothing, n_frames), geometries, [collect(1:n_frames)])
    weights = fill(inv(n_frames), n_frames, 1)
    local_weights = MBARReplayWeights(
        1, [1], collect(1:n_frames), log.(weights), weights, [0.0],
        [Float64(n_frames)], ones(1, 1), nothing)
    fresh = reduce(vcat, map(geometries) do (coords, boundary)
        neighbors = last(streaming_frame_neighbors(context, 1, coords, boundary))
        reduced_potential_gradient(context, 1, coords, boundary; neighbors)'
    end)
    @test length(unique(eachrow(fresh))) == n_frames
    workers = ReplayGradientWorkspace(context; n_workers=2).contexts
    for (parallel, worker_contexts) in ((false, nothing), (true, workers))
        reused = local_replay_gradient_cache(
            context, cache, local_weights; gradient_parallel=parallel,
            gradient_batch_size=n_frames, worker_contexts)
        @test only(reused.state_gradients) ≈ fresh rtol=1e-12
    end
end
