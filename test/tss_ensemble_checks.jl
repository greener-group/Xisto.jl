using Test

using Molly
using Random
using Unitful
using Xisto
using Xisto: TSSEnsembleRun, TSSValiditySettings, archive,
    carried_bias, carry_state, injected_thermo_states, prepare!, replay_reference,
    replay_reference_consistency, sample!, stable_logsumexp, stage_schedule,
    stage_simulation, summarize_tss_replay_frames, template_states,
    thermo_state_with_system, tss_free_energy_seed, window_sampling_bias

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FT = Float32
const DT = FT(2)u"fs"
const TEMPERATURES = FT.((290, 300, 310)) .* u"K"

const WATER_FF = MolecularForceField(
    joinpath(DATA_DIR, "force_fields", "tip3p_standard.xml"); units=true, float_type=FT)

# Three waters in a 2 nm box (Molly's bundled data).
water_box() = System(
    joinpath(DATA_DIR, "water_3mol_cubic.pdb"), WATER_FF; float_type=FT,
    dist_cutoff=FT(0.8)u"nm", dist_buffer=FT(0.1)u"nm",
    nonbonded_method=SetupCoulombReactionField())

langevin(T; dt=DT) = Langevin(dt=dt, temperature=T, friction=FT(1)u"ps^-1")

water_states(; dt=DT) = [
    ThermoState(water_box(), langevin(T; dt); name="T$(Int(ustrip(T)))")
    for T in TEMPERATURES]

# Cycles of 10 MD steps of 2 fs: 1 ps is 50 cycles, 20 fs is a stride of 10 steps.
stages(; kwargs...) = merge((
    adaptive=TSSStage(duration=FT(1)u"ps", max_extensions=1),
    production=TSSStage(duration=FT(0.4)u"ps", frame_interval=FT(40)u"fs", n_replicas=3,
                        max_extensions=1, extension=FT(0.1)u"ps"),
), values(kwargs))

water_ensemble(states=water_states(); kwargs...) = TSSEnsemble(
    states; n_md_steps=10, stages()...,
    history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
    kwargs...)

@testset "TSS stages in time" begin
    # An extension defaults to the stage's duration.
    stage = TSSStage(duration=FT(1)u"ps")
    @test stage.extension == stage.duration
    # Cycles: floor(floor(duration / dt) / (self_adjustment_steps * n_md_steps)).
    schedule = stage_schedule(
        TSSStage(duration=FT(20)u"ns", frame_interval=FT(5)u"ps", max_extensions=2,
                 extension=FT(60)u"ns", n_replicas=3),
        FT(4)u"fs", 50, 5; frozen=true)
    @test (schedule.n_cycles, schedule.n_md_steps, schedule.self_adjustment_steps,
           schedule.n_replicas, schedule.frame_interval, schedule.max_extensions,
           schedule.extension_cycles) == (20_000, 50, 5, 3, 1250, 2, 60_000)
    adaptive = stage_schedule(TSSStage(duration=FT(1)u"ps"), FT(4)u"fs", 50, 5; frozen=false)
    @test (adaptive.n_cycles, adaptive.frame_interval) == (1, nothing)
    @test_throws ArgumentError stage_schedule(
        TSSStage(duration=FT(0.9)u"ps"), FT(4)u"fs", 50, 5; frozen=false)
    # An adaptive attempt always runs its full duration; frozen extensions need a cycle.
    @test stage_schedule(TSSStage(duration=FT(1)u"ps", extension=FT(0.5)u"ps"),
                         FT(4)u"fs", 50, 5; frozen=false).extension_cycles == 1
    @test_throws ArgumentError stage_schedule(
        TSSStage(duration=FT(1)u"ps", frame_interval=FT(1)u"ps", extension=FT(0.5)u"ps"),
        FT(4)u"fs", 50, 5; frozen=true)
    @test_throws ArgumentError stage_schedule(
        TSSStage(duration=FT(1)u"ps"), FT(4)u"fs", 50, 5; frozen=true)
end

@testset "TSSEnsemble construction" begin
    states = water_states()
    ens = water_ensemble(states; self_adjustment_steps=1,
                         gamma=fill(inv(3), 3), adaptive_gamma=nothing)
    @test template_states(ens) === ens.thermo_states
    @test all(template_states(ens) .=== states)
    @test ens.tss_kwargs.gamma == fill(inv(3), 3) && isnothing(ens.tss_kwargs.adaptive_gamma)
    @test ens.tss_kwargs.history_forgetting isa Molly.TSSHistoryForgetting
    # The stages are scheduled in the ensemble's cycles (10 steps of 2 fs, one per adjustment).
    p = ens.schedules.production
    @test (p.n_cycles, p.frame_interval, p.n_replicas, p.max_extensions, p.extension_cycles) ==
          (20, 20, 3, 1, 5)
    # Two stages: a parity stage is refused at construction, not at the first epoch.
    @test keys(ens.schedules) == (:adaptive, :production)
    @test_throws ArgumentError water_ensemble(
        states; parity=TSSStage(duration=FT(0.2)u"ps", frame_interval=FT(20)u"fs"))
    # One time step for every state
    mixed_dt = water_states()
    mixed_dt[2] = ThermoState(water_box(), langevin(TEMPERATURES[2]; dt=FT(1)u"fs"))
    @test_throws ArgumentError water_ensemble(mixed_dt)
    # The readiness check needs the forgetting history: no ensemble without it.
    @test_throws ArgumentError TSSEnsemble(states; n_md_steps=10, stages()...)
    @test_throws ArgumentError water_ensemble(states; history_forgetting=nothing)
end

@testset "parameters are injected into every state, never into the templates" begin
    ens = water_ensemble()
    template_coords = [copy(ts.system.coords) for ts in ens.thermo_states]
    θ = FFParameterSet(first(ens.thermo_states).system)
    original = copy(values(θ))
    for (name, factor) in (("atom_tip3p-O_σ", 1.01), ("atom_tip3p-O_charge", 1.02))
        θ[name] *= factor
    end
    states, injected = injected_thermo_states(
        ens, θ; parameter_names=["atom_tip3p-O_σ", "atom_tip3p-O_charge", "atom_absent_σ"])
    @test injected == ["atom_tip3p-O_σ", "atom_tip3p-O_charge"]
    for (ts, template) in zip(states, ens.thermo_states)
        observed = FFParameterSet(ts.system)
        @test observed["atom_tip3p-O_σ"] ≈ θ["atom_tip3p-O_σ"]
        @test observed["atom_tip3p-O_charge"] ≈ θ["atom_tip3p-O_charge"]
        @test observed["atom_tip3p-H_σ"] == θ["atom_tip3p-H_σ"]
        @test ts.system !== template.system
        @test ts.system.coords !== template.system.coords
        @test (ts.beta, ts.p, ts.name) == (template.beta, template.p, template.name)
        @test ts.integrator.temperature == template.integrator.temperature
    end
    @test states[1].system.coords !== states[2].system.coords
    @test all(values(FFParameterSet(ts.system)) == original for ts in ens.thermo_states)
    @test all(ts.system.coords == c for (ts, c) in zip(ens.thermo_states, template_coords))
    unchanged, names = injected_thermo_states(ens, nothing)
    @test isempty(names)
    @test all(values(FFParameterSet(ts.system)) == original for ts in unchanged)
end

@testset "copy_configuration! starts every state from one configuration" begin
    states = water_states()
    source = states[2].system
    source.coords .= [c .+ FT(0.01)u"nm" for c in source.coords]
    random_velocities!(source, TEMPERATURES[2]; rng=MersenneTwister(1))
    source.boundary = CubicBoundary(FT(2.05)u"nm")
    @test copy_configuration!(states, 2) === states
    for ts in states
        @test ts.system.coords == source.coords
        @test ts.system.velocities == source.velocities
        @test ts.system.boundary == source.boundary
    end
    @test states[1].system.coords !== source.coords
    @test_throws BoundsError copy_configuration!(states, 4)
end

# Stand-in for an observable logger of the targets, built at the frame stride.
target_factories = (target_temperature=steps -> TemperatureLogger(steps),)

@testset "logger placement: targets and monitoring in the production stage only" begin
    monitor = TemperatureLogger(7)
    ens = water_ensemble(; loggers=(monitor=monitor,))
    states, _ = injected_thermo_states(ens, nothing)
    run = TSSEnsembleRun(ens, :water, TSSState(states), target_factories,
                         nothing, nothing, 0, 1, false)
    adaptive = stage_simulation(run, :adaptive)
    @test all(isempty(r.active_state.active_sys.loggers) for r in adaptive.replicas)
    simulation = stage_simulation(run, :production)
    @test length(simulation.replicas) == 3
    loggers = [r.active_state.active_sys.loggers for r in simulation.replicas]
    @test all(keys(l) == (:target_temperature, :monitor) for l in loggers)
    @test all(l.target_temperature.n_steps == 20 for l in loggers)
    @test all(l.monitor.n_steps == 7 for l in loggers)
    # One copy per replica; the ensemble's own logger is never used.
    @test all(l.monitor !== monitor for l in loggers)
    @test loggers[1].monitor !== loggers[2].monitor
    clash = water_ensemble(; loggers=(target_temperature=monitor,))
    @test_throws ArgumentError prepare!(
        clash, nothing, nothing, MersenneTwister(1); leg=:water,
        validity_settings=TSSValiditySettings(), logger_factories=target_factories)
end

@testset "prepare! and sample! run the stages on injected states" begin
    hook_calls = Ref(0)
    function hook(states, rng; n_threads)
        hook_calls[] += 1
        MinimizeAndSimulate(n_steps=20)(states, rng; n_threads)
        return copy_configuration!(states, 2)
    end
    ens = water_ensemble(; equilibrate! = hook, loggers=(monitor=TemperatureLogger(10),),
                         reseed_temperature=TEMPERATURES[2])
    template_coords = [copy(ts.system.coords) for ts in ens.thermo_states]
    θ = FFParameterSet(first(ens.thermo_states).system)
    θ["atom_tip3p-O_ϵ"] *= 1.05
    # An infinite threshold accepts readiness without a converged bias.
    settings = TSSValiditySettings(max_tss_standard_error_kbt=Inf)
    run = prepare!(ens, θ, nothing, MersenneTwister(2); leg=:water,
                   validity_settings=settings, parameter_names=["atom_tip3p-O_ϵ"],
                   logger_factories=target_factories, n_threads=1)
    @test hook_calls[] == 1
    @test all(FFParameterSet(ts.system)["atom_tip3p-O_ϵ"] ≈ θ["atom_tip3p-O_ϵ"]
              for ts in run.state.state_space.thermo_states)
    @test all(ts.system.coords == c for (ts, c) in zip(ens.thermo_states, template_coords))
    # Ready after the first adaptive attempt; production starts from its end, frozen.
    @test run.ready.readiness.accepted
    @test length(run.ready.simulation.replicas) == 1 && !run.ready.simulation.frozen
    @test isnothing(run.production)
    sample!(run, MersenneTwister(3))
    @test run.production.frozen
    production = archive(run)
    # Three replicas, frames every 20 steps over 20 cycles of 10 steps, plus the start.
    @test production.frame_interval == 20
    @test length(production) == 3 * (20 * 10 ÷ 20 + 1)
    @test all(r.active_state.active_sys.loggers.target_temperature.n_steps == 20
              for r in run.production.replicas)
    sample!(run, MersenneTwister(4); extension=true)
    @test length(archive(run)) == length(production) + 3 * (5 * 10 ÷ 20)
    @test_throws ArgumentError sample!(run, MersenneTwister(5); extension=true)
    carry = carry_state(run)
    @test carry["state_names"] == ["T290", "T300", "T310"]
    @test carry["bias_kT"] isa Vector{Float64} && length(carry["bias_kT"]) == 3
    @test carry["bias_kT"][1] == 0
    reference = replay_reference(run)
    @test reference isa TSSState
    @test reference.state_space.thermo_states[1].system ===
          run.state.state_space.thermo_states[1].system

    # The carried bias is the next epoch's initial_f, in the systems' float type.
    @test carried_bias(ens, carry) == FT.(carry["bias_kT"])
    @test eltype(carried_bias(ens, carry)) == FT
    @test isnothing(carried_bias(ens, nothing))
    @test isnothing(carried_bias(ens, Dict{String,Any}("state_names" => carry["state_names"])))
    @test isnothing(carried_bias(water_ensemble(; carry_bias=false), carry))
    @test_throws ArgumentError carried_bias(
        ens, merge(carry, Dict("state_names" => ["T290", "T310", "T300"])))
    # prepare! builds its TSS state from the carry: a carry for other states is refused
    #   there, after equilibration and before any TSS stage.
    hook_calls[] = 0
    @test_throws ArgumentError prepare!(
        ens, nothing, merge(carry, Dict("state_names" => ["T290", "T310", "T300"])),
        MersenneTwister(5); leg=:water, validity_settings=settings, n_threads=1)
    @test hook_calls[] == 1
end

@testset "readiness never passes: no production" begin
    # A zero tolerance: no adaptive TSS estimate has zero standard errors (and without
    #   history forgetting Molly gives none, which never passes either). Both attempts fail.
    ens = water_ensemble()
    settings = TSSValiditySettings(max_tss_standard_error_kbt=0.0)
    prepare(required) = prepare!(ens, nothing, nothing, MersenneTwister(6); leg=:water,
                                 validity_settings=settings, n_threads=1, required)
    # Not required (a monitored-only leg): returned not ready, and it cannot be sampled.
    run = prepare(false)
    @test run.ready === nothing
    @test_throws ArgumentError sample!(run, MersenneTwister(7))
    @test isnothing(run.production)
    # Required (a fitted leg): an error.
    failure = try
        prepare(true)
    catch err
        err
    end
    @test failure isa ErrorException &&
          occursin("water failed its adaptive readiness limits", failure.msg)
end

@testset "the replay reference is the window mixture the frames were sampled from" begin
    # Overlapping windows of up to two states over four temperatures, each sampled in a
    #   long enough production. Visit control (Molly's default ETA) leaves the adaptive
    #   stage with non-uniform sampling densities, which the frozen stages keep.
    states = [ThermoState(water_box(), langevin(T); name="T$(Int(ustrip(T)))")
              for T in FT.((285, 295, 305, 315)) .* u"K"]
    ens = TSSEnsemble(states; n_md_steps=10,
        stages(production=TSSStage(duration=FT(2)u"ps", frame_interval=FT(20)u"fs",
                                   n_replicas=5))...,
        graph=Molly.tss_grid_graph((4,); window_size=(2,), periodic=(false,)),
        gamma=fill(inv(4), 4), adaptive_gamma=nothing, history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8))
    settings = TSSValiditySettings(max_tss_standard_error_kbt=Inf)
    run = prepare!(ens, nothing, nothing, MersenneTwister(11); leg=:water,
                   validity_settings=settings, n_threads=1)
    sample!(run, MersenneTwister(12))
    frames = values(archive(run))
    sampled = window_sampling_bias(run.state)
    n_windows = length(sampled)
    @test n_windows > 1
    @test all(window -> any(frame -> frame.active_window == window, frames), 1:n_windows)
    @test maximum(b -> maximum(b.log_dens) - minimum(b.log_dens), sampled) > 1e-3

    reference = replay_reference(run)
    @test window_sampling_bias(reference) == sampled
    consistency = replay_reference_consistency(reference, frames; label=:water)
    @test consistency.max_abs_difference_kbt < 1e-9
    @test consistency.n_frames == length(frames)
    # A reference seeded with the reported free energies only (uniform densities) is not
    #   the mixture the frames were drawn from: an error, which names the leg.
    seeded = TSSState([thermo_state_with_system(ts, ts.system)
                       for ts in run.state.state_space.thermo_states];
                      graph=ens.graph, ens.tss_kwargs...,
                      initial_f=tss_free_energy_seed(run.state, :free_energy_seed).seed)
    mismatch = try
        replay_reference_consistency(seeded, frames; label=:water)
    catch err
        err
    end
    @test mismatch isa ErrorException && occursin("replay reference of water", mismatch.msg)
    # So is one window's mixture shifted by 1e-4 kT (one state's log density); restored, it
    #   passes again.
    corrupted = replay_reference(run)
    window = first(frames).active_window
    corrupted.estimators[window].log_dens[end] += 1e-4
    @test_throws ErrorException replay_reference_consistency(corrupted, frames)
    corrupted.estimators[window].log_dens[end] -= 1e-4
    @test replay_reference_consistency(corrupted, frames).max_abs_difference_kbt < 1e-9

    # The window-mixture MBAR against the sampling-consistent estimate built from the frames
    #   alone: each window's log state bias is log w + u + log_den of any of its frames.
    summary = summarize_tss_replay_frames(reference, frames; compute_gradients=false)
    u = summary.physical_reduced_potentials
    windows = [findall(frame -> frame.active_window == w, frames) for w in 1:n_windows]
    first_frames = [frames[first(n)] for n in windows]
    bias = [log.(f.weights) .+ f.reduced_potentials .+ f.log_den for f in first_frames]
    mixture = [-stable_logsumexp(bias[w] .- u[n, first_frames[w].state_indices])
               for n in axes(u, 1), w in 1:n_windows]
    log_counts = log.(length.(windows))
    log_denominators(f) = [stable_logsumexp(log_counts .+ f .- mixture[n, :])
                           for n in axes(u, 1)]
    f = zeros(n_windows)
    for _ in 1:100_000
        next = [-stable_logsumexp(-mixture[:, w] .- log_denominators(f)) for w in 1:n_windows]
        next .-= next[1]
        converged = maximum(abs, next .- f) < 1e-14
        f = next
        converged && break
    end
    F = [-stable_logsumexp(-u[:, k] .- log_denominators(f)) for k in axes(u, 2)]
    consistent = F .- F[1]
    @test summary.replay_free_energies.free_energies ≈ consistent atol=1e-8
    seeded_summary = summarize_tss_replay_frames(seeded, frames; compute_gradients=false)
    @test maximum(abs, seeded_summary.replay_free_energies.free_energies .- consistent) > 1e-6
end
