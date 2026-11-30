using Random
using Test

using Xisto
using Xisto: EQUILIBRATION_DELTA_TABLE, MBARReplayESSPolicy,
    OptimisationHistorySettings, OptimisationHistoryWriter, ReplayFrame, ReplayFrameLogger,
    TSSValiditySettings, TargetSet, centre_by_state, entry_frame_series, optimisation_targets,
    combine_equilibration_cuts, effective_target_weights, monitoring_targets, equilibration_cut,
    equilibration_delta, equilibration_report, equilibration_table_delta,
    evaluate_optimisation_epoch, leg_logger_names, leg_observables, material_equilibration_cut,
    mbar_physical_reduced_potentials, negligible_series_variance, observable_function,
    optimisation_history_writer, record_production_equilibration,
    report_equilibration_failure, request_values, summarize_tss_replay_frames,
    target_loss_sensitivities, target_set_values, tss_replay_cache
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))

"""Stationary AR(1) series with statistical inefficiency `g` = (1 + φ) / (1 - φ)."""
function stationary_ar1(rng, n, g)
    φ = (g - 1) / (g + 1)
    x = Vector{Float64}(undef, n)
    x[1] = randn(rng) / sqrt(1 - φ^2)
    for t in 2:n
        x[t] = φ * x[t - 1] + randn(rng)
    end
    return x
end

"""
    statistical_inefficiency(a; mintime=3)

Fast multiscale statistical inefficiency (pymbar
`statistical_inefficiency(a, fast=True, mintime=3)`). The normalised
autocorrelation is evaluated at lags 1, 2, 4, 7, 11, …, and summed up to its
first non-positive value after `mintime`, each term weighted by the gap to the
next sampled lag. A constant series has `g = 1`. Test oracle for `equilibration_cut`
and the pymbar cross-check.
"""
function statistical_inefficiency(a::AbstractVector{<:Real}; mintime=3)
    N = length(a)
    N >= 1 || throw(ArgumentError("statistical inefficiency needs at least one value"))
    δa = Float64.(a) .- sum(a) / N
    σ2 = sum(abs2, δa) / N
    negligible_series_variance(σ2, maximum(abs, a)) && return 1.0
    g, t, increment = 1.0, 1, 1
    while t < N - 1
        C = dot(view(δa, 1:(N - t)), view(δa, (1 + t):N)) / ((N - t) * σ2)
        C <= 0 && t > mintime && break
        g += 2C * (1 - t / N) * increment
        t += increment
        increment += 1
    end
    return max(g, 1.0)
end

decaying_offset(n, amplitude, decay) = amplitude .* exp.(-(0:(n - 1)) ./ decay)

"""Table δ for `cuts` of one replica, looked up as at run time."""
table_delta(cuts) = equilibration_table_delta(
    length(cuts), minimum(cut.n_frames / cut.g_late for cut in cuts)).delta

"""Ladder walk over `n_states` states started in the middle, with reflecting ends."""
function ladder_walk(rng, n; n_states=5, move_probability=0.05)
    states = Vector{Int}(undef, n)
    state = (n_states + 1) ÷ 2
    for t in 1:n
        states[t] = state
        r = rand(rng)
        if r < move_probability / 2
            state = max(state - 1, 1)
        elseif r > 1 - move_probability / 2
            state = min(state + 1, n_states)
        end
    end
    return states
end

"""
Large-N expectation of the fast estimator for AR(1): the autocorrelation φ^t
summed over the sampled lags t_i = 1 + i(i-1)/2, each weighted by its gap i.
This left Riemann sum exceeds (1 + φ) / (1 - φ), by about 15% at φ = 0.5.
"""
function fast_ar1_inefficiency(φ, n)
    total, i = 0.0, 1
    while (t = 1 + i * (i - 1) ÷ 2) < n - 1
        total += i * φ^t * (1 - t / n)
        i += 1
    end
    return 1 + 2total
end

@testset "statistical inefficiency" begin
    rng = Xoshiro(11)
    for φ in (0.5, 0.9)
        g = (1 + φ) / (1 - φ)
        estimate = statistical_inefficiency(stationary_ar1(rng, 20_000, g))
        @test estimate ≈ fast_ar1_inefficiency(φ, 20_000) rtol=0.1
        @test estimate > g
    end
    constant = fill(0.1, 5_000)
    @test statistical_inefficiency(constant) == 1.0
    constant_cut = equilibration_cut(constant)
    @test constant_cut.g_full == 1.0
    @test constant_cut.t0 == 0

    # The prefix-sum search reproduces the direct estimator on every candidate.
    a = stationary_ar1(rng, 3_000, 9.0) .+ decaying_offset(3_000, 20.0, 150.0)
    cut = equilibration_cut(a; grid_stride=10)
    candidates = 0:10:floor(Int, 0.9 * length(a))
    direct_neff = [(length(a) - t0) / statistical_inefficiency(a[(t0 + 1):end])
                   for t0 in candidates]
    @test cut.t0 == candidates[argmax(direct_neff)]
    @test cut.neff_t0 ≈ maximum(direct_neff) rtol=1e-8
    @test cut.g_full ≈ statistical_inefficiency(a) rtol=1e-8
end

@testset "single-series equilibration cuts" begin
    rng = Xoshiro(12)
    n = 10_000
    stationary = equilibration_cut(stationary_ar1(rng, n, 5.0))
    @test stationary.t0 <= 0.05n

    noise = stationary_ar1(rng, n, 5.0)
    decay = 200.0
    transient = noise .+ decaying_offset(n, 30.0, decay)
    cut = equilibration_cut(transient)
    @test material_equilibration_cut(cut, table_delta([cut]))
    # The offset has decayed below the noise level (standard deviation ≈ 1.6).
    @test 30.0 * exp(-cut.t0 / decay) < 1.0
    late_t0 = n ÷ 2
    late_neff = (n - late_t0) / statistical_inefficiency(transient[(late_t0 + 1):end])
    @test cut.neff_t0 > cut.neff_0
    @test cut.neff_t0 > late_neff
end

@testset "per-state centring removes the ladder walk" begin
    # A slow stationary walk started in the middle state, whose mean stands out.
    # A single run is not always materially cut without centring (the rate is
    # about one half here, and near alpha for fast walks), so rates are compared.
    rng = Xoshiro(13)
    n, replications = 10_000, 100
    state_means = [0.0, 0.0, 10.0, 0.0, 0.0]
    raw_material, centred_material = 0, 0
    for _ in 1:replications
        states = ladder_walk(rng, n; move_probability=0.005)
        series = state_means[states] .+ stationary_ar1(rng, n, 3.0)
        raw = equilibration_cut(series)
        centred = equilibration_cut(centre_by_state(series, states))
        raw_material += material_equilibration_cut(raw, table_delta([raw]))
        centred_material += material_equilibration_cut(centred, table_delta([centred]))
    end
    alpha = EQUILIBRATION_DELTA_TABLE.alpha
    @info "Ladder-walk material cut rates" raw=raw_material / replications centred=centred_material / replications
    @test centred_material / replications <=
          alpha + 2.5sqrt(alpha * (1 - alpha) / replications)
    @test raw_material / replications >= 0.3
end

@testset "stationary multi-series materiality rule" begin
    n, n_series, replications = 10_000, 10, 200
    alpha = EQUILIBRATION_DELTA_TABLE.alpha
    monte_carlo_bound = alpha + 2.5sqrt(alpha * (1 - alpha) / replications)
    for (n_over_g, seed) in ((40, 14), (200, 15))
        rng = Xoshiro(seed)
        with_rule, without_rule = Float64[], Float64[]
        for _ in 1:replications
            cuts = [equilibration_cut(stationary_ar1(rng, n, n / n_over_g))
                    for _ in 1:n_series]
            push!(with_rule, combine_equilibration_cuts(cuts, table_delta(cuts), 0.5).fraction)
            push!(without_rule, combine_equilibration_cuts(cuts, 0.0, 0.5).fraction)
        end
        false_cut_rate = count(>(0), with_rule) / replications
        mean_cut = sum(with_rule) / replications
        mean_cut_without_rule = sum(without_rule) / replications
        @info "Stationary $(n_series)-series false cuts" n_over_g false_cut_rate mean_cut mean_cut_without_rule
        @test false_cut_rate <= monte_carlo_bound
        @test mean_cut < 0.02
        n_over_g == 40 && @test mean_cut_without_rule > 0.05
    end
end

@testset "materiality threshold look-up" begin
    table = EQUILIBRATION_DELTA_TABLE
    rows, columns = table.n_series, table.log10_n_over_g
    # δ grows with the series count and falls with N/g, so rounding the series
    # count up and N/g down never gives a smaller δ than a neighbouring cell.
    @test all(diff(table.delta; dims=1) .>= 0)
    @test all(diff(table.delta; dims=2) .<= 0)
    between = equilibration_table_delta(2.5, 10^((columns[3] + columns[4]) / 2))
    @test between.delta == table.delta[3, 3]
    @test !between.extrapolated
    @test between.delta >= maximum(table.delta[2:3, 3:4])
    on_grid = equilibration_table_delta(4, 10^columns[5])
    @test on_grid.delta == table.delta[4, 5]
    @test !on_grid.extrapolated

    many = equilibration_table_delta(last(rows) + 5, 10^columns[2])
    @test many.delta == table.delta[end, 2]
    @test many.extrapolated
    short = equilibration_table_delta(2, 10^(first(columns) - 0.5))
    @test short.delta == table.delta[2, 1]
    @test short.extrapolated
    # Clamping above the last column is conservative, so it is not flagged.
    long = equilibration_table_delta(2, 10^(last(columns) + 0.5))
    @test long.delta == table.delta[2, end]
    @test !long.extrapolated

    policy = EquilibrationPolicy()
    @test equilibration_delta(policy, 2, 10^columns[3]).delta == table.delta[2, 3]
    override = EquilibrationPolicy(materiality_delta=0.3)
    @test equilibration_delta(override, 2, 10^columns[3]).delta == 0.3
    # The table only holds for the settings it was calibrated with.
    @test_throws ArgumentError EquilibrationPolicy(grid_stride=5)
end

@testset "one transient among several series" begin
    rng = Xoshiro(16)
    n = 10_000
    series = [stationary_ar1(rng, n, 5.0) for _ in 1:9]
    push!(series, stationary_ar1(rng, n, 5.0) .+ decaying_offset(n, 30.0, 300.0))
    cuts = equilibration_cut.(series)
    combined = combine_equilibration_cuts(cuts, table_delta(cuts), 0.5)
    @test combined.controlling == 10
    @test combined.material[10]
    @test combined.t0 == cuts[10].t0 > 0
    @test !combined.would_be_not_equilibrated
end

# Synthetic single-leg archive: one observable target family and the reduced
# potential of the active state, at a 5 ps logging interval.
function synthetic_equilibration_archive(observable, reduced; active_states=ones(Int, length(observable)))
    frames = [(; step=1250t, replica_index=1, active_state=active_states[t],
                 active_window=1, state_indices=[1, 2],
                 reduced_potentials=active_states[t] == 1 ?
                     [reduced[t], 0.0] : [0.0, reduced[t]])
              for t in eachindex(observable)]
    return (; frames, observable_values=(; observable_1=copy(observable)))
end

# Two states of a three-molecule water box and one density target on both: a single
# logged request (`observable_1`) whose series is shared by the two entries.
const SYNTHETIC_FORCE_FIELD = MolecularForceField(
    joinpath(dirname(pathof(Molly)), "..", "data", "force_fields", "tip3p_standard.xml");
    units=true, float_type=Float32)
synthetic_thermo_state(T) = ThermoState(
    System(joinpath(dirname(pathof(Molly)), "..", "data", "water_3mol_cubic.pdb"),
           SYNTHETIC_FORCE_FIELD; float_type=Float32, dist_cutoff=0.8f0u"nm",
           dist_buffer=0.1f0u"nm", nonbonded_method=SetupCoulombReactionField()),
    Langevin(dt=2.0f0u"fs", temperature=Float32(T)u"K", friction=1.0f0u"ps^-1");
    pressure=1.0f0u"bar", name="T$(T)")
const SYNTHETIC_STAGE = TSSStage(duration=1.0f0u"ps", frame_interval=0.1f0u"ps")
const SYNTHETIC_ENSEMBLE = TSSEnsemble(
    [synthetic_thermo_state(T) for T in (290, 300)]; n_md_steps=10,
    adaptive=TSSStage(duration=1.0f0u"ps"), production=SYNTHETIC_STAGE,
    history_forgetting=Molly.TSSHistoryForgetting(alpha=0.2f0, n_epochs=8))
const SYNTHETIC_TARGETS = TargetSet(
    [AverageTarget(SYNTHETIC_ENSEMBLE, DensityLogger(1); states=:all, reference=0.0,
                   scale=[0.5, 1.0], family=:synthetic)];
    ensembles=(; synthetic=SYNTHETIC_ENSEMBLE))
const SYNTHETIC_STATE = (; state_space=(; thermo_states=[(; integrator=(; dt=4.0u"fs"))]))

@testset "leg report flags a cut above max_fraction and changes nothing" begin
    rng = Xoshiro(17)
    n = 10_000
    drift = [t <= 6_000 ? 20.0 * (1 - t / 6_000) : 0.0 for t in 1:n]
    archive = synthetic_equilibration_archive(
        drift .+ stationary_ar1(rng, n, 3.0), stationary_ar1(rng, n, 3.0))
    before = deepcopy(archive)
    policy = EquilibrationPolicy()
    report = equilibration_report(
        (; synthetic=SYNTHETIC_STATE), (; synthetic=archive), SYNTHETIC_TARGETS, policy;
        reliability_blocks=4)
    replica = only(report.replicas)
    @test replica.would_be_not_equilibrated
    @test replica.t0 > policy.max_fraction * n
    @test replica.controlling_series == "observable_synthetic"
    @test replica.t0_ns ≈ replica.t0 * 0.005
    @test all(row.weighting == :tolerance for row in replica.series
              if row.series_type == :observable)
    @test all(row -> row.block_frames == n / 4, replica.series)
    # Report only: the archive is untouched and every frame is kept.
    @test isequal(archive, before)
end

@testset "loss-sensitivity weighting" begin
    values = [0.2, -0.3]
    set = SYNTHETIC_TARGETS
    sensitivities = target_loss_sensitivities(set, values)
    weights = effective_target_weights(monitoring_targets(set, values))
    @test sensitivities ≈ [2weight * (value - reference) / scale^2
                           for (reference, scale, value, weight) in
                               zip(set.references, set.scales, values, weights)]
    @test isnothing(target_loss_sensitivities(set, [NaN, 0.0]))

    rng = Xoshiro(18)
    archive = synthetic_equilibration_archive(
        stationary_ar1(rng, 2_000, 3.0), stationary_ar1(rng, 2_000, 3.0);
        active_states=rand(rng, 1:2, 2_000))
    report(target_values) = only(equilibration_report(
        (; synthetic=SYNTHETIC_STATE), (; synthetic=archive), SYNTHETIC_TARGETS,
        EquilibrationPolicy(); target_values).replicas)
    @test first(report(values).series).weighting == :sensitivity
    # At the reference the MSE sensitivities vanish, so tolerance weighting is used.
    @test first(report([0.0, 0.0]).series).weighting == :tolerance
    @test isnothing(first(report(values).series).block_frames)
end

@testset "pymbar cross-check" begin
    has_pymbar = success(pipeline(`python3 -c "import pymbar"`; stderr=devnull))
    if !has_pymbar
        @info "pymbar is not importable by python3; skipping the cross-check"
        @test_skip has_pymbar
    else
        rng = Xoshiro(19)
        series = [stationary_ar1(rng, 2_000, 5.0),
                  stationary_ar1(rng, 2_000, 5.0) .+ decaying_offset(2_000, 20.0, 100.0)]
        mktempdir() do dir
            for (i, a) in pairs(series)
                path = joinpath(dir, "series_$(i).txt")
                write(path, join(string.(a), "\n"))
                script = "import numpy as np; from pymbar import timeseries; " *
                         "a = np.loadtxt('$(path)'); " *
                         "t, g, _ = timeseries.detect_equilibration(a, fast=True, nskip=1); " *
                         "print(timeseries.statistical_inefficiency(a, fast=True, mintime=3), t, g)"
                g_full, t0, g_kept = split(readchomp(`python3 -c $script`))
                cut = equilibration_cut(a; grid_stride=1, search_fraction=0.99)
                @test statistical_inefficiency(a) ≈ parse(Float64, g_full) rtol=1e-8
                # pymbar ranks cuts by (N - t0 + 1) / g rather than (N - t0) / g.
                @test abs(cut.t0 - parse(Int, t0)) <= 1
                cut.t0 == parse(Int, t0) &&
                    @test cut.g_kept ≈ parse(Float64, g_kept) rtol=1e-6
            end
        end
    end
end

# Minimal frozen production stand-in for `leg_replay_data`.
struct FixtureLogger
    values::Vector
end
Base.values(logger::FixtureLogger) = logger.values

struct FixtureProduction
    replicas::Vector
end

function fixture_production(frames, logged)
    loggers = NamedTuple{keys(logged)}(map(FixtureLogger, values(logged)))
    sample_loggers = (replay_frames=ReplayFrameLogger(1, frames),)
    return FixtureProduction([(; active_state=(; active_sys=(; loggers)), sample_loggers)])
end

include(joinpath(@__DIR__, "water_replay_reference.jl"))

"""
The fixture's per-frame values `logged` (by `:density`, `:dielectric` or `:rdf_oo`) under
the frame-paired logger names of `set` on the water leg; `box` gives the RDF atom pairs.
"""
function water_logged(set, box, logged)
    requests = values(leg_observables(set, :water).sources)
    oo_pairs = intermolecular_pairs(box, RDF_ELEMENTS.oo...)
    names = leg_logger_names(set, :water)
    return NamedTuple{names}(map(names) do logger
        f = observable_function(first(r for r in requests if r.logger === logger).observable)
        f isa DipoleStatistics ? logged.dielectric :
        f isa BinnedRDF && f.pairs == oo_pairs ? logged.rdf_oo :
        f === Xisto.observable(DensityLogger(1)) ? logged.density :
        error("the fixture logs no values for $(f)")
    end)
end

@testset "water replay fixture" begin
    problem = build_problem(; array_type=Array, families=(:density, :rdf, :dielectric))
    water = problem.ensembles.water
    box = first(Xisto.template_states(water)).system
    state, context = water_replay_reference(problem)
    settings = Xisto.internal_settings(ALGORITHM)
    density_targets = filter(t -> t.family == :density, problem.targets)
    rdf_oo_targets = filter(t -> t.family == :rdf && startswith(first(t.labels), "water_rdf_OO_"),
                            problem.targets)
    dielectric_targets = filter(t -> t.family == :dielectric, problem.targets)
    @test length(rdf_oo_targets) == 1
    sampled_energy = potential_energy(
        first(state.state_space.thermo_states).system; n_threads=1)
    window_frames = [begin
        active_state = first(estimator.state_indices)
        system = state.state_space.thermo_states[active_state].system
        reduced_potentials = zeros(Float64, length(estimator.state_indices))
        reduced_potentials[findfirst(==(active_state), estimator.state_indices)] =
            Molly.reduced_potential(
                state.state_space.thermo_states[active_state],
                sampled_energy,
                system.boundary,
            )
        # The weights the reference's window mixture gives the frame, as a sampler with
        #   its bias would have recorded them.
        x = Float64.(Xisto.window_log_state_bias(estimator)) .- reduced_potentials
        weights = exp.(x .- Xisto.stable_logsumexp(x))
        (window, system, active_state, estimator.state_indices, reduced_potentials, weights)
    end for (window, estimator) in pairs(state.estimators)]
    n_copies = 3
    frames = [begin
        window, system, active_state, state_indices, reduced_potentials, weights =
            window_frames[mod1(i, length(window_frames))]
        ReplayFrame(
            i, 1, deepcopy(system.coords), deepcopy(system.boundary), active_state, window,
            copy(state_indices), copy(reduced_potentials), 0.0, copy(weights))
    end for i in 1:(n_copies * length(window_frames))]
    n_frames = length(frames)
    rng = Xoshiro(20)
    oo_bins = length(EXPERIMENTAL_RDFS.oo)
    logged = (
        density=[(1000.0 + 5randn(rng))u"kg/m^3" for _ in 1:n_frames],
        rdf_oo=[1.0 .+ 0.1randn(rng, oo_bins) for _ in 1:n_frames],
        dielectric=[let dipole = randn(rng, 3)
                        [dipole..., sum(abs2, dipole), 30.0]
                    end for _ in 1:n_frames],
    )

    @testset "per-frame observable values reproduce predictions" begin
        cache = tss_replay_cache(state, frames, Float64)
        physical_u = mbar_physical_reduced_potentials(context, cache, context.params)
        set = TargetSet(vcat(density_targets, rdf_oo_targets, dielectric_targets[1:1]);
                        ensembles=(; water))
        observable_values = request_values(set, :water, water_logged(set, box, logged))
        summary = summarize_tss_replay_frames(
            state, cache;
            observable_values,
            observable_sources=leg_observables(set, :water).sources,
            compute_gradients=false,
            active_indices=context.active_indices,
            params=context.params,
            physical_reduced_potentials=physical_u,
            recompute_observables=false,
            log_replay_phases=false,
        )
        predictions = target_set_values(set, (water=state,), (water=summary,))
        policy = settings.equilibration_policy
        series(j, policy) = entry_frame_series(
            set, j, :water, (water=(; observable_values),), policy)
        names = [ts.name for ts in Xisto.template_states(water)]
        checked = findall(entry -> entry.family in (:density, :rdf), set.entries)
        @test length(checked) == length(EXPERIMENTAL_DENSITIES) + length(EXPERIMENTAL_RDFS.oo)
        for j in checked
            state_i = findfirst(==(set.entry_states[j]), names)
            weights = summary.weights.weights[
                :, findfirst(==(state_i), summary.weights.target_states)]
            @test sum(weights .* series(j, policy)) ≈ predictions[j] rtol=1e-10
        end
        dielectric = only(findall(entry -> entry.family == :dielectric, set.entries))
        # The dielectric fluctuation estimator uses the per-frame |M|^2.
        @test series(dielectric, policy) ==
              [statistics[4] for statistics in logged.dielectric]
        # Its value on one frame has no fluctuation, so it is constant.
        @test series(dielectric, EquilibrationPolicy()) ≈ ones(n_frames) atol=1e-10
    end

    @testset "report mode changes no statistic" begin
        target_set = TargetSet(
            vcat(density_targets, dielectric_targets); ensembles=(; water),
            family_weights=Dict(:density => 1.0, :dielectric => 1.0))
        production = fixture_production(frames, water_logged(target_set, box, logged))
        validity = TSSValiditySettings(ess_policy=MBARReplayESSPolicy(
            min_target_ess=1.0, min_target_retention=0.01,
            min_candidate_ess=1.0, min_candidate_retention=0.01))
        evaluate(policy; history_writer=nothing) = evaluate_optimisation_epoch(
            (water=state,), (water=production,), (water=context,);
            targets=target_set,
            parameter_training=problem.parameters,
            validity_settings=validity,
            optimiser_settings=settings.optimiser,
            optimise=false,
            history_writer, epoch=1, validation_attempt=0,
            equilibration_policy=policy,
            gradient_parallel=false)
        unset = evaluate(nothing)
        off = evaluate(EquilibrationPolicy(mode=:off))
        # A production loop's optimisation gate (evaluate_and_decide) is called
        # once with the evaluated checkpoint, before any chain, and changes nothing.
        seen = NamedTuple[]
        gated = evaluate_optimisation_epoch(
            (water=state,), (water=production,), (water=context,);
            targets=target_set, parameter_training=problem.parameters,
            validity_settings=validity, optimiser_settings=settings.optimiser,
            optimise=false, epoch=1, validation_attempt=0, gradient_parallel=false,
            optimisation_gate=checkpoint -> (push!(seen, checkpoint); false))
        @test length(seen) == 1
        @test only(seen).archive_classification == gated.archive_classification
        @test only(seen).evaluation_valid == gated.evaluation_valid
        @test only(seen).optimisation_ready == gated.optimisation_ready
        @test only(seen).fresh_loss_diagnostic === gated.fresh_loss_diagnostic
        @test isnothing(gated.optimisation)
        report_dir = mktempdir()
        reported = evaluate(settings.equilibration_policy;
                            history_writer=OptimisationHistoryWriter(report_dir))

        @test isnothing(unset.equilibration)
        @test isnothing(off.equilibration)
        replica = only(reported.equilibration.replicas)
        @test replica.leg == :water
        @test replica.n_frames == n_frames
        @test [row.series for row in replica.series] ==
              ["observable_density", "observable_dielectric", "reduced_potential"]

        # The replay statistics, the gates and the optimiser's inputs are those of an
        #   evaluation without the report, to round-off (the gradients are threaded).
        numbers(x::Number) = [Float64(ustrip(x))]
        numbers(x::AbstractArray{<:Number}) = vec(Float64.(ustrip.(x)))
        numbers(x) = reduce(vcat, (numbers(v) for v in (x isa AbstractDict ? values(x) : x));
                            init=Float64[])
        summary_statistics(result) = numbers(map(values(result.summaries)) do summary
            (summary.weights.weights,
             summary.replay_free_energies.free_energies,
             summary.free_energy_gradients.gradients,
             map(averages -> averages.averages, values(summary.observable_averages)),
             map(gradients -> gradients.gradients, values(summary.observable_gradients)))
        end)
        gates(result) = (result.archive_classification, result.evaluation_valid,
                         result.direction_ready, result.evaluation_accepted,
                         result.optimisation_ready, result.sampling_accepted, result.accepted)
        optimiser_inputs(result) = optimisation_targets(
            target_set, (water=state,), result.summaries)
        for other in (off, reported)
            @test summary_statistics(other) ≈ summary_statistics(unset) rtol=1e-8
            @test gates(other) == gates(unset)
            @test other.fresh_loss_diagnostic.loss ≈ unset.fresh_loss_diagnostic.loss rtol=1e-8
            inputs, expected = optimiser_inputs(other), optimiser_inputs(unset)
            @test inputs.values ≈ expected.values rtol=1e-8
            # Entries that nearly cancel carry the threaded round-off: ~1e-7 of the norm,
            #   between two evaluations without the report too.
            @test inputs.gradients ≈ expected.gradients rtol=1e-5
        end
        # The report is recorded, one row per series.
        @test countlines(joinpath(report_dir, "equilibration.csv")) == 1 + length(replica.series)
    end

    @testset "production loop records the report" begin
        target_set = TargetSet(
            vcat(density_targets, dielectric_targets); ensembles=(; water),
            family_weights=Dict(:density => 1.0, :dielectric => 1.0))
        # The production stage's logged data, by logger name, and the runs' sampling states.
        data = (water=(; frames, observable_values=water_logged(target_set, box, logged)),)
        runs = (water=(; state),)
        mktempdir() do dir
            report = record_production_equilibration(
                runs, data, target_set, settings.equilibration_policy, settings.validity,
                OptimisationHistoryWriter(dir); epoch=2, attempt=1)
            @test countlines(joinpath(dir, "equilibration.csv")) ==
                  1 + length(only(report.replicas).series)
            @test isnothing(record_production_equilibration(
                runs, data, target_set, EquilibrationPolicy(mode=:off), settings.validity,
                OptimisationHistoryWriter(dir); epoch=2, attempt=2))
        end
    end
end

@testset "look-up statistic is robust to an early transient" begin
    # A strong early transient inflates the full-series g; keyed on it, the
    # transient would raise its own materiality threshold. The second-half g
    # that keys the table is unaffected by it.
    rng = Xoshiro(21)
    n, g = 10_000, 20.0
    stationary = stationary_ar1(rng, n, g)
    transient = stationary .+ decaying_offset(n, 30.0, 300.0)
    clean, perturbed = equilibration_cut(stationary), equilibration_cut(transient)
    @test perturbed.g_full > 2 * clean.g_full
    @test perturbed.g_late ≈ clean.g_late rtol=0.05
    by_late = equilibration_table_delta(4, n / perturbed.g_late).delta
    by_full = equilibration_table_delta(4, n / perturbed.g_full).delta
    @test by_late < by_full
    @test material_equilibration_cut(perturbed, by_late)
end

@testset "report failures are recorded and ignored" begin
    mktempdir() do dir
        writer = optimisation_history_writer(OptimisationHistorySettings(
            output_dir=dir, run_id="failure"))
        @test isnothing(report_equilibration_failure(
            ErrorException("boom"), writer; epoch=3, phase=:checkpoint))
        events = readlines(joinpath(dir, "failure", "epoch_events.csv"))
        @test any(line -> occursin("equilibration_report_failed", line), events)
        @test isnothing(report_equilibration_failure(
            ErrorException("boom"), nothing; epoch=3, phase=:production_data))
    end
end
