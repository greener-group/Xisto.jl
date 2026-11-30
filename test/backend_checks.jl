using Test

using Xisto
using Xisto: AbstractTarget
using LinearAlgebra
using Random

@testset "checkpoint assessment uses archive gates" begin
    accepted = Xisto.checkpoint_assessment(true, false)
    @test accepted.evaluation_accepted
    @test !accepted.direction_ready
    @test !accepted.optimisation_ready

    ready = Xisto.checkpoint_assessment(true, true)
    @test ready.evaluation_accepted
    @test ready.optimisation_ready

    invalid = Xisto.checkpoint_assessment(false, true)
    @test !invalid.evaluation_accepted
    @test !invalid.optimisation_ready

    # Validity reads the ESS floors and the split checks, direction readiness the Fisher
    #   check; a replay/TSS parity far beyond any former tolerance (1–2 kT) changes neither.
    parity(difference) = Xisto.ReplayTSSDiagnostics(
        "water", difference, 0.1, difference + 0.2262, 10, 10, :estimated)
    leg(; ess, fisher, difference) = (; parity=parity(difference), ess=(; accepted=ess),
                                      fisher=(; accepted=fisher))
    for difference in (0.0, 1e3), ess in (true, false), fisher in (true, false),
            split in (true, false)
        diagnostics = (water=leg(; ess, fisher, difference),
                       vacuum=leg(; ess=true, fisher=true, difference=0.0))
        @test Xisto.checkpoint_evaluation_valid(diagnostics, (; accepted=split)) ==
              (ess && split)
        @test Xisto.checkpoint_fisher_valid(diagnostics) == fisher
    end
end

@testset "aligned legs" begin
    @test Xisto.aligned_legs(
        (water=1, vacuum=2, crystal=3),
        (water=4, vacuum=5, crystal=6),
    ) == (:water, :vacuum, :crystal)
    @test_throws ArgumentError Xisto.aligned_legs(
        (water=1, vacuum=2), (vacuum=3, water=4))
end

# A target with one entry and no requirements; the split check below never reads it.
struct UnusedTarget <: AbstractTarget end
Xisto.target_entries(::UnusedTarget) =
    [(label="unused", family=:default, reference=0.0, scale=1.0, weight=1.0)]

@testset "named split diagnostics require window coverage in both halves" begin
    state = (; estimators=fill(nothing, 2))
    summary = (; frames=[(; active_window=1), (; active_window=2)])
    set = Xisto.TargetSet([UnusedTarget()]; ensembles=(;))
    diagnostics = Xisto.named_split_diagnostics(
        (water=state,), (water=summary,), set)
    @test !diagnostics.accepted
    @test diagnostics.reason == :insufficient_split_frames
    @test isempty(diagnostics.checks)
end

@testset "family split diagnostics use weighted normalized RMS" begin
    checks = [
        (; family=:density, weight=1.0, normalized_difference=0.5),
        (; family=:density, weight=3.0, normalized_difference=1.5),
        (; family=:rdf, weight=1.0, normalized_difference=0.25),
    ]
    diagnostics = Xisto.family_split_diagnostics(checks, 1.0)
    density = only(filter(row -> row.family == :density, diagnostics))
    rdf = only(filter(row -> row.family == :rdf, diagnostics))
    @test density.score ≈ sqrt(1.75)
    @test !density.accepted
    @test rdf.score ≈ 0.25
    @test rdf.accepted

    noisy = Xisto.family_split_diagnostics(checks, 1.0; noise_thresholds=Dict(:density => 1.4))
    @test only(filter(row -> row.family == :density, noisy)).accepted
    @test only(filter(row -> row.family == :density, noisy)).noise_threshold == 1.4
end

@testset "F quantiles" begin
    # Tabulated values: t₉(0.975)², t₈(0.975)², χ²₁(0.95), F(5, 9; 0.99), χ²₅(0.99)/5.
    @test Xisto.f_distribution_quantile(0.95, 1, 9) ≈ 2.262157^2 rtol=1e-6
    @test Xisto.f_distribution_quantile(0.95, 1, 8) ≈ 2.306004^2 rtol=1e-6
    @test Xisto.f_distribution_quantile(0.95, 1, 1e9) ≈ 3.841459 rtol=1e-6
    @test Xisto.f_distribution_quantile(0.99, 5, 9) ≈ 6.056941 rtol=1e-6
    @test Xisto.f_distribution_quantile(0.99, 5, 1e9) ≈ 15.086272 / 5 rtol=1e-6
    @test_throws ArgumentError Xisto.f_distribution_quantile(1.0, 1, 9)
end

struct IndexedTarget <: AbstractTarget
    i::Int
end
Xisto.target_entries(t::IndexedTarget) =
    [(label="t$(t.i)", family=:f, reference=0.0, scale=1.0, weight=1.0)]

# Ten chronological block estimates of a stationary Gaussian archive (correlation ρ between
#   the m checks): the halves are blocks 1–5 and 6–10, the jackknife deletes one block.
function stationary_archive(rng, m, ρ)
    L = cholesky(fill(ρ, m, m) + (1 - ρ) * I).L
    blocks = permutedims(reduce(hcat, [L * randn(rng, m) for _ in 1:10]))
    full = vec(sum(blocks; dims=1)) ./ 10
    replicates = (permutedims(full) .* 10 .- blocks) ./ 9
    difference = vec(sum(blocks[1:5, :]; dims=1) .- sum(blocks[6:10, :]; dims=1)) ./ 5
    return (; full, replicates, difference)
end

split_policy(m; tolerance=1.0, significance=0.05) = SplitValidation(
    [SplitCheck(IndexedTarget(i); tolerance, family=:f) for i in 1:m];
    aggregation=:family_rms, significance)

@testset "split noise test: one check is the two-sample t test" begin
    archive = stationary_archive(Xoshiro(3), 1, 0.0)
    allowances = Xisto.split_noise_allowances(
        split_policy(1; tolerance=0.5), archive.replicates, archive.full)
    pseudo = 10 .* archive.full .- 9 .* vec(archive.replicates)
    pooled = (sum(abs2, pseudo[1:5] .- sum(pseudo[1:5]) / 5) +
              sum(abs2, pseudo[6:10] .- sum(pseudo[6:10]) / 5)) / 8
    standard_error = sqrt(pooled * (1 / 5 + 1 / 5))
    @test only(allowances.standard_errors) ≈ standard_error
    @test only(allowances.thresholds) ≈ 2.306004 * standard_error / 0.5 rtol=1e-6
    # One check alone: the family threshold is the check's.
    @test allowances.family_thresholds[:f] ≈ only(allowances.thresholds)
    # Without replicates there is no noise allowance (the tolerance-only test).
    none = Xisto.split_noise_allowances(split_policy(2), nothing, nothing)
    @test none.thresholds == zeros(2) && none.family_thresholds[:f] == 0.0
end

@testset "split noise test holds its false-alarm rate on stationary halves" begin
    rng = Xoshiro(7)
    # The tolerance is negligible, so the noise test alone decides.
    false_alarms(m, ρ) = sum(1:2000) do _
        archive = stationary_archive(rng, m, ρ)
        allowances = Xisto.split_noise_allowances(
            split_policy(m; tolerance=1e-9), archive.replicates, archive.full)
        checks = [(; family=:f, weight=1.0, normalized_difference=abs(d) / 1e-9)
                  for d in archive.difference]
        !only(Xisto.family_split_diagnostics(
            checks, 1.0; noise_thresholds=allowances.family_thresholds)).accepted
    end / 2000
    # One check, correlated families (a property over neighbouring states) and a family
    #   with more checks than blocks: calibrated at α = 0.05.
    for (m, ρ) in ((1, 0.0), (6, 0.8), (100, 0.9))
        @test 0.03 <= false_alarms(m, ρ) <= 0.07
    end
    # Nearly independent checks: conservative.
    @test false_alarms(6, 0.0) <= 0.05
end

@testset "split checks fail only on a relevant, significant disagreement" begin
    archive = stationary_archive(Xoshiro(11), 1, 0.0)
    for (tolerance, difference_in_se, accepted) in (
            (1e-9, 1.0, true),     # within the noise
            (1e-9, 6.0, false),    # beyond both the noise and the tolerance
            (1e3, 6.0, true))      # significant, but within the tolerance
        policy = split_policy(1; tolerance)
        allowances = Xisto.split_noise_allowances(policy, archive.replicates, archive.full)
        d = difference_in_se * only(allowances.standard_errors)
        check = (; family=:f, weight=1.0, normalized_difference=d / tolerance)
        @test only(Xisto.family_split_diagnostics(
            [check], 1.0; noise_thresholds=allowances.family_thresholds)).accepted == accepted
    end
    @test_throws ArgumentError SplitValidation([SplitCheck(IndexedTarget(1); tolerance=1.0)];
                                               significance=1.0)
end

@testset "empirical MBAR KL uses aligned candidate weights" begin
    weights(p) = Xisto.MBARReplayWeights(
        1, [1], [1, 2], reshape(log.(p), 2, 1), reshape(p, 2, 1),
        [0.0], [inv(sum(abs2, p))], ones(1, 1), nothing)
    reference = weights([0.5, 0.5])
    candidate = weights([0.75, 0.25])
    expected = 0.75log(1.5) + 0.25log(0.5)
    diagnostic = Xisto.mbar_weight_kl_diagnostics(reference, candidate)
    @test diagnostic.maximum ≈ expected
    @test diagnostic.state == 1
    misaligned = Xisto.MBARReplayWeights(
        1, [1], [2, 1], candidate.log_weights, candidate.weights,
        candidate.free_energies, candidate.ess, candidate.window_weight_mass, nothing)
    @test_throws ArgumentError Xisto.mbar_weight_kl_diagnostics(reference, misaligned)
end

@testset "conditional KL separates design average from worst-state constraint" begin
    conditions = [
        Xisto.ConditionalFisherConstraint(:water, 1, 0.25,
                                                  reshape([1.0], 1, 1)),
        Xisto.ConditionalFisherConstraint(:water, 2, 0.75,
                                                  reshape([9.0], 1, 1)),
    ]
    metric = Xisto.ConditionalKLMetric(
        reshape([7.0], 1, 1), conditions,
        reshape([8.0], 1, 1), reshape([1.0], 1, 1))
    diagnostics = Xisto.conditional_kl_diagnostics([2.0], metric)
    @test diagnostics.average ≈ 14.0
    @test diagnostics.maximum ≈ 18.0
    @test diagnostics.limiting_state == 2
    scaled, _, _ = Xisto.scaled_to_kl([2.0], metric, 0.5)
    @test Xisto.estimated_kl(scaled, metric) ≈ 0.5
    @test Xisto.conditional_kl_diagnostics(scaled, metric).average < 0.5
end

@testset "named empirical KL reports all state conditions" begin
    function weights(columns)
        matrix = hcat(columns...)
        Xisto.MBARReplayWeights(
            1, collect(1:length(columns)), collect(axes(matrix, 1)), log.(matrix),
            matrix, zeros(length(columns)),
            [inv(sum(abs2, column)) for column in columns],
            ones(1, length(columns)), nothing)
    end
    reference = weights(([0.5, 0.5], [0.5, 0.5]))
    candidate = weights(([0.75, 0.25], [0.9, 0.1]))
    diagnostic = Xisto.named_mbar_weight_kl(
        (water=(; weights=reference),), (water=(; weights=candidate),))
    # Per-state KL(candidate ‖ reference) of the two target states.
    kl(q) = sum(q .* log.(q ./ [0.5, 0.5]))
    @test diagnostic.average ≈ (kl([0.75, 0.25]) + kl([0.9, 0.1])) / 2
    @test diagnostic.maximum ≈ kl([0.9, 0.1])
    @test diagnostic.leg == :water
    @test diagnostic.state == 2
end

@testset "replay KL context separates step sums from archive displacement" begin
    weights(p) = Xisto.MBARReplayWeights(
        1, [1], [1, 2], reshape(log.(p), 2, 1), reshape(p, 2, 1),
        [0.0], [inv(sum(abs2, p))], ones(1, 1), nothing)
    reference = (water=(; weights=weights([0.5, 0.5])),)
    current = (water=(; weights=weights([0.65, 0.35])),)
    candidate = (water=(; weights=weights([0.75, 0.25])),)
    step = Xisto.named_mbar_weight_kl(current, candidate)
    context = Xisto.replay_kl_context(
        reference, current, candidate, step, 0.01, 0.005)
    current_kl = Xisto.named_mbar_weight_kl(reference, current).maximum
    candidate_kl = Xisto.named_mbar_weight_kl(reference, candidate).maximum
    @test context.current_empirical_archive_kl ≈ current_kl
    @test context.empirical_archive_kl ≈ candidate_kl
    @test context.empirical_step_kl == step.maximum
    @test context.candidate_cumulative ≈ 0.01 + step.maximum
    # Without a step KL (non-MBAR legs) the quadratic estimate is used.
    @test Xisto.replay_kl_context(
        reference, current, candidate, nothing, 0.01, 0.005).candidate_cumulative ≈ 0.015
end

@testset "state Fisher is the local curvature of conditional replay KL" begin
    delta = 1e-3
    scores = ([0.0, 1.0, 2.0, 3.0], [-2.0, -1.0, 1.0, 2.0])
    reference_columns = [fill(0.25, 4) for _ in scores]
    candidate_columns = [begin
        unnormalized = reference_columns[i] .* exp.(-delta .* scores[i])
        unnormalized ./ sum(unnormalized)
    end for i in eachindex(scores)]
    weights(columns) = begin
        matrix = hcat(columns...)
        Xisto.MBARReplayWeights(
            1, collect(eachindex(columns)), collect(axes(matrix, 1)), log.(matrix),
            matrix, zeros(length(columns)),
            [inv(sum(abs2, column)) for column in columns],
            ones(1, length(columns)), nothing)
    end
    exact = Xisto.mbar_weight_kl_diagnostics(
        weights(reference_columns), weights(candidate_columns)).values
    quadratic = [delta^2 * only(Xisto.state_gradient_moments(
        reshape(score, :, 1), reference_columns[i]).fisher) / 2
        for (i, score) in pairs(scores)]
    @test exact ≈ quadratic rtol=2e-3
end
