using Random
using Test

using Xisto
using Xisto: AcceptanceDecision, OptimisationTargets, OptimiserSettings,
    SupportDiagnostics, TSSValiditySettings, draw_test_block_offset,
    epoch_rng, line_search_step, mbar_ess_thresholds, proposal_stop_reason,
    replay_test_split, scaled_ess_settings, test_block_positions

# Frames of `n_windows` TSS windows visited in turn, `lengths[r]` frames for replica `r`, in
#   chronological order within each replica (replicas interleaved, as archives may be).
toy_state(n_windows) = (; estimators=collect(1:n_windows))
function toy_frames(lengths; n_windows=2)
    frames = NamedTuple[]
    for i in 1:maximum(lengths), (replica, n) in pairs(lengths)
        i <= n && push!(frames, (; replica_index=replica, step=i,
                                   active_window=mod1(i, n_windows)))
    end
    return frames
end
replica_positions(frames, replica) = findall(f -> f.replica_index == replica, frames)

@testset "test blocks: evenly spaced, wrapping, offset by the RNG" begin
    for n_blocks in (4, 7, 10, 13), n_test in 1:(n_blocks ÷ 2), offset in 0:(n_blocks - 1)
        positions = test_block_positions(n_blocks, n_test, offset)
        @test length(unique(positions)) == n_test
        @test all(in(1:n_blocks), positions)
        # Circular gaps differ by at most one block: no run of test blocks at one end.
        gaps = diff(vcat(positions, first(positions) + n_blocks))
        @test maximum(gaps) - minimum(gaps) <= 1
        @test offset + 1 in positions
    end
    # Each block is held out equally often over the offsets.
    counts = zeros(Int, 10)
    foreach(offset -> counts[test_block_positions(10, 3, offset)] .+= 1, 0:9)
    @test all(==(3), counts)

    # The offset is a function of (seed, epoch) and does not advance the sampling stream.
    rng = epoch_rng(7, 3)
    reference = rand(copy(rng), 100)
    offset = draw_test_block_offset(rng, 10)
    @test rand(rng, 100) == reference
    @test draw_test_block_offset(epoch_rng(7, 3), 10) == offset
    @test length(unique(draw_test_block_offset(epoch_rng(7, epoch), 10)
                        for epoch in 1:20)) > 1
end

@testset "test split of an archive" begin
    lengths = [100, 83, 120]
    frames = toy_frames(lengths)
    state = toy_state(2)
    n_blocks, n_test = 10, 3
    for offset in (0, 4, 9)
        split = replay_test_split(state, frames, n_blocks, n_test, offset)
        @test sort(vcat(split.train, split.test)) == eachindex(frames)
        @test isempty(intersect(split.train, split.test))
        positions = test_block_positions(n_blocks, n_test, offset)
        @test split.reason == Symbol("test_blocks_", join(positions, '_'))
        for (replica, n) in pairs(lengths)
            # Per replica: its own chronological blocks, the same positions held out.
            own = replica_positions(frames, replica)
            rank = Dict(frame_i => k for (k, frame_i) in pairs(own))
            held = sort([rank[i] for i in split.test if frames[i].replica_index == replica])
            bounds = [fld(b * n, n_blocks) for b in 0:n_blocks]
            @test held == reduce(vcat, [collect(bounds[b] + 1:bounds[b + 1])
                                        for b in positions])
            @test abs(length(held) / n - n_test / n_blocks) < 2 / n_blocks
        end
        @test split == replay_test_split(state, frames, n_blocks, n_test, offset)
    end
    @test replay_test_split(state, frames, n_blocks, n_test, 0).test !=
          replay_test_split(state, frames, n_blocks, n_test, 1).test

    # Too few frames for the blocks, or a subset without a window: no split.
    short = replay_test_split(state, toy_frames([100, 9]), n_blocks, n_test, 0)
    @test isnothing(short.test) && isnothing(short.train)
    @test short.reason == :insufficient_frames
    # Window 2 is visited only in the first block of one replica: held out at offset 0.
    lonely = [(; f..., active_window=f.step <= 10 && f.replica_index == 1 ?
                  mod1(f.step, 2) : 1) for f in toy_frames([100])]
    @test replay_test_split(state, lonely, n_blocks, n_test, 0).reason == :missing_window
    @test replay_test_split(state, lonely, n_blocks, n_test, 1).reason == :missing_window
end

@testset "subset ESS floors" begin
    # The absolute ESS floors scale with the fraction; retentions do not.
    settings = TSSValiditySettings(ess_policy=Xisto.MBARReplayESSPolicy(
        min_target_ess=40.0, min_target_retention=0.3, min_candidate_ess=60.0,
        min_candidate_retention=0.2))
    scaled = mbar_ess_thresholds(scaled_ess_settings(settings, 0.25).ess_policy)
    full = mbar_ess_thresholds(settings.ess_policy)
    @test scaled.target ≈ 0.25 * full.target && scaled.candidate ≈ 0.25 * full.candidate
    @test (scaled.target_retention, scaled.candidate_retention) ==
          (full.target_retention, full.candidate_retention)
end

@testset "line search with a held-out check" begin
    targets = OptimisationTargets([1.0], reshape([1.0], 1, 1), [0.0], [1.0])
    candidate(proposed) = (; values=[0.5], support=SupportDiagnostics(), candidate=copy(proposed))
    scales, checks = Float64[], Any[]
    # The training loss falls at every scale; the held-out loss only below scale 1.
    step, _ = line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(), candidate;
        max_trials=3,
        trial_callback=(; scale, step, kwargs...) -> push!(scales, scale),
        holdout_check=(proposed, c) -> begin
            push!(checks, (proposed, c))
            AcceptanceDecision(only(proposed) > -1.0, only(proposed) > -1.0 ?
                               :accepted : :test_loss_not_improved)
        end)
    @test step.acceptance.accepted
    @test scales == [1.0, 0.5]
    @test only(step.proposed_params) ≈ -0.5
    @test [only(p) for (p, _) in checks] ≈ [-1.0, -0.5]
    @test all(p == c for (p, c) in checks)

    # Never improved held out: the chain's stop reason says so.
    step, _ = line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(), candidate; max_trials=2,
        holdout_check=(_, _) -> AcceptanceDecision(false, :test_loss_not_improved))
    @test !step.acceptance.accepted
    @test proposal_stop_reason(step) == :test_loss_not_improved
    step, _ = line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(), candidate; max_trials=1,
        holdout_check=(_, _) -> AcceptanceDecision(false, :low_test_ess))
    @test proposal_stop_reason(step) == :test_support_boundary

    # A trial that fails the training checks never reaches the held-out check.
    called = Ref(false)
    step, _ = line_search_step(
        [0.0], targets, ones(1, 1), [-1.0], OptimiserSettings(),
        proposed -> (; values=[2.0], support=SupportDiagnostics(), candidate=nothing);
        max_trials=2, holdout_check=(_, _) -> (called[] = true; AcceptanceDecision(true, :accepted)))
    @test !called[]
    @test proposal_stop_reason(step) == :no_descent
end
