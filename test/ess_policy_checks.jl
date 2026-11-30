using Test

using Xisto
using Xisto: MBARReplayESSPolicy, TSSValiditySettings, ess_reason,
    mbar_snapshot_ess_diagnostics

@testset "MBAR ESS policy" begin
    settings = TSSValiditySettings(
        ess_policy=MBARReplayESSPolicy(
            min_target_ess=50,
            min_target_retention=0.5,
            min_candidate_ess=50,
            min_candidate_retention=0.5,
        ))
    baseline = (
        target_states=[2, 4],
        target_ess=[120.0, 100.0],
        target_max_weights=[0.02, 0.03],
        frame_count=1000,
        candidate_ess=140.0,
        candidate_max_weight=0.025,
    )
    supported = merge(baseline, (
        target_ess=[70.0, 60.0],
        candidate_ess=75.0,
    ))
    diagnostics = mbar_snapshot_ess_diagnostics(
        supported, settings; baseline, label="proposed")
    @test diagnostics.accepted
    @test diagnostics.min_target_ess_ratio == 0.06
    @test diagnostics.min_target_ess_retention ≈ 70 / 120
    @test diagnostics.candidate_ess_retention ≈ 75 / 140
    @test diagnostics.min_target_ess_state == 4
    @test diagnostics.max_weight == 0.03
    float32_settings = TSSValiditySettings(ess_policy=MBARReplayESSPolicy(
        min_target_ess=50f0,
        min_target_retention=0.5f0,
        min_candidate_ess=50f0,
        min_candidate_retention=0.5f0,
    ))
    @test mbar_snapshot_ess_diagnostics(
        supported, float32_settings; baseline).accepted

    low_absolute = merge(supported, (target_ess=[70.0, 49.0],))
    diagnostics = mbar_snapshot_ess_diagnostics(
        low_absolute, settings; baseline)
    @test !diagnostics.accepted
    @test ess_reason(diagnostics) ==
        :low_target_ess_and_target_ess_retention

    low_retention = merge(supported, (target_ess=[59.0, 60.0],))
    diagnostics = mbar_snapshot_ess_diagnostics(
        low_retention, settings; baseline)
    @test !diagnostics.accepted
    @test ess_reason(diagnostics) == :target_ess_retention

    low_candidate = merge(supported, (candidate_ess=49.0,))
    diagnostics = mbar_snapshot_ess_diagnostics(
        low_candidate, settings; baseline)
    @test !diagnostics.accepted
    @test ess_reason(diagnostics) ==
        :low_candidate_ess_and_candidate_ess_retention
end
