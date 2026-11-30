using Test

using Xisto
using Xisto: ess_retention_retry_factor

# √(-ln r) linear in the step scale s, from `current` at s = 0 to `full` at s = 1.
model_retention(current, full, s) =
    exp(-(sqrt(-log(current)) + s * (sqrt(-log(full)) - sqrt(-log(current))))^2)

@testset "ESS retention retry factor" begin
    threshold, interior = 0.16, 0.95
    # A failed trial is shortened onto the interior target, which the model meets.
    for (current, full) in ((1.0, 0.05), (0.56, 0.14), (0.3, 0.1))
        factor = ess_retention_retry_factor(current, full, threshold, interior)
        @test 0 < factor < 1
        @test model_retention(current, full, factor) ≈ threshold^interior
    end
    # A step that starts between the threshold and the interior target aims at the
    # threshold itself.
    near = 0.168
    @test threshold < near < threshold^interior
    factor = ess_retention_retry_factor(near, 0.08, threshold, interior)
    @test model_retention(near, 0.08, factor) ≈ threshold
    # Recorded trials (epoch 1, proposal 4 of a water run): retention 0.200 before the
    # step and 0.097 at the full step; halving measured 0.142, quartering 0.169. The
    # model reproduces both, and its single retry lands on the interior target that
    # halving needed two retries to pass.
    @test model_retention(0.200, 0.097, 0.5) ≈ 0.142 atol=0.002
    @test model_retention(0.200, 0.097, 0.25) ≈ 0.169 atol=0.002
    factor = ess_retention_retry_factor(0.200, 0.097, threshold, interior)
    @test 0.125 < factor < 0.25
    @test model_retention(0.200, 0.097, factor) ≈ threshold^interior
    # Nothing to predict: the retention passed, is missing, or did not fall.
    @test isnothing(ess_retention_retry_factor(0.5, 0.2, threshold, interior))
    @test isnothing(ess_retention_retry_factor(nothing, 0.1, threshold, interior))
    @test isnothing(ess_retention_retry_factor(0.5, nothing, threshold, interior))
    @test isnothing(ess_retention_retry_factor(0.15, 0.1, threshold, interior))
    @test isnothing(ess_retention_retry_factor(0.5, 0.0, threshold, interior))
end
