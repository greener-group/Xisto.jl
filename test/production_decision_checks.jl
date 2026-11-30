using Test

using Xisto
using Xisto: evaluate_and_decide, production_decision

# Synthetic checkpoints. Times are plain numbers (ns).

function synthetic_result(; evaluation_valid=true, direction_ready=evaluation_valid)
    return (; evaluation_valid, evaluation_accepted=evaluation_valid, direction_ready,
            optimisation_ready=evaluation_valid && direction_ready,
            archive_classification=direction_ready ? :ready : :not_evaluated,
            equilibration=nothing)
end

decide(result; extension=0, max_extensions=2, optimise=true, extension_time=10.0,
       imprecise=false) =
    production_decision(result, extension, max_extensions; optimise, extension_time,
                        imprecise)

@testset "invalid evaluation extends once per remaining extension, then stops" begin
    invalid = synthetic_result(; evaluation_valid=false)
    for extension in 0:1
        d = decide(invalid; extension)
        @test d.action == :extend_production && d.reason == :evaluation_invalid
        @test d.extra_time == 10.0
    end
    stopped = decide(invalid; extension=2)
    @test stopped.action == :stop_rejected && stopped.reason == :evaluation_invalid
    @test isnothing(stopped.extra_time)
    @test decide(invalid; max_extensions=0).action == :stop_rejected
    # An invalid evaluation is rule 1 for validation epochs too.
    @test decide(invalid; optimise=false).action == :extend_production
end

@testset "validation finishes, every other valid checkpoint optimises" begin
    ready = synthetic_result()
    d = decide(ready; optimise=false)
    @test d.action == :finish_validation && d.reason == :validation
    d = decide(ready)
    @test d.action == :finish_epoch && d.reason == :optimise && isnothing(d.extra_time)
    # Neither the direction state nor the extension count changes rule 3.
    @test decide(synthetic_result(; direction_ready=false)).action == :finish_epoch
    @test decide(ready; extension=2).action == :finish_epoch
end

@testset "an imprecise target extends a valid checkpoint while extensions remain" begin
    ready = synthetic_result()
    for optimise in (true, false)
        d = decide(ready; optimise, imprecise=true)
        @test d.action == :extend_production && d.reason == :target_precision
        @test d.extra_time == 10.0
    end
    # The last extension is kept for an invalid evaluation; without one to spare the
    #   checkpoint goes on as a precise one would.
    for extension in 1:2
        @test decide(ready; extension, imprecise=true).action == :finish_epoch
        @test decide(ready; extension, optimise=false, imprecise=true).action ==
              :finish_validation
    end
    @test decide(ready; max_extensions=1, imprecise=true).action == :finish_epoch
    # An invalid evaluation stays rule 1.
    invalid = synthetic_result(; evaluation_valid=false)
    @test decide(invalid; imprecise=true).reason == :evaluation_invalid
    @test decide(invalid; extension=2, imprecise=true).action == :stop_rejected
    # The production loop's sequence (one decision per extension): precision extensions
    #   never starve the recovery of an invalid evaluation that follows them.
    for max_extensions in 2:4
        extension = 0
        while decide(ready; extension, max_extensions, imprecise=true).action ==
              :extend_production
            extension += 1
        end
        @test extension == max_extensions - 1
        d = decide(invalid; extension, max_extensions, imprecise=true)
        @test d.action == :extend_production && d.reason == :evaluation_invalid
    end
    # The production loop asks about precision only for a valid evaluation, before any chain.
    asked = Ref(0)
    imprecise = _ -> (asked[] += 1; true)
    chain = Ref(0)
    evaluate(result) = gate -> (gate(result) && (chain[] += 1); result)
    _, d = evaluate_and_decide(evaluate(ready), 0, 2; optimise=true, extension_time=10.0,
                               imprecise)
    @test d.reason == :target_precision && asked[] == 1 && chain[] == 0
    _, d = evaluate_and_decide(evaluate(invalid), 0, 2; optimise=true, extension_time=10.0,
                               imprecise)
    @test d.reason == :evaluation_invalid && asked[] == 1
end

@testset "the decision is taken before the replay chain" begin
    # `evaluate(gate)` as a production loop's evaluation: the gate sees the
    # evaluated checkpoint, and the chain (merged into the result) runs only
    # when it returns true.
    function fake_evaluation(result)
        runs = Ref(0)
        evaluate = gate -> begin
            gate(result) || return result
            runs[] += 1
            return merge(result, (; optimisation=:chain))
        end
        return evaluate, runs
    end
    run_checkpoint(evaluate; extension=0, optimise=true) =
        evaluate_and_decide(evaluate, extension, 2; optimise, extension_time=10.0)
    # An extension never computes a chain.
    evaluate, runs = fake_evaluation(synthetic_result(; evaluation_valid=false))
    result, decision = run_checkpoint(evaluate)
    @test decision.action == :extend_production && runs[] == 0
    @test !haskey(result, :optimisation)
    # Neither does validation.
    evaluate, runs = fake_evaluation(synthetic_result())
    @test run_checkpoint(evaluate; optimise=false)[2].action == :finish_validation
    @test runs[] == 0
    # A checkpoint that optimises runs its chain once.
    evaluate, runs = fake_evaluation(synthetic_result())
    result, decision = run_checkpoint(evaluate)
    @test decision.action == :finish_epoch && runs[] == 1
    @test result.optimisation == :chain
    # The gate must be called exactly once per evaluation.
    ready = synthetic_result()
    @test_throws ErrorException run_checkpoint(gate -> ready)
    @test_throws ErrorException run_checkpoint(gate -> (gate(ready); gate(ready); ready))
end

