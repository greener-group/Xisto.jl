using Test

using Xisto
using Xisto: ObjectiveComponent, OptimisationTargets, OptimiserSettings,
    SupportDiagnostics, family_objectives, line_search_step, objective, objective_components,
    optimiser_direction
using LinearAlgebra

@testset "family objective decomposition" begin
    targets = OptimisationTargets(
        [1.0, 2.0, -1.0],
        [1.0 0.0; 0.0 1.0; 1.0 1.0],
        zeros(3),
        [1.0, 2.0, 1.0];
        weights=[1.0, 3.0, 2.0],
        families=[:density, :rdf, :rdf],
        family_weights=[3.0, 1.0, 1.0],
    )
    eval = objective(targets)
    components = family_objectives(targets)
    @test sum(component.loss for component in components) ≈ eval.loss
    @test sum((component.gradient for component in components)) ≈ eval.gradient
end

@testset "named regularization components augment the objective" begin
    targets = OptimisationTargets(
        [2.0], reshape([3.0, 4.0], 1, :), [1.0], [2.0];
        families=[:data])
    params = [0.2, -0.1]
    regularization = values -> [
        ObjectiveComponent(:regularization_a, sum(abs2, values) / 2, copy(values)),
        ObjectiveComponent(:regularization_b, 2sum(abs2, values), 4 .* values),
    ]
    target = objective(targets)
    evaluated = objective(targets, params; regularization)
    components = objective_components(targets, params; regularization)
    @test evaluated.loss ≈ target.loss + 2.5sum(abs2, params)
    @test evaluated.gradient ≈ target.gradient + 5 .* params
    @test getproperty.(components, :name) ==
          [:data, :regularization_a, :regularization_b]
    @test sum(component.loss for component in components) ≈ evaluated.loss

    tuple_regularization = values -> (sum(abs2, values) / 2, copy(values))
    @test last(objective_components(
        targets, params; regularization=tuple_regularization)).name == :regularization
end

@testset "weighted-sum line search rejects loss increases and flags regressions" begin
    targets = OptimisationTargets(
        ones(2), Matrix{Float64}(I, 2, 2), zeros(2), ones(2);
        families=[:density, :rdf])
    fisher = Matrix{Float64}(I, 2, 2)
    settings = OptimiserSettings()
    direction = optimiser_direction(targets, zeros(2), fisher, settings)
    step, _ = line_search_step(
        zeros(2), targets, fisher, direction.delta, settings,
        _ -> (; values=[0.8, 1.1], support=SupportDiagnostics(), candidate=(;));
        max_trials=1,
        components=direction.components,
    )
    @test step.acceptance.accepted
    @test step.aggregation.regressed_components == [:rdf]
    # A predicted increase of the objective triggers backtracking.
    calls = Ref(0)
    trials = Any[]
    backtracked, _ = line_search_step(
        zeros(2), targets, fisher, direction.delta, settings,
        _ -> begin
            calls[] += 1
            values = calls[] == 1 ? [0.8, 1.3] : [0.9, 0.9]
            (; values, support=SupportDiagnostics(), candidate=(; values))
        end;
        max_trials=2,
        components=direction.components,
        trial_callback=(; kwargs...) -> push!(trials, NamedTuple(kwargs)),
    )
    @test calls[] == 2
    @test trials[1].step.acceptance.reason == :loss_increase
    @test backtracked.acceptance.accepted
end
