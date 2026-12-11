using Test
using LinearAlgebra

using Xisto
using Xisto: AbstractTarget
using Xisto: OptimisationTargets, OptimiserSettings, TargetSet, effective_target_weights,
    fisher_factorization, monitoring_family_losses, optimiser_direction, target_subset

# Entries with reference 0 and scale 1, one per label, with the given families and weights.
struct FamilyTarget <: AbstractTarget
    labels::Vector{String}
    families::Vector{Symbol}
    weights::Vector{Float64}
end
Xisto.target_entries(t::FamilyTarget) = [
    (; label, family, reference=0.0, scale=1.0, weight)
    for (label, family, weight) in zip(t.labels, t.families, t.weights)]

@testset "damped Fisher operator" begin
    fisher = [2.0 0.4; 0.4 1.0]
    settings = OptimiserSettings(
        fisher_regularization=0.0,
        jacobi_epsilon=1e-12,
        eig_floor=1e-3,
        kl_target=1e6,
        fisher_damping_gamma=0.1,
    )
    factor = fisher_factorization(fisher, settings)
    scale = inv.(sqrt.(diag(fisher)))
    P = Diagonal(scale)
    eig = eigen(Symmetric(P * fisher * P))
    gains = eig.values ./ (eig.values .^ 2 .+ 0.1^2)
    # The damped inverse metric `W Wᵀ` applies the gains in the Jacobi-normalised basis.
    @test factor.W * factor.W' ≈ P * eig.vectors * Diagonal(gains) * eig.vectors' * P
    @test factor.gains ≈ gains
    @test all(factor.keep)
end

@testset "target subsets renormalise family weights" begin
    weighted = OptimiserSettings(fisher_regularization=0.0, kl_target=1e6)
    fisher = Matrix{Float64}(I, 3, 3)
    three(density) = OptimisationTargets(
        ones(4), [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 3.0 0.0; density'],
        zeros(4), ones(4); weights=[1.0, 1.0, 2.0, 1.0],
        families=[:rdf, :dielectric, :dielectric, :density],
        family_weights=[1.0, 2.0, 2.0, 1.0])
    kept = [1, 2, 3]
    # Family weights renormalise over included families; within-family
    # weights are unchanged; density's noisy gradient cannot move the step.
    subset = target_subset(three(1e-4 .* [-1.0, -1.0, 0.01]), kept)
    @test effective_target_weights(subset) ≈ [1 / 3, 2 / 3 * 1 / 3, 2 / 3 * 2 / 3]
    a = optimiser_direction(target_subset(three([0.5, -0.2, 0.1]), kept),
                            zeros(3), fisher, weighted)
    b = optimiser_direction(target_subset(three([-0.5, 0.2, -0.1]), kept),
                            zeros(3), fisher, weighted)
    @test a.delta ≈ b.delta
    @test !any(c -> c.name == :density, a.components)

    # Monitoring reports every family of a target set.
    target_set = TargetSet(
        [FamilyTarget(["rdf", "eps_a", "eps_b", "rho"],
                      [:rdf, :dielectric, :dielectric, :density], [1.0, 1.0, 2.0, 1.0])];
        ensembles=(;),
        family_weights=Dict(:rdf => 1.0, :dielectric => 2.0, :density => 1.0))
    monitored = monitoring_family_losses(target_set, [1.0, 1.0, 1.0, 2.0])
    @test Set(keys(monitored)) == Set([:rdf, :dielectric, :density])
    @test monitored[:density] ≈ 1 / 4 * 4
    @test isnothing(monitoring_family_losses(target_set, [1.0, NaN, 1.0, 1.0]))
end
