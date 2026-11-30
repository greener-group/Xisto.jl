using Test
using LinearAlgebra
using Random

using Xisto
using Xisto: AcceptanceDecision, ConditionalFisherConstraint, ConditionalKLMetric,
    ObjectiveEvaluation, OptimisationTargets, OptimiserSettings, SupportDiagnostics,
    acceptance_decision, conditional_kl_diagnostics, estimated_kl, gauss_newton_matrix,
    objective, optimiser_direction, optimiser_fisher_matrix, optimiser_step_from_delta,
    proposal_stop_reason, trust_region_step_with_diagnostics

# Linear targets `values(θ) = v0 + Jθ`: the MSE loss is exactly quadratic, so its
# Gauss-Newton matrix is its Hessian and the Newton step lands on its minimum.
const J_TEST = [3.0 0.5; 0.2 1.0; 1.0 -1.0]
const V0_TEST = [1.0, -2.0, 0.5]
const TOLERANCES_TEST = [0.5, 2.0, 1.0]

linear_targets(theta=zeros(2); tolerances=TOLERANCES_TEST) =
    OptimisationTargets(V0_TEST .+ J_TEST * theta, J_TEST, zeros(3), tolerances)

trust_region_settings(; kl_target=1e6, kwargs...) = OptimiserSettings(;
    fisher_regularization=0.0, eig_floor=1e-12, kl_target, kwargs...)

loss_at(theta; tolerances=TOLERANCES_TEST) =
    objective(linear_targets(theta; tolerances)).loss
gradient_at(theta; tolerances=TOLERANCES_TEST) =
    objective(linear_targets(theta; tolerances)).gradient

function trust_region_step(targets, fisher, settings)
    gradient = objective(targets).gradient
    return trust_region_step_with_diagnostics(targets, gradient, fisher, settings)
end

@testset "Gauss-Newton curvature is the MSE Hessian of linear targets" begin
    G = gauss_newton_matrix(linear_targets())
    h = 1e-4
    e(i) = [i == k ? 1.0 : 0.0 for k in 1:2]
    hessian = [(loss_at(h .* (e(i) .+ e(j))) - loss_at(h .* (e(i) .- e(j))) -
                loss_at(h .* (e(j) .- e(i))) + loss_at(-h .* (e(i) .+ e(j)))) / (4h^2)
               for i in 1:2, j in 1:2]
    @test Matrix(G) ≈ hessian rtol=1e-6
end

@testset "unconstrained trust-region step is the Newton step" begin
    metric = ConditionalKLMetric(Matrix(1.0I, 2, 2))
    delta, diagnostics, mu = trust_region_step(linear_targets(), metric,
                                               trust_region_settings())
    # μ sits at its floor, sqrt(eps) times the largest curvature.
    @test mu <= sqrt(eps()) * opnorm(Matrix(gauss_newton_matrix(
        linear_targets()))) * (1 + 1e-12)
    # It lands on the minimum of the quadratic loss (to the floor's precision).
    @test norm(gradient_at(delta)) < 1e-6 * norm(gradient_at(zeros(2)))
    @test loss_at(delta) < loss_at(zeros(2))
    @test diagnostics.estimated_kl ≈ estimated_kl(delta, metric)
    @test diagnostics.kl_scale ≈ 1
    # The analytic Newton step `-G⁻¹g` of the quadratic loss.
    G = Matrix(gauss_newton_matrix(linear_targets()))
    @test delta ≈ -(G \ gradient_at(zeros(2))) rtol=1e-6
end

@testset "constrained trust-region step meets the KL target" begin
    kl_target = 1e-3
    settings = trust_region_settings(; kl_target)
    F = [2.0 0.3; 0.3 0.5]
    delta, diagnostics, mu = trust_region_step(
        linear_targets(), ConditionalKLMetric(F), settings)
    @test mu > 0
    @test estimated_kl(delta, F) ≈ kl_target rtol=1e-4
    @test estimated_kl(delta, F) <= kl_target
    # It is the Levenberg-Marquardt step with the Fisher as damping metric.
    G = Matrix(gauss_newton_matrix(linear_targets()))
    @test (G + mu * F) * delta ≈ -gradient_at(zeros(2)) rtol=1e-6
    @test diagnostics.raw_estimated_kl > kl_target
    @test diagnostics.kl_scale < 1

    # With several conditional states the worst-state KL is the one bounded.
    F1, F2 = [4.0 0.0; 0.0 0.1], [0.1 0.0; 0.0 4.0]
    average = (F1 .+ F2) ./ 2
    metric = ConditionalKLMetric(
        average,
        [ConditionalFisherConstraint(:water, 1, 0.5, F1),
         ConditionalFisherConstraint(:water, 2, 0.5, F2)],
        average, zeros(2, 2))
    delta, _, _ = trust_region_step(linear_targets(), metric, settings)
    kl = conditional_kl_diagnostics(delta, metric)
    @test kl.maximum ≈ kl_target rtol=1e-4
    @test kl.average < kl.maximum
end

@testset "degenerate curvature: rank-deficient and flat G" begin
    # Fewer targets than parameters: the unconstrained step is the minimum-norm
    # Gauss-Newton step (identity Fisher), not rounding noise in the null space.
    rng = MersenneTwister(7)
    J = randn(rng, 3, 8)
    targets = OptimisationTargets(randn(rng, 3), J, zeros(3), ones(3))
    settings = trust_region_settings()
    metric = ConditionalKLMetric(Matrix(1.0I, 8, 8))
    delta, _, _ = trust_region_step(targets, metric, settings)
    g = objective(targets).gradient
    minimum_norm = -pinv(Matrix(gauss_newton_matrix(targets))) * g
    @test delta ≈ minimum_norm rtol=1e-5

    # Targets insensitive to the parameters give G = 0, while regularization
    # (which adds no curvature) still contributes a gradient: the KL bound alone
    # sizes the step, and the unconstrained step is reported as not finite.
    flat = OptimisationTargets(V0_TEST, zeros(3, 2), zeros(3), TOLERANCES_TEST)
    settings = trust_region_settings(; kl_target=1e-3)
    @test iszero(Matrix(gauss_newton_matrix(flat)))
    delta, diagnostics, mu = trust_region_step_with_diagnostics(
        flat, [0.4, -0.2], ConditionalKLMetric(Matrix(1.0I, 2, 2)), settings)
    @test estimated_kl(delta, Matrix(1.0I, 2, 2)) ≈ 1e-3 rtol=1e-4
    @test mu > 0 && isnan(diagnostics.kl_scale)

    # Near-zero gradient and curvature, as at a parameter pinned at its bound: the μ
    #   bisection starts between about 1e-174 and 1e-159, whose product underflows (the
    #   bisection used to reach μ = 0 there and never end).
    fisher = Matrix(1.0I, 2, 2)
    delta, _, mu = trust_region_step_with_diagnostics(
        [0.0 0.0; 0.0 1e-166], [0.0, -1e-160], fisher, trust_region_settings(; kl_target=0.01))
    @test all(isfinite, delta) && mu > 0
    @test estimated_kl(delta, fisher) ≈ 0.01 rtol=1e-4
end

@testset "trust-region step does not depend on the loss scale" begin
    metric = ConditionalKLMetric([2.0 0.3; 0.3 0.5])
    for kl_target in (1e6, 1e-3)
        settings = trust_region_settings(; kl_target)
        base, _, _ = trust_region_step(linear_targets(), metric, settings)
        # Tripling every tolerance divides the loss and its gradient by 9.
        scaled, _, _ = trust_region_step(
            linear_targets(; tolerances=3 .* TOLERANCES_TEST), metric, settings)
        # Equal up to the bisection's relative precision in μ (1e-6).
        @test scaled ≈ base rtol=1e-5
    end
    # Analytically, `δ = -(G + μF)⁻¹g` is unchanged when G, g and μ are all
    # divided by 9, so the KL-bounded μ scales with the loss.
    settings = trust_region_settings(; kl_target=1e-3)
    F = optimiser_fisher_matrix(metric)
    base, _, mu = trust_region_step(linear_targets(), metric, settings)
    scaled, _, mu_scaled = trust_region_step(
        linear_targets(; tolerances=3 .* TOLERANCES_TEST), metric, settings)
    @test mu_scaled ≈ mu / 9 rtol=1e-5
    G = Matrix(gauss_newton_matrix(linear_targets()))
    @test base ≈ -((G + mu * F) \ gradient_at(zeros(2))) rtol=1e-6
end

@testset "Tikhonov-damped metric: Levenberg-Marquardt with D = F + γ²P⁻¹C⁻¹P⁻¹" begin
    # One poorly determined direction: the Jacobi-normalised Fisher C has
    # eigenvalues 0.001 and 1.999.
    F = [2.0 0.999; 0.999 0.5]
    metric = ConditionalKLMetric(F)
    gamma = 0.1
    # The metric whose inverse applies the damped gains λ/(λ² + γ²).
    P = Diagonal(1 ./ sqrt.(diag(F)))
    C = eigen(Symmetric(P * F * P))
    @test C.values ≈ [0.001, 1.999] rtol=1e-9
    D = inv(P) * C.vectors * Diagonal((C.values .^ 2 .+ gamma^2) ./ C.values) *
        transpose(C.vectors) * inv(P)
    @test isposdef(Symmetric(D - F))

    kl_target = 1e-3
    settings = trust_region_settings(; kl_target, fisher_damping_gamma=gamma)
    delta, _, mu = trust_region_step(linear_targets(), metric, settings)
    G = Matrix(gauss_newton_matrix(linear_targets()))
    @test mu > 0
    # The KL is measured with the undamped Fisher.
    @test estimated_kl(delta, F) ≈ kl_target rtol=1e-4
    @test (G + mu * D) * delta ≈ -gradient_at(zeros(2)) rtol=1e-6

    # Far inside the trust region (μ → ∞) the step turns towards `-D⁻¹g`.
    far, _, _ = trust_region_step(
        linear_targets(), metric, trust_region_settings(; kl_target=1e-12, fisher_damping_gamma=gamma))
    cosine(a, b) = dot(a, b) / (norm(a) * norm(b))
    @test cosine(far, -(D \ gradient_at(zeros(2)))) > 1 - 1e-6

    # Against the undamped metric (D = F), the poorly determined direction is suppressed.
    undamped, _, _ = trust_region_step(linear_targets(), metric, trust_region_settings(; kl_target))
    weak_share(d) = abs(dot(C.vectors[:, 1], inv(P) * d)) / norm(inv(P) * d)
    @test weak_share(delta) < 0.2 * weak_share(undamped)

    # The step still does not depend on the loss scale.
    scaled, _, _ = trust_region_step(
        linear_targets(; tolerances=3 .* TOLERANCES_TEST), metric, settings)
    @test scaled ≈ delta rtol=1e-5
end

@testset "optimiser_direction uses the trust-region step" begin
    metric = ConditionalKLMetric([2.0 0.3; 0.3 0.5])
    settings = trust_region_settings(; kl_target=1e-3, fisher_damping_gamma=0.1)
    direction = optimiser_direction(linear_targets(), zeros(2), metric, settings)
    expected, _, mu = trust_region_step(linear_targets(), metric, settings)
    @test direction.delta ≈ expected
    @test direction.trust_region_mu ≈ mu
end

@testset "a trust-region step rejects uphill proposals" begin
    eval = ObjectiveEvaluation(1.0, [0.1, 0.2], [0.0])
    delta, fisher = [0.01, 0.01], Matrix(1.0I, 2, 2)
    decision(settings, proposed) = acceptance_decision(
        eval, proposed, delta, fisher, SupportDiagnostics(), settings)
    settings = OptimiserSettings()
    @test decision(settings, 1.1) == AcceptanceDecision(false, :loss_increase)
    @test decision(settings, 0.9).accepted
    @test decision(OptimiserSettings(max_loss_increase=0.2), 1.1).accepted
    # A chain whose last trial was rejected for a loss increase stops with :no_descent.
    step = optimiser_step_from_delta(
        zeros(2), linear_targets(), Matrix(1.0I, 2, 2), [1e-3, 0.0];
        settings, proposed_loss=loss_at(zeros(2)) + 1.0)
    @test step.acceptance.reason == :loss_increase
    @test proposal_stop_reason(step) == :no_descent
end
