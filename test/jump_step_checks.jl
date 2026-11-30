using LinearAlgebra
using Test

using Xisto
using Xisto: ConditionalFisherConstraint, ConditionalKLMetric, OptimisationTargets,
    OptimiserSettings, b_over_c, expected_loss_decision, estimated_kl, expected_loss_jump_solve,
    family_effective_weights, fisher_rao_length, guarded_jump_solve, initial_jump_learning,
    judge_jump, kappa_observations, kappa_squared, physical_jump_step, update_shortfall,
    update_kappa, expected_shortfall, shortfall_fraction, noise_loss_bias, curvature_gate,
    curvature_weight, update_curvature, effective_target_weights, loss_value,
    target_residuals

# A metric whose KL is the larger of two states' quadratic forms (the chain's conditional
#   maximum), so that the radius binds through the state that limits the step.
function two_state_metric(F1, F2)
    conditions = [ConditionalFisherConstraint(:leg, 1, 0.5, F1),
                  ConditionalFisherConstraint(:leg, 2, 0.5, F2)]
    average = (F1 .+ F2) ./ 2
    return ConditionalKLMetric(average, conditions, average, zeros(size(average)))
end

linear_targets(values, gradients, references, scales, families) = OptimisationTargets(
    values, gradients, references, scales; families, labels=["t$(i)" for i in eachindex(values)])

@testset "jump solve: the radius bounds the step; inside it the model's minimum" begin
    A = [1.0 0.2 0.0; 0.3 1.0 -0.4; 0.0 0.5 1.0; 0.7 -0.2 0.3]
    targets = linear_targets([0.5, -1.0, 2.0, 0.1], A, zeros(4), [1.0, 2.0, 1.0, 0.5],
                             fill(:a, 4))
    metric = two_state_metric(Matrix(Diagonal([1.0, 2.0, 0.5])),
                              [2.0 0.3 0.0; 0.3 1.0 0.1; 0.0 0.1 3.0])
    scaled = A ./ targets.tolerances
    r = (targets.values .- targets.references) ./ targets.tolerances
    unconstrained = -(scaled' * scaled) \ (scaled' * r)
    steer = trues(4)
    for settings in (OptimiserSettings(), OptimiserSettings(fisher_damping_gamma=0.1))
        # A radius the model's minimum lies inside: the step is that minimum.
        far = fisher_rao_length(unconstrained, metric) * 2
        inside = guarded_jump_solve(targets, steer, zeros(4), 1.0, metric, settings, far,
                                    zeros(3))
        @test inside.delta ≈ unconstrained rtol=1e-6
        # Smaller radii: every state's KL within radius²/2, the step on the boundary.
        for radius in (0.1, 0.5, 1.0)
            bounded = guarded_jump_solve(targets, steer, zeros(4), 1.0, metric, settings,
                                         radius, zeros(3))
            @test all(c -> estimated_kl(bounded.delta, c.fisher) <= radius^2 / 2 * (1 + 1e-9),
                      metric.conditions)
            @test bounded.delta_s ≈ radius rtol=1e-4
            # The step still lowers the model's loss.
            @test sum(abs2, r .+ scaled * bounded.delta) < sum(abs2, r)
        end
    end
end

@testset "jump solve: guarded targets stay within their margin" begin
    # The steered target wants δ₁ = 1; the guarded one moves with δ₁ + 0.2·δ₂, so keeping it
    #   within its noise costs a long step along δ₂.
    targets = linear_targets([0.0, 0.0], [1.0 0.0; 1.0 0.2], [1.0, 0.0], [1.0, 1.0], [:a, :b])
    metric = ConditionalKLMetric(Matrix(1.0I, 2, 2))
    noise = [0.0, 0.1]         # per unit Δs, in the target's units
    steer = [true, false]
    settings = OptimiserSettings()
    for margin in (0.5, 1.0, 2.0)
        solved = guarded_jump_solve(targets, steer, noise, margin, metric, settings, 3.0,
                                    zeros(2))
        change = targets.gradients * solved.delta
        @test solved.converged
        @test abs(change[2]) <= margin * noise[2] * solved.delta_s * 1.011
        @test solved.guard_ratio <= 1.011
        @test change[1] > 0.1                       # the steered target still moves
        @test solved.delta_s <= 3.0 * (1 + 1e-6)
    end
    # Without the guard the guarded target moves with the steered one, far beyond its noise.
    unguarded = guarded_jump_solve(targets, steer, noise, Inf, metric, settings, 3.0, zeros(2))
    @test abs((targets.gradients * unguarded.delta)[2]) > 5 * noise[2] * unguarded.delta_s
end

@testset "jump solve: a guarded target without noise is held fixed" begin
    # Three parameters; the guarded target has no noise, so it may not move at all, and
    #   the steered one moves through the remaining direction.
    targets = linear_targets([0.0, 0.0], [1.0 0.0 0.5; 1.0 1.0 0.0], [1.0, 0.0], [1.0, 1.0],
                             [:a, :b])
    metric = two_state_metric(Matrix(1.0I, 3, 3), Matrix(Diagonal([2.0, 1.0, 1.0])))
    solved = guarded_jump_solve(targets, [true, false], [0.0, 0.0], 1.0, metric,
                                OptimiserSettings(), 3.0, zeros(3))
    change = targets.gradients * solved.delta
    @test solved.fixed == [2] && solved.converged
    @test abs(change[2]) <= 1e-10
    @test change[1] > 0.5
    @test solved.delta_s <= 3.0 * (1 + 1e-6)
    # With every direction fixed nothing moves.
    frozen = guarded_jump_solve(
        linear_targets([0.0, 0.0], [1.0 0.0; 0.0 1.0], [1.0, 0.0], [1.0, 1.0], [:a, :b]),
        [true, false], [0.0, 0.0], 1.0, ConditionalKLMetric(Matrix(1.0I, 2, 2)),
        OptimiserSettings(), 3.0, zeros(2))
    @test abs(frozen.delta[2]) <= 1e-12 && frozen.converged
end

@testset "jump step near a bound: physical displacement and Δs" begin
    # One bounded parameter θ = lower + (upper − lower)·sigmoid(φ), A close to its upper
    #   bound; the latent model would move it far past the bound.
    lower, upper = 0.0, 1.0
    to_physical(phi) = lower .+ (upper - lower) ./ (1 .+ exp.(-phi))
    phi = [2.5]                                   # θ ≈ 0.924
    slope = (upper - lower) * exp(-phi[1]) / (1 + exp(-phi[1]))^2
    physical_fisher = ConditionalKLMetric(fill(400.0, 1, 1))
    latent_fisher = ConditionalKLMetric(fill(400.0 * slope^2, 1, 1))
    gradients = fill(2.0, 1, 1)                   # d value / dθ
    # A step of latent Δs = 3 toward the bound: its physical Δs falls far short, so the step
    #   is halved until both agree within 25%, and the prediction is the physical one.
    delta = [3.0 / sqrt(400.0 * slope^2)]
    step = physical_jump_step(delta, phi, to_physical, gradients, physical_fisher,
                              latent_fisher)
    @test step.accepted && step.scale < 1
    @test abs(step.delta_s / step.latent_delta_s - 1) <= 0.25
    @test step.displacement ≈ to_physical(phi .+ step.delta) .- to_physical(phi)
    @test step.value_change ≈ gradients * step.displacement
    # The latent model's prediction of the same step is larger than the physical one.
    @test only(step.value_change) < only(gradients * (slope .* step.delta))
    @test only(to_physical(phi .+ step.delta)) < upper
    # Far from the bound a short step agrees as it is.
    centre = physical_jump_step([0.01], [0.0], to_physical, gradients, physical_fisher,
                                ConditionalKLMetric(fill(400.0 * 0.25^2, 1, 1)))
    @test centre.accepted && centre.scale == 1
    # Deep in the saturated region no halving brings them together: C is taken.
    saturated = physical_jump_step([40.0], [8.0], to_physical, gradients, physical_fisher,
                                   ConditionalKLMetric(fill(400.0 * (exp(-8) / (1 + exp(-8))^2)^2,
                                                            1, 1)))
    @test !saturated.accepted
end

@testset "jump judgement: radius update and rejection" begin
    settings = JumpStep(rule=:threshold, initial_radius=3.0, min_radius=1.2, max_radius=6.0)
    # L_A = 20 ± 0.5, predicted change -4 (L_pred = 16).
    pending = (; loss_start=20.0, loss_start_se=0.5, predicted_change=-4.0)
    judged(loss, radius=3.0) = judge_jump(settings, radius, pending,
                                          (; loss, standard_error=0.5))
    good = judged(16.0)                         # ρ = 1: R doubles
    @test good.rho ≈ 1 && good.radius == 6.0 && !good.rejected
    @test judged(16.0, 4.0).radius == 6.0       # never above max_radius
    middle = judged(18.0)                       # ρ = 0.5: R kept
    @test middle.rho ≈ 0.5 && middle.radius == 3.0 && !middle.rejected
    poor = judged(19.5)                         # ρ = 0.125: R halves
    @test poor.radius == 1.5 && !poor.rejected
    # A rise within 2 SE of the difference (2·√(0.5² + 0.5²) ≈ 1.41) halves R but keeps B;
    #   beyond it B is rejected.
    within = judged(21.3)
    @test within.rho < 0 && within.radius == 1.5 && !within.rejected
    beyond = judged(21.5)
    @test beyond.rejected && beyond.radius == 1.5
    # An invalid evaluation at B (no finite loss) rejects it.
    invalid = judged(Inf)
    @test invalid.rejected && invalid.radius == 1.5 && isnan(invalid.rho)
    # Halving stops at min_radius, and R grows again from there.
    @test judged(19.5, 2.0).radius == 1.2
    @test judged(19.5, 1.2).radius == 1.2
    @test judged(16.0, 1.2).radius == 2.4
end

@testset "expected-loss solve: a noisy family barely moves, a precise one steers" begin
    # Family :precise reads parameter 1, :noisy parameter 2; both are one scale from their
    #   reference. The noisy gradient's variance is 25 times its square.
    targets = linear_targets([0.0, 0.0], [1.0 0.0; 0.0 1.0], [1.0, 1.0], [1.0, 1.0],
                             [:precise, :noisy])
    metric = ConditionalKLMetric(Matrix(1.0I, 2, 2))
    covariances = [Matrix(Diagonal([1e-4, 0.0])), Matrix(Diagonal([0.0, 25.0]))]
    noiseless = expected_loss_jump_solve(targets, covariances, [0.0, 0.0], metric,
                                         OptimiserSettings(), 10.0, zeros(2))
    solved = expected_loss_jump_solve(targets, covariances, [1.0, 1.0], metric,
                                      OptimiserSettings(), 10.0, zeros(2))
    @test noiseless.delta ≈ [1.0, 1.0] rtol=1e-6
    # The precise family keeps its full step, the noisy one about 1/(1 + 25) of it.
    @test solved.delta[1] ≈ 1.0 rtol=1e-3
    @test solved.delta[2] ≈ 1 / 26 rtol=1e-3
    weights = family_effective_weights(targets, covariances, [1.0, 1.0], solved.delta)
    @test weights[:precise] > 0.99
    @test weights[:noisy] ≈ 1 / 26 rtol=1e-3
    # A larger κ moves the noisy family less still; the radius still bounds the step.
    @test expected_loss_jump_solve(targets, covariances, [1.0, 4.0], metric,
                                   OptimiserSettings(), 10.0, zeros(2)).delta[2] < solved.delta[2]
    @test expected_loss_jump_solve(targets, covariances, [1.0, 1.0], metric,
                                   OptimiserSettings(), 0.5, zeros(2)).delta_s ≈ 0.5 rtol=1e-4
end

@testset "κ: fixed from the settings, or learnt towards the observed z variance" begin
    fixed = JumpStep(rule=:expected_loss, learn_kappa=false, kappa=Dict(:self_solvation => 1.9))
    learning = initial_jump_learning(fixed)
    @test kappa_squared(learning, fixed, :self_solvation) ≈ 1.9^2
    @test kappa_squared(learning, fixed, :density) == 1.0
    settings = JumpStep(rule=:expected_loss, learn_kappa=true, kappa_prior_strength=3.0,
                        kappa=Dict(:a => 1.5, :b => 1.5, :c => 1.5))
    # Residuals of 3 model SEs (no measurement noise) for :a, of 0.5 for :b; :c has no SE.
    families = [:a, :a, :b, :c]
    observed = kappa_observations(families, [3.0, -6.0, 0.5, 1.0], zeros(4),
                                  [1.0, 2.0, 1.0, 0.0])
    @test observed == Dict(:a => 9.0, :b => 0.25)
    # Measurement noise is subtracted (floored at 0).
    @test kappa_observations([:a], [1.0], [2.0], [1.0]) == Dict(:a => 0.0)
    for _ in 1:20
        learning = update_kappa(learning, settings, observed)
    end
    # The posterior moves to the observed variance; an unobserved family keeps its start.
    @test learning.kappa[:a].scale ≈ (3 * 2.25 + 20 * 9.0) / 23
    @test kappa_squared(learning, settings, :a) ≈ (3 * 2.25 + 20 * 9.0) / 23
    @test kappa_squared(learning, settings, :b) ≈ (3 * 2.25 + 20 * 0.25) / 23
    @test kappa_squared(learning, settings, :c) == 2.25
    # Without learn_kappa the learnt values are not used.
    @test kappa_squared(learning, JumpStep(rule=:expected_loss, learn_kappa=false,
                                           kappa=Dict(:b => 1.5)), :b) == 2.25
    # A half-weight observation moves κ² half as far in counts.
    half = update_kappa(initial_jump_learning(settings), settings, Dict(:b => 0.25); weight=0.5)
    @test half.kappa[:b].scale ≈ (3 * 2.25 + 0.5 * 0.25) / 3.5
    @test half.kappa[:b].count == 3.5
    once = update_kappa(initial_jump_learning(settings), settings, observed)
    @test 0.25 < kappa_squared(learning, settings, :b) < kappa_squared(once, settings, :b) < 2.25
    # Learnt values stay within the guards, on both sides.
    extreme = initial_jump_learning(settings)
    for _ in 1:500
        extreme = update_kappa(extreme, settings, Dict(:a => 1e4, :b => 0.0))
    end
    low, high = Xisto.JUMP_KAPPA_RANGE
    @test kappa_squared(extreme, settings, :a) == high^2
    @test kappa_squared(extreme, settings, :b) == low^2
end

@testset "the predicted loss without the gradients' noise" begin
    # Two families of equal weight; the second target's tolerance is 2.
    targets = linear_targets([1.0, 3.0, 0.5], zeros(3, 1), [0.0, 0.0, 0.0], [1.0, 2.0, 1.0],
                             [:a, :a, :b])
    loss(values) = loss_value(targets.loss,
        target_residuals(linear_targets(values, zeros(3, 1), targets.references,
                                        targets.tolerances, targets.families)),
        effective_target_weights(targets))
    values, sd = [1.5, 2.0, -0.5], [0.3, 0.8, 0.0]
    bias = noise_loss_bias(targets, values, sd .^ 2)
    # The mean loss over errors of ±1 SD in each target exceeds the loss of the values by
    #   the bias (exact for the squared loss); a target without noise has none.
    signs = [(a, b) for a in (-1, 1), b in (-1, 1)]
    noisy = sum(loss(values .+ [a * sd[1], b * sd[2], 0.0]) for (a, b) in signs) / 4
    @test noisy - loss(values) ≈ sum(bias)
    @test bias[3] == 0 && all(bias[1:2] .> 0)
    # Larger noise, larger bias; by target, so a family's bias is its members'.
    @test sum(noise_loss_bias(targets, values, 4 .* sd .^ 2)) ≈ 4 * sum(bias)
end

@testset "the shortfall fraction follows the jumps' delivery" begin
    settings = JumpStep(rule=:expected_loss, shortfall_linear=0.1, shortfall_linear_sd=0.2,
                        shortfall_distance=0.05, shortfall_distance_sd=0.05)
    learning = initial_jump_learning(settings)
    # The prior's fraction at Δs = 3: the mean 0.1 + 0.05·3 plus one SD,
    #   √(0.2² + (0.05·3)²) = 0.25; the shortfall is that fraction of the predicted gain.
    @test shortfall_fraction(learning, 3.0) ≈ 0.5
    @test expected_shortfall(learning, 4.0, 3.0) ≈ 2.0
    @test expected_shortfall(learning, 8.0, 3.0) ≈ 2 * expected_shortfall(learning, 4.0, 3.0)
    @test expected_shortfall(learning, -1.0, 3.0) == 0
    @test shortfall_fraction(learning, 6.0) > shortfall_fraction(learning, 3.0)
    S(l) = expected_shortfall(l, 4.0, 3.0)
    # Predicted gains of a model with diminishing returns, against Δs; C a short way out.
    #   No radius is the largest: the fraction reaches 1 and ends the search.
    candidates = [(; delta_s=R, gain=4 * (1 - exp(-R / 2))) for R in 1.2:0.2:40.0]
    chain = (; delta_s=0.5, gain=0.5)
    choice(l) = expected_loss_decision(candidates, chain, l).chosen.delta_s
    @test choice(learning) < 20
    # Under-delivering jumps (realised 1 of a predicted 4 at Δs = 3) raise the shortfall
    #   and shorten R; over-delivering ones (5 of 4) lower it and lengthen R.
    under = update_shortfall(learning, 3.0, 4.0, 1.0, 0.5)
    over = update_shortfall(learning, 3.0, 4.0, 5.0, 0.5)
    @test S(under) > S(learning) > S(over)
    @test choice(under) < choice(learning) < choice(over)
    @test all(diag(under.shortfall.covariance) .< diag(learning.shortfall.covariance))
    # Jumps at several Δs that realise 1 − 0.04·Δs of their predicted gain teach β = 0 and
    #   γ = 0.04, whatever the size of the gain.
    linear = learning
    for _ in 1:30, (ds, gain) in ((1.5, 1.5), (3.0, 26.0), (4.5, 3.2))
        linear = update_shortfall(linear, ds, gain, (1 - 0.04ds) * gain, 0.1gain)
    end
    @test linear.shortfall.mean[1] ≈ 0.0 atol=0.02
    @test linear.shortfall.mean[2] ≈ 0.04 atol=0.01
    # The fraction is trusted where jumps were judged: after jumps at Δs = 3 its SD is
    #   smaller there than far beyond.
    spread(l, ds) = sqrt(dot([1.0, ds], l.shortfall.covariance * [1.0, ds]))
    judged = update_shortfall(update_shortfall(learning, 3.0, 4.0, 3.8, 0.2), 3.0, 4.0, 4.1, 0.2)
    @test spread(judged, 3.0) < 0.2 * spread(learning, 3.0)
    @test spread(judged, 12.0) > 3 * spread(judged, 3.0)
    # A jump without a predicted gain has no fraction: nothing is learnt.
    @test update_shortfall(learning, 3.0, 0.0, -1.5, 0.5) == learning
    @test update_shortfall(learning, 3.0, -2.0, -3.5, 0.5) == learning
    # A noisier realised gain moves the shortfall less; without a usable SE nothing changes.
    @test abs(S(update_shortfall(learning, 3.0, 4.0, 1.0, 5.0)) - S(learning)) <
          abs(S(under) - S(learning))
    @test update_shortfall(learning, 3.0, 4.0, 1.0, Inf) == learning
end

@testset "the expected-loss decision: B against C on the expected realised gain" begin
    # A learnt state without uncertainty: the fraction is 0.2 + 0.1·Δs.
    learning = merge(initial_jump_learning(JumpStep(rule=:expected_loss)),
                     (; shortfall=(; mean=[0.2, 0.1], covariance=zeros(2, 2))))
    # An analytic toy: predicted gain 2·Δs. The expected realised gain
    #   2·Δs·(1 − 0.2 − 0.1·Δs) is largest at Δs = 4.
    candidates = [(; delta_s=R, gain=2R) for R in 1.2:0.1:9.0]
    decided = expected_loss_decision(candidates, (; delta_s=0.5, gain=1.0), learning)
    @test decided.decision == :jump
    @test decided.chosen.delta_s ≈ 4.0
    @test decided.score ≈ 2 * 4.0 * (1 - 0.2 - 0.1 * 4.0)
    # A B whose expected realised gain is positive but below C's takes C.
    behind = expected_loss_decision([(; delta_s=3.0, gain=3.0)], (; delta_s=1.0, gain=2.5),
                                    learning)
    @test 0 < behind.score < behind.chain_score
    @test (behind.decision, behind.reason) == (:take_chain_end, :no_expected_gain_over_chain)
    # B ahead of C on the expected realised gain jumps, whatever its distance.
    ahead = expected_loss_decision([(; delta_s=3.0, gain=6.0)], (; delta_s=1.0, gain=2.5),
                                   learning)
    @test ahead.decision == :jump && ahead.score > ahead.chain_score
    # The mean model's B (−1.9) is behind C (−3.0), which would have blocked it; with the
    #   expected-loss rule that comparison is reported only and B, ahead on the expected
    #   realised gain, jumps. The threshold rule keeps it decisive.
    @test b_over_c(:expected_loss, ahead, -1.9, -3.0) == (; jump=true, reason=:predicted_gain)
    @test b_over_c(:expected_loss, behind, -5.0, -3.0).jump == false
    @test b_over_c(:threshold, nothing, -1.9, -3.0) ==
          (; jump=false, reason=:no_predicted_gain_over_chain)
    @test b_over_c(:threshold, nothing, -5.0, -3.0).jump
end

@testset "curvature: gated by significance, weighted by what the judged jumps showed" begin
    # A residual within t standard errors gives nothing; a significant one is shrunk
    #   towards zero by (t/z)², whatever its sign.
    @test curvature_gate(2.0, 2.26) == 0
    @test curvature_gate(NaN, 2.26) == 0
    @test curvature_gate(10.0, 2.26) ≈ 1 - 0.226^2
    @test curvature_gate(-10.0, 2.26) == curvature_gate(10.0, 2.26)
    learning = initial_jump_learning(JumpStep(rule=:expected_loss))
    families = [:curved, :curved, :noise, :noise]
    @test curvature_weight(learning, :curved) == 0
    # In :curved the corrections predict the linear model's errors (to within 10%); in
    #   :noise they do not (the errors change sign against them from jump to jump).
    jumps = [([1.0, -2.0, 0.5, -0.5], [1.1, -1.9, 2.0, 2.0]),
             ([0.5, 3.0, -0.4, 0.6], [0.45, 3.2, 1.5, -1.5]),
             ([-2.0, 1.0, 0.3, 0.2], [-2.1, 0.9, -2.5, 2.5])]
    states = accumulate(jumps; init=learning) do l, (errors, corrections)
        update_curvature(l, families, errors, corrections, fill(0.04, 4))
    end
    # One judged jump is no evidence yet; from two on the weight is close to 1 for the
    #   family whose corrections were right and 0 for the other.
    @test curvature_weight(states[1], :curved) == 0
    @test 0.85 < curvature_weight(states[2], :curved) <= 1
    @test 0.85 < curvature_weight(states[3], :curved) <= 1
    @test curvature_weight(states[3], :noise) == 0
    # Corrections twice too large are used at about half weight; a family whose
    #   corrections never passed their gate (all 0) keeps weight 0.
    doubled = foldl((l, (e, c)) -> update_curvature(l, families, e, 2 .* c, fill(0.04, 4)),
                    jumps; init=learning)
    @test 0.4 < curvature_weight(doubled, :curved) < 0.55
    silent = foldl((l, (e, c)) -> update_curvature(l, families, e, zero(c), fill(0.04, 4)),
                   jumps; init=learning)
    @test curvature_weight(silent, :curved) == 0
    # Targets without a usable measurement are left out.
    @test update_curvature(learning, [:a], [NaN], [1.0], [0.04]) == learning
    @test update_curvature(learning, [:a], [1.0], [1.0], [0.0]) == learning
end

@testset "expected-loss judgement: ρ recorded; the shortfall, κ and λ learnt" begin
    pending = (; loss_start=20.0, loss_start_se=0.5, predicted_change=-4.0, delta_s=3.0,
               targets=(; value_start=[1.0, 2.0], se_start=[0.1, 0.1],
                        predicted_change=[1.0, 1.0], predicted_se=[0.1, 1.0],
                        curvature_change=[2.0, 0.0], curvature_applied=[0.0, 0.0]))
    diagnostic = (; loss=19.0, standard_error=0.5, values=[3.0, 4.0], standard_errors=[0.1, 0.1])
    # B delivered 1 of 4, and its targets moved by 2 (residual 1: 10 and 1 model SEs).
    settings = JumpStep(rule=:expected_loss, kappa=Dict(:noisy => 1.5, :precise => 1.5))
    learning = initial_jump_learning(settings)
    judged = judge_jump(settings, 3.0, pending, diagnostic; learning,
                        families=[:noisy, :precise])
    @test judged.rho ≈ 0.25 && judged.radius == 3.0 && !judged.rejected
    @test expected_shortfall(judged.learning, 4.0, 3.0) > expected_shortfall(learning, 4.0, 3.0)
    @test judged.learning.kappa[:noisy].scale > 2.25 > judged.learning.kappa[:precise].scale
    # The linear model's error (1) against the correction (2): one jump is recorded, and a
    #   second like it gives the family the weight the two support.
    @test judged.learning.curvature[:noisy].count == 1
    @test curvature_weight(judged.learning, :noisy) == 0
    again = judge_jump(settings, 3.0, pending, diagnostic; learning=judged.learning,
                       families=[:noisy, :precise])
    @test curvature_weight(again.learning, :noisy) ≈ 0.5
    @test curvature_weight(again.learning, :precise) == 0
    # A correction that was applied is not counted as the linear model's: with the applied
    #   part 0.5 the linear change was 0.5 and its error 1.5.
    applied = merge(pending, (; targets=merge(pending.targets, (; curvature_applied=[0.5, 0.0]))))
    twice = foldl((l, _) -> judge_jump(settings, 3.0, applied, diagnostic; learning=l,
                                       families=[:noisy, :precise]).learning, 1:2; init=learning)
    @test curvature_weight(twice, :noisy) ≈ 0.75
    # With κ fixed, κ is not learnt; a pending jump of an earlier checkpoint (no curvature
    #   columns) is judged without them.
    fixed = JumpStep(rule=:expected_loss, learn_kappa=false)
    old = merge(pending, (; targets=(; value_start=[1.0, 2.0], se_start=[0.1, 0.1],
                                     predicted_change=[1.0, 1.0], predicted_se=[0.1, 1.0])))
    earlier = judge_jump(fixed, 3.0, old, diagnostic; learning=initial_jump_learning(fixed),
                         families=[:noisy, :precise])
    @test isempty(earlier.learning.kappa) && isempty(earlier.learning.curvature)
    # An invalid evaluation teaches nothing and rejects.
    invalid = judge_jump(settings, 3.0, pending,
                         (; loss=Inf, standard_error=Inf, values=[NaN, NaN],
                            standard_errors=[Inf, Inf]); learning, families=[:a, :b])
    @test invalid.rejected && invalid.learning == learning
end

@testset "the jump starts from the chain's end C" begin
    # The steered target reads parameter 1 (2 scales short); the guarded one reads
    #   parameter 2 (1 scale short). The chain reached C = (0.5, 1): half way for the
    #   steered target and all the way for the guarded one. (Identity latent map: the
    #   coordinates linearised at C are the same.)
    A = [1.0 0.0; 0.0 1.0]
    targets = linear_targets([0.0, 0.0], A, [2.0, 1.0], [1.0, 1.0], [:steered, :guarded])
    metric = ConditionalKLMetric(Matrix(1.0I, 2, 2))
    noise, steer, settings, C = [0.0, 0.05], [true, false], OptimiserSettings(), [0.5, 1.0]
    # The model linearised at A, evaluated at C, and the bound on the displacement from A.
    targets_c = linear_targets(A * C, A, [2.0, 1.0], [1.0, 1.0], [:steered, :guarded])
    within(R) = Δ -> estimated_kl(C .+ Δ, metric)
    model_loss(delta) = sum(abs2, (targets.values .+ A * delta) .- targets.references) / 2
    from_c = guarded_jump_solve(targets_c, steer, noise, 1.0, metric, settings, 3.0, C;
                                constraint=within(3.0))
    from_a = guarded_jump_solve(targets, steer, noise, 1.0, metric, settings, 3.0, zeros(2))
    B = C .+ from_c.delta
    # From C the guarded family keeps C's change (moving within its margin beyond it) while
    #   the steered one is extended; B beats C. From A the guard throws C's guarded gain away.
    @test abs(B[2] - 1.0) <= 0.05 * from_c.delta_s * 1.011
    @test B[1] > C[1] + 0.5
    @test model_loss(B) < model_loss(C)
    @test abs(from_a.delta[2]) < 0.2 && model_loss(from_a.delta) > model_loss(B)
    # Δs is measured from A: the bound holds on the whole displacement.
    tight = guarded_jump_solve(targets_c, steer, noise, 1.0, metric, settings, 1.3, C;
                               constraint=within(1.3))
    @test fisher_rao_length(C .+ tight.delta, metric) <= 1.3 * (1 + 1e-6)
    @test fisher_rao_length(C .+ tight.delta, metric) ≈ 1.3 rtol=1e-3
    # The expected-loss solve from C: its noise term is on the whole displacement (gradient
    #   2wκ²·S·C at C), so where the radius does not bind it reaches the same minimum as
    #   from A; where it binds, B stays within R of A and has a lower expected loss than C.
    covariances = [Matrix(Diagonal([0.01, 0.0])), Matrix(Diagonal([0.0, 4.0]))]
    expected_loss(delta) = model_loss(delta) +
        sum(dot(delta, covariances[i] * delta) for i in 1:2) / 2
    gradients = [S * C for S in covariances]
    a = expected_loss_jump_solve(targets, covariances, [1.0, 1.0], metric, settings, 10.0,
                                 zeros(2))
    c = expected_loss_jump_solve(targets_c, covariances, [1.0, 1.0], metric, settings, 10.0, C;
                                 constraint=within(10.0), noise_gradients=gradients)
    @test C .+ c.delta ≈ a.delta rtol=1e-6
    bound = expected_loss_jump_solve(targets_c, covariances, [1.0, 1.0], metric, settings, 1.3,
                                     C; constraint=within(1.3), noise_gradients=gradients)
    @test fisher_rao_length(C .+ bound.delta, metric) <= 1.3 * (1 + 1e-6)
    @test expected_loss(C .+ bound.delta) < expected_loss(C)
    # Halving shortens only the part beyond C.
    halved = physical_jump_step([3.0, 1.0], zeros(2), phi -> phi .^ 3 ./ 3 .+ phi,
                                Matrix(1.0I, 2, 2), metric, metric; base=C)
    @test halved.scale < 1
    @test halved.delta ≈ C .+ halved.scale .* ([3.0, 1.0] .- C)
end
