export JumpStep

"""
    JumpStep(; rule=:expected_loss, initial_radius=3.0, min_radius=1.2, max_radius=6.0,
             snr_threshold=2.0, guard_margin=1.0, kappa=Dict(), learn_kappa=true,
             kappa_prior_strength=1.0, shortfall_linear=0.0, shortfall_linear_sd=0.2,
             shortfall_distance=0.05, shortfall_distance_sd=0.05)

The predict-and-jump outer step of [`ReplayTrustRegion`](@ref) (its `jump`; every
refinement takes it). `rule = :expected_loss` is the default. The replay chain of an epoch
ends at C, close to the sampled point A because reweighting loses its support (ESS) at a
Fisher–Rao distance `Δs = √(2 KL)` of about 1–1.5 (KL the chain's conditional maximum over
states). A first-order model of every fitted target at A (its value and gradient on the chain's
training frames) stays accurate further for low-noise targets, so after the chain the
step proposes a point B with `Δs(A, B) ≤ R` in the Fisher metric at A, and the next epoch
samples at B instead of C. B starts from C, `B = C + Δ` with the model linearised at A, so
that the chain's verified progress is kept; R is still measured from A. `rule` chooses how
B and R are set.

`rule = :threshold` (`snr_threshold`, `guard_margin`, `initial_radius`):

- Steering: along the Levenberg–Marquardt step of all fitted targets to radius R, each
  family's signal-to-noise ratio is the median of `|model change|/scale` over the median
  of `SE/scale`, both per unit Δs, with SE the delete-block standard error of the
  reweighted change at Δs = 0.3 along that step (training frames). Families at or above
  `snr_threshold` steer B with their unshrunk gradients; the others are guarded.
- Guard: Δ minimises the steered targets' loss (with the regularization) subject to
  `Δs(A, B) ≤ R`, while every guarded target's change beyond C stays within
  `guard_margin` times its noise, `k·SE_i(Δs(Δ))` with `SE_i` taken as proportional to Δs
  (the noise per unit Δs is about the same along any direction): an exterior penalty
  `W·Σ w_i·max(0, |J_i Δ| − k·SE_i)²`, `W` raised tenfold until the margin holds. A guarded
  target without noise is held fixed exactly. If the guard does not hold, the epoch takes C.
- Radius: R starts at `initial_radius`; the next epoch's judgement doubles it when
  ρ > 0.75 (at most `max_radius`) and halves it when ρ < 0.25 (at least `min_radius`).

`rule = :expected_loss` (self-calibrating: nothing below is set by
the user, and what is learnt is learnt from the run's own epochs):

- B minimises the expected loss `Σ_i w_i [(r_i + J_i δ)² + κ_f(i)² δᵀ Σ_i δ]` (with the
  regularization; δ the displacement from A) subject to `Δs ≤ R`, over every fitted target:
  `Σ_i` is the delete-block covariance of target i's gradient on the training frames
  (`target_gradient_covariances`, shrunk towards its diagonal), so a family whose gradient
  is noisy is moved less. There is no steering set and no guard.
- κ_f scales a family's gradient noise. It starts at `kappa[f]` (1 for a family `kappa`
  does not name) and, with `learn_kappa` (the default), is learnt per family by a conjugate
  update of its variance (`update_kappa`; the start as the prior with
  `kappa_prior_strength` pseudo-observations), from each epoch's held-out frames (the
  chain's reweighted change at C against the model's; at half weight because best prefix
  chose C on them; available before the first jump) and from each judged jump (actual
  against predicted changes at B); the result is kept within `JUMP_KAPPA_RANGE`.
- Predicted loss: a target's predicted change `J_i δ` carries the gradient's noise, so the
  loss of the predicted values overestimates the expected loss by the noise's variance,
  `½ Σ_i C_ii κ_f(i)² δᵀΣ_iδ / scale_i²` (`C` the loss's curvature, `2 w_i` for `MSELoss`).
  The predicted gains of B and C and `predicted_change` have it removed
  (`noise_loss_bias`); the solve keeps the noise term as its penalty.
- Curvature: the model check at C measures, for every target, the change the chain's
  reweighting gives on the held-out frames minus the model's, with its SE. Scaled by
  `(Δs(A, B)/Δs(A, C))²` it estimates the second-order term the linear model misses at B.
  It is added to a target's predicted change with two factors: a gate
  `max(0, 1 − (t*/z_i)²)`, `z_i` the residual over its SE and `t*` the two-sided 95%
  Student-t quantile of the delete-block degrees of freedom (a residual that is not
  significant gives no correction), and the family's weight λ_f ∈ [0, 1], learnt from the
  judged jumps as the regression of the linear model's realised errors on the gated
  corrections, less one standard error (`update_curvature`, `curvature_weight`; 0 until two
  jumps were judged). A family whose corrections did not predict the model's errors keeps
  λ_f = 0.
- R: there is no largest radius. B is solved at radii `min_radius·q^k`
  (`JUMP_RADIUS_RATIO`) beyond C, until the solve stops using the radius (the expected
  loss's own minimum is inside it) or the score has fallen at two radii in a row. B and C (Δ = 0) are scored by their expected realised gain `G·(1 − s)`, `G`
  the predicted gain on A's fresh values and `s = β + γ·Δs + SD(β + γ·Δs)` (at least 0)
  the shortfall fraction: to leading order the gain a linear model misses is its
  curvature's, proportional to the gain and to Δs, and the SD term keeps B within the
  distances at which jumps have been judged. (β, γ) get a conjugate bivariate normal update
  from each judged jump (`update_shortfall`; priors `shortfall_linear ±
  shortfall_linear_sd` and `shortfall_distance ± shortfall_distance_sd`, the latter per
  unit Δs). The best B is taken only if it scores above C (`expected_loss_decision`). ρ is
  recorded only. `max_radius` is the threshold rule's.

For both rules:

- Physical coordinates: the step is solved in the chain's latent coordinates, with the
  chain's damping metric (Fisher damping and eigenvalue floor), but its predictions use the
  physical displacement θ(B) − θ(A) (physical gradients and Fisher at A), which a bound's
  sigmoid shortens; while the physical and latent Δs differ by more than 25% the step
  beyond C is halved (at most 4 times, else C).
- Checks (B is taken only if all pass, else C): the model's change of every fitted target
  at C against the chain's reweighted change at C on its held-out frames, median `|z|`
  at most 2, with each leg's delete-block SE (a leg whose held-out frames cannot be cut
  into blocks takes its training frames', scaled; every steering or, with
  `:expected_loss`, every fitted family must keep a checkable target); B better than C:
  with `:threshold` the mean model's loss change at B below its change at C (both from A),
  with `:expected_loss` B's expected realised gain above C's (above); and a loss decrease
  predicted on A's fresh target values. A chain end beyond the radius (Δs(A, C) ≥ R)
  leaves no room: C.
- Judgement: the next epoch's fresh loss at B judges the jump over every fitted family,
  `ρ = (L_A − L_B)/(L_A − L_pred(B))`, with `L_pred(B)` the loss of A's fresh target values
  moved by the model's change. If `L_B > L_A + 2·SE(L_A − L_B)` (or B's evaluation is
  invalid) the jump is rejected: that epoch's chain is not run and the next epoch samples
  at C, which costs one epoch (`epoch_events.csv` `jump_rejected`, `jump_steps.csv`).

No jump follows an epoch that resampled after a chain without a step or a chain that kept
no step itself, and none is taken in the last training epoch (`n_epochs`). If training ends
on a jump's B all the same (the convergence rule, or a resume that stops training), the run's
final parameters and its validation epochs are C (`epoch_events.csv` `jump_unjudged`). The
radius, a pending jump (C and the losses it is judged by) and the learnt state (β, γ, κ_f
and λ_f) are in the checkpoints, so resumed and process-isolated runs keep them.
"""
struct JumpStep
    rule::Symbol
    initial_radius::Float64
    min_radius::Float64
    max_radius::Float64
    snr_threshold::Float64
    guard_margin::Float64
    kappa::Dict{Symbol,Float64}
    learn_kappa::Bool
    kappa_prior_strength::Float64
    shortfall_linear::Float64
    shortfall_linear_sd::Float64
    shortfall_distance::Float64
    shortfall_distance_sd::Float64
end

# The range of κ_f: guards only (a κ of 0 would let a family's noise steer; fits have
#   measured 0.6 to 2.3).
const JUMP_KAPPA_RANGE = (0.2, 5.0)

function JumpStep(; rule::Symbol=:expected_loss, initial_radius=3.0, min_radius=1.2,
                  max_radius=6.0, snr_threshold=2.0, guard_margin=1.0,
                  kappa=Dict{Symbol,Float64}(), learn_kappa::Bool=true,
                  kappa_prior_strength=1.0, shortfall_linear=0.0, shortfall_linear_sd=0.2,
                  shortfall_distance=0.05, shortfall_distance_sd=0.05)
    rule in (:threshold, :expected_loss) || throw(ArgumentError(
        "JumpStep rule must be :threshold or :expected_loss, got $(repr(rule))"))
    for (name, value) in ((:initial_radius, initial_radius), (:min_radius, min_radius),
                          (:max_radius, max_radius), (:snr_threshold, snr_threshold),
                          (:guard_margin, guard_margin), (:shortfall_linear, shortfall_linear),
                          (:shortfall_distance, shortfall_distance))
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("$name must be finite and non-negative, got $value"))
    end
    for (name, value) in ((:kappa_prior_strength, kappa_prior_strength),
                          (:shortfall_linear_sd, shortfall_linear_sd),
                          (:shortfall_distance_sd, shortfall_distance_sd))
        isfinite(value) && value > 0 ||
            throw(ArgumentError("$name must be finite and positive, got $value"))
    end
    kappa = Dict{Symbol,Float64}(Symbol(family) => Float64(value) for (family, value) in pairs(kappa))
    all(value -> first(JUMP_KAPPA_RANGE) <= value <= last(JUMP_KAPPA_RANGE), values(kappa)) ||
        throw(ArgumentError("kappa values must lie in $(JUMP_KAPPA_RANGE), got $kappa"))
    0 < min_radius <= initial_radius <= max_radius || throw(ArgumentError(
        "JumpStep needs 0 < min_radius <= initial_radius <= max_radius, got " *
        "$min_radius, $initial_radius, $max_radius"))
    return JumpStep(rule, Float64(initial_radius), Float64(min_radius), Float64(max_radius),
                    Float64(snr_threshold), Float64(guard_margin), kappa, learn_kappa,
                    Float64(kappa_prior_strength), Float64(shortfall_linear),
                    Float64(shortfall_linear_sd), Float64(shortfall_distance),
                    Float64(shortfall_distance_sd))
end

Base.show(io::IO, j::JumpStep) = print(io, "JumpStep(", join(
    ("$(name)=$(repr(getfield(j, name)))" for name in fieldnames(JumpStep)), ", "), ")")

# `rule = :expected_loss` solves for B at the radii `min_radius·JUMP_RADIUS_RATIO^k` to
#   choose R (the ratio of seven radii between 1.2 and 6); `JUMP_MAX_RADII` only ends a
#   search that nothing else ended.
const JUMP_RADIUS_RATIO = 5.0^(1 / 6)
const JUMP_MAX_RADII = 40
# The search stops after the expected realised gain fell at this many radii in a row.
const JUMP_RADIUS_PATIENCE = 2
# Pessimism of the learnt quantities, in standard errors: the shortfall fraction is taken
#   one SD above its mean and a family's curvature weight one SE below its estimate.
const JUMP_LEARNING_PESSIMISM = 1.0
# Two-sided confidence level of the curvature gate's Student-t quantile.
const JUMP_CURVATURE_CONFIDENCE = 0.95
# Weight of a held-out κ observation (`rule = :expected_loss`): best prefix chose C on those
#   frames, so their residuals are selected small.
const JUMP_HELD_OUT_KAPPA_WEIGHT = 0.5

# Δs of the probe that measures each target's noise along the step.
const JUMP_PROBE_DELTA_S = 0.3
# Largest median |z| of the model against the chain at C.
const JUMP_MODEL_CHECK_Z = 2.0
# The guard holds when every guarded change is within (1 + tolerance) of its margin.
const JUMP_GUARD_TOLERANCE = 0.01
const JUMP_GUARD_MAX_WEIGHT = 1e8
const JUMP_GUARD_MAX_ITERATIONS = 100
# Largest relative difference between the step's physical and latent Δs, and how often the
#   step is halved to reach it.
const JUMP_LINEARITY_TOLERANCE = 0.25
const JUMP_MAX_HALVINGS = 4

"""Fisher–Rao length `√(2 KL)` of the step `delta` in `fisher` (the conditional maximum)."""
fisher_rao_length(delta, fisher) = sqrt(2 * max(estimated_kl(delta, fisher), 0.0))

with_kl_target(settings::OptimiserSettings, kl_target) = OptimiserSettings(;
    kl_target, settings.fisher_regularization, settings.jacobi_epsilon, settings.eig_floor,
    settings.max_loss_increase, settings.max_step_norm, settings.fisher_damping_gamma)

function sample_median(x)
    sorted, n = sort(collect(x)), length(x)
    return (sorted[(n + 1) ÷ 2] + sorted[n ÷ 2 + 1]) / 2
end

leg_parameters(param_map, legs, phi) =
    NamedTuple{Tuple(legs)}(map(leg -> latent_to_full_params(param_map, leg, phi), Tuple(legs)))

"""
Each family's signal-to-noise ratio: the median of `|slope|/scale` over the median of
`noise/scale` of its entries.
"""
family_signal_to_noise(families, slope, noise, scales) = Dict(
    family => begin
        members = findall(==(family), families)
        sample_median(abs.(slope[members]) ./ scales[members]) /
            sample_median(noise[members] ./ scales[members])
    end for family in unique(families))

"""
Delete-block SE of each fitted target value's change from `base` to `candidate` (the same
frames at `candidate_parameters`, by leg): both ends on the same frames per block, the end
reweighted with the block's own MBAR reference (as `predicted_change_standard_errors`).
Returns `(standard_errors, status)`, `nothing` for the errors unless `:estimated`.
"""
function target_change_standard_errors(states, base, candidate, contexts, candidate_parameters,
                                       target_set, n_blocks; candidate_batch_size)
    changes, status = delete_block_replicates(states, base, n_blocks) do keep, split
        split_end = candidate_subset_summaries(states, split, candidate, contexts,
                                               candidate_parameters, keep; candidate_batch_size)
        target_set_values(target_set, states, split_end) .-
            target_set_values(target_set, states, split)
    end
    status == :estimated && !isempty(changes) || return nothing, status
    return [delete_block_standard_error([change[i] for change in changes])
            for i in eachindex(first(changes))], status
end

"""
`fisher` (a matrix or a `ConditionalKLMetric`) restricted to the coordinates `z` of steps
`δ = N·z`.
"""
reduced_metric(fisher::AbstractMatrix, N) = Matrix(Symmetric(transpose(N) * fisher * N))
reduced_metric(metric::ConditionalKLMetric, N) = ConditionalKLMetric(
    reduced_metric(metric.fisher, N),
    [ConditionalFisherConstraint(c.leg, c.state, c.weight, reduced_metric(c.fisher, N))
     for c in metric.conditions],
    reduced_metric(metric.frozen_bias_fisher, N), reduced_metric(metric.between_state_fisher, N))

"""The legs each fitted target entry of `set` reads, by entry."""
function target_entry_legs(set::TargetSet)
    legs = [Set{Symbol}() for _ in set.entries]
    for (t, target) in pairs(set.targets), i in set.ranges[t]
        for requirement in target_requirements(target)
            push!(legs[i], ensemble_leg(set.ensembles, requirement.ensemble))
        end
    end
    return legs
end

"""
Delete-block variance of every fitted target's change from `base` to `candidate` (as
`target_change_standard_errors`) from the blocks of `leg` alone, the other legs held at
`base` and `candidate`. Returns `(variances, status)`, `nothing` unless `:estimated`.
"""
function leg_change_variances(states, base, candidate, contexts, candidate_parameters,
                              target_set, n_blocks, leg; candidate_batch_size)
    one = (leg,)
    changes, status = delete_block_replicates(
            select_legs(states, one), select_legs(base, one), n_blocks) do keep, split
        split_end = candidate_subset_summaries(
            select_legs(states, one), split, select_legs(candidate, one),
            select_legs(contexts, one), select_legs(candidate_parameters, one), keep;
            candidate_batch_size)
        target_set_values(target_set, states, merge(candidate, split_end)) .-
            target_set_values(target_set, states, merge(base, split))
    end
    status == :estimated && !isempty(changes) || return nothing, status
    return [delete_block_standard_error([change[i] for change in changes])^2
            for i in eachindex(first(changes))], status
end

"""
Delete-block SE of every fitted target's change from `base` to `candidate`, one leg's
blocks at a time (`leg_change_variances`): the legs are independent archives, so a target's
variance is the sum of its legs'. A leg whose delete-block subsets cannot be formed (its
status, e.g. `:delete_block_missing_window`: every frame of some TSS window falls in one
block, frequent on the held-out frames of a single-replica walk, where 30% of the archive
is cut into ten blocks) takes `fallback(leg)`, a `(; variances, label)` or `nothing`; without
one the targets that read it have no SE (`NaN`). Returns `(; standard_errors, status)`,
`status` a `Dict` of each leg's `:estimated`, `<label>_after_<status>` or
`unavailable_<status>`.
"""
function leg_change_standard_errors(states, base, candidate, contexts, candidate_parameters,
                                    target_set, n_blocks; candidate_batch_size,
                                    fallback=Returns(nothing))
    entry_legs = target_entry_legs(target_set)
    variances = zeros(length(target_set.entries))
    status = Dict{Symbol,Symbol}()
    for leg in keys(states)
        leg_variances, leg_status = leg_change_variances(
            states, base, candidate, contexts, candidate_parameters, target_set, n_blocks, leg;
            candidate_batch_size)
        if isnothing(leg_variances)
            replacement = fallback(leg)
            if isnothing(replacement)
                status[leg] = Symbol("unavailable_", leg_status)
                for i in eachindex(variances)
                    leg in entry_legs[i] && (variances[i] = NaN)
                end
                continue
            end
            leg_variances = replacement.variances
            status[leg] = Symbol(replacement.label, "_after_", leg_status)
        else
            status[leg] = leg_status
        end
        variances .+= leg_variances
    end
    return (; standard_errors=sqrt.(variances), status)
end

"""
The jump's latent step from `phi` for the first-order model `targets` (latent values and
gradients at `phi`): the Levenberg–Marquardt step (`trust_region_step_with_diagnostics`, with
`settings` but the KL bound `radius²/2`, so `Δs ≤ radius` in `fisher`, or on
`constraint(δ)` if given: from C, the KL of the whole displacement from A) on the loss of the
entries with `steer[i]` (their effective weights in the whole set) and the regularization's
gradient at `phi`, plus a guard on the other entries. `noise[i]` is entry i's standard error
per unit Δs (target units), so its margin at a step of length Δs is `margin·noise[i]·Δs`.

The guard asks that along the step no guarded entry moves by more than its noise:
`|a_g·δ| ≤ c_g = margin·noise_g·Δs(δ)/scale_g` (`a_g` the scaled gradient); from C, a
guarded family keeps C's change and moves little further. Both sides
scale with the step's length, so this bounds the guarded entries' signal-to-noise ratio
along the step's direction; it is not convex. It is solved with the margins fixed (a convex
slab per guarded entry) at the radius, then at the step's own Δs while that is shorter
(at most `JUMP_GUARD_MAX_ITERATIONS` rounds; the margins rarely change after the first). For
fixed margins the guard is the exterior penalty `W·Σ_g w_g·max(0, |a_g·δ| − c_g)²`
(`w_g` the effective weight): piecewise quadratic, minimised by an active-set iteration
(each step solves the quadratic of the guarded entries outside their margins), with `W`
raised tenfold, from 1, whenever the active set is stable but a guarded change exceeds its
margin by more than `JUMP_GUARD_TOLERANCE`; a large `W` makes it the hard constraint. A
guarded entry without noise (`noise = 0`) but with a gradient has no margin: it is held
fixed exactly, the step restricted to the null space of those entries' gradients.
Returns `(; delta, delta_s, guard_ratio, guard_weight, converged, fixed)`; `delta_s` is the
step's own Δs in `fisher`, `guard_ratio` the largest `|a_g·δ|/c_g` of the other guarded
entries (0 without any) and `fixed` the entries held fixed.
"""
function guarded_jump_solve(targets::OptimisationTargets, steer::AbstractVector{Bool}, noise,
                            margin, fisher, settings::OptimiserSettings, radius, phi;
                            regularization=nothing, constraint=nothing)
    n = length(targets.values)
    length(steer) == n && length(noise) == n ||
        throw(ArgumentError("steer and noise must have one entry per target"))
    A = targets.gradients ./ targets.tolerances
    r = target_residuals(targets)
    w = effective_target_weights(targets)
    steered, guarded = findall(steer), findall(!, steer)
    entries = targets.entries[steered]
    curvature = loss_curvature(targets.loss, r[steered], w[steered], entries)
    C = curvature isa AbstractVector ? Diagonal(curvature) : curvature
    G0 = Matrix(transpose(A[steered, :]) * C * A[steered, :])
    g0 = transpose(A[steered, :]) * loss_gradient(targets.loss, r[steered], w[steered], entries)
    for component in evaluated_regularization_components(regularization, phi, size(A, 2))
        g0 = g0 .+ component.gradient
    end
    scaled_noise = noise ./ targets.tolerances
    fixed = [i for i in guarded if scaled_noise[i] == 0 && any(!iszero, A[i, :])]
    guarded = setdiff(guarded, fixed)
    # Steps δ = N·z that leave the fixed entries unchanged.
    N = isempty(fixed) ? Matrix(1.0I, size(A, 2), size(A, 2)) : nullspace(A[fixed, :])
    if size(N, 2) == 0
        delta = zeros(size(A, 2))
        return (; delta, delta_s=0.0, guard_ratio=0.0, guard_weight=1.0, converged=true, fixed)
    end
    full_A = A
    A, G0, g0 = A * N, transpose(N) * G0 * N, transpose(N) * g0
    full_fisher, fisher = fisher, isempty(fixed) ? fisher : reduced_metric(fisher, N)
    bounded = with_kl_target(settings, radius^2 / 2)
    reduced_constraint = isnothing(constraint) ? nothing : z -> constraint(N * z)
    function solve(active, signs, c, weight)
        G, g = copy(G0), collect(g0)
        for i in active
            a = A[i, :]
            G .+= (2 * weight * w[i]) .* (a * transpose(a))
            g .-= (2 * weight * w[i] * c[i] * signs[i]) .* a
        end
        return first(trust_region_step_with_diagnostics(
            Matrix(Symmetric((G .+ transpose(G)) ./ 2)), g, fisher, bounded;
            constraint=reduced_constraint))
    end
    ratio(change, c) = maximum((abs(change[i]) == 0 ? 0.0 : abs(change[i]) / c[i]
                                for i in guarded); init=0.0)
    # The penalised step for fixed margins `c`.
    function penalised(c)
        weight, active, signs = 1.0, Int[], zeros(n)
        z = solve(active, signs, c, weight)
        for _ in 1:JUMP_GUARD_MAX_ITERATIONS
            change = A * z
            outside = [i for i in guarded if abs(change[i]) > c[i]]
            if outside == active && all(i -> sign(change[i]) == signs[i], outside)
                ratio(change, c) <= 1 + JUMP_GUARD_TOLERANCE && return z, weight, true
                weight >= JUMP_GUARD_MAX_WEIGHT && return z, weight, false
                weight *= 10
            else
                active = outside
                signs[outside] .= sign.(change[outside])
            end
            z = solve(active, signs, c, weight)
        end
        return z, weight, false
    end
    if isempty(guarded)
        z, weight, held = solve(Int[], zeros(n), zeros(n), 1.0), 1.0, true
    else
        step_length = Float64(radius)
        z, weight, held = penalised(margin .* scaled_noise .* step_length)
        for _ in 1:JUMP_GUARD_MAX_ITERATIONS
            delta_s = fisher_rao_length(z, fisher)
            abs(delta_s - step_length) <= 1e-3 * step_length && break
            step_length = delta_s
            z, weight, held = penalised(margin .* scaled_noise .* step_length)
        end
    end
    delta = N * z
    delta_s = fisher_rao_length(delta, full_fisher)
    guard_ratio = ratio(full_A * delta, margin .* scaled_noise .* delta_s)
    return (; delta, delta_s, guard_ratio, guard_weight=weight,
            converged=held && guard_ratio <= 1 + JUMP_GUARD_TOLERANCE, fixed)
end

"""
The latent step `delta` from `phi` in physical coordinates (`to_physical(φ)`, the active
parameters): its displacement `θ(φ + δ) − θ(φ)`, the targets' first-order change
`physical_gradients·displacement` and its Fisher–Rao length in `physical_fisher`. The
latent model is linear in φ, but near a bound (or for a nonlinear charge model) θ is not,
so its predicted changes and its Δs (`latent_fisher`) are optimistic. While the physical and
latent lengths of the part of the step beyond `base` (C's displacement, a point the chain
verified, kept whole; its latent length in `extension_fisher`, the metric of the latent
coordinates linearised at C) differ by more than `JUMP_LINEARITY_TOLERANCE` (relative to the latent
one), that part is halved, at most `JUMP_MAX_HALVINGS` times; `accepted` is false if they
never agree. `delta_s` and `latent_delta_s` are the whole step's.
Returns `(; delta, displacement, value_change, delta_s, latent_delta_s, scale, accepted)`.
"""
function physical_jump_step(delta, phi, to_physical, physical_gradients, physical_fisher,
                            latent_fisher; base=zero(delta), extension_fisher=latent_fisher)
    theta, theta_base = to_physical(phi), to_physical(phi .+ base)
    local scale, step, displacement, delta_s, latent_delta_s
    for halvings in 0:JUMP_MAX_HALVINGS
        scale = 0.5^halvings
        step = base .+ scale .* (delta .- base)
        displacement = to_physical(phi .+ step) .- theta
        delta_s = fisher_rao_length(displacement, physical_fisher)
        latent_delta_s = fisher_rao_length(step, latent_fisher)
        # The part beyond `base` is what the latent solve extrapolates.
        extension_s = fisher_rao_length(displacement .+ theta .- theta_base, physical_fisher)
        latent_extension_s = fisher_rao_length(step .- base, extension_fisher)
        latent_extension_s > 0 &&
            abs(extension_s / latent_extension_s - 1) <= JUMP_LINEARITY_TOLERANCE &&
            return (; delta=step, displacement, value_change=physical_gradients * displacement,
                    delta_s, latent_delta_s, scale, accepted=true)
    end
    return (; delta=step, displacement, value_change=physical_gradients * displacement,
            delta_s, latent_delta_s, scale, accepted=false)
end

"""
`split`, the `split_summary` of the frames `keep` of `summary` (by index into its frames),
with the replay gradients of `summary` restricted to those frames and reweighted with
`split`'s MBAR weights. The per-frame energy gradients (the gradient cache) and direct
observable gradients of `summary` are reused, so no energy or force is evaluated.
"""
function subset_gradient_summary(summary, split, keep)
    cache = only(summary.gradients.gradient_caches)
    weights = split.weights
    weights.target_states == cache.target_states || throw(ArgumentError(
        "a subset's MBAR target states differ from its archive's gradient cache"))
    row = Dict(frame => i for (i, frame) in pairs(cache.frame_indices))
    rows = [row[frame] for frame in keep]
    subset = LocalReplayGradientCache(cache.window, cache.target_states,
                                      collect(weights.frame_indices),
                                      [g[rows, :] for g in cache.state_gradients])
    energies = summary.free_energy_gradients
    raw = local_replay_free_energy_gradients(weights, subset)
    reference = findfirst(==(energies.reference_state), weights.target_states)
    free_energies = TSSReplayFreeEnergyGradients(
        weights.target_states, [raw], raw .- @view(raw[reference:reference, :]),
        energies.active_indices, energies.param_names, energies.reference_state)
    direct = map(d -> d isa AbstractMatrix ? d[keep, :] : d,
                 get(summary, :direct_observable_gradients, (;)))
    observables = named_map(summary.observable_gradients) do name, gradients
        g = local_replay_observable_gradients(
            weights, getproperty(split.observable_values, name), subset;
            direct_gradients=get(direct, name, nothing))
        TSSReplayObservableGradients(name, weights.target_states, [g], g,
                                     gradients.active_indices, gradients.param_names)
    end
    return merge(split, (; gradients=TSSReplayGradients(free_energies, observables, [subset]),
                         free_energy_gradients=free_energies, observable_gradients=observables,
                         direct_observable_gradients=direct))
end

"""
The delete-block covariance of every fitted target's gradient (with respect to the
physical parameters `names`) on the archive `base` (with replay gradients): one gradient
replicate per deleted block (`subset_gradient_summary`), `Σ = (n−1)/n Σ_b (g_b − ḡ)(g_b − ḡ)ᵀ`.
With n blocks and p parameters Σ has rank at most n − 1 and is noisy off its diagonal, so it
is shrunk towards its diagonal, `(1 − λ)Σ + λ·diag(Σ)` with `λ = p/(p + n − 1)`: a direction
the few replicates happen not to vary along keeps the variances of its parameters. Returns
`(covariances, status, replicates)`, the gradient replicates themselves last; `nothing`
for both unless `:estimated`. `splits`, if given, are the
`delete_block_splits` of `base` (e.g. the evaluation's, for the whole archive).
"""
function target_gradient_covariances(states, base, target_set, names, n_blocks; splits=nothing)
    replicates, status = delete_block_replicates(states, base, n_blocks; splits) do keep, split
        subset = named_map((leg, s) -> subset_gradient_summary(
            getproperty(base, leg), s, getproperty(keep, leg)), split)
        optimisation_targets(target_set, states, subset; parameter_names=names).gradients
    end
    status == :estimated && length(replicates) >= 2 || return nothing, status, nothing
    n, p = length(replicates), length(names)
    shrinkage = p / (p + n - 1)
    covariances = map(axes(first(replicates), 1)) do i
        rows = [replicate[i, :] for replicate in replicates]
        centre = sum(rows) ./ n
        S = (n - 1) / n .* sum((x .- centre) * transpose(x .- centre) for x in rows)
        Matrix(Symmetric((1 - shrinkage) .* S .+ shrinkage .* Diagonal(diag(S))))
    end
    return covariances, status, replicates
end

"""
The expected-loss jump step from `phi` (`rule = :expected_loss`): the Levenberg–Marquardt
step (`trust_region_step_with_diagnostics`, the KL bound `radius²/2`) on
`Σ_i w_i [(r_i + a_i·δ)² + κ_i² δᵀ S_i δ]` plus the regularization, `a_i` the scaled
gradients of `targets` (latent), `w_i` the effective weights, `S_i` the covariances of the
scaled latent gradients (`noise_covariances`) and `kappa2[i]` their noise scales: the
expectation of the loss when the gradients are uncertain. The noise term adds
`2 Σ_i w_i κ_i² S_i` to the Gauss–Newton matrix and, from C, `2 Σ_i w_i κ_i² b_i` to the
gradient (`noise_gradients` b_i: the noise term is on the whole displacement from A,
`(d_C + LΔ)ᵀ Σ̃_i (d_C + LΔ)`, so `b_i = Lᵀ Σ̃_i d_C`); `constraint(δ)` replaces the step's
own KL as in `guarded_jump_solve`. Returns `(; delta, delta_s)`.
"""
function expected_loss_jump_solve(targets::OptimisationTargets, noise_covariances, kappa2,
                                  fisher, settings::OptimiserSettings, radius, phi;
                                  regularization=nothing, constraint=nothing,
                                  noise_gradients=nothing)
    A = targets.gradients ./ targets.tolerances
    r = target_residuals(targets)
    w = effective_target_weights(targets)
    curvature = loss_curvature(targets.loss, r, w, targets.entries)
    C = curvature isa AbstractVector ? Diagonal(curvature) : curvature
    G = Matrix(transpose(A) * C * A)
    g = transpose(A) * loss_gradient(targets.loss, r, w, targets.entries)
    for i in eachindex(w)
        G .+= (2 * w[i] * kappa2[i]) .* noise_covariances[i]
        # From C the noise term is on the whole displacement from A: it has a gradient.
        isnothing(noise_gradients) || (g .+= (2 * w[i] * kappa2[i]) .* noise_gradients[i])
    end
    for component in evaluated_regularization_components(regularization, phi, size(A, 2))
        g = g .+ component.gradient
    end
    delta = first(trust_region_step_with_diagnostics(
        Matrix(Symmetric((G .+ transpose(G)) ./ 2)), g, fisher,
        with_kl_target(settings, radius^2 / 2); constraint))
    return (; delta, delta_s=fisher_rao_length(delta, fisher))
end

"""
Each family's effective weight in the expected-loss step `delta`: the fraction of its
quadratic term along `delta` that is signal, `Σ w_i (a_i·δ)² / Σ w_i [(a_i·δ)² + κ_i² δᵀS_iδ]`
(1: the noise does not reduce its pull; near 0: it barely steers).
"""
function family_effective_weights(targets::OptimisationTargets, noise_covariances, kappa2,
                                  delta)
    A = targets.gradients ./ targets.tolerances
    w = effective_target_weights(targets)
    return Dict(family => begin
        members = findall(==(family), targets.families)
        signal = sum(w[i] * dot(A[i, :], delta)^2 for i in members)
        noise = sum(w[i] * kappa2[i] * dot(delta, noise_covariances[i] * delta) for i in members)
        signal / (signal + noise)
    end for family in unique(targets.families))
end

"""
A family's sums over its judged jumps for the curvature weight λ_f: `num = Σ e·c/v`,
`den = Σ c²/v` and `see = Σ e²/v` over the family's targets (`e` the linear model's realised
error, `c` the gated curvature correction, `v` the variance of the realised change) and
`count`, the judged jumps.
"""
const CurvatureSums = NamedTuple{(:num, :den, :see, :count),NTuple{4,Float64}}

"""
The learnt state of `rule = :expected_loss` at the start of a run (`nothing` otherwise):
`kappa`, the families' learnt κ² (used with `learn_kappa`), `shortfall`, the mean and
covariance of the shortfall fraction's coefficients (β, γ) (`update_shortfall`), and
`curvature`, the families' regression sums for λ_f (`update_curvature`).
"""
initial_jump_learning(settings::JumpStep) = settings.rule == :expected_loss ?
    (; kappa=Dict{Symbol,NamedTuple{(:scale, :count),Tuple{Float64,Float64}}}(),
     shortfall=(; mean=[settings.shortfall_linear, settings.shortfall_distance],
                covariance=[settings.shortfall_linear_sd^2 0.0;
                            0.0 settings.shortfall_distance_sd^2]),
     curvature=Dict{Symbol,CurvatureSums}()) : nothing

"""Family `family`'s κ² from the settings (`kappa`, 1 for a family it does not name)."""
kappa_prior_squared(settings::JumpStep, family) = get(settings.kappa, family, 1.0)^2

"""
Family `family`'s κ²: the settings', or with `learn_kappa` its learnt value (once observed),
within `JUMP_KAPPA_RANGE`.
"""
kappa_squared(learning, settings::JumpStep, family) =
    settings.learn_kappa && haskey(learning.kappa, family) ?
        clamp(learning.kappa[family].scale, first(JUMP_KAPPA_RANGE)^2, last(JUMP_KAPPA_RANGE)^2) :
        kappa_prior_squared(settings, family)

"""
The family observations of κ² from one comparison of the model with independent data:
for each target, its residual (actual − predicted change), the SE of the actual change
(`measurement_se`) and the model's SE of its predicted change (`predicted_se`, from the
gradient covariance and the displacement). Under the model the residual's variance is
`κ²·predicted_se² + measurement_se²`, so `(residual² − measurement_se²)/predicted_se²` is
an unbiased estimate of κ². A family's observation is its mean over the family's targets
(they share the displacement and are correlated, so a family gives one observation per
comparison), floored at 0; targets without a finite, positive `predicted_se` are left out.
"""
function kappa_observations(families, residuals, measurement_se, predicted_se)
    observations = Dict{Symbol,Float64}()
    for family in unique(families)
        values = [(residuals[i]^2 - measurement_se[i]^2) / predicted_se[i]^2
                  for i in findall(==(family), families)
                  if isfinite(residuals[i]) && isfinite(measurement_se[i]) &&
                     isfinite(predicted_se[i]) && predicted_se[i] > 0]
        isempty(values) || (observations[family] = max(sum(values) / length(values), 0.0))
    end
    return observations
end

"""
`learning` with each family's κ² updated by its observation (`kappa_observations`): the
conjugate (scaled inverse-χ², i.e. inverse-gamma) update of a variance, with `count`
pseudo-observations at `scale` (the prior: `kappa[f]²` of the settings with
`kappa_prior_strength`), each observation counting `weight`: `count' = count + weight`,
`scale' = (count·scale + weight·observation)/count'`. κ² is the posterior scale
(`kappa_squared` clamps it).
"""
function update_kappa(learning, settings::JumpStep, observations; weight=1.0)
    kappa = copy(learning.kappa)
    for (family, observation) in observations
        prior = get(kappa, family, (; scale=kappa_prior_squared(settings, family),
                                    count=settings.kappa_prior_strength))
        count = prior.count + weight
        kappa[family] = (; scale=(prior.count * prior.scale + weight * observation) / count,
                         count)
    end
    return merge(learning, (; kappa))
end

"""
The shortfall fraction at a displacement Δs from A: the part of a predicted gain that is
expected not to be realised, `β + γ·Δs` with the learnt mean (β, γ), plus
`JUMP_LEARNING_PESSIMISM` standard deviations of it under the learnt covariance, at least 0.
To leading order the realised gain of a linear model's step falls short by the targets'
curvature, `Δs²·Σ w_i r_i h_i` against a gain of `2Δs·Σ w_i r_i a_i`: a fraction
proportional to Δs. The SD grows with the distance from the Δs of the judged jumps, so the
score does not extrapolate the learnt fraction far beyond them.
"""
function shortfall_fraction(learning, delta_s)
    x = [1.0, Float64(delta_s)]
    mean = dot(learning.shortfall.mean, x)
    sd = sqrt(max(dot(x, learning.shortfall.covariance * x), 0.0))
    return max(mean + JUMP_LEARNING_PESSIMISM * sd, 0.0)
end

"""
The expected shortfall of the realised gain of a point at a displacement Δs from A whose
model predicts the gain `predicted_gain` (on A's fresh values, the noise bias removed):
`G⁺·shortfall_fraction(Δs)` with `G⁺ = max(predicted_gain, 0)`.
"""
expected_shortfall(learning, predicted_gain, delta_s) =
    max(predicted_gain, 0.0) * shortfall_fraction(learning, delta_s)

"""
`learning` with the shortfall fraction's coefficients (β, γ) updated by one judged jump at
Δs: the realised fraction `(predicted_gain − realised_gain)/predicted_gain` is modelled as
`β + γ·Δs + ε`, ε of SE `gain_se/predicted_gain` (the realised gain's), a linear regression
on `x = (1, Δs)`; the conjugate bivariate normal update combines it with (β, γ)'s current
mean and covariance: `P' = P + x xᵀ/se²`, `m' = P'⁻¹(P m + x·fraction/se²)`. Unchanged
without a positive predicted gain or a finite positive `gain_se` or Δs.
"""
function update_shortfall(learning, delta_s, predicted_gain, realised_gain, gain_se)
    all(isfinite, (delta_s, predicted_gain, realised_gain, gain_se)) && gain_se > 0 &&
        delta_s > 0 && predicted_gain > 0 || return learning
    x = [1.0, Float64(delta_s)]
    fraction = (predicted_gain - realised_gain) / predicted_gain
    se = gain_se / predicted_gain
    precision = inv(learning.shortfall.covariance)
    posterior = precision .+ (x * transpose(x)) ./ se^2
    mean = posterior \ (precision * learning.shortfall.mean .+ x .* (fraction / se^2))
    covariance = inv(Symmetric(posterior))
    return merge(learning, (; shortfall=(; mean, covariance=Matrix((covariance .+ transpose(covariance)) ./ 2))))
end

"""
The expected realised gain of a point (`gain`, the predicted gain on A's fresh values, and
`delta_s`, its displacement from A): `gain − expected_shortfall`.
"""
expected_realised_gain(point, learning) =
    point.gain - expected_shortfall(learning, point.gain, point.delta_s)

"""
The noise bias of the loss of predicted values: predicted values `v_i + ε_i` with
independent errors of variances `variances` have an expected loss above the loss of `v` by
`½ Σ_i C_ii·variances_i/scale_i²`, `C` the loss's curvature at the predicted residuals
(`2 w_i` for `MSELoss`; a loss with a coupled curvature contributes its diagonal). Returns
each target's term; their sum is the bias of the whole loss, a family's members' the bias of
`monitoring_family_losses`' entry.
"""
function noise_loss_bias(targets::OptimisationTargets, values, variances)
    residuals = [(Float64(values[i]) - targets.references[i]) / targets.tolerances[i]
                 for i in eachindex(values)]
    curvature = loss_curvature(targets.loss, residuals, effective_target_weights(targets),
                               targets.entries)
    diagonal = curvature isa AbstractVector ? curvature : diag(curvature)
    return [diagonal[i] * variances[i] / (2 * targets.tolerances[i]^2) for i in eachindex(values)]
end

"""
The gate of a curvature residual with signal-to-noise ratio `z`: `max(0, 1 − (t/z)²)`, the
positive-part shrinkage of an estimate that is significant only beyond `t` standard errors
(0 for a non-finite `z`).
"""
curvature_gate(z, t) = isfinite(z) && abs(z) > t ? 1 - (t / z)^2 : 0.0

"""
Family `family`'s curvature weight λ_f ∈ [0, 1]: the slope `num/den` of the regression
through the origin of the linear model's realised errors on the gated curvature corrections
over the family's judged jumps (`update_curvature`), less `JUMP_LEARNING_PESSIMISM` standard
errors of it, the jumps as the independent observations
(`SE² = (see − slope²·den)/((count − 1)·den)`). 0 until two jumps were judged or while no
correction passed its gate.
"""
function curvature_weight(learning, family)
    state = get(learning.curvature, family, nothing)
    isnothing(state) && return 0.0
    state.count >= 2 && state.den > 0 || return 0.0
    slope = state.num / state.den
    se = sqrt(max(state.see - slope^2 * state.den, 0.0) / ((state.count - 1) * state.den))
    return clamp(slope - JUMP_LEARNING_PESSIMISM * se, 0.0, 1.0)
end

"""
`learning` with every family's curvature sums updated by one judged jump: `errors` are the
linear model's realised errors (actual change less the model's change without curvature),
`corrections` the gated curvature corrections extrapolated to B (before λ_f) and
`variances` the variances of the actual changes, by target. Targets without finite values
or a positive variance are left out; a family without any is unchanged.
"""
function update_curvature(learning, families, errors, corrections, variances)
    curvature = copy(learning.curvature)
    for family in unique(families)
        num = den = see = 0.0
        used = false
        for i in findall(==(family), families)
            e, c, v = errors[i], corrections[i], variances[i]
            isfinite(e) && isfinite(c) && isfinite(v) && v > 0 || continue
            num += e * c / v
            den += c^2 / v
            see += e^2 / v
            used = true
        end
        used || continue
        prior = get(curvature, family, (; num=0.0, den=0.0, see=0.0, count=0.0))
        curvature[family] = (; num=prior.num + num, den=prior.den + den,
                             see=prior.see + see, count=prior.count + 1)
    end
    return merge(learning, (; curvature))
end

"""
The expected-loss rule's choice between the jump candidates (B at each radius of the grid:
`gain` and `delta_s`, as `expected_realised_gain` reads them) and the chain end `chain` (C,
the same for Δ = 0), all scored by their expected realised gain: the best B if it scores
above C, else C. Returns `(; decision, reason, chosen, score, chain_score)`.
"""
function expected_loss_decision(candidates, chain, learning)
    scores = [expected_realised_gain(c, learning) for c in candidates]
    i = argmax(scores)
    chain_score = expected_realised_gain(chain, learning)
    beats = scores[i] > chain_score
    return (; decision=beats ? :jump : :take_chain_end,
            reason=beats ? :predicted_gain : :no_expected_gain_over_chain,
            chosen=candidates[i], score=scores[i], chain_score)
end

"""
Whether B is preferred to C: with `:threshold`, if the mean model's loss change at B is below
its change at C and negative (`model_change`, `model_change_at_c`, both from A); with
`:expected_loss`, by `choice` (`expected_loss_decision`: the expected realised gains), the
mean model's comparison being reported only, since that rule's B, solved on the expected
loss, may give up mean-model gain for less noise. Returns `(; jump, reason)`.
"""
function b_over_c(rule, choice, model_change, model_change_at_c)
    rule == :expected_loss && return (; jump=choice.decision == :jump, choice.reason)
    jump = model_change < min(model_change_at_c, 0.0)
    return (; jump, reason=jump ? :predicted_gain : :no_predicted_gain_over_chain)
end

"""
The jump of one epoch after its replay chain (`optimise_replay_chain(...; jump)`, `jump` a
`(; settings::JumpStep, radius, blocked, fresh_values, learning)`, `blocked` `nothing` or
why no jump may be taken, `fresh_values` the fitted targets' values on A's whole archive,
the base of its fresh loss, and `learning` the learnt κ_f and c of `rule = :expected_loss`):
B as [`JumpStep`](@ref) describes, or C. `base` are the chain's training summaries at A
(with gradients), `initial_phi` and `final_phi` the latent A and C, `test_base` and
`test_final` the summaries at A and C on the frames the chain's prediction uses (its
held-out frames; the training frames without a split) and `family_prediction` that
prediction (report only); `train_final` the training summaries at C, `archive` the
whole archive's at A and `archive_splits` its delete-block subsets (the evaluation's). The model check's SEs come from the prediction frames, leg by leg;
where a leg's prediction frames cannot be cut into delete-block subsets
(`leg_change_standard_errors`), from its training frames, else from its whole archive
(reweighted at C for this), scaled by the ratio of frame counts (variance ∝ 1/N). The
whole archive's subsets always form once the evaluation's own jackknife did. Every family
that steers (`:threshold`) or every fitted family (`:expected_loss`) must keep a checkable
target (`:model_check_coverage` otherwise). The probe's SEs (`:threshold`) and the gradient
covariances (`:expected_loss`) on the training frames fall back to the whole archive the
same way. The legs' statuses are `check_status`. Returns `(; decision, reason, …)` with
`decision` `:jump` (`phi`,
`final_parameters` and `charge_state` at B, `predicted_change`, the loss change of
`fresh_values` moved by the model's change at B, `model_prediction`, those family losses,
and `predicted_value_change`/`predicted_se`, each target's predicted change and its model
SE) or `:take_chain_end`, and what decided it, with `learning` updated by the held-out
frames. The predictions use the physical displacement from A (`physical_jump_step`).
"""
function predict_and_jump(jump, states, contexts, param_map, base, initial_phi, final_phi,
                          test_base, test_final, target_set; settings, replay_settings,
                          ess_settings, kl_policy, family_prediction, accepted_proposals,
                          train_final=test_final, archive=base, archive_splits=nothing,
                          worker_workspaces=nothing, epoch=nothing)
    config, radius = jump.settings, Float64(jump.radius)
    learning = get(jump, :learning, nothing)
    info = Dict{Symbol,Any}(
        :rule => config.rule, :radius => radius, :delta_s => NaN, :latent_delta_s => NaN,
        :chain_delta_s => NaN, :model_change => NaN, :model_change_at_c => NaN,
        :chain_change => NaN, :median_abs_z => NaN, :family_snr => Dict{Symbol,Float64}(),
        :steering => Symbol[], :guarded => Symbol[], :guard_ratio => NaN, :phi => nothing,
        :final_parameters => nothing, :charge_state => nothing, :predicted_change => NaN,
        :model_prediction => nothing, :predicted_value_change => nothing,
        :predicted_se => nothing, :effective_weights => Dict{Symbol,Float64}(),
        :expected_gain => NaN, :learning => learning, :check_status => "",
        :shortfall => NaN, :chain_score => NaN, :curvature_change => nothing,
        :curvature_applied => nothing)
    # B's predicted change of every target, the noise bias of its predicted loss and its
    #   curvature correction (before and after λ_f); the threshold rule has neither.
    local value_change, noise_bias, curvature_b, applied_b, change_replicates
    function finish(decision, reason)
        terminal_info(
            "Jump step: epoch ", something(epoch, "?"), " | ", decision, " (", reason, ")",
            " | rule=", config.rule, " | R=", terminal_value(info[:radius]),
            " | Δs=", terminal_value(info[:delta_s]),
            " (latent ", terminal_value(info[:latent_delta_s]), ", chain ",
            terminal_value(info[:chain_delta_s]), ")",
            " | model loss change=", terminal_value(info[:model_change]),
            " (at C ", terminal_value(info[:model_change_at_c]), ")",
            " | median |z| at C=", terminal_value(info[:median_abs_z]),
            config.rule == :expected_loss ?
                " | expected realised gain B=$(terminal_value(info[:expected_gain])) C=$(terminal_value(info[:chain_score]))" : "",
            isempty(info[:check_status]) ? "" : " | check=$(info[:check_status])",
            config.rule == :threshold ?
                " | steering=$(join(info[:steering], "+")) | guarded=$(join(info[:guarded], "+"))" :
                " | effective weights=" * join(("$(f)=$(terminal_value(e))"
                                                for (f, e) in sort!(collect(info[:effective_weights]))), " "))
        return (; decision, reason, (key => info[key] for key in sort!(collect(keys(info))))...)
    end
    isnothing(jump.blocked) || return finish(:take_chain_end, jump.blocked)
    accepted_proposals > 0 || return finish(:take_chain_end, :chain_kept_no_step)
    legs = keys(states)
    names = param_map.active_names
    # The first-order model at A on the training frames: physical, and in the chain's
    #   latent coordinates, where the step is solved.
    physical = optimisation_targets(target_set, states, base; parameter_names=names)
    physical_fisher = named_conditional_kl_metric(states, base, names; policy=kl_policy).metric
    targets = transform_targets_to_latent(physical, param_map, initial_phi)
    fisher = transform_fisher_to_latent(physical_fisher, param_map, initial_phi)
    to_physical = phi -> latent_to_active_params(param_map, phi)
    model_loss(change) = training_values_loss(target_set, physical.values .+ change)
    regularization = proposed -> parameter_regularization_components(param_map, proposed)
    displacement_c = to_physical(final_phi) .- to_physical(initial_phi)
    info[:chain_delta_s] = fisher_rao_length(displacement_c, physical_fisher)
    n_blocks = ess_settings.replay_tss_jackknife_blocks
    model_c = physical.gradients * displacement_c
    # B = C + Δ: Δ in the latent coordinates linearised at C (L_c), with the model's values
    #   at C, the physical gradients and Fisher at A, and the bound on the whole physical
    #   displacement from A, `d_C + L_c·Δ` (the targets stay linearised at A).
    delta_c = final_phi .- initial_phi
    L_c = latent_jacobian(param_map, final_phi)
    fisher_c = transform_fisher_to_latent(physical_fisher, param_map, final_phi)
    targets_c = OptimisationTargets(
        physical.values .+ model_c, physical.gradients * L_c, physical.references,
        physical.tolerances; weights=physical.weights, labels=physical.labels,
        families=physical.families, family_weights=physical.family_weights,
        loss=physical.loss, entries=physical.entries)
    from_a(extension) = displacement_c .+ L_c * extension
    within_radius(extension) = estimated_kl(from_a(extension), physical_fisher)
    beyond_c(extension) = physical_jump_step(
        delta_c .+ extension, initial_phi, to_physical, physical.gradients, physical_fisher,
        fisher; base=delta_c, extension_fisher=fisher_c)
    # The solve's (linearised) Δs of a step beyond C.
    linearised_delta_s(step) = fisher_rao_length(from_a(step.delta .- delta_c), physical_fisher)
    # The model's change at C against the chain's reweighted change on its prediction
    #   frames, with that change's delete-block SE by leg (a split leg whose held-out frames
    #   cannot be cut into blocks takes its training frames' SE, scaled to the held-out
    #   frame count); `covered` when every family of `required` keeps a checkable target.
    final_parameters = leg_parameters(param_map, legs, final_phi)
    batch = replay_settings.candidate_batch_size
    frame_count(summaries, leg) = length(getproperty(summaries, leg).frames)
    statuses = String[]
    # The variances of `leg`'s change from `phi`'s A to `phi` on its whole archive (one
    #   reweighting of it), scaled to the `frames` they stand in for.
    function archive_variances(phi, frames, leg)
        frame_count(archive, leg) > frames || return nothing
        one = (leg,)
        candidate = candidate_replay_summaries(
            select_legs(states, one), select_legs(archive, one), select_legs(contexts, one),
            param_map, phi; candidate_parallel=replay_settings.candidate_parallel,
            candidate_batch_size=batch,
            worker_workspaces=isnothing(worker_workspaces) ? nothing :
                select_legs(worker_workspaces, one))
        variances, _ = leg_change_variances(
            states, merge(base, select_legs(archive, one)), merge(base, candidate), contexts,
            leg_parameters(param_map, legs, phi), target_set, n_blocks, leg;
            candidate_batch_size=batch)
        isnothing(variances) && return nothing
        return (; variances=variances .* (frame_count(archive, leg) / frames),
                label=:whole_archive)
    end
    function training_fallback(leg)
        frame_count(test_base, leg) < frame_count(base, leg) || return nothing
        variances, _ = leg_change_variances(states, base, train_final, contexts,
                                            final_parameters, target_set, n_blocks, leg;
                                            candidate_batch_size=batch)
        isnothing(variances) &&
            return archive_variances(final_phi, frame_count(test_base, leg), leg)
        return (; variances=variances .* (frame_count(base, leg) / frame_count(test_base, leg)),
                label=:training_frames)
    end
    function check_at_c(required)
        se = leg_change_standard_errors(states, test_base, test_final, contexts,
                                        final_parameters, target_set, n_blocks;
                                        candidate_batch_size=batch, fallback=training_fallback)
        append!(statuses, "$(leg)=$(status)" for (leg, status) in sort!(collect(se.status)))
        info[:check_status] = join(statuses, ";")
        available = isfinite.(se.standard_errors)
        covered = all(f -> any(available[i] for i in findall(==(f), physical.families)),
                      required)
        reweighted = target_set_values(target_set, states, test_final) .-
            target_set_values(target_set, states, test_base)
        return (; test_se=se.standard_errors, residuals=reweighted .- model_c, covered)
    end
    function median_z(check, model_se)
        z = filter(isfinite, check.residuals ./ hypot.(check.test_se, model_se))
        isempty(z) && return nothing
        return sample_median(abs.(z))
    end
    if config.rule == :threshold
        # Each target's noise per unit Δs along the step of all fitted targets.
        direction = optimiser_direction(targets, initial_phi, fisher,
                                        with_kl_target(settings, radius^2 / 2);
                                        regularization).delta
        direction_length = fisher_rao_length(direction, fisher)
        all(isfinite, direction) && direction_length > 0 ||
            return finish(:take_chain_end, :no_descent_direction)
        unit = direction ./ direction_length
        probe_phi = initial_phi .+ JUMP_PROBE_DELTA_S .* unit
        probe = candidate_replay_summaries(
            states, base, contexts, param_map, probe_phi;
            candidate_parallel=replay_settings.candidate_parallel,
            candidate_batch_size=replay_settings.candidate_batch_size, worker_workspaces)
        probed = leg_change_standard_errors(
            states, base, probe, contexts, leg_parameters(param_map, legs, probe_phi),
            target_set, n_blocks; candidate_batch_size=batch,
            fallback=leg -> archive_variances(probe_phi, frame_count(base, leg), leg))
        probe = nothing
        append!(statuses, "probe_$(leg)=$(status)" for (leg, status) in sort!(collect(probed.status)))
        info[:check_status] = join(statuses, ";")
        probe_se = probed.standard_errors
        all(isfinite, probe_se) || return finish(:take_chain_end, :probe_jackknife_unavailable)
        noise = probe_se ./ JUMP_PROBE_DELTA_S
        snr = family_signal_to_noise(targets.families, targets.gradients * unit, noise,
                                     targets.tolerances)
        info[:family_snr] = snr
        families = unique(targets.families)
        info[:steering] = [f for f in families if snr[f] >= config.snr_threshold]
        info[:guarded] = [f for f in families if !(snr[f] >= config.snr_threshold)]
        isempty(info[:steering]) && return finish(:take_chain_end, :no_steering_family)
        check = check_at_c(info[:steering])
        check.covered || return finish(:take_chain_end, :model_check_coverage)
        z = median_z(check, noise .* info[:chain_delta_s])
        isnothing(z) && return finish(:take_chain_end, :model_check_unavailable)
        info[:median_abs_z] = z
        z > JUMP_MODEL_CHECK_Z && return finish(:take_chain_end, :model_check_failed)
        info[:chain_delta_s] < radius || return finish(:take_chain_end, :chain_beyond_radius)
        # From C: the guarded families keep C's change and move within their noise beyond it.
        steer = [f in info[:steering] for f in targets.families]
        solved = guarded_jump_solve(targets_c, steer, noise, config.guard_margin, fisher_c,
                                    settings, radius, final_phi; regularization,
                                    constraint=within_radius)
        info[:guard_ratio] = solved.guard_ratio
        solved.converged || return finish(:take_chain_end, :guard_not_converged)
        step = beyond_c(solved.delta)
        info[:delta_s], info[:latent_delta_s] = step.delta_s, linearised_delta_s(step)
        step.accepted || return finish(:take_chain_end, :bound_saturation)
        covariances = nothing
        value_change, noise_bias = step.value_change, zeros(length(physical.values))
        curvature_b = applied_b = nothing
        change_replicates = nothing
    else
        # Each target's gradient covariance (physical, and scaled latent for the solve).
        covariances, status, replicates = target_gradient_covariances(
            states, base, target_set, names, n_blocks)
        replicate_scale = 1.0
        if isnothing(covariances) && archive !== base
            # The whole archive's, scaled to the training frames (covariance ∝ 1/N).
            whole, _, replicates = target_gradient_covariances(
                states, archive, target_set, names, n_blocks; splits=archive_splits)
            ratio = sum(leg -> frame_count(archive, leg), legs) /
                    sum(leg -> frame_count(base, leg), legs)
            replicate_scale = sqrt(ratio)
            covariances = isnothing(whole) ? nothing : [c .* ratio for c in whole]
            status = Symbol(isnothing(whole) ? "unavailable_" : "whole_archive_after_", status)
        end
        push!(statuses, "covariance=$(status)")
        info[:check_status] = join(statuses, ";")
        isnothing(covariances) &&
            return finish(:take_chain_end, :gradient_covariance_unavailable)
        L = latent_jacobian(param_map, initial_phi)
        scaled_covariances = [covariances[i] ./ physical.tolerances[i]^2
                              for i in eachindex(covariances)]
        noise_covariances = [transpose(L) * S * L for S in scaled_covariances]
        model_se(displacement) = [sqrt(max(dot(displacement, covariances[i] * displacement), 0.0))
                                  for i in eachindex(covariances)]
        # The model against the chain at C, then the held-out frames' κ observation.
        check = check_at_c(unique(physical.families))
        check.covered || return finish(:take_chain_end, :model_check_coverage)
        se_c = model_se(displacement_c)
        kappa_c = [sqrt(kappa_squared(learning, config, f)) for f in physical.families]
        # The curvature the chain measures at C: the check's residual (the reweighted change
        #   less the model's), gated by its significance. λ_f, learnt from the judged
        #   jumps, weights it; what it leaves is the model's error at C.
        t_gate = sqrt(f_distribution_quantile(JUMP_CURVATURE_CONFIDENCE, 1, max(n_blocks - 1, 1)))
        residual_se = hypot.(check.test_se, kappa_c .* se_c)
        gated_c = [isfinite(check.residuals[i]) && isfinite(residual_se[i]) && residual_se[i] > 0 ?
                       curvature_gate(check.residuals[i] / residual_se[i], t_gate) *
                       check.residuals[i] : 0.0
                   for i in eachindex(check.residuals)]
        lambda = [curvature_weight(learning, f) for f in physical.families]
        check = (; check..., residuals=check.residuals .- lambda .* gated_c)
        z = median_z(check, kappa_c .* se_c)
        isnothing(z) && return finish(:take_chain_end, :model_check_unavailable)
        info[:median_abs_z] = z
        # With learnt κ: the held-out frames chose C (best prefix), so their residuals are
        #   selected small; they count half an observation.
        config.learn_kappa && (learning = update_kappa(learning, config, kappa_observations(
            physical.families, check.residuals, check.test_se, se_c);
            weight=JUMP_HELD_OUT_KAPPA_WEIGHT))
        info[:learning] = learning
        z > JUMP_MODEL_CHECK_Z && return finish(:take_chain_end, :model_check_failed)
        kappa2 = [kappa_squared(learning, config, f) for f in physical.families]
        fresh = jump.fresh_values
        loss_fresh = training_values_loss(target_set, fresh)
        chain_s = info[:chain_delta_s]
        # A point's prediction: every target's change (the linear model's plus the weighted
        #   curvature, which grows as Δs²), the noise bias of the loss of those values (the
        #   gradients' noise, κ²·dᵀΣd by target) and the gain on A's fresh values without it.
        function predicted(linear_change, displacement, delta_s)
            curvature = chain_s > 0 ? gated_c .* (delta_s / chain_s)^2 : zero(gated_c)
            change = linear_change .+ lambda .* curvature
            variances = [kappa2[i] * max(dot(displacement, covariances[i] * displacement), 0.0)
                         for i in eachindex(covariances)]
            bias = noise_loss_bias(physical, fresh .+ change, variances)
            gain = loss_fresh - training_values_loss(target_set, fresh .+ change) + sum(bias)
            return (; change, curvature, bias, gain)
        end
        # B = C + Δ at growing radii beyond C, each solved on the expected loss (its noise
        #   term pulls noisy families back towards A); then B against C (Δ = 0), all scored
        #   by the expected realised gain (`expected_loss_decision`). The search has no
        #   largest radius: it ends when the solve no longer uses the radius or when the
        #   score fell at `JUMP_RADIUS_PATIENCE` radii in a row (the shortfall fraction
        #   grows with Δs).
        noise_covariances_c = [transpose(L_c) * S * L_c for S in scaled_covariances]
        noise_gradients_c = [transpose(L_c) * (S * displacement_c) for S in scaled_covariances]
        candidates = NamedTuple[]
        best, declines = -Inf, 0
        for k in 0:(JUMP_MAX_RADII - 1)
            R = config.min_radius * JUMP_RADIUS_RATIO^k
            R > (1 + 1e-6) * chain_s || continue
            solved = expected_loss_jump_solve(
                targets_c, noise_covariances_c, kappa2, fisher_c, settings, R, final_phi;
                regularization, constraint=within_radius, noise_gradients=noise_gradients_c)
            all(isfinite, solved.delta) || continue
            step = beyond_c(solved.delta)
            # A step that a bound's sigmoid distorts too much is left out; another radius,
            #   whose step is halved differently, may pass.
            step.accepted || continue
            prediction = predicted(step.value_change, step.displacement, step.delta_s)
            candidate = (; radius=R, step, step.delta_s, prediction.gain, prediction)
            push!(candidates, candidate)
            score = expected_realised_gain(candidate, learning)
            declines = score > best ? 0 : declines + 1
            best = max(best, score)
            declines >= JUMP_RADIUS_PATIENCE && break
            # The expected loss's own minimum is inside the radius: larger radii give it too.
            sqrt(2 * max(within_radius(solved.delta), 0.0)) < (1 - 1e-3) * R && break
        end
        isempty(candidates) && return finish(:take_chain_end, :bound_saturation)
        at_c = predicted(model_c, displacement_c, chain_s)
        choice = expected_loss_decision(
            candidates, (; gain=at_c.gain, delta_s=chain_s), learning)
        step = choice.chosen.step
        info[:radius], info[:expected_gain] = choice.chosen.radius, choice.score
        info[:chain_score] = choice.chain_score
        info[:shortfall] = expected_shortfall(learning, choice.chosen.gain, step.delta_s)
        info[:delta_s], info[:latent_delta_s] = step.delta_s, linearised_delta_s(step)
        info[:effective_weights] = family_effective_weights(
            physical, scaled_covariances, kappa2, step.displacement)
        value_change, noise_bias = choice.chosen.prediction.change, choice.chosen.prediction.bias
        curvature_b = choice.chosen.prediction.curvature
        applied_b = lambda .* curvature_b
        # The delete-block replicates of every target's predicted change at B: the
        #   gradients' deviations along the displacement, scaled by κ_f.
        centre = sum(replicates) ./ length(replicates)
        change_replicates = [(replicate_scale .* sqrt.(kappa2)) .*
                             ((G .- centre) * step.displacement) for G in replicates]
    end
    # B's model loss change against the model's own at C, and on A's fresh values.
    loss_a = model_loss(zeros(length(physical.values)))
    info[:model_change] = model_loss(step.value_change) - loss_a
    info[:model_change_at_c] = model_loss(model_c) - loss_a
    info[:chain_change] = sum(values(family_prediction.final); init=0.0) -
        sum(values(family_prediction.initial); init=0.0)
    preferred = b_over_c(config.rule, config.rule == :expected_loss ? choice : nothing,
                         info[:model_change], info[:model_change_at_c])
    preferred.jump || return finish(:take_chain_end, preferred.reason)
    # The predicted loss change at B on A's fresh values, without the noise bias.
    fresh = jump.fresh_values
    fresh_b = fresh .+ value_change
    info[:predicted_change] = training_values_loss(target_set, fresh_b) -
        training_values_loss(target_set, fresh) - sum(noise_bias)
    info[:predicted_change] < 0 ||
        return finish(:take_chain_end, :no_predicted_gain_on_fresh_values)
    phi = initial_phi .+ step.delta
    info[:phi] = phi
    info[:final_parameters] = leg_parameters(param_map, legs, phi)
    info[:charge_state] = current_charge_state(param_map, phi)
    info[:predicted_value_change] = value_change
    info[:curvature_change], info[:curvature_applied] = curvature_b, applied_b
    info[:predicted_se] = isnothing(covariances) ? nothing :
        [sqrt(max(dot(step.displacement, covariances[i] * step.displacement), 0.0))
         for i in eachindex(covariances)]
    initial_losses = monitoring_family_losses(target_set, fresh)
    final_losses = monitoring_family_losses(target_set, fresh_b)
    isnothing(final_losses) || for (i, family) in pairs(physical.families)
        haskey(final_losses, family) && (final_losses[family] -= noise_bias[i])
    end
    # The SEs of the predicted family and loss changes: the delete-block spread of the
    #   losses of the replicates' predicted values (the gradients' noise, correlated between
    #   targets as the archive has it). The threshold rule has no replicates.
    replicate_losses = isnothing(change_replicates) ? nothing :
        [monitoring_family_losses(target_set, fresh_b .+ change) for change in change_replicates]
    estimated = !isnothing(replicate_losses) && !isnothing(initial_losses) &&
        !any(isnothing, replicate_losses)
    info[:model_prediction] = (;
        initial=initial_losses, final=final_losses,
        accepted_proposals,
        change_standard_errors=Dict(
            family => estimated ?
                delete_block_standard_error([losses[family] for losses in replicate_losses]) : NaN
            for family in keys(something(initial_losses, Dict{Symbol,Float64}()))),
        loss_change_standard_error=estimated ?
            delete_block_standard_error([sum(values(losses)) for losses in replicate_losses]) : NaN,
        change_se_status=estimated ? :estimated : :not_estimated)
    return finish(:jump, :predicted_gain)
end

"""
The judgement of a pending jump (the checkpoint's `pending`: the fresh loss at A and its SE,
the predicted change at B on A's fresh values) by the fresh-loss `diagnostic` of the epoch
that sampled at B: `ρ = (L_A − L_B)/(L_A − L_pred(B))`, and the jump is rejected when
`L_B > L_A + 2·SE(L_A − L_B)` (independent archives) or B's loss is not finite (an invalid
evaluation). With `rule = :threshold`, ρ sets the next radius from `radius` (ρ > 0.75
doubles it, at most `settings.max_radius`; ρ < 0.25 or an invalid evaluation halves it, at
least `settings.min_radius`). With `rule = :expected_loss` ρ is recorded only, and a valid
evaluation updates `learning`: the shortfall fraction's (β, γ) by the realised against the
predicted gain at the jump's Δs (`update_shortfall`); with `learn_kappa`, κ_f by every
fitted target's actual against predicted change (`kappa_observations`); and λ_f by the
linear model's realised errors against the gated curvature corrections
(`update_curvature`). `pending.targets` holds A's fresh values and SEs, the predictions
and the curvature corrections at B before (`curvature_change`) and after
λ_f (`curvature_applied`); `families` are the targets' families and `diagnostic` holds B's
values and SEs.
"""
function judge_jump(settings::JumpStep, radius, pending, diagnostic; learning=nothing,
                    families=nothing)
    loss_start, loss = Float64(pending.loss_start), Float64(diagnostic.loss)
    predicted_loss = loss_start + Float64(pending.predicted_change)
    difference_se = hypot(Float64(pending.loss_start_se), Float64(diagnostic.standard_error))
    threshold = settings.rule == :threshold
    halved = threshold ? max(radius / 2, settings.min_radius) : radius
    if !isfinite(loss)
        rho, next_radius, rejected = NaN, halved, true
    else
        rho = (loss_start - loss) / (loss_start - predicted_loss)
        next_radius = !threshold ? radius : rho > 0.75 ? min(2 * radius, settings.max_radius) :
                      rho >= 0.25 ? radius : halved
        rejected = loss > loss_start + 2 * difference_se
        if !isnothing(learning)
            targets = get(pending, :targets, nothing)
            if !isnothing(targets) && !isnothing(families)
                actual = diagnostic.values .- targets.value_start
                measurement_se = hypot.(targets.se_start, diagnostic.standard_errors)
                settings.learn_kappa && (learning = update_kappa(learning, settings,
                    kappa_observations(families, actual .- targets.predicted_change,
                                       measurement_se, targets.predicted_se)))
                if hasproperty(targets, :curvature_change)
                    linear = targets.predicted_change .- targets.curvature_applied
                    learning = update_curvature(learning, families, actual .- linear,
                                                targets.curvature_change, measurement_se .^ 2)
                end
            end
            learning = update_shortfall(learning, Float64(pending.delta_s),
                                        -Float64(pending.predicted_change), loss_start - loss,
                                        difference_se)
        end
    end
    return (; rho, radius_before=Float64(radius), radius=Float64(next_radius), loss_start,
            loss, predicted_loss, difference_se, rejected, learning)
end
