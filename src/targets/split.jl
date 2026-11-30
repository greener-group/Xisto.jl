using Unitful

export SplitCheck, SplitValidation

"""
    SplitCheck(prediction; tolerance, family=:default, weight=1.0, label=nothing, entry=1)

A split-half check: `prediction` (a target or an [`EnsembleAverage`](@ref)) evaluated on
the two chronological halves of the archives must agree within `tolerance`. It is a
validity check, not a loss term; a target's reference is ignored. Values are compared in
the unit of `tolerance` (a unitless tolerance is in the prediction's own unit). For a
target with several entries, `entry` selects one.
"""
struct SplitCheck{P,C}
    prediction::P
    entry::Int
    conversion::C
    tolerance::Float64
    family::Symbol
    weight::Float64
    label::Union{Nothing,String}
end

function SplitCheck(prediction::Union{AbstractTarget,EnsembleAverage}; tolerance,
                    family=:default, weight=1.0, label=nothing, entry::Integer=1)
    prediction_unit = split_prediction_unit(prediction, entry)
    conversion = reference_conversion(prediction_unit, tolerance)
    plain_tolerance = Float64(plain_in(value_unit(tolerance), tolerance))
    isfinite(plain_tolerance) && plain_tolerance > 0 || throw(ArgumentError(
        "split check $(something(label, "")) tolerance must be finite and positive"))
    isfinite(weight) && weight > 0 || throw(ArgumentError(
        "split check $(something(label, "")) weight must be finite and positive"))
    return SplitCheck(prediction, Int(entry), conversion, plain_tolerance, Symbol(family),
                      Float64(weight), isnothing(label) ? nothing : String(label))
end

function split_prediction_unit(a::EnsembleAverage, entry)
    isnothing(a.n_components) || throw(ArgumentError(
        "a split check needs a scalar average; $(observable_name(a.observable)) is a vector"))
    entry == 1 || throw(ArgumentError("an EnsembleAverage has one entry"))
    return a.unit
end

function split_prediction_unit(t::AbstractTarget, entry)
    entries = target_entries(t)
    1 <= entry <= length(entries) || throw(ArgumentError(
        "split check entry $(entry) of a $(nameof(typeof(t))) with $(length(entries)) entries"))
    return value_unit(entries[entry].reference)
end

"""
    SplitValidation(checks; aggregation=:per_target, threshold=1.0, significance=nothing)
    SplitValidation(targets; tolerance_scale=1.0, aggregation=:per_target, threshold=1.0,
                    significance=nothing)

The split-half checks of a problem. `aggregation=:per_target` accepts when every check
passes; `:family_rms` when each family's weighted RMS of `difference/tolerance` (its score)
is at most `threshold`. The second form makes one check per entry of each target, with
tolerance `tolerance_scale × scale` and the entry's family and weight.

With `significance = α` (in (0, 1)), a check or family fails only when its disagreement is
both larger than the tolerance and statistically significant: the halves of a stationary
archive differ by noise alone, and the test rejects only differences that noise explains
with probability below α (Bonferroni over the checks, or over the families with
`:family_rms`). The noise comes from the archive's delete-block jackknife
(`delete_block_splits`): its pseudo-values are one estimate per block, and their pooled
within-half covariance S (ν = n_blocks − 2 degrees of freedom) gives the halves'
difference covariance `Σ_d = S·4/n_blocks`. A check passes when
`|d| ≤ max(tolerance, t·SE_d)`, `t` the two-sided Student-t quantile with ν degrees of
freedom (the two-sample t test; 2.306 at α = 0.05 and 10 blocks); a family when its score
is at most `max(threshold, √(T_crit))`, `T_crit` the `1 − α` quantile of its squared score
under the noise, a scaled F(h, ν·h) (Satterthwaite for the score and for the estimated
`tr(M)`: `T_crit = tr(M)·F`, `h = tr(M)²/tr(M²)`, `M = A·Σ_d`, `A` the score's diagonal
weights `weight/tolerance²/Σweight`). One check alone gives the t rule. With few blocks the
family test is conservative for nearly independent checks and close to calibrated for
correlated ones (simulated in `test/backend_checks.jl`). `evaluate_optimisation_epoch`
computes the jackknife on every checkpoint when a significance is set; without it (too few
frames, a block missing a TSS window) the noise allowance is zero.
`significance=nothing` (default) is the tolerance-only test.
"""
struct SplitValidation{C<:SplitCheck}
    checks::Vector{C}
    aggregation::Symbol
    threshold::Float64
    significance::Union{Nothing,Float64}
end

function SplitValidation(checks::AbstractVector{<:SplitCheck}; aggregation=:per_target,
                         threshold=1.0, significance=nothing)
    aggregation in (:per_target, :family_rms) || throw(ArgumentError(
        "split aggregation must be :per_target or :family_rms"))
    isfinite(threshold) && threshold > 0 ||
        throw(ArgumentError("split threshold must be finite and positive"))
    isnothing(significance) || 0 < significance < 1 ||
        throw(ArgumentError("split significance must be in (0, 1) or nothing"))
    return SplitValidation(SplitCheck[checks...], Symbol(aggregation), Float64(threshold),
                           isnothing(significance) ? nothing : Float64(significance))
end

function SplitValidation(targets::AbstractVector{<:AbstractTarget}; tolerance_scale=1.0,
                         aggregation=:per_target, threshold=1.0, significance=nothing)
    checks = SplitCheck[]
    for t in targets, (e, entry) in pairs(target_entries(t))
        push!(checks, SplitCheck(t; entry=e, tolerance=tolerance_scale * entry.scale,
                                 family=entry.family, weight=entry.weight,
                                 label=entry.label))
    end
    return SplitValidation(checks; aggregation, threshold, significance)
end

SplitValidation(; aggregation=:per_target, threshold=1.0, significance=nothing) =
    SplitValidation(SplitCheck[]; aggregation, threshold, significance)

"""A check's default label: its target entry's label, or its average's default label."""
function split_check_default_label(check::SplitCheck, ensembles)
    check.prediction isa EnsembleAverage && return "$(ensemble_leg(ensembles,
        check.prediction.ensemble)).$(observable_name(check.prediction.observable))." *
        state_name(check.prediction)
    return entry_records(check.prediction, ensembles)[check.entry].label
end

split_check_value(check::SplitCheck{<:EnsembleAverage}, ev) =
    Float64(check.conversion(raw_average(ev, check.prediction)))
split_check_value(check::SplitCheck, ev) =
    Float64(check.conversion(target_values(check.prediction, ev)[check.entry]))

"""
Per-family split scores: the weighted RMS of the members' `difference/tolerance`, accepted
when at most `max(threshold, noise_threshold)`, the family's entry of `noise_thresholds`
(zero when absent: the tolerance-only test).
"""
function family_split_diagnostics(checks, threshold; noise_thresholds=Dict{Symbol,Float64}())
    return [begin
        members = filter(check -> check.family == family, checks)
        score = sqrt(sum(check.weight * abs2(check.normalized_difference)
                         for check in members) / sum(check.weight for check in members))
        noise_threshold = get(noise_thresholds, family, 0.0)
        (; family, score, threshold, noise_threshold,
           accepted=score <= max(threshold, noise_threshold), n_targets=length(members))
    end for family in unique(check.family for check in checks)]
end

"""
The split checks' values on the delete-block subsets `block_splits` of the whole archive
(`delete_block_splits`): `(; status, replicates)`, one row per block and one column per
check, `replicates = nothing` unless `status == :estimated` (which needs four blocks).
"""
function split_noise_replicates(policy, set, states, block_splits)
    isnothing(policy.significance) && return (; status=:not_requested, replicates=nothing)
    isnothing(block_splits) && return (; status=:not_computed, replicates=nothing)
    block_splits.status == :estimated && length(block_splits.blocks) >= 4 ||
        return (; status=block_splits.status, replicates=nothing)
    rows = map(block_splits.blocks) do block
        ev = TargetEvaluation(set, states, block.split)
        [split_check_value(check, ev) for check in policy.checks]
    end
    replicates = permutedims(reduce(hcat, rows))
    all(isfinite, replicates) || return (; status=:non_finite_replicate, replicates=nothing)
    return (; status=:estimated, replicates)
end

"""
The noise allowances of the split test (see [`SplitValidation`](@ref)), in units of the
tolerance, from the delete-block `replicates` (blocks × checks, chronological) and the
whole archive's `full_values`: per check, the standard error of the halves' difference and
`t·SE_d/tolerance`; per family, `√(T_crit)`. Zero allowances without `replicates`.
"""
function split_noise_allowances(policy, replicates, full_values)
    n_checks = length(policy.checks)
    families = unique(check.family for check in policy.checks)
    isnothing(replicates) && return (; standard_errors=fill(nothing, n_checks),
        thresholds=zeros(n_checks), family_thresholds=Dict(f => 0.0 for f in families))
    # Jackknife pseudo-values: one estimate per block. The first n÷2 blocks make the first
    #   half and the last n÷2 the second (a middle block, for odd n, is left out); their
    #   pooled within-half covariance S (ν = 2(n÷2) − 2 degrees of freedom) does not
    #   contain the halves' contrast, so the difference's covariance S·2/(n÷2) =: R'R
    #   gives an exact two-sample t test for one Gaussian check.
    n_blocks = size(replicates, 1)
    half = n_blocks ÷ 2
    pseudo = n_blocks .* permutedims(full_values) .- (n_blocks - 1) .* replicates
    centred(rows) = (block = pseudo[rows, :]; block .- sum(block; dims=1) ./ length(rows))
    dof = 2 * half - 2
    r = sqrt(2 / (half * dof)) .* vcat(centred(1:half), centred((n_blocks - half + 1):n_blocks))
    tolerances = [check.tolerance for check in policy.checks]
    standard_errors = [sqrt(sum(abs2, view(r, :, j))) for j in 1:n_checks]
    t = sqrt(f_distribution_quantile(1 - policy.significance / n_checks, 1, dof))
    thresholds = t .* standard_errors ./ tolerances
    family_thresholds = Dict{Symbol,Float64}()
    for family in families
        members = findall(check -> check.family == family, policy.checks)
        weights = [policy.checks[j].weight for j in members]
        a = weights ./ abs2.(tolerances[members]) ./ sum(weights)
        rm = r[:, members]
        trace_m = sum(a' .* abs2.(rm))
        trace_m2 = sum(abs2, rm * Diagonal(a) * rm')
        # Satterthwaite for both sides: the squared score has h = tr(M)²/tr(M²) degrees
        #   of freedom and the estimated tr(M) has ν·h. h from the estimated M (as the
        #   Greenhouse–Geisser ε) is biased low with few blocks: conservative for nearly
        #   independent checks, close to calibrated for correlated ones (the unbiased,
        #   Huynh–Feldt-type h overshoots there).
        h = trace_m > 0 ? trace_m^2 / trace_m2 : 1.0
        family_thresholds[family] = trace_m > 0 ? sqrt(trace_m * f_distribution_quantile(
            1 - policy.significance / length(families), h, dof * h)) : 0.0
    end
    return (; standard_errors, thresholds, family_thresholds)
end

"""
Evaluate the split checks of `set` on the chronological halves of every named leg. With a
`significance`, `block_splits` (the archive's `delete_block_splits`) give the noise
allowance; without them it is zero.
"""
function named_split_diagnostics(states, summaries, set::TargetSet; block_splits=nothing)
    policy = set.split
    empty = (; accepted=true, reason=:not_configured, checks=NamedTuple[],
             family_checks=NamedTuple[], aggregation=policy.aggregation,
             significance=policy.significance, noise_status=:not_computed)
    isempty(policy.checks) && return empty
    for leg in keys(states)
        state, frames = getproperty(states, leg), getproperty(summaries, leg).frames
        split = split_indices(frames, :replica_chronological)
        (isnothing(split) || any(idxs -> !isempty(
            missing_tss_replay_windows(state, frames[idxs])), split)) &&
            return merge(empty, (; accepted=false, reason=:insufficient_split_frames))
    end
    halves = map((1, 2)) do half
        NamedTuple{keys(states)}(map(keys(states)) do leg
            summary = getproperty(summaries, leg)
            split = split_indices(summary.frames, :replica_chronological)
            isnothing(split) && return nothing
            split_summary(getproperty(states, leg), summary, split[half])
        end)
    end
    any(isnothing, values(halves[1])) || any(isnothing, values(halves[2])) || begin
        first_ev, second_ev = map(half -> TargetEvaluation(set, states, half), halves)
        noise = split_noise_replicates(policy, set, states, block_splits)
        full_ev = isnothing(noise.replicates) ? nothing : TargetEvaluation(set, states, summaries)
        allowances = split_noise_allowances(policy, noise.replicates, isnothing(full_ev) ?
            nothing : [split_check_value(check, full_ev) for check in policy.checks])
        checks = [begin
            first_value = split_check_value(check, first_ev)
            second_value = split_check_value(check, second_ev)
            difference = abs(first_value - second_value)
            normalized_difference = difference / check.tolerance
            noise_threshold = allowances.thresholds[i]
            (; label, first_value, second_value, difference,
               tolerance=check.tolerance, normalized_difference,
               difference_standard_error=allowances.standard_errors[i], noise_threshold,
               family=check.family, weight=check.weight,
               accepted=normalized_difference <= max(1.0, noise_threshold))
        end for (i, (check, label)) in enumerate(zip(policy.checks, set.split_labels))]
        family_checks = policy.aggregation == :family_rms ?
            family_split_diagnostics(checks, policy.threshold;
                                     noise_thresholds=allowances.family_thresholds) :
            NamedTuple[]
        accepted = policy.aggregation == :family_rms ?
            all(check -> check.accepted, family_checks) :
            all(check -> check.accepted, checks)
        return (; accepted, reason=accepted ? :accepted : :target_disagreement,
                checks, family_checks, aggregation=policy.aggregation,
                significance=policy.significance, noise_status=noise.status)
    end
    return merge(empty, (; accepted=false, reason=:insufficient_split_frames))
end
