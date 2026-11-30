using LinearAlgebra

export EquilibrationPolicy

"""
Automated equilibration cut. `:report` computes and records the cut
but keeps every frame; `:off` skips it. A cut above `max_fraction` of a
replica's frames is only reported as "not equilibrated".

With `materiality_delta=nothing`, δ is looked up in `EQUILIBRATION_DELTA_TABLE`,
which holds only for the `alpha`, `grid_stride`, `search_fraction` and
`mintime` it was calibrated with. `observable_frame_values` maps a target family
to the per-frame scalar of its entries, a function of the per-frame value of the
target's (first) observable, which is needed when the target is not affine in
that observable (fluctuation estimators, e.g. `Dict(:dielectric => s -> s[4])`).
"""
struct EquilibrationPolicy
    mode::Symbol
    max_fraction::Float64
    grid_stride::Int
    search_fraction::Float64
    min_block_correlation_ratio::Float64
    mintime::Int
    alpha::Float64
    materiality_delta::Union{Nothing,Float64}
    observable_frame_values::Dict{Symbol,Any}
end

policy_defaults(::Type{EquilibrationPolicy}) = (;
    mode=:report, max_fraction=0.5, grid_stride=10, search_fraction=0.9,
    min_block_correlation_ratio=10.0, mintime=3, alpha=0.05, materiality_delta=nothing)

# `observable_frame_values` is an experiment hook, not a configurable setting.
function EquilibrationPolicy(; observable_frame_values=Dict{Symbol,Any}(), kwargs...)
    (; mode, max_fraction, grid_stride, search_fraction, min_block_correlation_ratio,
     mintime, alpha, materiality_delta) = policy_keyword_settings(EquilibrationPolicy, kwargs)
    mode == :apply && throw(ArgumentError(
        "equilibration mode :apply is stage 2, not implemented"))
    mode in (:report, :off) ||
        throw(ArgumentError("equilibration mode must be :report or :off"))
    0 < max_fraction <= 1 || throw(ArgumentError("max_fraction must be in (0, 1]"))
    grid_stride >= 1 || throw(ArgumentError("grid_stride must be at least 1"))
    0 <= search_fraction < 1 || throw(ArgumentError("search_fraction must be in [0, 1)"))
    isfinite(min_block_correlation_ratio) && min_block_correlation_ratio > 0 ||
        throw(ArgumentError("min_block_correlation_ratio must be positive and finite"))
    mintime >= 0 || throw(ArgumentError("mintime must be non-negative"))
    0 < alpha < 1 || throw(ArgumentError("alpha must be in (0, 1)"))
    if isnothing(materiality_delta)
        table = EQUILIBRATION_DELTA_TABLE
        (alpha, grid_stride, search_fraction, mintime) ==
            (table.alpha, table.grid_stride, table.search_fraction, table.mintime) ||
            throw(ArgumentError(
                "the equilibration δ table was calibrated for alpha=$(table.alpha), " *
                "grid_stride=$(table.grid_stride), " *
                "search_fraction=$(table.search_fraction), mintime=$(table.mintime); " *
                "set materiality_delta for these settings"))
    else
        isfinite(materiality_delta) && materiality_delta >= 0 ||
            throw(ArgumentError("materiality_delta must be finite and non-negative"))
    end
    return EquilibrationPolicy(
        mode, Float64(max_fraction), Int(grid_stride), Float64(search_fraction),
        Float64(min_block_correlation_ratio), Int(mintime), Float64(alpha),
        isnothing(materiality_delta) ? nothing : Float64(materiality_delta),
        Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(observable_frame_values)))
end

equilibration_enabled(policy) = !isnothing(policy) && policy.mode != :off

"""
Record a failed report-only equilibration detection and carry on: the report
never decides anything, so it must not abort a checkpoint. Returns `nothing`.
"""
function report_equilibration_failure(err, history_writer; epoch, phase)
    terminal_warning("Equilibration report failed (", phase, "; report-only, ignored) | ",
                     sprint(showerror, err))
    isnothing(history_writer) || record_epoch_event!(
        history_writer; epoch, event=:equilibration_report_failed,
        reason=nameof(typeof(err)), consequence=:ignored)
    return nothing
end

function equilibration_delta(policy::EquilibrationPolicy, n_series, n_over_g)
    isnothing(policy.materiality_delta) || return (;
        delta=policy.materiality_delta, delta_source=:override, delta_extrapolated=false)
    looked_up = equilibration_table_delta(n_series, n_over_g)
    return (; delta=looked_up.delta, delta_source=:table,
            delta_extrapolated=looked_up.extrapolated)
end

"""
Loss sensitivities `∂L/∂A_j` of the target entries at `values`: `loss_gradient(r, w) ./
scale` with the effective weights. `nothing` when a value is not finite.
"""
function target_loss_sensitivities(set::TargetSet, values)
    all(isfinite, values) || return nothing
    targets = monitoring_targets(set, values)
    gradient = loss_gradient(targets.loss, target_residuals(targets),
                             effective_target_weights(targets), targets.entries)
    return gradient ./ set.scales
end

monitoring_targets(set::TargetSet, values) = OptimisationTargets(
    Float64.(values), zeros(length(values), 0), set.references, set.scales;
    weights=set.weights, families=[entry.family for entry in set.entries],
    family_weights=[family_weight(set, entry.family) for entry in set.entries],
    set.loss, set.entries)

"""
Weights projecting a family's per-frame entry values onto one series: the loss
sensitivities, or `1 / scale` when they are unavailable or negligible.
"""
function equilibration_family_weights(set::TargetSet, members, sensitivities)
    scale_weights = [1 / set.scales[j] for j in members]
    isnothing(sensitivities) && return scale_weights, :tolerance
    s = sensitivities[members]
    effective = effective_target_weights(monitoring_targets(set, zeros(length(set.entries))))
    scale = sum(effective[j] / set.scales[j] for j in members)
    return norm(s) <= 1e-12 * scale ? (scale_weights, :tolerance) : (s, :sensitivity)
end

"""Per-frame values of a request in `archives[leg]`, or `nothing` if it has none."""
function archive_request_values(set::TargetSet, archives, a::EnsembleAverage)
    leg = ensemble_leg(set.ensembles, a.ensemble)
    haskey(archives, leg) || return nothing
    return get(getproperty(archives, leg).observable_values, request_name(set, leg, a), nothing)
end

"""
Per-frame series of entry `j` on `leg` (one value per frame of `archives[leg]`), or
`nothing` when the entry is not observed on this leg or its values are not available.
An average's series is its converted per-frame component; a derived target's is `f` with
its first input per frame and the other inputs at their archive means. A family in
`policy.observable_frame_values` maps the first input's per-frame value instead.
"""
function entry_frame_series(set::TargetSet, j, leg, archives, policy)
    entry = set.entries[j]
    return entry_frame_series(set.targets[entry.target], entry, set, leg, archives,
                              get(policy.observable_frame_values, entry.family, nothing))
end

entry_frame_series(t, entry, set, leg, archives, frame_value) = nothing

function entry_frame_series(t::AverageTarget, entry, set, leg, archives, frame_value)
    n = something(t.n_components, 1)
    a = t.averages[div(entry.component - 1, n) + 1]
    ensemble_leg(set.ensembles, a.ensemble) == leg || return nothing
    values = archive_request_values(set, archives, a)
    isnothing(values) && return nothing
    isnothing(frame_value) || return [Float64(frame_value(plain_in(a.unit, v))) for v in values]
    c = rem(entry.component - 1, n) + 1
    return [Float64(entry_components(t.conversion(v), t.n_components)[c]) for v in values]
end

function entry_frame_series(t::DerivedTarget, entry, set, leg, archives, frame_value)
    a = first(t.inputs)
    ensemble_leg(set.ensembles, a.ensemble) == leg || return nothing
    values = archive_request_values(set, archives, a)
    isnothing(values) && return nothing
    isnothing(frame_value) || return [Float64(frame_value(plain_in(a.unit, v))) for v in values]
    others = map(Base.tail(t.inputs)) do input
        series = archive_request_values(set, archives, input)
        isnothing(series) ? nothing : sum(plain_in(input.unit, v) for v in series) / length(series)
    end
    any(isnothing, others) && return nothing
    return [derived_values(t, t.f(plain_in(a.unit, v), others...))[entry.component]
            for v in values]
end

"""Subtract from each frame the mean over the frames sampled in the same state."""
function centre_by_state(values, states)
    centred = copy(values)
    for state in unique(states)
        indices = findall(==(state), states)
        centred[indices] .-= sum(values[indices]) / length(indices)
    end
    return centred
end

"""MD time between logged frames, in ns, or `nothing` when it cannot be read."""
function frame_interval_ns(state, frames)
    integrator = first(state.state_space.thermo_states).integrator
    hasproperty(integrator, :dt) && integrator.dt isa Unitful.Quantity || return nothing
    replica = frame_replica_index(first(frames))
    steps = sort([frame.step for frame in frames if frame_replica_index(frame) == replica])
    length(steps) >= 2 || return nothing
    return Float64(ustrip(u"ns", minimum(diff(steps)) * integrator.dt))
end

"""
Equilibration report for one leg's archive (`frames` and per-frame
`observable_values` by request), per replica. Each replica's series, in time order, are
one per target family with entries observed on this leg (the sensitivity-weighted sum of
its entries' per-frame values) and the active-state reduced potential, each centred per
sampled state. Report only: no frame is removed.
"""
function equilibration_leg_report(state, archives, set::TargetSet, leg,
                                  policy::EquilibrationPolicy;
                                  sensitivities=nothing, reliability_blocks=nothing)
    archive = getproperty(archives, leg)
    series_by_entry = Dict{Int,Vector{Float64}}()
    for j in eachindex(set.entries)
        series = entry_frame_series(set, j, leg, archives, policy)
        isnothing(series) || (series_by_entry[j] = series)
    end
    leg_members = sort!(collect(keys(series_by_entry)))
    families = unique(set.entries[j].family for j in leg_members)
    interval_ns = frame_interval_ns(state, archive.frames)
    replicas = sort(unique(frame_replica_index.(archive.frames)))
    return map(replicas) do replica
        indices = findall(frame -> frame_replica_index(frame) == replica, archive.frames)
        indices = indices[sortperm([archive.frames[i].step for i in indices])]
        frames = archive.frames[indices]
        states = [frame.active_state for frame in frames]
        series = NamedTuple[]
        for family in families
            members = [j for j in leg_members if set.entries[j].family == family]
            weights, weighting = equilibration_family_weights(set, members, sensitivities)
            values = zeros(length(indices))
            for (weight, j) in zip(weights, members)
                values .+= weight .* series_by_entry[j][indices]
            end
            push!(series, (; series="observable_$(family)", series_type=:observable,
                             family, weighting, values=centre_by_state(values, states)))
        end
        reduced = [Float64(frame.reduced_potentials[
                       findfirst(==(frame.active_state), frame.state_indices)])
                   for frame in frames]
        push!(series, (; series="reduced_potential", series_type=:reduced_potential,
                         family=nothing, weighting=nothing,
                         values=centre_by_state(reduced, states)))

        cuts = [equilibration_cut(entry.values; policy.grid_stride,
                                  policy.search_fraction, policy.mintime)
                for entry in series]
        n_frames = length(frames)
        # The table is keyed on this same measured statistic: second-half g is
        # unaffected by an early transient and not selected by the cut search.
        delta = equilibration_delta(
            policy, length(cuts), minimum(n_frames / cut.g_late for cut in cuts))
        combined = combine_equilibration_cuts(cuts, delta.delta, policy.max_fraction)
        # Report mode keeps every frame, so the jackknife blocks span the full archive.
        block_frames = isnothing(reliability_blocks) ? nothing :
            n_frames / reliability_blocks
        to_ns(t0) = isnothing(interval_ns) ? nothing : t0 * interval_ns
        rows = [merge(cut, (; entry.series, entry.series_type, entry.family,
                              entry.weighting, fraction=cut.t0 / n_frames,
                              t0_ns=to_ns(cut.t0), material=combined.material[i],
                              controls_cut=combined.controlling == i, block_frames,
                              block_to_g_ratio=isnothing(block_frames) ? nothing :
                                  block_frames / cut.g_full))
                for (i, (entry, cut)) in enumerate(zip(series, cuts))]
        (; leg, replica, n_frames, t0=combined.t0, fraction=combined.fraction,
           t0_ns=to_ns(combined.t0),
           controlling_series=isnothing(combined.controlling) ? nothing :
               series[combined.controlling].series,
           delta..., combined.would_be_not_equilibrated, block_frames,
           series=rows)
    end
end

"""
Equilibration report over every leg of `archives` (each with `frames`
and `observable_values` by request). `targets` is a `TargetSet`. With `target_values` (every entry, in order), family series
use loss-sensitivity weighting; otherwise `1 / scale`.
"""
function equilibration_report(states::NamedTuple, archives::NamedTuple, set::TargetSet,
                              policy::EquilibrationPolicy;
                              target_values=nothing, reliability_blocks=nothing)
    sensitivities = isnothing(target_values) ? nothing :
        target_loss_sensitivities(set, target_values)
    replicas = reduce(vcat, (
        equilibration_leg_report(
            getproperty(states, leg), archives, set, leg, policy;
            sensitivities, reliability_blocks)
        for leg in keys(archives)); init=NamedTuple[])
    return (; policy.mode, policy.min_block_correlation_ratio, replicas)
end

# Automated equilibration detection (Chodera 2016). The cut is reported only; no frames
# are removed.

# Rounding in the mean leaves a constant series with a variance of order
# (eps * |a|)^2 rather than zero; a variance at that level counts as zero.
negligible_series_variance(σ2, scale) = sqrt(max(σ2, 0.0)) <= 1e3 * eps(Float64) * scale

"""
    equilibration_cut(a; grid_stride=10, search_fraction=0.9, mintime=3)

Cut `t0` (frames discarded from the start of `a`) that maximises
`Neff(t0) = (N - t0) / g(t0)`, where `g(t0)` is the statistical inefficiency of
`a[t0+1:N]` (Chodera 2016, `detectEquilibration`). Candidates are
`0:grid_stride:floor(search_fraction * N)`; ties keep the earliest cut.

Every candidate uses prefix sums of the lag products of the globally centred
series, so the whole search costs about one pass per sampled lag.
`anticorrelation_flag` marks a lag-1 autocorrelation of the kept frames below
`-3 / sqrt(N - t0)`, for which stopping at the first zero crossing is unsafe.
`g_late` is the statistical inefficiency of the second half of `a`: unaffected by
an early transient and not chosen by the cut search, it keys the δ look-up.
"""
function equilibration_cut(a::AbstractVector{<:Real};
                           grid_stride=10, search_fraction=0.9, mintime=3)
    N = length(a)
    N >= 1 || throw(ArgumentError("equilibration detection needs at least one frame"))
    scale = maximum(abs, a)
    b = Float64.(a) .- sum(a) / N
    # sums[k + 1] = sum(b[1:k]); the same layout for squares and lag products.
    sums = pushfirst!(cumsum(b), 0.0)
    squares = pushfirst!(cumsum(abs2.(b)), 0.0)
    lag_products = Vector{Float64}[]
    function products(i)
        while length(lag_products) < i
            t = 1 + length(lag_products) * (length(lag_products) + 1) ÷ 2
            push!(lag_products, pushfirst!(
                cumsum(view(b, 1:(N - t)) .* view(b, (1 + t):N)), 0.0))
        end
        return lag_products[i]
    end
    # Statistical inefficiency and lag-1 autocorrelation of b[s:N].
    function suffix_statistics(s)
        M = N - s + 1
        μ = (sums[N + 1] - sums[s]) / M
        σ2 = (squares[N + 1] - squares[s]) / M - μ^2
        negligible_series_variance(σ2, scale) && return (g=1.0, lag1=0.0)
        g, lag1, i = 1.0, 0.0, 1
        while true
            # The i-th sampled lag; the gap to the next one is i.
            t = 1 + i * (i - 1) ÷ 2
            t < M - 1 || break
            P = products(i)
            cross = P[N - t + 1] - P[s]
            head = sums[N - t + 1] - sums[s]
            tail = sums[N + 1] - sums[s + t]
            C = (cross - μ * (head + tail) + (M - t) * μ^2) / ((M - t) * σ2)
            i == 1 && (lag1 = C)
            C <= 0 && t > mintime && break
            g += 2C * (1 - t / M) * i
            i += 1
        end
        return (g=max(g, 1.0), lag1)
    end

    full = suffix_statistics(1)
    best_t0, best = 0, full
    best_neff = N / full.g
    for t0 in grid_stride:grid_stride:floor(Int, search_fraction * N)
        t0 < N || break
        candidate = suffix_statistics(t0 + 1)
        neff = (N - t0) / candidate.g
        if neff > best_neff
            best_t0, best, best_neff = t0, candidate, neff
        end
    end
    neff_0 = N / full.g
    g_late = N >= 4 ? suffix_statistics(N ÷ 2 + 1).g : full.g
    return (; n_frames=N, t0=best_t0, g_full=full.g, g_kept=best.g, g_late,
            neff_0, neff_t0=best_neff, neff_gain=best_neff / neff_0,
            lag1_correlation=best.lag1,
            anticorrelation_flag=best.lag1 < -3 / sqrt(N - best_t0))
end

"""A series' cut counts only when it raises `Neff` by at least the factor `1 + delta`."""
material_equilibration_cut(cut, delta) =
    cut.t0 > 0 && cut.neff_t0 >= (1 + delta) * cut.neff_0

"""
Materiality thresholds δ for stationary data, calibrated offline by simulation. The columns are keyed on the
*measured* statistic used at run time, `r = min over series of N / g_late`
(`g_late` from `equilibration_cut`), not on the true g: draws from stationary
AR(1) series over a grid of true g are pooled and binned by `log10(r)` into
`[x_j, x_j + step)`. `delta[i, j]` is the smallest δ for which `n_series[i]`
series in that bin give any material non-zero cut with probability at most
`alpha`, for the listed search settings. Monotonised: non-decreasing down each
column and non-increasing along each row. The raw δ rises slightly again in the
open last bin (nearly white noise), so monotonising raises some high-`N/g` cells
(by up to 0.16): conservative, i.e. fewer detections there, never more false cuts.
"""
const EQUILIBRATION_DELTA_TABLE = (;
    alpha=0.05, grid_stride=10, search_fraction=0.9, mintime=3,
    n_series=1:12, log10_n_over_g=1.0:0.25:3.5,
    delta=[
        1.1712 1.1712 0.9072 0.4215 0.2290 0.1297 0.0821 0.0587 0.0377 0.0367 0.0301;
        1.6566 1.4483 0.9072 0.5334 0.3504 0.2067 0.1535 0.1324 0.0925 0.0925 0.0925;
        1.9648 1.4740 0.9352 0.5987 0.4055 0.2549 0.1966 0.1559 0.1388 0.1388 0.1388;
        2.1407 1.5127 0.9662 0.6579 0.4384 0.2988 0.2159 0.1746 0.1742 0.1742 0.1742;
        2.2065 1.5127 1.0287 0.6973 0.4682 0.3334 0.2467 0.2058 0.2058 0.2058 0.2058;
        2.3133 1.5578 1.0592 0.7039 0.5086 0.3573 0.2729 0.2347 0.2347 0.2347 0.2347;
        2.3697 1.5916 1.0914 0.7347 0.5329 0.3705 0.2866 0.2565 0.2565 0.2565 0.2565;
        2.4400 1.7068 1.1100 0.7474 0.5503 0.3911 0.3002 0.2717 0.2717 0.2717 0.2717;
        2.4571 1.7068 1.1337 0.7512 0.5754 0.4004 0.3106 0.2971 0.2971 0.2971 0.2971;
        2.4664 1.7181 1.1542 0.7790 0.6133 0.4117 0.3241 0.3118 0.3118 0.3118 0.3118;
        2.4762 1.7516 1.1891 0.7914 0.6319 0.4261 0.3365 0.3365 0.3365 0.3365 0.3365;
        2.5268 1.7906 1.2018 0.8382 0.6334 0.4337 0.3633 0.3633 0.3633 0.3633 0.3633
    ],
)

"""
Materiality threshold for `n_series` series whose smallest `N/g` is `n_over_g`.

The series count is rounded up to the next table row and `log10(N/g)` down to
the next column; since δ grows with the series count and falls with `N/g`,
both roundings give the larger δ. Outside the table the nearest edge is used.
`extrapolated` is set only where that edge is not conservative: more series than
the last row, or `N/g` below the first column. Above the last column δ is
nearly flat, so clamping there is harmless and not flagged.
"""
function equilibration_table_delta(n_series, n_over_g; table=EQUILIBRATION_DELTA_TABLE)
    rows, columns = table.n_series, table.log10_n_over_g
    row = something(findfirst(>=(n_series), rows), lastindex(rows))
    x = log10(n_over_g)
    tolerance = 1e-9
    column = something(findlast(<=(x + tolerance), columns), firstindex(columns))
    extrapolated = n_series > last(rows) || x < first(columns) - tolerance
    return (; delta=table.delta[row, column], extrapolated)
end

"""
Combine the per-series cuts of one replica: only material cuts count and the
latest one sets the replica cut, naming its series as the controlling one.
"""
function combine_equilibration_cuts(cuts, delta, max_fraction)
    material = [material_equilibration_cut(cut, delta) for cut in cuts]
    counted = [is_material ? cut.t0 : 0 for (cut, is_material) in zip(cuts, material)]
    t0 = maximum(counted; init=0)
    n_frames = maximum((cut.n_frames for cut in cuts); init=0)
    return (; t0, material, n_frames,
            controlling=t0 > 0 ? findfirst(==(t0), counted) : nothing,
            fraction=n_frames > 0 ? t0 / n_frames : 0.0,
            would_be_not_equilibrated=t0 > max_fraction * n_frames)
end
