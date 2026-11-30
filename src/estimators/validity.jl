using LinearAlgebra

"""Thresholds used by validated TSS replay epochs."""
struct TSSValiditySettings{T, EP}
    max_tss_standard_error_kbt::T
    fisher_min_eigenvalue_tolerance::T
    replay_tss_jackknife_blocks::Int
    ess_policy::EP
end

"""Validate and construct TSS validity settings."""
function TSSValiditySettings(; max_tss_standard_error_kbt=0.5,
                             fisher_min_eigenvalue_tolerance=1e-8,
                             replay_tss_jackknife_blocks=10,
                             ess_policy=MBARReplayESSPolicy())
    replay_tss_jackknife_blocks >= 2 ||
        throw(ArgumentError("replay_tss_jackknife_blocks must be at least 2"))
    T = promote_type(
        typeof(max_tss_standard_error_kbt),
        typeof(fisher_min_eigenvalue_tolerance),
    )
    ess_policy isa MBARReplayESSPolicy ||
        throw(ArgumentError("ess_policy must be an MBARReplayESSPolicy"))
    return TSSValiditySettings{T, typeof(ess_policy)}(
        T(max_tss_standard_error_kbt),
        T(fisher_min_eigenvalue_tolerance),
        Int(replay_tss_jackknife_blocks),
        ess_policy,
    )
end

mbar_ess_thresholds(policy::MBARReplayESSPolicy) = (
    target=policy.min_target_ess,
    target_retention=policy.min_target_retention,
    candidate=policy.min_candidate_ess,
    candidate_retention=policy.min_candidate_retention,
)

"""
Replay/TSS parity of one leg's production frames, report only (it decides nothing): the
largest difference over the states between the local replay's free energies and the
frozen TSS estimate (`max_abs_difference_kbt`), its delete-block jackknife standard error
over `n_blocks` replica-stratified blocks and the upper bound `max_abs_difference_kbt +
t × standard_error_kbt`, with `t` the two-sided 95 % Student t quantile of `n_blocks - 1`
degrees of freedom (2.262 for 10 blocks; it treats the jackknife replicates as independent,
which correlated blocks are not). `uncertainty_reason` is `:estimated`, or
why there is no standard error (`:insufficient_frames`, `:delete_block_missing_window`;
then `standard_error_kbt` and `upper_bound_kbt` are `Inf`).
"""
struct ReplayTSSDiagnostics{T}
    label::String
    max_abs_difference_kbt::T
    standard_error_kbt::T
    upper_bound_kbt::T
    n_blocks::Int
    requested_n_blocks::Int
    uncertainty_reason::Symbol
end

"""Adaptive TSS uncertainty diagnostic before production."""
struct TSSReadinessDiagnostics{T}
    label::String
    max_standard_error_kbt::T
    threshold_kbt::T
    status::Symbol
    accepted::Bool
end

"""
Effective-sample-size diagnostic of MBAR replay weights: the Kish ESS of every
required target state (`*_target_ess*`, at the limiting state) and of the
candidate (γ-weighted) frame weights, against the policy thresholds.
"""
struct ESSDiagnostics{T}
    label::String
    min_target_ess_ratio::Union{Nothing,T}
    min_target_ess::Union{Nothing,T}
    frame_count::Union{Nothing,Int}
    min_target_ess_state::Union{Nothing,Int}
    candidate_ess_ratio::Union{Nothing,T}
    candidate_ess::Union{Nothing,T}
    min_target_ess_retention::Union{Nothing,T}
    candidate_ess_retention::Union{Nothing,T}
    max_weight::Union{Nothing,T}
    min_ess_threshold::T
    retention_threshold::T
    candidate_ess_threshold::T
    candidate_retention_threshold::T
    target_accepted::Bool
    candidate_accepted::Bool
    accepted::Bool
    reason::Symbol
end

"""Eigenvalue diagnostic for the Fisher matrix used by the optimiser step."""
struct FisherValidityDiagnostics{T}
    label::String
    min_eigenvalue::T
    max_eigenvalue::T
    n_negative_eigenvalues::Int
    condition_estimate::T
    tolerance::T
    accepted::Bool
end

function tss_readiness_diagnostics(standard_errors::AbstractVector,
                                   settings::TSSValiditySettings; label="")
    threshold = Float64(settings.max_tss_standard_error_kbt)
    max_se = maximum(Float64, standard_errors)
    accepted = isfinite(max_se) && max_se <= threshold
    return TSSReadinessDiagnostics(
        String(label), max_se, threshold,
        accepted ? :accepted : :inconclusive, accepted,
    )
end

"""Estimate whether adaptive TSS has low enough free-energy uncertainty."""
function tss_readiness_diagnostics(state, settings::TSSValiditySettings; label="")
    threshold = Float64(settings.max_tss_standard_error_kbt)
    isinf(threshold) &&
        return TSSReadinessDiagnostics(String(label), NaN, threshold, :accepted, true)
    try
        uncertainty = Molly.tss_free_energy_uncertainties(state)
        return tss_readiness_diagnostics(uncertainty.standard_errors, settings; label)
    catch err
        @logmsg XISTO_VERBOSE_LEVEL "Adaptive TSS uncertainty unavailable" label exception=(err, catch_backtrace())
        return TSSReadinessDiagnostics(String(label), Inf, threshold, :inconclusive, false)
    end
end

function contiguous_blocks(n_items::Integer, n_blocks::Integer)
    n_items >= n_blocks || return nothing
    return [
        collect(fld((block - 1) * n_items, n_blocks) + 1:fld(block * n_items, n_blocks))
        for block in 1:n_blocks
    ]
end

"""Matching temporal delete-blocks within each replica."""
frame_replica_index(frame) = hasproperty(frame, :replica_index) ?
    frame.replica_index : 1

function replica_stratified_blocks(frames, n_blocks::Integer)
    replica_indices = [findall(frame -> frame_replica_index(frame) == replica, frames)
                       for replica in sort(unique(frame_replica_index.(frames)))]
    blocks = [contiguous_blocks(length(indices), n_blocks) for indices in replica_indices]
    any(isnothing, blocks) && return nothing
    return [sort!(reduce(vcat, (indices[replica_blocks[i]]
                               for (indices, replica_blocks) in
                               zip(replica_indices, blocks)); init=Int[]))
            for i in 1:n_blocks]
end

function replay_tss_interval_diagnostics(label, point, replicates)
    n_blocks = length(replicates)
    replicate_mean = sum(replicates) / n_blocks
    standard_error = sqrt((n_blocks - 1) / n_blocks *
                          sum(abs2, replicates .- replicate_mean))
    # t² of ν degrees of freedom is F(1, ν): the two-sided 95 % t quantile.
    t = sqrt(f_distribution_quantile(0.95, 1, n_blocks - 1))
    return ReplayTSSDiagnostics(
        String(label), point, standard_error, point + t * standard_error,
        n_blocks, n_blocks, :estimated)
end

"""
The report-only replay/TSS parity ([`ReplayTSSDiagnostics`](@ref)) of `summary`'s frames,
jackknifed over `settings.replay_tss_jackknife_blocks` blocks.
"""
function replay_tss_diagnostics(state, summary, settings::TSSValiditySettings; label="",
                                summary_kwargs...)
    point = Float64(summary.parity_free_energy_comparison.max_abs_difference)
    n_blocks = settings.replay_tss_jackknife_blocks
    blocks = replica_stratified_blocks(summary.frames, n_blocks)
    isnothing(blocks) && return ReplayTSSDiagnostics(
        String(label), point, Inf, Inf, 0, n_blocks, :insufficient_frames)

    replicates = Float64[]
    all_indices = collect(eachindex(summary.frames))
    for (block_i, block) in pairs(blocks)
        keep = setdiff(all_indices, block)
        missing_windows = missing_tss_replay_windows(state, summary.frames[keep])
        if !isempty(missing_windows)
            @logmsg XISTO_VERBOSE_LEVEL "Replay/TSS jackknife replicate lacks window coverage" label block=block_i missing_windows completed_blocks=length(replicates) requested_blocks=n_blocks
            return ReplayTSSDiagnostics(
                String(label), point, Inf, Inf, length(replicates), n_blocks,
                :delete_block_missing_window)
        end
        replicate = split_summary(state, summary, keep; summary_kwargs...)
        push!(replicates,
              Float64(replicate.parity_free_energy_comparison.max_abs_difference))
    end

    return replay_tss_interval_diagnostics(label, point, replicates)
end

# Exact copies of the sampler's bias reproduce its log weights to round-off: Molly computes
#   them in the high-precision float type (Float64), from the same reduced potentials, so
#   the two log weights differ only by the logsumexp's rounding, a few ulps of the largest
#   |bias - reduced potential| (about 1e-11 kT at 1e5 kT) and below 1e-9 kT in the tests.
#   The reseeded references this guards against differed by 1e-2 to 1e-1 kT. A
#   deterministic, numerical tolerance between the two.
const REPLAY_REFERENCE_TOLERANCE_KBT = 1e-6

"""
    replay_reference_consistency(state, frames; label="",
                                 tolerance=REPLAY_REFERENCE_TOLERANCE_KBT)

Check that the replay reference `state` weighs every frame's window states as the sampler
did: the largest difference, over the frames and their window states, between the
conditional log weights that the reference's window log state bias gives the frame's
recorded reduced potentials and the logs of the weights the sampler recorded (weights below
`floatmin` skipped). Above `tolerance` the window-mixture MBAR would replay the frames
against mixtures they were not drawn from: an error. Otherwise returns `(; label,
max_abs_difference_kbt, threshold_kbt, n_frames)`.
"""
function replay_reference_consistency(state, frames; label="",
                                      tolerance=REPLAY_REFERENCE_TOLERANCE_KBT)
    difference, worst = 0.0, nothing
    for frame in frames
        estimator = state.estimators[frame.active_window]
        frame.state_indices == estimator.state_indices || throw(ArgumentError(
            "a replay frame has window states $(frame.state_indices), but window " *
            "$(frame.active_window) of the reference has $(estimator.state_indices)"))
        x = Float64.(window_log_state_bias(estimator)) .- Float64.(frame.reduced_potentials)
        log_norm = stable_logsumexp(x)
        for (x_s, w_s) in zip(x, frame.weights)
            w_s >= floatmin(w_s) || continue
            d = abs(x_s - log_norm - log(Float64(w_s)))
            d > difference && ((difference, worst) = (d, frame))
        end
    end
    difference <= tolerance || error(
        "the replay reference of $(label) does not reproduce the window mixtures its " *
        "frames were sampled from: a log weight differs by $(difference) kT > " *
        "$(Float64(tolerance)) kT (window $(worst.active_window), replica " *
        "$(frame_replica_index(worst)), step $(worst.step)); its replay estimates would " *
        "be biased")
    return (; label=String(label), max_abs_difference_kbt=difference,
            threshold_kbt=Float64(tolerance), n_frames=length(frames))
end

function tss_replay_window_counts(state, frames)
    counts = zeros(Int, length(state.estimators))
    for frame in frames
        1 <= frame.active_window <= length(counts) &&
            (counts[frame.active_window] += 1)
    end
    return counts
end

missing_tss_replay_windows(state, frames) =
    findall(iszero, tss_replay_window_counts(state, frames))

function mbar_candidate_frame_weights(state, weights::MBARReplayWeights)
    gamma = typed_reported_tss_free_energy_components(
        state,
        [copy(estimator.f) for estimator in state.estimators],
    ).reported_gamma
    return vec(sum(weights.weights .* reshape(gamma, 1, :); dims=2))
end

function mbar_ess_snapshot(state, summary)
    weights = summary.weights
    weights isa MBARReplayWeights ||
        throw(ArgumentError("MBAR ESS snapshots require MBAR replay weights"))
    required = get(summary, :required_target_states, weights.target_states)
    indices = map(required) do state_i
        local_i = findfirst(==(state_i), weights.target_states)
        isnothing(local_i) &&
            throw(ArgumentError("required target state $(state_i) is absent from MBAR weights"))
        local_i
    end
    frame_weights = mbar_candidate_frame_weights(state, weights)
    return (
        target_states=Int.(required),
        target_ess=Float64[weights.ess[i] for i in indices],
        target_max_weights=Float64[maximum(@view weights.weights[:, i]) for i in indices],
        frame_count=length(weights.frame_indices),
        candidate_ess=Float64(kish_ess(frame_weights)),
        candidate_max_weight=Float64(maximum(frame_weights; init=0.0)),
    )
end

function mbar_ess_reason(target_absolute, target_retention,
                         candidate_absolute, candidate_retention)
    failures = Symbol[]
    target_absolute || push!(failures, :low_target_ess)
    target_retention || push!(failures, :target_ess_retention)
    candidate_absolute || push!(failures, :low_candidate_ess)
    candidate_retention || push!(failures, :candidate_ess_retention)
    isempty(failures) && return :sufficient_ess
    return length(failures) == 1 ? only(failures) : Symbol(join(string.(failures), "_and_"))
end

function mbar_snapshot_ess_diagnostics(snapshot, settings::TSSValiditySettings;
                                       baseline=nothing, label="")
    reference = isnothing(baseline) ? snapshot : baseline
    reference_by_state = Dict(zip(reference.target_states, reference.target_ess))
    retentions = map(zip(snapshot.target_states, snapshot.target_ess)) do (state_i, ess)
        reference_ess = get(reference_by_state, state_i, NaN)
        isfinite(reference_ess) && reference_ess > 0 ? ess / reference_ess : 0.0
    end
    policy = settings.ess_policy
    thresholds = mbar_ess_thresholds(policy)
    limiting_i = isempty(snapshot.target_ess) ? nothing : argmin(snapshot.target_ess)
    min_ess = isnothing(limiting_i) ? nothing : snapshot.target_ess[limiting_i]
    min_ratio = isnothing(min_ess) || snapshot.frame_count == 0 ?
        nothing : min_ess / snapshot.frame_count
    min_retention = isempty(retentions) ? nothing : minimum(retentions)
    candidate_retention = reference.candidate_ess > 0 ?
        snapshot.candidate_ess / reference.candidate_ess : 0.0
    target_absolute = !isempty(snapshot.target_ess) &&
        all(ess -> isfinite(ess) && ess >= thresholds.target,
            snapshot.target_ess)
    target_retention = !isempty(retentions) &&
        all(retention -> isfinite(retention) &&
            retention >= thresholds.target_retention, retentions)
    candidate_absolute = isfinite(snapshot.candidate_ess) &&
        snapshot.candidate_ess >= thresholds.candidate
    candidate_retained = isfinite(candidate_retention) &&
        candidate_retention >= thresholds.candidate_retention
    target_accepted = target_absolute && target_retention
    candidate_accepted = candidate_absolute && candidate_retained
    accepted = target_accepted && candidate_accepted
    return ESSDiagnostics(
        String(label),
        min_ratio,
        min_ess,
        snapshot.frame_count,
        isnothing(limiting_i) ? nothing : snapshot.target_states[limiting_i],
        snapshot.frame_count == 0 ? NaN : snapshot.candidate_ess / snapshot.frame_count,
        snapshot.candidate_ess,
        min_retention,
        candidate_retention,
        max(maximum(snapshot.target_max_weights; init=0.0), snapshot.candidate_max_weight),
        Float64(thresholds.target),
        Float64(thresholds.target_retention),
        Float64(thresholds.candidate),
        Float64(thresholds.candidate_retention),
        target_accepted,
        candidate_accepted,
        accepted,
        mbar_ess_reason(
            target_absolute, target_retention,
            candidate_absolute, candidate_retained),
    )
end

function mbar_ess_diagnostics(state, summary, settings::TSSValiditySettings;
                              baseline=nothing, label="")
    return mbar_snapshot_ess_diagnostics(
        mbar_ess_snapshot(state, summary), settings; baseline, label)
end

"""Summarize MBAR target and candidate effective sample size against the policy."""
function ess_diagnostics(state::TSSState, summary, settings::TSSValiditySettings;
                         baseline=nothing, label="")
    return mbar_ess_diagnostics(state, summary, settings; baseline, label)
end

ess_reason(d::ESSDiagnostics) = d.reason

"""Check whether the Fisher matrix has strongly negative eigenvalues."""
function fisher_validity_diagnostics(fisher, settings::TSSValiditySettings; label="")
    matrix = fisher isa TSSFisherEstimate ? fisher.fisher : fisher
    vals = Float64.(eigvals(Symmetric(matrix)))
    tol = Float64(settings.fisher_min_eigenvalue_tolerance)
    abs_vals = abs.(vals)
    scale = max(maximum(abs_vals), eps(Float64))
    above_floor = filter(>(tol), abs_vals)
    floor = max(isempty(above_floor) ? scale : minimum(above_floor), eps(Float64))
    n_negative = count(<(-tol), vals)
    accepted = all(isfinite, vals) && n_negative == 0
    return FisherValidityDiagnostics(
        String(label),
        minimum(vals),
        maximum(vals),
        n_negative,
        scale / floor,
        tol,
        accepted,
    )
end

function summarize_tss_gradients(state, frames, weights;
                                 observables=(;),
                                 direct_observable_gradients=(;),
                                 active_indices=nothing,
                                 params=nothing,
                                 force_field=nothing,
                                 gradient_float_type=Float64,
                                 gradient_parallel=true,
                                 gradient_batch_size=4*Threads.nthreads(),
                                 gradient_show_progress=true,
                                 n_threads=1,
                                 context=nothing,
                                 worker_contexts=nothing,
                                 replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    gradients = tss_replay_gradients(
        state,
        frames,
        weights;
        observables,
        direct_observable_gradients,
        ff=force_field,
        active_indices,
        gradient_float_type,
        params,
        n_threads=n_threads,
        gradient_parallel=gradient_parallel,
        gradient_batch_size=gradient_batch_size,
        show_progress=gradient_show_progress,
        context,
        worker_contexts,
        replay_tasks,
    )
    @logmsg XISTO_VERBOSE_LEVEL "Computed replay free-energy gradients" size=size(gradients.free_energies.gradients) n_params=length(gradients.free_energies.param_names)
    for name in keys(gradients.observables)
        observable_gradients = getproperty(gradients.observables, name)
        @logmsg XISTO_VERBOSE_LEVEL "Computed replay observable gradients" observable=name size=size(observable_gradients.gradients) n_params=length(observable_gradients.param_names)
    end
    return gradients
end

"""Compute replay free energies, observable averages, and optionally gradients."""
function summarize_tss_replay_frames(state, frames;
                                     observable_values=(;),
                                     observable_sources=(;),
                                     compute_gradients=true,
                                     method=:mbar,
                                     required_target_states=nothing,
                                     active_indices=nothing,
                                     params=nothing,
                                     parity_parallel=true,
                                     gradient_float_type=Float64,
                                     gradient_parallel=true,
                                     gradient_batch_size=4 * Threads.nthreads(),
                                     gradient_show_progress=false,
                                     physical_reduced_potentials=nothing,
                                     recompute_observables=true,
                                     gradient_observable_names=nothing,
                                     log_replay_phases=true,
                                     n_threads=1,
                                     context=nothing,
                                     worker_contexts=nothing,
                                     replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    replay_cache = frames isa TSSReplayCache ?
        frames :
        tss_replay_cache(state, frames, gradient_float_type;
                         cache_neighbors=!replay_tasks.recompute_neighbors)
    method in (:mbar, :local) ||
        throw(ArgumentError("replay method must be :mbar or :local"))
    # Local replay serves only the parity diagnostic; it has no gradients or observables.
    method == :local && (compute_gradients || !isempty(keys(observable_values))) &&
        throw(ArgumentError(
            "local replay supports neither gradients nor observables; use method=:mbar"))
    parity_fe = tss_replay_free_energies(state, replay_cache)
    needs_context = method == :mbar || compute_gradients ||
        (recompute_observables && !isempty(keys(observable_values)))
    ctx = isnothing(context) && needs_context ? selected_tss_gradient_context(
        state; active_indices, gradient_float_type) : context
    params = isnothing(params) && !isnothing(ctx) ? ctx.params : params
    # The frames at the coordinate-map values of `params` (the archive itself at the
    #   context's own), shared by the energies and the observables.
    needs_geometry = (method == :mbar && isnothing(physical_reduced_potentials)) ||
        (recompute_observables && !isempty(keys(observable_values)))
    replay_geometry = isnothing(ctx) || !needs_geometry ? replay_cache :
        mapped_replay_source(ctx, replay_cache, params)
    if method == :mbar
        weights, mbar_reference = tss_mbar_replay_weights(
            ctx,
            state,
            replay_geometry,
            params;
            physical_reduced_potentials,
            worker_contexts,
            physical_parallel=parity_parallel,
            log_phases=log_replay_phases,
        )
        replay_fe = mbar_replay_free_energies(weights)
    else
        weights = parity_fe.local_weights
        replay_fe = parity_fe
        mbar_reference = nothing
    end
    target_states = replay_fe.target_states
    required_target_states = isnothing(required_target_states) ?
        target_states : sort(unique(Int.(required_target_states)))
    all(state_i -> state_i in target_states, required_target_states) ||
        throw(ArgumentError("required target states must be present in the replay ladder"))
    values_current = if recompute_observables && !isempty(keys(observable_values))
        logged_replay_phase(:observable_replay_values, log_replay_phases) do
            # ReducedPotential requests reuse the MBAR energies of `replay_geometry`
            replay_observable_values(
                observable_values, observable_sources, ctx, replay_geometry, params;
                worker_contexts,
                physical_reduced_potentials=method == :mbar &&
                    isnothing(physical_reduced_potentials) ?
                    mbar_reference.physical_reduced_potentials : nothing)
        end
    else
        observable_values
    end
    observable_averages = logged_replay_phase(
            :observable_replay_averages, log_replay_phases) do
        NamedTuple{keys(values_current)}(map(keys(values_current)) do name
            replay_observable_averages(
                state,
                weights,
                getproperty(values_current, name);
                name,
            )
        end)
    end
    summary = (
        frames=replay_source_frames(frames),
        replay_cache=replay_cache,
        replay_method=method,
        mbar_reference,
        physical_reduced_potentials=method == :mbar ?
            mbar_reference.physical_reduced_potentials : nothing,
        params,
        active_indices,
        gradient_float_type,
        # The gradient context, reused by `split_summary` (it depends on the states only).
        context=ctx,
        required_target_states,
        weights=weights,
        replay_free_energies=replay_fe,
        # Local replay against the TSS estimate: the replay/TSS parity diagnostic
        #   (`replay_tss_diagnostics`), whatever `method` weights the summary.
        parity_free_energy_comparison=compare_tss_replay_free_energies(state, parity_fe),
        observable_sources,
        observable_values=values_current,
        observable_averages=observable_averages,
    )
    compute_gradients || return summary

    return add_tss_replay_gradients(
        state,
        summary;
        active_indices,
        params,
        gradient_float_type,
        gradient_parallel,
        gradient_batch_size,
        gradient_show_progress,
        observable_names=isnothing(gradient_observable_names) ?
            keys(values_current) : gradient_observable_names,
        log_replay_phases,
        n_threads,
        context=ctx,
        worker_contexts,
        replay_tasks,
    )
end

function add_tss_replay_gradients(state, summary;
                                  active_indices=nothing,
                                  params=nothing,
                                  observable_names=keys(summary.observable_values),
                                  gradient_float_type=Float64,
                                  gradient_parallel=true,
                                  gradient_batch_size=4 * Threads.nthreads(),
                                  gradient_show_progress=false,
                                  log_replay_phases=true,
                                  n_threads=1,
                                  context=nothing,
                                  worker_contexts=nothing,
                                  replay_tasks::ReplayTaskSettings=ReplayTaskSettings())
    names = Tuple(Symbol.(collect(observable_names)))
    observables = NamedTuple{names}(
        Tuple(getproperty(summary.observable_values, name) for name in names))
    replay_source = (:replay_cache in keys(summary) && !isnothing(summary.replay_cache)) ?
        summary.replay_cache : summary.frames
    context = isnothing(context) ? selected_tss_gradient_context(
        state;
        active_indices,
        gradient_float_type,
    ) : context
    params = isnothing(params) ? context.params : params
    # Mapped once for the direct terms and the energy rows (the identity at the context's
    #   own coordinate-map values)
    replay_source = mapped_replay_source(context, replay_source, params)
    sources = get(summary, :observable_sources, (;))
    direct_observable_gradients = logged_replay_phase(
        :direct_observable_gradients, log_replay_phases) do
        replay_observable_direct_gradients(
            observables, sources, context, replay_source, params; worker_contexts)
    end
    gradients = logged_replay_phase(:replay_energy_gradients, log_replay_phases) do
        summarize_tss_gradients(
            state,
            replay_source,
            summary.weights;
            observables,
            direct_observable_gradients,
            active_indices,
            params,
            gradient_float_type,
            gradient_parallel=gradient_parallel,
            gradient_batch_size=gradient_batch_size,
            gradient_show_progress=gradient_show_progress,
            n_threads=n_threads,
            context,
            worker_contexts,
            replay_tasks,
        )
    end
    return merge(summary, (
        gradients=gradients,
        free_energy_gradients=gradients.free_energies,
        observable_gradients=gradients.observables,
        direct_observable_gradients,
    ))
end

function split_indices(frames, mode::Symbol)
    if mode == :chronological
        length(frames) >= 2 || return nothing
        mid = length(frames) ÷ 2
        return collect(1:mid), collect((mid + 1):length(frames))
    elseif mode == :replica
        replicas = sort(unique(frame_replica_index.(frames)))
        length(replicas) >= 2 || return nothing
        first_replicas = Set(replicas[1:(length(replicas) ÷ 2)])
        first_idxs = findall(frame -> frame_replica_index(frame) in first_replicas, frames)
        second_idxs = setdiff(eachindex(frames), first_idxs)
        isempty(first_idxs) || isempty(second_idxs) ? nothing : (first_idxs, collect(second_idxs))
    elseif mode == :replica_chronological
        blocks = replica_stratified_blocks(frames, 2)
        isnothing(blocks) ? nothing : (blocks[1], blocks[2])
    else
        throw(ArgumentError("unknown split mode $(mode)"))
    end
end

function split_summary(state, summary, idxs; split_kwargs...)
    observable_values = NamedTuple{keys(summary.observable_values)}(
        map(keys(summary.observable_values)) do name
            getproperty(summary.observable_values, name)[idxs]
        end)
    replay_source = (:replay_cache in keys(summary) && !isnothing(summary.replay_cache)) ?
        subset_replay_cache(summary.replay_cache, idxs) :
        summary.frames[idxs]
    method = get(summary, :replay_method, :local)
    physical_u = if method == :mbar
        stored = get(summary, :physical_reduced_potentials, nothing)
        isnothing(stored) && throw(ArgumentError(
            "MBAR subset summaries require reusable physical reduced potentials"))
        @view stored[idxs, :]
    else
        nothing
    end
    return summarize_tss_replay_frames(
        state,
        replay_source;
        observable_values,
        observable_sources=get(summary, :observable_sources, (;)),
        compute_gradients=false,
        method,
        params=get(summary, :params, nothing),
        active_indices=get(summary, :active_indices, nothing),
        gradient_float_type=get(summary, :gradient_float_type, Float64),
        required_target_states=get(summary, :required_target_states, nothing),
        physical_reduced_potentials=physical_u,
        recompute_observables=false,
        context=get(summary, :context, nothing),
        log_replay_phases=false,
        split_kwargs...,
    )
end
