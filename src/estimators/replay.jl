using Molly
using LinearAlgebra
using Unitful

struct LocalReplayWeights{T, I}
    window::Int
    target_states::Vector{I}
    frame_indices::Vector{Int}
    log_weights::Matrix{T}
    weights::Matrix{T}
    ess::Vector{T}
end

struct TSSReplayFreeEnergies{T, I}
    target_states::Vector{I}
    local_free_energies::Vector{Vector{T}}
    free_energies::Vector{T}
    reference_state::I
    components::NamedTuple
    local_weights::Vector{LocalReplayWeights{T, I}}
    local_max_abs_differences::Vector{T}
end

struct TSSReplayFreeEnergyComparison{T, I}
    target_states::Vector{I}
    replay_free_energies::Vector{T}
    tss_free_energies::Vector{T}
    differences::Vector{T}
    max_abs_difference::T
end

struct ReplayObservableAverages{T, I}
    name::Symbol
    target_states::Vector{I}
    local_averages::Vector{Vector{T}}
    averages::Vector{T}
end

struct WindowMBARReference{T}
    physical_reduced_potentials::Matrix{T}
    window_reduced_potentials::Matrix{T}
    frame_windows::Vector{Int}
    window_counts::Vector{Int}
    shifts::Vector{T}
    window_free_energies::Vector{T}
    log_counts::Vector{T}
    log_denominators::Vector{T}
    sampled_weights::Matrix{T}
    overlap::Matrix{T}
    overlap_components::Vector{Vector{Int}}
    convergence_residual::T
end

struct MBARReplayWeights{T, I, R}
    window::Int
    target_states::Vector{I}
    frame_indices::Vector{Int}
    log_weights::Matrix{T}
    weights::Matrix{T}
    free_energies::Vector{T}
    ess::Vector{T}
    window_weight_mass::Matrix{T}
    reference::R
end

"""Candidate-to-reference empirical KL for every MBAR target state."""
function mbar_weight_kl_diagnostics(reference::MBARReplayWeights,
                                    candidate::MBARReplayWeights)
    reference.target_states == candidate.target_states ||
        throw(ArgumentError("candidate and reference MBAR target states differ"))
    reference.frame_indices == candidate.frame_indices ||
        throw(ArgumentError("candidate and reference MBAR frames differ"))
    size(reference.weights) == size(candidate.weights) ||
        throw(DimensionMismatch("candidate and reference MBAR weights differ in size"))
    values = [begin
        q = @view candidate.weights[:, state_i]
        log_q = @view candidate.log_weights[:, state_i]
        log_p = @view reference.log_weights[:, state_i]
        sum(q .* (log_q .- log_p))
    end for state_i in axes(candidate.weights, 2)]
    index = argmax(values)
    return (; maximum=values[index], state=candidate.target_states[index], values)
end

struct MBARReplayFreeEnergies{T, I, W}
    target_states::Vector{I}
    free_energies::Vector{T}
    reference_state::I
    weights::W
end

function stable_logsumexp(xs)
    m = maximum(xs)
    isfinite(m) || return m
    return m + log(sum(exp.(xs .- m)))
end

function normalize_log_weights(logw::AbstractMatrix)
    weights = similar(logw)
    for j in axes(logw, 2)
        logz = stable_logsumexp(@view logw[:, j])
        weights[:, j] .= exp.(@view(logw[:, j]) .- logz)
    end
    return weights
end

kish_ess(weights::AbstractVector) = inv(sum(abs2, weights))

function overlap_components(overlap::AbstractMatrix)
    size(overlap, 1) == size(overlap, 2) ||
        throw(DimensionMismatch("MBAR overlap matrix must be square"))
    remaining = Set(axes(overlap, 1))
    components = Vector{Int}[]
    while !isempty(remaining)
        component = Int[]
        frontier = [minimum(remaining)]
        while !isempty(frontier)
            node = pop!(frontier)
            node in remaining || continue
            delete!(remaining, node)
            push!(component, node)
            append!(frontier, (
                neighbor for neighbor in remaining
                if overlap[node, neighbor] > 0 || overlap[neighbor, node] > 0
            ))
        end
        push!(components, sort(component))
    end
    return components
end

function tss_window_mixture_reduced_potentials(state, physical_u::AbstractMatrix)
    size(physical_u, 2) == n_states(state.state_space) ||
        throw(DimensionMismatch("physical reduced potentials must contain every TSS state"))
    T = eltype(physical_u)
    window_u = Matrix{T}(undef, size(physical_u, 1), length(state.estimators))
    for (window_i, estimator) in pairs(state.estimators)
        offsets = T.(window_log_state_bias(estimator))
        for frame_i in axes(physical_u, 1)
            window_u[frame_i, window_i] = -stable_logsumexp(
                offsets .- (@view physical_u[frame_i, estimator.state_indices]),
            )
        end
    end
    return window_u
end

function solve_window_mbar_reference(state, frames, physical_u::AbstractMatrix;
                                     residual_tolerance=1e-8)
    isempty(frames) && throw(ArgumentError("cannot solve MBAR from an empty archive"))
    n_windows = length(state.estimators)
    frame_windows = Int[frame.active_window for frame in frames]
    all(window -> 1 <= window <= n_windows, frame_windows) ||
        throw(ArgumentError("replay archive contains an invalid active window"))
    window_counts = [count(==(window), frame_windows) for window in 1:n_windows]
    all(>(0), window_counts) ||
        throw(ArgumentError("every TSS window must have frames for window-mixture MBAR"))

    window_u = tss_window_mixture_reduced_potentials(state, physical_u)
    shifts = vec(minimum(window_u; dims=2))
    shifted_u = window_u .- shifts
    # Molly's Newton solver stops when every window's weights are normalised to
    #   `residual_tolerance`; the self-consistent iteration needs thousands of iterations on
    #   a long ladder and its relative stopping rule can stop before that.
    f, log_counts = Molly.iterate_mbar(shifted_u, frame_windows, window_counts;
                                       method=:newton, atol=residual_tolerance)
    sampled_weights, _, log_denominators = Molly.mbar_weights(
        shifted_u,
        @view(physical_u[:, 1]),
        f,
        window_counts,
        log_counts;
        shifts,
        check=true,
    )
    residual = maximum(abs, vec(sum(sampled_weights; dims=1)) .- 1)
    residual <= residual_tolerance || throw(ErrorException(
        "window-mixture MBAR did not converge: normalization residual $(residual) " *
        "exceeds $(residual_tolerance)",
    ))
    overlap = sampled_weights' * sampled_weights * Diagonal(window_counts)
    components = overlap_components(overlap)
    length(components) == 1 || throw(ErrorException(
        "window-mixture MBAR overlap graph is disconnected: $(components)",
    ))
    return WindowMBARReference(
        Matrix(physical_u),
        window_u,
        frame_windows,
        window_counts,
        shifts,
        f,
        log_counts,
        log_denominators,
        sampled_weights,
        Matrix(overlap),
        components,
        residual,
    )
end

function mbar_target_weights(reference::WindowMBARReference,
                             target_u::AbstractMatrix)
    size(target_u, 1) == length(reference.frame_windows) ||
        throw(DimensionMismatch("target reduced potentials must have one row per frame"))
    all(isfinite, target_u) ||
        throw(DomainError(target_u, "target reduced potentials must be finite"))
    T = promote_type(eltype(reference.log_denominators), eltype(target_u))
    log_weights = Matrix{T}(undef, size(target_u))
    weights = similar(log_weights)
    free_energies = Vector{T}(undef, size(target_u, 2))
    for state_i in axes(target_u, 2)
        @views log_weights[:, state_i] .=
            .-(target_u[:, state_i] .- reference.shifts) .-
            reference.log_denominators
        logz = stable_logsumexp(@view log_weights[:, state_i])
        free_energies[state_i] = -logz
        @views begin
            log_weights[:, state_i] .-= logz
            weights[:, state_i] .= exp.(log_weights[:, state_i])
        end
    end
    ess = [kish_ess(@view weights[:, state_i]) for state_i in axes(weights, 2)]
    window_mass = zeros(T, length(reference.window_counts), size(weights, 2))
    for frame_i in axes(weights, 1)
        @views window_mass[reference.frame_windows[frame_i], :] .+= weights[frame_i, :]
    end
    return MBARReplayWeights(
        0,
        collect(axes(target_u, 2)),
        collect(axes(target_u, 1)),
        log_weights,
        weights,
        free_energies,
        ess,
        window_mass,
        reference,
    )
end

function mbar_replay_free_energies(weights::MBARReplayWeights; reference_state=1)
    ref_i = findfirst(==(reference_state), weights.target_states)
    isnothing(ref_i) &&
        throw(ArgumentError("reference state $(reference_state) is not an MBAR target"))
    free_energies = weights.free_energies .- weights.free_energies[ref_i]
    return MBARReplayFreeEnergies(
        weights.target_states,
        free_energies,
        reference_state,
        weights,
    )
end

function replay_log_weight_row!(logw::AbstractMatrix, local_frame_i::Integer, frame,
                                target_states)
    FT = eltype(logw)
    frame.state_indices == target_states ||
        error("replay frame has states $(frame.state_indices), expected $(target_states)")
    reduced_potentials = FT.(frame.reduced_potentials)
    log_den = FT(frame.log_den)
    for local_state in eachindex(target_states)
        logw[local_frame_i, local_state] = -reduced_potentials[local_state] - log_den
    end
    return logw
end

function tss_replay_weights(state, frames)
    isempty(frames) && error("cannot compute replay weights from an empty archive")
    return [
        tss_local_replay_weights(state, frames, window_i)
        for window_i in eachindex(state.estimators)
    ]
end

function tss_local_replay_weights(state, frames, window_i::Integer; frame_indices=nothing)
    estimator = state.estimators[window_i]
    target_states = estimator.state_indices
    frame_indices = isnothing(frame_indices) ?
        findall(frame -> frame.active_window == window_i, frames) :
        frame_indices
    isempty(frame_indices) && error("no replay frames were recorded in TSS window $(window_i)")

    logw = Matrix{eltype(estimator.f)}(undef, length(frame_indices), length(target_states))
    for (local_frame_i, frame_i) in pairs(frame_indices)
        replay_log_weight_row!(logw, local_frame_i, frames[frame_i], target_states)
    end

    weights = normalize_log_weights(logw)
    ess = [kish_ess(@view weights[:, j]) for j in axes(weights, 2)]
    return LocalReplayWeights(window_i, target_states, frame_indices, logw, weights, ess)
end

function local_replay_free_energies(weights::LocalReplayWeights)
    return [-stable_logsumexp(@view weights.log_weights[:, j]) for j in axes(weights.log_weights, 2)]
end

function local_free_energy_difference(estimator, replay_f)
    T = eltype(replay_f)
    replay_gauged = replay_f .- first(replay_f)
    estimator_f = T.(estimator.f)
    estimator_gauged = estimator_f .- first(estimator_f)
    return maximum(abs, replay_gauged .- estimator_gauged)
end

function validate_local_free_energies(state, local_f_by_window)
    length(local_f_by_window) == length(state.estimators) ||
        throw(ArgumentError("local_f_by_window must match the number of TSS windows."))
    for (window_i, estimator) in enumerate(state.estimators)
        local_f = local_f_by_window[window_i]
        length(local_f) == length(estimator.state_indices) ||
            throw(ArgumentError("local free-energy vector for TSS window $(window_i) has length $(length(local_f)); expected $(length(estimator.state_indices))."))
        all(isfinite, local_f) ||
            throw(ArgumentError("local free-energy vector for TSS window $(window_i) contains non-finite values."))
    end
    return local_f_by_window
end

function typed_windowed_local_average_free_energies(state, local_f_by_window, ::Type{T}) where {T <: AbstractFloat}
    validate_local_free_energies(state, local_f_by_window)
    K = n_states(state.state_space)
    values = zeros(T, K)
    counts = zeros(Int, K)
    for (window_i, estimator) in enumerate(state.estimators)
        for global_state in state.windows[window_i].state_indices
            local_state = window_local_index(estimator, global_state)
            values[global_state] += local_f_by_window[window_i][local_state]
            counts[global_state] += 1
        end
    end
    for state_i in 1:K
        counts[state_i] > 0 ||
            throw(ArgumentError("state $(state_i) has no local TSS free-energy estimates."))
        values[state_i] /= T(counts[state_i])
    end
    values .-= values[1]
    return values
end

function gauge_window_offsets!(offsets::AbstractVector{T}, probs::AbstractVector{T}) where {T}
    weight = sum(probs)
    weight > zero(T) || return offsets
    offsets .-= sum(probs .* offsets) / weight
    return offsets
end

function typed_reported_tss_free_energy_components(state, local_f_by_window; visited_only=false)
    T = eltype(first(local_f_by_window))
    validate_local_free_energies(state, local_f_by_window)
    n_windows = length(state.windows)
    reported_window_probs = typed_window_probability_components(state, T; visited_only)

    K = n_states(state.state_space)
    reported_gamma = zeros(T, K)
    for (window_j, estimator) in enumerate(state.estimators)
        p_j = reported_window_probs[window_j]
        p_j > zero(T) || continue
        for local_state in eachindex(estimator.state_indices)
            global_state = estimator.state_indices[local_state]
            reported_gamma[global_state] += p_j * T(estimator.gamma[local_state])
        end
    end
    reported_total = sum(reported_gamma)
    if !(isfinite(reported_total) && reported_total > zero(T))
        throw(ArgumentError("TSS reported rung density has invalid total $(reported_total)."))
    end
    reported_gamma ./= reported_total

    active_windows = findall(>(zero(T)), reported_window_probs)
    isempty(active_windows) &&
        throw(ArgumentError("no TSS windows are available for reported free-energy estimation."))

    global_weighted_f = zeros(T, K)
    for global_state in 1:K
        gamma_tss = reported_gamma[global_state]
        gamma_tss > zero(T) || continue
        for window_j in state.state_to_windows[global_state]
            p_j = reported_window_probs[window_j]
            p_j > zero(T) || continue
            estimator = state.estimators[window_j]
            local_state = window_local_index(estimator, global_state)
            global_weighted_f[global_state] +=
                p_j * T(estimator.gamma[local_state]) *
                local_f_by_window[window_j][local_state] / gamma_tss
        end
    end

    n_active = length(active_windows)
    transition = zeros(T, n_active, n_active)
    rhs = zeros(T, n_active)
    for (local_i, window_i) in enumerate(active_windows)
        estimator_i = state.estimators[window_i]
        for global_state in state.windows[window_i].state_indices
            gamma_tss = reported_gamma[global_state]
            gamma_tss > zero(T) || continue
            local_i_state = window_local_index(estimator_i, global_state)
            gamma_i = T(estimator_i.gamma[local_i_state])
            rhs[local_i] += gamma_i *
                            (local_f_by_window[window_i][local_i_state] -
                             global_weighted_f[global_state])
            for (local_j, window_j) in enumerate(active_windows)
                window_j in state.state_to_windows[global_state] || continue
                estimator_j = state.estimators[window_j]
                local_j_state = window_local_index(estimator_j, global_state)
                transition[local_i, local_j] +=
                    gamma_i * reported_window_probs[window_j] *
                    T(estimator_j.gamma[local_j_state]) / gamma_tss
            end
        end
    end

    A = Matrix{T}(I, n_active, n_active) - transition
    b = rhs
    A[n_active, :] .= reported_window_probs[active_windows]
    b[n_active] = zero(T)
    offsets = pinv(A) * b

    reported_offsets = zeros(T, n_windows)
    for (local_i, window_i) in enumerate(active_windows)
        reported_offsets[window_i] = offsets[local_i]
    end
    gauge_window_offsets!(reported_offsets, reported_window_probs)

    fallback = typed_windowed_local_average_free_energies(state, local_f_by_window, T)
    reported_f = zeros(T, K)
    for global_state in 1:K
        gamma_tss = reported_gamma[global_state]
        if gamma_tss <= zero(T)
            reported_f[global_state] = fallback[global_state]
            continue
        end
        value = zero(T)
        for window_j in state.state_to_windows[global_state]
            p_j = reported_window_probs[window_j]
            p_j > zero(T) || continue
            estimator = state.estimators[window_j]
            local_state = window_local_index(estimator, global_state)
            value += p_j * T(estimator.gamma[local_state]) *
                     (local_f_by_window[window_j][local_state] - reported_offsets[window_j])
        end
        reported_f[global_state] = value / gamma_tss
    end

    reported_f .-= reported_f[1]
    all(isfinite, reported_f) ||
        throw(ArgumentError("reported free energies contain non-finite values."))
    all(isfinite, reported_offsets) ||
        throw(ArgumentError("reported window offsets contain non-finite values."))
    all(isfinite, reported_gamma) && all(>=(zero(T)), reported_gamma) ||
        throw(ArgumentError("reported rung density is invalid."))
    all(isfinite, reported_window_probs) && all(>=(zero(T)), reported_window_probs) ||
        throw(ArgumentError("reported window probabilities are invalid."))

    return (
        reported_f=reported_f,
        reported_gamma=reported_gamma,
        reported_offsets=reported_offsets,
        reported_window_probs=reported_window_probs,
    )
end

function typed_tss_free_energies(state, ::Type{T}; reference_state=1,
                                 visited_only=false) where {T <: AbstractFloat}
    local_f = [T.(estimator.f) for estimator in state.estimators]
    components = typed_reported_tss_free_energy_components(state, local_f; visited_only)
    target_states = collect(Base.OneTo(length(components.reported_f)))
    ref_i = findfirst(==(reference_state), target_states)
    isnothing(ref_i) && error("reference state $(reference_state) is not in TSS target states")
    return components.reported_f .- components.reported_f[ref_i]
end

function tss_replay_free_energies(state, frames; reference_state=1, visited_only=false)
    return tss_replay_free_energies(
        state,
        tss_replay_weights(state, frames);
        reference_state,
        visited_only,
    )
end

function tss_replay_free_energies(
    state,
    local_weights::Vector{<:LocalReplayWeights};
    reference_state=1,
    visited_only=false,
)
    local_f = [local_replay_free_energies(weights) for weights in local_weights]
    components = typed_reported_tss_free_energy_components(
        state,
        local_f;
        visited_only,
    )

    target_states = collect(Base.OneTo(length(components.reported_f)))
    ref_i = findfirst(==(reference_state), target_states)
    isnothing(ref_i) && error("reference state $(reference_state) is not in replay target states")

    free_energies = components.reported_f .- components.reported_f[ref_i]
    local_diffs = [
        local_free_energy_difference(state.estimators[window_i], local_f[window_i])
        for window_i in eachindex(local_f)
    ]
    return TSSReplayFreeEnergies(
        target_states,
        local_f,
        free_energies,
        reference_state,
        components,
        local_weights,
        local_diffs,
    )
end

function compare_tss_replay_free_energies(state, replay_fe; visited_only=false)
    T = eltype(replay_fe.free_energies)
    tss_f_all = typed_tss_free_energies(
        state,
        T;
        reference_state=replay_fe.reference_state,
        visited_only,
    )
    tss_f = [tss_f_all[state_i] for state_i in replay_fe.target_states]
    differences = replay_fe.free_energies .- tss_f
    return TSSReplayFreeEnergyComparison(
        replay_fe.target_states,
        replay_fe.free_energies,
        tss_f,
        differences,
        maximum(abs, differences),
    )
end

function weighted_average(values, weights::AbstractVector)
    # In the type of the weighted values (as the first `avg + w * value` gave), so that an
    #   array accumulates in place without narrowing
    avg = zero(first(weights) * first(values))
    for i in eachindex(values, weights)
        avg = add_weighted(avg, weights[i], values[i])
    end
    return avg
end

# a + w b, in place for an array (a vector observable), same arithmetic
add_weighted(a, w, b) = a + w * b
add_weighted(a::Array, w, b) = (a .+= w .* b; a)

function replay_observable_averages(
    state,
    weights::MBARReplayWeights,
    observable_values;
    name=:observable,
)
    length(observable_values) == length(weights.frame_indices) ||
        throw(DimensionMismatch("observable values must have one entry per MBAR frame"))
    averages = [
        weighted_average(observable_values, @view weights.weights[:, state_i])
        for state_i in eachindex(weights.target_states)
    ]
    return ReplayObservableAverages(name, weights.target_states, [averages], averages)
end
