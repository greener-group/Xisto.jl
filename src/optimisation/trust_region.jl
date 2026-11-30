using LinearAlgebra

"""
Values, gradients, references, tolerances (the targets' scales) and weights of the scalar
target entries, with the loss over their residuals and the entries' records.
"""
struct OptimisationTargets{T, L<:AbstractLoss}
    values::Vector{T}
    gradients::Matrix{T}
    references::Vector{T}
    tolerances::Vector{T}
    weights::Vector{T}
    labels::Vector{String}
    families::Vector{Symbol}
    family_weights::Vector{T}
    loss::L
    entries::Vector{TargetEntry}
end

function _element_promote_type(arrays...)
    T = Union{}
    for array in arrays, value in array
        T = promote_type(T, typeof(value))
    end
    return T
end

"""Validate and construct optimiser targets from raw arrays."""
function OptimisationTargets(values, gradients, references, tolerances;
                             weights=nothing, labels=nothing, families=nothing,
                             family_weights=nothing, loss::AbstractLoss=MSELoss(),
                             entries=nothing)
    T = _element_promote_type(
        values, gradients, references, tolerances,
        isnothing(weights) ? (0.0,) : weights,
    )
    vals = T.(collect(values))
    grads = T.(gradients)
    refs = T.(collect(references))
    tols = T.(collect(tolerances))
    wts = isnothing(weights) ? ones(T, length(vals)) : T.(collect(weights))
    labs = isnothing(labels) ? ["target_$(i)" for i in eachindex(vals)] : String.(collect(labels))
    fams = isnothing(families) ? fill(:default, length(vals)) : Symbol.(collect(families))
    family_wts = isnothing(family_weights) ? ones(T, length(vals)) :
                 T.(collect(family_weights))
    validate_targets(vals, grads, refs, tols, wts, labs, fams, family_wts)
    records = isnothing(entries) ?
        [TargetEntry(labs[i], fams[i], i, 1, NoUnits, nothing) for i in eachindex(vals)] :
        collect(TargetEntry, entries)
    length(records) == length(vals) ||
        throw(ArgumentError("target entries must match target values"))
    return OptimisationTargets(vals, grads, refs, tols, wts, labs, fams, family_wts,
                               loss, records)
end

function validate_targets(values, gradients, references, tolerances, weights, labels,
                          families, family_weights)
    n = length(values)
    size(gradients, 1) == n ||
        throw(ArgumentError("target gradient rows must match target values"))
    length(references) == n ||
        throw(ArgumentError("references must match target values"))
    length(tolerances) == n ||
        throw(ArgumentError("tolerances must match target values"))
    length(weights) == n ||
        throw(ArgumentError("weights must match target values"))
    length(labels) == n ||
        throw(ArgumentError("labels must match target values"))
    length(families) == n ||
        throw(ArgumentError("families must match target values"))
    length(family_weights) == n ||
        throw(ArgumentError("family weights must match target values"))
    all(isfinite, values) ||
        throw(ArgumentError("target values contain non-finite entries"))
    all(isfinite, gradients) ||
        throw(ArgumentError("target gradients contain non-finite entries"))
    all(isfinite, references) ||
        throw(ArgumentError("references contain non-finite entries"))
    all(t -> isfinite(t) && t > zero(t), tolerances) ||
        throw(ArgumentError("tolerances must be finite and positive"))
    all(w -> isfinite(w) && w >= zero(w), weights) ||
        throw(ArgumentError("weights must be finite and non-negative"))
    all(w -> isfinite(w) && w > zero(w), family_weights) ||
        throw(ArgumentError("family weights must be finite and positive"))
    for family in unique(families)
        values = unique(family_weights[families .== family])
        length(values) == 1 ||
            throw(ArgumentError("family $(family) must have one family weight"))
    end
    return nothing
end

"""Target loss, gradient, and normalized residual vector."""
struct ObjectiveEvaluation{T}
    loss::T
    gradient::Vector{T}
    residuals::Vector{T}
end

"""One independently aggregated objective component."""
struct ObjectiveComponent{T}
    name::Symbol
    loss::T
    gradient::Vector{T}
end

function effective_target_weights(targets::OptimisationTargets)
    T = eltype(targets.values)
    effective = zeros(T, length(targets.values))
    families = unique(targets.families)
    total_family_weight = sum(
        T(targets.family_weights[findfirst(==(family), targets.families)])
        for family in families)
    for family in families
        indices = findall(==(family), targets.families)
        weight_sum = sum(T, targets.weights[indices])
        weight_sum > zero(T) || throw(ArgumentError(
            "target weights for family $(family) must have a positive sum"))
        effective[indices] .= targets.family_weights[first(indices)] .*
                              targets.weights[indices] ./
                              (total_family_weight * weight_sum)
    end
    return effective
end

target_residuals(targets::OptimisationTargets) = begin
    T = eltype(targets.values)
    [(T(targets.values[i]) - T(targets.references[i])) / T(targets.tolerances[i])
     for i in eachindex(targets.values)]
end

"""
The loss of the entries `indices` with `effective_weights` (the full vectors), its
parameter gradient `Σ_i (∂L/∂r_i / scale_i)·∇value_i` accumulated in entry order, and the
residuals of every entry.
"""
function objective_with_weights(targets::OptimisationTargets, effective_weights,
                                indices=eachindex(targets.values))
    T = eltype(targets.values)
    residuals = target_residuals(targets)
    r, w = residuals[indices], effective_weights[indices]
    entries = targets.entries[indices]
    loss = loss_value(targets.loss, r, w, entries)
    dloss = loss_gradient(targets.loss, r, w, entries)
    grad = zeros(T, size(targets.gradients, 2))
    for (k, i) in pairs(indices)
        grad .+= (dloss[k] / T(targets.tolerances[i])) .* (@view targets.gradients[i, :])
    end
    return ObjectiveEvaluation(loss, grad, residuals)
end

"""Evaluate the target loss in physical or latent coordinates."""
objective(targets::OptimisationTargets) =
    objective_with_weights(targets, effective_target_weights(targets))

function evaluated_regularization_components(regularization, params, n_params)
    isnothing(regularization) && return ObjectiveComponent[]
    result = regularization(params)
    components = if result isa Tuple && length(result) == 2
        loss, gradient = result
        [ObjectiveComponent(:regularization, loss, collect(gradient))]
    elseif result isa AbstractVector && all(component -> component isa ObjectiveComponent, result)
        collect(result)
    else
        throw(ArgumentError(
            "regularization must return (loss, gradient) or ObjectiveComponent values"))
    end
    names = getproperty.(components, :name)
    length(unique(names)) == length(names) ||
        throw(ArgumentError("regularization component names must be unique"))
    for component in components
        startswith(String(component.name), "regularization") ||
            throw(ArgumentError(
                "regularization component names must start with regularization"))
        length(component.gradient) == n_params ||
            throw(ArgumentError("regularization gradient must match parameter count"))
    end
    return components
end

function objective(targets::OptimisationTargets, params; regularization=nothing)
    eval = objective(targets)
    components = evaluated_regularization_components(
        regularization, params, length(eval.gradient))
    return ObjectiveEvaluation(
        eval.loss + sum((component.loss for component in components); init=zero(eval.loss)),
        eval.gradient + sum(
            (component.gradient for component in components);
            init=zeros(eltype(eval.gradient), length(eval.gradient))),
        eval.residuals,
    )
end

"""Each family's loss: the loss of its entries (in entry order) with their effective weights."""
function family_objectives(targets::OptimisationTargets)
    effective = effective_target_weights(targets)
    return map(unique(targets.families)) do family
        eval = objective_with_weights(
            targets, effective, findall(==(family), targets.families))
        ObjectiveComponent(family, eval.loss, eval.gradient)
    end
end

function objective_components(targets::OptimisationTargets, params;
                              regularization=nothing)
    components = family_objectives(targets)
    isnothing(regularization) && return components
    any(startswith(String(family), "regularization") for family in targets.families) &&
        throw(ArgumentError("target family names starting with regularization are reserved"))
    append!(components, evaluated_regularization_components(
        regularization, params, size(targets.gradients, 2)))
    return components
end

function targets_with_values(values, targets::OptimisationTargets)
    length(values) == length(targets.values) ||
        throw(ArgumentError("candidate values must match targets"))
    return OptimisationTargets(
        values,
        zeros(eltype(targets.gradients), length(values), size(targets.gradients, 2)),
        targets.references,
        targets.tolerances;
        weights=targets.weights,
        labels=targets.labels,
        families=targets.families,
        family_weights=targets.family_weights,
        targets.loss,
        targets.entries,
    )
end

"""Replay-support diagnostic used during line search acceptance."""
struct SupportDiagnostics
    min_ess::Union{Nothing,Float64}
    min_ess_ratio::Union{Nothing,Float64}
    min_ess_retention::Union{Nothing,Float64}
    candidate_ess::Union{Nothing,Float64}
    candidate_ess_retention::Union{Nothing,Float64}
    max_weight::Union{Nothing,Float64}
    label::String
    accepted::Bool
    reason::Symbol
end

function SupportDiagnostics(; min_ess=nothing, min_ess_ratio=nothing,
                            min_ess_retention=nothing, candidate_ess=nothing,
                            candidate_ess_retention=nothing,
                            max_weight=nothing, label="", accepted=true,
                            reason=:not_checked)
    return SupportDiagnostics(
        isnothing(min_ess) ? nothing : Float64(min_ess),
        isnothing(min_ess_ratio) ? nothing : Float64(min_ess_ratio),
        isnothing(min_ess_retention) ? nothing : Float64(min_ess_retention),
        isnothing(candidate_ess) ? nothing : Float64(candidate_ess),
        isnothing(candidate_ess_retention) ? nothing :
            Float64(candidate_ess_retention),
        isnothing(max_weight) ? nothing : Float64(max_weight),
        String(label),
        Bool(accepted),
        Symbol(reason),
    )
end

"""Absolute and reference-retention ESS thresholds for pooled MBAR replay."""
struct MBARReplayESSPolicy{T}
    min_target_ess::T
    min_target_retention::T
    min_candidate_ess::T
    min_candidate_retention::T
end

function MBARReplayESSPolicy(; min_target_ess=50.0, min_target_retention=0.5,
                             min_candidate_ess=50.0,
                             min_candidate_retention=0.5)
    T = promote_type(
        typeof(min_target_ess), typeof(min_target_retention),
        typeof(min_candidate_ess), typeof(min_candidate_retention))
    all(isfinite, (
        min_target_ess, min_target_retention,
        min_candidate_ess, min_candidate_retention,
    )) || throw(ArgumentError("ESS policy thresholds must be finite"))
    min_target_ess > 0 && min_candidate_ess > 0 ||
        throw(ArgumentError("MBAR absolute ESS thresholds must be positive"))
    0 < min_target_retention <= 1 && 0 < min_candidate_retention <= 1 ||
        throw(ArgumentError("MBAR ESS retention thresholds must be in (0, 1]"))
    return MBARReplayESSPolicy{T}(
        T(min_target_ess), T(min_target_retention),
        T(min_candidate_ess), T(min_candidate_retention))
end

"""
Hyperparameters of the damped Levenberg-Marquardt trust-region step
(`trust_region_step_with_diagnostics`) on the target loss.
"""
struct OptimiserSettings{T}
    kl_target::T
    fisher_regularization::T
    jacobi_epsilon::T
    eig_floor::T
    max_loss_increase::T
    max_step_norm::T
    fisher_damping_gamma::Union{Nothing,T}
end

"""Validate and construct trust-region optimiser settings."""
function OptimiserSettings(; kl_target=1e-2,
                           fisher_regularization=1e-8,
                           jacobi_epsilon=1e-12,
                           eig_floor=1e-6,
                           max_loss_increase=0.0,
                           max_step_norm=Inf,
                           fisher_damping_gamma=nothing)
    T = promote_type(
        typeof(kl_target),
        typeof(fisher_regularization),
        typeof(jacobi_epsilon),
        typeof(eig_floor),
        typeof(max_loss_increase),
        typeof(max_step_norm),
        isnothing(fisher_damping_gamma) ? typeof(kl_target) :
            typeof(fisher_damping_gamma),
    )
    isfinite(kl_target) && kl_target > 0 ||
        throw(ArgumentError("kl_target must be finite and positive"))
    isfinite(fisher_regularization) && fisher_regularization >= 0 ||
        throw(ArgumentError("fisher_regularization must be finite and non-negative"))
    isfinite(jacobi_epsilon) && jacobi_epsilon > 0 ||
        throw(ArgumentError("jacobi_epsilon must be finite and positive"))
    isfinite(eig_floor) && eig_floor >= 0 ||
        throw(ArgumentError("eig_floor must be finite and non-negative"))
    isfinite(max_loss_increase) ||
        throw(ArgumentError("max_loss_increase must be finite"))
    max_step_norm > 0 ||
        throw(ArgumentError("max_step_norm must be positive"))
    isnothing(fisher_damping_gamma) ||
        isfinite(fisher_damping_gamma) && fisher_damping_gamma > 0 ||
        throw(ArgumentError("fisher_damping_gamma must be finite and positive"))
    return OptimiserSettings{T}(
        T(kl_target),
        T(fisher_regularization),
        T(jacobi_epsilon),
        T(eig_floor),
        T(max_loss_increase),
        T(max_step_norm),
        isnothing(fisher_damping_gamma) ? nothing : T(fisher_damping_gamma),
    )
end

"""Boolean acceptance flag plus symbolic reason."""
struct AcceptanceDecision
    accepted::Bool
    reason::Symbol
end

"""Numerical diagnostics for one optimiser step."""
struct OptimiserDiagnostics{T}
    n_params::Int
    n_fisher_modes::Int
    n_kept_modes::Int
    n_truncated_modes::Int
    min_fisher_eigenvalue::T
    max_fisher_eigenvalue::T
    raw_step_norm::T
    final_step_norm::T
    raw_estimated_kl::T
    estimated_kl::T
    kl_scale::T
    max_abs_gradient::T
    max_abs_delta::T
end

"""One proposed optimiser step and its acceptance diagnostics."""
struct OptimiserStep{T}
    params::Vector{T}
    proposed_params::Vector{T}
    delta::Vector{T}
    loss::T
    proposed_loss::Union{Nothing,T}
    gradient::Vector{T}
    residuals::Vector{T}
    estimated_kl::T
    fisher::Matrix{T}
    diagnostics::OptimiserDiagnostics{T}
    acceptance::AcceptanceDecision
    labels::Vector{String}
    param_names::Vector{String}
    component_losses::Dict{Symbol,T}
    proposed_component_losses::Union{Nothing,Dict{Symbol,T}}
    aggregation
    kl_diagnostics
end

"""One physical leg/state contribution and its independent KL constraint."""
struct ConditionalFisherConstraint{T}
    leg::Symbol
    state::Int
    weight::T
    fisher::Matrix{T}
end

"""Design-averaged Fisher geometry retaining every worst-state KL constraint."""
struct ConditionalKLMetric{T}
    fisher::Matrix{T}
    conditions::Vector{ConditionalFisherConstraint{T}}
    frozen_bias_fisher::Matrix{T}
    between_state_fisher::Matrix{T}
end

function ConditionalKLMetric(fisher::AbstractMatrix{T}) where {T}
    matrix = Matrix(Symmetric((fisher .+ fisher') ./ 2))
    condition = ConditionalFisherConstraint(:default, 1, one(T), matrix)
    return ConditionalKLMetric(matrix, [condition], matrix, zeros(T, size(matrix)))
end

optimiser_fisher_matrix(fisher::AbstractMatrix) = fisher
optimiser_fisher_matrix(metric::ConditionalKLMetric) = metric.fisher

function conditional_kl_diagnostics(delta, metric::ConditionalKLMetric)
    values = [estimated_kl(delta, condition.fisher) for condition in metric.conditions]
    isempty(values) && throw(ArgumentError("conditional KL metric has no state constraints"))
    limiting_i = argmax(values)
    average = estimated_kl(delta, metric.fisher)
    joint = estimated_kl(delta, metric.frozen_bias_fisher)
    between = estimated_kl(delta, metric.between_state_fisher)
    limiting = metric.conditions[limiting_i]
    return (;
        average,
        maximum=values[limiting_i],
        limiting_leg=limiting.leg,
        limiting_state=limiting.state,
        values,
        joint,
        between,
    )
end

function conditional_kl_diagnostics(delta, fisher::AbstractMatrix)
    value = estimated_kl(delta, fisher)
    return (;
        average=value, maximum=value,
        limiting_leg=:default, limiting_state=1,
        values=[value], joint=value, between=zero(value))
end

function regularized_fisher(fisher, settings::OptimiserSettings)
    size(fisher, 1) == size(fisher, 2) ||
        throw(ArgumentError("fisher matrix must be square"))
    T = promote_type(eltype(fisher), eltype([settings.kl_target]))
    return Symmetric(T.(fisher) + T(settings.fisher_regularization) * I)
end

regularized_fisher(metric::ConditionalKLMetric, settings::OptimiserSettings) =
    regularized_fisher(metric.fisher, settings)

function fisher_factorization(fisher, settings::OptimiserSettings;
                              fisher_damping_gamma=settings.fisher_damping_gamma)
    F = regularized_fisher(fisher, settings)
    T = eltype(F.data)
    scale = inv.(sqrt.(max.(diag(F), T(settings.jacobi_epsilon))))
    P = Diagonal(scale)
    eig = eigen(Symmetric(P * Matrix(F) * P))
    if isnothing(fisher_damping_gamma)
        keep = eig.values .> T(settings.eig_floor)
        gains = map(eig.values, keep) do value, retained
            retained ? inv(value) : zero(T)
        end
    else
        isfinite(fisher_damping_gamma) && fisher_damping_gamma > 0 ||
            throw(ArgumentError(
                "fisher_damping_gamma must be finite and positive"))
        gamma = T(fisher_damping_gamma)
        keep = eig.values .> zero(T)
        gains = map(eig.values, keep) do value, retained
            retained ? value / (value^2 + gamma^2) : zero(T)
        end
    end
    vectors = eig.vectors[:, keep]
    values = eig.values[keep]
    root_gains = isnothing(fisher_damping_gamma) ?
        inv.(sqrt.(values)) : sqrt.(gains[keep])
    W = isempty(values) ? zeros(T, size(F, 1), 0) :
        P * vectors * Diagonal(root_gains)
    return (; fisher=Matrix(F), scale, eigenvalues=eig.values, gains, keep,
            vectors, values, W)
end

function scaled_to_kl(delta, fisher, kl_target)
    kl = estimated_kl(delta, fisher)
    if kl <= zero(kl) || kl <= kl_target
        return delta, one(kl), kl
    end
    scale = sqrt(kl_target / kl)
    return delta .* scale, scale, kl
end

"""Scale `delta` in place down to the norm `max_step_norm` if it is longer."""
function limit_step_norm!(delta, max_step_norm)
    T = eltype(delta)
    step_norm = norm(delta)
    if isfinite(max_step_norm) && step_norm > T(max_step_norm)
        delta .*= T(max_step_norm) / step_norm
    end
    return delta
end

"""
Gauss-Newton curvature `Jᵀ C J` of the target loss, with `J` the target gradients
divided by their tolerances and `C = loss_curvature(loss, r, w, entries)` (a diagonal or
a matrix), `w` the effective target weights. Regularization adds no curvature.
"""
function gauss_newton_matrix(targets::OptimisationTargets)
    weights = effective_target_weights(targets)
    T = promote_type(eltype(targets.gradients), eltype(weights))
    curvature = loss_curvature(
        targets.loss, target_residuals(targets), weights, targets.entries)
    J = targets.gradients ./ targets.tolerances
    C = curvature isa AbstractVector ? Diagonal(T.(curvature)) : T.(curvature)
    return Symmetric(T.(transpose(J) * C * J))
end

"""
Trust-region step: the Levenberg-Marquardt step `δ(μ) = -(G + μD)⁻¹g` for the
Gauss-Newton model `gᵀδ + δᵀGδ/2`, with the smallest `μ >= 0` found by bisection
for which `estimated_kl(δ, fisher) <= kl_target` (the same conditional maximum the
chain checks). The KL is always measured with the undamped Fisher.

The damping metric `D` is the Fisher treatment of `fisher_factorization`. With
`fisher_damping_gamma = γ` it is the Tikhonov metric, whose inverse applies the
gains `λ/(λ² + γ²)` to the eigenvalues `λ` of the Jacobi-normalised Fisher:
`D = F + γ² P⁻¹C⁻¹P⁻¹ ⪰ F`, which damps poorly determined directions in
proportion to `γ²/λ`, and `δ(μ)` tends to the damped natural-gradient direction
as `μ → ∞`. Without damping, `D = F` restricted to the
modes above `eig_floor`. The step is computed in coordinates whitened by `D`.

The loss curvature sets the step length and the KL only bounds it: scaling the
loss scales `g` and `G` alike and leaves `δ` unchanged, and no learning rate is
involved. Returns the step, diagnostics whose raw fields describe the
unconstrained Gauss-Newton step (`μ ≈ 0`), and `μ`.
"""
trust_region_step_with_diagnostics(targets::OptimisationTargets, gradient, fisher,
                                   settings::OptimiserSettings) =
    trust_region_step_with_diagnostics(Matrix(gauss_newton_matrix(targets)), gradient, fisher,
                                       settings)

"""
The same step for the quadratic model `gᵀδ + δᵀGδ/2` with `G = gauss_newton`. `constraint`,
if given, replaces the KL that `settings.kl_target` bounds: `constraint(δ)` (e.g. the KL of
a displacement that starts elsewhere than at δ = 0); it must be within the bound at δ = 0.
"""
function trust_region_step_with_diagnostics(gauss_newton::AbstractMatrix, gradient, fisher,
                                            settings::OptimiserSettings; constraint=nothing)
    factor = fisher_factorization(fisher, settings)
    T = promote_type(eltype(gradient), eltype(factor.fisher))
    g = T.(gradient)
    length(g) == size(factor.fisher, 1) ||
        throw(ArgumentError("gradient length must match fisher size"))
    all(isfinite, g) || throw(ArgumentError("gradient must be finite"))
    eigenvalues = T.(factor.eigenvalues)
    diagnostics(raw, delta, raw_kl, kl) = OptimiserDiagnostics(
        length(g), length(eigenvalues), count(factor.keep), count(!, factor.keep),
        minimum(eigenvalues), maximum(eigenvalues), norm(raw), norm(delta), raw_kl, kl,
        # NaN when the unconstrained step is not finite (flat G): it was KL-limited.
        !isfinite(raw_kl) ? T(NaN) : raw_kl > 0 ? sqrt(kl / raw_kl) : one(T),
        maximum(abs, g), maximum(abs, delta))
    if !any(factor.keep)
        delta = zeros(T, length(g))
        return delta, diagnostics(delta, delta, zero(T), zero(T)), T(Inf)
    end
    W = factor.W
    curvature = eigen(Symmetric(transpose(W) * gauss_newton * W))
    s = max.(T.(curvature.values), zero(T))
    a = transpose(curvature.vectors) * (transpose(W) * g)
    step(mu) = -(W * (curvature.vectors * (a ./ (s .+ mu))))
    kl_target = T(settings.kl_target)
    within(delta) = all(isfinite, delta) &&
        (isnothing(constraint) ? estimated_kl(delta, fisher) : constraint(delta)) <= kl_target
    # A positive floor relative to the largest curvature keeps flat directions
    # finite and the log-space bisection below well defined. At sqrt(eps) it
    # also suppresses the rounding noise of a rank-deficient G (eigenvalues and
    # gradient components of order eps), which eps alone would amplify into a
    # step of the Newton step's size in loss-flat directions.
    mu_floor = maximum(s) > 0 ? sqrt(eps(T)) * maximum(s) : floatmin(T)
    raw = step(mu_floor)
    mu = mu_floor
    if !within(raw)
        # In the whitened space |step(μ)| <= |a|/μ, and that norm bounds the
        # average-Fisher KL from above (D ⪰ F), so the average KL is below the
        # target from μ = |a|/sqrt(2 kl_target) on; the conditional maximum can
        # need more, hence the doubling. With D ≠ F the KL need not fall
        # monotonically with μ, so the bisection returns a feasible μ at the
        # boundary rather than provably the smallest.
        hi = max(norm(a) / sqrt(2 * kl_target), mu_floor)
        doublings = 0
        while !within(step(hi))
            hi *= 2
            (doublings += 1) <= 200 || error("trust-region step found no feasible μ")
        end
        lo = mu_floor
        while hi / lo > 1 + 1e-6
            # Not sqrt(lo * hi): at a near-zero gradient and curvature (a parameter pinned
            #   at its bound) the product underflows to 0, lo becomes 0 and this never ends.
            mid = sqrt(lo) * sqrt(hi)
            within(step(mid)) ? (hi = mid) : (lo = mid)
        end
        mu = hi
    end
    delta = limit_step_norm!(step(mu), settings.max_step_norm)
    raw_kl = all(isfinite, raw) ? T(estimated_kl(raw, fisher)) : T(Inf)
    @logmsg XISTO_VERBOSE_LEVEL "Trust-region step" mu raw_kl kl=estimated_kl(delta, fisher) kl_target
    return delta, diagnostics(raw, delta, raw_kl, T(estimated_kl(delta, fisher))), mu
end

estimated_kl(delta, fisher::AbstractMatrix) = dot(delta, fisher * delta) / 2
estimated_kl(delta, metric::ConditionalKLMetric) =
    conditional_kl_diagnostics(delta, metric).maximum

function optimiser_diagnostics_for_delta(
        gradient, fisher, delta, settings::OptimiserSettings;
        fisher_damping_gamma=settings.fisher_damping_gamma,
        raw_delta=delta,
        raw_kl=estimated_kl(raw_delta, fisher),
        kl_scale=one(promote_type(eltype(delta), typeof(settings.kl_target))))
    factor = fisher_factorization(fisher, settings; fisher_damping_gamma)
    F = factor.fisher
    T = promote_type(eltype(gradient), eltype(delta), eltype(raw_delta), eltype(F))
    return OptimiserDiagnostics(
        length(delta),
        length(factor.eigenvalues),
        count(factor.keep),
        count(!, factor.keep),
        minimum(T.(factor.eigenvalues)),
        maximum(T.(factor.eigenvalues)),
        norm(raw_delta),
        norm(delta),
        T(raw_kl),
        T(estimated_kl(delta, fisher)),
        T(kl_scale),
        maximum(abs, T.(gradient)),
        maximum(abs, T.(delta)),
    )
end

component_loss_dict(components) =
    Dict(component.name => component.loss for component in components)

"""
The canonical step for the weighted-sum objective: the damped
Levenberg-Marquardt trust-region step (`trust_region_step_with_diagnostics`).
"""
function optimiser_direction(targets, params, fisher, settings; regularization=nothing)
    eval = objective(targets, params; regularization)
    components = objective_components(targets, params; regularization)
    delta, diagnostics, trust_region_mu = trust_region_step_with_diagnostics(
        targets, eval.gradient, fisher, settings)
    return (; evaluation=eval, components, delta, diagnostics, trust_region_mu)
end

function acceptance_decision(eval::ObjectiveEvaluation, proposed_loss, delta, fisher,
                             support::SupportDiagnostics, settings::OptimiserSettings;
                             component_losses=Dict{Symbol,Float64}(),
                             proposed_component_losses=nothing,
                             candidate_constraint=AcceptanceDecision(true, :accepted))
    all(isfinite, eval.gradient) && isfinite(eval.loss) ||
        return AcceptanceDecision(false, :nonfinite_objective)
    candidate_constraint.accepted || return candidate_constraint
    if !isnothing(proposed_loss)
        isfinite(proposed_loss) ||
            return AcceptanceDecision(false, :nonfinite_proposed_loss)
        # A trust-region step requires an actual decrease of the
        # replay-predicted objective.
        proposed_loss <= eval.loss + settings.max_loss_increase ||
            return AcceptanceDecision(false, :loss_increase)
    end
    support.accepted ||
        return AcceptanceDecision(false, support.reason)
    matrix = optimiser_fisher_matrix(fisher)
    all(isfinite, delta) && all(isfinite, matrix) ||
        return AcceptanceDecision(false, :nonfinite_step)
    isfinite(estimated_kl(delta, fisher)) ||
        return AcceptanceDecision(false, :nonfinite_kl)
    return AcceptanceDecision(true, :accepted)
end

"""
Report-only angle between the whitened step `c = -pinv(W) δ` and each family's
whitened gradient `h_f = Wᵀ g_f`. Regularization components get `NaN`.
"""
function step_angle_components(components, fisher, delta, settings::OptimiserSettings)
    W = fisher_factorization(fisher, settings).W
    c = -(pinv(W) * delta)
    return [begin
        cosine = startswith(String(component.name), "regularization") ? NaN :
                 Float64(vector_cosine(transpose(W) * component.gradient, c))
        (; component.name, step_cosine=cosine,
           step_angle_deg=isnan(cosine) ? NaN : acosd(clamp(cosine, -1, 1)))
    end for component in components]
end

function optimiser_step_from_delta(params, targets::OptimisationTargets, fisher, delta;
                                   settings=OptimiserSettings(),
                                   support=SupportDiagnostics(),
                                   proposed_loss=nothing,
                                   param_names=nothing,
                                   regularization=nothing,
                                   components=nothing,
                                   proposed_component_losses=nothing,
                                   candidate_constraint=AcceptanceDecision(true, :accepted))
    eval = objective(targets, params; regularization)
    T = promote_type(eltype(params), eltype(delta), eltype(eval.gradient))
    current = T.(collect(params))
    step_delta = T.(collect(delta))
    names = isnothing(param_names) ?
        ["param_$(i)" for i in eachindex(current)] :
        String.(collect(param_names))
    length(names) == length(current) ||
        throw(ArgumentError("param_names must match params"))
    current_components = isnothing(components) ?
        objective_components(targets, params; regularization) : components
    current_component_losses = component_loss_dict(current_components)
    proposed_components = isnothing(proposed_component_losses) ? nothing :
        Dict{Symbol,T}(proposed_component_losses)
    # Report family regressions without vetoing the step.
    regressed = isnothing(proposed_components) ? Symbol[] :
        [name for (name, loss) in current_component_losses
         if !startswith(String(name), "regularization") &&
            haskey(proposed_components, name) && proposed_components[name] > loss]
    # Report only: step geometry per component and the regressed families.
    aggregation = (; regressed_components=sort!(regressed),
                   components=step_angle_components(
                       current_components, fisher, step_delta, settings))
    diagnostics = optimiser_diagnostics_for_delta(eval.gradient, fisher, step_delta, settings)
    decision = acceptance_decision(
        eval,
        proposed_loss,
        step_delta,
        fisher,
        support,
        settings,
        component_losses=current_component_losses,
        proposed_component_losses=proposed_components,
        candidate_constraint=candidate_constraint,
    )
    return OptimiserStep(
        current,
        current .+ step_delta,
        step_delta,
        T(eval.loss),
        isnothing(proposed_loss) ? nothing : T(proposed_loss),
        T.(eval.gradient),
        T.(eval.residuals),
        T(estimated_kl(step_delta, fisher)),
        T.(optimiser_fisher_matrix(fisher)),
        diagnostics,
        decision,
        targets.labels,
        names,
        Dict{Symbol,T}(current_component_losses),
        proposed_components,
        aggregation,
        conditional_kl_diagnostics(step_delta, fisher),
    )
end

"""
Backtracking line search along `raw_delta`. `holdout_check(proposed_params, candidate)`, if
given, runs on a trial that passes every other check and returns an `AcceptanceDecision`; a
rejection fails the trial like any other (the next trial halves the scale).
"""
function line_search_step(params, targets::OptimisationTargets, fisher, raw_delta,
                          settings::OptimiserSettings, candidate_eval;
                          max_trials=8,
                          min_scale=0.0,
                          param_names=nothing,
                          label="",
                          context=(;),
                          report_progress=false,
                          trial_callback=nothing,
                          regularization=nothing,
                          components=nothing,
                          holdout_check=nothing)
    last_step = nothing
    last_candidate = nothing
    current_loss = objective(targets, params; regularization).loss
    raw_step_norm = norm(raw_delta)
    max_abs_raw_delta = maximum(abs, raw_delta)
    @logmsg XISTO_VERBOSE_LEVEL "Starting optimizer line search" label context max_trials current_loss raw_step_norm max_step_norm=settings.max_step_norm max_abs_raw_delta kl_target=settings.kl_target max_loss_increase=settings.max_loss_increase
    report_progress && report_optimisation_proposal(
        context; current_loss, max_trials)
    scale = 1.0
    for trial_i in 1:max_trials
        scale < min_scale && break
        delta = raw_delta .* scale
        proposed_params = params .+ delta
        trial_start = time_ns()
        step_norm = norm(delta)
        max_abs_delta = maximum(abs, delta)
        @logmsg XISTO_VERBOSE_LEVEL "Evaluating optimizer line-search trial" label context trial=trial_i max_trials scale step_norm max_abs_delta

        candidate_result = candidate_eval(proposed_params)
        retry_scale_factor = nothing
        candidate_constraint = AcceptanceDecision(true, :accepted)
        if candidate_result isa NamedTuple && :values in keys(candidate_result)
            candidate_targets = targets_with_values(candidate_result.values, targets)
            proposed_eval = objective(candidate_targets, proposed_params; regularization)
            proposed_components = objective_components(
                candidate_targets, proposed_params; regularization)
            proposed_loss = proposed_eval.loss
            proposed_component_losses = component_loss_dict(proposed_components)
            support, candidate = candidate_result.support, candidate_result.candidate
            candidate_constraint = get(
                candidate_result, :constraint, candidate_constraint)
            retry_scale_factor = get(
                candidate_result, :retry_scale_factor, nothing)
        else
            proposed_loss, support, candidate = candidate_result
            proposed_component_losses = nothing
        end
        step = optimiser_step_from_delta(
            params,
            targets,
            fisher,
            delta;
            settings,
            support,
            proposed_loss,
            param_names,
            regularization,
            components,
            proposed_component_losses,
            candidate_constraint=candidate_constraint,
        )
        if !isnothing(holdout_check) && step.acceptance.accepted
            holdout = holdout_check(proposed_params, candidate)
            if !holdout.accepted
                step = optimiser_step_from_delta(
                    params, targets, fisher, delta; settings, support, proposed_loss,
                    param_names, regularization, components, proposed_component_losses,
                    candidate_constraint=holdout)
                retry_scale_factor = nothing
            end
        end
        last_step = step
        last_candidate = candidate

        elapsed_seconds = round((time_ns() - trial_start) / 1e9; digits=3)
        loss_change = proposed_loss - current_loss
        observed_min_ess_ratio = support.min_ess_ratio
        observed_min_ess = support.min_ess
        observed_min_ess_retention = support.min_ess_retention
        observed_candidate_ess = support.candidate_ess
        observed_candidate_ess_retention = support.candidate_ess_retention
        observed_max_weight = support.max_weight
        line_search_accepted = step.acceptance.accepted
        line_search_reason = step.acceptance.reason
        estimated_kl = step.estimated_kl
        applied_retry_scale_factor = line_search_accepted ? nothing :
            line_search_retry_factor(retry_scale_factor)
        @logmsg XISTO_VERBOSE_LEVEL "Finished optimizer line-search trial" label context trial=trial_i max_trials scale elapsed_seconds current_loss proposed_loss loss_change max_loss_increase=settings.max_loss_increase observed_min_ess_ratio observed_min_ess observed_min_ess_retention observed_candidate_ess observed_candidate_ess_retention observed_max_weight line_search_accepted line_search_reason estimated_kl kl_target=settings.kl_target retry_scale_factor applied_retry_scale_factor
        report_progress && report_optimisation_trial(
            context;
            trial=trial_i,
            max_trials,
            scale,
            step,
            support,
            elapsed_seconds,
        )
        if !isnothing(trial_callback)
            trial_callback(;
                trial=trial_i,
                scale,
                step,
                support,
                candidate,
                elapsed_seconds,
                retry_scale_factor,
                applied_retry_scale_factor,
            )
        end
        line_search_accepted && return step, last_candidate
        scale *= applied_retry_scale_factor
    end

    line_search_accepted = !isnothing(last_step) && last_step.acceptance.accepted
    line_search_reason = isnothing(last_step) ? :no_trials : last_step.acceptance.reason
    @logmsg XISTO_VERBOSE_LEVEL "Optimizer line search exhausted" label context max_trials line_search_accepted line_search_reason
    return last_step, last_candidate
end

function line_search_retry_factor(factor)
    isnothing(factor) && return 0.5
    value = Float64(factor)
    isfinite(value) && 0 < value < 1 || throw(ArgumentError(
        "retry_scale_factor must be finite and in (0, 1)"))
    return value
end
