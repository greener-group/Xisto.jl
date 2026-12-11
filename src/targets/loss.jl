using Unitful

export MSELoss, HuberLoss
public AbstractLoss, TargetEntry, loss_value, loss_gradient, loss_curvature

"""
    TargetEntry

Xisto's record of one scalar target entry, the unit the loss sees one residual for:
`label`, `family`, `target` (the index of its target in the problem), `component` (its
index among that target's entries), `unit` (the unit of its value and reference) and
`ensemble` (the name of the ensemble it is averaged in, `nothing` if it has none or
several). The 4-argument loss methods receive one per residual.
"""
struct TargetEntry
    label::String
    family::Symbol
    target::Int
    component::Int
    unit::Unitful.Units
    ensemble::Union{Nothing,Symbol}
end

"""
    AbstractLoss

The loss over the normalised residuals `r[i] = (value_i − reference_i)/scale_i` with
effective weights `w` (family weight × target weight, normalised so that `sum(w) == 1`).
A loss implements [`Xisto.loss_value`](@ref), [`Xisto.loss_gradient`](@ref) and
[`Xisto.loss_curvature`](@ref), with 3 arguments `(loss, r, w)` or, if it needs to know
the entries, with a 4th, `entries::AbstractVector{TargetEntry}`. Xisto always calls the
4-argument form, whose default drops `entries`.

A loss must be additive over families and linear in `w`, and its curvature must be
symmetric positive semidefinite (a vector for a diagonal curvature, or a matrix).
"""
abstract type AbstractLoss end

"""
    MSELoss()

The weighted mean squared error `Σ w[i]·r[i]^2` (the default loss).
"""
struct MSELoss <: AbstractLoss end

"""
    HuberLoss(; delta=1.0)

The weighted Huber loss `Σ w[i]·ρ(r[i])` with `ρ(r) = r^2` for `|r| ≤ delta` and
`ρ(r) = 2·delta·|r| − delta^2` beyond: equal to [`MSELoss`](@ref) wherever every
`|r| ≤ delta`. `delta` is in residual units (multiples of each target's scale). The
Gauss-Newton curvature is the IRLS weight `w·ρ'(r)/r`: `2w` inside and `2w·delta/|r|`
outside, which keeps outliers in the model with reduced weight.
"""
struct HuberLoss{T<:Real} <: AbstractLoss
    delta::T
end

function HuberLoss(; delta::Real=1.0)
    isfinite(delta) && delta > 0 ||
        throw(ArgumentError("HuberLoss delta must be finite and positive, got $(delta)"))
    return HuberLoss(delta)
end

"""
    Xisto.loss_value(loss, r, w[, entries])

The loss of the residuals `r` with effective weights `w`.
"""
function loss_value end

"""
    Xisto.loss_gradient(loss, r, w[, entries])

`∂L/∂r`, a vector of the length of `r`.
"""
function loss_gradient end

"""
    Xisto.loss_curvature(loss, r, w[, entries])

The Gauss-Newton curvature `C` of the loss in the residuals: a vector (a diagonal) or a
symmetric positive semidefinite matrix. A loss whose exact curvature is not PSD returns a
PSD surrogate, e.g. the IRLS weight `w·ρ'(r)/r` of a separable loss.
"""
function loss_curvature end

loss_value(loss::AbstractLoss, r, w, entries) = loss_value(loss, r, w)
loss_gradient(loss::AbstractLoss, r, w, entries) = loss_gradient(loss, r, w)
loss_curvature(loss::AbstractLoss, r, w, entries) = loss_curvature(loss, r, w)

# MSELoss keeps the optimiser's arithmetic order: the value accumulated in entry order, the
#   gradient as `(2 * w[i]) * r[i]`.
function loss_value(::MSELoss, r::AbstractVector, w::AbstractVector)
    value = zero(promote_type(eltype(r), eltype(w)))
    for i in eachindex(r, w)
        value += w[i] * abs2(r[i])
    end
    return value
end

loss_gradient(::MSELoss, r::AbstractVector, w::AbstractVector) =
    [(2 * w[i]) * r[i] for i in eachindex(r, w)]

loss_curvature(::MSELoss, r::AbstractVector, w::AbstractVector) = 2 .* w

function loss_value(loss::HuberLoss, r::AbstractVector, w::AbstractVector)
    value = zero(promote_type(eltype(r), eltype(w), typeof(loss.delta)))
    for i in eachindex(r, w)
        a = abs(r[i])
        value += w[i] * (a <= loss.delta ? abs2(r[i]) : 2 * loss.delta * a - abs2(loss.delta))
    end
    return value
end

loss_gradient(loss::HuberLoss, r::AbstractVector, w::AbstractVector) =
    [abs(r[i]) <= loss.delta ? (2 * w[i]) * r[i] : (2 * w[i]) * loss.delta * sign(r[i])
     for i in eachindex(r, w)]

loss_curvature(loss::HuberLoss, r::AbstractVector, w::AbstractVector) =
    [abs(r[i]) <= loss.delta ? 2 * w[i] : 2 * w[i] * loss.delta / abs(r[i])
     for i in eachindex(r, w)]
