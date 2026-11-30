# Quantiles of the F distribution for the split checks' noise test (`targets/split.jl`).
# Xisto has no statistics dependency; these are the standard Lanczos log-gamma and
# continued-fraction incomplete beta (Numerical Recipes §6.1, §6.4), accurate to ~1e-12.

const LANCZOS_COEFFICIENTS = (
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7)

"""`log(Γ(x))` for `x > 0` (Lanczos, g = 7)."""
function log_gamma(x::Float64)
    x < 0.5 && return log(π / sin(π * x)) - log_gamma(1 - x)
    x -= 1
    series = LANCZOS_COEFFICIENTS[1]
    for k in 2:9
        series += LANCZOS_COEFFICIENTS[k] / (x + k - 1)
    end
    t = x + 7.5
    return 0.5 * log(2π) + (x + 0.5) * log(t) - t + log(series)
end

"""The continued fraction of the incomplete beta function (modified Lentz)."""
function incomplete_beta_fraction(x, a, b)
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (abs(d) < tiny ? tiny : d)
    h = d
    for m in 1:10_000
        for numerator in (m * (b - m) * x / ((a + 2m - 1) * (a + 2m)),
                          -(a + m) * (a + b + m) * x / ((a + 2m) * (a + 2m + 1)))
            d = 1 + numerator * d
            d = 1 / (abs(d) < tiny ? tiny : d)
            c = 1 + numerator / c
            c = abs(c) < tiny ? tiny : c
            h *= d * c
        end
        abs(d * c - 1) < 1e-15 && return h
    end
    return h
end

"""The regularized incomplete beta function `I_x(a, b)`."""
function regularized_incomplete_beta(x::Float64, a::Float64, b::Float64)
    x <= 0 && return 0.0
    x >= 1 && return 1.0
    log_front = log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * log(x) + b * log1p(-x)
    # The fraction converges fast for x below the mean; use the symmetry above it.
    x < (a + 1) / (a + b + 2) && return exp(log_front) * incomplete_beta_fraction(x, a, b) / a
    return 1 - exp(log_front) * incomplete_beta_fraction(1 - x, b, a) / b
end

"""
The `p` quantile of the F distribution with `d1` and `d2` (real, positive) degrees of
freedom, by bisection on its beta form: `F ~ d2·X / (d1·(1 − X))` with
`X ~ Beta(d1/2, d2/2)`.
"""
function f_distribution_quantile(p::Real, d1::Real, d2::Real)
    0 < p < 1 || throw(ArgumentError("F quantile probability must be in (0, 1), got $(p)"))
    d1 > 0 && d2 > 0 || throw(ArgumentError("F degrees of freedom must be positive"))
    a, b = 0.5 * Float64(d1), 0.5 * Float64(d2)
    lo, hi = 0.0, 1.0
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        regularized_incomplete_beta(mid, a, b) < p ? (lo = mid) : (hi = mid)
        hi - lo < 1e-15 && break
    end
    x = 0.5 * (lo + hi)
    return Float64(d2) * x / (Float64(d1) * (1 - x))
end
