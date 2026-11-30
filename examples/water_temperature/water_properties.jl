# The water example's own property recipe on Xisto's general observable API:
#   the binned RDF. Included by water_temperature.jl; the dielectric recipe is shared
#   (examples/common/properties.jl).

using LinearAlgebra
using Molly
using Unitful

"""
    binned_rdf(coords, boundary, pairs, bin_edges)

Fixed-bin radial distribution function over the given atom `pairs`, one value per bin.
Pair distances use the minimum image convention. The result is normalised by the number of
pairs and the instantaneous boundary volume, so callers can exclude intramolecular or other
unwanted pairs. The boundary and bin edges may use different compatible length units.
Molly master only has the kernel-density `rdf` (a Molly PR may add this one).
"""
function binned_rdf(coords, boundary::Molly.AbstractBoundary{D, T}, pairs,
                    bin_edges::AbstractVector) where {D, T}
    D in (2, 3) || throw(ArgumentError("RDF is only defined in 2 or 3 dimensions"))
    length(bin_edges) >= 2 || throw(ArgumentError("RDF needs at least two bin edges"))
    all(diff(bin_edges) .> zero(eltype(bin_edges))) ||
        throw(ArgumentError("RDF bin edges must be strictly increasing"))
    first(bin_edges) >= zero(first(bin_edges)) ||
        throw(ArgumentError("RDF bin edges must be non-negative"))
    last(bin_edges) <= minimum(Molly.box_sides(boundary)) / T(2) ||
        throw(ArgumentError("RDF range exceeds half the shortest box side"))

    eligible = pairs isa AbstractVector ? pairs : collect(pairs)
    isempty(eligible) && throw(ArgumentError("RDF needs at least one eligible pair"))
    coords_host = Array(coords)
    counts = zeros(Int, length(bin_edges) - 1)
    for (i, j) in eligible
        i != j || throw(ArgumentError("RDF pairs cannot contain self-pairs"))
        1 <= i <= length(coords_host) && 1 <= j <= length(coords_host) ||
            throw(BoundsError(coords_host, (i, j)))
        r = norm(vector(coords_host[i], coords_host[j], boundary))
        bin = searchsortedlast(bin_edges, r)
        1 <= bin < length(bin_edges) && (counts[bin] += 1)
    end

    lo, hi = @views bin_edges[1:end-1], bin_edges[2:end]
    shell_volumes = D == 3 ?
        (T(4π / 3) .* (hi .^ 3 .- lo .^ 3)) :
        (T(π) .* (hi .^ 2 .- lo .^ 2))
    distribution = counts .* volume(boundary) ./ (length(eligible) .* shell_volumes)
    return T.(ustrip.(NoUnits, distribution))
end

"""
The binned RDF over `pairs` as an observable; parameter-independent, so Xisto uses the
logged values, except on frames a coordinate map moves (constraint-geometry parameters),
where it is re-evaluated on unitless copies: there bin edges with units are taken in nm,
Molly's unitless length unit.
"""
struct BinnedRDF{P,E} <: Function
    pairs::P
    bin_edges::E
end
function (f::BinnedRDF)(sys, args...; kwargs...)
    unitless = unit(eltype(eltype(sys.coords))) == NoUnits &&
               eltype(f.bin_edges) <: Unitful.Quantity
    edges = unitless ? ustrip.(u"nm", f.bin_edges) : f.bin_edges
    return binned_rdf(sys.coords, sys.boundary, f.pairs, edges)
end
Xisto.depends_on_parameters(::BinnedRDF) = false
Xisto.uses_neighbors(::BinnedRDF) = false
# A histogram is piecewise constant in the coordinates: its derivative is zero almost
#   everywhere, but the derivative of its average is not (pairs cross the bin edges), so it
#   has no usable coordinate term; `SmoothedRDF` has one.
Xisto.observable_coordinate_gradient(::BinnedRDF, sys, neighbors) = throw(ArgumentError(
    "the binned RDF has no derivative in the coordinates, which trained constraint-geometry " *
    "parameters need; use SmoothedRDF (water_targets(...; rdf_observable=:smoothed))"))

# ---------------------------------------------------------------------------------------
# A kernel-smoothed RDF: differentiable in the coordinates, so that it
#   has a direct term when constraint-geometry parameters move the atoms. Each pair
#   distance r is spread by a compact smooth kernel of half-width w (the quintic smoothstep:
#   its CDF S(t) = s³(10 − 15s + 6s²), s = (t + 1)/2, t = (r′ − r)/w ∈ [−1, 1], a C²
#   function; the density is Beta(3, 3) on [r − w, r + w], standard deviation w/√7). A pair
#   adds S((hi − r)/w) − S((lo − r)/w) to the bin [lo, hi) instead of 1 if lo ≤ r < hi, so
#   the smoothed RDF tends to `binned_rdf` as w → 0, and it is normalised the same way.

smoothstep_cdf(t) = t <= -1 ? zero(t) : t >= 1 ? one(t) :
    (s = (t + 1) / 2; s^3 * (10 - 15s + 6s^2))
smoothstep_density(t) = abs(t) >= 1 ? zero(t) : (s = (t + 1) / 2; 15 * s^2 * (1 - s)^2)

plain_ratio(x) = x isa Unitful.Quantity ? Float64(uconvert(NoUnits, x)) : Float64(x)

"""
Loop of `smoothed_rdf` and its coordinate gradient: calls `add!(bin, c, dc_dr, i, j, r̂)`
for every pair `(i, j)` and bin it reaches, with the pair's weight `c` in the bin and its
derivative with respect to r (r̂ the unit vector from i to j, plain numbers).
"""
function smoothed_rdf_pairs(add!::F, coords, boundary, pairs, bin_edges, width) where {F}
    width > zero(width) || throw(ArgumentError("the RDF kernel width must be positive"))
    n_bins = length(bin_edges) - 1
    near = near_pair_test(coords, boundary, last(bin_edges) + width)
    smoothed_rdf_pairs(add!, near, coords, boundary, pairs, bin_edges, width, n_bins)
    return nothing
end

# Function arguments that are only passed on are not specialised on unless typed
function smoothed_rdf_pairs(add!::F, near::N, coords, boundary, pairs, bin_edges, width,
                            n_bins) where {F, N}
    for (i, j) in pairs
        near(i, j) && smoothed_rdf_pair(add!, coords, boundary, i, j, bin_edges, width, n_bins)
    end
    return nothing
end

"""
A test of a pair `(i, j)` that passes every pair whose atoms are less than `reach` apart
(minimum image, with a margin for rounding): in a finite orthorhombic box a branch-free
bound on their squared distance, so that most pairs out of range cost less than `vector`;
in any other box always true.
"""
function near_pair_test(coords, boundary, reach)
    boundary isa Union{CubicBoundary, RectangularBoundary} &&
        all(isfinite, boundary.side_lengths) || return (i, j) -> true
    u = unit(first(boundary.side_lengths))
    sides = Float64.(ustrip.(u, boundary.side_lengths))
    bound = Float64(ustrip(u, reach))^2 * (1 + 1e-9)
    return function (i, j)
        d = Float64.(ustrip.(u, coords[j] .- coords[i]))
        d = d .- sides .* round.(d ./ sides)
        # `!(… >= …)` so that a NaN distance is passed on, as without the test
        return !(sum(abs2, d) >= bound)
    end
end

function smoothed_rdf_pair(add!::F, coords, boundary, i, j, bin_edges, width,
                           n_bins) where {F}
    dr = vector(coords[i], coords[j], boundary)
    r = norm(dr)
    (r <= first(bin_edges) - width || r >= last(bin_edges) + width) && return nothing
    # searchsortedlast(bin_edges, r - width) and searchsortedfirst(bin_edges, r + width) - 1
    lo = sorted_edge_index(bin_edges, r - width)
    hi = lo
    while hi < length(bin_edges) && bin_edges[hi + 1] < r + width
        hi += 1
    end
    first_bin, last_bin = max(1, lo), min(n_bins, hi)
    r̂ = Float64.(ustrip.(dr ./ r))
    for b in first_bin:last_bin
        t_lo = plain_ratio((bin_edges[b] - r) / width)
        t_hi = plain_ratio((bin_edges[b + 1] - r) / width)
        c = smoothstep_cdf(t_hi) - smoothstep_cdf(t_lo)
        # d/dr of S((e − r)/w) is −S′((e − r)/w)/w
        dc_dr = (smoothstep_density(t_lo) - smoothstep_density(t_hi)) /
                Float64(ustrip(width))
        add!(b, c, dc_dr, i, j, r̂)
    end
    return nothing
end

"""
`searchsortedlast(edges, x)` for sorted `edges`, walking from where `x` would be if they
were evenly spaced (faster than bisection for the few lookups a pair needs).
"""
function sorted_edge_index(edges, x)
    n = length(edges)
    guess = plain_ratio((x - first(edges)) / (last(edges) - first(edges))) * (n - 1)
    isfinite(guess) || return searchsortedlast(edges, x)
    k = clamp(floor(Int, clamp(guess, -1, n)) + 1, 0, n)
    while k > 0 && edges[k] > x
        k -= 1
    end
    while k < n && edges[k + 1] <= x
        k += 1
    end
    return k
end

"""The normalisation of `binned_rdf` per bin: V / (number of pairs × shell volume)."""
function rdf_normalisation(boundary::Molly.AbstractBoundary{D, T}, pairs,
                           bin_edges) where {D, T}
    lo, hi = @views bin_edges[1:end-1], bin_edges[2:end]
    shell_volumes = D == 3 ? (T(4π / 3) .* (hi .^ 3 .- lo .^ 3)) :
                             (T(π) .* (hi .^ 2 .- lo .^ 2))
    return Float64.(ustrip.(NoUnits, volume(boundary) ./ (length(pairs) .* shell_volumes)))
end

"""
    smoothed_rdf(coords, boundary, pairs, bin_edges, width)

The kernel-smoothed RDF over the atom `pairs` on the bins of `bin_edges` (see above),
normalised as [`binned_rdf`](@ref). `width` is the kernel half-width, in the units of the
bin edges.
"""
function smoothed_rdf(coords, boundary::Molly.AbstractBoundary{D, T}, pairs, bin_edges,
                      width) where {D, T}
    last(bin_edges) <= minimum(Molly.box_sides(boundary)) / T(2) ||
        throw(ArgumentError("RDF range exceeds half the shortest box side"))
    eligible = pairs isa AbstractVector ? pairs : collect(pairs)
    isempty(eligible) && throw(ArgumentError("RDF needs at least one eligible pair"))
    counts = zeros(length(bin_edges) - 1)
    smoothed_rdf_pairs((b, c, _, _, _, _) -> (counts[b] += c), Array(coords), boundary,
                       eligible, bin_edges, width)
    return T.(counts .* rdf_normalisation(boundary, eligible, bin_edges))
end

"""
The derivative of `smoothed_rdf` with respect to the coordinates (plain numbers, per nm on
a unitless system): one vector of per-atom 3-vectors per bin.
"""
function smoothed_rdf_coordinate_gradient(coords, boundary, pairs, bin_edges, width)
    eligible = pairs isa AbstractVector ? pairs : collect(pairs)
    normalisation = rdf_normalisation(boundary, eligible, bin_edges)
    gradient = [zeros(SVector{3, Float64}, length(coords)) for _ in normalisation]
    smoothed_rdf_pairs(Array(coords), boundary, eligible, bin_edges, width) do b, _, dc_dr, i, j, r̂
        g = normalisation[b] * dc_dr * r̂
        gradient[b][j] += g
        gradient[b][i] -= g
    end
    return gradient
end

"""
    SmoothedRDF(pairs, bin_edges; width=(bin_edges[2] - bin_edges[1]) / 2)

The kernel-smoothed RDF over `pairs` as an observable, a drop-in alternative to
[`BinnedRDF`](@ref) with the same bins: parameter-independent (Xisto uses the logged
values unless a coordinate map moves the frames), with an analytic coordinate gradient for
the direct term of constraint-geometry parameters. The default half-width of half a bin
makes the kernel's standard deviation w/√7 ≈ 0.19 bin widths: it broadens the bins' own
resolution (a box of standard deviation 0.29 bin widths) by about 20 %, far below the width
of any RDF feature, while every pair distance lies within w of a bin edge, so every pair
contributes to the derivative. Unitful bin edges and width are taken in nm on unitless
systems, as `BinnedRDF`'s.
"""
struct SmoothedRDF{P,E,W} <: Function
    pairs::P
    bin_edges::E
    width::W
end
SmoothedRDF(pairs, bin_edges; width=(bin_edges[2] - bin_edges[1]) / 2) =
    SmoothedRDF(pairs, bin_edges, width)

"""Bin edges and width in the length unit of `sys` (nm on a unitless system)."""
function rdf_lengths(sys, edges, width)
    unit(eltype(eltype(sys.coords))) == NoUnits && eltype(edges) <: Unitful.Quantity ||
        return edges, width
    return ustrip.(u"nm", edges), ustrip(u"nm", width)
end

(f::SmoothedRDF)(sys, args...; kwargs...) =
    smoothed_rdf(sys.coords, sys.boundary, f.pairs, rdf_lengths(sys, f.bin_edges, f.width)...)
Xisto.depends_on_parameters(::SmoothedRDF) = false
Xisto.uses_neighbors(::SmoothedRDF) = false
Xisto.observable_coordinate_gradient(f::SmoothedRDF, sys, neighbors) =
    smoothed_rdf_coordinate_gradient(sys.coords, sys.boundary, f.pairs,
                                     rdf_lengths(sys, f.bin_edges, f.width)...)
