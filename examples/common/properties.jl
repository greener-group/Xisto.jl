# Property recipes shared by the examples, on Xisto's general observable API: the dipole
#   statistics and their dielectric-constant estimator, and the volume statistics and their
#   isothermal-compressibility estimator. Both are fluctuation estimators, so each is a
#   `DerivedTarget` of one vector average. Then the secant compressibility of two mean
#   densities, the temperature trends (a property's level and slope over a ladder), and last
#   temperature derivatives along a ladder (α, C_p) and the enthalpy of vaporisation.

using Xisto
using LinearAlgebra
using Molly
using Unitful

"""
Dipole statistics `[Mx, My, Mz, |M|², V]` (nm·e, nm³) of one configuration, with the
molecules made whole first.
"""
function dielectric_statistics(coords, boundary, topology, charges; unwrap=true)
    host_coords = Array(coords)
    host_charges = Array(charges)
    whole_coords = unwrap ?
        Molly.unwrap_molecules(host_coords, boundary, topology) : host_coords
    dipole_raw = sum(whole_coords .* host_charges)
    dipole = unit(first(dipole_raw)) == NoUnits ?
        Float64.(dipole_raw) : Float64.(ustrip.(u"nm", dipole_raw))
    volume_raw = volume(boundary)
    volume_nm3 = unit(volume_raw) == NoUnits ?
        Float64(volume_raw) : Float64(ustrip(u"nm^3", volume_raw))
    return [dipole..., sum(abs2, dipole), volume_nm3]
end

dielectric_statistics(sys; unwrap=true) = dielectric_statistics(
    sys.coords, sys.boundary, sys.topology, charges(sys); unwrap)

"""The dipole statistics as an observable (see [`dielectric_statistics`](@ref))."""
struct DipoleStatistics <: Function end
(::DipoleStatistics)(sys, args...; kwargs...) = dielectric_statistics(sys)
Xisto.uses_neighbors(::DipoleStatistics) = false

# The θ-derivative of the statistics, which only the charges carry. Hand-written, because
#   it is exact and faster than Enzyme for this observable.
function Xisto.observable_gradient(::DipoleStatistics, sys, neighbors, active_names)
    atom_charges = Array(charges(sys))
    whole_coords = Molly.unwrap_molecules(sys.coords, sys.boundary, sys.topology)
    dipole = Float64.(sum(whole_coords .* atom_charges))
    return map(active_names) do name
        atoms = Xisto.parameter_atoms(sys, name; field=:charge)
        derivative = isempty(atoms) ? zeros(3) : Float64.(collect(sum(whole_coords[atoms])))
        [derivative..., 2dot(dipole, derivative), 0.0]
    end
end

# The coordinate derivative of the statistics, for constraint-geometry parameters (the map
#   moves the hydrogens, and with them the dipole): M = Σ qᵢ xᵢ over the unwrapped
#   molecules, each atom's image a translation of it, so ∂M/∂xᵢ = qᵢ and ∂|M|²/∂xᵢ = 2qᵢM;
#   the volume does not depend on the atoms.
function Xisto.observable_coordinate_gradient(::DipoleStatistics, sys, neighbors)
    atom_charges = Float64.(Array(charges(sys)))
    whole_coords = Molly.unwrap_molecules(sys.coords, sys.boundary, sys.topology)
    dipole = SVector{3}(Float64.(sum(whole_coords .* atom_charges)))
    axis(k) = SVector{3}(ntuple(i -> i == k ? 1.0 : 0.0, 3))
    return [[q * axis(1) for q in atom_charges], [q * axis(2) for q in atom_charges],
            [q * axis(3) for q in atom_charges], [2q * dipole for q in atom_charges],
            [zero(dipole) for _ in atom_charges]]
end

"""Dipole fluctuation parameter for an isotropic NPT system.

This estimator applies to tin-foil PME and Molly's atom/site-pair reaction field.
It does not apply to arbitrary molecular or global reaction-field formulations.
"""
function dipole_fluctuation_parameter(statistics, temperature)
    mean_dipole = @view statistics[1:3]
    fluctuation = statistics[4] - sum(abs2, mean_dipole)
    statistics[5] > 0 || throw(DomainError(statistics[5], "volume must be positive"))
    coulomb = ustrip(u"kJ * mol^-1 * nm", Molly.coulomb_const)
    thermal = ustrip(u"kJ * mol^-1", Unitful.R * temperature)
    thermal > 0 || throw(DomainError(temperature, "temperature must be positive"))
    return (4π * coulomb / (3thermal)) * fluctuation / statistics[5]
end

"""Relative dielectric constant for tin-foil PME or atom/site-pair reaction field."""
dielectric_constant(statistics, temperature) =
    1 + dipole_fluctuation_parameter(statistics, temperature)

"""The θ-gradient of `dielectric_constant` from the averaged statistics and their gradients."""
function dielectric_gradient(statistics, gradients, temperature)
    mean_dipole = @view statistics[1:3]
    fluctuation = statistics[4] - sum(abs2, mean_dipole)
    statistics[5] > 0 || throw(DomainError(statistics[5], "volume must be positive"))
    coulomb = ustrip(u"kJ * mol^-1 * nm", Molly.coulomb_const)
    thermal = ustrip(u"kJ * mol^-1", Unitful.R * temperature)
    thermal > 0 || throw(DomainError(temperature, "temperature must be positive"))
    prefactor = 4π * coulomb / (3thermal * statistics[5])
    return [
        prefactor * (
            gradient[4] - 2dot(mean_dipole, @view(gradient[1:3])) -
            fluctuation * gradient[5] / statistics[5])
        for gradient in gradients
    ]
end

# The dielectric constant is a fluctuation estimator, so its value applied to one frame is
#   constant; its equilibration series is the per-frame |M|², whose fluctuations define it.
dielectric_fluctuation_frame_value(statistics) = statistics[4]

"""Volume statistics `[V, V²]` (nm³, nm⁶) of one configuration."""
function volume_statistics(boundary)
    volume_raw = volume(boundary)
    volume_nm3 = unit(volume_raw) == NoUnits ?
        Float64(volume_raw) : Float64(ustrip(u"nm^3", volume_raw))
    return [volume_nm3, volume_nm3^2]
end

"""The volume statistics as an observable; parameter-independent, so Xisto uses the logged values."""
struct VolumeStatistics <: Function end
(::VolumeStatistics)(sys, args...; kwargs...) = volume_statistics(sys.boundary)
Xisto.depends_on_parameters(::VolumeStatistics) = false
Xisto.depends_on_coordinates(::VolumeStatistics) = false

# k_B T in GPa nm³, so that κ_T = var(V)/(k_B T ⟨V⟩) comes out in GPa⁻¹ with V in nm³.
function thermal_energy_gpa_nm3(temperature)
    thermal = ustrip(u"GPa * nm^3", Unitful.k * temperature)
    thermal > 0 || throw(DomainError(temperature, "temperature must be positive"))
    return thermal
end

"""
Isothermal compressibility κ_T = (⟨V²⟩ − ⟨V⟩²)/(k_B T ⟨V⟩) in GPa⁻¹ from the averaged
volume statistics of an NPT ensemble at `temperature`.
"""
function isothermal_compressibility(statistics, temperature)
    statistics[1] > 0 || throw(DomainError(statistics[1], "volume must be positive"))
    return (statistics[2] - statistics[1]^2) /
           (thermal_energy_gpa_nm3(temperature) * statistics[1])
end

"""
The θ-gradient of `isothermal_compressibility` from the averaged statistics and their
gradients. The volume has no explicit parameter dependence, so the gradients are the
reweighting terms alone.
"""
function isothermal_compressibility_gradient(statistics, gradients, temperature)
    volume_, volume_squared = statistics[1], statistics[2]
    volume_ > 0 || throw(DomainError(volume_, "volume must be positive"))
    thermal = thermal_energy_gpa_nm3(temperature)
    # ∂κ/∂⟨V⟩ = −(⟨V⟩² + ⟨V²⟩)/(k_B T ⟨V⟩²), ∂κ/∂⟨V²⟩ = 1/(k_B T ⟨V⟩)
    return [
        (gradient[2] - (volume_ + volume_squared / volume_) * gradient[1]) /
        (thermal * volume_)
        for gradient in gradients
    ]
end

# As the dielectric constant, κ_T applied to one frame is constant; its equilibration
#   series is the per-frame volume, whose fluctuations define it.
compressibility_fluctuation_frame_value(statistics) = statistics[1]

#=
Secant compressibility: κ_s = ln(⟨ρ⟩_high / ⟨ρ⟩_low) / ΔP, the mean
compressibility between two pressures at one temperature, from the mean densities of two
NPT ensembles. It needs a second ensemble at the higher pressure, but its parameter gradient
is far less noisy than the fluctuation κ_T's (TIP3P water at 25 °C, 1 → 1000 bar: about 0.1
tolerances per unit Fisher–Rao distance from 3–6 ns of the extra ensemble, against 0.34 for
κ_T from a 60 ns ladder). Mean densities are plain averages, so
its gradient is the reweighting gradient of each density.
=#

"""
    secant_compressibility(low_density, high_density, pressure_difference)

`ln(high_density / low_density) / pressure_difference`: the secant compressibility, in the
inverse unit of `pressure_difference` (a plain number), from two densities in one unit.
"""
secant_compressibility(low_density, high_density, pressure_difference) =
    log(high_density / low_density) / pressure_difference

"""
    secant_compressibility_target(high, low; pressure_difference, reference, scale, family,
                                  label)

A one-entry `DerivedTarget`: [`secant_compressibility`](@ref) in GPa⁻¹ of the density
averages `low` and `high` (`EnsembleAverage`s of a `DensityLogger`, usually of two
ensembles) at pressures `pressure_difference` (a pressure) apart. `high` is the first
input because the equilibration report follows a derived target's first input, and the
high-pressure ensemble is the one this target alone reads.
"""
function secant_compressibility_target(high::EnsembleAverage, low::EnsembleAverage;
                                       pressure_difference, reference, scale, family,
                                       label)
    difference = ustrip(u"GPa", 1.0 * pressure_difference)    # in Float64
    difference > 0 || throw(ArgumentError(
        "the high-pressure density must be at the higher pressure"))
    # ∂κ_s/∂θ = (∇ρ_high/ρ_high − ∇ρ_low/ρ_low)/ΔP
    return DerivedTarget((ρ_high, ρ_low) -> secant_compressibility(ρ_low, ρ_high, difference),
                         high, low;
                         gradient=((ρ_high, ρ_low), (g_high, g_low)) ->
                             (g_high ./ ρ_high .- g_low ./ ρ_low) ./ difference,
                         reference, scale, family, labels=[label])
end

#=
Temperature trends. Within a family the loss is the weighted mean of the squared
residuals, so for N equally weighted per-temperature points it is r̄² + var(r): a wrong
slope enters only through var(r), with an implicit tolerance of about tol/σ_T (σ_T the
spread of the temperatures), several times the experimental slope for density and the
dielectric constant. A trend target splits the series into the least-squares straight line
through f_i against T_i, centred at T̄ = mean(T_i): its level (the line at T̄) and its slope.
Both are linear functionals of the f_i, orthogonal for equal weights (Σ w_i = 0), and the
experimental reference is the same functional of the experimental values at the same
temperatures, so the curvature of the experimental curve biases neither. Only per-state
averages enter, no fluctuation formula.
=#

"""The slope tolerance of a trend target as a fraction of |experimental slope|."""
const TREND_SLOPE_TOLERANCE = 0.5

"""
    trend_slope_weights(temperatures)

The least-squares slope as weights, `w_i = (T_i − T̄)/Σ_j (T_j − T̄)²` (`Σ w_i = 0`,
`Σ w_i T_i = 1`). Only temperature differences enter, so °C and K give the same weights.
"""
function trend_slope_weights(temperatures)
    deviations = Float64.(temperatures) .- sum(Float64, temperatures) / length(temperatures)
    spread = sum(abs2, deviations)
    spread > 0 || throw(ArgumentError("a trend needs at least two distinct temperatures"))
    return deviations ./ spread
end

"""
    temperature_trend(values, temperatures; form)

`[level, slope]` of `values` at `temperatures`, from the least-squares line through f_i
against T_i. `form = :linear`: f_i = values[i], the level mean(f) and the slope Σ w_i f_i
([`trend_slope_weights`](@ref)), in the values' unit (per temperature unit). `form = :log`:
f_i = ln values[i], the level exp(mean(f)) (the geometric mean, the fitted curve at T̄) in
the values' unit and the slope Σ w_i f_i = d ln(value)/dT.
"""
function temperature_trend(values, temperatures; form)
    form in (:linear, :log) ||
        throw(ArgumentError("a trend's form is :linear or :log, got $(form)"))
    f = form == :log ? log.(values) : Float64.(values)
    level = sum(f) / length(f)
    return [form == :log ? exp(level) : level, sum(trend_slope_weights(temperatures) .* f)]
end

"""
    temperature_trend_target(averages, temperatures; value, gradient, experiment, form,
                             level_tolerance, slope_tolerance=TREND_SLOPE_TOLERANCE,
                             family, labels)

A `DerivedTarget` with two entries, the level and the slope ([`temperature_trend`](@ref)) of
a property at `temperatures`, one per per-state `EnsembleAverage` of `averages`.
`value(i, a)` is the property at temperature i from its average `a`, and
`gradient(i, a, g)` its parameter gradient from the average's gradient `g` (one element per
active parameter, as `DerivedTarget` passes them); the trend's gradient is the same linear
combination of these (through the logarithm for `form = :log`). The reference applies the
same functional to `experiment`, the experimental values at the same temperatures; the
tolerances are `level_tolerance` × |reference level| and `slope_tolerance` ×
|reference slope|. `labels` names the level and the slope.
"""
function temperature_trend_target(averages, temperatures; value, gradient, experiment, form,
                                  level_tolerance, slope_tolerance=TREND_SLOPE_TOLERANCE,
                                  family, labels)
    n = length(averages)
    length(temperatures) == length(experiment) == n || throw(ArgumentError(
        "a trend needs one temperature and one experimental value per average"))
    weights = trend_slope_weights(temperatures)
    reference = temperature_trend(experiment, temperatures; form)
    property(a) = [value(i, a[i]) for i in 1:n]
    function trend_gradient(a, g)
        v = property(a)
        # ∂f_i/∂θ: the property's gradient, over the property for the log form.
        df = [form == :log ? gradient(i, a[i], g[i]) ./ v[i] : gradient(i, a[i], g[i])
              for i in 1:n]
        level = sum(df) ./ n
        form == :log && (level = level .* temperature_trend(v, temperatures; form)[1])
        slope = sum(weights .* df)
        return [[level[p], slope[p]] for p in eachindex(level)]
    end
    return DerivedTarget((a...) -> temperature_trend(property(a), temperatures; form),
                         averages...; gradient=trend_gradient, reference,
                         scale=[level_tolerance * abs(reference[1]),
                                slope_tolerance * abs(reference[2])],
                         family, labels)
end

"""
    density_trend_target(ensemble, states, temperatures_c, experiment; family, labels,
                         level_tolerance=0.005, slope_tolerance=TREND_SLOPE_TOLERANCE)

The density trend (linear form, kg/L and kg/L/K) of `ensemble` in the states `states` at
`temperatures_c` (°C), against the experimental densities `experiment` (kg/L). The level
tolerance is 0.5% of the level, as the per-temperature density targets'.
"""
function density_trend_target(ensemble, states, temperatures_c, experiment; family, labels,
                              level_tolerance=0.005, slope_tolerance=TREND_SLOPE_TOLERANCE)
    averages = [EnsembleAverage(ensemble, DensityLogger(1); state) for state in states]
    to_kgl = ustrip(u"kg/L", 1.0 * first(averages).unit)
    return temperature_trend_target(averages, temperatures_c;
        value=(_, density) -> to_kgl * density, gradient=(_, _, g) -> to_kgl .* g,
        experiment, form=:linear, level_tolerance, slope_tolerance, family, labels)
end

"""
    dielectric_trend_target(ensemble, states, temperatures_c, temperatures, experiment;
                            level_tolerance, family, labels,
                            slope_tolerance=TREND_SLOPE_TOLERANCE)

The dielectric-constant trend (log form) of `ensemble` in the states `states` at
`temperatures_c` (°C), against the experimental constants `experiment`: the level is the
geometric mean of ε (the fitted curve at T̄), its tolerance `level_tolerance` × the
reference level (the per-temperature targets' relative tolerance); the slope is
d ln ε/dT in K⁻¹. `temperatures` are the states' temperatures, at which
[`dielectric_constant`](@ref) evaluates each state.
"""
function dielectric_trend_target(ensemble, states, temperatures_c, temperatures, experiment;
                                 level_tolerance, family, labels,
                                 slope_tolerance=TREND_SLOPE_TOLERANCE)
    averages = [EnsembleAverage(ensemble, DipoleStatistics(); state) for state in states]
    return temperature_trend_target(averages, temperatures_c;
        value=(i, m) -> dielectric_constant(m, temperatures[i]),
        gradient=(i, m, g) -> dielectric_gradient(m, g, temperatures[i]),
        experiment, form=:log, level_tolerance, slope_tolerance, family, labels)
end

#=
Temperature derivatives along a ladder: the thermal expansion coefficient
α = −d ln ρ/dT and the heat capacity C_p = dH/dT from the per-state averages of a
temperature ladder, by finite differences across neighbouring states, instead of their
fluctuation estimators (⟨HV⟩ − ⟨H⟩⟨V⟩ and ⟨H²⟩ − ⟨H⟩²). Like the trends, they need only
per-state averages, whose replay gradients are the plain reweighting (and direct) terms. The
derivative at a state is that of the polynomial through it and its neighbours: for three
states the non-uniform central difference, exact for a quadratic, so the curvature of the
property biases nothing and only its third derivative enters, by h²/6 for a spacing h.
=#

"""
    derivative_weights(temperatures, at)

Weights `w` with `Σ w_i f(T_i) = f′(at)` for every polynomial `f` of degree below
`length(temperatures)` (the derivative of the Lagrange interpolant at `at`): for
`(at − h, at, at + h)` the central difference `(−1, 0, 1)/2h`. The temperatures must be
distinct.
"""
function derivative_weights(temperatures, at)
    x = Float64.(temperatures)
    n = length(x)
    n >= 2 && allunique(x) ||
        throw(ArgumentError("a derivative needs at least two distinct temperatures"))
    # ℓ_j′(at) = Σ_{m ≠ j} 1/(x_j − x_m) Π_{k ≠ j, m} (at − x_k)/(x_j − x_k)
    return [sum(m == j ? 0.0 :
                prod((at - x[k]) / (x[j] - x[k]) for k in 1:n if k != j && k != m;
                     init=1.0) / (x[j] - x[m])
                for m in 1:n) for j in 1:n]
end

"""
    temperature_derivative_target(averages, temperatures; at, value, gradient,
                                  form=:linear, factor=1.0, offset=0.0, reference, scale,
                                  family, label)

A one-entry `DerivedTarget`: `factor × df/dT + offset` at the temperature `at`, the
derivative ([`derivative_weights`](@ref)) of f through the per-state `EnsembleAverage`s
`averages` at `temperatures` (in K, or any unit of temperature differences that `at` shares),
with f_i = `value(i, a)` (`form = :linear`) or its logarithm (`:log`). `gradient(i, a, g)`
is the parameter gradient of `value(i, a)` from the average's gradient `g` (as
[`temperature_trend_target`](@ref)'s); the target's gradient is the same weighted sum.
"""
function temperature_derivative_target(averages, temperatures; at, value, gradient,
                                       form=:linear, factor=1.0, offset=0.0, reference,
                                       scale, family, label)
    form in (:linear, :log) ||
        throw(ArgumentError("a derivative's form is :linear or :log, got $(form)"))
    length(averages) == length(temperatures) || throw(ArgumentError(
        "a derivative needs one temperature per average"))
    weights = derivative_weights(temperatures, at)
    f(i, a) = form == :log ? log(value(i, a)) : value(i, a)
    df(i, a, g) = form == :log ? gradient(i, a, g) ./ value(i, a) : gradient(i, a, g)
    return DerivedTarget(
        (a...) -> factor * sum(weights[i] * f(i, a[i]) for i in eachindex(weights)) + offset,
        averages...;
        gradient=(a, g) -> factor .* sum(weights[i] .* df(i, a[i], g[i])
                                         for i in eachindex(weights)),
        reference, scale, family, labels=[label])
end

"""
    vaporization_enthalpy_target(average, temperature; reference, scale, family, label)

A one-entry `DerivedTarget`: the enthalpy of vaporisation `ΔH_vap = RT − ⟨(U + pV)/N⟩` in
kJ/mol of a liquid of rigid molecules at `temperature`, from `average`, an `EnsembleAverage`
of `ReducedPotential(per=N)` (N molecules). The vapour is the ideal gas of the same rigid
molecules: no intramolecular potential energy, `pV = RT` per mole, and the kinetic energies
of the two phases cancel. Its gradient is minus the average's.
"""
function vaporization_enthalpy_target(average::EnsembleAverage, temperature; reference,
                                      scale, family, label)
    to_kj_per_mol = ustrip(u"kJ/mol", 1.0 * average.unit)
    thermal = ustrip(u"kJ/mol", Unitful.R * temperature)
    return DerivedTarget(h -> thermal - to_kj_per_mol * h, average;
                         gradient=(_, g) -> -to_kj_per_mol .* g[1], reference, scale,
                         family, labels=[label])
end
