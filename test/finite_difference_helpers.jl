# Shared by the finite_difference_*_checks.jl files (included, not a test file):
# Enzyme gradients of the reduced potential against central finite differences, on the
# Float64 copy the production gradient context makes of a thermodynamic state.

using Printf
using Test
using Xisto: injected_reduced_potential, molly_gradient_context, parameter_names,
    reduced_potential_gradient, streaming_frame_neighbors

const FD_RTOL = 1e-6

# Parameter families of the three examples' RF systems, by name. `inter_CO_dist_cutoff`
# is not gated: the energy is not smooth in the cutoff.
const FD_FAMILIES = (
    charge=r"^atom_.*_charge$",
    sigma=r"^atom_.*_σ$",
    epsilon=r"^atom_.*_ϵ$",
    dexp_alpha=r"^inter_DEXP_alpha$",
    dexp_beta=r"^inter_DEXP_beta$",
    dexp_weight_14=r"^inter_DEXP_weight_14$",
    coulomb_const=r"^inter_CO_coulomb_const$",
    solvent_dielectric=r"^inter_CO_solvent_dielectric$",
    coulomb_weight_14=r"^inter_CO_weight_14$",
    bond_k=r"^inter_HB_.*_k$",
    bond_r0=r"^inter_HB_.*_r0$",
    angle_k=r"^inter_HA_.*_k$",
    angle_θ0=r"^inter_HA_.*_θ0$",
    torsion_k=r"^inter_PT_.*_k_\d+$",
    torsion_phase=r"^inter_PT_.*_phase_\d+$",
)

"""
Enzyme gradient and a fourth-order central finite difference for each named parameter.
The step is `1e-3 |value|` (`1e-3` for a zero value): on these energies (|u| ~ 1e4) a
step of `1e-5 |value|` leaves rounding errors above 1e-6 relative for small gradients
(solvent dielectric, torsion k, `weight_14`); the fourth-order stencil keeps the
truncation error of the steep families (σ, DEXP α) small at the larger step.
"""
function enzyme_and_fd(ts, names; select=nothing)
    ctx = molly_gradient_context([ts]; gradient_float_type=Float64)
    sys = ctx.thermo_states[1].system
    coords, boundary = sys.coords, sys.boundary
    _, neighbors = streaming_frame_neighbors(ctx, 1, coords, boundary)
    gradient = reduced_potential_gradient(
        ctx, 1, coords, boundary; active_only=false, neighbors)
    # `select(gradient)` may choose the names once the gradient is known
    names = isnothing(select) ? names : select(gradient)
    return map(names) do name
        value = ctx.params[name]
        h = iszero(value) ? 1e-3 : 1e-3 * abs(value)
        shifted(delta) = begin
            p = copy(ctx.params)
            p[name] = value + delta
            injected_reduced_potential(p, ctx, 1, coords, boundary, neighbors, 1)
        end
        fd = (-shifted(2h) + 8shifted(h) - 8shifted(-h) + shifted(-2h)) / 12h
        (name=name, enzyme=gradient[name], fd=fd)
    end
end

relative_error(r) = abs(r.enzyme - r.fd) / abs(r.fd)

# A family with an exactly zero Enzyme gradient for every member has no effect on the
# energy (e.g. `weight_14` without 1-4 pairs); its finite difference must then be
# rounding noise.
const FD_ZERO_ATOL = 1e-6

report(label, r) = @printf("%-20s %-32s enzyme %+.10e  fd %+.10e  rel %.2e\n",
                           label, r.name, r.enzyme, r.fd, relative_error(r))

"""
Gate every family present in `ts`: its member with the largest Enzyme gradient (so
the check is not limited by rounding) must match the finite difference to `FD_RTOL`.
Returns the families that affect the energy.
"""
function check_every_family(label, ts)
    names = parameter_names(molly_gradient_context([ts]))
    families = [(family, filter(name -> occursin(pattern, name), names))
                for (family, pattern) in pairs(FD_FAMILIES)]
    filter!(!isempty ∘ last, families)
    largest(gradient) = [members[argmax([abs(gradient[n]) for n in members])]
                         for (_, members) in families]
    active = Symbol[]
    for ((family, _), r) in zip(families, enzyme_and_fd(ts, nothing; select=largest))
        report(label, r)
        if iszero(r.enzyme)
            println("  ", family, ": no effect on the energy")
            @test abs(r.fd) <= FD_ZERO_ATOL
        else
            @test relative_error(r) <= FD_RTOL
            push!(active, family)
        end
    end
    return active
end
