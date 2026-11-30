using Xisto
using Xisto: template_states, thermo_state_with_system
include(joinpath(@__DIR__, "finite_difference_helpers.jl"))
include(joinpath(@__DIR__, "..", "examples", "water_temperature", "water_temperature.jl"))

# Enzyme gradients of the reduced potential against central finite differences on Molly
# master, at the 28 C rung of the water example's systems (CPU, Float64 copy). The PME case
# gates the charge gradients, which an earlier implementation got 0.38% wrong. Ethanol:
# finite_difference_ethanol_checks.jl.

middle_water_state(method; rigid_water=true) =
    water_thermo_states(water_system(
        water_force_field(); array_type=Array, nonbonded_method=method,
        rigid_water))[MIDDLE_STATE]

@testset "water RF: every parameter family against finite differences" begin
    # Flexible water, so that the bonded families are parameters
    ts = middle_water_state(
        SetupCoulombReactionField(solvent_dielectric=FT(78.3));
        rigid_water=false)
    families = check_every_family("water RF", ts)
    @test issubset((:charge, :sigma, :epsilon, :dexp_alpha, :bond_k, :angle_k), families)
end

@testset "water PME: Enzyme against finite differences" begin
    ts = middle_water_state(SetupPME())
    names = parameter_names(molly_gradient_context([ts]))
    charges = filter(name -> occursin(FD_FAMILIES.charge, name), names)
    results = enzyme_and_fd(
        ts, vcat(charges, "atom_O1_σ", "atom_O1_ϵ", "inter_DEXP_alpha"))
    for r in results
        report("water PME", r)
        @test relative_error(r) <= FD_RTOL
    end
    # The PME part: the total minus the same system without its PME
    without_pme = thermo_state_with_system(ts, System(ts.system; general_inters=Tuple(
        filter(inter -> !(inter isa PME), ts.system.general_inters))))
    for (total, rest) in zip(results, enzyme_and_fd(without_pme, charges))
        report("PME part", (name=total.name, enzyme=total.enzyme - rest.enzyme,
                            fd=total.fd - rest.fd))
    end
end

# The solvated self-solvation leg with PME: every λ state has its own PME, with the
#   decoupled water's charges scaled by the electrostatic coupling c. At a partly charged
#   state (λ = 8/11, c = 5/11) and an uncharged, partly coupled one (λ = 4/11, steric
#   coupling 8/11): the charges, σ and ϵ of both atom types.
@testset "water PME λ states: Enzyme against finite differences" begin
    legs = water_self_solvation_ensembles(water_force_field(); array_type=Array,
                                          nonbonded_method=SetupPME())
    states = template_states(legs.solvated)
    for rung in (4, 8)
        ts = states[rung]
        @test count(inter -> inter isa PME, ts.system.general_inters) == 1
        names = filter(name -> any(family -> occursin(family, name),
                                   (FD_FAMILIES.charge, FD_FAMILIES.sigma, FD_FAMILIES.epsilon)),
                       parameter_names(molly_gradient_context([ts])))
        @test length(names) == 6
        for r in enzyme_and_fd(ts, names)
            report("PME λ=$(round(LAMBDA_SCHEDULE[rung]; digits=3))", r)
            if iszero(r.enzyme)
                @test abs(r.fd) <= FD_ZERO_ATOL
            else
                @test relative_error(r) <= FD_RTOL
            end
        end
    end
end
