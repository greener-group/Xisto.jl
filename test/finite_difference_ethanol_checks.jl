using Xisto

include(joinpath(@__DIR__, "finite_difference_helpers.jl"))
include(joinpath(@__DIR__, "fixtures", "ethanol_hydration.jl"))

# Every parameter family of the ethanol hydration fixture's λ states (Xisto's λ builder; solvated
# leg with reaction field, vacuum leg with plain Coulomb), on the CPU Float64 copy, against
# central finite differences on Molly master. Rung 1 is λ = 1; the middle rung exercises
# the soft-core and scaled-Coulomb paths at 0 < λ < 1.

ethanol_ladder(leg) = ethanol_thermo_states(ethanol_force_field(), leg; array_type=Array)

const MIDDLE_RUNG = cld(length(LAMBDA_SCHEDULE), 2)
const COMMON_FAMILIES = (:charge, :sigma, :epsilon, :dexp_alpha, :dexp_beta,
                         :dexp_weight_14, :coulomb_const, :coulomb_weight_14, :bond_k,
                         :bond_r0, :angle_k, :angle_θ0, :torsion_k, :torsion_phase)

@testset "ethanol solvated RF: every parameter family against finite differences" begin
    ladder = ethanol_ladder(:solvated)
    for rung in (1, MIDDLE_RUNG)
        λ = LAMBDA_SCHEDULE[rung]
        families = check_every_family("solvated λ=$(round(λ; digits=3))", ladder[rung])
        @test issubset((COMMON_FAMILIES..., :solvent_dielectric), families)
    end
end

@testset "ethanol vacuum: every parameter family against finite differences" begin
    ladder = ethanol_ladder(:vacuum)
    for rung in (1, MIDDLE_RUNG)
        λ = LAMBDA_SCHEDULE[rung]
        families = check_every_family("vacuum λ=$(round(λ; digits=3))", ladder[rung])
        @test issubset(COMMON_FAMILIES, families)
    end
end
