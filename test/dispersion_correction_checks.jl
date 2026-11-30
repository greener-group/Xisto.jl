using Test

using Xisto
using Xisto: DispersionCorrection, MollyGradientContext, candidate_geometry_mbar_reduced_potentials,
    geometry_mbar_gradient_rows!, injected_system, mbar_hamiltonian_groups,
    molly_gradient_context, parameter_index, parameter_names, with_active_indices
using Molly
using Unitful
include(joinpath(@__DIR__, "..", "examples", "common", "barostat.jl"))
include(joinpath(@__DIR__, "..", "examples", "common", "dispersion_correction.jl"))
include(joinpath(@__DIR__, "..", "examples", "common", "lambda_ladder.jl"))

# The long-range dispersion corrections in the replay, Lennard-Jones and double
#   exponential, plain and λ-scaled, with the reaction field and with PME (the λ ladders
#   through the replay partition): at parameters moved
#   away from the force field's (as a trained epoch has them) and at a frame volume other
#   than the template's, each state's replayed reduced potential holds the correction that
#   Molly builds afresh from the injected atoms (and α, β), and the replay's analytic
#   gradient rows match central finite differences of the replayed reduced potentials, both
#   in total and in the correction's part (the difference to the same states without it).

const INPUT_DIR = get(ENV, "XISTO_INPUT_DIR", normpath(joinpath(@__DIR__, "..")))
const FT = Float32
const WATER_PDB = joinpath(INPUT_DIR, "structures", "water_garnet.pdb")
const WATER_FF = MolecularForceField(joinpath(INPUT_DIR, "ffields", "water_garnet.xml");
    float_type=FT, units=true,
    custom_residue_templates=joinpath(INPUT_DIR, "ffields", "water_residues_garnet.xml"))
const WATER = 1:3                                 # the decoupled molecule of the λ states
const LAMBDAS = FT.((1.0, 0.4, 0.0))
const INTEGRATOR = first(tss_integrators(; dt=FT(2)u"fs", temperature=FT(298.15)u"K",
    pressure=FT(1)u"bar", float_type=FT, is_vacuum=false,
    boundary=CubicBoundary(FT(3)u"nm")))
const FD_RTOL = 1e-6

"""The Garnet water box with `nonbonded_method`, its double exponential or a Lennard-Jones
on the same atoms (`lj`), with or without the dispersion correction of its sterics."""
function water_box(; nonbonded_method, lj, dispersion_correction)
    dexp_box = base_tss_system(WATER_PDB, Array; ff=WATER_FF, float_type=FT,
                               constraints=:none, nonbonded_method, dispersion_correction)
    lj || return dexp_box
    dexp, coulomb = dexp_box.pairwise_inters
    sterics = LennardJones(cutoff=dexp.cutoff, use_neighbors=dexp.use_neighbors,
                           shortcut=dexp.shortcut, σ_mixing=dexp.σ_mixing,
                           ϵ_mixing=dexp.ϵ_mixing, weight_special=dexp.weight_special)
    others = filter(!(inter -> inter isa DispersionCorrection), dexp_box.general_inters)
    correction = dispersion_correction ? (LJDispersionCorrection(
        dexp_box.atoms, sterics.cutoff, sterics.σ_mixing, sterics.ϵ_mixing),) : ()
    return System(dexp_box; pairwise_inters=(sterics, coulomb),
                  general_inters=(others..., correction...))
end

box_state(box) = [ThermoState(box, deepcopy(INTEGRATOR); temperature=FT(298.15)u"K",
                              pressure=FT(1)u"bar", name="box")]
lambda_states(box) = alchemical_tss_states(box, WATER, INTEGRATOR, Array;
                                           lambda_schedule=collect(LAMBDAS))

# The correction Molly builds from atoms `atoms` (with injected σ, ϵ and λ) and the injected
#   α and β, the type and settings of the state's correction `c`, and its energy at volume V.
fresh(c::LJDispersionCorrection, atoms, params) =
    LJDispersionCorrection(atoms, c.cutoff, c.σ_mix, c.ϵ_mix)
fresh(c::Molly.LJDispersionCorrectionλ, atoms, params) = Molly.LJDispersionCorrectionλ(
    atoms, c.cutoff, c.λ_mix, c.σ_mix, c.ϵ_mix; scheduler=c.scheduler)
fresh(c::DExpDispersionCorrection, atoms, params) = DExpDispersionCorrection(
    atoms, c.cutoff, params["inter_DEXP_alpha"], params["inter_DEXP_beta"], c.σ_mix, c.ϵ_mix)
fresh(c::Molly.DExpDispersionCorrectionλ, atoms, params) = Molly.DExpDispersionCorrectionλ(
    atoms, c.cutoff, params["inter_DEXP_alpha"], params["inter_DEXP_beta"], c.λ_mix,
    c.σ_mix, c.ϵ_mix; scheduler=c.scheduler)
correction_energy(c::Union{LJDispersionCorrection, Molly.LJDispersionCorrectionλ}, V) =
    (c.factor_6 + c.factor_12) / V + c.energy_const
correction_energy(c::Union{DExpDispersionCorrection, Molly.DExpDispersionCorrectionλ}, V) =
    c.factor / V + c.energy_const

"""
The replayed reduced potentials of every state of `ctx` at the template coordinates in
`boundary`, and their analytic gradient rows over the active parameters, at `params`.
"""
function replayed(ctx, params, boundary)
    targets = collect(eachindex(ctx.thermo_states))
    coords = ctx.thermo_states[1].system.coords
    u = replayed_values(ctx, params, boundary)
    rows = [zeros(1, length(ctx.active_indices)) for _ in targets]
    geometry_mbar_gradient_rows!(rows, 1, ctx, coords, boundary, targets, params,
                                 mbar_hamiltonian_groups(ctx, targets))
    return u, [vec(r) for r in rows]
end

"""
Check the replay of `corrected` states (with the correction) against the same `plain`
states (without): every atom σ and ϵ with a nonzero ϵ (and the double exponential's α and
β) moved by 3%, the box stretched by 2%.
"""
function check_replay(corrected, plain)
    ctx = molly_gradient_context(corrected; gradient_float_type=Float64)
    names = filter(parameter_names(ctx)) do name
        (endswith(name, "_σ") || endswith(name, "_ϵ")) &&
            !iszero(ctx.params[replace(name, r"_σ$" => "_ϵ")]) ||
            name in ("inter_DEXP_alpha", "inter_DEXP_beta")
    end
    active = [parameter_index(ctx.params, name) for name in names]
    ctx = with_active_indices(ctx, active)
    plain_ctx = with_active_indices(
        molly_gradient_context(plain; gradient_float_type=Float64), active)
    @test parameter_names(plain_ctx) == parameter_names(ctx)
    if length(corrected) > 1
        @test !isnothing(ctx.partition) && !isnothing(plain_ctx.partition)
    end
    params = copy(ctx.params)
    for name in names
        params[name] *= 1.03
    end
    template = ctx.thermo_states[1].system
    boundary = CubicBoundary(1.02 * template.boundary.side_lengths[1])
    u, rows = replayed(ctx, params, boundary)
    u_plain, rows_plain = replayed(plain_ctx, params, boundary)

    # The correction in each replayed state is the one built afresh at the injected values,
    #   at the frame's volume.
    for (k, ts) in pairs(ctx.thermo_states)
        c = only(filter(inter -> inter isa DispersionCorrection, ts.system.general_inters))
        atoms = injected_system(ctx, params, k, template.coords, boundary).atoms
        expected = ts.beta * correction_energy(fresh(c, atoms, params), volume(boundary))
        @test isapprox(u[k] - u_plain[k], expected; rtol=1e-8)
        @test !isapprox(expected, ts.beta * correction_energy(c, volume(boundary)); rtol=1e-6)
    end
    # The partition replays the states as the whole systems do.
    if !isnothing(ctx.partition)
        whole_u, whole_rows = replayed(MollyGradientContext(ctx; partition=nothing), params,
                                       boundary)
        @test isapprox(u, whole_u; rtol=1e-11)
        @test all(isapprox.(rows, whole_rows; rtol=1e-10))
    end

    # The analytic gradient rows against fourth-order central differences.
    for (j, name) in pairs(names)
        h = 1e-3 * abs(params[name])
        shifted(delta) = let p = copy(params)
            p[name] += delta
            (replayed_values(ctx, p, boundary), replayed_values(plain_ctx, p, boundary))
        end
        (up2, pp2), (up1, pp1), (um1, pm1), (um2, pm2) = shifted.((2h, h, -h, -2h))
        fd = (-up2 .+ 8up1 .- 8um1 .+ um2) ./ 12h
        fd_correction = fd .- (-pp2 .+ 8pp1 .- 8pm1 .+ pm2) ./ 12h
        for k in eachindex(rows)
            analytic, analytic_correction = rows[k][j], rows[k][j] - rows_plain[k][j]
            @test abs(analytic - fd[k]) <= FD_RTOL * abs(fd[k])
            @test !iszero(fd_correction[k])
            @test abs(analytic_correction - fd_correction[k]) <= FD_RTOL * abs(fd_correction[k])
        end
    end
    return nothing
end

replayed_values(ctx, params, boundary) = let targets = collect(eachindex(ctx.thermo_states))
    candidate_geometry_mbar_reduced_potentials(ctx, ctx.thermo_states[1].system.coords,
        boundary, targets, params, mbar_hamiltonian_groups(ctx, targets))
end

# Each sterics: the plain correction in a reaction-field box, and the λ-scaled one in the λ
#   states of a PME box (through the partition).
@testset "dispersion corrections in the replay against finite differences" begin
    for lj in (true, false)
        box(method, dispersion_correction) =
            water_box(; nonbonded_method=method, lj, dispersion_correction)
        rf = SetupCoulombReactionField()
        check_replay(box_state(box(rf, true)), box_state(box(rf, false)))
        # With PME the differentiated replay passes each λ part's own general
        #   interactions (PME's Enzyme shadows); the correction must still be injected.
        check_replay(lambda_states(box(SetupPME(), true)), lambda_states(box(SetupPME(), false)))
    end
end

# States that copy one corrected box (a temperature ladder) have one Hamiltonian: the replay
#   evaluates their energies once per frame and builds no alchemical partition. Molly's
#   corrections hold arrays, so this needs their comparison by value.
@testset "a temperature ladder with a correction is one Hamiltonian" begin
    for lj in (true, false)
        box = water_box(; nonbonded_method=SetupCoulombReactionField(), lj,
                        dispersion_correction=true)
        ladder = [ThermoState(deepcopy(box), deepcopy(INTEGRATOR); temperature=FT(T)u"K",
                              pressure=FT(1)u"bar", name="T$(T)") for T in (290, 300, 310)]
        ctx = molly_gradient_context(ladder)
        @test mbar_hamiltonian_groups(ctx, [1, 2, 3]) == [[1, 2, 3]]
        @test isnothing(ctx.partition)
    end
end

# A general interaction without parameters after the PME and the λ correction (a restraint,
#   as a host–guest complex leg has). Molly's `System` stores it inline, beyond the 512 bytes
#   that Enzyme's type analysis follows by default, where differentiating the injection
#   failed with an `EnzymeNoTypeError` (the package raises that limit when it loads). Such
#   states are replayed through the partition, as the unrestrained ones: their gradient rows
#   must match finite differences, the whole-system replay and the rows of the unrestrained
#   states (the restraint has no parameters), whose reduced potentials are lower by the
#   restraint's energy.
@testset "PME λ states with a correction and a restraint" begin
    box = water_box(; nonbonded_method=SetupPME(), lj=false, dispersion_correction=true)
    # Between the decoupled water and its neighbour in the file, outside the flat bottom.
    restraint = BiasPotential(
        CalcDist(collect(WATER), collect(4:6), CalcCMDist()),
        FlatBottomSquareBias(FT(1000)u"kJ * mol^-1 * nm^-2", FT(0.05)u"nm", FT(0)u"nm"))
    restrained = System(box; general_inters=(values(box.general_inters)..., restraint))
    ctx = molly_gradient_context(lambda_states(restrained); gradient_float_type=Float64)
    pme, correction, restraint_cpu = ctx.thermo_states[1].system.general_inters
    @test pme isa PME && correction isa Molly.DExpDispersionCorrectionλ &&
        restraint_cpu isa BiasPotential
    @test !isnothing(ctx.partition)
    names = filter(parameter_names(ctx)) do name
        occursin(r"^atom_.*_(σ|ϵ|charge)$", name) && !iszero(ctx.params[name]) ||
            name in ("inter_DEXP_alpha", "inter_DEXP_beta")
    end
    active = [parameter_index(ctx.params, name) for name in names]
    ctx = with_active_indices(ctx, active)
    free_ctx = with_active_indices(
        molly_gradient_context(lambda_states(box); gradient_float_type=Float64), active)
    @test parameter_names(free_ctx) == parameter_names(ctx)
    params = ctx.params
    boundary = ctx.thermo_states[1].system.boundary

    u, rows = replayed(ctx, params, boundary)
    u_free, rows_free = replayed(free_ctx, params, boundary)
    @test all(u .- u_free .> 1)
    @test all(isapprox.(rows, rows_free; rtol=1e-10))
    whole_u, whole_rows = replayed(MollyGradientContext(ctx; partition=nothing), params,
                                   boundary)
    @test isapprox(u, whole_u; rtol=1e-11)
    @test all(isapprox.(rows, whole_rows; rtol=1e-10))
    for (j, name) in pairs(names)
        h = 1e-3 * abs(params[name])
        shifted(delta) = let p = copy(params)
            p[name] += delta
            replayed_values(ctx, p, boundary)
        end
        fd = (-shifted(2h) .+ 8shifted(h) .- 8shifted(-h) .+ shifted(-2h)) ./ 12h
        for k in eachindex(rows)
            @test abs(rows[k][j] - fd[k]) <= FD_RTOL * abs(fd[k])
        end
    end
end
