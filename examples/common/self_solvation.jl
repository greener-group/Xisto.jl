# The self-solvation free energy of a liquid (Ben-Naim's ΔG*_self): one molecule decoupled
#   from its own liquid and from vacuum along a λ ladder, with the λ builder and Molly's
#   `ThermodynamicCycle`, as for a hydration free energy, and the TSS ensembles of the two
#   legs. Include dispersion_correction.jl, lambda_ladder.jl and
#   reference_data.jl first.

"""
    self_solvation_states(box_pdb, vacuum_pdb, ff, solute_indices; array_type, float_type,
                          dt, temperature, pressure, lambda_schedule,
                          nonbonded_method=nothing, constraints=:hbonds, rigid_water=true,
                          dispersion_correction=nothing)

The λ states (coupled → decoupled, one per λ in `lambda_schedule`) that decouple the
molecule whose atoms are `solute_indices` from the box in `box_pdb` (`solvated`, coupled
to a barostat at `pressure`) and the same molecule alone in `vacuum_pdb` (`vacuum`), at
`temperature`. Pass the liquid's own `System` settings (`nonbonded_method`, `constraints`,
`rigid_water`, `dispersion_correction`), so that the solvated leg at λ = 1 has the
Hamiltonian of the liquid's temperature ensemble; the vacuum leg uses the same constraints.
"""
function self_solvation_states(box_pdb, vacuum_pdb, ff, solute_indices; array_type,
                               float_type, dt, temperature, pressure, lambda_schedule,
                               nonbonded_method=nothing, constraints=:hbonds,
                               rigid_water=true, dispersion_correction=nothing)
    solvated = base_tss_system(box_pdb, array_type; ff, float_type, nonbonded_method,
                               constraints, rigid_water, dispersion_correction)
    vacuum = base_tss_system(vacuum_pdb, array_type; ff, float_type, is_vacuum=true,
                             constraints, rigid_water)
    atom_types(atoms) = [atom.atom_type for atom in atoms]
    atom_types(from_device(solvated.atoms)[solute_indices]) ==
        atom_types(from_device(vacuum.atoms)) || throw(ArgumentError(
            "the atoms $(solute_indices) of $(box_pdb) are not the molecule of $(vacuum_pdb)"))
    leg(system, atoms, is_vacuum) = alchemical_tss_states(
        system, atoms,
        first(tss_integrators(; dt, temperature, pressure, float_type, is_vacuum,
                              system.boundary)),
        array_type; lambda_schedule)
    return (solvated=leg(solvated, solute_indices, false),
            vacuum=leg(vacuum, eachindex(vacuum.atoms), true))
end

"""
Equilibration hook of a self-solvation leg: minimise the
fully coupled state (λ = 1), 100k steps at half the time step and 100k at the full one,
then all λ states start from there.
"""
struct SelfSolvationEquilibration{D, T, P}
    is_vacuum::Bool
    dt::D
    temperature::T
    pressure::P
    float_type::DataType
end

function (e::SelfSolvationEquilibration)(states, rng; n_threads)
    system = first(states).system
    integrator, half_step = tss_integrators(; e.dt, e.temperature, e.pressure, e.float_type,
                                            e.is_vacuum, system.boundary)
    simulate!(system, SteepestDescentMinimizer(step_size=e.float_type(0.01)u"nm",
                                               max_steps=1000))
    random_velocities!(system, e.temperature; rng)
    simulate!(system, half_step, 100_000; rng, n_threads)
    simulate!(system, integrator, 100_000; rng, n_threads)
    return copy_configuration!(states, 1)
end

"""
    self_solvation_ensemble(states, leg; settings, dt, temperature, pressure, float_type)

The TSS ensemble of one leg (`:solvated` or `:vacuum`) of [`self_solvation_states`](@ref),
with fixed TSS settings (50 MD steps per segment, a window of 4 states) and the stage lengths and replicas of `settings`
(`adaptive_time`, `production_time`, `replicas`, `production_extensions`, and optionally
`frame_interval`, the production's, default 5 ps, and `production_extension_time`, the
length of one production extension, default `production_time`). Entries of
`settings[leg]`, if present,
override these for that leg (e.g. `vacuum = (production_time = 2u"ns",)`). `gamma` is
TSS's target weight of each state (default uniform); a heavier end state archives more
frames there, for properties averaged in that state.
"""
function self_solvation_ensemble(states, leg; settings, dt, temperature, pressure, float_type,
                                 gamma=fill(1 / length(states), length(states)))
    settings = merge(settings, get(settings, leg, (;)))
    n = length(states)
    length(gamma) == n && all(>(0), gamma) && isapprox(sum(gamma), 1) || throw(ArgumentError(
        "gamma must hold one positive weight per state, summing to 1"))
    return TSSEnsemble(states;
        graph=Molly.tss_grid_graph((n,); window_size=(4,), periodic=(false,)),
        n_md_steps=50, self_adjustment_steps=5,
        adaptive=TSSStage(duration=settings.adaptive_time, n_replicas=settings.replicas,
                          max_extensions=4),
        production=TSSStage(duration=settings.production_time,
                            n_replicas=settings.replicas,
                            frame_interval=get(settings, :frame_interval, 5u"ps"),
                            max_extensions=settings.production_extensions,
                            extension=get(settings, :production_extension_time,
                                          settings.production_time)),
        equilibrate! = SelfSolvationEquilibration(leg == :vacuum, dt, temperature, pressure,
                                                  float_type),
        reseed_temperature=temperature,
        carry_bias=true,                   # start each epoch from the previous TSS bias
        gamma,
        history_forgetting=Molly.TSSHistoryForgetting(alpha=float_type(0.2), n_epochs=8),
        adaptive_gamma=nothing)
end

"""
    self_solvation_target(solvated, vacuum; lambda_schedule, reference, scale,
                          family=:self_solvation, label)

ΔG*_self = ΔG(vacuum, λ 1 → 0) − ΔG(liquid, λ 1 → 0) over the ensembles of the two legs of
[`self_solvation_states`](@ref). Decoupling keeps the molecule's translational freedom in
the volume of each leg, so the cycle is the transfer at equal concentrations in the gas
and the liquid (Ben-Naim's 1 M → 1 M), the convention of
[`self_solvation_reference`](@ref). It therefore has no standard-state correction:
`Molly.standard_state_correction(T, P)` would convert it to a gas at pressure `P`
(+RT ln(c°RT/P), +7.96 kJ/mol at 298.15 K and 1 bar).
"""
function self_solvation_target(solvated, vacuum; lambda_schedule, reference, scale,
                               family=:self_solvation, label)
    n = length(lambda_schedule)
    cycle = ThermodynamicCycle(
        ThermodynamicCycleLeg(vacuum, 1 => n; name=:vacuum),
        ThermodynamicCycleLeg(solvated, 1 => n; coefficient=-1, name=:solvated))
    return FreeEnergyTarget(cycle; reference, scale, family, label)
end

"""
    self_solvation_reference(path; temperature)

ΔG*_self = RT ln(ρ_vap/ρ_liq) at `temperature` (°C) from the coexisting densities of a
NIST-format saturation table (Ben-Naim, 1 M → 1 M; the vapour taken as ideal), in kJ/mol.
"""
function self_solvation_reference(path; temperature)
    row = load_saturation_densities(path; temperature)
    T = (temperature + 273.15)u"K"
    return uconvert(u"kJ/mol",
                    Unitful.R * T * log(row.vapour_density_gml / row.liquid_density_gml))
end
