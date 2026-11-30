# Test fixture: a Garnet force field for ethanol in water, refined against the hydration free
# energy of ethanol. Two TSS simulations decouple the ethanol along a λ ladder, one in
# water and one in vacuum; the hydration free energy is the vacuum leg minus the solvated
# leg plus the standard-state correction, a `ThermodynamicCycle` in Molly.
#
#     julia --project=. test/fixtures/ethanol_hydration.jl <run_dir> [--no-dispersion-correction] [--quick] [--resume]
#
# `--quick` runs one short epoch that only checks that everything works (see `QUICK_RUN`);
# `--resume` continues the run in <run_dir>. The solvated leg has Molly's long-range
# dispersion correction of the double exponential (λ-scaled) unless
# `--no-dispersion-correction` (runs written by earlier versions have none); a resumed run keeps
# the setting it was started with.

using Xisto
using Molly
using Unitful

# CUDA is optional. With it installed (in the default environment, say) and a working GPU,
# the simulations run there; pick the GPU with CUDA_VISIBLE_DEVICES.
const HAS_CUDA = Base.find_package("CUDA") !== nothing
if HAS_CUDA
    using CUDA
end
default_array_type() = HAS_CUDA && CUDA.functional() ? CuArray : Array

include(joinpath(@__DIR__, "..", "..", "examples", "common", "barostat.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "common", "dispersion_correction.jl"))
# The alchemical states are built by hand until Molly's `AbsoluteFESystem` covers them.
include(joinpath(@__DIR__, "..", "..", "examples", "common", "lambda_ladder.jl"))

# The force field and structures are in `ffields/` and `structures/` of the repository;
# XISTO_INPUT_DIR points elsewhere.
const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIR = get(ENV, "XISTO_INPUT_DIR", REPOSITORY_ROOT)
const FORCE_FIELD_FILE = joinpath(INPUT_DIR, "ffields", "ethanol_garnet.xml")
const RESIDUE_FILE = joinpath(INPUT_DIR, "ffields", "ethanol_residues.xml")
const SOLVATED_PDB = joinpath(INPUT_DIR, "structures", "ethanol_garnet.pdb")
const VACUUM_PDB = joinpath(INPUT_DIR, "structures", "ethanol_garnet_vac.pdb")
# Molly's own test structures, used by Xisto's tests.
const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")

# Run settings. The quick run has one replica per TSS window (12 states in windows of 4),
# short stages and loose validity thresholds, so that every stage runs once and nothing
# stops it; its numbers are not results.
const FULL_RUN = (
    n_epochs = 8, n_validation_epochs = 1,
    replicas = 1,
    adaptive_time = 6u"ns", production_time = 5u"ns",
    production_extensions = 4,
    readiness_tolerance_kT = 0.5, split_tolerance_scale = 1.0,
    split_significance = 0.05,
    min_target_ess = 50.0, min_candidate_ess = 50.0, max_proposals = 16,
)
const QUICK_RUN = (
    n_epochs = 1, n_validation_epochs = 1,
    replicas = 3,
    adaptive_time = 0.5u"ns", production_time = 0.25u"ns",
    production_extensions = 1,
    readiness_tolerance_kT = 100.0, split_tolerance_scale = 100.0,
    split_significance = 0.05,
    min_target_ess = 2.0, min_candidate_ess = 5.0, max_proposals = 3,
)
const SETTINGS = "--quick" in ARGS ? QUICK_RUN : FULL_RUN

const RNG_SEED = 20240520
const FT = Float32
const DT = FT(4)u"fs"
const T0 = FT(310)u"K"
const P0 = FT(1)u"bar"

const ETHANOL_ATOMS = 1:9                    # the solute, first in both structures
const LAMBDA_SCHEDULE = FT.(range(1, 0; length=12))   # coupled → decoupled
const HYDRATION_FREE_ENERGY = -21.3u"kJ/mol"
# Whether the solvated leg has the long-range dispersion correction.
const DISPERSION_CORRECTION = !("--no-dispersion-correction" in ARGS)

ethanol_force_field() = MolecularForceField(
    FORCE_FIELD_FILE; float_type=FT, units=true, custom_residue_templates=RESIDUE_FILE)

"""
The λ states of one leg, `:solvated` (with the dispersion correction if
`dispersion_correction`) or `:vacuum`.
"""
function ethanol_thermo_states(ff, leg; array_type, dispersion_correction=DISPERSION_CORRECTION)
    is_vacuum = leg == :vacuum
    box = is_vacuum ? base_tss_system(VACUUM_PDB, array_type; ff, float_type=FT, is_vacuum) :
        base_tss_system(SOLVATED_PDB, array_type; ff, float_type=FT, dispersion_correction)
    integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                    is_vacuum, box.boundary)
    return alchemical_tss_states(box, ETHANOL_ATOMS, integrator, array_type;
                                 lambda_schedule=LAMBDA_SCHEDULE)
end

# Every epoch starts from the same protocol on the fully coupled state (λ = 1): minimise,
# 100k steps at half the time step, 100k at the full one; all λ states start from there.
struct EthanolEquilibration
    is_vacuum::Bool
end

function (e::EthanolEquilibration)(states, rng; n_threads)
    system = first(states).system
    integrator, half_step = tss_integrators(; dt=DT, temperature=T0, pressure=P0,
                                            float_type=FT, e.is_vacuum, system.boundary)
    simulate!(system, SteepestDescentMinimizer(step_size=FT(0.01)u"nm", max_steps=1000))
    random_velocities!(system, T0; rng)
    simulate!(system, half_step, 100_000; rng, n_threads)
    simulate!(system, integrator, 100_000; rng, n_threads)
    return copy_configuration!(states, 1)
end

function ethanol_ensemble(states, leg; equilibrate! = EthanolEquilibration(leg == :vacuum),
                          settings=SETTINGS)
    n = length(states)
    return TSSEnsemble(states;
        graph=Molly.tss_grid_graph((n,); window_size=(4,), periodic=(false,)),
        n_md_steps=50, self_adjustment_steps=5,
        adaptive=TSSStage(duration=settings.adaptive_time, n_replicas=settings.replicas,
                          max_extensions=4),
        production=TSSStage(duration=settings.production_time,
                            n_replicas=settings.replicas, frame_interval=5u"ps",
                            max_extensions=settings.production_extensions),
        equilibrate!, reseed_temperature=T0,
        carry_bias=true,                   # start each epoch from the previous TSS bias
        gamma=fill(1 / n, n),
        history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
        adaptive_gamma=nothing)
end

"""ΔG_hyd = ΔG(vacuum, λ 1 → 0) − ΔG(water, λ 1 → 0) + the 1 M standard-state correction."""
function hydration_target(solvated, vacuum)
    n = length(LAMBDA_SCHEDULE)
    cycle = ThermodynamicCycle(
        ThermodynamicCycleLeg(vacuum, 1 => n; name=:vacuum),
        ThermodynamicCycleLeg(solvated, 1 => n; coefficient=-1, name=:solvated);
        correction=Molly.standard_state_correction(T0, P0))
    return FreeEnergyTarget(cycle; reference=HYDRATION_FREE_ENERGY, scale=0.5u"kJ/mol",
                            family=:default, label="ethanol_solvation_free_energy_kjmol")
end

# The ethanol and water Lennard-Jones and double-exponential parameters within 10% of
# their values at the start of each epoch, and the charges of both through QEq. The water
# parameters do not exist in the vacuum leg.
const ETHANOL_QEQ_PARAMETERS = ["atom_C1_charge", "atom_C2_charge", "atom_O1_charge",
                                "atom_H1_charge", "atom_H2_charge", "atom_H3_charge"]
const WATER_QEQ_PARAMETERS = ["atom_O2_charge", "atom_H4_charge"]
const ETHANOL_PARAMETERS = FitParameters(
    bounds=Dict(name => 0.1 for name in (
        "atom_C1_σ", "atom_C1_ϵ", "atom_C2_σ", "atom_C2_ϵ", "atom_O1_σ", "atom_O1_ϵ",
        "atom_H1_σ", "atom_H1_ϵ", "atom_H2_σ", "atom_H2_ϵ", "atom_H3_σ", "atom_H3_ϵ",
        "inter_DEXP_alpha", "inter_DEXP_beta",
        "atom_O2_σ", "atom_O2_ϵ", "atom_H4_σ", "atom_H4_ϵ")),
    charges=QEqCharges(select=vcat(ETHANOL_QEQ_PARAMETERS, WATER_QEQ_PARAMETERS), radius=0.1),
    regularization=RegularizationSettings())

function build_problem(; array_type=default_array_type(),
                       dispersion_correction=DISPERSION_CORRECTION)
    ff = ethanol_force_field()
    solvated = ethanol_ensemble(
        ethanol_thermo_states(ff, :solvated; array_type, dispersion_correction), :solvated)
    vacuum = ethanol_ensemble(ethanol_thermo_states(ff, :vacuum; array_type), :vacuum)
    hydration = hydration_target(solvated, vacuum)
    # The two halves of each archive must agree on ΔG_hyd within 5 kJ/mol and on the
    # density of the coupled solution within 0.01 kg/L.
    scale = SETTINGS.split_tolerance_scale
    split = SplitValidation([
        SplitCheck(hydration; tolerance=scale * 5.0u"kJ/mol"),
        SplitCheck(EnsembleAverage(solvated, DensityLogger(1); state=1);
                   tolerance=scale * 0.01u"kg/L", label="solvated_density_kg_per_l"),
    ]; significance=SETTINGS.split_significance)
    return RefinementProblem(; ensembles=(; solvated, vacuum), targets=[hydration],
                             parameters=ETHANOL_PARAMETERS, split)
end

const ALGORITHM = ReplayTrustRegion(
    max_proposals=SETTINGS.max_proposals, fisher_min_eigenvalue_tolerance=1e-3,
    readiness_tolerance_kT=SETTINGS.readiness_tolerance_kT,
    min_target_ess=SETTINGS.min_target_ess, min_candidate_ess=SETTINGS.min_candidate_ess)

if abspath(PROGRAM_FILE) == @__FILE__
    usage = "usage: julia --project=. $(PROGRAM_FILE) <run_dir> " *
            "[--no-dispersion-correction] [--quick] [--resume]"
    for arg in filter(startswith("--"), ARGS)
        arg in ("--quick", "--resume", "--no-dispersion-correction") ||
            error("unknown option $(arg); ", usage)
    end
    args = filter(!startswith("--"), ARGS)
    length(args) == 1 || error(usage)
    run_dir = only(args)
    if "--resume" in ARGS && isfile(joinpath(run_dir, "metadata.toml"))
        check_run_dispersion_correction(run_dir, DISPERSION_CORRECTION)
        check_run_barostat(run_dir)
    end
    refine!(build_problem, ALGORITHM; run_dir, seed=RNG_SEED,
            n_epochs=SETTINGS.n_epochs, n_validation_epochs=SETTINGS.n_validation_epochs,
            resume="--resume" in ARGS, show_progress=true)
end
