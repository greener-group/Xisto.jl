# Refine a Garnet water model against experimental data between 14 and 41 °C: density,
# static dielectric constant, isothermal compressibility, the 25 °C RDFs and the 25 °C
# self-solvation free energy (relative enthalpies are an optional family). One TSS
# simulation samples the whole temperature ladder, and two more decouple one water from
# the liquid and from vacuum along a λ ladder; Xisto reweights them to predict the
# properties at trial parameters. The secant compressibility (an optional family)
# adds one NPT simulation of the liquid at 25 °C and 1000 bar.
#
# The fit runs in two stages (see the run settings below), each in its own run directory:
#
#     julia --project=. examples/water_temperature/water_temperature.jl <stage1_dir> --stage=1
#     julia --project=. examples/water_temperature/water_temperature.jl <stage2_dir> --stage=2 \
#         --start=<stage1_dir>/checkpoints/epoch-NNN
#
# `--start` is a checkpoint directory of stage 1 (or its `parameters.csv`); stage 2 starts
# from its parameters, read once when the run starts (and recorded in its `metadata.toml`).
# Without `--stage` the script runs one stage with the stage-2 settings from the force
# field. `--quick` runs one short epoch that only checks that everything works (see
# `QUICK_RUN`; with `--stage=1`, on the stage's fitted and monitored families); `--resume`
# continues the run in its directory with the same `--stage` it was started with (checked
# against the run's `metadata.toml`; `--start` is then not needed). With `--resume`,
# `--stop-training` trains no further epoch and runs the validation epochs (if the stage
# has any) on the latest trained parameters. Training also stops by itself once it has
# converged (`ConvergenceRule`, see `FULL_RUN`).
#
# `--evaluate` trains nothing: one validation epoch of the force field's own parameters at
# the validation settings (`EVALUATE_RUN`), to score a water model on the same protocol as
# the fits. `--forcefield=tip3p`, `tip3pfb`, `opc3` or `spce` (with `--evaluate` only)
# evaluates TIP3P, TIP3P-FB, OPC3 or SPC/E instead of the Garnet water (`WATER_MODELS`;
# `--forcefield=garnet` is the default); `--forcefield=tip4pfb`, the 4-site TIP4P-FB, only
# with `--evaluate --tip3pfb-protocol --pme` (the self-solvation legs decouple three atoms):
#
#     julia --project=. examples/water_temperature/water_temperature.jl <run_dir> \
#         --forcefield=tip3pfb --evaluate
#
# With `--tip3pfb-protocol --pme` an evaluation scores the model on the TIP3P-FB protocol's
# ladder, pressure legs and families instead (`TIP3PFB_EVALUATE_RUN`), as TIP3P-FB itself:
#
#     julia --project=. examples/water_temperature/water_temperature.jl <run_dir> \
#         --forcefield=opc3 --pme --evaluate --tip3pfb-protocol
#
# (likewise `--forcefield=tip4pfb`).
#
# The liquid and the solvated λ leg have the long-range dispersion correction of the model's
# sterics (Molly's `LJDispersionCorrection` for TIP3P and TIP3P-FB, as published;
# `DExpDispersionCorrection` for the Garnet double exponential; λ-scaled in the λ states)
# unless `--no-dispersion-correction` (TIP3P runs only with it; `--dispersion-correction`,
# the default, is still accepted). A resumed run keeps the setting it was started with.
#
# `--pme` runs every ensemble (the temperature ladder and the solvated λ leg; the vacuum leg
# has no box) with PME electrostatics instead of the reaction field (`NONBONDED_METHOD`),
# with any of the above; a resumed run keeps the electrostatics it was started with.
#
# `--tip3pfb-protocol` (with `--forcefield=tip3p --pme --geometry`) fits TIP3P as
# TIP3P-FB was fitted (Wang, Martinez & Pande 2014), as far as Xisto allows: the same six
# parameters under its Gaussian prior, its experimental table and scaling factors (density,
# ΔH_vap, α, κ_T, C_p, ε at its 40 temperatures from 249.15 to 450 K and at 298.15 K from 1
# to 9 kbar), without its ab initio cluster data (`TIP3PFB_PROTOCOL_SETTINGS`):
#
#     julia --project=. examples/water_temperature/water_temperature.jl <run_dir> \
#         --forcefield=tip3p --pme --geometry --tip3pfb-protocol
#
# With `--forcefield=garnet` (and `--fit-dexp`) it fits the Garnet water under the same
# protocol, its prior centred on Garnet. Both fits allow up to 45 training epochs; the
# stopping rule usually ends them earlier.

using Xisto
using Xisto: constraint_geometry_parameters, read_named_values
using Molly
using TOML
using Unitful

# CUDA is optional. With it installed (in the default environment, say) and a working GPU,
# the simulations run there; pick the GPU with CUDA_VISIBLE_DEVICES.
const HAS_CUDA = Base.find_package("CUDA") !== nothing
if HAS_CUDA
    using CUDA
end
default_array_type() = HAS_CUDA && CUDA.functional() ? CuArray : Array
# With a GPU every leg (the ladder and the pressure legs) is sampled at the same time on it,
#   one MD thread each (more threads do nothing for a GPU leg and slow the other legs);
#   without one the legs run one after the other with every thread.
default_leg_devices() = default_array_type() === Array ? nothing : (; default=:keep)
default_md_threads() = default_array_type() === Array ? Threads.nthreads() : 1

include(joinpath(@__DIR__, "..", "common", "reference_data.jl"))
include(joinpath(@__DIR__, "..", "common", "properties.jl"))
include(joinpath(@__DIR__, "..", "common", "barostat.jl"))
include(joinpath(@__DIR__, "..", "common", "dispersion_correction.jl"))
include(joinpath(@__DIR__, "..", "common", "lambda_ladder.jl"))
include(joinpath(@__DIR__, "..", "common", "self_solvation.jl"))
include("water_data.jl")
include("water_properties.jl")

# The force fields and structures are in `ffields/` and `structures/` in the repository
# root; point XISTO_INPUT_DIR at another directory holding them to use different ones.
const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIR = get(ENV, "XISTO_INPUT_DIR", REPOSITORY_ROOT)
const ARTIFACTS_DIR = joinpath(REPOSITORY_ROOT, "artifacts")
const FORCE_FIELD_FILE = joinpath(INPUT_DIR, "ffields", "water_garnet.xml")
const RESIDUE_FILE = joinpath(INPUT_DIR, "ffields", "water_residues_garnet.xml")
const WATER_PDB = joinpath(INPUT_DIR, "structures", "water_garnet.pdb")
const WATER_VACUUM_PDB = joinpath(INPUT_DIR, "structures", "water_garnet_vac.pdb")

# The water models, by `--forcefield=` name: their force field without and with the
# long-range dispersion correction (`nothing` if the model has none such; the box has the
# correction as asked, `dispersion_correction_force_field`: Molly's default is the force
# field's `useDispersionCorrection`, true if absent for Lennard-Jones and false for the
# double exponential), their residue templates (if any), liquid box and vacuum molecule.
# Garnet has one file for both. TIP3P-FB (Wang,
# Martinez & Pande, J. Phys. Chem. Lett. 5, 1885, 2014) is OpenMM's `tip3pfb.xml`, without
# (`water_tip3pfb.xml`) or with (`water_tip3pfb_lrc.xml`, verbatim) the correction; TIP3P
# (Jorgensen et al., J. Chem. Phys. 79, 926, 1983) is OpenMM's `tip3p.xml` verbatim, with the
# correction. OPC3 (Izadi & Onufriev, J. Chem. Phys. 145, 074501, 2016) and SPC/E (Berendsen,
# Grigera & Straatsma, J. Phys. Chem. 91, 6269, 1987) are OpenMM's `opc3.xml` and `spce.xml`,
# without or with (verbatim) the correction, as TIP3P-FB. TIP4P-FB (Wang, Martinez & Pande
# 2014, as TIP3P-FB) is OpenMM's `tip4pfb.xml` (the same file as Molly's), without or with
# (verbatim) the correction; its negative charge is on the massless virtual site M (no
# element), which Molly places, and its O has none. Each is in the Garnet box with its
# waters rebuilt at the model's geometry (same molecules and oxygens; TIP4P-FB's with an M).
# All models run with the same electrostatics (reaction field, or PME with `--pme`), cutoff
# and rigid water (the geometry of each model's force field). Without the correction an
# r⁻⁶ tail beyond 1 nm is missing (Garnet's double-exponential tail decays exponentially;
# for TIP3P-FB: P_tail ≈ −200 bar, density ≈ 0.9% low, about 1.8 density tolerances;
# ΔG*_self ≈ 0.37 kJ/mol less favourable); the reaction field moves ε from its PME value
# either way.
const WATER_MODELS = (
    garnet=(force_field=FORCE_FIELD_FILE, dispersion_force_field=FORCE_FIELD_FILE,
            residues=RESIDUE_FILE, box=WATER_PDB, vacuum=WATER_VACUUM_PDB),
    tip3p=(force_field=nothing,
           dispersion_force_field=joinpath(INPUT_DIR, "ffields", "water_tip3p.xml"),
           residues=nothing, box=joinpath(INPUT_DIR, "structures", "water_tip3p.pdb"),
           vacuum=joinpath(INPUT_DIR, "structures", "water_tip3p_vac.pdb")),
    tip3pfb=(force_field=joinpath(INPUT_DIR, "ffields", "water_tip3pfb.xml"),
             dispersion_force_field=joinpath(INPUT_DIR, "ffields", "water_tip3pfb_lrc.xml"),
             residues=nothing, box=joinpath(INPUT_DIR, "structures", "water_tip3pfb.pdb"),
             vacuum=joinpath(INPUT_DIR, "structures", "water_tip3pfb_vac.pdb")),
    opc3=(force_field=joinpath(INPUT_DIR, "ffields", "water_opc3.xml"),
          dispersion_force_field=joinpath(INPUT_DIR, "ffields", "water_opc3_lrc.xml"),
          residues=nothing, box=joinpath(INPUT_DIR, "structures", "water_opc3.pdb"),
          vacuum=joinpath(INPUT_DIR, "structures", "water_opc3_vac.pdb")),
    spce=(force_field=joinpath(INPUT_DIR, "ffields", "water_spce.xml"),
          dispersion_force_field=joinpath(INPUT_DIR, "ffields", "water_spce_lrc.xml"),
          residues=nothing, box=joinpath(INPUT_DIR, "structures", "water_spce.pdb"),
          vacuum=joinpath(INPUT_DIR, "structures", "water_spce_vac.pdb")),
    tip4pfb=(force_field=joinpath(INPUT_DIR, "ffields", "water_tip4pfb.xml"),
             dispersion_force_field=joinpath(INPUT_DIR, "ffields", "water_tip4pfb_lrc.xml"),
             residues=nothing, box=joinpath(INPUT_DIR, "structures", "water_tip4pfb.pdb"),
             vacuum=joinpath(INPUT_DIR, "structures", "water_tip4pfb_vac.pdb")),
)

# Run settings; `lambda_legs` are the stages of the two self-solvation legs. The quick run
# has one replica per TSS window (28 temperatures or 12 λ states in windows of 4), short
# stages and loose validity thresholds, so that every stage of every family runs once and
# nothing stops it; its numbers are not results.
#
# Training epochs sample little (`FULL_RUN`), validation epochs, whose numbers are the
# run's results, at full precision (`VALIDATION_RUN`). Production frame intervals must be an odd
# number of TSS cycles (n_md_steps × self_adjustment_steps = 250 steps = 1 ps): TSS
# switches between the odd and even windows every cycle, so an even interval records only
# half of them. Every production keeps its 5 ps frames: they are nearly independent for
# the dielectric, RDF, volume and λ energies, so thinning only adds noise (it halved the
# ladder's held-out gain and failed the λ legs' replay parity). The ladder runs 60 ns: its
# dielectric noise was 0.45 scales at 20 ns and 0.26 at 60 ns, and a fit with less sampling
# plateaus as the predicted gains fall into the noise. The solvated λ leg runs 30 ns (the
# self-solvation gradient; a ΔG*_self noise floor of 0.3–0.4 kJ/mol at 20 ns against a
# 0.5 kJ/mol tolerance); the vacuum leg is minimal (one rigid water: ΔG_vac has no
# variance). The split checks fail only on a
# disagreement that is both beyond the tolerance and significant against the archive's
# own noise (`split_significance`, Bonferroni over the families).
#
# Two stages. With the geometry fixed, the model lowers ε only by shrinking its charges,
# which weakens ΔG*_self (its electrostatic part scales as q²); and with a relative RDF
# tolerance of 5%·max(g, 1), which down-weights the peaks where its error is, and
# kl_target = 0.05, the RDF barely moves in 10 epochs. A flat RDF tolerance of 0.04 with
# kl_target = 0.1 halved the RDF error in about 25 epochs. So:
# - stage 1 (`STAGE1_RUN`) fits the RDF and density and only monitors the dielectric and
#   ΔG*_self (`monitored_families`: recorded on every valid checkpoint evaluation, never
#   fitted; also the density and the trends), for 20
#   epochs with no validation epoch; its λ legs serve only the monitoring, so they run
#   10 ns;
# - stage 2 (`FULL_RUN`, `VALIDATION_RUN`) starts from stage 1's parameters and fits all
#   five families, with the dielectric tolerance at 15% of ε (the Vega–Abascal 5% is for
#   a model whose geometry is trained), for 10 + 2 epochs.
#   Its regularisation reference stays the force field's values (`refine!`'s
#   `initial_parameters`).
# Both stages: RDF tolerance 0.04 (flat, g(r) units) and kl_target = 0.1.
#
# Trends: within a family the loss is r̄² + var(r), so the
# per-temperature densities and dielectric constants penalise a wrong slope only weakly
# (fitted Garnet water and TIP3P have density slopes 3.4–3.7× too steep). Both stages fit the
# density's level and slope (`:density_trend`) instead of the per-temperature densities, and
# monitor the per-temperature densities, the dielectric's level and log-slope
# (`:dielectric_trend`); stage 2 still fits the per-temperature
# dielectric constants. `trend_slope_tolerance` (a settings key, default
# `TREND_SLOPE_TOLERANCE` = 0.5) sets the slopes' tolerance as a fraction of |slope|.
#
# Compressibility: both stages fit the per-temperature κ_T. A C-rescale barostat with
# a stride of 100 steps inflates the fluctuation κ_T by ≈ 30 % (see barostat.jl), so fitting
# a reported 0.452 GPa⁻¹ would ask for a true κ_T near 0.35; with the Monte Carlo barostat
# the target is the real one.
#
# Geometry: with `--geometry` (stage 2, or a single-stage run) the Garnet water
# also trains its rigid O–H length and H–O–H angle (`WATER_GEOMETRY_BOUNDS`, absolute
# bounds), sampled at each epoch's geometry and replayed through the constraint-geometry
# map, and its RDF targets use the kernel-smoothed RDF (same bins, references and
# tolerances), which has a derivative in the coordinates; the binned one has none
# (`GEOMETRY_SETTINGS`, merged into the run's and the validation's settings).
#
# Training (both stages) stops when two consecutive epochs show no measurable progress
# (`ConvergenceRule`); `n_epochs` is the cap.
#
# `high_pressure` are the stages of the secant compressibility's leg, one NPT state
# at 25 °C and 1000 bar (`water_high_pressure_ensemble`), built only for a run that fits or
# monitors `:secant_compressibility`. With one state the adaptive stage has no bias to adapt,
# so it is short; the production's 6 ns gives a gradient noise of 0.08 tolerances per unit
# Fisher–Rao distance, about 5% of a TIP3P epoch's GPU time.
const FULL_RUN = (
    n_epochs = 10, n_validation_epochs = 2,
    convergence = ConvergenceRule(patience=2, significance=1.0),
    # any of :density, :density_trend, :dielectric, :dielectric_trend, :rdf,
    #   :compressibility, :secant_compressibility, :self_solvation, :enthalpy
    families = (:rdf, :density_trend, :compressibility, :dielectric, :self_solvation),
    monitored_families = (:density, :dielectric_trend),
    # The dielectric tolerance as a fraction of ε, the RDF one in g(r) units (water_targets).
    dielectric_tolerance = 0.15, rdf_tolerance = 0.04,
    replicas = 1,
    adaptive_time = 8u"ns", production_time = 60u"ns",
    frame_interval = 5u"ps", production_extensions = 1,
    lambda_legs = (replicas = 1, adaptive_time = 6u"ns",
                   production_time = 30u"ns", frame_interval = 5u"ps",
                   production_extensions = 2,
                   vacuum = (adaptive_time = 2u"ns", production_time = 1u"ns")),
    high_pressure = (replicas = 1, adaptive_time = 0.1u"ns",
                     production_time = 6u"ns", frame_interval = 5u"ps",
                     production_extensions = 1),
    readiness_tolerance_kT = 0.25, split_tolerance_scale = 1.0,
    split_significance = 0.05,
    # The floors apply to the frames an estimate uses (the chain's training frames, 70% of
    #   the archive): MBAR estimates are reliable above a Kish ESS of about 50 (Messerly et
    #   al. 2018). The archives of these settings have minimum target ESS of 1700–2000
    #   (ladder) and 2400–3200 (λ legs), so 50 on 70% of them is reachable.
    min_target_ess = 50.0, min_candidate_ess = 50.0, kl_target = 0.1, max_proposals = 10,
)
const VALIDATION_RUN = merge(FULL_RUN, (
    adaptive_time = 20u"ns", production_time = 60u"ns",
    frame_interval = 5u"ps", production_extensions = 0,
    lambda_legs = (replicas = 1, adaptive_time = 6u"ns",
                   production_time = 30u"ns", frame_interval = 5u"ps",
                   production_extensions = 4,
                   vacuum = (adaptive_time = 2u"ns", production_time = 2.5u"ns")),
    min_target_ess = 100.0, min_candidate_ess = 200.0,
))
const STAGE1_RUN = merge(FULL_RUN, (
    n_epochs = 20, n_validation_epochs = 0,
    families = (:rdf, :density_trend, :compressibility),
    monitored_families = (:density, :dielectric_trend, :dielectric, :self_solvation),
    lambda_legs = merge(FULL_RUN.lambda_legs, (production_time = 10u"ns",)),
))
# `--evaluate`: no training, one validation epoch at `VALIDATION_RUN`. Its fitted families
# are the per-temperature density, dielectric, RDF and self-solvation ones (nothing is
# fitted: no chain runs); the compressibility and the trends are monitored, so every family
# the fits report is recorded.
const EVALUATE_RUN = merge(VALIDATION_RUN, (
    n_epochs = 0, n_validation_epochs = 1,
    families = (:density, :dielectric, :rdf, :self_solvation),
    monitored_families = (:compressibility, :density_trend, :dielectric_trend),
))
const QUICK_RUN = (
    n_epochs = 1, n_validation_epochs = 1, convergence = nothing,
    families = (:density, :dielectric, :rdf, :compressibility, :self_solvation, :enthalpy,
                :density_trend, :dielectric_trend),
    replicas = 7,
    adaptive_time = 0.5u"ns", production_time = 0.25u"ns",
    production_extensions = 1,
    lambda_legs = (replicas = 3, adaptive_time = 0.5u"ns",
                   production_time = 0.25u"ns", production_extensions = 1),
    high_pressure = (replicas = 1, adaptive_time = 0.05u"ns",
                     production_time = 0.25u"ns", production_extensions = 1),
    readiness_tolerance_kT = 100.0, split_tolerance_scale = 100.0,
    split_significance = 0.05,
    min_target_ess = 2.0, min_candidate_ess = 5.0, kl_target = 0.05, max_proposals = 3,
)
const GEOMETRY_SETTINGS = (train_geometry = true, rdf_observable = :smoothed)
# `--density-only` (a diagnostic): only the density's level and slope are fitted,
#   to see whether the slope is reachable when no other family shares the trust region; the
#   families the temperature ladder gives at no extra sampling are monitored, and without
#   `:self_solvation` among them no λ leg is built or sampled. Its full runs train up to 20
#   epochs: the slope moves by about one SE per epoch, and the convergence rule
#   still stops a run that stalls.
const DENSITY_ONLY_SETTINGS = (families = (:density_trend,),
    monitored_families = (:density, :rdf, :compressibility, :dielectric, :dielectric_trend))
# 1 or 2 with `--stage=1` or `--stage=2`; `nothing` without the option.
const STAGE = let i = findfirst(startswith("--stage="), ARGS)
    isnothing(i) ? nothing : ARGS[i] == "--stage=1" ? 1 : ARGS[i] == "--stage=2" ? 2 :
        error("--stage must be --stage=1 or --stage=2, got $(ARGS[i])")
end
const EVALUATE = "--evaluate" in ARGS
# The water model of `--forcefield=<name>` (a key of `WATER_MODELS`), else Garnet's.
const WATER_MODEL = let i = findfirst(startswith("--forcefield="), ARGS)
    model = isnothing(i) ? :garnet : Symbol(chopprefix(ARGS[i], "--forcefield="))
    model in keys(WATER_MODELS) ? model :
        error("--forcefield must be one of $(join(keys(WATER_MODELS), ", ")), got $(ARGS[i])")
end
# Whether the liquid and the solvated λ leg have the long-range dispersion correction
#   (`--dispersion-correction`, the default, is still accepted).
const DISPERSION_CORRECTION = !("--no-dispersion-correction" in ARGS)
# `--geometry`: train the Garnet water's geometry too (`GEOMETRY_SETTINGS`);
#   `--density-only`: fit the density trend alone (`DENSITY_ONLY_SETTINGS`)
const GEOMETRY = "--geometry" in ARGS
const DENSITY_ONLY = "--density-only" in ARGS
# Training TIP3P without `--density-only`: the targets of TIP3P-FB's fit (Wang,
#   Martinez & Pande 2014: density, thermal expansion, κ_T, C_p, ε and ΔH_vap) that the
#   ladder gives, with the self-solvation free energy standing in for ΔH_vap: the
#   density's level and slope, κ_T, ε at 5% (the Vega–Abascal tolerance; the Garnet fits'
#   15% compensates a fixed geometry), the relative enthalpy (C_p) and ΔG*_self; up to 20
#   training epochs. After each chain, the predict-and-jump step samples the next epoch at
#   the first-order model's point B beyond the chain's end, with the expected-loss rule
#   (which beat a signal-to-noise guard in an offline validation): κ = 1 for the secant
#   compressibility, ε and the density trend, and 0.8 for ΔG*_self (water's measured
#   value, leave-one-out 0.74–0.89).
#   The compressibility is fitted as the 25 °C secant compressibility between 1 and
#   1000 bar (one more NPT leg), whose gradient has a signal-to-noise ratio near 5 where the
#   fluctuation κ_T's was near 1; κ_T is monitored (fitting both would count it twice).
const TIP3P_FIT_SETTINGS = (
    families = (:density_trend, :secant_compressibility, :dielectric, :self_solvation),
    monitored_families = (:density, :dielectric_trend, :enthalpy, :rdf, :compressibility),
    dielectric_tolerance = 0.05,
    jump = JumpStep(rule=:expected_loss))
#=
`--tip3pfb-protocol`: TIP3P-FB's fit (Wang, Martinez & Pande, J. Phys. Chem. Lett. 5,
1885, 2014, its Table 2 and Supporting Tables 1 and 2) from TIP3P, without its ab initio
cluster energies and forces (not available here).
- Data (`TIP3PFB_REFERENCE`): its IAPWS-95 table; every family is one of its properties, with
  its scaling factor as the tolerance of every entry (`TIP3PFB_SCALES`) and equal weights,
  as its objective's scaled sum of squares (Xisto averages each family over its entries
  and the families over the six). C_p's factor is printed "1 kg mol⁻¹ K⁻¹"; we read it as
  1 cal mol⁻¹ K⁻¹, the unit of its table's C_p.
  - `:fb_density`, `:fb_compressibility` (the fluctuation κ_T: its noise, ≈ 0.03–0.06 GPa⁻¹ per
    state, is far below the 5×10⁻⁵ bar⁻¹ = 0.5 GPa⁻¹ factor) and `:fb_dielectric` at every
    ladder temperature and every pressure leg;
  - `:fb_hvap`: ΔH_vap = RT − ⟨U + pV⟩/N at every ladder temperature (rigid water: the gas
    has no potential energy), against experiment minus the table's quantum and nonideality
    corrections (no polarisation correction, as TIP3P-FB);
  - `:fb_thermal_expansion` and `:fb_heat_capacity` from the ladder's densities and enthalpies
    by the three-state derivative (`temperature_derivative_target`) at every table
    temperature with a ladder state on either side (not at 450 K, the ladder's hot end, whose
    one-sided derivative has 3.6 times the variance; nor at high pressure, where each
    pressure is one state); C_p against experiment minus its quantum correction. Along the
    saturation line the derivative follows the ladder's pressures, and so does its reference
    (`tip3pfb_path_derivatives`: α − κ_T·dP/dT, up to 0.12×10⁻⁴ K⁻¹ at 440 K).
- Ladder (`TIP3PFB_LADDER`, 48 states): the table's 40 temperatures at their pressures
  (1 atm up to 373.15 K, the saturation pressure from 380 K), a bridging state halfway
  between each pair 10 K apart (385 to 445 K, the saturation pressure interpolated in ln P),
  and 245.15 K at 1 atm, which gives 249.15 K its derivatives and the TSS windows of 4 a
  whole number of states. The TSS biases of the 887-water TIP3P and TIP3P-FB ladders
  (14–41 °C) gave Δβσ_H ≈ 1.0 for 4 K, so neighbours at the table's 4 K accept about half
  their moves; 10 K would give Δβσ_H ≈ 2 (15 %), hence the bridges. Measured on this
  ladder (TIP3P, 16 ns adaptive): Δβσ_H = 0.78–1.31 for every gap. Same box
  (887 waters) and electrostatics as the other fits.
- Pressure legs: one single-state NPT leg per pressure at 298.15 K, 1 to 9 kbar
  (`water_high_pressure_ensemble`); the 1 kbar leg is the `high_pressure` leg.
- Prior (`TIP3PFB_PRIOR`): ΣR = Σ (Δθ/α)² (eq. 3 of the paper, unit coefficient) with its
  widths α, centred on TIP3P, through Xisto's per-family regularisation (λ = 2). The
  charge prior is on q_H; Xisto penalises both charges, and with q_O = −2q_H a width
  √5 × 0.1 e on each is 0.1 e on q_H. The bond and the angle share one family, so they
  cannot have their own absolute widths: a log-ratio width gives 0.072 Å and 0.138 rad
  (the geometric mean of FB's 0.1 Å and 0.1 rad in relative terms, each 1.38× off).
- Monitored: the RDFs and the secant compressibility (its 1 kbar leg is the table's); no
  self-solvation (its λ legs would cost about 0.75 GPU h per epoch for a monitor).
- Optimiser: the expected-loss jump of the TIP3P fit (κ = 1 for every family), up to 45
  training epochs, then two validation epochs.
=#
const TIP3PFB_SCALES = (density_kg_per_m3=2.0, hvap_kj_per_mol=5.0,
                        thermal_expansion_1e4_per_k=1.0, compressibility_1e6_per_bar=50.0,
                        heat_capacity_cal_per_mol_k=1.0, dielectric=2.0)
# Prior widths (Supporting Table 1) in Xisto's units: nm, rad, nm, kJ/mol, e; TIP3P's
#   geometry, the prior's centre for the log-ratio width of the bonded family.
const TIP3PFB_PRIOR_WIDTHS = (bond=0.01, angle=0.1, sigma=0.01, epsilon=0.1,
                              hydrogen_charge=0.1)
const TIP3P_GEOMETRY = (bond=0.09572, angle=deg2rad(104.52))
# Garnet's (ffields/water_garnet.xml): with `--forcefield=garnet` the protocol's prior is
#   centred on the Garnet water, and its bonded width is relative to this geometry. The
#   double exponential's α and β (`--fit-dexp`, family `:positive`) have no prior.
const GARNET_GEOMETRY = (bond=0.0956, angle=1.8573)
tip3pfb_prior(geometry) = RegularizationSettings(
    charge=RegularizationTerm(:absolute_l2; lambda=2,
                              scale=sqrt(5) * TIP3PFB_PRIOR_WIDTHS.hydrogen_charge),
    lj_sigma=RegularizationTerm(:absolute_l2; lambda=2, scale=TIP3PFB_PRIOR_WIDTHS.sigma),
    lj_epsilon=RegularizationTerm(:absolute_l2; lambda=2, scale=TIP3PFB_PRIOR_WIDTHS.epsilon),
    bonded=RegularizationTerm(:log_ratio_l2; lambda=2, scale=sqrt(
        TIP3PFB_PRIOR_WIDTHS.bond / geometry.bond *
        TIP3PFB_PRIOR_WIDTHS.angle / geometry.angle)),
    fallback=RegularizationTerm(:none))
const TIP3PFB_PRIOR = tip3pfb_prior(TIP3P_GEOMETRY)
const TIP3PFB_FAMILIES = (:fb_density, :fb_hvap, :fb_thermal_expansion, :fb_compressibility,
                          :fb_heat_capacity, :fb_dielectric)
const TIP3PFB_PROTOCOL_SETTINGS = (tip3pfb_protocol = true,
    families = TIP3PFB_FAMILIES, monitored_families = (:rdf, :secant_compressibility),
    regularization = WATER_MODEL == :garnet ? tip3pfb_prior(GARNET_GEOMETRY) : TIP3PFB_PRIOR,
    jump = JumpStep(rule=:expected_loss))
# The stages of its training and validation epochs: the ladder has 48 states (28 in the
#   other fits), so its adaptive stage and production are longer (≈ 1.7 ns per state in
#   training); the pressure legs produce 3 ns each in training (density SE ≈ 0.3 kg/m³ against
#   the 2 kg/m³ factor) and 6 ns in validation. The readiness SE is that of each state's free
#   energy against the coldest state's, which accumulates over the 47 gaps of
#   Δβσ_H ≈ 0.8–1.3 (7400 kT end to end); a 16 ns adaptive stage of TIP3P from scratch
#   walked the whole ladder evenly and reached 0.77 kT at 450 K, falling about as 1/√t, so
#   0.25 kT would take some 150 ns. With one walker a readiness of 1 kT was not reliably
#   reached, because the TSS estimate carries its own end-to-end error, which its jackknife
#   does not see. So 4 walkers per stage (times are per walker) and readiness 0.5 kT;
#   production starts once readiness passes.
const TIP3PFB_RUN = merge(FULL_RUN, (
    replicas = 4, adaptive_time = 16u"ns", production_time = 20u"ns",
    readiness_tolerance_kT = 0.5,
    high_pressure = merge(FULL_RUN.high_pressure, (production_time = 3u"ns",))))
const TIP3PFB_VALIDATION_RUN = merge(VALIDATION_RUN, (
    replicas = 4, adaptive_time = 16u"ns", production_time = 40u"ns",
    readiness_tolerance_kT = 0.5,
    high_pressure = merge(FULL_RUN.high_pressure, (production_extensions = 0,))))
# Its quick run samples the ladder with 4 walkers of 4 ns adaptive and 1 ns production
#   each (16 ns, the full run's adaptive length): the quick ladder's 0.5 ns per
#   walker leaves the 48 states' biases several kT off, and a production on them piled the
#   walkers into part of the ladder and left windows empty, so its MBAR could not be solved.
const TIP3PFB_QUICK_LADDER = (replicas = 4, adaptive_time = 4u"ns",
                              production_time = 1u"ns")
const TIP3PFB_PROTOCOL = "--tip3pfb-protocol" in ARGS
# `--evaluate --tip3pfb-protocol`: one validation epoch of a model's own parameters on the
#   protocol's ladder, pressure legs and families (to score TIP3P-FB, or another published
#   model, on the TIP3P fit's loss); no chain, so no prior or jump. Its quick run has the
#   protocol's quick ladder.
const TIP3PFB_EVALUATE_RUN = merge(TIP3PFB_VALIDATION_RUN, (
    tip3pfb_protocol = true, n_epochs = 0, n_validation_epochs = 1,
    families = TIP3PFB_FAMILIES, monitored_families = (:rdf, :secant_compressibility)))
# `--fit-dexp`: also fit the double exponential's α and β (`WATER_DEXP_BOUNDS`).
const FIT_DEXP = "--fit-dexp" in ARGS
# `--kl-target=<x>`: the trust region's KL step target instead of the settings'. A
#   validation kept an ESS fraction of 0.32 at a KL of 0.6 and 0.03 at 2.1, so the range
#   is (0, 1].
const KL_TARGET = let i = findfirst(startswith("--kl-target="), ARGS)
    isnothing(i) ? nothing : let x = tryparse(Float64, chopprefix(ARGS[i], "--kl-target="))
        !isnothing(x) && 0 < x <= 1 ? x :
            error("--kl-target must be a number in (0, 1], got $(ARGS[i])")
    end
end
with_options(settings) = merge(settings, GEOMETRY ? GEOMETRY_SETTINGS : (;),
                               DENSITY_ONLY ? DENSITY_ONLY_SETTINGS : (;),
                               DENSITY_ONLY && !("--quick" in ARGS) ? (; n_epochs=20) : (;),
                               WATER_MODEL == :tip3p && !EVALUATE && !DENSITY_ONLY &&
                                   !TIP3PFB_PROTOCOL ?
                                   merge(TIP3P_FIT_SETTINGS, "--quick" in ARGS ? (;) :
                                         (; n_epochs=20)) : (;),
                               TIP3PFB_PROTOCOL && !EVALUATE ?
                                   merge(TIP3PFB_PROTOCOL_SETTINGS, "--quick" in ARGS ?
                                         TIP3PFB_QUICK_LADDER :
                                         (; n_epochs=45)) : (;),
                               FIT_DEXP ? (; fit_dexp=true) : (;),
                               isnothing(KL_TARGET) ? (;) : (; kl_target=KL_TARGET))
const SETTINGS = with_options("--quick" in ARGS ?
    (STAGE == 1 ? merge(QUICK_RUN, (; STAGE1_RUN.families, STAGE1_RUN.monitored_families)) :
     EVALUATE && TIP3PFB_PROTOCOL ?
         merge(QUICK_RUN, (; TIP3PFB_EVALUATE_RUN.tip3pfb_protocol,
                           TIP3PFB_EVALUATE_RUN.n_epochs, TIP3PFB_EVALUATE_RUN.families,
                           TIP3PFB_EVALUATE_RUN.monitored_families), TIP3PFB_QUICK_LADDER) :
     EVALUATE ? merge(QUICK_RUN, (; EVALUATE_RUN.n_epochs, EVALUATE_RUN.families,
                                  EVALUATE_RUN.monitored_families)) :
                QUICK_RUN) :
    STAGE == 1 ? STAGE1_RUN : EVALUATE ?
        (TIP3PFB_PROTOCOL ? TIP3PFB_EVALUATE_RUN : EVALUATE_RUN) :
    TIP3PFB_PROTOCOL ? TIP3PFB_RUN :
    FULL_RUN)
# Stage 1 has no validation epochs; an evaluation's settings are already the validation ones.
const VALIDATION_SETTINGS = EVALUATE ? nothing : "--quick" in ARGS ? SETTINGS :
    STAGE == 1 ? nothing :
    with_options(TIP3PFB_PROTOCOL ? TIP3PFB_VALIDATION_RUN : VALIDATION_RUN)

# `--seed=<n>`: the run's seed instead of the default (e.g. to repeat an evaluation).
const RNG_SEED = let i = findfirst(startswith("--seed="), ARGS)
    isnothing(i) ? 20240720 : let x = tryparse(Int, chopprefix(ARGS[i], "--seed="))
        !isnothing(x) && x >= 0 ? x :
            error("--seed must be a non-negative integer, got $(ARGS[i])")
    end
end
const FT = Float32
const DT = FT(4)u"fs"
const P0 = FT(1)u"bar"
# The electrostatics of the liquid and the solvated λ leg: the reaction field, or
#   PME (tin-foil, Molly's defaults, the same 1 nm real-space cutoff) with `--pme`.
const NONBONDED_METHOD = "--pme" in ARGS ? SetupPME() :
    SetupCoulombReactionField(solvent_dielectric=FT(78.3))

# The temperature ladder and the states the targets refer to.
const TEMPERATURES_C = collect(14:41)
const TEMPERATURES_K = FT.(TEMPERATURES_C .+ 273.15) .* u"K"
const MIDDLE_STATE = findfirst(==(28), TEMPERATURES_C)
const ENTHALPY_REFERENCE_STATE = 1               # enthalpies relative to 14 °C
const RDF_STATE = findfirst(==(25), TEMPERATURES_C)
const DIELECTRIC_TEMPERATURES_C = collect(15:5:40)
const COMPRESSIBILITY_TEMPERATURES_C = collect(15:5:40)

# The self-solvation legs decouple the first water at 25 °C and 1 bar.
const SOLVATION_TEMPERATURE_C = 25
const SOLVATION_TEMPERATURE = FT(SOLVATION_TEMPERATURE_C + 273.15)u"K"
const SOLUTE_ATOMS = 1:3
const LAMBDA_SCHEDULE = FT.(range(1, 0; length=12))   # coupled → decoupled

# The secant compressibility compares the ladder's 25 °C density at P0 with that
#   of one NPT ensemble at 25 °C and SECANT_PRESSURE.
const SECANT_TEMPERATURE_C = 25
const SECANT_PRESSURE = FT(1000)u"bar"

const EXPERIMENTAL_DENSITIES = load_density_targets(
    joinpath(ARTIFACTS_DIR, "water_dens.csv"); temperatures=TEMPERATURES_C)
const EXPERIMENTAL_DIELECTRICS = load_dielectric_targets(
    joinpath(ARTIFACTS_DIR, "dielectric.csv");
    temperatures=DIELECTRIC_TEMPERATURES_C, ladder=TEMPERATURES_C)
const EXPERIMENTAL_ENTHALPIES = load_enthalpy_targets(
    joinpath(ARTIFACTS_DIR, "water_table.csv"); temperatures=TEMPERATURES_C)
const EXPERIMENTAL_COMPRESSIBILITIES = load_isobar_table(
    joinpath(ARTIFACTS_DIR, "water_table.csv"); temperatures=COMPRESSIBILITY_TEMPERATURES_C)
const EXPERIMENTAL_SELF_SOLVATION = self_solvation_reference(
    joinpath(ARTIFACTS_DIR, "water_saturation.csv"); temperature=SOLVATION_TEMPERATURE_C)
# In GPa⁻¹ (0.4017 from the IAPWS-95 isotherm).
const EXPERIMENTAL_SECANT_COMPRESSIBILITY = let
    low, high = load_isotherm_densities(joinpath(ARTIFACTS_DIR, "water_isotherm_25C.csv");
        temperature=SECANT_TEMPERATURE_C,
        pressures=[Float64(ustrip(u"bar", p)) for p in (P0, SECANT_PRESSURE)])
    secant_compressibility(low.density_gml, high.density_gml,
                           ustrip(u"GPa", 1.0 * (SECANT_PRESSURE - P0)))
end
const EXPERIMENTAL_RDFS = map(name -> load_rdf_targets(joinpath(ARTIFACTS_DIR, name)),
    (hh="processed_HH_soper.csv", ho="processed_HO_soper.csv", oo="processed_OO_soper.csv"))
const RDF_ELEMENTS = (hh=("H", "H"), ho=("H", "O"), oo=("O", "O"))

# The TIP3P-FB protocol: TIP3P-FB's table, the temperatures of the extra states of
#   its ladder (`TIP3PFB_LADDER`, below: the bridging states between the table's rows 10 K
#   apart, and one state 4 K below its coldest, at 1 atm) and the pressures of its
#   single-state legs.
const TIP3PFB_REFERENCE = load_tip3pfb_reference(
    joinpath(ARTIFACTS_DIR, "water_tip3pfb_reference.csv"))
const TIP3PFB_BRIDGE_TEMPERATURES_K = collect(385.0:10.0:445.0)
const TIP3PFB_COLD_END_K = 245.15
const TIP3PFB_LEG_PRESSURES_BAR = [r.pressure_bar for r in TIP3PFB_REFERENCE
                                   if r.pressure_bar >= 100]

"""The force field file of the water `model` without or with the dispersion correction."""
function model_force_field(model, dispersion_correction)
    inputs = WATER_MODELS[model]
    file = dispersion_correction ? inputs.dispersion_force_field : inputs.force_field
    isnothing(file) && throw(ArgumentError(dispersion_correction ?
        "the $(model) water has no force field with the long-range dispersion correction" :
        "the $(model) water runs only with the dispersion correction: drop " *
        "--no-dispersion-correction"))
    return file
end

function water_force_field(model=WATER_MODEL; dispersion_correction=DISPERSION_CORRECTION)
    inputs = WATER_MODELS[model]
    force_field = model_force_field(model, dispersion_correction)
    missing_files = filter(file -> !isnothing(file) && !isfile(file),
                           [force_field, inputs.residues, inputs.box, inputs.vacuum])
    isempty(missing_files) ||
        error("the $(model) water needs $(join(missing_files, ", "))")
    return MolecularForceField(force_field; float_type=FT, units=true,
                               custom_residue_templates=inputs.residues)
end

# The dielectric estimator below holds for the reaction field and for tin-foil PME. `model`
#   names the water model `ff` is (`WATER_MODELS`), `dispersion_correction` whether its force
#   field has the long-range dispersion correction (checked on the system).
function water_system(ff; array_type, nonbonded_method=NONBONDED_METHOD,
                      rigid_water=true, model=WATER_MODEL,
                      dispersion_correction=DISPERSION_CORRECTION)
    nonbonded_method isa Union{SetupCoulombReactionField, SetupPME} || throw(ArgumentError(
        "water electrostatics must be SetupCoulombReactionField or SetupPME"))
    box = System(WATER_MODELS[model].box, dispersion_correction_force_field(
                     ff, dispersion_correction); array_type, nonbonded_method,
                 constraints=:none, rigid_water, hydrogen_mass=3, float_type=FT)
    has_dispersion_correction(box) == dispersion_correction ||
        throw(ArgumentError("the $(model) force field gives a box " *
            (dispersion_correction ? "without" : "with") * " the dispersion correction"))
    return box
end

# `boundary`: the box the barostat's first trial volume step comes from (barostat.jl).
temperature_integrator(temperature, boundary; dt=DT, pressure=P0) = Langevin(
    dt=dt, temperature=temperature, friction=FT(1)u"ps^-1",
    coupling=(example_barostat(pressure, temperature, boundary),), remove_CM_motion=100)

state_name(temperature_c) = "$(temperature_c)C"

"""The name of the ladder state at `temperature_k`: °C as `state_name`, e.g. "25C", "106.85C"."""
function tip3pfb_state_name(temperature_k)
    c = round(temperature_k - 273.15; digits=2)
    return state_name(isinteger(c) ? Int(c) : c)
end
const TIP3PFB_LADDER = let rows = filter(r -> r.pressure_bar < 100, TIP3PFB_REFERENCE)
    temperatures = [r.temperature_k for r in rows]
    # ln P linear in T between the two rows around each bridge.
    function saturation_pressure(T)
        i = findlast(<(T), temperatures)
        (T0, P0_), (T1, P1) = ((rows[j].temperature_k, rows[j].pressure_bar) for j in (i, i + 1))
        return exp(log(P0_) + (T - T0) / (T1 - T0) * log(P1 / P0_))
    end
    states = sort!(vcat([(temperature_k=r.temperature_k, pressure_bar=r.pressure_bar)
                         for r in rows],
                        [(temperature_k=T, pressure_bar=saturation_pressure(T))
                         for T in TIP3PFB_BRIDGE_TEMPERATURES_K],
                        [(temperature_k=TIP3PFB_COLD_END_K,
                          pressure_bar=first(rows).pressure_bar)]);
                   by=s -> s.temperature_k)
    temperatures_k = [s.temperature_k for s in states]
    allunique(temperatures_k) || error("TIP3P-FB ladder: duplicate temperatures")
    (; temperatures_k, pressures_bar=[s.pressure_bar for s in states],
     names=tip3pfb_state_name.(temperatures_k), middle=cld(length(states), 2))
end

water_thermo_states(box) = [
    ThermoState(deepcopy(box), temperature_integrator(T, box.boundary); temperature=T,
                pressure=P0, name=state_name(c))
    for (c, T) in zip(TEMPERATURES_C, TEMPERATURES_K)]

"""The states of the TIP3P-FB protocol's ladder (`TIP3PFB_LADDER`), each at its pressure."""
tip3pfb_thermo_states(box) = [
    ThermoState(deepcopy(box), temperature_integrator(T, box.boundary; pressure=P);
                temperature=T, pressure=P, name)
    for (T, P, name) in zip(FT.(TIP3PFB_LADDER.temperatures_k) .* u"K",
                            FT.(TIP3PFB_LADDER.pressures_bar) .* u"bar", TIP3PFB_LADDER.names)]

# Every epoch starts from the same protocol: minimise at the `middle` state (28 °C), 100k
# steps at half the time step, 100k at the full one (at its `temperature` and `pressure`),
# then all states start from that configuration.
function equilibrate_water_states!(states, rng; n_threads, middle=MIDDLE_STATE,
                                   temperature=TEMPERATURES_K[middle], pressure=P0)
    T = temperature
    system = states[middle].system
    simulate!(system, SteepestDescentMinimizer(step_size=FT(0.01)u"nm", max_steps=1000))
    random_velocities!(system, T; rng)
    simulate!(system, temperature_integrator(T, system.boundary; dt=DT / 2, pressure),
              100_000; rng, n_threads)
    simulate!(system, temperature_integrator(T, system.boundary; pressure), 100_000;
              rng, n_threads)
    return copy_configuration!(states, middle)
end

# One replica starts in the middle of the ladder; more are spread over it.
initial_states(n_replicas; middle=MIDDLE_STATE, n_states=length(TEMPERATURES_C)) =
    n_replicas == 1 ? [middle] : round.(Int, range(1, n_states; length=n_replicas))

"""
The TSS ensemble of a temperature ladder `states`, equilibrated and started (one replica)
at its state `middle`, whose `temperature` and `pressure` the equilibration uses.
"""
function water_ensemble(states; settings=SETTINGS, middle=MIDDLE_STATE,
                        temperature=TEMPERATURES_K[middle], pressure=P0,
                        equilibrate! = (states, rng; n_threads) -> equilibrate_water_states!(
                            states, rng; n_threads, middle, temperature, pressure))
    n = length(states)
    return TSSEnsemble(states;
        graph=Molly.tss_grid_graph((n,); window_size=(4,), periodic=(false,)),
        n_md_steps=50, self_adjustment_steps=5,
        adaptive=TSSStage(duration=settings.adaptive_time, n_replicas=settings.replicas,
                          max_extensions=2),
        production=TSSStage(duration=settings.production_time,
                            n_replicas=settings.replicas,
                            frame_interval=get(settings, :frame_interval, 5u"ps"),
                            max_extensions=settings.production_extensions),
        equilibrate!, first_states=n_replicas -> initial_states(n_replicas; middle, n_states=n),
        reseed_temperature=temperature,
        carry_bias=true,                   # start each epoch from the previous TSS bias
        gamma=fill(1 / n, n),
        history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
        adaptive_gamma=nothing)
end

"""
The ensembles `(; solvated, vacuum)` of the two self-solvation legs: the first water
decoupled from the liquid (with the liquid's own system settings) and from vacuum, for the
water `model` that `ff` is.
"""
function water_self_solvation_ensembles(ff; array_type, nonbonded_method=NONBONDED_METHOD,
        rigid_water=true, settings=SETTINGS.lambda_legs, model=WATER_MODEL,
        dispersion_correction=DISPERSION_CORRECTION)
    # The λ builder decouples reaction-field, PME or plain Coulomb only.
    nonbonded_method isa Union{SetupCoulombReactionField, SetupPME} || throw(ArgumentError(
        "the self-solvation legs need SetupCoulombReactionField or SetupPME electrostatics"))
    inputs = WATER_MODELS[model]
    states = self_solvation_states(inputs.box, inputs.vacuum, ff, SOLUTE_ATOMS;
        array_type, float_type=FT, dt=DT, temperature=SOLVATION_TEMPERATURE, pressure=P0,
        lambda_schedule=LAMBDA_SCHEDULE, nonbonded_method, constraints=:none, rigid_water,
        dispersion_correction)
    leg(name) = self_solvation_ensemble(getproperty(states, name), name; settings, dt=DT,
        temperature=SOLVATION_TEMPERATURE, pressure=P0, float_type=FT)
    return (solvated=leg(:solvated), vacuum=leg(:vacuum))
end

"""
The ensemble of the secant compressibility's high-pressure leg: one NPT state of
the liquid `box` at `SECANT_TEMPERATURE_C` and `pressure` (default `SECANT_PRESSURE`; the
TIP3P-FB protocol's legs are at 1 to 9 kbar), with the ladder's integrator and
barostat (at that pressure), sampled through the TSS stages of the other legs (adaptive,
production) with the stage lengths and replicas of `settings` (`adaptive_time`,
`production_time`, `replicas`, `production_extensions`, and optionally `frame_interval`,
default 5 ps). Each epoch
equilibrates it as the ladder: minimisation, 100k steps at half the time step and 100k at
the full one, at the leg's pressure.
"""
function water_high_pressure_ensemble(box; settings=SETTINGS.high_pressure,
                                      pressure=SECANT_PRESSURE)
    T = TEMPERATURES_K[findfirst(==(SECANT_TEMPERATURE_C), TEMPERATURES_C)]
    integrator(; dt=DT) = temperature_integrator(T, box.boundary; dt, pressure)
    state = ThermoState(deepcopy(box), integrator(); temperature=T, pressure,
        name="$(state_name(SECANT_TEMPERATURE_C))_$(round(Int, ustrip(u"bar", pressure)))bar")
    function equilibrate!(states, rng; n_threads)
        system = only(states).system
        simulate!(system, SteepestDescentMinimizer(step_size=FT(0.01)u"nm", max_steps=1000))
        random_velocities!(system, T; rng)
        simulate!(system, integrator(dt=DT / 2), 100_000; rng, n_threads)
        simulate!(system, integrator(), 100_000; rng, n_threads)
        return states
    end
    return TSSEnsemble([state];
        n_md_steps=50, self_adjustment_steps=5,
        adaptive=TSSStage(duration=settings.adaptive_time, n_replicas=settings.replicas,
                          max_extensions=2),
        production=TSSStage(duration=settings.production_time,
                            n_replicas=settings.replicas,
                            frame_interval=get(settings, :frame_interval, 5u"ps"),
                            max_extensions=settings.production_extensions),
        equilibrate!, reseed_temperature=T,
        carry_bias=true, gamma=[1.0],
        # The adaptive readiness check's jackknife needs history forgetting
        history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
        adaptive_gamma=nothing)
end

"""The leg name of the TIP3P-FB protocol's leg at `pressure_bar`: 1 kbar is `high_pressure`."""
tip3pfb_leg_name(pressure_bar) = pressure_bar == 1000 ? :high_pressure :
    Symbol("high_pressure_$(round(Int, pressure_bar / 1000))kbar")

"""
The TIP3P-FB protocol's pressure legs, by `tip3pfb_leg_name`: one
[`water_high_pressure_ensemble`](@ref) of `box` at each pressure of the table's 298.15 K
rows (1 to 9 kbar), with the stages of `settings`.
"""
tip3pfb_pressure_legs(box; settings=SETTINGS.high_pressure) = NamedTuple(
    tip3pfb_leg_name(P) => water_high_pressure_ensemble(box; settings, pressure=FT(P)u"bar")
    for P in TIP3PFB_LEG_PRESSURES_BAR)

label_temperature(c) = lpad(c, 2, '0')
# The temperature span of a trend's rows in its labels, e.g. "14to41C".
trend_span(rows) = "$(label_temperature(first(rows).temperature_c))to" *
                   "$(label_temperature(last(rows).temperature_c))C"

#=
Target tolerances (`scale`): one point of the water-model quality score of Vega & Abascal
(Phys. Chem. Chem. Phys. 13, 19663, 2011), as used by Izadi et al. (J. Phys. Chem. Lett.
5, 3863, 2014): 0.5% of the density, 5% of the dielectric constant, and 5% of g(r) along
the RDF (at least 5% of g = 1). The κ_T, secant compressibility, self-solvation and
relative-enthalpy tolerances are provisional choices outside the score: 5%, 5%,
0.5 kJ/mol and 0.02 kJ/mol. Every family has weight 1, so each property counts once, as
in the score. The dielectric tolerance is `dielectric_tolerance` × ε (default 5%); the
Garnet fits loosen it: with fixed geometry the model lowers ε only by shrinking its charges, and the
electrostatic part of ΔG*_self scales as q², so a 5% tolerance trades the self-solvation
free energy for the dielectric. A number `rdf_tolerance` replaces the RDF tolerance by a
flat one in g(r) units (the Garnet fits' 0.04): 5% of g is loosest at the peaks,
where the model's error is. The trends (`temperature_trend_target`) take the
level tolerances of their per-temperature families (0.5% of the density level,
`dielectric_tolerance` × the geometric-mean ε) and `trend_slope_tolerance` × |experimental
slope| for the slopes (default `TREND_SLOPE_TOLERANCE`, 50%).
=#
"""
The targets of `families` on the temperature ensemble; `:self_solvation` also needs the
`legs` of [`water_self_solvation_ensembles`](@ref), `:secant_compressibility` the leg
`high_pressure` of [`water_high_pressure_ensemble`](@ref). Labels start with `label_prefix` and
families with `family_prefix`, so that these targets can be combined with those of other
systems. The dielectric tolerance is `dielectric_tolerance` × ε; the RDF tolerance is
5% of max(g, 1) with `rdf_tolerance = nothing`, else `rdf_tolerance` in every bin. The RDF
observable is `BinnedRDF`, or with `rdf_observable = :smoothed` the kernel-smoothed
`SmoothedRDF` on the same bins (differentiable in the coordinates, for constraint-geometry
parameters).
`:density_trend` and `:dielectric_trend` are the level and slope of the densities and of
ln ε over the temperatures of `:density` and `:dielectric`, with slope tolerances
`trend_slope_tolerance` × |experimental slope|. The TIP3P-FB protocol's families
(`TIP3PFB_FAMILIES`) need its ladder as `ensemble` and its pressure legs in `legs`
([`tip3pfb_targets`](@ref)).
"""
function water_targets(ensemble, box; families=SETTINGS.families, rigid_water=true,
                       legs=(;), label_prefix="water", family_prefix="",
                       dielectric_tolerance=0.05, rdf_tolerance=nothing,
                       trend_slope_tolerance=TREND_SLOPE_TOLERANCE, rdf_observable=:binned)
    rdf_observable in (:binned, :smoothed) || throw(ArgumentError(
        "rdf_observable must be :binned or :smoothed, got $(repr(rdf_observable))"))
    n_waters = water_molecule_count(box; rigid_water)
    targets = Xisto.AbstractTarget[]
    for family in families
        if family == :density
            rows = EXPERIMENTAL_DENSITIES
            push!(targets, AverageTarget(ensemble, DensityLogger(1);
                states=[state_name(r.temperature_c) for r in rows],
                reference=[r.density_kgl for r in rows] .* u"kg/L",
                scale=[0.005 * r.density_kgl for r in rows] .* u"kg/L",
                family=Symbol(family_prefix, :density),
                labels=["$(label_prefix)_density_$(label_temperature(r.temperature_c))C_kg_per_l"
                        for r in rows]))
        elseif family == :density_trend
            rows = EXPERIMENTAL_DENSITIES
            span = trend_span(rows)
            push!(targets, density_trend_target(ensemble,
                [state_name(r.temperature_c) for r in rows], [r.temperature_c for r in rows],
                [r.density_kgl for r in rows]; slope_tolerance=trend_slope_tolerance,
                family=Symbol(family_prefix, :density_trend),
                labels=["$(label_prefix)_density_level_$(span)_kg_per_l",
                        "$(label_prefix)_density_slope_$(span)_kg_per_l_per_K"]))
        elseif family == :rdf
            # One entry per bin, weighted by shell (water_data.jl).
            for (name, rows) in pairs(EXPERIMENTAL_RDFS)
                pairs_ = intermolecular_pairs(box, RDF_ELEMENTS[name]...)
                edges = collect(rdf_bin_edges(rows, FT))
                push!(targets, AverageTarget(ensemble,
                    rdf_observable == :smoothed ? SmoothedRDF(pairs_, edges) :
                                                  BinnedRDF(pairs_, edges);
                    states=state_name(25), reference=[r.rdf for r in rows],
                    scale=isnothing(rdf_tolerance) ? [0.05 * max(r.rdf, 1.0) for r in rows] :
                          fill(Float64(rdf_tolerance), length(rows)),
                    weight=rdf_target_weights(name, rows),
                    family=Symbol(family_prefix, :rdf),
                    labels=["$(label_prefix)_rdf_$(uppercase(String(name)))_25C_$(r.distance_angstrom)A"
                            for r in rows]))
            end
        elseif family == :enthalpy
            # H = (U + pV)/N in the 14 °C Hamiltonian (Xisto's ReducedPotential), plus
            # the kinetic difference between the two temperatures.
            ref = ENTHALPY_REFERENCE_STATE
            kinetic = [ustrip(u"kJ/mol", box.df / (2n_waters) * Unitful.R * T)
                       for T in TEMPERATURES_K]
            H = ReducedPotential(state=state_name(TEMPERATURES_C[ref]), per=n_waters)
            for (i, r) in pairs(EXPERIMENTAL_ENTHALPIES)
                i == ref && continue
                push!(targets, DerivedTarget(
                    (h, h0) -> h - h0 + kinetic[i] - kinetic[ref],
                    EnsembleAverage(ensemble, H; state=state_name(r.temperature_c)),
                    EnsembleAverage(ensemble, H; state=state_name(TEMPERATURES_C[ref]));
                    gradient=(_, g) -> g[1] .- g[2],
                    reference=r.delta_enthalpy_kjmol * u"kJ/mol", scale=0.02u"kJ/mol",
                    family=Symbol(family_prefix, :enthalpy),
                    labels=["$(label_prefix)_enthalpy_$(label_temperature(r.temperature_c))C_kj_per_mol"]))
            end
        elseif family == :dielectric
            # A fluctuation estimator of the dipole statistics, with its own gradient.
            for r in EXPERIMENTAL_DIELECTRICS
                T = TEMPERATURES_K[findfirst(==(r.temperature_c), TEMPERATURES_C)]
                push!(targets, DerivedTarget(m -> dielectric_constant(m, T),
                    EnsembleAverage(ensemble, DipoleStatistics(); state=state_name(r.temperature_c));
                    gradient=(m, g) -> dielectric_gradient(m[1], g[1], T),
                    reference=r.dielectric, scale=dielectric_tolerance * r.dielectric,
                    family=Symbol(family_prefix, :dielectric),
                    labels=["$(label_prefix)_dielectric_$(label_temperature(r.temperature_c))C"]))
            end
        elseif family == :dielectric_trend
            rows = EXPERIMENTAL_DIELECTRICS
            span = trend_span(rows)
            push!(targets, dielectric_trend_target(ensemble,
                [state_name(r.temperature_c) for r in rows], [r.temperature_c for r in rows],
                [TEMPERATURES_K[findfirst(==(r.temperature_c), TEMPERATURES_C)] for r in rows],
                [r.dielectric for r in rows]; level_tolerance=dielectric_tolerance,
                slope_tolerance=trend_slope_tolerance,
                family=Symbol(family_prefix, :dielectric_trend),
                labels=["$(label_prefix)_dielectric_level_$(span)",
                        "$(label_prefix)_dielectric_logslope_$(span)_per_K"]))
        elseif family == :compressibility
            # κ_T from the volume fluctuations, in GPa⁻¹.
            for r in EXPERIMENTAL_COMPRESSIBILITIES
                T = TEMPERATURES_K[findfirst(==(r.temperature_c), TEMPERATURES_C)]
                push!(targets, DerivedTarget(v -> isothermal_compressibility(v, T),
                    EnsembleAverage(ensemble, VolumeStatistics(); state=state_name(r.temperature_c));
                    gradient=(v, g) -> isothermal_compressibility_gradient(v[1], g[1], T),
                    reference=r.compressibility_per_gpa,
                    scale=0.05 * r.compressibility_per_gpa,
                    family=Symbol(family_prefix, :compressibility),
                    labels=["$(label_prefix)_compressibility_$(label_temperature(r.temperature_c))C_per_gpa"]))
            end
        elseif family == :secant_compressibility
            # κ_s between the ladder's state and the high-pressure leg, in GPa⁻¹.
            haskey(legs, :high_pressure) || throw(ArgumentError(
                "the :secant_compressibility family needs the high_pressure leg of " *
                "water_high_pressure_ensemble"))
            push!(targets, secant_compressibility_target(
                EnsembleAverage(legs.high_pressure, DensityLogger(1); state=1),
                EnsembleAverage(ensemble, DensityLogger(1);
                                state=state_name(SECANT_TEMPERATURE_C));
                pressure_difference=SECANT_PRESSURE - P0,
                reference=EXPERIMENTAL_SECANT_COMPRESSIBILITY,
                scale=0.05 * EXPERIMENTAL_SECANT_COMPRESSIBILITY,
                family=Symbol(family_prefix, :secant_compressibility),
                label="$(label_prefix)_secant_compressibility_$(SECANT_TEMPERATURE_C)C_" *
                      "$(round(Int, ustrip(u"bar", P0)))to" *
                      "$(round(Int, ustrip(u"bar", SECANT_PRESSURE)))bar_per_gpa"))
        elseif family == :self_solvation
            haskey(legs, :solvated) || throw(ArgumentError(
                "the :self_solvation family needs the legs of water_self_solvation_ensembles"))
            push!(targets, self_solvation_target(legs.solvated, legs.vacuum;
                lambda_schedule=LAMBDA_SCHEDULE, reference=EXPERIMENTAL_SELF_SOLVATION,
                scale=0.5u"kJ/mol", family=Symbol(family_prefix, :self_solvation),
                label="$(label_prefix)_self_solvation_$(SOLVATION_TEMPERATURE_C)C_kj_per_mol"))
        elseif family in TIP3PFB_FAMILIES
            append!(targets, tip3pfb_targets(family, ensemble, legs, box; rigid_water,
                                             label_prefix, family_prefix))
        else
            throw(ArgumentError("unknown water target family $(family)"))
        end
    end
    return targets
end

"""
The targets of the TIP3P-FB protocol's `family` (one of `TIP3PFB_FAMILIES`) on
its `ladder` (the states of `TIP3PFB_LADDER`) and its pressure legs, `legs` by
[`tip3pfb_leg_name`](@ref): one entry per row of `TIP3PFB_REFERENCE` the family covers,
with the family's `TIP3PFB_SCALES` factor as its tolerance, in the units of the table.
"""
function tip3pfb_targets(family, ladder, legs, box; rigid_water=true, label_prefix="water",
                         family_prefix="")
    n_waters = water_molecule_count(box; rigid_water)
    ladder_names = TIP3PFB_LADDER.names
    for P in TIP3PFB_LEG_PRESSURES_BAR
        haskey(legs, tip3pfb_leg_name(P)) || throw(ArgumentError(
            "the TIP3P-FB families need the pressure legs of tip3pfb_pressure_legs"))
    end
    on_ladder(r) = r.pressure_bar < 100
    # The ensemble and state of a table row: its ladder state, or its pressure leg.
    place(r) = on_ladder(r) ?
        (ladder, ladder_names[findfirst(==(r.temperature_k), TIP3PFB_LADDER.temperatures_k)]) :
        (getproperty(legs, tip3pfb_leg_name(r.pressure_bar)), 1)
    average(r, observable) = let (ensemble, state) = place(r)
        EnsembleAverage(ensemble, observable; state)
    end
    temperature(r) = FT(r.temperature_k) * u"K"
    label(r, quantity, unit) = "$(label_prefix)_fb_$(quantity)_$(r.label)" *
                               (isempty(unit) ? "" : "_$(unit)")
    name = Symbol(family_prefix, family)
    targets = Xisto.AbstractTarget[]
    if family == :fb_density
        for r in TIP3PFB_REFERENCE
            ensemble, state = place(r)
            push!(targets, AverageTarget(ensemble, DensityLogger(1); states=state,
                reference=r.density_kg_per_m3 * u"kg/m^3",
                scale=TIP3PFB_SCALES.density_kg_per_m3 * u"kg/m^3", family=name,
                labels=[label(r, "density", "kg_per_m3")]))
        end
    elseif family == :fb_hvap
        enthalpy = ReducedPotential(per=n_waters)
        for r in TIP3PFB_REFERENCE
            isnothing(r.hvap_kj_per_mol) && continue
            push!(targets, vaporization_enthalpy_target(average(r, enthalpy), temperature(r);
                reference=r.hvap_kj_per_mol - r.hvap_quantum_kj_per_mol -
                          r.hvap_nonideality_kj_per_mol,
                scale=TIP3PFB_SCALES.hvap_kj_per_mol, family=name,
                label=label(r, "hvap", "kj_per_mol")))
        end
    elseif family in (:fb_thermal_expansion, :fb_heat_capacity)
        expansion = family == :fb_thermal_expansion
        observable = expansion ? DensityLogger(1) : ReducedPotential(per=n_waters)
        # C_p: dH/dT of (U + pV)/N in cal/mol/K, plus the kinetic part (df/2N)·R.
        kinetic = ustrip(u"cal/(mol*K)", box.df / (2n_waters) * Unitful.R)
        for r in filter(on_ladder, TIP3PFB_REFERENCE)
            i = findfirst(==(r.temperature_k), TIP3PFB_LADDER.temperatures_k)
            1 < i < length(ladder_names) || continue
            neighbours = i-1:i+1
            averages = [EnsembleAverage(ladder, observable; state=ladder_names[j])
                        for j in neighbours]
            to_cal = expansion ? 1.0 : ustrip(u"cal/mol", 1.0 * first(averages).unit)
            # On the saturation line the neighbours' pressures differ: the derivative is
            #   along the ladder's path, and so is its reference.
            temperatures = TIP3PFB_LADDER.temperatures_k[neighbours]
            pressure_slope = sum(derivative_weights(temperatures, r.temperature_k) .*
                                 TIP3PFB_LADDER.pressures_bar[neighbours])
            path = tip3pfb_path_derivatives(r, pressure_slope)
            push!(targets, temperature_derivative_target(averages, temperatures;
                at=r.temperature_k,
                value=(_, a) -> a, gradient=(_, _, g) -> g, form=expansion ? :log : :linear,
                factor=expansion ? -1e4 : to_cal, offset=expansion ? 0.0 : kinetic,
                reference=expansion ? path.thermal_expansion_1e4_per_k :
                                      path.heat_capacity_cal_per_mol_k,
                scale=expansion ? TIP3PFB_SCALES.thermal_expansion_1e4_per_k :
                                  TIP3PFB_SCALES.heat_capacity_cal_per_mol_k,
                family=name, label=expansion ? label(r, "thermal_expansion", "1e-4_per_k") :
                                               label(r, "heat_capacity", "cal_per_mol_k")))
        end
    elseif family == :fb_compressibility
        # κ_T from the volume fluctuations, in 10⁻⁶ bar⁻¹ (100 per GPa⁻¹).
        for r in TIP3PFB_REFERENCE
            T = temperature(r)
            push!(targets, DerivedTarget(v -> 100 * isothermal_compressibility(v, T),
                average(r, VolumeStatistics());
                gradient=(v, g) -> 100 .* isothermal_compressibility_gradient(v[1], g[1], T),
                reference=r.compressibility_1e6_per_bar,
                scale=TIP3PFB_SCALES.compressibility_1e6_per_bar, family=name,
                labels=[label(r, "compressibility", "1e-6_per_bar")]))
        end
    elseif family == :fb_dielectric
        for r in TIP3PFB_REFERENCE
            T = temperature(r)
            push!(targets, DerivedTarget(m -> dielectric_constant(m, T),
                average(r, DipoleStatistics());
                gradient=(m, g) -> dielectric_gradient(m[1], g[1], T),
                reference=r.dielectric, scale=TIP3PFB_SCALES.dielectric, family=name,
                labels=[label(r, "dielectric", "")]))
        end
    else
        throw(ArgumentError("unknown TIP3P-FB family $(family)"))
    end
    return targets
end

# σ and ε within 25% of their values at the start of each epoch, and the charges through
# QEq; the double-exponential `alpha` and `beta` stay fixed.
const WATER_BOUNDS = Dict(name => 0.25 for name in
                          ("atom_O1_σ", "atom_O1_ϵ", "atom_H1_σ", "atom_H1_ϵ"))
const WATER_CHARGES = QEqCharges(select=["atom_O1_charge", "atom_H1_charge"], radius=0.25)
const WATER_PARAMETERS = FitParameters(bounds=WATER_BOUNDS, charges=WATER_CHARGES,
                                       regularization=nothing)
# TIP3P-FB is only evaluated (`--evaluate`, no chain): its "trained" parameters, the oxygen's
#   Lennard-Jones (the hydrogens have none) and the charges, only give its evaluation the
#   Garnet validation epochs' replay gradients and Fisher report.
const TIP3PFB_PARAMETERS = FitParameters(
    bounds=Dict(name => 0.25 for name in ("atom_tip3p-fb-O_σ", "atom_tip3p-fb-O_ϵ")),
    charges=QEqCharges(select=["atom_tip3p-fb-O_charge", "atom_tip3p-fb-H_charge"],
                       radius=0.25),
    regularization=nothing)
# TIP3P likewise (with the dispersion correction only).
const TIP3P_PARAMETERS = FitParameters(
    bounds=Dict(name => 0.25 for name in ("atom_tip3p-O_σ", "atom_tip3p-O_ϵ")),
    charges=QEqCharges(select=["atom_tip3p-O_charge", "atom_tip3p-H_charge"], radius=0.25),
    regularization=nothing)
# OPC3 and SPC/E likewise, by the atom types of their force fields.
evaluated_model_parameters(oxygen, hydrogen) = FitParameters(
    bounds=Dict(name => 0.25 for name in ("atom_$(oxygen)_σ", "atom_$(oxygen)_ϵ")),
    charges=QEqCharges(select=["atom_$(oxygen)_charge", "atom_$(hydrogen)_charge"],
                       radius=0.25),
    regularization=nothing)
# TIP4P-FB: its O's Lennard-Jones and the H and M charges (its O has none: a zero charge
#   has no relative QEq bounds).
const MODEL_PARAMETERS = (garnet=WATER_PARAMETERS, tip3p=TIP3P_PARAMETERS,
                          tip3pfb=TIP3PFB_PARAMETERS,
                          opc3=evaluated_model_parameters("opc3-O", "opc3-H"),
                          spce=evaluated_model_parameters("spce-O", "spce-H"),
                          tip4pfb=FitParameters(
                              bounds=Dict(name => 0.25 for name in
                                          ("atom_tip4p-fb-O_σ", "atom_tip4p-fb-O_ϵ")),
                              charges=QEqCharges(select=["atom_tip4p-fb-H_charge",
                                                         "atom_tip4p-fb-M_charge"],
                                                 radius=0.25),
                              regularization=nothing))
# Stage 2 (`train_geometry`): also the rigid water's O–H length (nm) and H–O–H angle
#   (radians), within absolute bounds fixed for the whole run (the force field's 0.0956 nm
#   and 106.4° lie inside). The KL step moves them by about 0.0002 nm or 0.2° per proposal,
#   so the bounds are a safety rail rather than a step limit. Widened from
#   0.105 nm and 112° after the Garnet fit under the TIP3P-FB protocol ended with its angle
#   at 111.97°, against the bound.
const WATER_GEOMETRY_BOUNDS = Dict("inter_HB_O1/H1_r0" => (0.090, 0.108),
                                   "inter_HA_H1/O1/H1_θ0" => (deg2rad(100.0), deg2rad(120.0)))
# TIP3P's: the same bounds as Garnet's, so that the two fits under the TIP3P-FB
#   protocol share their settings. TIP3P-FB itself was fitted with a prior and a trust radius
#   only, no bounds (Wang et al. 2014, SI); here they are a safety rail that the fit should
#   not reach. TIP3P's 0.09572 nm and 104.52° and TIP3P-FB's 0.10118 nm and 108.15° lie
#   inside.
const TIP3P_GEOMETRY_BOUNDS = Dict(
    "inter_HB_tip3p-O/tip3p-H_r0" => (0.090, 0.108),
    "inter_HA_tip3p-H/tip3p-O/tip3p-H_θ0" => (deg2rad(100.0), deg2rad(120.0)))

# `fit_dexp` (`--fit-dexp`, a diagnostic): also the double exponential's global α and
#   β, within absolute bounds that keep α > β (the potential's prefactors divide by α − β);
#   Garnet's 12.16 and 4.33 lie inside. They are global to Garnet, so a water-only fit of them
#   is never carried into the force field. α's upper bound admits the 16.8 of Horton et
#   al.'s (2023) double-exponential force field.
const WATER_DEXP_BOUNDS = Dict("inter_DEXP_alpha" => (9.0, 18.0),
                               "inter_DEXP_beta" => (2.5, 6.5))

"""
The parameters `settings` train for the water `model` (`train_geometry`: Garnet and TIP3P;
`fit_dexp`: Garnet only), regularised by `settings.regularization` (TIP3P with its
geometry, Garnet with its geometry or α and β; none if absent).
"""
function model_parameters(model, settings)
    model == :tip3p && get(settings, :train_geometry, false) && return FitParameters(
        bounds=merge(Dict(name => 0.25 for name in ("atom_tip3p-O_σ", "atom_tip3p-O_ϵ")),
                     TIP3P_GEOMETRY_BOUNDS),
        charges=TIP3P_PARAMETERS.charges,
        regularization=get(settings, :regularization, nothing))
    geometry = model == :garnet && get(settings, :train_geometry, false)
    dexp = model == :garnet && get(settings, :fit_dexp, false)
    geometry || dexp || return MODEL_PARAMETERS[model]
    return FitParameters(bounds=merge(WATER_BOUNDS, geometry ? WATER_GEOMETRY_BOUNDS : Dict(),
                                      dexp ? WATER_DEXP_BOUNDS : Dict()),
                         charges=WATER_CHARGES,
                         regularization=get(settings, :regularization, nothing))
end

"""
The problem of `settings` for the water `model`, with or without the long-range dispersion
correction: its `families` fitted, its `monitored_families` only recorded
(`RefinementProblem(; monitored)`). The settings' monitored families go with their fitted
ones: given other `families`, none are monitored unless `monitored_families` says so.
Settings with `tip3pfb_protocol = true` sample the TIP3P-FB protocol's ladder and pressure
legs instead of the temperature ladder.
"""
function build_problem(; settings=SETTINGS, array_type=default_array_type(),
                       families=settings.families,
                       monitored_families=families == settings.families ?
                           get(settings, :monitored_families, ()) : (),
                       model=WATER_MODEL, dispersion_correction=DISPERSION_CORRECTION,
                       parameters=model_parameters(model, settings),
                       nonbonded_method=NONBONDED_METHOD, rigid_water=true)
    ff = water_force_field(model; dispersion_correction)
    box = water_system(ff; array_type, nonbonded_method, rigid_water, model,
                       dispersion_correction)
    # The TIP3P-FB protocol has its own ladder and pressure legs.
    tip3pfb = get(settings, :tip3pfb_protocol, false)
    water = tip3pfb ?
        water_ensemble(tip3pfb_thermo_states(box); settings, middle=TIP3PFB_LADDER.middle,
            temperature=FT(TIP3PFB_LADDER.temperatures_k[TIP3PFB_LADDER.middle])u"K",
            pressure=FT(TIP3PFB_LADDER.pressures_bar[TIP3PFB_LADDER.middle])u"bar") :
        water_ensemble(water_thermo_states(box); settings)
    reads(family) = family in (families..., monitored_families...)
    legs = merge(
        reads(:self_solvation) ?
            water_self_solvation_ensembles(ff; array_type, nonbonded_method, rigid_water,
                                           settings=settings.lambda_legs, model,
                                           dispersion_correction) : (;),
        tip3pfb ? tip3pfb_pressure_legs(box; settings=settings.high_pressure) :
        reads(:secant_compressibility) ?
            (; high_pressure=water_high_pressure_ensemble(box;
                                                          settings=settings.high_pressure)) :
            (;))
    tolerances = (; dielectric_tolerance=get(settings, :dielectric_tolerance, 0.05),
                  rdf_tolerance=get(settings, :rdf_tolerance, nothing),
                  trend_slope_tolerance=get(settings, :trend_slope_tolerance,
                                            TREND_SLOPE_TOLERANCE),
                  rdf_observable=get(settings, :rdf_observable, :binned))
    targets = water_targets(water, box; families, rigid_water, legs, tolerances...)
    monitored = water_targets(water, box; families=monitored_families, rigid_water, legs,
                              tolerances...)
    return RefinementProblem(; ensembles=(; water, legs...), targets, parameters, monitored,
        family_weights=Dict(family => 1.0 for family in families),
        split=SplitValidation(targets; tolerance_scale=settings.split_tolerance_scale,
                              aggregation=:family_rms,
                              significance=settings.split_significance))
end

"""
The parameters stage 2 starts from, by name: the `parameters.csv` of a stage-1 checkpoint,
given as the file or as its checkpoint directory, with the values of `defaults` for the
names it lacks. `refine!` checks the names against the problem's.
"""
function start_parameters(path; defaults=Dict{String,Float64}())
    file = isdir(path) ? joinpath(path, "parameters.csv") : path
    isfile(file) || throw(ArgumentError("no parameters.csv at $(path)"))
    return merge(defaults, Dict(read_named_values(file)))
end

# The reaction field's solute dielectric is a parameter, never trained: a reaction-field
#   run starting from a checkpoint that lacks it (written by an earlier version) takes it
#   from its own setup. The rigid water's O–H length and H–O–H angle are parameters too
#   (constraint geometry): such a run takes them from the force field.
start_defaults() = merge(constraint_geometry_defaults(),
    NONBONDED_METHOD isa SetupCoulombReactionField ?
        Dict("inter_CO_solute_dielectric" => Float64(FT(NONBONDED_METHOD.solute_dielectric))) :
        Dict{String,Float64}())
constraint_geometry_defaults(model=WATER_MODEL) = Dict{String,Float64}(
    constraint_geometry_parameters(water_system(water_force_field(model); array_type=Array,
                                                model)))

# `kl_target` sets how far each proposal may move; the chain stops where the archive's
#   support ends, so a larger one reaches the same end point in fewer gradient rebuilds.
example_algorithm(settings) = ReplayTrustRegion(
    md_threads=default_md_threads(),
    kl_target=settings.kl_target, fisher_damping=0.1, eig_floor=1e-3,
    fisher_min_eigenvalue_tolerance=1e-3,
    max_proposals=settings.max_proposals, line_search_trials=4, min_line_search_scale=0.125,
    candidate_batch_size=16,
    readiness_tolerance_kT=settings.readiness_tolerance_kT,
    min_target_ess=settings.min_target_ess, min_candidate_ess=settings.min_candidate_ess,
    # A chain continues while every reweighted estimate keeps at least 1/2.5² of its
    # archive ESS: an estimate 2.5 times above its threshold on the archive then stays
    # above it (losing Kish ESS inflates the variance by the inverse of that fraction).
    min_target_retention=1 / 2.5^2, min_candidate_retention=1 / 2.5^2,
    jump=get(settings, :jump, JumpStep(rule=:expected_loss)),
    # Report (only) how much of each production looks unequilibrated; the dielectric
    # series (and its trend's) is |M|², the compressibility's the volume.
    equilibration_report=EquilibrationPolicy(observable_frame_values=Dict(
        :dielectric => dielectric_fluctuation_frame_value,
        :dielectric_trend => dielectric_fluctuation_frame_value,
        :compressibility => compressibility_fluctuation_frame_value,
        :fb_dielectric => dielectric_fluctuation_frame_value,
        :fb_compressibility => compressibility_fluctuation_frame_value)))
const ALGORITHM = example_algorithm(SETTINGS)
const VALIDATION_ALGORITHM = isnothing(VALIDATION_SETTINGS) ? nothing :
    example_algorithm(VALIDATION_SETTINGS)

const USAGE = "usage: julia --project=. $(PROGRAM_FILE) <run_dir> [--stage=1 | " *
    "--stage=2 --start=<stage-1 checkpoint> | " *
    "[--forcefield=garnet|tip3p|tip3pfb|opc3|spce|tip4pfb] " *
    "--evaluate] [--pme] [--no-dispersion-correction] [--geometry] [--density-only] " *
    "[--fit-dexp] [--tip3pfb-protocol] [--kl-target=<x>] [--seed=<n>] " *
    "[--quick] " *
    "[--resume [--stop-training]]"

"""
The stage of the run in `run_dir` from its `metadata.toml`: `:evaluate` if it trains no
epoch, else 2 if it started from given parameters, 1 if it monitors the self-solvation free
energy (only stage 1 does), `nothing` for a single-stage run. Every stage monitors some
targets, so monitored targets alone do not mark stage 1.
"""
function run_stage(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    get(metadata["run"], "n_epochs", nothing) == 0 && return :evaluate
    startswith(get(metadata["run"], "initial_parameters", ""), "given") && return 2
    monitored = get(metadata["problem"], "monitored_targets", [])
    for change in get(metadata, "changes", [])
        monitored = get(get(change, "problem", Dict()), "monitored_targets", monitored)
    end
    any(t -> get(t, "family", "") == "self_solvation", monitored) && return 1
    return nothing
end

"""
The type names of the general interactions of the liquid of the run in `run_dir`, from its
`metadata.toml` (runs written by earlier versions record none and had none).
"""
function run_general_interactions(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    ensembles = metadata["problem"]["ensembles"]
    for change in get(metadata, "changes", [])
        ensembles = get(get(change, "problem", Dict()), "ensembles", ensembles)
    end
    return get(ensembles["water"], "general_interactions", [])
end

"""Whether the run in `run_dir` has PME electrostatics (`--pme`)."""
run_pme(run_dir) = "PME" in run_general_interactions(run_dir)

"""Whether the run in `run_dir` fits only the density trend (`--density-only`)."""
function run_density_only(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    targets = get(metadata["problem"], "targets", [])
    for change in get(metadata, "changes", [])
        targets = get(get(change, "problem", Dict()), "targets", targets)
    end
    return !isempty(targets) && all(t -> get(t, "family", "") == "density_trend", targets)
end

"""
The KL step target of the run in `run_dir` (its algorithm's `kl_target`), from its metadata;
`nothing` if it records no algorithm.
"""
function run_kl_target(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    kl_target = get(get(metadata, "algorithm", Dict()), "kl_target", nothing)
    for change in get(metadata, "changes", [])
        kl_target = get(get(change, "algorithm", Dict()), "kl_target", kl_target)
    end
    return kl_target
end

"""Whether the run in `run_dir` trains the water geometry (`--geometry`), from its metadata."""
function run_geometry(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    parameters = get(metadata["problem"], "parameters", Dict())
    for change in get(metadata, "changes", [])
        parameters = get(get(change, "problem", Dict()), "parameters", parameters)
    end
    return any(in(union(keys(WATER_GEOMETRY_BOUNDS), keys(TIP3P_GEOMETRY_BOUNDS))),
               get(parameters, "active_names", []))
end

"""Whether the run in `run_dir` fits the TIP3P-FB protocol's families (`--tip3pfb-protocol`)."""
function run_tip3pfb_protocol(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    targets = get(metadata["problem"], "targets", [])
    for change in get(metadata, "changes", [])
        targets = get(get(change, "problem", Dict()), "targets", targets)
    end
    return any(t -> Symbol(get(t, "family", "")) in TIP3PFB_FAMILIES, targets)
end

"""Whether the run in `run_dir` trains the double exponential's α and β (`--fit-dexp`)."""
function run_fit_dexp(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    parameters = get(metadata["problem"], "parameters", Dict())
    for change in get(metadata, "changes", [])
        parameters = get(get(change, "problem", Dict()), "parameters", parameters)
    end
    return any(in(keys(WATER_DEXP_BOUNDS)), get(parameters, "active_names", []))
end

if abspath(PROGRAM_FILE) == @__FILE__
    for arg in filter(startswith("--"), ARGS)
        arg in ("--quick", "--resume", "--stage=1", "--stage=2", "--evaluate",
                "--dispersion-correction", "--no-dispersion-correction", "--pme",
                "--geometry", "--density-only", "--fit-dexp", "--tip3pfb-protocol",
                "--stop-training") ||
            startswith(arg, "--start=") || startswith(arg, "--forcefield=") ||
            startswith(arg, "--kl-target=") || startswith(arg, "--seed=") ||
            error("unknown option $(arg); ", USAGE)
    end
    EVALUATE && !isnothing(STAGE) && error("--evaluate takes no --stage; ", USAGE)
    EVALUATE && !isnothing(KL_TARGET) && error("--evaluate trains nothing: no --kl-target; ",
                                               USAGE)
    GEOMETRY && (EVALUATE || STAGE == 1 || !(WATER_MODEL in (:garnet, :tip3p))) && error(
        "--geometry trains the Garnet water's geometry in stage 2 (or a single-stage run); ",
        USAGE)
    DENSITY_ONLY && (EVALUATE || STAGE == 1 || !(WATER_MODEL in (:garnet, :tip3p))) && error(
        "--density-only fits the Garnet water's density trend in stage 2 (or a single-stage " *
        "run); ", USAGE)
    FIT_DEXP && (EVALUATE || STAGE == 1 || WATER_MODEL != :garnet) && error(
        "--fit-dexp fits the Garnet water's α and β in stage 2 (or a single-stage run); ",
        USAGE)
    TIP3PFB_PROTOCOL && !EVALUATE && (!(WATER_MODEL in (:tip3p, :garnet)) ||
                         !(NONBONDED_METHOD isa SetupPME) || !GEOMETRY ||
                         !isnothing(STAGE) || DENSITY_ONLY) && error(
        "--tip3pfb-protocol fits TIP3P or the Garnet water as TIP3P-FB was fitted: it needs " *
        "--forcefield=tip3p or garnet, --pme and --geometry and takes no --stage or " *
        "--density-only; ", USAGE)
    TIP3PFB_PROTOCOL && EVALUATE && !(NONBONDED_METHOD isa SetupPME) && error(
        "--evaluate --tip3pfb-protocol needs --pme; ", USAGE)
    "--dispersion-correction" in ARGS && !DISPERSION_CORRECTION && error(
        "--dispersion-correction and --no-dispersion-correction contradict; ", USAGE)
    WATER_MODEL in (:garnet, :tip3p) || EVALUATE ||
        error("the $(WATER_MODEL) water is only evaluated: add --evaluate; ", USAGE)
    WATER_MODEL == :tip4pfb && !TIP3PFB_PROTOCOL && error("the 4-site TIP4P-FB water is ",
        "evaluated on the TIP3P-FB protocol only (the self-solvation legs decouple three ",
        "atoms): add --tip3pfb-protocol --pme; ", USAGE)
    model_force_field(WATER_MODEL, DISPERSION_CORRECTION)
    args = filter(!startswith("--"), ARGS)
    length(args) == 1 || error(USAGE)
    run_dir = only(args)
    resume = "--resume" in ARGS
    stop_training = "--stop-training" in ARGS
    stop_training && !resume &&
        error("--stop-training ends the training of a resumed run: add --resume; ", USAGE)
    start = let i = findfirst(startswith("--start="), ARGS)
        isnothing(i) ? nothing : chopprefix(ARGS[i], "--start=")
    end
    isnothing(start) || STAGE == 2 || error("--start is for --stage=2; ", USAGE)
    STAGE == 2 && !resume && isnothing(start) && error("--stage=2 needs --start; ", USAGE)
    # A resumed run keeps its stage (or stays an evaluation).
    if resume && isfile(joinpath(run_dir, "metadata.toml"))
        stage = run_stage(run_dir)
        stage == (EVALUATE ? :evaluate : STAGE) || error("$(run_dir) is a ",
            isnothing(stage) ? "single-stage run (no --stage)" :
            stage == :evaluate ? "--evaluate run" : "--stage=$(stage) run",
            "; resume it with the same option")
        pme = NONBONDED_METHOD isa SetupPME
        run_pme(run_dir) == pme || error("$(run_dir) is a run ", pme ? "without" : "with",
            " PME; resume it with", pme ? "out" : "", " --pme")
        run_geometry(run_dir) == GEOMETRY || error("$(run_dir) is a run ",
            GEOMETRY ? "without" : "with", " trained geometry; resume it with",
            GEOMETRY ? "out" : "", " --geometry")
        run_density_only(run_dir) == DENSITY_ONLY || error("$(run_dir) is a run ",
            DENSITY_ONLY ? "fitting more than" : "fitting only", " the density trend; resume ",
            "it with", DENSITY_ONLY ? "out" : "", " --density-only")
        run_tip3pfb_protocol(run_dir) == TIP3PFB_PROTOCOL || error("$(run_dir) is a run ",
            TIP3PFB_PROTOCOL ? "without" : "with", " the TIP3P-FB protocol; resume it with",
            TIP3PFB_PROTOCOL ? "out" : "", " --tip3pfb-protocol")
        run_fit_dexp(run_dir) == FIT_DEXP || error("$(run_dir) is a run ",
            FIT_DEXP ? "without" : "with", " α and β trained; resume it with",
            FIT_DEXP ? "out" : "", " --fit-dexp")
        # An evaluation trains nothing, so it has no KL step target to keep.
        EVALUATE || isnothing(run_kl_target(run_dir)) ||
            run_kl_target(run_dir) == SETTINGS.kl_target ||
            error("$(run_dir) is a run with kl_target = ", run_kl_target(run_dir),
                  "; resume it with --kl-target=", run_kl_target(run_dir))
        check_run_dispersion_correction(run_dir, DISPERSION_CORRECTION)
        check_run_barostat(run_dir)
    end
    # Read by the run's setup only, so later epochs do not need the stage-1 checkpoint.
    refine!(build_problem, ALGORITHM; run_dir, seed=RNG_SEED,
            n_epochs=stop_training ? 0 : SETTINGS.n_epochs,
            n_validation_epochs=SETTINGS.n_validation_epochs,
            convergence=SETTINGS.convergence, resume, show_progress=true,
            leg_devices=default_leg_devices(),
            validation=isnothing(VALIDATION_SETTINGS) ? nothing :
                (; build_problem=() -> build_problem(; settings=VALIDATION_SETTINGS),
                 algorithm=VALIDATION_ALGORITHM),
            initial_parameters=isnothing(start) ? nothing : () -> begin
                warn_start_dispersion_correction(start, DISPERSION_CORRECTION)
                start_parameters(start; defaults=start_defaults())
            end,
            initial_parameters_source=isnothing(start) ? nothing : abspath(start))
end
