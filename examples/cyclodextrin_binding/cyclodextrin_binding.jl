# Refine the Garnet parameters of β-cyclodextrin, cyclopentanol and water jointly against the
# binding free energy of cyclopentanol to β-cyclodextrin, the hydration and self-solvation
# free energies of cyclopentanol, its liquid's density, isothermal compressibility and
# dielectric constant, β-cyclodextrin's partial molar volume in water, and the targets of
# the water example, all at 298.15 K and 1 bar.
#
#     julia --project=. examples/cyclodextrin_binding/cyclodextrin_binding.jl <run_dir> [--quick] [--resume [--stop-training]]
#         [--leg-devices=complex:0,guest_liquid:1,vacuum:cpu,default:1] [--max-concurrent-legs=N]
#
# With a GPU the legs run concurrently, the vacuum legs on the CPU (`GPU_LEG_DEVICES`);
#   --leg-devices replaces that placement and --max-concurrent-legs=1 runs one leg at a time.
#
# Six TSS simulations, each a λ ladder that decouples one molecule:
# - complex: cyclopentanol from β-cyclodextrin in water. A flat-bottom restraint on the
#   distance between the two centres of mass, the same in every state, keeps the decoupled
#   guest at the host. The guest leaves the cavity within nanoseconds without it, from
#   Garnet's start. Every state also restrains the host's glycosidic dihedrals (Taproom's
#   conformational restraint, `host_restraint`): unrestrained, the Garnet host's macrocycle
#   switches between round and elliptical shapes over tens of nanoseconds, which the λ
#   ladder cannot average within an epoch. The fitted ΔG_bind is therefore binding to the
#   restrained host, a defined observable but not the experiment's: the cycle leaves out
#   ΔA_R(free) − ΔA_R(bound), the restraint's release free energy from the free host minus
#   that from the bound one. That term is not added because it cannot be measured at this
#   cost (release legs from two free-host walkers, one trapped in a distorted host, gave
#   about +5 to +21 kJ/mol).
#   The guest's orientation (hydroxyl at either rim) mixes within a nanosecond at full
#   coupling, so one leg samples both of Taproom's binding poses.
# - solvent: cyclopentanol from water;
# - vacuum: cyclopentanol alone;
# - guest_liquid: cyclopentanol from its own liquid;
# - water_liquid: water from water;
# - water_vacuum: water alone.
#
# The cycles:
# - ΔG_bind = ΔF(solvent) − ΔF(complex) − RT ln(V_r/V°), with ΔF the decoupling free energy
#   (λ 1 → 0) and V_r the restraint's volume;
# - ΔG_hyd = ΔF(vacuum) − ΔF(solvent);
# - ΔG*_self = ΔF(vacuum) − ΔF(liquid), for the guest and for water.
#
# The liquid properties are averages in the fully coupled state (λ = 1) of the liquid legs,
# which are pure liquids there; those states get a heavier TSS weight. β-CD's partial molar
# volume is the complex leg's fully decoupled state (β-CD in water) minus its waters.
#
# `--quick` runs one short epoch that only checks that everything works (`QUICK_RUN`);
# `--resume` continues the run in <run_dir>; with `--stop-training` it trains no further
# epoch and runs the validation epochs on the latest trained parameters.
# `--leg-devices` samples the legs of each epoch concurrently, each on its device (`cpu`,
# `keep`: where `build_problem` put it, or a CUDA ordinal of the visible devices; `default`
# for the legs not listed), at most `--max-concurrent-legs` at once (refine!'s `leg_devices`).
# Without it the legs run one after the other. Start Julia with enough threads.

using Xisto
using Molly
using Unitful
using LinearAlgebra: dot, norm

# CUDA is optional. With it installed (in the default environment, say) and a working GPU,
# the simulations run there; pick the GPU with CUDA_VISIBLE_DEVICES.
const HAS_CUDA = Base.find_package("CUDA") !== nothing
if HAS_CUDA
    using CUDA
end
default_array_type() = HAS_CUDA && CUDA.functional() ? CuArray : Array

# Leg placement on a GPU (benchmark on two RTX 5090s with the quick settings, projected to
#   the full ones): the legs sampled concurrently, the solvated ones on the GPU the problem is
#   built on and the two vacuum legs (3 and 16 atoms, latency-bound there) on the CPU, about
#   4× faster; one MD thread per leg, as 32 spin on the vacuum legs (14× slower) and do not
#   speed up the GPU legs. Leg sampling then takes about 7.1 h per full epoch against 10.4 h
#   one leg after the other; a second GPU gave nothing measurable (the legs contend on the
#   host, and the complex, bound by its restraint's host-side force, sets the time). Without
#   a GPU the legs run one after the other with every thread.
const GPU_LEG_DEVICES = (vacuum=:cpu, water_vacuum=:cpu, default=:keep)
default_leg_devices() = default_array_type() === Array ? nothing : GPU_LEG_DEVICES
default_md_threads() = default_array_type() === Array ? Threads.nthreads() : 1

include(joinpath(@__DIR__, "..", "common", "reference_data.jl"))
include(joinpath(@__DIR__, "..", "common", "properties.jl"))
include(joinpath(@__DIR__, "..", "common", "barostat.jl"))
include(joinpath(@__DIR__, "..", "common", "dispersion_correction.jl"))
include(joinpath(@__DIR__, "..", "common", "lambda_ladder.jl"))
include(joinpath(@__DIR__, "..", "common", "self_solvation.jl"))
include(joinpath(@__DIR__, "..", "water_temperature", "water_data.jl"))
include(joinpath(@__DIR__, "..", "water_temperature", "water_properties.jl"))

# The force field and structures are in `ffields/` and `structures/` in the repository root;
# point XISTO_INPUT_DIR at another directory holding them to use different ones.
const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIR = get(ENV, "XISTO_INPUT_DIR", REPOSITORY_ROOT)
const ARTIFACTS_DIR = joinpath(REPOSITORY_ROOT, "artifacts")
const FORCE_FIELD_FILE = joinpath(INPUT_DIR, "ffields", "bcd_cpe_garnet.xml")
const RESIDUE_FILE = joinpath(INPUT_DIR, "ffields", "bcd_cpe_residues.xml")
structure(name) = joinpath(INPUT_DIR, "structures", name)
const COMPLEX_PDB = structure("cpe_bcd_complex.pdb")       # guest 1–16, β-CD 17–163, water
const SOLVENT_PDB = structure("cpe_water.pdb")             # guest 1–16, water
const GUEST_VACUUM_PDB = structure("cpe_vac.pdb")
const GUEST_LIQUID_PDB = structure("cpe_liquid.pdb")       # 145 cyclopentanol
const WATER_PDB = structure("hg_water.pdb")                # 586 water
const WATER_VACUUM_PDB = structure("hg_water_vac.pdb")

# Run settings, one stage set per λ leg. The stage lengths of the full and validation
#   settings are provisional: they are set from the precision each leg reached at the start
#   parameters (see below). The quick run has three replicas per leg (16 or 12 states in windows of 4), short stages and
#   loose validity thresholds, so that every stage runs once and nothing stops it; its
#   numbers are not results.
const SOLVATED_LEG = (replicas = 1, adaptive_time = 6u"ns",
                      production_time = 75u"ns", frame_interval = 5u"ps",
                      production_extensions = 3, production_extension_time = 20u"ns")
const VACUUM_LEG = merge(SOLVATED_LEG, (production_time = 20u"ns",
                                        production_extension_time = 10u"ns"))
# The settings that are not specific to the host–guest problem are those of the water fits:
#   up to 45 training epochs, two validation epochs, readiness 0.5 kT in training and
#   validation, and kl_target = 0.1.
const FULL_RUN = (
    n_epochs = 45, n_validation_epochs = 2,
    convergence = ConvergenceRule(patience=2, significance=1.0),
    # A first epoch with both precision extensions still ended at 1.07 (binding) and 1.29
    #   (guest self-solvation, which did not fall with 40 ns more guest liquid): looser
    #   limits for those two, with longer complex and solvent production below.
    max_target_standard_error = (; binding = 1.25, hydration = 1.0,
                                 guest_self_solvation = 1.5, water_self_solvation = 1.0),
    # Complex and solvent production from the TSS profile at the start parameters
    #   (one walker): ΔG_bind's SE is 0.5–0.9 kJ/mol at 40 ns of complex, and the solvent
    #   leg's 0.3 kJ/mol at 20 ns. Adaptive stages from the first full epoch at the start
    #   parameters (the adaptive stage has at most 5 attempts): the complex's largest TSS SE
    #   was 0.54, 0.48, 0.40 kT after 6, 12, 18 ns; the guest liquid's 0.96 → 0.45 kT over
    #   30 ns (about 35 ns to 0.4). Production starts once readiness passes. The guest
    #   liquid's production replay/TSS SE stayed at 0.28 kT from 75 to 95 ns (upper bound
    #   1.06 → 1.11 kT): 100 ns, then 40 ns extensions. Over four first-epoch runs the
    #   complex and the guest liquid passed readiness only at their 2nd–4th check (of 5),
    #   their SE falling as 1/√t: twice the adaptive time. Binding's SE was 1.38 tolerances
    #   at 50 ns of complex and 1.07 at 90 ns: complex 100 ns, solvent 65 ns.
    legs = (complex = merge(SOLVATED_LEG, (adaptive_time = 16u"ns",
                                           production_time = 100u"ns")),
            solvent = merge(SOLVATED_LEG, (production_time = 65u"ns",)), vacuum = VACUUM_LEG,
            guest_liquid = merge(SOLVATED_LEG, (adaptive_time = 24u"ns",
                                                production_time = 100u"ns",
                                                production_extension_time = 40u"ns")),
            water_liquid = merge(SOLVATED_LEG, (production_time = 30u"ns",)),
            water_vacuum = merge(VACUUM_LEG, (adaptive_time = 2u"ns",
                                              production_time = 1u"ns"))),
    jump = JumpStep(rule=:expected_loss),
    readiness_tolerance_kT = 0.5, split_tolerance_scale = 1.0,
    split_significance = 0.05,
    # Concurrent replay workers (Enzyme gradients), at most Julia's threads: launch with
    #   --threads=64. Julia 1.13 with Enzyme 0.13.221 or later is required: Enzyme 0.13.216
    #   on Julia 1.12 corrupted the heap (segfaults in the GC) with several workers.
    replay_threads = 64,
    min_target_ess = 50.0, min_candidate_ess = 50.0, kl_target = 0.1, max_proposals = 10,
)
# Validation: the higher ESS floors of the water fits; readiness and stage lengths as in
#   training (readiness only sets how evenly production covers the states, which the ESS
#   floors check).
const VALIDATION_RUN = merge(FULL_RUN, (min_target_ess = 100.0, min_candidate_ess = 200.0))
const QUICK_LEG = (replicas = 3, adaptive_time = 0.5u"ns",
                   production_time = 0.5u"ns", production_extensions = 1)
const QUICK_RUN = (
    n_epochs = 1, n_validation_epochs = 1, convergence = nothing,
    max_target_standard_error = Inf,
    # The guest's own liquid needs a longer adaptive stage: after 0.5 ns its TSS free
    #   energies are still tens of kT off, and the frozen production drifts to λ = 0
    legs = (complex = QUICK_LEG, solvent = QUICK_LEG, vacuum = QUICK_LEG,
            guest_liquid = merge(QUICK_LEG, (adaptive_time = 2u"ns",)),
            water_liquid = QUICK_LEG, water_vacuum = QUICK_LEG),
    jump = JumpStep(rule=:expected_loss),
    readiness_tolerance_kT = 100.0, split_tolerance_scale = 100.0,
    split_significance = 0.05,
    min_target_ess = 2.0, min_candidate_ess = 5.0, kl_target = 0.05, max_proposals = 3,
)
const SETTINGS = "--quick" in ARGS ? QUICK_RUN : FULL_RUN
const VALIDATION_SETTINGS = "--quick" in ARGS ? QUICK_RUN : VALIDATION_RUN

const RNG_SEED = 20261111
const FT = Float32
const DT = FT(4)u"fs"
const T0 = FT(298.15)u"K"           # every target's temperature
const T0_C = 25
const P0 = FT(1)u"bar"
# PME, as in the water fits: the λ builder gives each state its own PME with the solute's
#   charges scaled (lambda_ladder.jl), and the dipole-fluctuation dielectric assumes
#   conducting boundaries, which PME has.
const NONBONDED_METHOD = SetupPME()
const DISPERSION_CORRECTION = true  # the double exponential's (DExpDispersionCorrection)

const GUEST_ATOMS = 1:16
const HOST_ATOMS = 17:163
const WATER_ATOMS = 1:3
# Coupled → decoupled. The cyclopentanol legs have 16 states, the water legs the water
#   example's 12.
const GUEST_LAMBDAS = FT.(range(1, 0; length=16))
# The complex leg: electrostatics as the 16-state ladder (λ step 1/15), sterics refined,
#   finest near λ = 0, where the 16-state ladder's uncertainty sits
const COMPLEX_LAMBDAS = FT[1, 14/15, 13/15, 12/15, 11/15, 10/15, 9/15, 8/15,
                           0.47, 0.42, 0.37, 0.32, 0.27, 0.22, 0.18, 0.14, 0.10, 0.07, 0.04, 0]
const WATER_LAMBDAS = FT.(range(1, 0; length=12))
# TSS weight of the fully coupled state of the liquid legs relative to the other states:
#   their liquid properties are averaged there.
const PROPERTY_STATE_WEIGHT = 3.0

# The flat-bottom restraint of the complex leg on the guest–host centre-of-mass distance:
#   zero within R_FB, harmonic beyond. The bound guest's centre of mass sits within about
#   0.3 nm of the host's.
const RESTRAINT_K = FT(1000)u"kJ * mol^-1 * nm^-2"
const RESTRAINT_R_FB = FT(0.5)u"nm"
const STANDARD_VOLUME = 1u"L" / (1u"mol" * Unitful.Na)      # 1.661 nm³
# The host's conformational restraint: Taproom's β-CD definition (artifacts/taproom_bcd/,
#   used by Setiadi et al. 2024), the two glycosidic dihedrals of each of the seven links,
#   φ = O5–C1–O–C4′ at 108.7° and ψ = C1–O–C4′–C5′ at −112.5°, with E = k Δ² and
#   k = 6 kcal mol⁻¹ rad⁻² (pAPRika's convention, no 1/2, Δ wrapped by hand). Here it is a
#   one-term periodic torsion A (1 − cos Δ) with A = 2k, the same curvature at the target
#   and smooth across ±180°. Its parameters are named `inter_PT_hostrestraint_<i>_*` and
#   are never fitted.
const HOST_RESTRAINT_AMPLITUDE = FT(2 * 6 * 4.184)u"kJ/mol"
const HOST_RESTRAINT_TARGETS = (φ=FT(deg2rad(108.7)), ψ=FT(deg2rad(-112.5)))

"""
The mean binding free energy (kJ/mol) of `guest` to β-cyclodextrin over the rows of the
binding table, which holds independent measurements only.
"""
function load_binding_free_energy(path; guest)
    header, rows = read_csv_table(path)
    guest_i, temperature_i, value_i = map(name -> table_column(header, name, path),
        ("Guest", "Temperature (C)", "Binding free energy (kJ/mol)"))
    matches = filter(row -> row[guest_i] == guest, rows)
    isempty(matches) && throw(ArgumentError("$path has no rows for $(repr(guest))"))
    all(row -> table_temperature(row, temperature_i, path) == T0_C, matches) ||
        throw(ArgumentError("$path: the $(guest) rows must be at $(T0_C) °C"))
    return sum(row -> table_value(row, value_i, path), matches) / length(matches)
end

"""
β-cyclodextrin's partial molar volume (cm³/mol) at `temperature_k`: the mean of the
apparent molar volumes measured there (no concentration dependence, Origlia-Luster 2001).
"""
function load_host_partial_volume(path; temperature_k)
    header, rows = read_csv_table(path)
    temperature_i, value_i = map(name -> table_column(header, name, path),
        ("Temperature (K)", "Apparent molar volume (cm3/mol)"))
    matches = filter(row -> isapprox(table_value(row, temperature_i, path), temperature_k),
                     rows)
    isempty(matches) && throw(ArgumentError("$path has no rows at $(temperature_k) K"))
    return sum(row -> table_value(row, value_i, path), matches) / length(matches)
end

# Experimental references (artifacts/). Binding: the mean of the independent titration
#   calorimetry measurements of cyclopentanol with native β-CD (Rekharsky et al., J. Phys.
#   Chem. B 101, 87, 1997; Liu et al., J. Org. Chem. 69, 173, 2004). β-CD's partial molar
#   volume: Origlia-Luster et al., J. Chem. Thermodyn. 33, 1587 (2001). The guest liquid's
#   density and compressibility: Dzida, J. Chem. Eng. Data 54, 1034 (2009); its dielectric
#   constant: Shinomiya, Bull. Chem. Soc. Jpn. 63, 1087 (1990); its self-solvation free
#   energy RT ln(ρ_v/ρ_l) from the vapour pressure at 25 °C (Ambrose and Ghiassee,
#   J. Chem. Thermodyn. 19, 903, 1987); its hydration free energy: FreeSolv (Duarte Ramos
#   Matos et al., J. Chem. Eng. Data 62, 1559, 2017).
const EXPERIMENTAL_BINDING = load_binding_free_energy(
    joinpath(ARTIFACTS_DIR, "cyclodextrin_binding.csv"); guest="cyclopentanol")
const EXPERIMENTAL_HOST_VOLUME = load_host_partial_volume(
    joinpath(ARTIFACTS_DIR, "cyclodextrin_volume.csv"); temperature_k=298.15)
const EXPERIMENTAL_HYDRATION = load_hydration_free_energy(
    joinpath(ARTIFACTS_DIR, "hydration_free_energies.csv"); solute="cyclopentanol")
const EXPERIMENTAL_GUEST_LIQUID = isobar_rows(
    joinpath(ARTIFACTS_DIR, "cyclopentanol_table.csv"); temperatures=[T0_C],
    columns=("Density (g/ml)" => :density_kgl,
             "Isothermal compressibility (1/GPa)" => :compressibility_per_gpa))[T0_C]
const EXPERIMENTAL_GUEST_DIELECTRIC = only(load_dielectric_targets(
    joinpath(ARTIFACTS_DIR, "cyclopentanol_dielectric.csv"); temperatures=[T0_C],
    ladder=[T0_C])).dielectric
const EXPERIMENTAL_GUEST_SELF_SOLVATION = self_solvation_reference(
    joinpath(ARTIFACTS_DIR, "cyclopentanol_saturation.csv"); temperature=T0_C)
const EXPERIMENTAL_WATER_DENSITY = only(load_density_targets(
    joinpath(ARTIFACTS_DIR, "water_dens.csv"); temperatures=[T0_C])).density_kgl
const EXPERIMENTAL_WATER_DIELECTRIC = only(load_dielectric_targets(
    joinpath(ARTIFACTS_DIR, "dielectric.csv"); temperatures=[T0_C], ladder=[T0_C])).dielectric
const EXPERIMENTAL_WATER_COMPRESSIBILITY = only(load_isobar_table(
    joinpath(ARTIFACTS_DIR, "water_table.csv"); temperatures=[T0_C])).compressibility_per_gpa
const EXPERIMENTAL_WATER_SELF_SOLVATION = self_solvation_reference(
    joinpath(ARTIFACTS_DIR, "water_saturation.csv"); temperature=T0_C)
const EXPERIMENTAL_RDFS = map(name -> load_rdf_targets(joinpath(ARTIFACTS_DIR, name)),
    (hh="processed_HH_soper.csv", ho="processed_HO_soper.csv", oo="processed_OO_soper.csv"))
const RDF_ELEMENTS = (hh=("H", "H"), ho=("H", "O"), oo=("O", "O"))

bcd_force_field() = MolecularForceField(
    FORCE_FIELD_FILE; float_type=FT, units=true, custom_residue_templates=RESIDUE_FILE)

restraint() = BiasPotential(
    CalcDist(collect(GUEST_ATOMS), collect(HOST_ATOMS), CalcCMDist()),
    FlatBottomSquareBias(RESTRAINT_K, RESTRAINT_R_FB, zero(RESTRAINT_R_FB)))

"""
The restraint's volume V_r = ∫ exp(−βU_r) d³r: the flat-bottom sphere plus its harmonic
shell, 4π ∫₀^∞ (R + x)² exp(−a x²) dx with a = k/(2k_BT), in closed form.
"""
function restraint_volume(k=RESTRAINT_K, r_fb=RESTRAINT_R_FB, temperature=T0)
    a = uconvert(u"nm^-2", k / (2 * Unitful.R * temperature))
    shell = 4π * (r_fb^2 * sqrt(π / a) / 2 + r_fb / a + sqrt(π / a^3) / 4)
    return uconvert(u"nm^3", 4π / 3 * r_fb^3 + shell)
end

"""The cycle's correction for releasing the decoupled guest from V_r to the standard volume."""
restraint_correction(temperature=T0) = uconvert(u"kJ/mol",
    -Unitful.R * temperature * log(restraint_volume() / uconvert(u"nm^3", STANDARD_VOLUME)))

"""
The 14 glycosidic dihedrals of β-CD in `sys`, as (atoms, target) pairs: φ (O5, C1, O, C4′) and
ψ (C1, O, C4′, C5′) of each link, found from the host's bond graph. A glycosidic oxygen
bonds two carbons that are far apart around the macrocycle without it (unlike the ring
oxygen's C1 and C5); C1 is the one bonded to a second oxygen, the ring's O5; C5′ is the
neighbour of C4′ bonded to a ring oxygen.
"""
function glycosidic_dihedrals(sys)
    element = [d.element for d in sys.atoms_data]
    host = Set(HOST_ATOMS)
    bonded = Dict(a => Int[] for a in host)
    for (i, j) in sys.topology.bonded_atoms
        i in host && j in host && (push!(bonded[i], j); push!(bonded[j], i))
    end
    carbons(a) = filter(b -> element[b] == "C", bonded[a])
    ether(o) = element[o] == "O" && length(carbons(o)) == 2
    # Bonds between `from` and `to` without atom `skip` (breadth-first)
    function bond_distance(from, to, skip)
        seen, frontier, n = Set([from, skip]), [from], 0
        while !isempty(frontier)
            to in frontier && return n
            frontier = [b for a in frontier for b in bonded[a] if !(b in seen) && (push!(seen, b); true)]
            n += 1
        end
        return typemax(Int)
    end
    glycosidic = filter(o -> ether(o) && bond_distance(carbons(o)..., o) > 6, sort(collect(host)))
    length(glycosidic) == 7 || error("expected 7 glycosidic oxygens in β-CD, found $(length(glycosidic))")
    dihedrals = Tuple{NTuple{4, Int}, FT}[]
    for o in glycosidic
        c1 = only(filter(c -> count(b -> element[b] == "O", bonded[c]) == 2, carbons(o)))
        c4 = only(filter(!=(c1), carbons(o)))
        o5 = only(filter(b -> b != o && element[b] == "O", bonded[c1]))
        c5 = only(filter(b -> any(x -> x != c4 && ether(x) && !(x in glycosidic), bonded[b]),
                         carbons(c4)))
        push!(dihedrals, ((o5, c1, o, c4), HOST_RESTRAINT_TARGETS.φ),
                         ((c1, o, c4, c5), HOST_RESTRAINT_TARGETS.ψ))
    end
    return dihedrals
end

"""
The host's conformational restraint on `sys` (see `HOST_RESTRAINT_AMPLITUDE`), as a torsion
list on `array_type`, its amplitude scaled by `scale`. `tag` makes the parameter names
unique: the replay injects one parameter set into every state, so states whose restraints
differ need their own names.
"""
function host_restraint(sys, array_type; scale=1, tag="")
    dihedrals = glycosidic_dihedrals(sys)
    inters = [PeriodicTorsion(periodicities=[1], phases=[target + FT(π)],
                              ks=[FT(scale) * HOST_RESTRAINT_AMPLITUDE])
              for (_, target) in dihedrals]
    atom(k) = to_device([d[k] for (d, _) in dihedrals], array_type)
    return InteractionList4Atoms(atom(1), atom(2), atom(3), atom(4),
                                 to_device(inters, array_type),
                                 ["hostrestraint$(tag)_$i" for i in eachindex(dihedrals)])
end

"""
The host's shape and the guest's orientation in a frame of the complex leg, for monitoring:
`[cv, primary]`, with `cv` the relative spread of the glycosidic oxygens' distances from
their centroid (0 for a round macrocycle; the restraint's Taproom host has 0) and `primary`
1 when the guest's hydroxyl oxygen lies on the primary-rim side of that centroid (towards
the O6 hydroxyls) and 0 otherwise. Its average is the primary-rim pose's population.
"""
struct HostShape <: Function
    glycosidic::Vector{Int}
    primary::Vector{Int}
    secondary::Vector{Int}
    guest_oxygen::Int
end
function HostShape(sys)
    element = [d.element for d in sys.atoms_data]
    bonded = Dict(a => Int[] for a in 1:last(HOST_ATOMS))
    for (i, j) in sys.topology.bonded_atoms
        i <= last(HOST_ATOMS) && j <= last(HOST_ATOMS) && (push!(bonded[i], j); push!(bonded[j], i))
    end
    hydroxyls = filter(o -> element[o] == "O" && any(b -> element[b] == "H", bonded[o]),
                       collect(HOST_ATOMS))
    # O6 hangs on the CH2 carbon C6; O2 and O3 on CH carbons
    on_ch2(o) = count(b -> element[b] == "H",
                      bonded[only(filter(b -> element[b] == "C", bonded[o]))]) == 2
    primary = filter(on_ch2, hydroxyls)
    (length(primary), length(hydroxyls)) == (7, 21) || error("β-CD hydroxyls not recognised")
    return HostShape([d[3] for (d, _) in glycosidic_dihedrals(sys)[1:2:end]], primary,
                     setdiff(hydroxyls, primary),
                     only(filter(o -> element[o] == "O", collect(GUEST_ATOMS))))
end
function (h::HostShape)(sys, args...; kwargs...)
    coords, boundary = from_device(sys.coords), sys.boundary
    ref = coords[first(h.glycosidic)]
    unwrap(i) = ref + vector(ref, coords[i], boundary)
    centroid(idx) = sum(unwrap, idx) / length(idx)
    c = centroid(h.glycosidic)
    r = [norm(unwrap(i) - c) for i in h.glycosidic]
    mean_r = sum(r) / length(r)
    cv = sqrt(sum(x -> (x - mean_r)^2, r) / (length(r) - 1)) / mean_r
    side = dot(unwrap(h.guest_oxygen) - c, centroid(h.primary) - centroid(h.secondary))
    return [ustrip(cv), ustrip(side) > 0 ? 1.0 : 0.0]
end
Xisto.depends_on_parameters(::HostShape) = false
Xisto.uses_neighbors(::HostShape) = false

leg_integrator(system, is_vacuum) = first(tss_integrators(; dt=DT, temperature=T0,
    pressure=P0, float_type=FT, is_vacuum, boundary=system.boundary))

"""
The λ states of the complex leg: the guest decoupled from the complex, with the guest–host
restraint and the host's conformational restraint in every state.
"""
function complex_states(ff; array_type, lambdas=COMPLEX_LAMBDAS)
    base = base_tss_system(COMPLEX_PDB, array_type; ff, float_type=FT,
                           nonbonded_method=NONBONDED_METHOD,
                           dispersion_correction=DISPERSION_CORRECTION)
    restrained = System(base; general_inters=(values(base.general_inters)..., restraint()),
                        specific_inter_lists=(base.specific_inter_lists...,
                                              host_restraint(base, array_type)))
    return alchemical_tss_states(restrained, GUEST_ATOMS, leg_integrator(restrained, false),
                                 array_type; lambda_schedule=lambdas)
end

decoupling_states(box_pdb, vacuum_pdb, ff, atoms, lambdas; array_type) = self_solvation_states(
    box_pdb, vacuum_pdb, ff, atoms; array_type, float_type=FT, dt=DT, temperature=T0,
    pressure=P0, lambda_schedule=lambdas, nonbonded_method=NONBONDED_METHOD,
    constraints=:hbonds, dispersion_correction=DISPERSION_CORRECTION)

"""Uniform TSS weights, the first state's `PROPERTY_STATE_WEIGHT` times heavier."""
function property_gamma(n)
    w = ones(n)
    w[1] = PROPERTY_STATE_WEIGHT
    return w ./ sum(w)
end

"""
The six λ-leg ensembles (see the header), with the stages of `settings.legs` and the λ
schedules `complex_lambdas` (complex leg), `guest_lambdas` (the other cyclopentanol legs)
and `water_lambdas`.
"""
function binding_ensembles(ff; array_type, settings, complex_lambdas=COMPLEX_LAMBDAS,
                           guest_lambdas=GUEST_LAMBDAS,
                           water_lambdas=WATER_LAMBDAS)
    solvent = decoupling_states(SOLVENT_PDB, GUEST_VACUUM_PDB, ff, GUEST_ATOMS,
                                guest_lambdas; array_type)
    guest_liquid = decoupling_states(GUEST_LIQUID_PDB, GUEST_VACUUM_PDB, ff, GUEST_ATOMS,
                                     guest_lambdas; array_type).solvated
    water = decoupling_states(WATER_PDB, WATER_VACUUM_PDB, ff, WATER_ATOMS, water_lambdas;
                              array_type)
    ensemble(states, name, leg; gamma=fill(1 / length(states), length(states))) =
        self_solvation_ensemble(states, leg; settings=getproperty(settings.legs, name),
                                dt=DT, temperature=T0, pressure=P0, float_type=FT, gamma)
    return (
        complex=ensemble(complex_states(ff; array_type, lambdas=complex_lambdas), :complex,
                         :solvated),
        solvent=ensemble(solvent.solvated, :solvent, :solvated),
        vacuum=ensemble(solvent.vacuum, :vacuum, :vacuum),
        guest_liquid=ensemble(guest_liquid, :guest_liquid, :solvated;
                              gamma=property_gamma(length(guest_liquid))),
        water_liquid=ensemble(water.solvated, :water_liquid, :solvated;
                              gamma=property_gamma(length(water.solvated))),
        water_vacuum=ensemble(water.vacuum, :water_vacuum, :vacuum),
    )
end

water_count(system) = count(==("HOH"), getfield.(system.atoms_data, :res_name)) ÷ 3
n_states(ensemble) = length(Xisto.template_states(ensemble))
leg(ensemble; coefficient=1, name) = ThermodynamicCycleLeg(ensemble, 1 => n_states(ensemble);
                                                          coefficient, name)

# 1 nm³ per molecule in cm³/mol
const NM3_TO_CM3_PER_MOL = ustrip(u"cm^3/mol", 1u"nm^3" * Unitful.Na)

"""
The targets; every family has weight 1. The water tolerances are the water example's
(dielectric 15 %, RDF 0.04 in g(r) units).
"""
function binding_targets(e)
    targets = Xisto.AbstractTarget[]
    push!(targets, FreeEnergyTarget(
        ThermodynamicCycle(leg(e.solvent; name=:solvent),
                           leg(e.complex; coefficient=-1, name=:complex);
                           correction=restraint_correction());
        reference=EXPERIMENTAL_BINDING * u"kJ/mol", scale=0.5u"kJ/mol", family=:binding,
        label="cpe_bcd_binding_free_energy_25C_kj_per_mol"))
    push!(targets, FreeEnergyTarget(
        ThermodynamicCycle(leg(e.vacuum; name=:vacuum),
                           leg(e.solvent; coefficient=-1, name=:solvent));
        reference=EXPERIMENTAL_HYDRATION.free_energy_kjmol * u"kJ/mol", scale=1.0u"kJ/mol",
        family=:hydration, label="cpe_hydration_free_energy_25C_kj_per_mol"))
    push!(targets, FreeEnergyTarget(
        ThermodynamicCycle(leg(e.vacuum; name=:vacuum),
                           leg(e.guest_liquid; coefficient=-1, name=:liquid));
        reference=EXPERIMENTAL_GUEST_SELF_SOLVATION, scale=0.5u"kJ/mol",
        family=:guest_self_solvation, label="cpe_self_solvation_25C_kj_per_mol"))
    push!(targets, FreeEnergyTarget(
        ThermodynamicCycle(leg(e.water_vacuum; name=:vacuum),
                           leg(e.water_liquid; coefficient=-1, name=:liquid));
        reference=EXPERIMENTAL_WATER_SELF_SOLVATION, scale=0.5u"kJ/mol",
        family=:water_self_solvation, label="water_self_solvation_25C_kj_per_mol"))

    # β-CD's partial molar volume: the complex box with the guest decoupled, less its waters
    #   at the pure liquid's molar volume (the decoupled guest occupies no volume).
    complex_box = Xisto.template_states(e.complex)[end].system
    water_box = Xisto.template_states(e.water_liquid)[1].system
    ratio = water_count(complex_box) / water_count(water_box)
    push!(targets, DerivedTarget(
        (vc, vw) -> (vc[1] - ratio * vw[1]) * NM3_TO_CM3_PER_MOL,
        EnsembleAverage(e.complex, VolumeStatistics(); state=n_states(e.complex)),
        EnsembleAverage(e.water_liquid, VolumeStatistics(); state=1);
        gradient=(_, g) -> [(gc[1] - ratio * gw[1]) * NM3_TO_CM3_PER_MOL
                            for (gc, gw) in zip(g[1], g[2])],
        reference=EXPERIMENTAL_HOST_VOLUME, scale=10.0, family=:host_volume,
        labels=["bcd_partial_molar_volume_25C_cm3_per_mol"]))

    for (prefix, ens, density, dielectric, dielectric_tolerance, compressibility) in (
            ("cpe", e.guest_liquid, EXPERIMENTAL_GUEST_LIQUID.density_kgl,
             EXPERIMENTAL_GUEST_DIELECTRIC, 0.05,
             EXPERIMENTAL_GUEST_LIQUID.compressibility_per_gpa),
            ("water", e.water_liquid, EXPERIMENTAL_WATER_DENSITY,
             EXPERIMENTAL_WATER_DIELECTRIC, 0.15, EXPERIMENTAL_WATER_COMPRESSIBILITY))
        family(name) = Symbol(prefix == "cpe" ? "guest" : "water", "_", name)
        push!(targets, AverageTarget(ens, DensityLogger(1); states=1,
            reference=density * u"kg/L", scale=0.005 * density * u"kg/L",
            family=family(:density), labels=["$(prefix)_density_25C_kg_per_l"]))
        push!(targets, DerivedTarget(m -> dielectric_constant(m, T0),
            EnsembleAverage(ens, DipoleStatistics(); state=1);
            gradient=(m, g) -> dielectric_gradient(m[1], g[1], T0),
            reference=dielectric, scale=dielectric_tolerance * dielectric,
            family=family(:dielectric), labels=["$(prefix)_dielectric_25C"]))
        push!(targets, DerivedTarget(v -> isothermal_compressibility(v, T0),
            EnsembleAverage(ens, VolumeStatistics(); state=1);
            gradient=(v, g) -> isothermal_compressibility_gradient(v[1], g[1], T0),
            reference=compressibility, scale=0.05 * compressibility,
            family=family(:compressibility), labels=["$(prefix)_compressibility_25C_per_gpa"]))
    end

    water_box_coupled = Xisto.template_states(e.water_liquid)[1].system
    for (name, rows) in pairs(EXPERIMENTAL_RDFS)
        pairs_ = intermolecular_pairs(water_box_coupled, RDF_ELEMENTS[name]...)
        push!(targets, AverageTarget(e.water_liquid,
            BinnedRDF(pairs_, collect(rdf_bin_edges(rows, FT))); states=1,
            reference=[r.rdf for r in rows], scale=fill(0.04, length(rows)),
            weight=rdf_target_weights(name, rows), family=:water_rdf,
            labels=["water_rdf_$(uppercase(String(name)))_25C_$(r.distance_angstrom)A"
                    for r in rows]))
    end
    return targets
end

"""
The monitored targets: the host's shape and the guest's primary-rim population in the
complex leg's bound state (λ = 1), recorded every checkpoint and never fitted. Their
references are nominal, as there are no measurements: Taproom's round host (cv 0, within
0.05) and no orientational preference (population 0.5, within 0.5).
"""
function binding_monitored(e)
    sys = Xisto.template_states(e.complex)[1].system
    return Xisto.AbstractTarget[AverageTarget(e.complex, HostShape(sys); states=1,
        reference=[0.0, 0.5], scale=[0.05, 0.5], family=:host_shape,
        labels=["bcd_o4_cv_bound", "cpe_primary_rim_population_bound"])]
end

# σ and ε of every atom type and every torsion amplitude (all nonzero) within 25 % of their
# values at the start of each epoch, except the host restraint's; every charge through QEq,
# each molecule kept neutral; the double-exponential `alpha` and `beta` and the constraint
# geometry stay fixed.
const ATOM_TYPES = vcat(["C$i" for i in 1:9], ["O$i" for i in 1:7], ["H$i" for i in 1:14])
const BINDING_PARAMETERS = FitParameters(
    bounds=vcat([name => 0.25 for t in ATOM_TYPES for name in ("atom_$(t)_σ", "atom_$(t)_ϵ")],
                [r"^inter_PT_(?!hostrestraint).+_k_\d+$" => 0.25]),
    charges=QEqCharges(select=["atom_$(t)_charge" for t in ATOM_TYPES], radius=0.25),
    regularization=nothing)

"""The problem of `settings`; the λ schedules as `binding_ensembles`."""
function build_problem(; settings=SETTINGS, array_type=default_array_type(),
                       complex_lambdas=COMPLEX_LAMBDAS, guest_lambdas=GUEST_LAMBDAS,
                       water_lambdas=WATER_LAMBDAS)
    ff = bcd_force_field()
    ensembles = binding_ensembles(ff; array_type, settings, complex_lambdas, guest_lambdas,
                                  water_lambdas)
    targets = binding_targets(ensembles)
    return RefinementProblem(; ensembles, targets, parameters=BINDING_PARAMETERS,
        monitored=binding_monitored(ensembles),
        split=SplitValidation(targets; tolerance_scale=settings.split_tolerance_scale,
                              aggregation=:family_rms,
                              significance=settings.split_significance))
end

# The replay trust-region algorithm, with the water example's settings.
example_algorithm(settings) = ReplayTrustRegion(
    kl_target=settings.kl_target, fisher_damping=0.1, eig_floor=1e-3,
    fisher_min_eigenvalue_tolerance=1e-3,
    max_proposals=settings.max_proposals, line_search_trials=4, min_line_search_scale=0.125,
    candidate_batch_size=16,
    readiness_tolerance_kT=settings.readiness_tolerance_kT,
    min_target_ess=settings.min_target_ess, min_candidate_ess=settings.min_candidate_ess,
    max_target_standard_error=settings.max_target_standard_error,
    min_target_retention=1 / 2.5^2, min_candidate_retention=1 / 2.5^2,
    jump=settings.jump,
    replay_threads=min(get(settings, :replay_threads, Threads.nthreads()), Threads.nthreads()),
    md_threads=default_md_threads(),
    equilibration_report=EquilibrationPolicy(observable_frame_values=Dict(
        :guest_dielectric => dielectric_fluctuation_frame_value,
        :water_dielectric => dielectric_fluctuation_frame_value,
        :guest_compressibility => compressibility_fluctuation_frame_value,
        :water_compressibility => compressibility_fluctuation_frame_value)))
const ALGORITHM = example_algorithm(SETTINGS)
const VALIDATION_ALGORITHM = example_algorithm(VALIDATION_SETTINGS)

"""
`refine!`'s `leg_devices` from `--leg-devices=<leg>:<device>,...` in `args` (device `cpu`,
`keep` or a 0-based CUDA ordinal; leg `default` for the legs not listed), or `nothing`.
"""
function leg_devices_option(args)
    i = findlast(startswith("--leg-devices="), args)
    isnothing(i) && return nothing
    return Dict(map(split(chopprefix(args[i], "--leg-devices="), ',')) do entry
        parts = split(entry, ':')
        length(parts) == 2 || error("--leg-devices: expected <leg>:<device>, got \"$entry\"")
        leg, device = parts
        device in ("cpu", "keep") && return Symbol(leg) => Symbol(device)
        ordinal = tryparse(Int, device)
        isnothing(ordinal) && error("--leg-devices: device \"$device\" of $leg is not cpu, " *
                                    "keep or a CUDA ordinal")
        Symbol(leg) => ordinal
    end)
end

"""`refine!`'s `max_concurrent_legs` from `--max-concurrent-legs=<n>` in `args`, or `nothing`."""
function max_concurrent_legs_option(args)
    i = findlast(startswith("--max-concurrent-legs="), args)
    return isnothing(i) ? nothing : parse(Int, chopprefix(args[i], "--max-concurrent-legs="))
end

if abspath(PROGRAM_FILE) == @__FILE__
    usage = "usage: julia --project=. $(PROGRAM_FILE) <run_dir> [--quick] " *
            "[--resume [--stop-training]] [--leg-devices=<leg>:<cpu|keep|N>,...] " *
            "[--max-concurrent-legs=<n>]"
    for arg in filter(startswith("--"), ARGS)
        arg in ("--quick", "--resume", "--stop-training") ||
            startswith(arg, "--leg-devices=") || startswith(arg, "--max-concurrent-legs=") ||
            error("unknown option $(arg); ", usage)
    end
    args = filter(!startswith("--"), ARGS)
    length(args) == 1 || error(usage)
    run_dir = only(args)
    stop_training = "--stop-training" in ARGS
    stop_training && !("--resume" in ARGS) &&
        error("--stop-training ends the training of a resumed run: add --resume; ", usage)
    if "--resume" in ARGS && isfile(joinpath(run_dir, "metadata.toml"))
        check_run_dispersion_correction(run_dir, DISPERSION_CORRECTION)
        check_run_barostat(run_dir)
    end
    refine!(build_problem, ALGORITHM; run_dir, seed=RNG_SEED,
            n_epochs=stop_training ? 0 : SETTINGS.n_epochs,
            n_validation_epochs=SETTINGS.n_validation_epochs,
            convergence=SETTINGS.convergence, resume="--resume" in ARGS, show_progress=true,
            validation=(; build_problem=() -> build_problem(; settings=VALIDATION_SETTINGS),
                        algorithm=VALIDATION_ALGORITHM),
            leg_devices=something(leg_devices_option(ARGS), Some(default_leg_devices())),
            max_concurrent_legs=max_concurrent_legs_option(ARGS))
end
