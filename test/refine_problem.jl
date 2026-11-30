# The tiny problem and run-directory helpers of `refine_checks.jl` (also used by other
#   test files).
using Molly
using Unitful
using TOML
using Xisto
using Xisto: checkpoint_dirname, checkpoints_dir, toml_string

#=
A tiny problem: three TIP3P waters (Molly's bundled data) at three
temperatures, the O σ and ϵ trained against a reduced-potential target. Readiness accepts
any bias and the ESS floors are negligible, so every epoch evaluates; the
distance neighbour finder and one MD and replay thread make the runs bitwise reproducible.
The systems have no dispersion correction, which the force field asks for, unless
`dispersion_correction=true`; `strictness=:nowarn` silences only Molly's report of that
override (the build reports nothing else).
=#

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FT = Float32
const WATER_FF = MolecularForceField(
    joinpath(DATA_DIR, "force_fields", "tip3p_standard.xml"); units=true, float_type=FT)
const TEMPERATURES = (290, 300, 310)

water_state(T; dispersion_correction=false) = ThermoState(
    System(joinpath(DATA_DIR, "water_3mol_cubic.pdb"), WATER_FF; float_type=FT,
           dist_cutoff=FT(0.8)u"nm", dist_buffer=FT(0.1)u"nm",
           neighbor_finder_type=DistanceNeighborFinder,
           nonbonded_method=SetupCoulombReactionField(),
           (dispersion_correction ? (;) : (; dispersion_correction, strictness=:nowarn))...),
    Langevin(dt=FT(2)u"fs", temperature=FT(T)u"K", friction=FT(1)u"ps^-1");
    pressure=FT(1)u"bar", name="T$(T)")

# Cycles of 10 steps of 2 fs; frames every cycle in the frozen stages.
water_ensemble(; production_time=FT(2)u"ps", dispersion_correction=false,
               production_extensions=1, production_replicas=3) = TSSEnsemble(
    [water_state(T; dispersion_correction) for T in TEMPERATURES]; n_md_steps=10,
    adaptive=TSSStage(duration=FT(1)u"ps"),
    production=TSSStage(duration=production_time, frame_interval=FT(20)u"fs", n_replicas=production_replicas,
                        max_extensions=production_extensions, extension=FT(0.4)u"ps"),
    equilibrate! = MinimizeAndSimulate(n_steps=200),
    gamma=fill(inv(3), 3), adaptive_gamma=nothing,
    history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8))

const SELECTION = Dict("atom_tip3p-O_σ" => 0.05, "atom_tip3p-O_ϵ" => 0.05)

function tiny_problem(; loss=MSELoss(), bounds=SELECTION, scale=5.0u"kJ/mol",
                      production_time=FT(2)u"ps", dispersion_correction=false,
                      production_extensions=1, charges=FixedCharges(), production_replicas=3)
    liquid = water_ensemble(; production_time, dispersion_correction, production_extensions,
                            production_replicas)
    energy = AverageTarget(liquid, ReducedPotential(per=3); states=:all,
                           reference=fill(-30.0, 3) .* u"kJ/mol", scale,
                           family=:energy, labels=["energy_T$(T)" for T in TEMPERATURES])
    targets = [energy]
    return RefinementProblem(; ensembles=(; liquid), targets,
                             parameters=FitParameters(; bounds, charges), loss,
                             split=SplitValidation(targets; tolerance_scale=1e6))
end

const ALGORITHM = ReplayTrustRegion(
    max_proposals=2, line_search_trials=2, readiness_tolerance_kT=Inf,
    min_target_ess=1e-6, min_target_retention=1e-6,
    min_candidate_ess=1e-6, min_candidate_retention=1e-6, md_threads=1, replay_threads=1,
    candidate_parallel=false, jackknife_blocks=4)
# The waters' charges trained through a QEq model (its state is part of the checkpoints).
const TINY_QEQ = QEqCharges(select=["atom_tip3p-O_charge", "atom_tip3p-H_charge"], radius=0.25)
# The same with the expected-loss jump rule, κ learnt.
const EXPECTED_LOSS_ALGORITHM = ReplayTrustRegion(; merge(
    NamedTuple(name => getfield(ALGORITHM, name) for name in fieldnames(ReplayTrustRegion)),
    (; jump=JumpStep(rule=:expected_loss, learn_kappa=true)))...)

# A run cut right after the commit of epoch `epoch` (its later checkpoints removed, as an
#   interrupted run's), in a copy of `source`.
function interrupted_copy(source, dir, epoch)
    cp(source, dir)
    for name in readdir(checkpoints_dir(dir))
        m = match(r"^epoch-(\d+)$", name)
        !isnothing(m) && parse(Int, m[1]) > epoch &&
            rm(joinpath(checkpoints_dir(dir), name); recursive=true)
    end
    write(joinpath(checkpoints_dir(dir), "latest.toml"), toml_string(Dict(
        "epoch" => epoch, "path" => checkpoint_dirname(epoch))))
    best = joinpath(checkpoints_dir(dir), "best.toml")
    isfile(best) && TOML.parsefile(best)["epoch"] > epoch && rm(best)
    return dir
end

# History rows without wall-clock, process or memory columns.
function history_rows(dir)
    rows = Dict{String,Vector{Vector{String}}}()
    for file in sort(filter(f -> endswith(f, ".csv") &&
                                 f ∉ ("history_schema.csv", "memory.csv"), readdir(dir)))
        lines = split.(readlines(joinpath(dir, file)), ',')
        keep = findall(!in(("elapsed_seconds",)), first(lines))
        rows[file] = [line[keep] for line in lines]
    end
    return rows
end

# The max |Δ log weight| in kT of each checkpoint row of the run's validity diagnostics:
#   each evaluation's replay reference against the window mixtures its frames were sampled
#   from.
function replay_reference_differences(run_dir)
    lines = split.(readlines(joinpath(run_dir, "validity_diagnostics.csv")), ',')
    phase, difference = (findfirst(==(name), first(lines))
                         for name in ("phase", "reference_max_log_weight_difference_kbt"))
    return [parse(Float64, line[difference])
            for line in lines[2:end] if line[phase] == "production_checkpoint"]
end

checkpoint_files(run_dir) = Dict(
    "$(name)/$(file)" => read(joinpath(checkpoints_dir(run_dir), name, file), String)
    for name in filter(startswith("epoch-"), readdir(checkpoints_dir(run_dir)))
    for file in readdir(joinpath(checkpoints_dir(run_dir), name)))

without_versions(text) = join(filter(line -> !occursin("_version", line), split(text, '\n')),
                              '\n')
