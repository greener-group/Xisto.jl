# The long-range dispersion correction of the liquid boxes: Molly's
#   `LJDispersionCorrection` for Lennard-Jones force fields and `DExpDispersionCorrection` for
#   the double exponential (Garnet), from Molly's setup, and the resume check that keeps a
#   run with or without it. The examples have it unless `--no-dispersion-correction`.
using Xisto
using Molly
using TOML

"""
    dispersion_correction_force_field(ff, dispersion_correction)

The force field `ff`, or a copy of it whose dispersion-correction setting is
`dispersion_correction`, so that Molly's setup (`System(<pdb>, ff; ...)`) gives a box with
(`true`) or without the long-range dispersion correction of its sterics as its default, with
every other setup check at the caller's strictness. Molly takes the default from the force
field file: a double exponential force field has no correction unless its file asks for one
(as in OpenMM; Garnet's files do not), and asking the setup for it with its
`dispersion_correction` keyword instead is reported as a conflict with the file (an error
with `MOLLY_STRICTNESS=error`).
"""
function dispersion_correction_force_field(ff::MolecularForceField, dispersion_correction)
    ff.dispersion_correction == dispersion_correction && return ff
    return typeof(ff)((name == :dispersion_correction ? dispersion_correction : getfield(ff, name)
                       for name in fieldnames(typeof(ff)))...)
end

"""Whether the system `sys` has a long-range dispersion correction."""
has_dispersion_correction(sys) = any(
    inter -> inter isa Union{LJDispersionCorrection, DExpDispersionCorrection},
    sys.general_inters)

# The type names `metadata.toml` records for the corrections, plain and λ-scaled.
const DISPERSION_CORRECTION_NAMES = ("LJDispersionCorrection", "LJDispersionCorrectionλ",
                                     "DExpDispersionCorrection", "DExpDispersionCorrectionλ")

"""
Whether each ensemble with a pressure (the boxes; a vacuum leg has no correction) of the run
in `run_dir` has the long-range dispersion correction, by ensemble name, as recorded in its
`metadata.toml` (`general_interactions` of the latest recorded problem; runs written by
earlier versions record none and had none).
"""
function recorded_dispersion_corrections(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    ensembles = metadata["problem"]["ensembles"]
    for change in get(metadata, "changes", [])
        ensembles = get(get(change, "problem", Dict()), "ensembles", ensembles)
    end
    return Dict(leg => any(in(DISPERSION_CORRECTION_NAMES),
                           get(ensemble, "general_interactions", []))
                for (leg, ensemble) in ensembles if !all(==("none"), ensemble["pressures"]))
end

"""
Refuse to resume the run in `run_dir` unless every ensemble with a pressure has the
long-range dispersion correction exactly when `dispersion_correction`
([`recorded_dispersion_corrections`](@ref)).
"""
function check_run_dispersion_correction(run_dir, dispersion_correction)
    for (leg, recorded) in recorded_dispersion_corrections(run_dir)
        recorded == dispersion_correction || error("$(run_dir): its $(leg) ensemble was ",
            "sampled ", recorded ? "with" : "without", " the long-range dispersion ",
            "correction; resume it ", recorded ? "without" : "with",
            " --no-dispersion-correction")
    end
    return nothing
end

"""
Warn when the run that wrote the warm-start checkpoint `start` (a checkpoint directory
`<run>/checkpoints/epoch-NNN` or its `parameters.csv`) recorded another dispersion-correction
setting than `dispersion_correction` for any of its boxes: the new run then starts from
parameters fitted with (or without) the correction, which may be intended (switching it on)
but changes every box's energy. Nothing is said when the start has no run metadata.
"""
function warn_start_dispersion_correction(start, dispersion_correction)
    checkpoint = isdir(start) ? start : dirname(abspath(start))
    run_dir = dirname(dirname(abspath(checkpoint)))
    isfile(joinpath(run_dir, "metadata.toml")) || return nothing
    other = sort!([leg for (leg, recorded) in recorded_dispersion_corrections(run_dir)
                   if recorded != dispersion_correction])
    isempty(other) || @warn "The warm start's run was sampled $(dispersion_correction ?
        "without" : "with") the long-range dispersion correction in its " *
        "$(join(other, ", ")) ensemble(s); this run has it $(dispersion_correction ? "on" :
        "off")" start run_dir
    return nothing
end
