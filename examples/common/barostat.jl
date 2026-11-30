# The barostat of every ensemble with a pressure: the temperature ladders and the
#   solvated λ legs. Molly's Monte Carlo barostat samples the NPT volume distribution
#   exactly. The alternative, `CRescaleBarostat(P0, 4 ps; n_steps=100)`, makes 10 updates per
#   τ_p at dt = 4 fs, each from one instantaneous pressure (σ ≈ 520 bar for the water box),
#   which acts as extra noise in d ln V and inflates the fluctuation compressibility by
#   ≈ 30 % (water, CPU and GPU; ⟨ρ⟩ unaffected; GROMACS asks for at least 25 steps per τ_p,
#   issue #5425). With a Monte Carlo attempt every 25 steps, SPC/E gave
#   κ_T = 0.4525 ± 0.0055 GPa⁻¹ (literature 0.461) at 7 % less throughput than the C-rescale
#   setting, with the shortest volume autocorrelation (1.9 ps) and the best cost per κ_T
#   precision of the settings tried.
using Xisto
using Molly
using TOML

"""
Steps between Monte Carlo volume moves of [`campaign_barostat`](@ref). It divides the TSS
segments (`n_md_steps = 50`), so every segment holds the same attempts whatever its state.
"""
const CAMPAIGN_BAROSTAT_STEPS = 25

"""
    campaign_barostat(pressure, temperature, boundary)

The examples' barostat: Molly's `MonteCarloBarostat` with an attempt every
[`CAMPAIGN_BAROSTAT_STEPS`](@ref) steps. Its acceptance uses `temperature`, so each
thermodynamic state needs its own, at the state's temperature (the TSS active state runs
the integrator of the state it is in). `boundary` sets only the first trial volume step
(1 % of its volume; Molly adapts it towards half acceptance).
"""
campaign_barostat(pressure, temperature, boundary) =
    MonteCarloBarostat(pressure, temperature, boundary; n_steps=CAMPAIGN_BAROSTAT_STEPS)

"""
Refuse to resume the run in `run_dir` if an ensemble with a pressure was not sampled with
[`campaign_barostat`](@ref), as recorded in its `metadata.toml` (`couplings`;
runs written by earlier versions record none and used the C-rescale barostat): resume such a
run with the code it was started with.
"""
function check_run_barostat(run_dir)
    metadata = TOML.parsefile(joinpath(run_dir, "metadata.toml"))
    ensembles = metadata["problem"]["ensembles"]
    for change in get(metadata, "changes", [])
        ensembles = get(get(change, "problem", Dict()), "ensembles", ensembles)
    end
    expected = ["MonteCarloBarostat(n_steps=$(CAMPAIGN_BAROSTAT_STEPS))"]
    for (leg, ensemble) in ensembles
        all(==("none"), ensemble["pressures"]) && continue
        recorded = get(ensemble, "couplings", nothing)
        recorded == expected || error("$(run_dir): its $(leg) ensemble was sampled with ",
            isnothing(recorded) ? "the C-rescale barostat" :
            join(recorded, ", "), ", this code uses $(only(expected)); resume it with ",
            "the code it was started with")
    end
    return nothing
end
