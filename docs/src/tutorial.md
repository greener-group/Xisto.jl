# Getting started

This page builds and runs a complete fit, small enough to finish in a few minutes on a CPU. It
fits two parameters of a three-molecule water box to two made-up targets. The point is the
workflow: every fit in Xisto, including the [examples](examples.md), is built from the same
pieces.

!!! warning "The numbers mean nothing"
    The system has three water molecules, the sampling is a few picoseconds, and the target values
    are invented so that the fit has something to do. The loss falls, which shows that the machinery
    works; nothing here is a physical result, and the settings are far too small for a real fit.
    [Examples](examples.md) shows the settings of the shipped example fits.

## What you need

Julia 1.13.4 or later, and an environment in which `using Xisto`, `using Molly` and
`using Unitful` work. The simplest is the environment of the repository, which has all three.
Clone it and instantiate it once:

```sh
git clone https://github.com/greener-group/Xisto.jl
cd Xisto.jl
julia +1.13.4 --project=. -e 'using Pkg; Pkg.instantiate()'
```

To use Xisto from an environment of your own instead, follow [Installation](index.md#Installation),
which explains how to add Molly, Xisto and Unitful. The code of the whole page is one script. Save
the blocks below in order as `tutorial.jl` and run it from a directory where it can create
`tutorial_run/`, with the environment of the repository:

```sh
julia +1.13.4 --project=/path/to/Xisto.jl --threads=4 tutorial.jl
```

It takes about three and a half minutes (3 min 23 s in the run that wrote this page) on four CPU
threads and needs no GPU: Xisto simulates on the arrays the systems are built on, and these are
built on `Array`. To run a fit on a GPU, build the systems with `array_type=CuArray`, or place the
legs with the `leg_devices` keyword of [`refine!`](@ref); see [CPU, CUDA and concurrent
legs](guide.md#CPU,-CUDA-and-concurrent-legs).

## What a fit is made of

A fit is a [`RefinementProblem`](@ref), which holds

- one or more named ensembles ([`TSSEnsemble`](@ref)): sets of Molly `ThermoState`s that are
  sampled together with Times Square Sampling (TSS);
- targets ([`Xisto.AbstractTarget`](@ref)): observables of those ensembles, each with an experimental
  reference and a tolerance;
- the parameters to train ([`FitParameters`](@ref)).

[`refine!`](@ref) runs the fit with an algorithm, here a [`ReplayTrustRegion`](@ref). Each epoch
samples every ensemble at the current parameters, reweights the stored configurations to estimate the
targets and their gradients at trial parameters, and takes a step. [How a fit works](concepts.md)
explains the method; this page only uses it.

## 1. The system

The system is three TIP3P waters in a cubic box, both taken from Molly's data directory.

```julia
using Molly
using Unitful
using Xisto

# 1. The system: three TIP3P waters from Molly's data directory.
data_dir = joinpath(dirname(pathof(Molly)), "..", "data")
forcefield = MolecularForceField(
    joinpath(data_dir, "force_fields", "tip3p.xml"); units=true, float_type=Float32)

function water_system()
    return System(joinpath(data_dir, "water_3mol_cubic.pdb"), forcefield;
                  float_type=Float32, dist_cutoff=0.8f0u"nm", dist_buffer=0.1f0u"nm",
                  neighbor_finder_type=DistanceNeighborFinder,
                  nonbonded_method=SetupCoulombReactionField(),
                  dispersion_correction=false, strictness=:nowarn)
end
```

`water_system` builds a fresh Molly `System` on every call, because every state needs its own. It
uses reaction-field electrostatics and a distance neighbour finder, which suit a box this small. The
long-range dispersion correction that the force-field file asks for is switched off to keep the
problem small, and `strictness=:nowarn` silences Molly's report of that override.

## 2. The states

One state per temperature, all at 1 bar. Each is a Molly `ThermoState`:
a system, an integrator that samples it, and the state point (temperature and pressure).

```julia
# 2. The states: one per temperature, at 1 bar, with a Monte Carlo barostat.
temperatures = (290, 300, 310)
pressure = 1.0f0u"bar"

function water_state(temperature)
    system = water_system()
    T = Float32(temperature)u"K"
    integrator = Langevin(dt=2.0f0u"fs", temperature=T, friction=1.0f0u"ps^-1",
                          coupling=(MonteCarloBarostat(pressure, T, system.boundary;
                                                       n_steps=10),))
    return ThermoState(system, integrator; temperature=T, pressure, name="T$(temperature)")
end
```

The integrator of each state is a Langevin thermostat at that state's temperature with a Monte
Carlo barostat, which lets the volume, and so the density, fluctuate. The barostat accepts moves at
the temperature it is given, so each state needs its own. Every state of an ensemble must use the
same time step.

## 3. The TSS ensemble

```julia
# 3. The ensemble: Times Square Sampling over the three states.
ensemble = TSSEnsemble(
    [water_state(T) for T in temperatures];
    n_md_steps=10,
    adaptive=TSSStage(duration=1.0f0u"ps"),
    production=TSSStage(duration=2.0f0u"ps", frame_interval=20.0f0u"fs", n_replicas=3),
    equilibrate! = MinimizeAndSimulate(n_steps=200),
    history_forgetting=Molly.TSSHistoryForgetting(alpha=0.2f0, n_epochs=8))
```

A [`TSSEnsemble`](@ref) samples all the states with one set of walkers that move between them, so
that each walker visits the whole ladder and every state gets configurations. Every epoch has two
stages, both given in physical time as a [`TSSStage`](@ref):

- the **adaptive** stage learns the bias that makes the walkers visit the states evenly;
- the **production** stage then holds the bias fixed and stores configurations (the archive) every
  `frame_interval`, from `n_replicas` independent walkers. These are the frames the fit reweights.

`history_forgetting` is a keyword of Molly's TSS that a `TSSEnsemble` requires (it throws an
`ArgumentError` without it): the readiness check of the adaptive stage needs the history it keeps to
estimate the uncertainty of the free energies (see
[Readiness of the adaptive stage](concepts.md#Readiness-of-the-adaptive-stage)).

`n_md_steps=10` is the number of MD steps of each TSS segment, which runs in one state. A cycle is
`n_md_steps × self_adjustment_steps` MD steps and `self_adjustment_steps` defaults to 1, so a cycle
here is 10 steps of 2 fs. `equilibrate!` is called at the start of every epoch on copies of the
template states: here a minimisation followed by 200 steps. The examples use hooks that run much longer
([`MinimizeAndSimulate`](@ref) and [`copy_configuration!`](@ref) are the building blocks).

## 4. The targets

A target is an average of an observable in some states of an ensemble, compared with a reference.

```julia
# 4. The targets: the mean density and the mean potential energy at each temperature.
density = AverageTarget(ensemble, DensityLogger(1); states=:all,
                        reference=fill(0.01, 3) .* u"kg/L", scale=0.0005u"kg/L",
                        family=:density, labels=["density_T$(T)" for T in temperatures])
energy = AverageTarget(ensemble, ReducedPotential(per=3); states=:all,
                       reference=fill(-8.0, 3) .* u"kJ/mol", scale=2.0u"kJ/mol",
                       family=:energy, labels=["energy_T$(T)" for T in temperatures])
targets = [density, energy]
```

An [`AverageTarget`](@ref) takes the ensemble and the observable, the `states` to average in
(`:all`, or indices, names or temperatures), and for each state a `reference` and a `scale`. The
residual of an entry is `(value - reference) / scale`, so the scale is the tolerance: how far the
model may be from the reference for the loss to count it as one unit. References and scales may carry
units; the value is converted to the unit of the reference.

The observable is a function or a Molly logger. `DensityLogger(1)` is Molly's density, and
[`ReducedPotential`](@ref)`(per=3)` is the potential energy, plus pV where the state has a pressure,
per water molecule. The `family` groups targets whose losses are reported together (and can be
weighted: see `family_weights` in [`RefinementProblem`](@ref)); labels must be unique. The box is
much larger than three waters need, so the "liquid" has a density of about 0.01 kg/L, which is why
the reference is that and not 1.

For properties that are not plain averages, such as a dielectric constant or a free energy, see
[`DerivedTarget`](@ref) and [`FreeEnergyTarget`](@ref) in [Defining a fit](guide.md).

## 5. The parameters

```julia
# 5. The parameters to train: the σ and ϵ of the oxygen, each within ±5 % of its value.
parameters = FitParameters(bounds=Dict("atom_tip3p-O_σ" => 0.05, "atom_tip3p-O_ϵ" => 0.05))
```

Parameters are named as Molly names them: `atom_<type>_σ`, `atom_<type>_ϵ` and
`atom_<type>_charge` for an atom type, and `inter_...` for interaction constants.
`sort(collect(keys(FFParameterSet(water_system()))))` lists every name that can be selected, before
a problem is built (see [Parameter names](guide.md#Parameter-names:-FFParameterSet)); after
building one, `keys(problem.container)` lists the same names. A bound that is a number
`r` lets the parameter move within `(1 ± r)` times its value at the start of each epoch; a tuple
`(lower, upper)` gives a fixed interval instead. Charges are trained through a charge model
([`QEqCharges`](@ref)), not bounds. See [`FitParameters`](@ref).

This fit has no priors: regularisation is off by default (`regularization=nothing`), so the loss
that the optimiser minimises is the data loss alone. To add weak quadratic priors (λ = 0.01), centred on
the force field's values, pass `regularization=RegularizationSettings()` to `FitParameters`
([Priors](guide.md#Priors:-RegularizationSettings-and-RegularizationTerm)); they enter the loss that
the optimiser minimises but not the fresh loss reported below.

## 6. The problem and the algorithm

```julia
# 6. The problem and the algorithm.
problem = RefinementProblem(; ensembles=(; liquid=ensemble), targets, parameters,
                            split=SplitValidation(targets; tolerance_scale=1e6))

algorithm = ReplayTrustRegion(
    max_proposals=2, line_search_trials=2,
    min_target_ess=1e-6, min_target_retention=1e-6,
    min_candidate_ess=1e-6, min_candidate_retention=1e-6,
    md_threads=1, replay_threads=1, candidate_parallel=false, jackknife_blocks=4)
```

[`RefinementProblem`](@ref) checks that the targets belong to the ensembles, that the parameter
selection resolves, and warns about any target that no trained parameter can reach. Its ensembles are a named
tuple; the names (here `liquid`) label every file the run writes. The [`SplitValidation`](@ref) checks
that the two halves of the archive agree on each target within `tolerance_scale` times its scale.
`tolerance_scale=1e6` makes the check pass for any difference, which a toy archive needs; keep it at
the default of 1 in a real fit.

[`ReplayTrustRegion`](@ref) has defaults for real fits, and every setting changed here makes the run
small and fast:

- `max_proposals` and `line_search_trials` shorten the replay chain that proposes the step;
- the four `min_*_ess` and `min_*_retention` floors, which stop the replay when the effective
  sample size of a reweighted estimate becomes too small, are switched off;
- `jackknife_blocks=4` gives the error bars a few blocks, not ten, from the short archive;
- one thread for MD and for the replay, and no parallel candidates, suit a system this size.

The readiness check of the adaptive stage keeps its defaults (a tolerance of 0.5 kT). It estimates
the free-energy error of the ladder from the `history_forgetting` that the ensemble was given in
step 3, and this three-state ladder passes it at the first attempt.

## 7. Run

```julia
# 7. The run: one training epoch, no validation epoch yet.
result = refine!(() -> problem, algorithm; run_dir="tutorial_run", n_epochs=1,
                 n_validation_epochs=0, seed=1)
```

`refine!` takes a function that builds the problem (called once, so we return the one we already
have), the algorithm, and a run directory, which must be absent or empty. `n_epochs` is the maximum
number of training epochs and `n_validation_epochs` the number of epochs that follow, which
evaluate the final parameters without training. `seed` fixes the random numbers of each epoch. Here we
ask for one training epoch and no validation, to look at the result before going on.

Xisto logs what it does to the terminal. In this run you will see the adaptive and production
sampling, the replay chain's proposals and, since the settings are toy ones, warnings such as
`Replay calibration drift` (and, in some runs, `Near-orthogonal replay chain`). They are reports and
change nothing. [The run directory](outputs.md) explains the messages and files in detail.

## 8. The result

```julia
# 8. The result.
for record in result.epochs
    println("epoch ", record.epoch, record.validation ? " (validation)" : "",
            ": fresh loss ", record.fresh_loss, " ± ", record.fresh_loss_se)
end
for name in problem.active_names
    println(name, ": ", problem.container[name], " -> ", result.parameters[name])
end
println(read(joinpath("tutorial_run", "fresh_losses.csv"), String))
println(read(joinpath("tutorial_run", "target_values.csv"), String))
```

`refine!` returns a [`Xisto.RefinementResult`](@ref):

- `epochs` holds one [`Xisto.EpochRecord`](@ref) for each epoch this call ran (`epoch`, `validation`,
  `fresh_loss` and its standard error `fresh_loss_se`, the number of `accepted_proposals`, and
  whether the evaluation was accepted);
- `parameters` holds the latest trained parameters, a [`FFParameterSet`](@ref) of every parameter of
  the problem (a dictionary from name to value, so `result.parameters["atom_tip3p-O_σ"]` works);
- `best_epoch`, `best_parameters` and `best_loss` are the checkpoint with the lowest fresh loss;
- `run_dir` is the run directory.

The **fresh loss** of epoch *n* is the loss of the parameters that epoch *n* started from, estimated
from the configurations it just sampled: the parameters of epoch *n* − 1's checkpoint. So the loss
printed for epoch 1 is that of the starting parameters, and the parameters in `result.parameters` are
those the epoch produced, whose loss the next epoch measures. The standard error comes from the
jackknife over `jackknife_blocks` blocks of the archive.

In the run used to write this page the output was

```text
epoch 1: fresh loss 8.15260366653209 ± 1.865387036648576
atom_tip3p-O_σ: 0.31507524847984314 -> 0.3123889132467339
atom_tip3p-O_ϵ: 0.635968029499054 -> 0.6677649062735731
```

Running the script again gives the same numbers on the same machine; other platforms or Julia
versions may differ in the digits.

Then the files. `fresh_losses.csv` has one row for each epoch:

```text
epoch,evaluated_checkpoint_epoch,loss,standard_error,n_blocks,requested_n_blocks,status
1,0,8.15260366653209,1.865387036648576,4,4,estimated
```

`evaluated_checkpoint_epoch` says which parameters were evaluated (0 is the starting ones).
`target_values.csv` has one row for each entry of each target and epoch, with its `value`,
`reference`, `scale`, `standard_error` and `residual` (the value minus the reference, in units of
the scale):

```text
epoch,phase,attempt,ensemble,label,family,state,value,reference,scale,unit,standard_error,residual,monitored
1,checkpoint,0,liquid,density_T290,density,T290,0.0096,0.01,0.0005,kg L^-1,0.000076,-0.71,false
1,checkpoint,0,liquid,energy_T290,energy,T290,-0.41,-8.0,2.0,kJ mol^-1,0.78,3.80,false
```

(Two rows, rounded.) The density is within one scale unit of its reference and the energy about four
scale units above it, which is where the loss comes from. The run directory also holds
`fresh_family_losses.csv`, which splits the loss by family, and `checkpoints/`, which holds the
parameters of every epoch (`epoch-NNN/parameters.csv`) and `latest.toml`, `final.toml` and
`best.toml` pointing at the latest, the final trained and the best epoch. [The run
directory](outputs.md) describes the rest.

## 9. Resume

```julia
# 9. Resume: a second training epoch, then one validation epoch.
result = refine!(() -> problem, algorithm; run_dir="tutorial_run", n_epochs=2,
                 n_validation_epochs=1, seed=1, resume=true)
for record in result.epochs
    println("epoch ", record.epoch, record.validation ? " (validation)" : "",
            ": fresh loss ", record.fresh_loss, " ± ", record.fresh_loss_se)
end
println(read(joinpath("tutorial_run", "fresh_losses.csv"), String))
```

A run is continued by calling `refine!` again with `resume=true` and the same `run_dir`. It
continues after the latest committed checkpoint, which is also how an interrupted run is resumed.
`n_epochs` is the total number of training epochs, not the number to add, so `n_epochs=2` after one
epoch trains one more, and the validation epoch then evaluates the parameters of epoch 2. The
returned `epochs` are the ones of this call (epochs 2 and 3). Leave the validation epochs to the
call that you expect to be the last: once one has been committed, a larger `n_epochs` has no effect.
What a resume checks, what it may change and when training goes on are described in
[Resuming a run](concepts.md#Resuming-a-run).

The output of this last call was

```text
epoch 2: fresh loss 2.6055993626480998 ± 0.49734252186059086
epoch 3 (validation): fresh loss 4.923722970539298 ± 0.804637033755979
```

Read these against the parameters they evaluate. The starting parameters have a fresh loss of 8.2
(epoch 1), the parameters from epoch 1 have 2.6 (measured in epoch 2), and the parameters from epoch
2 have 4.9 (measured in the validation epoch). The first step helped and the second did not. The
steps were chosen on reweighted estimates from an archive of a few picoseconds, and only the next
epoch's fresh simulation shows how good a step really was. This is why Xisto judges every step by
the next fresh loss, and why the validation epochs give the numbers to report.

The result is still the parameters of the last training epoch, epoch 2. `result.best_epoch` and
`checkpoints/best.toml` point at the lower-loss parameters of epoch 1, but only as a diagnostic:
choosing the lowest of several noisy losses would select on noise
([The result](concepts.md#The-result)). A real fit uses longer sampling and more epochs, and stops
when the [`ConvergenceRule`](@ref) finds no further progress.

## Next steps

- [How a fit works](concepts.md) explains the epoch, the trust region and the settings that matter.
- [Defining a fit](guide.md) shows how to build ensembles, targets and parameters for your own
  system, including free energies, charge models and regularisation.
- [The run directory](outputs.md) describes what a run writes and how to monitor it.
- [Examples](examples.md) shows how the two shipped example fits are run and adapted.
