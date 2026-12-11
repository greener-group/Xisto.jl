# Examples

The `examples/` directory of the repository holds two complete fits, each a script that
builds a [`RefinementProblem`](@ref) and calls [`refine!`](@ref):

| Script | Fits |
|---|---|
| `examples/water_temperature/water_temperature.jl` | A water model against experimental water properties over a temperature ladder |
| `examples/cyclodextrin_binding/cyclodextrin_binding.jl` | β-cyclodextrin, cyclopentanol and water jointly against a binding free energy and liquid properties |

Both are scripts, not library code: they read their options from the command line when they are
loaded, so run them directly. This page says what each one fits, how to run it, and which parts to
change to fit something else. [Getting started](tutorial.md) is the place to learn the API on a
small fit first, and [Defining a fit](guide.md) explains the pieces the scripts are made of.

!!! warning "Cost"
    These are production fits, not demonstrations. A full run samples tens of nanoseconds of every
    leg in every epoch, for up to 45 epochs, on ladders of tens of states: it takes days on a GPU and
    is not practical on a CPU. Run `--quick` first (below) to check that a set-up works.

## Running the examples

Run every command from the repository root with the repository environment, and instantiate it once:

```sh
julia +1.13.4 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.13.4 --project=. --threads=32 examples/<example>/<script>.jl <run_dir> [options]
```

Julia 1.13.4 or later is required. `<run_dir>` is the one positional argument: the
[run directory](outputs.md), which must be absent or empty for a new run. Every option starts with
`--`; options that take a value are written `--name=value`.

### Inputs

| Where | What |
|---|---|
| `ffields/` | Force-field files (OpenMM XML) and residue templates |
| `structures/` | Starting boxes and single-molecule vacuum structures (PDB) |
| `artifacts/` | Experimental reference tables (CSV) read by the targets |

`ffields/` and `structures/` are read from `XISTO_INPUT_DIR`, which defaults to the repository root;
set it to another directory holding the same two subdirectories to use different force fields or
boxes:

```sh
XISTO_INPUT_DIR=/path/to/inputs julia +1.13.4 --project=. examples/water_temperature/water_temperature.jl <run_dir>
```

`artifacts/` is always read from the repository. In every box the molecule that a self-solvation
leg decouples comes first, and water is residue `HOH`, which is how Molly recognises rigid water.

### GPU and threads

CUDA is optional and is not a dependency of Xisto. The examples use a GPU when CUDA.jl is available
in the environment stack (with `--project=.` the default environment is stacked underneath, so
installing CUDA.jl there is enough) and `CUDA.functional()` is true; otherwise they run on CPU
arrays. Select the device with `CUDA_VISIBLE_DEVICES`.

- **With a GPU**, the legs of each epoch are sampled at the same time, with one MD thread each.
  The water example puts every leg on the GPU. The cyclodextrin example puts its two vacuum legs
  (a few atoms) on the CPU, where they are faster, and the other legs on the GPU.
- **Without a GPU**, the legs are sampled one after the other with every Julia thread.

Start Julia with enough threads (for example `--threads=32`): the replay workers that
evaluate the archives are Julia threads. The cyclodextrin example asks for up to 64 replay workers
and uses as many as Julia has threads.

### Options common to both examples

| Option | Effect |
|---|---|
| `--quick` | One short epoch with short stages, loose validity thresholds and a validation epoch. It checks that every leg, target and the replay run end to end; its numbers are not results |
| `--resume` | Continue the run in `<run_dir>` after its latest committed checkpoint |
| `--stop-training` | With `--resume` only: train no further epoch and run the validation epochs on the latest trained parameters |

A resumed run must be given the options it was started with. The water example refuses a resume
whose `--stage`, `--pme`, `--geometry`, `--density-only`, `--tip3pfb-protocol`, `--fit-dexp`,
`--kl-target` or dispersion-correction setting differs from the run's `metadata.toml`; both
examples refuse a run sampled with another barostat or dispersion correction than the script
builds.

Training also stops by itself once it has converged, according to the example's
[`ConvergenceRule`](@ref), or after the example's maximum number of training epochs. The
validation epochs that follow evaluate the latest trained parameters at the example's full
precision, and their numbers are the run's results.

## Water over a temperature ladder

The default fit trains a Garnet water; the same script fits TIP3P and evaluates other published
models on the same protocol. Garnet is a force field for proteins and small molecules trained from
scratch, with a double-exponential van der Waals potential in place of Lennard-Jones (A.
Blanco-González, T. K. Schulze, E. Rovers and J. G. Greener, "Training a Force Field for Proteins
and Small Molecules from Scratch", *Chem. Sci.*, 2026,
[doi:10.1039/d6sc02874h](https://doi.org/10.1039/d6sc02874h)). Its water has three sites, with
the van der Waals interaction on the hydrogens as well as on the oxygen.

### What it fits

One TSS simulation of the liquid samples a temperature ladder of 28 states from 14 to 41 °C at
1 bar, in a box of 887 waters. Two more TSS simulations decouple one water from the liquid and
from vacuum along a λ ladder of 12 states; their difference is the self-solvation free energy.
The ensembles are named `water`, `solvated` and `vacuum`, and `high_pressure` (one NPT state at
25 °C and 1000 bar) whenever the secant compressibility is fitted or monitored. The TIP3P-FB
protocol (below) has no `solvated` or `vacuum` leg: besides `water` it has one single-state NPT
leg per pressure of its table, `high_pressure` (1 kbar) and `high_pressure_<n>kbar` for 2 to
9 kbar.

The targets are grouped in families, each an experimental property with a tolerance:

- the density, as its level and slope over the ladder (`density_trend`) or per temperature
  (`density`);
- the static dielectric constant, from the fluctuations of the box dipole;
- the isothermal compressibility, from the fluctuations of the volume;
- the radial distribution functions O–O, O–H and H–H at 25 °C;
- the self-solvation free energy at 25 °C.

The reference tables are `artifacts/water_dens.csv`, `dielectric.csv`, `water_table.csv`,
`water_saturation.csv`, `water_isotherm_25C.csv` and `processed_{OO,HO,HH}_soper.csv`. The
tolerances follow the Vega–Abascal quality score (0.5 % of the density, 5 % of the dielectric
constant, 5 % of g(r)), loosened where the script's comments explain why. The default fit trains the
radial distribution function, the density trend, the compressibility, the dielectric constant and
the self-solvation free energy; the per-temperature density and the dielectric trend are only
monitored (see `monitored` in [`RefinementProblem`](@ref)).

The trained parameters of the Garnet water are the atom σ and ϵ of the oxygen and the hydrogen
(double-exponential van der Waals), each within 25 % of its value at the start of every epoch,
and the charges through a [`QEqCharges`](@ref) model. The options below add the rigid geometry
and the double exponential's α and β. (TIP3P's σ and ϵ, when it is fitted, are Lennard-Jones.)

### Commands

The command is `julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <run_dir> [options]`
with these options:

| Option | Effect |
|---|---|
| `--forcefield=<name>` | The water model: `garnet` (default), `tip3p`, or, with `--evaluate` only, `tip3pfb`, `opc3`, `spce` or `tip4pfb` |
| `--evaluate` | Train nothing: one validation epoch of the model's own parameters, to score a model on the same protocol as the fits |
| `--pme` | PME electrostatics in every box instead of the reaction field |
| `--geometry` | Also train the rigid O–H length and H–O–H angle (Garnet or TIP3P; not with `--evaluate` or `--stage=1`); the radial distribution functions then use a kernel-smoothed form that has a coordinate derivative |
| `--fit-dexp` | Also train the double exponential's α and β (Garnet only; not with `--evaluate` or `--stage=1`) |
| `--tip3pfb-protocol` | Fit TIP3P or the Garnet water as TIP3P-FB was fitted (see below); needs `--pme` and `--geometry` |
| `--no-dispersion-correction` | Run without the long-range dispersion correction (TIP3P runs only with it); `--dispersion-correction` is the default |
| `--kl-target=<x>` | The trust-region KL step target, in (0, 1], instead of the example's |
| `--seed=<n>` | The run's seed (a non-negative integer) |
| `--stage=1`, `--stage=2 --start=<checkpoint>` | The two-stage Garnet fit (below) |
| `--density-only` | A diagnostic: fit only the density's level and slope (Garnet or TIP3P; not with `--evaluate` or `--stage=1`) |

Without `--stage` the script runs one stage with the settings of stage 2. `--forcefield=tip3p`
without `--tip3pfb-protocol` fits TIP3P's density level and slope, secant compressibility,
dielectric constant and self-solvation free energy. A model that is not Garnet or TIP3P
(`tip3pfb`, `opc3`, `spce`, `tip4pfb`) is only evaluated, so it needs `--evaluate`.

**The TIP3P-FB protocol fits** start from two points and fit water to the targets of TIP3P-FB, with
`--tip3pfb-protocol`. The protocol uses TIP3P-FB's own table of IAPWS-95 properties (density, heat
of vaporisation, thermal expansion, compressibility, heat capacity and dielectric constant, with its
scaling factors as tolerances) on a ladder of 48 states from 245 to 450 K, one NPT leg at each
pressure from 1 to 9 kbar, and a Gaussian prior on the parameters. It trains σ, ϵ, the charges and
the rigid geometry. It does not use TIP3P-FB's ab initio cluster data. Training stops at 45 epochs
at the latest, followed by two validation epochs.

```sh
# From TIP3P
julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <run_dir> \
    --forcefield=tip3p --pme --geometry --tip3pfb-protocol

# From the Garnet water, also training the double exponential's α and β
julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <run_dir> \
    --forcefield=garnet --pme --geometry --tip3pfb-protocol --fit-dexp
```

**Evaluating another model** on the same protocol scores it without training it, with the validation
settings:

```sh
julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <run_dir> \
    --forcefield=opc3 --pme --evaluate --tip3pfb-protocol
```

Replace `opc3` by `tip3pfb`, `spce` or `tip4pfb`. `--evaluate --tip3pfb-protocol` needs `--pme`;
`tip4pfb` (four sites, with a charge on a massless virtual site) is evaluated on this protocol only.
Without `--tip3pfb-protocol`, `--evaluate` scores the model on the 14 to 41 °C ladder.

**The two-stage Garnet fit** runs the stages in separate run directories. Stage 1 fits the radial
distribution function, the density and the compressibility and only monitors the dielectric constant
and the self-solvation free energy; stage 2 starts from stage 1's parameters and fits all five
(the radial distribution functions, the density trend, the compressibility, the dielectric
constant and the self-solvation free energy):

```sh
julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <stage1_dir> --stage=1
julia +1.13.4 --project=. --threads=32 examples/water_temperature/water_temperature.jl <stage2_dir> --stage=2 \
    --start=<stage1_dir>/checkpoints/epoch-NNN
```

`--start` is a checkpoint directory of stage 1 (or its `parameters.csv`). It is read once, when the
run starts, and recorded in the run's `metadata.toml`. `--stage=2` needs `--start` unless it
resumes, and `--resume` takes the same `--stage` as the run.

**A quick check** of any of these takes the same options with `--quick` added.

## β-cyclodextrin and cyclopentanol

### What it fits

The Garnet parameters of β-cyclodextrin, cyclopentanol and water are refined jointly against the
binding free energy of cyclopentanol to β-cyclodextrin, together with the other properties that
constrain the same atom types, all at 298.15 K and 1 bar, with PME and the double-exponential
dispersion correction.

Six TSS simulations, each a λ ladder that decouples one molecule, make up the problem:

| Ensemble | Decouples |
|---|---|
| `complex` | cyclopentanol from β-cyclodextrin in water |
| `solvent` | cyclopentanol from water |
| `vacuum` | cyclopentanol alone |
| `guest_liquid` | cyclopentanol from its own liquid |
| `water_liquid` | water from water |
| `water_vacuum` | water alone |

The targets are the binding free energy (a [`FreeEnergyTarget`](@ref) on a thermodynamic cycle
of the solvent and complex legs, with the restraint's volume correction), the hydration free energy
and the self-solvation free energies of cyclopentanol and of water, the partial molar volume of
β-cyclodextrin in water, the density, dielectric constant and isothermal compressibility of liquid
cyclopentanol and of water, and the three radial distribution functions of water. The host's shape
and the guest's orientation in the bound state are monitored, not fitted. The references are in
`artifacts/cyclodextrin_binding.csv`, `cyclodextrin_volume.csv`, `hydration_free_energies.csv`,
`cyclopentanol_*.csv` and the water tables of the other example.

The trained parameters are the σ and ϵ of every atom type, the torsion amplitudes (except the
host restraint's) and every charge through [`QEqCharges`](@ref), each within 25 % of its value at
the start of every epoch.

Two restraints keep the problem well defined: a flat-bottom restraint on the distance between the
centres of mass of host and guest, the same in every state, so that the decoupled guest stays at the
host, and a restraint on the host's glycosidic dihedrals, so that the macrocycle keeps one shape. The
fitted binding free energy is therefore that to the restrained host. The script's header comments
give the reasons and what the cycle leaves out.

### Command

```sh
julia +1.13.4 --project=. --threads=32 examples/cyclodextrin_binding/cyclodextrin_binding.jl <run_dir>
```

It trains for up to 45 epochs and then runs two validation epochs. Besides the options common to both
examples, it accepts two that control where the legs run:

| Option | Effect |
|---|---|
| `--leg-devices=<leg>:<device>,...` | Sample the legs of each epoch concurrently, each on its device: `cpu`, `keep` (where the problem was built) or a CUDA device ordinal of the visible devices; the leg `default` stands for the legs not listed, for example `--leg-devices=complex:0,guest_liquid:1,vacuum:cpu,default:1` |
| `--max-concurrent-legs=<n>` | At most this many legs sample at once; `1` runs one leg at a time |

Without `--leg-devices` the legs run concurrently on a GPU, with the two vacuum legs on the CPU, if
there is a working GPU, and one after the other on the CPU otherwise. The legs are named as in the
table above. This example has no `--seed` option: its seed is fixed in the script.

## Adapting an example

Both scripts have the same shape, and the parts to change for your own problem are the same.

1. **Systems.** Add the force field and structures under `ffields/` and `structures/` (or another
   `XISTO_INPUT_DIR`), and name them in the script's table of inputs (`WATER_MODELS`, or the
   `*_PDB` constants of the cyclodextrin script). For a self-solvation leg the solute is the first
   molecule of the box, and `SOLUTE_ATOMS` (or `GUEST_ATOMS`) lists its atoms.
2. **Ensembles.** A temperature ladder is `water_thermo_states` with `water_ensemble`; a λ ladder is
   `self_solvation_states` with `self_solvation_ensemble`. Change the temperatures, the λ schedule
   and the stage lengths, which the script keeps in plain `NamedTuple` constants (`FULL_RUN`,
   `VALIDATION_RUN`, `QUICK_RUN`). The `--quick` settings are the place to start: shorten
   everything until a run takes minutes.
3. **Targets.** The function that builds them (`water_targets`, `binding_targets`) holds one
   [`AverageTarget`](@ref), [`DerivedTarget`](@ref) or [`FreeEnergyTarget`](@ref) per family, with the
   reference, the tolerance (`scale`) and the family. Replace the references by yours (add a table to
   `artifacts/` and a loader), and the tolerances by what you can resolve.
4. **Parameters.** `FitParameters` is defined next to the targets (`WATER_PARAMETERS`,
   `BINDING_PARAMETERS`, `model_parameters`): the bounds by parameter name or pattern, and the charge
   model. Parameter names follow Molly's, for example `atom_<type>_σ`.
5. **Algorithm.** `example_algorithm` builds the [`ReplayTrustRegion`](@ref) from the settings.
   `kl_target` sets how far each proposal may move; the ESS floors and the readiness tolerance
   decide when an estimate is trusted.

### Shared recipes

The recipes in `examples/common/` are plain scripts that the examples `include`. They are example
code, built on Xisto's public API and a few internal functions, and they are meant to be copied
and changed. Include them in this order, because later ones use earlier ones:
`reference_data.jl`, `properties.jl`, `barostat.jl`, `dispersion_correction.jl`,
`lambda_ladder.jl`, `self_solvation.jl`.

| File | Provides |
|---|---|
| `reference_data.jl` | Loaders of the CSV tables in `artifacts/`, one row per requested temperature |
| `properties.jl` | Property recipes as observables and targets: the dipole statistics and the dielectric constant, the volume statistics and the isothermal compressibility, the secant compressibility, temperature trends (level and slope), temperature derivatives (thermal expansion, heat capacity) and the enthalpy of vaporisation |
| `barostat.jl` | `example_barostat`, the Monte Carlo barostat the examples use (an attempt every 25 steps), and the check that refuses to resume a run sampled with another |
| `dispersion_correction.jl` | `dispersion_correction_force_field`, which sets the long-range dispersion correction of a force field's boxes, and the checks that keep a run with or without it |
| `lambda_ladder.jl` | The λ builder: base systems, soft-core alchemical states and integrators of a leg that decouples one molecule |
| `self_solvation.jl` | `self_solvation_states`, `self_solvation_ensemble`, `self_solvation_target` and `self_solvation_reference`: the two legs of a self-solvation free energy, from the liquid and from vacuum, and its experimental value |

A new observable follows the pattern of `DipoleStatistics` and `VolumeStatistics` in
`properties.jl`: a callable `<: Function` with methods of `Xisto.observable_gradient`,
`Xisto.depends_on_parameters` and related hooks where the default is not right. The hooks are
listed in the [API reference](api.md#Extending-Xisto), and
[Custom observables](guide.md#Custom-observables) explains when each is needed.
