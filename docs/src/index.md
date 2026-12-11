# Xisto.jl

Xisto (eXtended-ensemble Iterative Sampling and Trust-region Optimisation) fits the parameters
of molecular mechanics force fields to experimental data. It is built on
[Molly.jl](https://github.com/JuliaMolSim/Molly.jl) and is designed for targets that are
expensive to compute one state at a time: properties over ranges of temperature and pressure,
and free energies such as solvation and binding free energies.

Each round of a fit, an *epoch*, runs one extended-ensemble simulation per *leg* (Times Square
Sampling over a temperature, pressure or alchemical ladder) and stores its configurations.
Reweighting those configurations gives every target and its gradient with respect to the
parameters, at every state and at trial parameters, without new simulations. Xisto then takes
trust-region steps whose Kullback–Leibler divergence from the sampled ensemble is bounded in
every state, checks each step on configurations held out from it, and extrapolates beyond that
bound with a linear model of the targets. The next epoch simulates at the new parameters, so
every prediction is tested by a fresh simulation.

## Features

- Targets of any kind that an ensemble average or a free-energy difference can express:
  densities, enthalpies, heat capacities, compressibilities, dielectric constants, radial
  distribution functions, hydration, self-solvation and binding free energies, and properties
  derived from several averages.
- Several legs fitted jointly, each with its own system and thermodynamic states, so that
  several molecules and conditions constrain the same parameters.
- Gradients by automatic differentiation (Enzyme) through Molly's interactions, for any
  parameter Molly exposes: Lennard-Jones or double-exponential van der Waals parameters,
  torsions, charges through a charge model such as charge equilibration, and the geometry of
  rigid molecules.
- Statistical safeguards at every step: readiness and validity checks of each simulation,
  effective-sample-size limits on reweighting, held-out validation of every step, standard
  errors on every target, and validation epochs at the end.
- Runs on CPUs or NVIDIA GPUs (through CUDA.jl), several legs concurrently on several devices,
  with checkpoints so that an interrupted fit resumes where it stopped.

## Installation

Xisto requires Julia 1.13.4 or later.

Xisto is not yet in the General registry, so add it by its URL. A fit script also uses Molly and
Unitful directly, so add them to the same environment:

```julia
using Pkg
Pkg.add(url="https://github.com/greener-group/Xisto.jl")
Pkg.add(["Molly", "Unitful"])
```

To run the examples and the tests, clone the repository and instantiate its environment instead:

```sh
git clone https://github.com/greener-group/Xisto.jl
cd Xisto.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Xisto simulates on the arrays your systems use. To run on an NVIDIA GPU, install CUDA.jl and
build the systems with `array_type=CuArray`, or place legs on devices with the `leg_devices`
keyword of [`refine!`](@ref); the example scripts do this automatically when
`CUDA.functional()` is true. `CUDA_VISIBLE_DEVICES` selects the device.

## Where to start

If you are new to Xisto, read the first three pages in order; the others are for reference.

- [Getting started](tutorial.md) runs a complete, small fit in a few minutes on a CPU.
- [How a fit works](concepts.md) explains the method and the settings that control each part.
- [Defining a fit](guide.md) shows how to build ensembles, targets, parameters and the algorithm
  for your own problem, and how to add new kinds of targets.
- [The run directory](outputs.md) describes what a fit writes and how to monitor, read and
  resume it.
- [Examples](examples.md) describes the two fits shipped with the package: water fitted to
  experimental properties over a temperature ladder (including the protocol of TIP3P-FB), and
  the joint fit of β-cyclodextrin, cyclopentanol and water to a binding free energy.
- The [API reference](api.md) documents every public name.

## Citing

If you use Xisto, please cite the paper describing it (in preparation) and Molly.jl. The
repository's `CITATION.cff` has the current reference.
