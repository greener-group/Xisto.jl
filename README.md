# Xisto

[![Build status](https://github.com/greener-group/Xisto.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/greener-group/Xisto.jl/actions/workflows/CI.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/greener-group/Xisto.jl/blob/main/LICENSE.md)
[![Documentation dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://greener-group.github.io/Xisto.jl/dev)

Xisto (eXtended-ensemble Iterative Sampling and Trust-region Optimisation) fits force-field
parameters to experimental data from extended-ensemble simulations run with
[Molly.jl](https://github.com/JuliaMolSim/Molly.jl). One Times Square Sampling (TSS) simulation
per leg, over a temperature, pressure or alchemical ladder, samples every thermodynamic state of
interest; reweighting the stored
configurations gives the observables, free energies and their parameter gradients at every
state, and at trial parameters. Each update is a trust-region step whose Kullback–Leibler
divergence is bounded within every state and which is validated on held-out frames; a linear
model of the targets then extrapolates beyond that bound, and the next simulation decides
whether the extrapolation is kept.

The name is Galician for schist, the rock that garnet grows in: Xisto was written to refine
force fields such as [Garnet](https://doi.org/10.1039/d6sc02874h).

**Documentation:** <https://greener-group.github.io/Xisto.jl/dev/>, with a
[tutorial](https://greener-group.github.io/Xisto.jl/dev/tutorial/) that runs a small fit in a few
minutes on a CPU.

## Installation

Xisto needs Julia 1.13.4 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/greener-group/Xisto.jl")
```

or, from a clone of this repository,

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

CUDA is optional: load CUDA.jl, and the simulations run on the GPU when `CUDA.functional()`
is true (`CUDA_VISIBLE_DEVICES` selects the device).

## Usage

A fit is a `RefinementProblem` (named `TSSEnsemble`s of Molly `ThermoState`s, targets on their
observables or free energies, and the `FitParameters` to train) run by `refine!` with an
algorithm such as `ReplayTrustRegion`. Every epoch writes its history, checkpoints and
diagnostics to the run directory, from which an interrupted fit can be resumed.

## Examples

The examples reproduce the fits of the paper. Each is a script that builds the problem and calls
`refine!`; its settings are at the top of the script, and `--quick` runs one short epoch that
only checks that everything works.

- `examples/water_temperature/`: rigid three-site water fitted to the six liquid properties
  used to develop TIP3P-FB (density, enthalpy of vaporisation, thermal expansion coefficient,
  isothermal compressibility, isobaric heat capacity and dielectric constant, from 249 to 450 K
  and up to 9 kbar), starting from TIP3P or from Garnet water:

  ```sh
  julia --project=. --threads=32 examples/water_temperature/water_temperature.jl runs/tip3p \
      --forcefield=tip3p --pme --geometry --tip3pfb-protocol
  julia --project=. --threads=32 examples/water_temperature/water_temperature.jl runs/garnet \
      --forcefield=garnet --pme --geometry --tip3pfb-protocol --fit-dexp
  ```

  With `--evaluate`, the same script scores a water model (`--forcefield=tip3pfb`, `opc3`,
  `spce` or `tip4pfb`) on the same protocol without fitting it.

- `examples/cyclodextrin_binding/`: the Garnet parameters of β-cyclodextrin, cyclopentanol and
  water fitted jointly to the binding free energy of the complex, the hydration and
  self-solvation free energies of cyclopentanol, the properties of its liquid, the partial molar
  volume of the host and the properties of water:

  ```sh
  julia --project=. --threads=32 examples/cyclodextrin_binding/cyclodextrin_binding.jl runs/hostguest
  ```

`--resume` continues an interrupted run in its directory. The force fields and structures are in
`ffields/` and `structures/`, and the experimental reference tables in `artifacts/`;
`XISTO_INPUT_DIR` points the examples at another copy of `ffields/` and `structures/`.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The tests use the GPU when CUDA.jl is available and functional; `XISTO_TEST_CUDA=0` runs them on
the CPU. The `slow` group runs only with `XISTO_SLOW_TESTS=1`.

## Citation

If you use Xisto, please cite the paper describing it (in preparation; see `CITATION.cff`).

## Licence

MIT; see `LICENSE.md`.
