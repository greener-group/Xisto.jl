# Xisto

[![Build status](https://github.com/greener-group/Xisto.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/greener-group/Xisto.jl/actions/workflows/CI.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/greener-group/Xisto.jl/blob/main/LICENSE.md)
[![Documentation dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://greener-group.github.io/Xisto.jl/dev)

Xisto is aimed to fit force-field parameters to experimental data. You give it a set of thermodynamic states, the measurements you want the model to reproduce, and the parameters it may change; it then simulates the appropriate thermodynamic states with [Molly.jl](https://github.com/JuliaMolSim/Molly.jl) and adjusts the parameters until the simulations agree with the data.

## How it works

Each round of a fit (an epoch) does two things:

1. **Sample.** One [Times Square Sampling (TSS)](https://doi.org/10.1080/10618600.2023.2291108) simulation visits every state of interest (a ladder of temperatures, pressures or alchemical states) and stores configurations from all of them.
2. **Step.** Reweighting the stored configurations gives the observables, free energies and their gradients at any trial parameters without running new simulations. Xisto uses this to take a trust-region step: the step is kept small enough that the reweighted estimates stay reliable in every state, and it is checked on frames held out from the fit. A linear model of the targets can then extrapolate further, and the next round's simulation decides whether that extrapolation is kept.

[How a fit works](https://greener-group.github.io/Xisto.jl/dev/concepts/) in the documentation explains the method in detail.

## Installation

Xisto needs Julia 1.13.4 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/greener-group/Xisto.jl")
```

To work from a clone instead:

```sh
git clone https://github.com/greener-group/Xisto.jl
cd Xisto.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

GPUs are optional. If CUDA.jl is loaded and `CUDA.functional()` is true, simulations run on the GPU; `CUDA_VISIBLE_DEVICES` picks the device.

## A fit in brief

A fit combines three ingredients into a `RefinementProblem` and runs it with `refine!`:

```julia
using Molly, Unitful, Xisto

# States: Molly ThermoStates at 290, 300 and 310 K, sampled together by TSS
ensemble = TSSEnsemble(states; n_md_steps, adaptive, production, equilibrate!,
                       history_forgetting)

# Targets: what the simulations should reproduce, with a tolerance for each value
density = AverageTarget(ensemble, DensityLogger(1); states=:all,
                        reference=[0.997, 0.996, 0.993] .* u"kg/L", scale=0.0005u"kg/L",
                        family=:density)

# Parameters: what the fit may change, here within ±5 % per epoch
parameters = FitParameters(bounds=Dict("atom_tip3p-O_σ" => 0.05, "atom_tip3p-O_ϵ" => 0.05))

problem = RefinementProblem(; ensembles=(; liquid=ensemble), targets=[density], parameters)
result = refine!(() -> problem, ReplayTrustRegion(); run_dir="my_fit", n_epochs=10)
```

Each epoch writes its history, checkpoints and diagnostics to `run_dir`, so an interrupted fit can be resumed. [The run directory](https://greener-group.github.io/Xisto.jl/dev/outputs/) describes what is in it.

## Examples

The `examples/` directory holds the fits from the paper. Each is a script with its settings at the top. Pass `--quick` to run a single short epoch as a smoke test, and `--resume` to continue an interrupted run in its directory.

**Water** (`examples/water_temperature/`). Fits a rigid three-site water model to the six liquid properties used to develop TIP3P-FB: density, enthalpy of vaporisation, thermal expansion coefficient, isothermal compressibility, isobaric heat capacity and dielectric constant, from 249 to 450 K and up to 9 kbar. It can start from TIP3P or from Garnet water:

```sh
julia --project=. --threads=32 examples/water_temperature/water_temperature.jl runs/tip3p \
    --forcefield=tip3p --pme --geometry --tip3pfb-protocol
julia --project=. --threads=32 examples/water_temperature/water_temperature.jl runs/garnet \
    --forcefield=garnet --pme --geometry --tip3pfb-protocol --fit-dexp
```

With `--evaluate`, the same script scores an existing water model (`--forcefield=tip3pfb`,
`opc3`, `spce` or `tip4pfb`) on the same protocol without fitting it.

**Host–guest binding** (`examples/cyclodextrin_binding/`). Fits the Garnet parameters of β-cyclodextrin, cyclopentanol and water together, against the binding free energy of the complex, the hydration and self-solvation free energies of cyclopentanol, the properties of liquid cyclopentanol, the partial molar volume of the host and the properties of water:

```sh
julia --project=. --threads=32 examples/cyclodextrin_binding/cyclodextrin_binding.jl runs/hostguest
```

Force fields and structures are in `ffields/` and `structures/`, and the experimental reference data in `artifacts/`. Set `XISTO_INPUT_DIR` to use a copy of `ffields/` and `structures/` stored elsewhere.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The tests use the GPU when CUDA.jl is available and working; set `XISTO_TEST_CUDA=0` to run them on the CPU. The slowest tests run only with `XISTO_SLOW_TESTS=1`.

## Citation

If you use Xisto, please cite the paper describing it (in preparation; see `CITATION.cff`).

## Licence

MIT; see `LICENSE.md`.
