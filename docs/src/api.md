# API reference

The exported names of Xisto, grouped by what they are for. [Defining a fit](guide.md) shows how
they fit together; functions and types that are not exported are listed under
[Internals](internals.md).

## Running a fit

```@docs
RefinementProblem
refine!
RefinementResult
EpochRecord
```

## Algorithm

```@docs
ReplayTrustRegion
JumpStep
ConvergenceRule
SplitValidation
SplitCheck
settings_from_env
```

## Ensembles and sampling

```@docs
TSSEnsemble
TSSStage
EquilibrationPolicy
MinimizeAndSimulate
copy_configuration!
```

## Targets and losses

```@docs
AbstractTarget
EnsembleAverage
AverageTarget
DerivedTarget
FreeEnergyTarget
free_energy_gradient
ReducedPotential
AbstractLoss
MSELoss
HuberLoss
```

## Parameters

```@docs
FFParameterSet
FitParameters
ChargeModel
FixedCharges
QEqCharges
RegularizationSettings
RegularizationTerm
```
