# API reference

The public names of Xisto, grouped by what they are for. Most are exported; those written
`Xisto.name` are public but not exported, mainly the interface for extending Xisto (see
[Extending Xisto](guide.md#Extending-Xisto)). [Defining a fit](guide.md) shows how they fit
together; functions and types that are not public are listed under [Internals](internals.md).

## Running a fit

```@docs
RefinementProblem
refine!
Xisto.RefinementResult
Xisto.EpochRecord
```

## Algorithm

```@docs
ReplayTrustRegion
JumpStep
ConvergenceRule
SplitValidation
SplitCheck
Xisto.settings_from_env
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
Xisto.AbstractTarget
EnsembleAverage
AverageTarget
DerivedTarget
FreeEnergyTarget
Xisto.free_energy_gradient
ReducedPotential
Xisto.AbstractLoss
MSELoss
HuberLoss
```

## Parameters

```@docs
FFParameterSet
FitParameters
Xisto.ChargeModel
FixedCharges
QEqCharges
RegularizationSettings
RegularizationTerm
```

## Extending Xisto

```@docs
Xisto.TargetEvaluation
Xisto.target_entries
Xisto.target_requirements
Xisto.target_values
Xisto.target_gradients
Xisto.FreeEnergyDifference
Xisto.average
Xisto.average_gradient
Xisto.parameters
Xisto.active_names
Xisto.TargetEntry
Xisto.loss_value
Xisto.loss_gradient
Xisto.loss_curvature
Xisto.observable
Xisto.observable_gradient
Xisto.observable_coordinate_gradient
Xisto.depends_on_parameters
Xisto.depends_on_coordinates
Xisto.uses_neighbors
Xisto.parameter_atoms
Xisto.ChargeSetup
Xisto.ChargeConstraint
Xisto.charge_history_rows
Xisto.parameter_family
Xisto.constraint_geometry_parameters
Xisto.template_states
```
