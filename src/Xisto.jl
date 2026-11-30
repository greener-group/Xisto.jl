module Xisto

using LinearAlgebra
using Molly
using Random

include("runs/reporting.jl")

all(name -> isdefined(Molly, name),
    (:ParameterPlan, :log_tss_sample!, :SystemConversion, :ThermodynamicCycle)) ||
    error("Xisto requires a Molly master with ParameterPlan, the TSS sample hook " *
          "(log_tss_sample!), system conversion (SystemConversion) and thermodynamic " *
          "cycles (ThermodynamicCycle); see the Molly pin in Project.toml.")

include("molly_compat.jl")
include("parameters/coordinate_maps.jl")
include("ensembles/stages.jl")
include("estimators/replay.jl")
include("ensembles/archive.jl")
include("gradients/systems.jl")
include("targets/observables.jl")
include("gradients/replay_gradients.jl")
include("gradients/observable_gradients.jl")
include("targets/loss.jl")
include("optimisation/trust_region.jl")
include("parameters/families.jl")
include("parameters/regularization.jl")
include("parameters/charge_models.jl")
include("parameters/fit_parameters.jl")
include("parameters/latent_maps.jl")
include("runs/history.jl")
include("estimators/validity.jl")
include("runs/settings_from_env.jl")
include("ensembles/tss_sampling.jl")
include("ensembles/injection.jl")
include("targets/targets.jl")
include("estimators/f_distribution.jl")
include("targets/split.jl")
include("targets/cycle.jl")
include("estimators/equilibration.jl")
include("optimisation/replay_chain.jl")
include("optimisation/jump_step.jl")
include("ensembles/equilibration_hooks.jl")
include("ensembles/tss_ensemble.jl")
include("ensembles/leg_devices.jl")
include("optimisation/production_decision.jl")
include("optimisation/epoch_evaluation.jl")
include("runs/epoch_driver.jl")
include("runs/algorithm.jl")
include("runs/problem.jl")
include("runs/checkpoints.jl")
include("runs/convergence.jl")
include("runs/refine.jl")
include("runs/run_lock.jl")

# Enzyme's type analysis follows a value's type only this many bytes into it (512 by
#   default). A Molly `System` stores its interaction tuples inline, the general
#   interactions from byte 432 and a PME alone taking 192 bytes, so the plain data of a
#   general interaction that follows a PME (the constants of a `BiasPotential` restraint)
#   lies beyond the default. Differentiating the injection of such a system then fails with
#   an `EnzymeNoTypeError`, or silently drops a gradient (EnzymeAD/Enzyme.jl#4040). The
#   setting is global to the process and read at each compilation, so it is made when the
#   package loads.
const ENZYME_MAX_TYPE_OFFSET = 2048

__init__() = Enzyme.API.maxtypeoffset!(ENZYME_MAX_TYPE_OFFSET)

end
