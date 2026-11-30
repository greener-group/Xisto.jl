# Defining a fit

This page describes what to build for a fit of your own, in the order in which it is built,
and how to extend Xisto with targets, losses and observables it does not provide. It assumes
that you know Molly.jl, molecular dynamics and force fields. For the method itself (TSS
sampling, replay, trust-region steps, the jump) see [How a fit works](concepts.md); for a
small complete script, the [tutorial](tutorial.md); for the shipped fits, the
[examples](examples.md); for what a run writes, the [run directory](outputs.md).

A fit has five parts:

1. **States and ensembles.** Molly `ThermoState`s grouped into named [`TSSEnsemble`](@ref)s,
   each sampled by one Times Square Sampling (TSS) simulation per epoch.
2. **Targets.** Experimental values compared with ensemble averages, properties derived from
   them, or free energies ([`AverageTarget`](@ref), [`DerivedTarget`](@ref),
   [`FreeEnergyTarget`](@ref)), and the loss that combines them.
3. **Parameters.** Which force-field parameters are trained, within which bounds, with which
   charge model and priors ([`FitParameters`](@ref)).
4. **Problem and algorithm.** A [`RefinementProblem`](@ref) holding the three parts above,
   and an algorithm, [`ReplayTrustRegion`](@ref).
5. **The run.** [`refine!`](@ref), which calls a function that builds the problem and runs
   the epochs.

The skeleton of a fit script is:

```julia
using Xisto
using Molly
using Unitful

function build_problem()
    ensembles = (; liquid=...)            # TSSEnsembles, by leg name
    targets = [...]                       # AbstractTargets on those ensembles
    parameters = FitParameters(bounds=..., charges=...)
    return RefinementProblem(; ensembles, targets, parameters)
end

algorithm = ReplayTrustRegion(kl_target=0.1, max_proposals=10)
result = refine!(build_problem, algorithm; run_dir="runs/my_fit", n_epochs=10, seed=1234)
```

`refine!` takes the *function* `build_problem`, not a problem: it calls it once per run (and
once more for a validation problem of its own, if you give one).

## Thermodynamic states and ensembles

### Thermodynamic states

Each thermodynamic state is a Molly `ThermoState`: a system, its integrator, and the
temperature and pressure at which reduced potentials are evaluated. Build the system as for
any Molly simulation. The examples build it from a force-field XML file and a PDB file:

```julia
const FT = Float32
ff = MolecularForceField("water.xml"; float_type=FT, units=true)
box = System("water.pdb", ff; nonbonded_method=SetupPME(), rigid_water=true,
             hydrogen_mass=3, float_type=FT, array_type=Array)
```

A temperature ladder is one `ThermoState` per temperature, each with its own copy of the
system and its own integrator at that temperature. With a pressure, give every state its own
barostat at the state's temperature: Molly's `MonteCarloBarostat` uses its temperature in the
acceptance test, and the TSS active state runs the integrator of the state it is in. From
`examples/water_temperature/water_temperature.jl`:

```julia
const DT = FT(4)u"fs"
const P0 = FT(1)u"bar"
temperatures_c = collect(14:41)
temperatures = FT.(temperatures_c .+ 273.15) .* u"K"

integrator(T, boundary) = Langevin(dt=DT, temperature=T, friction=FT(1)u"ps^-1",
    coupling=(MonteCarloBarostat(P0, T, boundary; n_steps=25),), remove_CM_motion=100)

states = [ThermoState(deepcopy(box), integrator(T, box.boundary); temperature=T,
                      pressure=P0, name="$(c)C")
          for (c, T) in zip(temperatures_c, temperatures)]
```

Every state holds its own copy of the system, so memory grows with the number of states
times the system size; each epoch works on fresh copies of these templates.

Every state of one ensemble must use the same time step `dt` (checked when the ensemble is
built). Give the states distinct names: targets and free-energy legs can select states by
name, and the names appear in every history file.

Pressure ladders are built the same way, one state per pressure. A state that needs another
system (a different box, a high-pressure liquid sampled on its own) can be its own ensemble
of one state, as the water example's high-pressure legs are.

### Alchemical λ ladders

For solvation and binding free energies, the states of one ensemble decouple a molecule from
its environment along λ. The package has no builder for these states, which are made of
Molly's alchemical interactions. The file `examples/common/lambda_ladder.jl` contains a
builder that you can copy into your own scripts. Its `alchemical_tss_states(sys_base, solute_indices, integrator,
array_type; lambda_schedule)` returns one `ThermoState` per λ, named `lambda_<λ>`, with
soft-core sterics (a double exponential or Lennard-Jones 12-6), λ-scaled reaction-field,
PME or plain Coulomb, and λ forms of the long-range dispersion corrections. The same file
has `base_tss_system` (the solvated or vacuum base system) and `tss_integrators`. From
`test/fixtures/ethanol_hydration.jl`:

```julia
# copied from examples/common/; lambda_ladder.jl uses `example_barostat` (barostat.jl) and
# `dispersion_correction_force_field` (dispersion_correction.jl), so those come first
include("barostat.jl")
include("dispersion_correction.jl")
include("lambda_ladder.jl")

const LAMBDA_SCHEDULE = FT.(range(1, 0; length=12))   # coupled → decoupled
box = base_tss_system("ethanol_water.pdb", Array; ff, float_type=FT)
integrator, _ = tss_integrators(; dt=DT, temperature=T0, pressure=P0, float_type=FT,
                                boundary=box.boundary)
states = alchemical_tss_states(box, 1:9, integrator, Array;
                               lambda_schedule=LAMBDA_SCHEDULE)
```

The builder's docstrings state its conventions; note in particular that with PME it decouples
only neutral molecules. `examples/common/self_solvation.jl` builds the solvated and vacuum
legs of a self-solvation free energy on top of it.

### `TSSEnsemble`

A [`TSSEnsemble`](@ref) is a set of states sampled together by one TSS simulation per
epoch. The states you pass are templates: each epoch starts from a `deepcopy` of every
system, injects the epoch's parameters, and runs the equilibration hook on the copies. The
ensembles of the water example are built like this:

```julia
n = length(states)
water = TSSEnsemble(states;
    n_md_steps=50, self_adjustment_steps=5,
    graph=Molly.tss_grid_graph((n,); window_size=(4,), periodic=(false,)),
    adaptive=TSSStage(duration=8u"ns", n_replicas=1, max_extensions=2),
    production=TSSStage(duration=60u"ns", n_replicas=1, frame_interval=5u"ps",
                        max_extensions=1),
    equilibrate! = equilibrate_water_states!,
    first_states=n_replicas -> n_replicas == 1 ? [cld(n, 2)] :
                                round.(Int, range(1, n; length=n_replicas)),
    reseed_temperature=temperatures[cld(n, 2)],
    carry_bias=true,
    # Molly TSSState keywords, passed through:
    gamma=fill(1 / n, n),
    history_forgetting=Molly.TSSHistoryForgetting(alpha=FT(0.2), n_epochs=8),
    adaptive_gamma=nothing)
```

- `n_md_steps` and `self_adjustment_steps` are Molly's `TSSSimulation` keywords: the MD
  steps of one TSS segment, which runs in one state, and the segments per cycle. One cycle
  is their product.
- `graph` is Molly's window graph; `Molly.tss_grid_graph` needs the number of states to be
  divisible by `window_size` (28 and 48 temperature states, or 12 or 16 λ states, in windows
  of 4 in the examples). Without a graph, TSS runs one window over all states.
- The graph and every other keyword (`gamma`, `history_forgetting`, `adaptive_gamma`, …)
  are passed unchanged to every Molly `TSSState` that Xisto builds; Xisto adds no TSS
  defaults of its own. `history_forgetting` is the one keyword that is required. `initial_f` is
  not accepted: Xisto manages the starting bias.
- `carry_bias=true` (the default) starts each epoch from the previous epoch's free
  energies.
- `equilibrate!` is the equilibration hook (below).
- `first_states(n_replicas)` returns the starting state of each replica of a fresh stage
  (default: spread evenly; one replica starts in state 1).
- `reseed_temperature` is the velocity temperature of replicas duplicated when a stage has
  more replicas than the one before it (default: the temperature of the replica's active
  state, which needs integrators with a `temperature`).
- `loggers` are monitoring-only Molly loggers, as a `NamedTuple`; each production replica
  gets a `deepcopy`. They are recorded but not used by any target.

The ensembles are named when the problem is built, `ensembles=(; water, solvated,
vacuum)`; the names are the *legs* that appear in every history file and checkpoint and that
`refine!`'s `leg_devices` refers to.

### Stages and replicas

Each epoch samples each ensemble in two stages, each a [`TSSStage`](@ref) in physical time:

- **adaptive**: TSS adapts its bias until the readiness check passes (the largest TSS
  free-energy standard error at most `readiness_tolerance_kT` of the algorithm). A failed
  attempt seeds the next; `max_extensions` bounds the number of further attempts. When they
  are exhausted the epoch fails, unless the ensemble serves only monitored targets.
- **production**: TSS with the bias frozen, its frames archived every `frame_interval` (required
  here) for the replay. `max_extensions` bounds how often the production may be extended by
  `extension` (default: `duration`), which Xisto does when an evaluation is invalid or a
  fitted target is less precise than `max_target_standard_error`.

`n_replicas` is the number of independent TSS walkers in a stage; the durations are per
replica. Durations are converted to TSS cycles with the states' `dt`, `n_md_steps` and
`self_adjustment_steps`; a duration shorter than one cycle is an error.

The defaults are `TSSStage(; duration, n_replicas=1, frame_interval=nothing, max_extensions=0,
extension=duration)`. With the default `max_extensions=0` nothing is ever repeated or extended: an
adaptive stage that is not ready after its single attempt stops the run with an error (a leg that
only monitored targets read sits out the epoch instead), and an invalid production archive is not
extended, so the epoch ends with no chain and training stops. Set `max_extensions` on both stages
of a real fit, as the examples do; [How a fit works](concepts.md#The-two-stages) gives the
consequences in full.

The readiness check uses Molly's jackknife of the TSS free energies, which needs the forgetting
history of the TSS states. Hence `history_forgetting=Molly.TSSHistoryForgetting(...)` is a required
keyword of [`TSSEnsemble`](@ref): without it the constructor throws an `ArgumentError`. Several
replicas need the history too.

### Equilibration hooks

An equilibration hook is any callable `hook(states, rng; n_threads)` that equilibrates the
systems of `states` (the epoch's injected copies) in place. The default is
[`MinimizeAndSimulate`](@ref), which minimises every state's system with `minimizer`, draws
velocities at the integrator's temperature and runs `n_steps` steps with the state's own
integrator:

```julia
TSSEnsemble(states; ..., history_forgetting=Molly.TSSHistoryForgetting(alpha=0.2, n_epochs=8),
            equilibrate! = MinimizeAndSimulate(n_steps=20_000))
```

For a ladder, it is usually cheaper to equilibrate one state and start all states from its
configuration with [`copy_configuration!`](@ref)`(states, from)`, which copies coordinates,
velocities and box. The water example equilibrates the middle state of its ladder:

```julia
function equilibrate_water_states!(states, rng; n_threads, middle=cld(length(states), 2))
    system = states[middle].system
    T = states[middle].integrator.temperature
    simulate!(system, SteepestDescentMinimizer(step_size=FT(0.01)u"nm", max_steps=1000))
    random_velocities!(system, T; rng)
    simulate!(system, states[middle].integrator, 100_000; rng, n_threads)
    return copy_configuration!(states, middle)
end
```

Use the `rng` you are given, so that a run is reproducible from its seed.

## Observables and targets

### Observables

An observable is a function of one configuration with Molly's logger signature,
`f(sys, neighbors, step_n, buffers; n_threads, kwargs...)`, a Molly logger whose value is
such a function (any `GeneralObservableLogger`, `DensityLogger`, …), or a
[`ReducedPotential`](@ref). Loggers that accumulate over a trajectory
(`TimeCorrelationLogger`, `AverageObservableLogger`) cannot be reweighted and are refused.

Xisto logs every target observable during production and re-evaluates it at trial parameters
during the replay, on unitless Float64 copies of the systems. A parameter-dependent
observable must therefore return there plain numbers in the unit of its value on the unitful
system; this is checked when the target is built (to 1e-3 relative). Molly's `density`
fails this check, which is why the examples use `DensityLogger(1)`, whose observable Xisto
treats as parameter-independent.

### `EnsembleAverage` and `AverageTarget`

An [`EnsembleAverage`](@ref)`(ensemble, observable; state)` is the average of an observable
in one state, selected by index, `ThermoState` name or temperature. An
[`AverageTarget`](@ref) compares such averages with references, one entry per selected state
(and per component, for a vector-valued observable):

```julia
density = AverageTarget(water, DensityLogger(1);
    states=["15C", "25C", "35C"],
    reference=[0.9991, 0.9970, 0.9940] .* u"kg/L",
    scale=0.005 .* [0.9991, 0.9970, 0.9940] .* u"kg/L",
    family=:density,
    labels=["density_15C", "density_25C", "density_35C"])
```

`states` is a selector, a vector of selectors or `:all`. `reference`, `scale` and `weight`
are scalars or one value per entry; `reference` and `scale` may carry units, and the values
are reported in the reference's unit (a unitless reference is in the observable's unit).

### `ReducedPotential`

[`ReducedPotential`](@ref)`(; per=1, state=nothing)` is the observable `u_k/(β_k·per)` in
energy units: `(U + pV)/per` in a state with a pressure, `U/per` otherwise. Xisto takes it
from the reduced potentials it already computes for the replay. `per` divides by a molecule
count; `state` evaluates every frame with one fixed state's Hamiltonian. The water example's
enthalpy targets use `ReducedPotential(state="14C", per=n_waters)`, and the tiny test
problem fits `AverageTarget(liquid, ReducedPotential(per=3); states=:all, ...)`.

### `DerivedTarget`

A [`DerivedTarget`](@ref)`(f, inputs::EnsembleAverage...; reference, scale, weight=1.0,
family, labels=nothing, gradient=nothing)` is a property computed from several averages,
possibly of several ensembles. `f` receives each input as a plain `Float64` or
`Vector{Float64}` in its observable's unit and returns a number (or a vector, one per entry)
in the reference's unit. Its gradient follows by the chain rule, with `∂f/∂aᵢ` from Enzyme
unless `gradient=(a, g) -> ...` gives the derivative directly (`a` the tuple of input
averages, `g` the tuple of their parameter gradients; it returns one element per active
parameter).

Fluctuation properties are `DerivedTarget`s of one vector average. The recipes in
`examples/common/properties.jl` define the observables and estimators: `DipoleStatistics`
with `dielectric_constant` and `dielectric_gradient`, `VolumeStatistics` with
`isothermal_compressibility` and `isothermal_compressibility_gradient`, and builders for
the secant compressibility, temperature trends, temperature derivatives (α, C_p) and the
enthalpy of vaporisation. Include the file, then:

```julia
include("properties.jl")      # examples/common/properties.jl

T = 298.15u"K"
dielectric = DerivedTarget(m -> dielectric_constant(m, T),
    EnsembleAverage(water, DipoleStatistics(); state="25C");
    gradient=(m, g) -> dielectric_gradient(m[1], g[1], T),
    reference=78.4, scale=0.05 * 78.4, family=:dielectric, labels=["dielectric_25C"])

compressibility = DerivedTarget(v -> isothermal_compressibility(v, T),
    EnsembleAverage(water, VolumeStatistics(); state="25C");
    gradient=(v, g) -> isothermal_compressibility_gradient(v[1], g[1], T),
    reference=0.4525, scale=0.05 * 0.4525, family=:compressibility,
    labels=["compressibility_25C_per_gpa"])
```

The dielectric estimator in that file holds for tin-foil PME and Molly's atom- or site-pair
reaction field only (its docstring says so).

### `FreeEnergyTarget` and thermodynamic cycles

A [`FreeEnergyTarget`](@ref)`(cycle; reference, scale, weight=1.0, family, label)` has one
entry, the free energy of a Molly `ThermodynamicCycle`. Each `ThermodynamicCycleLeg(source,
i => j; coefficient=1, name)` contributes `coefficient × (F_j − F_i)`; a leg whose source is
an ensemble of the problem is evaluated from its replay at the trial parameters, between any
two of its states (indices or names). Other legs and the cycle's `correction` are constants.
Both states of a leg must have the same temperature.

A hydration free energy from a vacuum and a solvated λ ladder, with the 1 M standard-state
correction (from `test/fixtures/ethanol_hydration.jl`):

```julia
n = length(LAMBDA_SCHEDULE)
cycle = ThermodynamicCycle(
    ThermodynamicCycleLeg(vacuum, 1 => n; name=:vacuum),
    ThermodynamicCycleLeg(solvated, 1 => n; coefficient=-1, name=:solvated);
    correction=Molly.standard_state_correction(T0, P0))
hydration = FreeEnergyTarget(cycle; reference=-21.3u"kJ/mol", scale=0.5u"kJ/mol",
                             family=:hydration, label="ethanol_hydration_kj_per_mol")
```

Choose the correction to match the reference's convention. A self-solvation free energy in
Ben-Naim's 1 M → 1 M convention has none (`examples/common/self_solvation.jl`, which
explains why); a binding free energy with a restraint needs the restraint's correction (the
cyclodextrin example's `restraint_correction`).

### Labels, tolerances, weights and families

Each target entry has a label, a family, a reference, a scale and a weight.

- **Labels** name the entry in every history file and must be unique across the problem
  (fitted and monitored targets together). `AverageTarget` and `DerivedTarget` make default
  labels when `labels` is not given.
- **Scale** is the tolerance: the loss sees the normalised residual
  `r = (value − reference)/scale`. A residual of 1 means an error of one tolerance. The
  water example takes its tolerances from the Vega–Abascal water-model score (0.5 % of the
  density, 5 % of the dielectric constant).
- **Weights** are relative within a family. Each family's loss is the weighted mean over its
  entries, and families are combined with the problem's `family_weights` (default 1 each;
  normalised over families). A family needs a positive weight sum. The RDF targets of the
  water example weight bins by shell; adding entries to a family does not increase its
  share of the loss.
- **Families** group entries for the loss, the split checks (with `aggregation=:family_rms`),
  the convergence report and per-family history. Family names starting with
  `regularization` are reserved.

### Split checks: `SplitValidation` and `SplitCheck`

Every evaluation is valid only if its split checks pass: each check's value on the two
chronological halves of the archives must agree within its tolerance. The checks are a
[`SplitValidation`](@ref); by default the problem makes one [`SplitCheck`](@ref) per fitted
entry with tolerance = scale (`SplitValidation(targets)`). Most fits set the tolerance scale
and aggregation explicitly:

```julia
split = SplitValidation(targets; tolerance_scale=1.0, aggregation=:family_rms,
                        significance=0.05)
```

`aggregation` is `:per_target` (the default) or `:family_rms` (with a `threshold`, default 1),
and `significance` is `nothing` (the default, the tolerance-only test) or a level α. What they
mean is described in [Validity of the archive](concepts.md#Validity-of-the-archive-and-production-extensions).

You can also give checks of your own, on targets or on single averages that are not fitted:

```julia
split = SplitValidation([
    SplitCheck(hydration; tolerance=5.0u"kJ/mol"),
    SplitCheck(EnsembleAverage(solvated, DensityLogger(1); state=1);
               tolerance=0.01u"kg/L", label="solvated_density_kg_per_l"),
]; significance=0.05)
```

### Monitored targets

Pass targets that should only be watched as `monitored=[...]` to the problem. They are built
like fitted ones, with labels that are unique across both, and their families must differ from
the fitted families. Use them for properties you want to watch, or that the fit should not trade
against the others; the cyclodextrin example monitors the host's shape this way. How they are
evaluated, and that an ensemble read only by them never stops or extends an epoch, is described in
[Monitored targets](concepts.md#Monitored-targets).

### Losses

The loss acts on the normalised residuals. [`MSELoss`](@ref)`()` (the default) is the
weighted mean squared error `Σ w·r²`. [`HuberLoss`](@ref)`(; delta=1.0)` equals it while
every `|r| ≤ delta` and grows linearly beyond, which reduces the pull of outliers; `delta` is
in tolerances. Pass the loss to the problem: `RefinementProblem(; ..., loss=HuberLoss(delta=2.0))`.
A loss of your own is a subtype of [`AbstractLoss`](@ref) (see *Extending Xisto* below).

## Parameters

### Parameter names: `FFParameterSet`

Parameters are named as Molly names them: atom parameters `atom_<type>_charge`,
`atom_<type>_σ`, `atom_<type>_ϵ`; interaction parameters `inter_<prefix>_<field>`, for
example `inter_HB_C1/C2_k`, `inter_PT_C1/C2/O1/H6_k_1` or the double exponential's
`inter_DEXP_alpha` and `inter_DEXP_beta`. An [`FFParameterSet`](@ref) is the dictionary of a
system's parameters by name; build one from a template system to list the names you can
train:

```julia
params = FFParameterSet(first(states).system)
sort(collect(keys(params)))
```

The set also holds interaction settings that Molly exposes as parameters (for the reaction
field, for example, `inter_CO_dist_cutoff` and `inter_CO_solvent_dielectric`); train only
what you select. The problem's parameters are the union over all ensembles: a parameter
absent from an ensemble contributes nothing there. Masses are not parameters.

### `FitParameters`: selection and bounds

[`FitParameters`](@ref)`(; bounds, charges=FixedCharges(), regularization=nothing)`
selects the trained parameters. `bounds` maps patterns to bounds; a pattern is an exact name
or a `Regex` matched with `occursin`, and each selected parameter must match exactly one key.
A bound is either

- a `Real` `r` in (0, 1): the interval `(1 ± r)·θ`, re-centred on the parameter's value at
  the start of every epoch, so it is the largest relative change per epoch; or
- a `Tuple` `(lower, upper)` in the parameter's stored units, fixed for the run.

```julia
parameters = FitParameters(
    bounds=vcat([name => 0.25 for t in ATOM_TYPES for name in ("atom_$(t)_σ", "atom_$(t)_ϵ")],
                [r"^inter_PT_(?!hostrestraint).+_k_\d+$" => 0.25,
                 "inter_DEXP_alpha" => (9.0, 18.0), "inter_DEXP_beta" => (2.5, 6.5)]),
    charges=QEqCharges(select=["atom_$(t)_charge" for t in ATOM_TYPES], radius=0.25))
```

Bounded parameters are trained through a sigmoid of a latent coordinate, so a parameter can
approach but never reach a bound. A relative bound needs a nonzero value. An exact name that
exists in no ensemble, a pattern that matches nothing, or a charge matched by `bounds` is an
`ArgumentError` when the problem is built. Xisto keeps a double exponential's α above its β
within their bounds.

### Constraint geometry

The bond lengths and angles that Molly's setup turns into constraints (rigid water,
`constraints=:hbonds` or `:hangles`) are parameters too, under the names Molly gives the
unconstrained `HarmonicBond` `r0` and `HarmonicAngle` `θ0` (for example
`inter_HB_O1/H1_r0` and `inter_HA_H1/O1/H1_θ0`, in nm and radians). Select them like any
other parameter; the water example trains them within absolute bounds:

```julia
geometry_bounds = Dict("inter_HB_O1/H1_r0" => (0.090, 0.108),
                       "inter_HA_H1/O1/H1_θ0" => (deg2rad(100.0), deg2rad(120.0)))
```

The replay maps archived frames to the trial geometry. A fitted observable that reads
coordinates then needs a derivative in the coordinates: Enzyme's by default, or your own
`Xisto.observable_coordinate_gradient` method. Piecewise-constant observables such as a
binned RDF have none: the water example's `BinnedRDF` refuses, and its geometry runs use the
kernel-smoothed `SmoothedRDF` instead. This is checked when the problem is built. The
unexported `Xisto.constraint_geometry_parameters(sys)` lists a system's constraint-geometry
parameters (`using Xisto: constraint_geometry_parameters`).

### Charges: `FixedCharges` and `QEqCharges`

Charges are never selected through `bounds`; a [`ChargeModel`](@ref) trains them.
[`FixedCharges`](@ref)`()` (the default) trains none. [`QEqCharges`](@ref)`(; select,
radius=0.25)` gives every selected charge parameter an electronegativity and a hardness
latent, and computes the charges by QEq under molecular total-charge constraints: in each
molecule, the total charge of its selected atoms stays at its current value, so a molecule
whose charges are all selected keeps its net charge (a neutral molecule stays neutral). Both latents are bounded to `(1 ± radius)` times their values at the start of each
epoch.

```julia
charges = QEqCharges(select=["atom_O1_charge", "atom_H1_charge"], radius=0.25)
```

`select` takes names, `Regex`es or a collection of them; `radius` a number, a `NamedTuple`
`(electronegativity=…, hardness=…)`, or a dictionary by charge parameter. A zero charge has
no relative bound, so leave it out of `select` (the water example's TIP4P-FB model selects
only its H and M charges).

### Priors: `RegularizationSettings` and `RegularizationTerm`

A [`RegularizationTerm`](@ref)`(mode; lambda=0.01, scale=1.0)` is a quadratic prior on each
parameter of a family, centred on the problem's own (force-field) values:

- `:absolute_l2`: `λ/2 · ((θ − θ₀)/scale)²`, with `scale` a number or `:reference` (`|θ₀|`);
- `:log_ratio_l2`: `λ/2 · (ln(θ/θ₀)/scale)²`, for positive parameters, numeric `scale`;
- `:none`: no prior.

[`RegularizationSettings`](@ref) assigns one term per parameter family: `charge`,
`lj_sigma`, `lj_epsilon`, `positive` (double-exponential α and β), `bonded` (bonds, angles,
torsions and constraint geometry), and `fallback` for everything else. Families you define
yourself go in `terms`. Priors are off by default (`regularization=nothing`), as in all the shipped
examples except the TIP3P-FB protocol. `regularization=RegularizationSettings()` turns them on with
weak priors (λ = 0.01); the terms enter the loss that the optimiser minimises, not the fresh loss.
The settings of the TIP3P-FB protocol are stronger:

```julia
prior = RegularizationSettings(
    charge=RegularizationTerm(:absolute_l2; lambda=2, scale=sqrt(5) * 0.1),
    lj_sigma=RegularizationTerm(:absolute_l2; lambda=2, scale=0.01),
    lj_epsilon=RegularizationTerm(:absolute_l2; lambda=2, scale=0.1),
    bonded=RegularizationTerm(:log_ratio_l2; lambda=2, scale=0.2),
    fallback=RegularizationTerm(:none))
parameters = FitParameters(; bounds, charges, regularization=prior)
```

Charge priors must be `:absolute_l2` with a numeric scale. The prior's centre stays the
problem's own values also when a run starts from other parameters (`initial_parameters`
below).

## The problem and the algorithm

### `RefinementProblem`

```julia
RefinementProblem(; ensembles=(; water, solvated, vacuum), targets, parameters,
                  loss=MSELoss(), family_weights=(dielectric=0.5,),
                  split=SplitValidation(targets; tolerance_scale=1.0),
                  monitored=AbstractTarget[])
```

`ensembles` is a `NamedTuple`; every target must refer to one of its ensembles (by identity).
`targets` and `monitored` are vectors of targets (use `AbstractTarget[]` to collect mixed
target types). `family_weights` is a `NamedTuple` or a dictionary; unlisted families have
weight 1.

Building an average or a target evaluates its observable once on a CPU copy of a template
system, to find its unit and check the rule for re-evaluated values above. Building the
problem checks the targets, labels, units and split checks, resolves the parameter selection
on the union of the ensembles' parameters, and checks that the charge model reproduces the
current charges. It also reports which trained parameters occur in which ensemble, and warns
about targets whose ensembles contain none of them.

### `ReplayTrustRegion`

[`ReplayTrustRegion`](@ref) is the algorithm. All its settings are keywords with the
defaults of the canonical regime; most fits change only a few. Grouped by purpose:

- **Step size.** `kl_target` (default `1e-2`): the KL trust radius of each proposal; a larger
  one reaches the end of the archive's support in fewer gradient rebuilds (the examples use
  `0.1`). `fisher_damping` (`nothing`, undamped), `eig_floor`, `max_step_norm`.
- **Replay chain.** `max_proposals` (16), `line_search_trials` (3), `min_line_search_scale`,
  `kl_interior_fraction`.
- **Held-out frames.** `test_fraction` (0.3): the fraction of each archive's
  `jackknife_blocks` (10) that the chain holds out to judge its steps (`0` turns the split
  off; at most 0.5). `test_patience` (2): the chain stops after this many proposals in a row
  without a new lowest held-out loss and keeps the best prefix.
- **Sampling validity.** `readiness_tolerance_kT` (0.5), the adaptive readiness check;
  `min_target_ess` and `min_candidate_ess` (50), the MBAR effective sample sizes below which
  an estimate is invalid; `min_target_retention` and `min_candidate_retention` (0.5), the
  fraction of its archive ESS that a reweighted estimate must keep;
  `fisher_min_eigenvalue_tolerance`.
- **Target precision.** `max_target_standard_error` (`Inf`): the largest delete-block
  standard error of a fitted target, in units of its scale, one number or a `NamedTuple` by
  family. Above it, production of the ensembles the target reads is extended, within their
  `production.max_extensions` but never into the last one, which is kept for an invalid
  evaluation.
- **Jump.** `jump` (default `JumpStep()`, which uses `rule=:expected_loss`): the
  [`JumpStep`](@ref) taken after each epoch's chain. It cannot be switched off. `rule=:threshold`
  is the simpler alternative. The rules are described in
  [The predict-and-jump step](concepts.md#The-predict-and-jump-step).
- **Stalled epochs.** `max_no_step_epochs` (2): an epoch whose chain keeps no step keeps its
  parameters and the next epoch samples afresh, at most this many times in a row; one more
  ends training.
- **Equilibration report.** `equilibration_report`: an [`EquilibrationPolicy`](@ref), or
  `nothing` (off).
- **Execution.** `md_threads` and `replay_threads` (default `Threads.nthreads()`),
  `candidate_parallel`, `candidate_batch_size`, `recompute_neighbors` (`false` keeps one
  neighbour list per archived frame in memory for the epoch, which is faster).
- **Expert numerics.** `fisher_regularization`, `jacobi_epsilon`, `max_loss_increase`,
  `min_step_norm`, `near_orthogonal_angle_deg`.

The settings of the water example's temperature-ladder fit are below. The TIP3P-FB protocol and
the cyclodextrin example use `readiness_tolerance_kT=0.5` instead of `0.25`.

```julia
algorithm = ReplayTrustRegion(
    kl_target=0.1, fisher_damping=0.1, eig_floor=1e-3,
    fisher_min_eigenvalue_tolerance=1e-3,
    max_proposals=10, line_search_trials=4, min_line_search_scale=0.125,
    candidate_batch_size=16, readiness_tolerance_kT=0.25,
    min_target_ess=50.0, min_candidate_ess=50.0,
    min_target_retention=1 / 2.5^2, min_candidate_retention=1 / 2.5^2,
    jump=JumpStep(rule=:expected_loss))
```

Limits on production extensions are not algorithm settings: they belong to each ensemble's
stages.

### `EquilibrationPolicy`

[`EquilibrationPolicy`](@ref)`(; mode=:report, ...)` computes an automated equilibration cut
of each production and records it, but keeps every frame (`:report`); `:off` skips it. It
decides nothing. For targets that are not affine in their observable, such as fluctuation
estimators, give the per-frame series to test by family:

```julia
equilibration_report=EquilibrationPolicy(observable_frame_values=Dict(
    :dielectric => statistics -> statistics[4],        # |M|²
    :compressibility => statistics -> statistics[1]))   # V
```

The other settings (`alpha`, `grid_stride`, `search_fraction`, `mintime`) are calibrated
together; changing one requires `materiality_delta`.

### `ConvergenceRule`

Pass a [`ConvergenceRule`](@ref)`(; patience=2, significance=1.0)` to `refine!` as
`convergence` to stop training early: after `patience` consecutive training epochs without
measurable progress (fresh loss at its own noise floor, no significant decrease over the
last `patience + 1` epochs, or a chain that predicts no significant decrease), training
stops and the validation epochs run. Without it, training stops only at `n_epochs` or on
the other conditions below; the evidence is recorded either way.

### `settings_from_env`

[`settings_from_env`](@ref)`(ReplayTrustRegion, ENV; prefix, defaults...)` builds the
algorithm from environment variables named `<PREFIX>_<FIELD>`, then the keyword defaults,
then the struct's own defaults:

```julia
algorithm = settings_from_env(ReplayTrustRegion, ENV; prefix="MYFIT_ALGORITHM",
                              kl_target=0.1, jump=JumpStep(rule=:expected_loss))
# MYFIT_ALGORITHM_KL_TARGET=0.05 MYFIT_ALGORITHM_FISHER_DAMPING=none julia ...
```

`none` means `nothing`. `equilibration_report` and `jump` cannot be set from the
environment. A variable with the prefix that names no field is an error, so give each
algorithm a prefix of its own.

## Running a fit

### `refine!`

```julia
# run_dir, n_epochs and seed are required; the other keywords are shown at their defaults
result = refine!(build_problem, algorithm;
                 run_dir="runs/my_fit", n_epochs=10, n_validation_epochs=1, seed=20240520,
                 resume=false, show_progress=false,
                 convergence=nothing,
                 validation=nothing, initial_parameters=nothing,
                 leg_devices=nothing, max_concurrent_legs=nothing)
```

- `run_dir`: the run directory ([outputs](outputs.md)). A fresh run needs it absent or
  empty; `resume=true` continues it after its latest committed checkpoint, under the rules of
  [Resuming a run](concepts.md#Resuming-a-run).
- `seed`: each epoch's random numbers are a function of `(seed, epoch)`, so a resumed run
  samples as the uninterrupted one would.
- `n_epochs`: the most training epochs; training also stops when an evaluation is invalid
  or not direction-ready, after more than `max_no_step_epochs` epochs without a step, or by
  `convergence`. `n_epochs=0` trains nothing and the validation epochs evaluate the starting
  parameters.
- `n_validation_epochs`: epochs that evaluate the latest trained parameters after training.
- `show_progress`: progress bars for the simulations (not shown for concurrent legs).

All epochs run in the calling process, which frees each epoch's memory before the next.

### Training and validation settings

Training epochs can sample less than validation epochs, whose numbers are the run's
results. `validation=(; build_problem, algorithm)` (either may be omitted) gives the
validation epochs their own problem and algorithm:

```julia
refine!(build_problem, algorithm; ...,
        validation=(; build_problem=() -> build_problem(; settings=VALIDATION_SETTINGS),
                    algorithm=validation_algorithm))
```

The validation problem may differ only in its ensembles' stages (lengths, frame intervals,
replicas) and its split tolerances; this is checked when the run starts.

### Starting parameters

`initial_parameters` starts a fresh run from other values than the force field's: a
dictionary or `FFParameterSet` by name (or a zero-argument function returning one, called
only for a fresh run) with one value per parameter of the problem, equal to the problem's
values for every parameter it does not train. `initial_parameters_source` (text) is recorded
with them. Both are ignored on resume.

### CPU, CUDA and concurrent legs

Xisto simulates on the arrays your systems use. For a GPU, load CUDA.jl and build the
systems with `array_type=CuArray`; the examples choose:

```julia
const HAS_CUDA = Base.find_package("CUDA") !== nothing
if HAS_CUDA
    using CUDA
end
default_array_type() = HAS_CUDA && CUDA.functional() ? CuArray : Array
```

The replay always runs on CPU copies of the states, with `replay_threads` threads.

By default the legs (ensembles) of an epoch are sampled one after the other. `leg_devices`
samples them concurrently, one task per leg, each placed on its own device: `:cpu` (CPU
arrays), a 0-based CUDA device ordinal (needs `using CUDA`, which loads Xisto's CUDA
extension), or `:keep` (the arrays `build_problem` made); a `default` entry places the legs
not listed:

```julia
leg_devices=(complex=0, guest_liquid=1, vacuum=:cpu, default=1)
```

Several legs may share one GPU. `max_concurrent_legs` limits how many run at once. Placement
does not change the sampling. Start Julia with enough threads for the concurrent legs and
each leg's `md_threads`. The examples set `md_threads=1` when legs run on a GPU (more threads do
nothing for a GPU leg and slow the other legs), and the cyclodextrin example places its small
vacuum legs (3 and 16 atoms, latency-bound on a GPU) on the CPU; its comments give the
measured timings.

### The result

`refine!` returns a [`RefinementResult`](@ref) with fields `run_dir`, `epochs` (one
[`EpochRecord`](@ref) per epoch this call ran), `parameters` (the latest trained parameters,
an `FFParameterSet{Float64}` over every ensemble's parameters: the run's result),
and, as a diagnostic, `best_epoch`, `best_parameters` and `best_loss` (the checkpoint with
the lowest fresh-archive loss). Each `EpochRecord` has `epoch`, `validation`,
`evaluation_accepted`, `direction_ready`, `fresh_loss`, `fresh_loss_se`,
`accepted_proposals`, `stop_reason` and `decision`. The full history is in the run
directory ([outputs](outputs.md)).

## Extending Xisto

The interfaces below are unexported functions; add methods to them qualified with
`Xisto.` (or `import` them), as the tests do.

### A custom target

A target is a subtype of [`AbstractTarget`](@ref) with methods of four functions:

- `Xisto.target_entries(t)`: one `(label, family, reference, scale, weight)` named tuple per
  scalar entry, in the order of its values. `reference` and `scale` may carry units (of one
  dimension); the values are in the reference's unit. A custom target must give labels.
- `Xisto.target_requirements(t)`: the [`EnsembleAverage`](@ref)s (and free-energy
  differences, `Xisto.FreeEnergyDifference(ensemble, i => j)`) whose values and gradients it
  reads. The default is none, for a target that depends on the parameters only.
- `Xisto.target_values(t, ev)`: a `Vector{Float64}` of the entries' values. Xisto calls it at
  the current parameters, at every line-search candidate, on every jackknife replicate and on
  each split half, so it must depend on `ev` only.
- `Xisto.target_gradients(t, ev)`: a `Matrix{Float64}`, entries × active parameters, at the
  current parameters.

`ev` is a `Xisto.TargetEvaluation`. Read it with `Xisto.average(ev, a)` (a plain value in the
observable's unit), `Xisto.average_gradient(ev, a)` (components × active parameters),
`Molly.free_energy_difference(ev, ensemble, i, j)` and
[`free_energy_gradient`](@ref)`(ev, ensemble, i, j)` (energy units), `Xisto.parameters(ev)`
(an `FFParameterSet`) and `Xisto.active_names(ev)` (the column order of the gradients).

A target on two averages (which a `DerivedTarget` could also express):

```julia
struct DensityDrop{A<:EnsembleAverage} <: AbstractTarget
    hot::A
    cold::A
end

to_kg_per_l(a::EnsembleAverage) = ustrip(u"kg/L", 1.0 * a.unit)

Xisto.target_requirements(t::DensityDrop) = [t.hot, t.cold]
Xisto.target_entries(::DensityDrop) = [(label="density_drop_15to35C", family=:density_drop,
    reference=-0.0051u"kg/L", scale=0.001u"kg/L", weight=1.0)]
Xisto.target_values(t::DensityDrop, ev) =
    [to_kg_per_l(t.hot) * (Xisto.average(ev, t.hot) - Xisto.average(ev, t.cold))]
Xisto.target_gradients(t::DensityDrop, ev) = to_kg_per_l(t.hot) .*
    (Xisto.average_gradient(ev, t.hot) .- Xisto.average_gradient(ev, t.cold))

drop = DensityDrop(EnsembleAverage(water, DensityLogger(1); state="35C"),
                   EnsembleAverage(water, DensityLogger(1); state="15C"))
```

A target on the parameters alone, such as a fit to quantum-chemical energies, needs no
requirements (from `test/target_checks.jl`):

```julia
struct ParameterTarget <: AbstractTarget end
Xisto.target_entries(::ParameterTarget) = [(label="theta_sum", family=:prior,
    reference=1.0u"kJ/mol", scale=0.1u"kJ/mol", weight=1.0)]
Xisto.target_values(::ParameterTarget, ev) = (θ = Xisto.parameters(ev);
    [θ[Xisto.active_names(ev)[1]] + 2θ[Xisto.active_names(ev)[2]]])
Xisto.target_gradients(::ParameterTarget, ev) = [1.0 2.0]
```

Custom targets take part in everything built-in ones do: the default split checks, monitored
targets and the history files.

### A custom loss

A loss is a subtype of [`AbstractLoss`](@ref) with methods of three functions of the
normalised residuals `r` and the effective weights `w` (normalised so that `sum(w) == 1`):

- `Xisto.loss_value(loss, r, w)`: the loss;
- `Xisto.loss_gradient(loss, r, w)`: `∂L/∂r`, a vector of the length of `r`;
- `Xisto.loss_curvature(loss, r, w)`: the Gauss–Newton curvature in `r`, a vector (diagonal)
  or a symmetric positive semidefinite matrix; a loss whose exact curvature is not PSD
  returns a PSD surrogate, such as the IRLS weight `w·ρ'(r)/r`.

A loss that needs to know which entries it is given defines the four-argument forms
`(loss, r, w, entries)` instead, with `entries` a vector of `Xisto.TargetEntry` (label,
family, unit, ensemble, …). Xisto always calls the four-argument form, which by default
drops `entries`. The loss must be additive over families and linear in `w`. The Cauchy loss
of the tests:

```julia
struct CauchyLoss <: AbstractLoss
    c::Float64
end
Xisto.loss_value(l::CauchyLoss, r, w) = sum(w .* l.c^2 .* log1p.((r ./ l.c) .^ 2))
Xisto.loss_gradient(l::CauchyLoss, r, w) = w .* 2r ./ (1 .+ (r ./ l.c) .^ 2)
Xisto.loss_curvature(l::CauchyLoss, r, w) = w .* 2 ./ (1 .+ (r ./ l.c) .^ 2)

problem = RefinementProblem(; ensembles, targets, parameters, loss=CauchyLoss(0.7))
```

### Custom observables

Any function with the logger signature, or a callable struct `<: Function`, is an
observable. Optional methods tell Xisto more about it:

- `Xisto.depends_on_parameters(f) = false`: the observable does not depend on force-field
  parameters; Xisto uses its logged values instead of re-evaluating it.
- `Xisto.uses_neighbors(f) = false`: it does not read its `neighbors` argument, so no
  neighbour list is built for it during the replay.
- `Xisto.depends_on_coordinates(f) = false`: a parameter-independent observable that reads
  only the box (and masses); it is then not re-evaluated when constraint geometry is
  trained.
- `Xisto.observable_gradient(f, sys, neighbors, active_names)`: its derivative in the
  parameters at fixed coordinates, one element per active name, instead of Enzyme's.
- `Xisto.observable_coordinate_gradient(f, sys, neighbors)`: its derivative in the atom
  coordinates, needed only when constraint geometry is trained.
- `Xisto.observable(logger)`: makes a logger type of your own usable as an observable.

`examples/common/properties.jl` defines `DipoleStatistics` with `uses_neighbors` and
hand-written `observable_gradient` and `observable_coordinate_gradient`, and
`VolumeStatistics` with `depends_on_parameters` and `depends_on_coordinates`.

### Charge models and parameter families

A charge model of your own is a subtype of [`ChargeModel`](@ref) with a `select` field and
methods of `Xisto.charge_model_init`, `Xisto.charge_model_eval` and
`Xisto.charge_model_save`; the `ChargeModel` docstring gives their contract, and
`test/fit_parameters_checks.jl` has a small example (`ShiftCharges`). For an interaction
type of your own, `Xisto.parameter_family(::Type{<:MyInteraction}, field) = :my_family`
assigns its parameters a regularisation family, which takes a term from
`RegularizationSettings(terms=Dict(:my_family => RegularizationTerm(...)))`.

## Practical advice

- **Start small.** The examples have a `QUICK_RUN` setting: one short epoch with loose
  readiness, split and ESS thresholds, which checks that a problem builds, samples and
  replays. Its numbers are not results.
- **Units.** Give references and tolerances with units wherever they have one; mismatched
  dimensions are refused when the targets are built. Values are reported in the reference's
  unit.
- **Float types.** The examples simulate in `Float32` (`float_type=Float32` for the force
  field and the systems); the replay re-evaluates frames in `Float64` on CPU copies.
- **Ladders.** Neighbouring states must overlap: the replay's MBAR over the TSS windows
  fails when its overlap graph is disconnected, and the readiness standard error accumulates
  over every gap of a ladder. The examples use windows of four states
  (`Molly.tss_grid_graph((n,); window_size=(4,), periodic=(false,))`) and λ schedules of
  12 states (16 for the cyclodextrin example's guest legs). The water example's comments on its 48-state ladder show how long a ladder can
  take to reach readiness.
- **Readiness.** It uses the `history_forgetting` that every ensemble must have among its TSS
  keywords (see *Stages and replicas*). For its 48-state ladder the water example uses four replicas per
  stage and a readiness of 0.5 kT, because one walker did not reliably reach readiness; the
  adaptive stage's `max_extensions` allows repeated attempts.
- **Tolerances.** The scale is the error you would accept. It also sets the default split
  tolerances and the noise floor of the convergence rule: with a tolerance far below the
  sampling noise of a target, its split checks fail (unless `significance` is set) and the
  fresh loss sits at its noise floor.
- **ESS floors.** MBAR estimates are reliable above a Kish ESS of about 50 (the examples
  cite Messerly et al. 2018); the floors apply to the frames an estimate uses, which with
  the default `test_fraction` is 70 % of the archive.
- **Fluctuation properties.** Their gradients are noisy. `examples/common/properties.jl`
  reports for TIP3P water about 0.34 tolerances of gradient noise per unit Fisher–Rao
  distance for the fluctuation compressibility from a 60 ns ladder, against about 0.1 for a
  secant compressibility from the mean densities of two ensembles (1 and 1000 bar), with
  3–6 ns of the extra ensemble.
- **Barostat.** The examples use Molly's `MonteCarloBarostat` with an attempt every 25
  steps; `examples/common/barostat.jl` explains why the C-rescale barostat inflated the
  fluctuation compressibility there.
- **GPU memory and threads.** A leg placed on a GPU keeps its template systems there for
  the whole run, one system per state, and each epoch samples copies of them; with
  concurrent legs, the legs sharing a GPU are on it at once. The replay runs on the CPU, and
  `recompute_neighbors=false` trades CPU memory for speed. With GPU legs, `md_threads=1`.
- **Monitored targets** need no extra sampling when their ensembles are sampled anyway
  (for instance, other properties of the same temperature ladder); they only add replay
  work.
