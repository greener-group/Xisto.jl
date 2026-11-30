# How a fit works

This page explains what [`refine!`](@ref) does during a fit, and which settings control each
part. It assumes familiarity with molecular dynamics, force fields, free energies and MBAR.
The settings named here are fields of [`ReplayTrustRegion`](@ref) (the algorithm),
[`JumpStep`](@ref) (its `jump` field), [`TSSStage`](@ref) and [`TSSEnsemble`](@ref) (the
sampling of each ensemble), [`RefinementProblem`](@ref) (targets, parameters and loss),
[`SplitValidation`](@ref), [`EquilibrationPolicy`](@ref) and [`ConvergenceRule`](@ref). The
files mentioned are described in [The run directory](outputs.md).

## Vocabulary

- **Leg.** One extended-ensemble simulation: a [`TSSEnsemble`](@ref) over a ladder of
  thermodynamic states (temperatures, pressures, alchemical λ values, …), sampled with
  Times Square Sampling (TSS). The legs of a problem are the named entries of
  `RefinementProblem(; ensembles=(name=ensemble, …))`; their names appear in every history
  file and checkpoint.
- **Epoch.** One round of sampling and optimisation. Epoch `k` samples every leg at the
  parameters of checkpoint `k − 1` and writes checkpoint `k`. Epoch 0 is the starting
  point (`checkpoints/epoch-000`), not a simulation.
- **Archive.** The configurations stored by the production stage of every leg in one
  epoch, with their state, TSS window and sampling weights.
- **A, C, B.** The parameters an epoch sampled (A), the end of its chain of trust-region
  steps on the archive (C), and the point the predict-and-jump step extrapolates to (B).
- **Fresh loss.** The loss of the target values estimated on an epoch's own archive, at
  the parameters that generated it. It needs no reweighting to other parameters and is the
  record of the fit.
- **Replayed loss.** The loss at other parameters, estimated by reweighting an archive. The
  optimiser works with replayed losses; only the next epoch's fresh loss checks them.

## The epoch cycle

```text
           parameters of checkpoint k-1 (A)
                        │
   ┌────────────────────▼──────────────────────────┐
   │ for every leg:                                │
   │   inject parameters, equilibrate              │
   │   adaptive TSS stage(s) until ready           │
   │   production stage (bias frozen) → archive    │
   └────────────────────┬──────────────────────────┘
                        ▼
   evaluate the archive: MBAR over the stored frames,
   validity checks (extend production if needed),
   fresh loss ± jackknife SE, target values
                        │
            pending jump? judge it ──── rejected ──► next epoch samples C of epoch k-1
                        │
                        ▼
   chain of trust-region steps on the training frames,
   checked on held-out frames  → chain end C
                        │
                        ▼
   predict-and-jump: B beyond C, or C
                        │
                        ▼
   commit checkpoint k (parameters B or C), check the stopping rule
                        │
                        ▼
                 epoch k + 1 samples B or C
```

In more detail, epoch `k`

1. injects the parameters of checkpoint `k − 1` into copies of each leg's template systems,
   equilibrates them (`equilibrate!` of the [`TSSEnsemble`](@ref), by default
   [`MinimizeAndSimulate`](@ref)), runs the adaptive TSS stage until its free energies are
   precise enough, then the production stage, which stores the archive;
2. reweights the archive with MBAR to estimate every target, free energy and parameter
   gradient at every state, checks that the archive is valid, and extends production if it
   is not or if a target is too imprecise;
3. records the fresh loss and its block-jackknife standard error (`fresh_losses.csv`);
4. if the previous epoch jumped to B, judges the jump with this fresh loss; a rejected jump
   ends the epoch without a chain, and the next epoch samples the previous chain end C;
5. otherwise runs the replay chain: a sequence of Levenberg–Marquardt trust-region steps on
   the archive, each bounded in Kullback–Leibler divergence within every state, while part
   of the archive is held out to decide which steps count;
6. runs the predict-and-jump step from the chain end C, which proposes a point B further
   along a linear model of the targets, or keeps C;
7. commits checkpoint `k` with the new parameters, and decides whether training continues.

The legs of an epoch are sampled one after the other, or concurrently with the
`leg_devices` keyword of [`refine!`](@ref). Each epoch's random numbers are a function of
`(seed, epoch)` only, so a resumed run samples as the uninterrupted one would.

## Legs, stages and the archive

### The two stages

Each leg is a [`TSSEnsemble`](@ref) with two [`TSSStage`](@ref)s, `adaptive` and
`production`, given in physical time and converted to TSS cycles with the states' common
`dt`, `n_md_steps` and `self_adjustment_steps`.

- **Adaptive stage** (`adaptive`). TSS adapts its free-energy estimates (and its
  visit-control bias). With `carry_bias=true` (the default) it starts from the free
  energies reported by the leg in the previous epoch (stored in the checkpoint as
  `ensemble-<leg>.toml`), so later epochs adapt quickly. `duration` is the length of one
  attempt, `n_replicas` the number of replicas and `max_extensions` the number of further
  attempts allowed when the readiness check (below) fails.
- **Production stage** (`production`). Continues from the end of the accepted adaptive
  attempt with the TSS bias frozen, and stores a frame every `frame_interval` (required for
  production). Because the bias is frozen, the frames come from a fixed, known
  distribution, which is what makes exact reweighting possible. The accuracy of the
  frozen free energies does not matter for correctness; less accurate values only make
  production visit the states less evenly, which the effective sample sizes detect.

The defaults of [`TSSStage`](@ref) are `n_replicas=1`, `frame_interval=nothing`,
`max_extensions=0` and `extension=duration`. The last two matter: with the default
`max_extensions=0` a stage is never repeated or extended. An adaptive stage that is not ready
after its one attempt raises an error for a fitted leg (the run stops and can be resumed) and
makes a leg that only monitored targets read sit out the epoch; an invalid production archive
cannot be extended, so the decision is `stop_rejected` (below): no chain is run and training ends
after that epoch. A leg that misses a TSS window is an error as well, and no precision
extension is ever made (it needs at least two extensions). Real fits set `max_extensions`
on both stages.

### Readiness of the adaptive stage

After each adaptive attempt, the readiness check compares the largest standard error of the
TSS free-energy estimates (from Molly's `tss_free_energy_uncertainties`) with
`readiness_tolerance_kT` (in kT, default 0.5). If it is below, production starts. If not,
or if the uncertainty cannot be computed (status `inconclusive`), another adaptive attempt
of the same `duration` follows, continuing the same TSS state from the end of the previous
attempt, up to `adaptive.max_extensions` extra attempts. `readiness_tolerance_kT = Inf`
turns the check off.

The uncertainty is estimated from the forgetting history of the TSS states, so every
[`TSSEnsemble`](@ref) must be given `history_forgetting=Molly.TSSHistoryForgetting(...)` (a keyword
passed on to Molly's `TSSState`); without it the ensemble cannot be built. The
[guide](guide.md#Stages-and-replicas) shows the keyword.

Each check is a row of `validity_diagnostics.csv` with `phase = adaptive_readiness`. When
the attempts are exhausted, a leg that carries fitted targets raises an error and the run
stops (resume repeats the epoch); a leg that only monitored targets read sits out the
epoch instead (`epoch_events.csv`, event `monitored_leg_skipped`).

### Validity of the archive and production extensions

The archives are evaluated jointly after production, and again after every extension.
In order:

1. **Window coverage.** Every TSS window of a leg must have produced frames, because MBAR
   treats each window as a sampled distribution. A fitted leg that misses a window is
   extended; without extensions left this is an error.
2. **Replay reference.** Xisto checks that the frozen reference reproduces the window
   weights the sampler recorded for every frame. A mismatch is a bug, and it stops the run.
3. **Effective sample sizes.** For every target state of every fitted leg, the Kish ESS
   of the MBAR weights must be at least `min_target_ess`, and the ESS of the pooled
   weights (the ensemble the next production would sample) at least `min_candidate_ess`.
4. **Split-half checks** ([`SplitValidation`](@ref), the `split` of the problem; how to
   declare them is in the [guide](guide.md#Split-checks:-SplitValidation-and-SplitCheck)). Each
   [`SplitCheck`](@ref) is evaluated on the two chronological halves of every replica, and
   the halves must agree within its `tolerance`. The default makes one check per fitted
   target entry, with tolerance `tolerance_scale × scale`. `aggregation = :per_target`
   (default) requires every check to pass; `:family_rms` requires each family's weighted
   RMS of `difference / tolerance` to be at most `threshold`. With `significance = α`, a
   check fails only if its disagreement is also statistically significant, judged from the
   block-jackknife noise of the archive.
5. **Fisher matrix.** The estimated Fisher matrix of each fitted leg must have no
   eigenvalue below `-fisher_min_eigenvalue_tolerance`. This check does not make the
   archive invalid, but an archive that fails it is not *direction-ready*, and no chain is
   run on it.
6. **Target precision** (optional). With `max_target_standard_error` finite (one number,
   or a `NamedTuple` by family), a fitted target whose jackknife standard error exceeds
   that many times its `scale` extends production of the legs it reads.

An evaluation is *valid* when checks 3 and 4 pass. The decision after each evaluation
(column `action` of `validity_diagnostics.csv`, `phase = production_checkpoint`) is:

| Situation | Action |
|:--|:--|
| invalid, extensions left | `extend_production` (reason `evaluation_invalid`): the legs whose own checks failed, or every fitted leg after a failed split check |
| invalid, no extension left | `stop_rejected`: no chain; training ends after this epoch |
| valid but a target too imprecise, at least two extensions left | `extend_production` (reason `target_precision`) |
| valid, validation epoch | `finish_validation` |
| valid, training epoch | `finish_epoch`: the chain runs if the archive is also direction-ready |

Each extension adds `production.extension` of sampling, at most `production.max_extensions`
times per leg. A precision extension never takes a leg's last extension, which stays
available to recover from an invalid evaluation.

The replay/TSS free-energy parity (`parity_diagnostic_*` columns) is recorded for every leg
but decides nothing: on long ladders it is dominated by the noise of the TSS estimates, and
no replayed quantity depends on it. Legs that only monitored targets read are evaluated and
recorded, but never gate, extend or stop an epoch.

### Equilibration detection

With `equilibration_report` set to an [`EquilibrationPolicy`](@ref) (`nothing`, the
default, is off), Xisto estimates for every replica and target family the number of
initial production frames to discard that maximises the effective number of uncorrelated
frames (Chodera's method). It is **report only**: no frame is removed and no decision reads
it. Rows go to `equilibration.csv` (phase `production_data` for each production round,
`checkpoint` for each evaluation). A replica whose cut exceeds `max_fraction` of its frames
is flagged `would_be_not_equilibrated`. The same report warns when the jackknife blocks are
shorter than `min_block_correlation_ratio` statistical inefficiencies.

## Reweighting

### MBAR over the stored frames

In TSS's windowed mode each window ``j`` samples a mixture of its states, with the frozen
window-local free energies and sampling probabilities of production. Xisto treats every
window as one sampled distribution in MBAR, so that the frames are samples from

```math
q_{\mathrm{ref}}(x) = \sum_j N_j \exp\!\left[\hat g_j - u^{\mathrm{mix}}_j(x)\right],
\qquad
u^{\mathrm{mix}}_j(x) = -\ln \sum_{s \in \mathcal{W}_j} \pi_{js}\, e^{f_{js} - u_s(x;\theta_{\mathrm{ref}})},
```

with ``N_j`` the number of frames recorded in window ``j`` and ``\hat g_j`` the MBAR window
free energies, solved once at the sampled parameters. Any state ``s`` of the ladder, at any
parameters ``\theta``, is then reached with self-normalised weights

```math
W_{ns}(\theta) \propto \frac{\exp[-u_s(x_n;\theta)]}{q_{\mathrm{ref}}(x_n)} .
```

Every frame contributes to every state, whichever window produced it. Averages, reduced
free energies and their exact parameter derivatives follow from these weights:

```math
\nabla_\theta \langle O \rangle_s = \langle \nabla_\theta O \rangle_s
  - \operatorname{Cov}_s\!\left[O, \nabla_\theta u_s\right],
\qquad
\nabla_\theta f_s = \langle \nabla_\theta u_s \rangle_s .
```

The per-frame derivatives ``\nabla_\theta u_s`` are computed by reverse-mode automatic
differentiation (Enzyme) of the reduced potential, recomputed from the stored coordinates.
Free energies are reported relative to the first state of each leg. `recompute_neighbors`
chooses whether each frame's neighbour list is rebuilt at every evaluation (`true`, the
default) or built once per epoch and kept in memory (`false`, faster).

### Support

Reweighting is reliable only where the archive supports the new parameters. Xisto measures
support with the Kish effective sample size ``N_{\mathrm{eff}} = 1/\sum_n W_{ns}^2`` of each
target state, and of the pooled weights. On the archive itself these must exceed
`min_target_ess` and `min_candidate_ess`. During the chain they must also keep at least
`min_target_retention` and `min_candidate_retention` of their values at A (the
*retention*), which is what eventually ends the chain.

### Fresh and replayed losses

The **fresh loss** of epoch `k` is the loss of the target values estimated on epoch `k`'s
archive at the parameters of checkpoint `k − 1`, which generated it. It is an honest
estimate of the loss of those parameters: no step has been selected on this archive yet.
It is the data loss only (no regularisation term). Epoch `k`'s row of `fresh_losses.csv`
therefore describes the parameters of checkpoint `k − 1` (column
`evaluated_checkpoint_epoch`).

A **replayed loss** is estimated on an archive at parameters other than those that
generated it: every trial of the chain, and the chain's prediction of the loss at C. The
chain chooses its steps on these estimates, so they are biased towards improvement. The
replay calibration (`replay_calibration.csv`) compares, family by family, the change
predicted by an epoch's chain (or jump) with the change between this fresh loss and the
next one. Persistent drift is reported (`replay_calibration_warning`), never acted on.

### Standard errors

Every standard error in Xisto (target values, fresh loss, family losses, predicted changes,
split-check noise, the jump's gradient covariances) is a **delete-block jackknife**: each
leg's archive is cut into `jackknife_blocks` blocks (default 10) of consecutive frames,
stratified over the replicas, and the estimator, including the MBAR solve, is repeated
without each block. The blocks must be long compared with the correlation time of the
observables; the equilibration report flags blocks that are too short. A replica with fewer
frames than blocks gives no standard error (status `insufficient_frames`).

The fresh loss also has a **noise floor**: the loss at residuals equal to the targets'
standard errors divided by their scales, which statistical noise alone would give. The
convergence rule compares the fresh loss with it.

## Targets, loss and trained parameters

### Targets

A target contributes one or more scalar *entries* to the loss. Each entry has a
`reference` (the experimental value), a `scale` (its tolerance, the unit of its residual),
a `weight` and a `family`.

- [`AverageTarget`](@ref): ensemble averages of an observable (a function, a Molly logger
  or a [`ReducedPotential`](@ref)) in selected states of one leg.
- [`DerivedTarget`](@ref): a function of several [`EnsembleAverage`](@ref)s, possibly of
  different states or legs (density from volume, dielectric constant from dipole
  fluctuations, heat of vaporisation, …); its gradient follows by the chain rule.
- [`FreeEnergyTarget`](@ref): a free energy composed by Molly's `ThermodynamicCycle` from
  free-energy differences between states of the legs (hydration, solvation, binding);
  its gradient is the corresponding combination of ``\langle \nabla_\theta u \rangle``
  differences ([`free_energy_gradient`](@ref)).

Custom targets subtype [`AbstractTarget`](@ref).

### The loss

For entry ``i`` with replayed value ``\hat O_i``, the residual is
``r_i = (\hat O_i - O_i^{\mathrm{ref}})/\mathrm{scale}_i``, and the loss is

```math
\mathcal{L}(\theta) = \sum_i w_i\, \ell(r_i) \;+\; \mathcal{R}(\theta),
\qquad
w_i = \frac{\Omega_f}{\sum_{f'} \Omega_{f'}}\,\frac{v_i}{\sum_{j \in f} v_j}\quad (i \in f),
```

with ``v_i`` the entry's `weight`, ``\Omega_f`` the `family_weights` entry of its family
(1 if not listed) and ``\ell`` the loss of the problem: [`MSELoss`](@ref) (``r^2``, the
default) or [`HuberLoss`](@ref). The normalisation within each family means that a property
tabulated at many points (an RDF) does not outweigh one with a single entry (a hydration
free energy): the family weight alone sets each property's share of the loss. Custom losses
subtype [`AbstractLoss`](@ref).

The `scale` is a tolerance chosen by the user, not a statistical error. It sets how much a
deviation of one unit matters, and also the units in which `max_target_standard_error` and
the default split-check tolerances are expressed.

``\mathcal{R}`` is the regularisation of [`FitParameters`](@ref) (a
[`RegularizationSettings`](@ref) of [`RegularizationTerm`](@ref)s per parameter family, or
`nothing`). It is off by default (`regularization=nothing`). With
`regularization=RegularizationSettings()` it is weak quadratic priors (λ = 0.01) on every family of
trained parameters; the terms are configurable
([Priors](guide.md#Priors:-RegularizationSettings-and-RegularizationTerm)). When on, it anchors the trained parameters to their reference values, which are the
force field's values of the problem even when the run starts from `initial_parameters`
(stored in each checkpoint as `regularization_reference.csv`). It enters the chain's loss
and gradient, not the fresh loss.

### Monitored targets

Targets passed as `monitored` to [`RefinementProblem`](@ref) are evaluated and recorded on
every valid evaluation (`target_values.csv` and `fresh_family_losses.csv` with
`monitored = true`), but never fitted: they enter no loss, gradient, chain, split check or
validity gate. Their families must differ from the fitted ones: a family is either fitted or
monitored. A leg that only monitored targets read is sampled for them alone and never stops or
extends an epoch (it sits out an epoch whose readiness or window coverage it fails). How to
declare them is in the [guide](guide.md#Monitored-targets).

### Trained parameters

[`FitParameters`](@ref) selects the trained parameters by Molly name or `Regex`:

- `bounds` maps each selected non-charge parameter to a bound, either relative (`r`: the
  interval ``(1 \pm r)\theta``, re-centred on the current value every epoch) or absolute
  (`(lower, upper)`, fixed for the run). The optimiser works in unbounded *latent*
  coordinates mapped to the interval by a sigmoid; `optimizer_parameters.csv` records both.
- `charges` is a [`ChargeModel`](@ref): [`FixedCharges`](@ref) (the default; charges are
  not trained) or [`QEqCharges`](@ref), which trains per-type electronegativity and
  hardness coefficients of a charge-equilibration model that conserves each molecule's net
  charge. Charges are never trained directly.

A parameter absent from a leg contributes nothing there; legs share parameters by name.

## The trust region and the replay chain

### Measuring a step by the change of the ensemble

Parameters have different units and sensitivities, so Xisto measures a step ``\delta`` by
the change it causes in the sampled distributions. To second order, the Kullback–Leibler
divergence within state ``s`` is

```math
\mathrm{KL}_s(\delta) \approx \tfrac12\, \delta^\top F_s\, \delta,
\qquad
F_s = \operatorname{Cov}_s\!\left[\nabla_\theta u_s(x;\theta)\right],
```

with ``F_s`` the Fisher information of state ``s``, estimated by reweighting. The bound
applies to **every target state of every fitted leg**: the step's KL is the maximum over
these states (the *conditional* KL, columns `conditional_maximum_kl`, `limiting_kl_leg`
and `limiting_kl_state` of `optimizer_events.csv`). The Fisher–Rao distance
``\Delta s = \sqrt{2\,\mathrm{KL}}`` is how the jump step reports distances.

### The Levenberg–Marquardt step

Each proposal of the chain is the Levenberg–Marquardt step

```math
\delta(\mu) = -(G + \mu D)^{-1} g ,
```

with ``g`` the gradient of the loss (with its regularisation), ``G`` the Gauss–Newton matrix of
the data loss (from the target gradients and the loss's curvature) and ``D`` a damping metric
built from the state-averaged Fisher matrix (target states weighted by their TSS target
probabilities, legs equally). When the Gauss–Newton step (``\mu \approx 0``) exceeds the
bound, ``\mu`` is chosen by bisection so that the largest per-state KL, measured with the
undamped ``F_s``, equals `kl_target`. The step therefore does not depend on the overall
scale of the loss, and there is no learning rate. Settings:

- `kl_target` (default `1e-2`): the KL bound per step, per state.
- `fisher_damping`: `nothing` (default) uses the Jacobi-preconditioned Fisher matrix
  restricted to its eigenmodes above `eig_floor`; a positive number ``\gamma`` applies a smooth
  Tikhonov filter instead, which damps poorly determined directions in proportion to
  ``\gamma^2/\lambda`` (`optimizer_eigenvalues.csv` records the modes and their gains).
- `max_step_norm` (default `Inf`): an optional cap on the latent step norm.
- Expert numerics: `fisher_regularization`, `jacobi_epsilon`, `max_loss_increase`,
  `min_step_norm`.

### The chain of steps

The chain repeats proposals on one archive, at most `max_proposals` (default 16). Each
proposal is first scaled to `kl_interior_fraction × kl_target` (default 0.995), leaving a
margin, and then tried along a backtracking line search of at most `line_search_trials`
trials (default 3), down to `min_line_search_scale`. A trial is accepted when

1. the KL actually measured by replay between the current and trial MBAR weights
   (``\sum_n W'_{ns}\ln(W'_{ns}/W_{ns})``) is at most `kl_target` in every target state;
2. every ESS passes its floor (`min_target_ess`, `min_candidate_ess`) and keeps its
   retention (`min_target_retention`, `min_candidate_retention`) relative to A;
3. the replayed loss does not increase (by more than `max_loss_increase`, default 0).

A failing trial is shortened, by half or by the factor that the measured KL or retention
suggests. After every accepted step the targets, gradients and Fisher matrices are
recomputed at the new point by reweighting the same frames. Because the retention is
measured from A, it bounds how far the whole chain can move from the sampled parameters,
whatever ends it.

### The held-out split

Choosing steps on the same frames that estimate the loss inflates the predicted gains,
particularly of fluctuation properties. Before the chain starts, `test_fraction` (default
0.3) of each archive's `jackknife_blocks` blocks are held out as test frames: whole blocks,
spread evenly over the archive, placed anew each epoch from the run's seed
(`epoch_events.csv`, event `replay_test_split`). The gradients, Fisher matrices, KL and the
trial checks above use only the remaining training frames. The test frames decide which
steps count, through `test_patience`:

- `test_patience = k > 0` (default 2, *best prefix*): the chain runs on the training
  frames and evaluates the loss on the test frames after every accepted step. It stops
  after `k` consecutive steps without a new lowest test loss, and returns the prefix of
  steps with the lowest test loss among those whose test-frame ESS passes the floors
  (scaled by the ratio of test to training blocks). If no step lowers it, C is A.
- `test_patience = 0`: every trial must also lower the test loss; the chain stops at the
  first proposal none of whose trials does.

`test_fraction = 0` turns the split off. A leg too short for the blocks, or whose subsets
miss a TSS window, keeps its whole archive in the training frames (with a warning). With a
split, the chain's prediction of the loss change, used by the convergence rule and the
replay calibration, is the test frames' prediction.

The reason a chain stopped is the `stop_reason` of its `chain_finished` row in
`optimizer_events.csv` (and of [`EpochRecord`](@ref)):

| `stop_reason` | Meaning |
|:--|:--|
| `max_replay_proposals` | `max_proposals` steps were accepted |
| `test_patience_exhausted` | `test_patience` steps in a row without a new lowest test loss |
| `support_boundary` | no trial kept the ESS floors or retention: the archive's support is exhausted |
| `no_descent` | the replayed loss rose at every trial scale |
| `line_search_too_small` | the line search ran out of trials or scale for another reason (e.g. the measured KL) |
| `test_loss_not_improved`, `test_support_boundary` | with `test_patience = 0`, no trial lowered the test loss, or its test ESS failed |
| `step_too_small` | the step norm fell below `min_step_norm` |
| `fisher_degenerate` | no Fisher eigenmode was kept, or the step was not finite |

### Epochs without a step

If a chain keeps no step (none accepted, or the start as its best prefix), the epoch keeps
its parameters and the next epoch samples them afresh (`epoch_events.csv`,
`no_step_resample`); no jump is taken after it. At most `max_no_step_epochs` (default 2)
such epochs may follow each other; one more ends training (`no_step_limit`).

## The predict-and-jump step

### Why

The chain ends where reweighting loses support, typically at a Fisher–Rao distance
``\Delta s`` of about 1 to 1.5 from A, however smooth the loss. That limit concerns the
variance of reweighted estimates, not the accuracy of a model of the targets: the target
gradients at A need no reweighting to other parameters, and a first-order model built from
them often remains accurate further, particularly for low-noise targets. After the chain,
the predict-and-jump step proposes a point B beyond C along this model, and the next epoch
samples at B instead of C. The archive cannot check B; the next epoch does. The step is
part of every [`ReplayTrustRegion`](@ref) (its `jump` field) and cannot be switched off.

### The default rule: `rule = :expected_loss`

The default `jump` of [`ReplayTrustRegion`](@ref) is `JumpStep(rule=:expected_loss)`.
(A `JumpStep` constructed on its own has another default `rule`: see
[`ReplayTrustRegion`](@ref) in the [guide](guide.md#ReplayTrustRegion).)

With `:expected_loss`, B minimises the expected loss of a linear model of every fitted
target around A, including the noise of its gradient:

```math
\delta_B(R) = \arg\min_\delta \sum_i w_i\left[(r_i + J_i\delta)^2
   + \kappa_{f(i)}^2\, \delta^\top \Sigma_i\, \delta\right] + \mathcal{R}
\quad\text{subject to}\quad \Delta s(A, A+\delta) \le R ,
```

with ``J_i`` the scaled gradient of target ``i`` on the training frames, ``\Sigma_i`` its
jackknife covariance (shrunk towards its diagonal) and ``\kappa_f`` a per-family multiplier
of that noise. The noise term shortens the jump when the targets are noisy and steers it
along directions the archive determines well. B starts from C, so the chain's verified
progress is kept, and the radius ``R`` grows geometrically from `min_radius` beyond C until
the solution stops reaching it or the score has fallen at two radii in a row; there is no
largest radius.

Each candidate B, and C, is scored by its expected realised gain ``G\,(1 - s)``, with ``G``
the gain predicted on A's fresh target values and ``s = \beta + \gamma\,\Delta s`` (taken
one standard deviation above its estimate) the expected *shortfall* fraction that a linear
model misses. B replaces C only if all of these hold:

- its score exceeds C's;
- the model predicts a loss decrease on A's fresh target values;
- the model agrees with the archive where both can be compared: from A to C, the target
  changes reweighted on the held-out frames match the model's (median `|z|` at most 2);
- the step's physical and latent distances agree within 25 % (a parameter near its bound
  shortens the physical step); otherwise the step beyond C is halved, at most four times.

Otherwise the next epoch samples C (`decision = take_chain_end`, with its `reason`, in
`jump_steps.csv`).

### Judgement in the next epoch

The epoch that samples at B judges the jump with its fresh loss ``L_B``, against the fresh
loss ``L_A`` of the epoch that jumped and the model's prediction:

```math
\rho = \frac{L_A - L_B}{L_A - L_{\mathrm{pred}}(B)} .
```

The jump is **rejected** if ``L_B > L_A + 2\,\mathrm{SE}(L_A - L_B)`` or if the archive at
B is invalid. That epoch then runs no chain, and the following epoch samples at C, so a
failed jump costs one epoch (`epoch_events.csv`, `jump_rejected`). Otherwise the epoch
continues from B as from any sampled point. With `:expected_loss`, ρ is recorded only.

### What the step learns

With `:expected_loss`, the quantities that decide how far the model is trusted are learnt
from the run itself and kept in the checkpoints:

- the shortfall coefficients β and γ, updated after every judged jump from the gain it
  actually realised; their priors are `shortfall_linear ± shortfall_linear_sd` and
  `shortfall_distance ± shortfall_distance_sd` (per unit ``\Delta s``);
- the noise multipliers ``\kappa_f``, which start at `kappa[f]` (1 by default), are updated
  with `learn_kappa = true` (the default) from every judged jump and, at half weight, from
  the held-out comparison at C of every epoch; `kappa_prior_strength` sets the weight of
  the starting value;
- per-family curvature weights ``\lambda_f \in [0, 1]``, which add a measured second-order
  correction to a target's predicted change once at least two jumps were judged and the
  correction has proved predictive.

`jump_steps.csv` records the learnt state after each update (`kappa`, `curvature`,
`shortfall_linear`, `shortfall_distance` and their SDs).

### The threshold rule

`rule = :threshold` is the simpler alternative. Families whose signal-to-noise ratio along
the step is at least `snr_threshold` steer B; the others are guarded, their changes beyond
C held within `guard_margin` times their noise. The radius starts at `initial_radius`, is
doubled after a judged jump with ``\rho > 0.75`` (up to `max_radius`) and halved after one
with ``\rho < 0.25`` (down to `min_radius`).

### When no jump is taken

No jump is taken after an epoch that resampled without a step
(`reason = after_no_step_resample`), after a chain that kept no step
(`chain_kept_no_step`), or in the last training epoch (`last_training_epoch`, since no later
epoch would judge it). If training ends on an unjudged B anyway (the convergence rule, or a
resume that stops training), the run's result and its validation epochs use C
(`epoch_events.csv`, `jump_unjudged`).

## Stopping and validation

### When training stops

Training epochs run until one of these:

- `n_epochs` training epochs (a keyword of [`refine!`](@ref)) have run;
- an evaluation is invalid after all production extensions (`stop_rejected`), or valid
  but not direction-ready (Fisher check);
- more than `max_no_step_epochs` epochs in a row keep no step (`no_step_limit`);
- the [`ConvergenceRule`](@ref), if one is passed as `convergence`, finds that training has
  converged.

A fitted leg that exhausts its adaptive attempts, or still misses a TSS window after every
extension, raises an error instead; the run can be resumed.

### The convergence rule

`ConvergenceRule(; patience=2, significance=1.0)` counts an epoch as *stalled* when any of
these holds, with `z = significance` and ``L \pm \sigma`` its fresh loss:

- `noise_floor`: ``L - N \le z\sigma``, with ``N`` the noise floor: the fresh loss cannot be
  told from the noise of its own estimate;
- `no_significant_improvement`: over the last `patience + 1` training epochs, the slope
  ``b`` of the inverse-variance weighted line through their fresh losses is not
  significantly negative (``-b \le z\,\mathrm{SE}(b)``);
- `no_significant_prediction`: the epoch's chain (or its jump, if it jumped) predicts a
  loss decrease no larger than ``z`` times the standard error of that prediction.

Training stops after `patience` consecutive stalled epochs (`epoch_events.csv`,
`training_converged`). The rule reads only `convergence.csv`, so a resumed run takes the
same decision. Without a rule (`convergence = nothing`, the default), `convergence.csv`
still records the evidence and what the default rule would decide
(`decision = report_only`).

### Validation epochs

After training, `n_validation_epochs` (default 1) validation epochs sample the final
parameters and evaluate every target without optimising. Their fresh losses and target
values are the numbers to report for the fit. Production extensions for invalid
evaluations or imprecise targets apply as in training. The `validation` keyword of
[`refine!`](@ref) can give them their own `build_problem` (for example with longer stages)
and `algorithm`; the validation problem may differ from the training one only in its ensembles'
stage settings and its split-check tolerances, which `refine!` checks when the run starts.

### The result

The result of a fit ([`RefinementResult`](@ref)`.parameters`, `checkpoints/final.toml`) is
the parameters of the **last training epoch**, or its chain end C if that epoch jumped to a
B that no epoch judged. The checkpoint with the lowest fresh loss (`best.toml`,
`best_parameters`) is kept as a diagnostic only: the minimum of several noisy losses is
biased low, so selecting it would select on noise.

With `n_epochs = 0`, nothing is trained and the validation epochs evaluate the starting
parameters.

## Resuming a run

`refine!(...; resume=true)` continues a run directory after its latest committed checkpoint
(`checkpoints/latest.toml`). Every epoch ends by committing its checkpoint atomically, so an
interrupted run loses at most the epoch in progress. On resume:

1. The run lock (`.supervisor.lock`) is taken; a lock left by a dead process on the same
   host is removed. Temporary files and checkpoints of the interrupted process
   (`*.tmp-<pid>`) are removed.
2. The history schema, and the latest checkpoint's schema, seed, legs, state counts,
   parameter names and loss are checked against the problem; any mismatch refuses the
   resume before anything is written.
3. Changed algorithm settings, epoch counts, the convergence rule and problem settings are
   allowed, and appended to `metadata.toml` as a `[[changes]]` entry with the epoch from
   which they apply.
4. History rows written by the interrupted epoch (rows of epochs after the latest
   checkpoint) are removed, and that epoch runs again with the same random numbers.
5. The run continues with what the checkpoint carries: parameters, each leg's TSS free
   energies, the charge-model state, the regularisation reference, the jump radius, a
   pending jump (B with its fallback C) and the learnt jump state. The replay calibration
   and the convergence evidence are read back from their CSV files.

A run whose last checkpoint is a validation epoch only completes its remaining validation
epochs; its training is over. Before any validation epoch has been committed, a run whose
training stopped at `n_epochs` trains on when resumed with a larger `n_epochs`, and one
stopped by the convergence rule trains on if the rule it is resumed with no longer finds
convergence; a run whose training ended on an invalid archive or on the no-step limit does
not. Resuming with `n_epochs` at or below the last training epoch ends training there: the
validation epochs follow at once, and later resumes keep that end (this is what the
examples' `--stop-training` flag does, by passing `n_epochs = 0`).
