# The run directory

[`refine!`](@ref) writes everything about a fit into its `run_dir`: the settings, a
checkpoint per epoch and a set of history tables. Everything is plain TOML and CSV, written
with the standard library, so a run can be inspected with any tool and read back without
Xisto. This page first shows how to monitor a fit, read its result, and stop and resume it,
then lists every file and what its rows and key columns mean, for reference. The method behind
the columns is described in [How a fit works](concepts.md).

## Layout

```text
run_dir/
├── metadata.toml                 settings of the run, and changes made on resume
├── history_schema.csv            history schema of each refine! call
├── .supervisor.lock              present while a refine! call works on the directory
├── fresh_losses.csv              ┐
├── fresh_family_losses.csv       │ losses and targets
├── target_values.csv             │
├── convergence.csv               │
├── replay_calibration.csv        ┘
├── validity_diagnostics.csv      ┐
├── split_diagnostics.csv         │ sampling and archive checks
├── equilibration.csv             │ (only with an equilibration report)
├── archive_reachability.csv      │
├── identifiability.csv           ┘
├── optimizer_controls.csv        ┐
├── optimizer_events.csv          │
├── optimizer_parameters.csv      │ replay chain and jump step
├── optimizer_targets.csv         │
├── optimizer_monitoring.csv      │
├── optimizer_eigenvalues.csv     │
├── jump_steps.csv                ┘
├── epoch_events.csv              ┐ run bookkeeping
├── memory.csv                    ┘
└── checkpoints/
    ├── latest.toml               the latest committed checkpoint
    ├── best.toml                 the checkpoint with the lowest fresh loss (diagnostic)
    ├── final.toml                the result, written when refine! returns
    ├── epoch-000/                the starting parameters
    ├── epoch-001/
    └── …
```

A fresh run needs `run_dir` to be absent or empty. A history file appears when its first
row is written, so some are missing until the event they record has happened (for example
`jump_steps.csv` before the first jump step, `equilibration.csv` without an
[`EquilibrationPolicy`](@ref)).

## Monitoring a fit

`refine!` logs its progress to the terminal: each adaptive readiness check and production
evaluation, each line-search trial with its loss, KL and ESS, the end of each chain, the
jump step, and the convergence decision. Redirect the output to a file for long runs. The
files, which are updated as the run goes, give the same information in more detail:

- `fresh_losses.csv` (and `fresh_family_losses.csv`): is the fresh loss falling, by more
  than its standard error? This is the measure of progress; the replayed losses in the
  optimiser files are biased towards improvement.
- `convergence.csv`: which stalling tests fire, and how many epochs in a row.
- `validity_diagnostics.csv`: whether the adaptive stages reach readiness at the first
  attempt and whether production needs extensions; repeated extensions or failed ESS or
  split checks mean the stages are too short for the current parameters.
- `optimizer_events.csv` (`chain_finished` rows): how many steps each chain kept and why it
  stopped.
- `jump_steps.csv`: how far each jump went, and whether the next epoch accepted it.
- `replay_calibration.csv` and `epoch_events.csv`: warnings and unusual events.
- `target_values.csv`: the individual targets against their references.

This snippet prints the fresh losses with only the standard library:

```julia
using DelimitedFiles

run_dir = "path/to/run_dir"
cells, header = readdlm(joinpath(run_dir, "fresh_losses.csv"), ','; header=true)
column(name) = cells[:, findfirst(==(name), vec(header))]
for (k, from, L, σ, status) in zip(column("epoch"), column("evaluated_checkpoint_epoch"),
                                   column("loss"), column("standard_error"),
                                   column("status"))
    println("epoch ", k, " (parameters of checkpoint ", from, "): ",
            L, " ± ", σ, " [", status, "]")
end
```

Any CSV reader works as well; in `jump_steps.csv`, split the per-family cells on `;` and
`=`.

## Reading the result

[`refine!`](@ref) returns a [`Xisto.RefinementResult`](@ref): `run_dir`, the
[`Xisto.EpochRecord`](@ref)s of the epochs this call ran, `parameters` (the result, an
[`FFParameterSet`](@ref) with every parameter of every leg), and the diagnostic
`best_epoch`, `best_parameters` and `best_loss`. The same result is on disk:
`checkpoints/final.toml` names the checkpoint and file that hold it.

```julia
using DelimitedFiles, TOML

final = TOML.parsefile(joinpath(run_dir, "checkpoints", "final.toml"))
table = readdlm(joinpath(run_dir, "checkpoints", final["path"], final["parameters"]), ',';
                header=true)[1]
parameters = Dict(String(row[1]) => Float64(row[2]) for row in eachrow(table))
```

The numbers to report for a fit are those of its validation epochs, the last epochs in
`fresh_losses.csv` and `target_values.csv`, whose `evaluated_checkpoint_epoch` is the last
training epoch. Their parameters are the result's, sampled afresh (and possibly with longer
stages, through the `validation` keyword of `refine!`).

## Stopping and resuming a run

**Resuming.** Call `refine!` again with the same `build_problem`, `run_dir` and `seed`, and
`resume=true`. What is checked, what may change and whether training goes on are described in
[Resuming a run](concepts.md#Resuming-a-run). In the files: the partial history rows and
temporary files (`epoch-NNN.tmp-<pid>`) of an epoch interrupted before its commit are removed
before it runs again; changed settings are appended to `metadata.toml` (`[[changes]]`) and apply
from the next epoch; and `final.toml` is removed when a resumed run trains further.

**Stopping.** There is no stop command: stop the process. Everything up to the latest
committed checkpoint is kept, and only the epoch in progress is lost. To end training
early but still run the validation epochs, resume with `n_epochs` at or below the last
completed training epoch (the examples' `--stop-training` passes `n_epochs = 0`); the
reduced `n_epochs` is recorded in `metadata.toml`.

**Starting from a previous result.** A new run can start from another run's parameters
with the `initial_parameters` keyword of `refine!` (in a new, empty `run_dir`); the
regularisation still refers to the force field's values.

## Conventions

- **Epoch numbers.** Training epochs are numbered from 1; validation epochs continue the
  numbering. Epoch `k` samples the parameters of checkpoint `k − 1` and writes checkpoint
  `k`. In most tables the first column is `epoch`.
- **Cells.** An empty cell means *not applicable* (a column that does not concern the row).
  Floats are written in full precision, non-finite values as `NaN`, `Inf` or `-Inf`, and
  booleans as `true`/`false`. A cell containing a comma or a quote is quoted, as in standard
  CSV. In `jump_steps.csv`, per-family values are joined as `family=value` pairs separated
  by `;`.
- **Appending.** Rows are appended while an epoch runs. On resume, the rows of an epoch that
  was interrupted before its checkpoint was committed are removed, and that epoch runs
  again.
- **Schema.** The headers belong to a history schema, whose version is recorded in
  `history_schema.csv`. Resuming into a directory written with another schema is refused.
- **Legs and states.** Legs are the names of the problem's ensembles
  (`RefinementProblem(; ensembles=(name=…,))`); states are given by their `ThermoState`
  names or indices.

## metadata.toml

Written once by a fresh run, then appended to on resume. Its tables are:

- top-level: `schema_version`, `checkpoint_schema_version`, `history_schema_version`,
  `xisto_version`, and `[molly]` (its version and, when the manifest records them, its
  `repo-url`, `repo-rev` and `git-tree-sha1`);
- `[run]`: `seed`, `n_epochs`, `n_validation_epochs`, the `loss`, the `convergence` rule
  (`none` without one) and `initial_parameters` (`force field`, or where the given starting
  values came from);
- `[algorithm]`: every field of the [`ReplayTrustRegion`](@ref), including the full
  [`JumpStep`](@ref);
- `[problem]`: every resolved setting of the [`RefinementProblem`](@ref): per leg its type,
  states (names, temperatures, pressures), stage settings and their conversion to cycles,
  TSS keywords, equilibration hook and loggers; every target and monitored target entry
  (label, family, leg, state, reference, scale, weight, unit); the family weights; the
  split checks; the trained parameters (bounds, charge model, regularisation, trained and
  latent names per leg); and the structural identifiability report;
- `[validation]`: the validation `algorithm` and `problem`, when `refine!` was given a
  `validation` keyword;
- `[[changes]]`: one entry per resume that changed something, with the `epoch` from which
  the change applies and the changed `algorithm`, `run` and `problem` values.

The settings in effect at an epoch are the original ones updated by every `[[changes]]`
entry up to that epoch.

## Checkpoints

### checkpoints/epoch-NNN/

Each epoch ends by writing its checkpoint into a temporary directory
(`epoch-NNN.tmp-<pid>`) and renaming it, then pointing `latest.toml` at it. A checkpoint
holds what the next epoch needs:

| File | Contents |
|:--|:--|
| `checkpoint.toml` | The header: `epoch`, `evaluated_epoch` (the checkpoint whose parameters this epoch sampled), `validation` and `validation_index` (0 for training), `continue_training`, `no_step_epochs` (consecutive epochs whose chain kept no step), `seed`, the `loss`, the legs (`ensembles`) and their `state_counts`, `parameter_names`, `active_names` (trained) and `latent_names`, versions, and two optional tables: `[calibration]` (this epoch's fresh family losses and its chain's predicted ones, for the next epoch's replay-calibration row) and `[jump]` (the jump radius, a `[jump.pending]` jump awaiting judgement, and the jump step's learnt state `[jump.learning]`). |
| `parameters.csv` | `name,value`: every parameter of every leg (trained or not), the values the next epoch samples. These are B when the epoch jumped. |
| `regularization_reference.csv` | `name,value`: the reference values of the trained parameters for the regularisation (the problem's own force-field values). In `epoch-000` only when the run started from `initial_parameters`. |
| `ensemble-<leg>.toml` | Per leg: `state_names` and `bias_kT`, the TSS free energies (relative to the first state) that the next epoch's adaptive stage starts from. Absent from `epoch-000`. |
| `charge_model.toml` | The charge model's state per leg, for a charge model that has one (e.g. [`QEqCharges`](@ref)). |
| `jump_fallback_parameters.csv` | Only while the parameters are a jump's B awaiting judgement: the chain end C, which the run falls back to if the jump is rejected, or uses as its result if training ends before the jump is judged. |
| `jump_fallback_charge_model.toml` | The charge-model state at C, with the above. |
| `jump_pending_targets.csv` | With the above, per fitted target entry (`label`): the fresh value and standard error at A (`value_start`, `se_start`), the model's predicted change at B and its standard error (`predicted_change`, `predicted_se`), and the curvature correction in that change before and after the family's learnt weight (`curvature_change`, `curvature_applied`). |

`epoch-000` holds the starting parameters (the force field's, or `initial_parameters`).
Validation epochs write checkpoints too, with `validation_index > 0` and the parameters
they evaluated.

### latest.toml, best.toml and final.toml

- `latest.toml`: `epoch` and `path` of the latest committed checkpoint. A resume continues
  from it.
- `best.toml`: the checkpoint whose parameters had the lowest fresh loss in a training
  epoch with an accepted evaluation: `epoch` and `path` of that checkpoint, its `loss`, and
  `evaluated_in_epoch` (the epoch whose archive measured it, normally `epoch + 1`). This is
  a diagnostic, not the result: the lowest of several noisy losses is biased low.
- `final.toml`: the result of the run, written when `refine!` returns: `epoch` and `path`
  of the last training epoch's checkpoint, and `parameters`, the file in it that holds the
  result (`parameters.csv`, or `jump_fallback_parameters.csv` when training ended on an
  unjudged jump). It is removed when a resumed run trains further.

## Losses and targets

### fresh_losses.csv

One row per epoch, training and validation: the loss of the parameters of checkpoint
`evaluated_checkpoint_epoch`, estimated on this epoch's archive. This is the main record of
a fit.

| Column | Meaning |
|:--|:--|
| `epoch` | The epoch that sampled the archive. |
| `evaluated_checkpoint_epoch` | The checkpoint whose parameters were sampled (`epoch − 1` in training). |
| `loss`, `standard_error` | The fresh (data) loss and its delete-block jackknife standard error. |
| `n_blocks`, `requested_n_blocks` | Jackknife blocks used, and requested (`jackknife_blocks`). |
| `status` | `estimated`; `evaluation_invalid` (the archive failed its checks after every extension; the loss is `Inf`); or why there is no standard error (`insufficient_frames`, `delete_block_missing_window`, `non_finite_replicate`). |

### fresh_family_losses.csv

The same per target family: one row per family and epoch, with `loss` and
`standard_error`. The rows with `monitored = false` are the fitted families and sum to the
fresh loss; the rows with `monitored = true` are the families of monitored targets, combined
among themselves, and are not part of the loss. Rows are written only for valid
evaluations.

### target_values.csv

One row per target entry per valid evaluation: the estimated values, which are what a fit
reports.

| Column | Meaning |
|:--|:--|
| `epoch`, `attempt` | The epoch and the number of production extensions before this evaluation (0 for the first). Each extension of an epoch adds a new set of rows; the last `attempt` of an epoch is the one its fresh loss uses. |
| `phase` | Always `checkpoint`. |
| `ensemble`, `label`, `family`, `state` | The entry: its leg (empty for an entry that reads several), label, family and state name. |
| `value`, `reference`, `scale`, `unit` | The estimate, the reference and the scale (tolerance), in `unit`. |
| `standard_error` | The entry's delete-block jackknife standard error. |
| `residual` | `(value − reference) / scale`. |
| `monitored` | `true` for monitored targets. |

### convergence.csv

One row per training epoch: the evidence of the [`ConvergenceRule`](@ref) and its decision.
`loss`, `standard_error` and `status` are the fresh loss (`status = jump_rejected` marks the
fresh loss of a rejected jump's B, which gives no evidence). `noise_floor` is the loss that
the targets' own standard errors would give. `trend_first_epoch`, `trend_epochs`,
`improvement` and `improvement_se` describe the weighted slope of the last fresh losses
(`improvement` is minus the slope per epoch). `predicted_change` and `predicted_change_se`
are the chain's (or the jump's) predicted loss change. The three tests are
`noise_floor_reached`, `no_significant_improvement` and `no_significant_prediction`;
`stalled` is true when any of them is, and `stalled_epochs` counts consecutive stalled
epochs. `patience`, `significance` and `decision` (`continue`, `stop_training`, or
`report_only` when `refine!` was given no rule, in which case the default rule is applied
for the record) complete the row.

### replay_calibration.csv

Report only: how well the previous epoch's prediction matched what the next fresh loss
found, per fitted family. A row of epoch `k` compares the change predicted at the end of
epoch `k − 1` (its chain's prediction, or its jump model's if it jumped;
`predicted_initial`, `predicted_final`, `predicted_change`, `change_se`) with the realised
change between the fresh losses of epochs `k − 1` and `k` (`fresh_parent`,
`fresh_candidate`, their SEs, `realised_change`). `error` is realised minus predicted,
`error_se` its standard error and `z` their ratio. `cumulative_error`, `cumulative_se`,
`cumulative_z` and `same_sign_streak` track drift over the run; `warning` is set when
`|cumulative_z| > 3` or four errors in a row with `|z| > 1` share a sign (also an
`epoch_events.csv` row `replay_calibration_warning`). Rows are written only when both fresh
losses were estimated.

## Sampling and archive checks

### validity_diagnostics.csv

One row per adaptive readiness check and one per leg per production evaluation.

- `phase = adaptive_readiness`: `leg`, `attempt` (the adaptive attempt, from 1), `status`
  (`accepted` or `inconclusive`), `action` (`start_production`, `extend_adaptive`,
  `adaptive_extensions_exhausted`), `max_tss_standard_error_kbt` (the largest TSS
  free-energy standard error) against `max_tss_standard_error_threshold_kbt`
  (`readiness_tolerance_kT`).
- `phase = production_checkpoint`: `frozen_extension` (the number of production extensions
  so far) and `attempt` (`frozen_extension + 1`); `status` (`accepted` or `rejected`, the
  evaluation as a whole) and `action` with `decision_reason` (`finish_epoch`,
  `finish_validation`, `extend_production`, `stop_rejected`; reasons `optimise`,
  `validation`, `evaluation_invalid`, `target_precision`); the leg's ESS check
  (`ess_accepted`, `ess_reason`, `min_target_ess`, `candidate_ess`, `max_weight`); its
  Fisher check (`fisher_accepted`, `fisher_min_eigenvalue`, `fisher_max_eigenvalue`,
  `fisher_condition_estimate`); the split checks (`split_accepted`, `split_reason`); the
  evaluation's `evaluation_valid`, `evaluation_accepted`, `direction_ready` and
  `archive_classification` (`ready` or `not_evaluated`).
- Report only: `reference_max_log_weight_difference_kbt` and `reference_tolerance_kbt`
  (the replay reference's consistency with the recorded window weights; a larger
  difference stops the run as a bug), and the `parity_diagnostic_*` columns (replay
  against TSS free energies, with a jackknife SE and upper bound), which decide nothing.

`ess_reason` is `sufficient_ess`, or the failed floors joined by `_and_` (`low_target_ess`,
`target_ess_retention`, `low_candidate_ess`, `candidate_ess_retention`).

### split_diagnostics.csv

The split-half checks of every evaluation (`epoch`, `attempt` as in `target_values.csv`).
Rows with `scope = target` are single checks: `label`, `family`, the values on the two
halves (`first_value`, `second_value`), `difference`, `tolerance`,
`normalized_difference` (difference over tolerance), and with a `significance` the
jackknife `difference_standard_error` and `noise_threshold` (the normalised difference that
noise alone can explain); `accepted` is set with `aggregation = :per_target`. Rows with
`scope = family` (with `aggregation = :family_rms`) give each family's `score` against
`threshold` and `noise_threshold`. A `scope = summary` row is written when there are no
check rows, with the reason in `label` (for example `insufficient_split_frames`).

### equilibration.csv

Only with `equilibration_report` set; report only, no frame is removed. One row per
replica and series per evaluation: `phase` (`production_data` for each production round,
`checkpoint` for each evaluation), `leg`, `replica`, `series` and `series_type` (a target
family's weighted series, or the reduced potential), `n_frames`, the cut `t0_frames`
(`t0_ns` in time) and its `fraction` of the frames, the statistical inefficiencies
(`g_full`, `g_kept`, `g_late`), the effective sample sizes without and with the cut
(`neff_0`, `neff_t0`, `neff_gain`), `material` (whether the cut raises the effective size
by more than `delta`), `controls_cut` (whether this series sets the replica's cut),
`replica_t0`, `would_be_not_equilibrated` (the cut exceeds `max_fraction`) and
`block_to_g_ratio` (jackknife block length over statistical inefficiency).

### archive_reachability.csv

Report only, on direction-ready evaluations: for each target family (`scope`) and all
together (`combined`), `reachability_fraction`, the share of the scaled residuals that a
linearised parameter change could remove; `low_reachability` flags values below
`minimum_fraction`. `gates_optimisation` is always `false`.

### identifiability.csv

Report only, written once from the run's first valid evaluation. Per fitted leg
(`ensemble`), the Fisher matrix's `fisher_n_parameters`, `fisher_rank` (eigenvalues above
`fisher_min_eigenvalue_tolerance`), `fisher_condition_number` and `fisher_max_eigenvalue`
(column `quantity`, value in `value`). Per target `family` and trained `parameter`,
`gradient_norm`: the norm of the family's gradients divided by their scales, which shows
which parameters each property can inform.

## Replay chain and jump step

### optimizer_controls.csv

One row per training epoch with the step settings in effect (`kl_target`,
`kl_interior_fraction`, `max_proposals`, `line_search_trials`, `min_line_search_scale`,
`min_step_norm`, `fisher_regularization`, `eig_floor`, `fisher_damping_gamma` (the
algorithm's `fisher_damping`), `test_fraction`, `test_patience`) and the `loss`.

### optimizer_events.csv

The chain, at three levels, distinguished by `event`:

- `line_search_trial`: one row per trial (`proposal`, `trial`, `scale`), with its outcome
  (`line_search_accepted`, `line_search_reason`), the chain's loss on the training frames
  at the current and trial points (`loss`, `proposed_loss`, split into `data_loss`,
  `prior_loss` (regularisation), `proposed_data_loss`, `proposed_prior_loss`), the model
  KL of the step (`estimated_kl`, the maximum over states, with `limiting_kl_leg` and
  `limiting_kl_state`), the KL measured by replay (`empirical_step_kl`), support
  (`min_ess`, `min_ess_retention`, `candidate_ess`, `candidate_ess_retention`), Fisher
  modes kept (`n_kept_modes`), and with a held-out split the test loss at the current and
  trial points (`test_loss`, `test_proposed_loss`).
- `proposal_outcome`: one row per proposal, with `proposal_applied`, the cumulative KL
  before and after it, and, for a proposal that was not applied, the chain's
  `stop_reason`.
- `chain_finished`: one row per chain, with `stop_reason`, `accepted_proposals`, the
  training-frame loss at the start and end (`initial_loss`, `final_loss`,
  `loss_improvement`) and the held-out loss at the start and end (`test_initial_loss`,
  `test_final_loss`). `median_step_angle_deg`, `kl_weighted_efficiency` and
  `near_orthogonal` describe the step geometry (report only).

The chain's losses here include the regularisation and are replayed estimates: compare
successive fresh losses, not these, to judge progress.

### optimizer_parameters.csv

Parameter values along the chain, one row per parameter: `event` is `initial`,
`line_search_trial`, `jump` (B, when the epoch jumped) or `final` (C). `space` is `latent`
(the optimiser's coordinates), `physical_active` (the trained parameters in force-field
units) or a charge model's own (`qeq_coefficient`, `qeq_atom` for [`QEqCharges`](@ref)).
`current_value`, `proposed_value` and `delta` give the move of each trial.

### optimizer_targets.csv

One row per fitted target entry per trial: `current_value` and `proposed_value` on the
training frames, `reference`, `tolerance` (the target's scale), `family`, the weights
(`family_weight`, `weight`, `effective_weight`, the entry's share of the loss), the scaled
residuals (`current_residual`, `proposed_residual`) and, with a held-out split, the values
on the test frames (`test_current_value`, `test_proposed_value`).

### optimizer_monitoring.csv

One row per family (and a `total` row) per trial: the family's data loss at the current and
trial points (`current_loss`, `proposed_loss`, `loss_change`). `objective` is
`full_monitoring` on the chain's training frames, or `test_split` on its held-out frames.

### optimizer_eigenvalues.csv

One row per Fisher eigenmode per trial: the `eigenvalue` of the Jacobi-normalised Fisher
matrix, its `gain` in the damping metric, whether it is `kept`, and the `eig_floor` or
`fisher_damping_gamma` in effect (`hard_floor_applied` is `true` without Fisher damping).

### jump_steps.csv

Two kinds of rows, by `event`:

- `step`, one per training epoch with a chain: the jump step's `decision` (`jump` or
  `take_chain_end`) and `reason` (for example `predicted_gain`,
  `no_expected_gain_over_chain`, `model_check_failed`, `chain_kept_no_step`,
  `last_training_epoch`, `after_no_step_resample`), `consequence` (`sample_jump_point` or
  `sample_chain_end`), the `rule`, the `radius`, `delta_s` (B's Fisher–Rao distance from A;
  `chain_delta_s` is C's), `loss_start` and `loss_start_se` (the fresh loss at A),
  `predicted_change` and `predicted_loss` (the loss change and loss at B predicted on A's
  fresh target values), `model_change` and `model_change_at_c` (the model's changes at B
  and C), `median_abs_z` (the model check at C), `check_status` (each leg's status in that
  check) and, for `rule = :expected_loss`, `effective_weights`, `expected_gain`,
  `shortfall` and the learnt state (`kappa`, `curvature`, `shortfall_linear`,
  `shortfall_distance` and their `_sd`). `steering`, `guarded`, `family_snr` and
  `guard_ratio` belong to `rule = :threshold`.
- `judgement`, one per jump, in the epoch that sampled B: `decision` (`accept` or
  `reject`), `reason` (`within_loss_margin`, `loss_increase`, `jump_evaluation_invalid`, or
  for the threshold rule the range of `rho`), `consequence` (`continue_from_jump_point` or
  `resample_at_chain_end`), `actual_loss` and `actual_loss_se` (the fresh loss at B)
  against `loss_start` and `predicted_loss`, `rho`, `radius` and `next_radius`, and the
  learnt state after the update.

## Run bookkeeping

### epoch_events.csv

A log of what happened in each epoch: `event`, with `reason` and `consequence` where they
apply, and `leg`, `proposal`, `parameter_source` or `elapsed_seconds` for some events. The
other columns of the header are currently left empty. The events are:

| `event` | Meaning |
|:--|:--|
| `epoch_started`, `validation_epoch_started` | An epoch began; `parameter_source` is `initial_force_field` or `checkpoint_parameters`. |
| `epoch_finished` | Sampling and evaluation are done: `reason` `accepted`, `accepted_direction_unready` or `evaluation_failed`; `consequence` `evaluate_optimizer`, `no_proposal`, `stop` or `finish_validation`; `elapsed_seconds`. |
| `replay_test_split` | Per leg: the held-out blocks (`reason`, e.g. `test_blocks_3_6_10`) and `consequence` `held_out`, or `whole_archive_in_sample` when the leg could not be split. |
| `replay_gradient_started`, `replay_gradient_finished` | Gradients recomputed at the chain's new point after `proposal`. |
| `replay_best_prefix` | The chain returned fewer proposals than it accepted (best prefix on the held-out loss). |
| `jump_step` | The jump step's `reason` and `consequence` (details in `jump_steps.csv`). |
| `jump_rejected` | The jump to B was rejected; the next epoch samples C. |
| `jump_unjudged` | Training ended on a jump that no epoch judged; the result and validation use C. |
| `no_step_resample`, `no_step_limit` | The chain kept no step: the parameters are resampled, or training ends (`max_no_step_epochs`). |
| `training_converged` | The convergence rule ended training; `reason` lists the tests that fired. |
| `monitored_leg_skipped` | A leg read only by monitored targets sat out the epoch (`reason` `readiness_limits_exhausted` or `production_coverage`). |
| `replay_calibration_warning` | Replay calibration drift for the family in `reason` (report only). |
| `equilibration_detection_timed`, `equilibration_report_failed` | The equilibration report's run time, or its failure (ignored). |

### memory.csv

Host memory of the `refine!` process at points of each epoch (`phase`: `epoch_started`,
`result_ready` (with the number of archived frames in `frame_count`), `epoch_returned`,
`after_gc`, `after_trim`): `gc_live_bytes`, `current_rss_bytes` and `max_rss_bytes`. After
each epoch Xisto runs a full garbage collection and returns the freed heap to the operating
system, so the next epoch starts with the memory the run had before. GPU memory is not
recorded.

### history_schema.csv

One row per `refine!` call on the directory: `schema_version` (the history schema) and
`run_id` (the directory's name).

### .supervisor.lock

Present while a `refine!` call works on the directory; it holds the process ID and host
name of that call. A second call on the same directory is refused. A lock left by a process
that no longer exists on the same host is removed automatically; one written on another
host must be removed by hand, once that process is known to have stopped.
