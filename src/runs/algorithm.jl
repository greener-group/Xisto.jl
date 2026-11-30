export ReplayTrustRegion

"""
    ReplayTrustRegion(; kl_target=1e-2, fisher_damping=nothing, eig_floor=1e-6,
                      max_step_norm=Inf, max_proposals=16, line_search_trials=3,
                      min_line_search_scale=2^-8, kl_interior_fraction=0.995,
                      readiness_tolerance_kT=0.5, jackknife_blocks=10,
                      fisher_min_eigenvalue_tolerance=1e-8,
                      min_target_ess=50, min_target_retention=0.5, min_candidate_ess=50,
                      min_candidate_retention=0.5, equilibration_report=nothing,
                      md_threads=Threads.nthreads(), replay_threads=Threads.nthreads(),
                      candidate_parallel=true, candidate_batch_size=4Threads.nthreads(),
                      recompute_neighbors=true,
                      fisher_regularization=1e-8, jacobi_epsilon=1e-12,
                      max_loss_increase=0.0, min_step_norm=1e-10,
                      near_orthogonal_angle_deg=80.0,
                      max_target_standard_error=Inf, test_fraction=0.3, test_patience=2,
                      max_no_step_epochs=2, jump=JumpStep(rule=:expected_loss))

The canonical refinement algorithm: a damped Levenberg–Marquardt trust-region step on the
problem's loss, then a replay chain with line search, the KL cap and the ESS-retention
retry, on archives sampled through the ensembles' epoch protocol.

- Step size: `kl_target` (KL trust radius), `fisher_damping` (`nothing`: undamped),
  `eig_floor` (eigenvalue floor of the step's Fisher metric), `max_step_norm`.
- Replay chain: `max_proposals`, `line_search_trials`, `min_line_search_scale`,
  `kl_interior_fraction`, and `test_fraction`: the fraction of each archive's
  `jackknife_blocks` delete-block blocks (whole blocks, spread over the archive, placed
  anew each epoch from the run's seed) that the chain holds out, because on its own frames
  the chain's predicted gains of fluctuation targets are inflated by its choice of
  direction. The Fisher metric, gradients, KL and the chain's own trial checks use the
  other (training) frames, with the ESS floors as configured (they apply to the frames an
  estimate uses); the loss on the held-out frames (ESS floors scaled by the ratio of test
  to training blocks) decides which steps count (`test_patience`), and their prediction is
  the chain's (what [`ConvergenceRule`](@ref) and the replay calibration read). At most
  0.5; it must hold out at least one block; `0` turns the split off. A leg too short for
  the blocks, or whose subsets miss a TSS window, keeps its whole archive (a warning).
  `test_patience`: `k > 0` (best prefix) lets the chain run on the training frames,
  evaluates the held-out loss after each proposal, stops after `k` proposals in a row
  without a new lowest and returns the prefix with the lowest (the start if none is);
  `0` gates every line-search trial on the held-out loss instead and stops the chain at
  the first proposal that cannot lower it, which cut real gains on noisy archives in the
  step-63 comparison.
- `max_no_step_epochs`: an epoch whose chain keeps no step (no accepted proposal, or the
  start as its best prefix, for any stop reason) keeps its parameters and the next epoch
  samples afresh, for at most this many epochs in a row; one more ends training
  (`epoch_events.csv` `no_step_resample`, then `no_step_limit`). `0`: the first ends it.
- `jump`: the [`JumpStep`](@ref) of the predict-and-jump step after each epoch's chain.
  The step is part of the method and cannot be switched off; the default is the
  self-calibrating expected-loss rule.
- Sampling validity: `readiness_tolerance_kT` (largest TSS free-energy standard error of
  the adaptive readiness check; production starts when it passes), `jackknife_blocks`,
  `fisher_min_eigenvalue_tolerance` (Fisher validity check; separate from `eig_floor`), and
  the MBAR ESS floors `min_target_ess`, `min_target_retention`, `min_candidate_ess`,
  `min_candidate_retention`. A checkpoint evaluation is valid when the ESS floors and the
  split checks pass; the replay/TSS parity of the production frames is reported
  (`validity_diagnostics.csv`), never gated on.
- Target precision: `max_target_standard_error`, the largest delete-block standard error
  of a fitted target value on a valid checkpoint evaluation, in units of the target's
  scale: one number for every fitted target or a `NamedTuple` by family (families it does
  not name have no limit). Above it, production of the ensembles the target reads is
  extended, within their own production extensions but never into a leg's last one, which
  stays for an invalid evaluation (`Inf`: never).
- `equilibration_report`: an [`EquilibrationPolicy`](@ref) for the report-only
  equilibration cut, or `nothing` (off).
- Execution: `md_threads` (MD), `replay_threads` (replay frame workers, at most
  `Threads.nthreads()`), `candidate_parallel`, `candidate_batch_size`, and
  `recompute_neighbors`: `false` builds each archived frame's neighbour list once and
  keeps it for the epoch's replay (faster, one list per frame in memory), `true` builds it
  at every evaluation.
- Expert numerics: `fisher_regularization`, `jacobi_epsilon`, `max_loss_increase`,
  `min_step_norm`, `near_orthogonal_angle_deg` (report only).

Defaults are those of the canonical regime. Extension limits are not settings of the
algorithm: they live in each ensemble's stages.
"""
struct ReplayTrustRegion
    kl_target::Float64
    fisher_damping::Union{Nothing,Float64}
    eig_floor::Float64
    max_step_norm::Float64
    max_proposals::Int
    line_search_trials::Int
    min_line_search_scale::Float64
    kl_interior_fraction::Float64
    readiness_tolerance_kT::Float64
    jackknife_blocks::Int
    fisher_min_eigenvalue_tolerance::Float64
    min_target_ess::Float64
    min_target_retention::Float64
    min_candidate_ess::Float64
    min_candidate_retention::Float64
    equilibration_report::Union{Nothing,EquilibrationPolicy}
    md_threads::Int
    replay_threads::Int
    candidate_parallel::Bool
    candidate_batch_size::Int
    recompute_neighbors::Bool
    fisher_regularization::Float64
    jacobi_epsilon::Float64
    max_loss_increase::Float64
    min_step_norm::Float64
    near_orthogonal_angle_deg::Float64
    max_target_standard_error::Union{Float64,NamedTuple}
    test_fraction::Float64
    test_patience::Int
    max_no_step_epochs::Int
    jump::JumpStep
end

function ReplayTrustRegion(;
        kl_target=1e-2, fisher_damping=nothing, eig_floor=1e-6, max_step_norm=Inf,
        max_proposals=16, line_search_trials=3, min_line_search_scale=2.0^-8,
        kl_interior_fraction=0.995,
        readiness_tolerance_kT=0.5, jackknife_blocks=10,
        fisher_min_eigenvalue_tolerance=1e-8,
        min_target_ess=50.0, min_target_retention=0.5, min_candidate_ess=50.0,
        min_candidate_retention=0.5,
        equilibration_report::Union{Nothing,EquilibrationPolicy}=nothing,
        md_threads=Threads.nthreads(), replay_threads=Threads.nthreads(),
        candidate_parallel=true, candidate_batch_size=4 * Threads.nthreads(),
        recompute_neighbors=true, fisher_regularization=1e-8, jacobi_epsilon=1e-12, max_loss_increase=0.0,
        min_step_norm=1e-10, near_orthogonal_angle_deg=80.0, max_target_standard_error=Inf,
        test_fraction=0.3, test_patience=2, max_no_step_epochs=2,
        jump::JumpStep=JumpStep(rule=:expected_loss))
    # Fields named differently in the internal settings are checked here, with their own
    #   names; the internal constructors below check the rest as they always have.
    isnothing(fisher_damping) || isfinite(fisher_damping) && fisher_damping > 0 ||
        throw(ArgumentError("fisher_damping must be nothing or finite and positive"))
    readiness_tolerance_kT >= 0 || throw(ArgumentError(
        "readiness_tolerance_kT must be non-negative, got $readiness_tolerance_kT"))
    jackknife_blocks >= 2 ||
        throw(ArgumentError("jackknife_blocks must be at least 2, got $jackknife_blocks"))
    for (name, value) in ((:min_target_ess, min_target_ess),
                          (:min_candidate_ess, min_candidate_ess))
        isfinite(value) && value > 0 ||
            throw(ArgumentError("$name must be finite and positive, got $value"))
    end
    for (name, value) in ((:min_target_retention, min_target_retention),
                          (:min_candidate_retention, min_candidate_retention))
        0 < value <= 1 || throw(ArgumentError("$name must be in (0, 1], got $value"))
    end
    max_target_standard_error isa Union{Real,NamedTuple} &&
        all(limit -> limit isa Real && limit > 0, max_target_standard_error) ||
        throw(ArgumentError("max_target_standard_error must be a positive number or a " *
                            "NamedTuple of them by family, got $max_target_standard_error"))
    max_target_standard_error isa Real &&
        (max_target_standard_error = Float64(max_target_standard_error))
    0 < test_fraction <= 0.5 && round(Int, test_fraction * jackknife_blocks) < 1 &&
        throw(ArgumentError("test_fraction=$test_fraction holds out none of the " *
                            "$jackknife_blocks jackknife_blocks"))
    max_no_step_epochs >= 0 || throw(ArgumentError(
        "max_no_step_epochs must be non-negative, got $max_no_step_epochs"))
    md_threads > 0 || throw(ArgumentError("md_threads must be positive, got $md_threads"))
    0 < replay_threads <= Threads.nthreads() || throw(ArgumentError(
        "replay_threads must be in 1:$(Threads.nthreads()) (Julia threads), " *
        "got $replay_threads"))
    algorithm = ReplayTrustRegion(
        kl_target, fisher_damping, eig_floor, max_step_norm, max_proposals,
        line_search_trials, min_line_search_scale, kl_interior_fraction,
        readiness_tolerance_kT, jackknife_blocks,
        fisher_min_eigenvalue_tolerance, min_target_ess, min_target_retention,
        min_candidate_ess, min_candidate_retention, equilibration_report, md_threads,
        replay_threads, candidate_parallel, candidate_batch_size, recompute_neighbors,
        fisher_regularization,
        jacobi_epsilon, max_loss_increase, min_step_norm, near_orthogonal_angle_deg,
        max_target_standard_error, test_fraction, test_patience, max_no_step_epochs, jump)
    internal_settings(algorithm)
    return algorithm
end

"""
The internal settings `algorithm` stands for: `(; optimiser, replay, validity,
replay_tasks, equilibration_policy, md_threads, max_target_standard_error,
max_no_step_epochs, jump)`.
"""
function internal_settings(a::ReplayTrustRegion)
    optimiser = OptimiserSettings(;
        a.kl_target, a.fisher_regularization, a.jacobi_epsilon, a.eig_floor,
        a.max_loss_increase, a.max_step_norm, fisher_damping_gamma=a.fisher_damping)
    replay = ReplayProposalSettings(;
        a.max_proposals, a.kl_interior_fraction, a.line_search_trials,
        a.min_line_search_scale, a.min_step_norm, a.candidate_parallel,
        a.candidate_batch_size, a.near_orthogonal_angle_deg, a.test_fraction,
        a.test_patience)
    validity = TSSValiditySettings(;
        max_tss_standard_error_kbt=a.readiness_tolerance_kT,
        a.fisher_min_eigenvalue_tolerance,
        replay_tss_jackknife_blocks=a.jackknife_blocks,
        ess_policy=MBARReplayESSPolicy(;
            a.min_target_ess, a.min_target_retention, a.min_candidate_ess,
            a.min_candidate_retention))
    replay_tasks = ReplayTaskSettings(; outer_tasks=a.replay_threads,
                                      a.recompute_neighbors)
    return (; optimiser, replay, validity, replay_tasks,
            equilibration_policy=a.equilibration_report, a.md_threads,
            a.max_target_standard_error, a.max_no_step_epochs, a.jump)
end
