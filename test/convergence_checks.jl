using Test

using Xisto
using Xisto: EpochRecord
using Xisto: OptimisationHistorySettings, checkpoint_dirname,
    checkpoints_dir, commit_checkpoint!, convergence_assessment, optimisation_history_writer,
    supervise_run!, toml_string, training_converged, write_named_values

# One training epoch's evidence, as `convergence.csv` records it.
evidence(epoch, loss, standard_error; noise_floor=NaN, predicted_change=NaN,
         predicted_change_se=NaN, status=:estimated) =
    (; epoch, evaluated_checkpoint_epoch=epoch - 1, status, loss, standard_error, noise_floor,
     predicted_change, predicted_change_se)

stalled(history, rule) = [row.stalled for row in convergence_assessment(history, rule)]

@testset "ConvergenceRule" begin
    @test_throws ArgumentError ConvergenceRule(patience=0)
    @test_throws ArgumentError ConvergenceRule(significance=-1)
    @test_throws ArgumentError ConvergenceRule(significance=Inf)
    @test isnothing(training_converged([evidence(1, 1.0, 0.1)], nothing))
    @test isnothing(training_converged([], ConvergenceRule()))
end

@testset "synthetic histories" begin
    rule = ConvergenceRule(patience=2, significance=1.0)
    # Losses falling by many standard errors, with significant predictions, never stall.
    falling = [evidence(e, 100 / e, 0.5; noise_floor=0.1, predicted_change=-100 / e^2,
                        predicted_change_se=1.0) for e in 1:8]
    @test !any(stalled(falling, rule))
    @test isnothing(training_converged(falling, rule))

    # A plateau: the weighted trend over the last patience + 1 = 3 epochs is flat.
    plateau = [evidence(1, 10.0, 0.5), evidence(2, 5.0, 0.5), evidence(3, 4.8, 0.5),
               evidence(4, 5.1, 0.5), evidence(5, 4.9, 0.5)]
    rows = convergence_assessment(plateau, rule)
    # Epoch 3's window still holds epoch 1's drop.
    @test stalled(plateau, rule) == [false, false, false, true, true]
    @test rows[2].improvement ≈ 5.0 && rows[2].improvement_se ≈ hypot(0.5, 0.5)
    @test rows[3].improvement ≈ 2.6 && rows[3].improvement_se ≈ 0.5 / sqrt(2)
    @test rows[4].reasons == [:no_significant_improvement]
    @test (rows[4].trend_first_epoch, rows[4].trend_epochs) == (2, 3)
    @test rows[4].improvement ≈ -0.05
    @test isnothing(training_converged(plateau[1:4], rule))
    converged = training_converged(plateau, rule)
    @test converged.epoch == 5 && converged.stalled_epochs == 2
    @test isnothing(training_converged(plateau, ConvergenceRule(patience=3)))
    # A steady decrease of 0.8σ per epoch is progress over three epochs, though no pair of
    #   consecutive epochs differs significantly.
    steady = [evidence(e, 10.0 - 0.4e, 0.5) for e in 1:4]
    @test stalled(steady, rule) == [false, true, false, false]
    # Without a margin (significance 0) any decrease is progress.
    slow = [evidence(1, 10.0, 0.5), evidence(2, 5.0, 0.5), evidence(3, 4.8, 0.5),
            evidence(4, 4.7, 0.5)]
    @test stalled(slow, rule)[4] && !stalled(slow, ConvergenceRule(significance=0.0))[4]
    # Progress resets the count.
    reset = [plateau[1:4]; evidence(5, 1.0, 0.5); evidence(6, 1.1, 0.5); evidence(7, 1.05, 0.5)]
    @test stalled(reset, rule) == [false, false, false, true, false, false, true]
    @test isnothing(training_converged(reset, rule))
    # Noisy epochs weigh less: a precise flat pair outweighs a noisy high first epoch.
    weighted = [evidence(1, 9.0, 4.0), evidence(2, 1.0, 0.1), evidence(3, 1.0, 0.1)]
    @test convergence_assessment(weighted, rule)[3].improvement < 0.1

    # The noise floor needs no earlier epoch: the loss is within one SE of what the
    #   target values' own errors add.
    @test only(convergence_assessment([evidence(1, 1.0, 0.3; noise_floor=0.8)], rule)).reasons ==
          [:noise_floor]
    @test !only(stalled([evidence(1, 1.0, 0.1; noise_floor=0.8)], rule))
    # A chain that predicts a decrease within its own SE.
    @test only(convergence_assessment([evidence(1, 10.0, 0.5; predicted_change=-0.5,
                                                predicted_change_se=1.0)], rule)).reasons ==
          [:no_significant_prediction]
    @test !only(stalled([evidence(1, 10.0, 0.5; predicted_change=-3.0,
                                  predicted_change_se=1.0)], rule))
    # A predicted increase is no progress either.
    @test only(stalled([evidence(1, 10.0, 0.5; predicted_change=0.5,
                                 predicted_change_se=0.1)], rule))

    # An epoch whose fresh loss was not estimated is no evidence: it neither stalls nor
    #   enters a trend, and it ends a run of stalled epochs.
    gaps = [evidence(1, 5.0, 0.5), evidence(2, 5.0, 0.5),
            evidence(3, 0.0, Inf; status=:delete_block_missing_window), evidence(4, 5.0, 0.5)]
    @test stalled(gaps, rule) == [false, true, false, true]
    @test (convergence_assessment(gaps, rule)[4].trend_first_epoch,
           convergence_assessment(gaps, rule)[4].trend_epochs) == (2, 2)
    @test isnothing(training_converged(gaps, rule))
end

#=
The supervisor with a probe in place of the epoch workers: epoch e evaluates checkpoint
e - 1 at fresh loss `fresh(e)` ± 0.05 and runs a chain that predicts the next fresh loss with
an SE of 0.001; every training epoch continues.
=#
function probe_executor(run_dir; fresh, stop_from=typemax(Int))
    return function (request)
        e = request.epoch
        validation = request.validation_index > 0
        # From `stop_from` on, the chain accepts no step: training stops, the prediction
        #   is the start's.
        accepted = e < stop_from ? 1 : 0
        losses = Dict(:density => fresh(e))
        diagnostic = (; loss=fresh(e), standard_error=0.05, n_blocks=10,
                      requested_n_blocks=10, status=:estimated, family_losses=losses,
                      family_standard_errors=Dict(:density => 0.05), noise_floor=0.0)
        prediction = validation ? nothing : (; initial=losses, accepted_proposals=accepted,
            final=Dict(:density => accepted == 1 ? fresh(e + 1) : fresh(e)),
            change_standard_errors=Dict(:density => 0.001 * accepted),
            loss_change_standard_error=0.001 * accepted)
        continue_training = !validation && accepted == 1
        header = Dict{String,Any}(
            "epoch" => e, "evaluated_epoch" => request.input_epoch,
            "validation_index" => request.validation_index,
            "continue_training" => continue_training)
        temp = mkpath(joinpath(checkpoints_dir(run_dir), "$(checkpoint_dirname(e)).tmp-1"))
        write(joinpath(temp, "checkpoint.toml"), toml_string(header))
        write_named_values(joinpath(temp, "parameters.csv"), ["x"], [Float64(e)])
        record = EpochRecord(e, validation, true, true, fresh(e), 0.05, validation ? 0 : accepted,
                             validation ? :no_chain : :max_replay_proposals, :finish_epoch)
        return (; kind=:epoch, epoch=e, record, diagnostic, prediction, checkpoint=temp)
    end
end

function probe_supervise(run_dir; resume=false, fresh=e -> max(1 / e, 0.2),
                         stop_from=typemax(Int), kwargs...)
    if !resume
        temp = mkpath(joinpath(checkpoints_dir(run_dir), "epoch-000.tmp-1"))
        write(joinpath(temp, "checkpoint.toml"), toml_string(Dict{String,Any}(
            "epoch" => 0, "validation_index" => 0, "continue_training" => true)))
        write_named_values(joinpath(temp, "parameters.csv"), ["x"], [0.0])
        commit_checkpoint!(run_dir, 0, temp)
    end
    writer = optimisation_history_writer(OptimisationHistorySettings(
        ; output_dir=dirname(run_dir), run_id=basename(run_dir)))
    return supervise_run!(probe_executor(run_dir; fresh, stop_from), run_dir; seed=1, writer,
                          resume, kwargs...)
end

csv_rows(path) = (lines = split.(readlines(path), ',');
                  [Dict(zip(first(lines), line)) for line in lines[2:end]])
converged_events(run_dir) = (path = joinpath(run_dir, "epoch_events.csv");
    isfile(path) ? filter(row -> row["event"] == "training_converged", csv_rows(path)) : [])
epochs(run) = [(r.epoch, r.validation) for r in run.epochs]

@testset "the supervisor stops converged training and validates" begin
    mktempdir() do root
        # Fresh losses 1, 1/2, 1/3, 1/4, then 0.2 from epoch 5: epoch 5 improves by
        #   0.05 < √2·0.05 on epoch 4, epoch 6 not at all (and its chain predicts no change).
        run_dir = joinpath(root, "converged")
        run = probe_supervise(run_dir; n_epochs=20, n_validation_epochs=1,
                              convergence=ConvergenceRule())
        @test epochs(run) == [((e, false) for e in 1:6)..., (7, true)]
        @test run.parameters == Dict("x" => 6.0)
        rows = csv_rows(joinpath(run_dir, "convergence.csv"))
        @test [row["epoch"] for row in rows] == string.(1:6)
        @test [row["decision"] for row in rows] == [fill("continue", 5); "stop_training"]
        @test [row["stalled_epochs"] for row in rows] == ["0", "0", "0", "0", "1", "2"]
        @test only(converged_events(run_dir))["epoch"] == "6"

        # Without a rule the evidence is reported and training runs to n_epochs.
        free_dir = joinpath(root, "free")
        free = probe_supervise(free_dir; n_epochs=8, n_validation_epochs=1)
        @test epochs(free) == [((e, false) for e in 1:8)..., (9, true)]
        rows = csv_rows(joinpath(free_dir, "convergence.csv"))
        @test all(row -> row["decision"] == "report_only", rows) && length(rows) == 8
        @test parse(Int, rows[6]["stalled_epochs"]) == 2
        @test isempty(converged_events(free_dir))
    end
end

@testset "a resumed run takes the decision of its history" begin
    mktempdir() do root
        # Interrupted between the stop and the validation epoch (none requested yet).
        run_dir = joinpath(root, "resumed")
        first_call = probe_supervise(run_dir; n_epochs=20, n_validation_epochs=0,
                                     convergence=ConvergenceRule())
        @test epochs(first_call) == [(e, false) for e in 1:6]
        resumed = probe_supervise(run_dir; resume=true, n_epochs=20, n_validation_epochs=1,
                                  convergence=ConvergenceRule())
        @test epochs(resumed) == [(7, true)]
        @test resumed.parameters == Dict("x" => 6.0)
        @test length(converged_events(run_dir)) == 1

        # The rule in effect decides: resumed without one, training goes on to n_epochs.
        free_dir = joinpath(root, "rule_dropped")
        probe_supervise(free_dir; n_epochs=20, n_validation_epochs=0,
                        convergence=ConvergenceRule())
        continued = probe_supervise(free_dir; resume=true, n_epochs=8, n_validation_epochs=1)
        @test epochs(continued) == [(7, false), (8, false), (9, true)]

        # Resuming with n_epochs at the last training epoch (an example's --stop-training)
        #   runs only the validation epochs, on the latest trained parameters.
        stop_dir = joinpath(root, "stopped")
        probe_supervise(stop_dir; n_epochs=3, n_validation_epochs=0)
        stopped = probe_supervise(stop_dir; resume=true, n_epochs=0, n_validation_epochs=1)
        @test epochs(stopped) == [(4, true)]
        @test stopped.parameters == Dict("x" => 3.0)
    end
end

@testset "a chain without a step is no evidence and ends training itself" begin
    mktempdir() do root
        # A chain that accepts no step predicts no change with a zero SE; that is not a
        #   prediction of no progress.
        run_dir = joinpath(root, "no_step")
        run = probe_supervise(run_dir; fresh=_ -> 1.0, stop_from=1, n_epochs=20,
                              n_validation_epochs=1, convergence=ConvergenceRule())
        @test epochs(run) == [(1, false), (2, true)]
        row = only(csv_rows(joinpath(run_dir, "convergence.csv")))
        @test row["no_significant_prediction"] == "false" && row["stalled"] == "false"
        @test row["predicted_change"] == "NaN"
        # Epoch 6 would converge (the trend is flat), but its chain accepted no step: that,
        #   not the rule, ended training, so no `training_converged` event.
        run_dir = joinpath(root, "both")
        run = probe_supervise(run_dir; stop_from=6, n_epochs=20, n_validation_epochs=1,
                              convergence=ConvergenceRule())
        @test epochs(run) == [((e, false) for e in 1:6)..., (7, true)]
        @test last(csv_rows(joinpath(run_dir, "convergence.csv")))["stalled_epochs"] == "2"
        @test isempty(converged_events(run_dir))
        # Nor when n_epochs ends training at the epoch the rule converges.
        run_dir = joinpath(root, "cap")
        probe_supervise(run_dir; n_epochs=6, n_validation_epochs=0, convergence=ConvergenceRule())
        @test isempty(converged_events(run_dir))
    end
end
