using Test

using Molly
using TOML
using Unitful
using Xisto
using Xisto: AbstractTarget, EpochRecord, RefinementResult
using Xisto: CHECKPOINT_SCHEMA_VERSION, OptimisationHistorySettings, calibration_metadata,
    TargetSet, check_validation_problem, checkpoint_dirname, checkpoints_dir,
    commit_checkpoint!, continue_after_epoch, fitted_legs, optimisation_history_writer,
    read_named_values, remove_interrupted_leftovers, required_replay_target_states,
    structural_identifiability, supervise_run!, toml_string, trim_history!,
    with_supervisor_lock, write_named_values, TSSEnsembleRun, imprecise_target_legs,
    read_checkpoint_parameters, no_step_outcome

include("refine_problem.jl")

csv_table(path) = (lines = split.(readlines(path), ',');
                   [Dict(zip(first(lines), line)) for line in lines[2:end]])

@testset "RefinementProblem construction" begin
    problem = tiny_problem()
    @test problem.active_names == ["atom_tip3p-O_σ", "atom_tip3p-O_ϵ"]
    @test isempty(problem.identifiability.unreachable)
    # A target whose ensembles hold no trained parameter is reported, not refused.
    report = structural_identifiability(problem.target_set, problem.active_names,
                                        Dict(:liquid => String[]))
    @test report.unreachable == ["energy_T$(T)" for T in TEMPERATURES]
    # Unknown or untrainable parameters, and a target on an ensemble outside the problem,
    #   are refused.
    @test_throws ArgumentError tiny_problem(bounds=Dict("atom_absent_σ" => 0.1))
    @test_throws ArgumentError tiny_problem(bounds=Dict("atom_tip3p-O_charge" => 0.1))
    stray = AverageTarget(water_ensemble(), ReducedPotential(per=3); states=1, reference=0.0,
                          scale=1.0, family=:energy, labels=["stray"])
    @test_throws ArgumentError RefinementProblem(
        ensembles=(; liquid=water_ensemble()), targets=[stray],
        parameters=FitParameters(bounds=SELECTION))
    # σ and ϵ are trained alongside a dispersion correction too.
    corrected = tiny_problem(dispersion_correction=true)
    @test any(inter -> inter isa LJDispersionCorrection,
              first(corrected.ensembles.liquid.thermo_states).system.general_inters)
    @test corrected.active_names == problem.active_names
end

#=
The supervisor's loop with a probe in place of the epoch workers: epoch e has fresh loss
`fresh(e)`, split 0.6/0.4 over two families, and evaluates checkpoint e - 1; training epochs
before `unready_from` are direction-ready, run a chain and continue, with a chain prediction
whose density part misses the next fresh loss by +0.01.
=#
function probe_executor(run_dir; fresh=e -> 1 / e, unready_from=typemax(Int))
    return function (request)
        e = request.epoch
        validation = request.validation_index > 0
        ready = e < unready_from
        family_losses = Dict(:density => 0.6fresh(e), :rdf => 0.4fresh(e))
        diagnostic = (; loss=fresh(e), standard_error=0.01, n_blocks=10, requested_n_blocks=10,
                      status=:estimated, family_losses,
                      family_standard_errors=Dict(:density => 0.01, :rdf => 0.02))
        continue_training = !validation && ready
        header = Dict{String,Any}(
            "epoch" => e, "evaluated_epoch" => request.input_epoch,
            "validation_index" => request.validation_index,
            "continue_training" => continue_training)
        prediction = continue_training ? (;
            initial=family_losses, accepted_proposals=1,
            final=Dict(:density => 0.6fresh(e + 1) + 0.01, :rdf => 0.4fresh(e + 1)),
            change_standard_errors=Dict(:density => 0.001, :rdf => 0.001),
            loss_change_standard_error=0.002) : nothing
        continue_training && (header["calibration"] = calibration_metadata((;
            fresh=diagnostic, evaluated_epoch=request.input_epoch, prediction)))
        temp = mkpath(joinpath(checkpoints_dir(run_dir), "$(checkpoint_dirname(e)).tmp-1"))
        write(joinpath(temp, "checkpoint.toml"), toml_string(header))
        write_named_values(joinpath(temp, "parameters.csv"), ["x"], [Float64(e)])
        record = EpochRecord(e, validation, true, ready, fresh(e), 0.01,
                             continue_training ? 1 : 0,
                             continue_training ? :max_replay_proposals : :no_chain,
                             :finish_epoch)
        return (; kind=:epoch, epoch=e, record, diagnostic, prediction, checkpoint=temp)
    end
end

function probe_run(run_dir; n_epochs, n_validation_epochs=1, kwargs...)
    temp = mkpath(joinpath(checkpoints_dir(run_dir), "epoch-000.tmp-1"))
    write(joinpath(temp, "checkpoint.toml"), toml_string(Dict{String,Any}(
        "epoch" => 0, "validation_index" => 0, "continue_training" => true)))
    write_named_values(joinpath(temp, "parameters.csv"), ["x"], [0.0])
    commit_checkpoint!(run_dir, 0, temp)
    writer = optimisation_history_writer(OptimisationHistorySettings(
        ; output_dir=dirname(run_dir), run_id=basename(run_dir)))
    return supervise_run!(probe_executor(run_dir; kwargs...), run_dir; seed=1, writer,
                          resume=false, n_epochs, n_validation_epochs)
end

@testset "supervisor: continuation, best checkpoint, calibration" begin
    result(optimisation; optimisation_ready=true) =
        (; accepted=true, direction_ready=optimisation_ready, optimisation_ready, optimisation)
    stopped = (accepted_steps=(), stop_reason=:done)
    updated = (accepted_steps=((loss=2.0, proposed_loss=1.0),), stop_reason=:done)
    collapsed = (accepted_steps=(), stop_reason=:ess_collapse)
    @test !continue_after_epoch(result(nothing), false)
    @test !continue_after_epoch(result(stopped), false)
    @test continue_after_epoch(result(updated), false)
    @test !continue_after_epoch(result(collapsed), false)
    @test !continue_after_epoch(result(updated), true)
    # A chain that keeps no step resamples up to the cap, then ends training; a kept step
    #   resets the count; no chain or a validation epoch is no such epoch.
    @test no_step_outcome(result(stopped), false, 0, 2) == (; no_step=true, count=1, action=:resample)
    @test no_step_outcome(result(collapsed), false, 1, 2).action == :resample
    @test no_step_outcome(result(stopped), false, 2, 2) ==
          (; no_step=true, count=3, action=:no_step_limit)
    @test no_step_outcome(result(stopped), false, 0, 0).action == :no_step_limit
    @test no_step_outcome(result(updated), false, 2, 2) == (; no_step=false, count=0, action=nothing)
    @test no_step_outcome(result(nothing), false, 1, 2).action === nothing
    @test no_step_outcome(result(stopped), true, 1, 2).action === nothing

    mktempdir() do root
        # Epochs 1–3 continue; epoch 4 is direction-unready, so training stops without a
        #   repeat and epoch 5 validates epoch 4's parameters.
        run_dir = joinpath(root, "calibration")
        run = probe_run(run_dir; n_epochs=10, unready_from=4)
        @test [(r.epoch, r.validation) for r in run.epochs] ==
              [(1, false), (2, false), (3, false), (4, false), (5, true)]
        @test run.parameters == Dict("x" => 4.0)
        # Epoch e evaluates checkpoint e - 1 at loss 1/e; validation never updates best.
        @test (run.best_epoch, run.best_loss) == (3, 0.25)
        @test run.best_parameters == Dict("x" => 3.0)
        @test readdir(checkpoints_dir(run_dir)) ==
              vcat(["best.toml"], ["epoch-$(lpad(e, 3, '0'))" for e in 0:5],
                   ["final.toml", "latest.toml"])
        # The result is the last training epoch's parameters, not the best checkpoint's
        #   nor the validation epoch's.
        final = TOML.parsefile(joinpath(checkpoints_dir(run_dir), "final.toml"))
        @test final == Dict("epoch" => 4, "path" => "epoch-004", "parameters" => "parameters.csv")
        @test Xisto.read_checkpoint_parameters(run_dir, final["epoch"];
                                                  file=final["parameters"]) == run.parameters

        # Chains 1–3 are calibrated at epochs 2–4 against the fresh losses; epoch 4 ran no
        #   chain and the validation epoch 5 writes nothing.
        calibration = csv_table(joinpath(run_dir, "replay_calibration.csv"))
        @test [(row["epoch"], row["family"]) for row in calibration] ==
              [(string(e), family) for e in 2:4 for family in ("density", "rdf")]
        density = filter(row -> row["family"] == "density", calibration)
        @test all(row -> parse(Float64, row["error"]) ≈ -0.01, density)
        @test all(row -> parse(Float64, row["z"]) ≈ -0.01 / hypot(0.01, 0.01), density)
        @test [row["parent_checkpoint_epoch"] for row in density] == ["0", "1", "2"]
        rdf = filter(row -> row["family"] == "rdf", calibration)
        @test all(row -> abs(parse(Float64, row["error"])) < 1e-12, rdf)

        # A worsening fresh loss is diagnostic only: training continues, best stays at the
        #   initial parameters, and the validation epochs evaluate the last trained ones.
        worsening = probe_run(joinpath(root, "worsening"); n_epochs=3, n_validation_epochs=2,
                              fresh=e -> Float64(e))
        @test [(r.epoch, r.validation) for r in worsening.epochs] ==
              [(1, false), (2, false), (3, false), (4, true), (5, true)]
        @test (worsening.best_epoch, worsening.best_loss) == (0, 1.0)
        @test worsening.parameters == Dict("x" => 3.0)
        @test all(e -> TOML.parsefile(joinpath(checkpoints_dir(worsening.run_dir),
                                               checkpoint_dirname(e), "checkpoint.toml")
                                      )["evaluated_epoch"] == 3, 4:5)
    end
end

@testset "supervisor lock, leftovers of an interrupted run, history trimming" begin
    mktempdir() do dir
        lock = joinpath(dir, ".supervisor.lock")
        held = with_supervisor_lock(dir) do
            err = try with_supervisor_lock(() -> nothing, dir) catch err; err end
            @test err isa ArgumentError && occursin("PID $(getpid())", err.msg)
            :held
        end
        @test held === :held && !isfile(lock)
        @test_throws ErrorException with_supervisor_lock(() -> error("failed"), dir)
        @test !isfile(lock)
        # A lock of a process that no longer exists is taken over; one from another host is
        #   refused.
        exited = run(`true`; wait=false)
        dead = getpid(exited)
        wait(exited)
        write(lock, "$(dead) $(gethostname())")
        @test with_supervisor_lock(() -> :taken, dir) === :taken && !isfile(lock)
        write(lock, "$(dead) another-host")
        err = try with_supervisor_lock(() -> nothing, dir) catch err; err end
        @test err isa ArgumentError && occursin("another-host", err.msg) && isfile(lock)
        rm(lock)

        mkpath(joinpath(checkpoints_dir(dir), "epoch-001"))
        mkpath(joinpath(checkpoints_dir(dir), "epoch-002.tmp-123"))
        touch(joinpath(checkpoints_dir(dir), "latest.toml"))
        touch(joinpath(checkpoints_dir(dir), "latest.toml.tmp-55"))
        touch(joinpath(dir, "metadata.toml"))
        @test sort(remove_interrupted_leftovers(dir)) ==
              ["epoch-002.tmp-123", "latest.toml.tmp-55"]
        @test readdir(dir) == ["checkpoints", "metadata.toml"]
        @test readdir(checkpoints_dir(dir)) == ["epoch-001", "latest.toml"]

        # Rows after the last committed epoch go; a quoted cell may span lines.
        write(joinpath(dir, "epoch_events.csv"),
              "epoch,event,reason\n1,a,x\n2,b,\"two\nlines\"\n,c,\n3,d,y\n")
        write(joinpath(dir, "identifiability.csv"), "epoch,quantity,value\n2,rank,2\n")
        write(joinpath(dir, "history_schema.csv"), "schema_version,run_id\n44,r\n")
        trim_history!(dir, 1)
        @test read(joinpath(dir, "epoch_events.csv"), String) == "epoch,event,reason\n1,a,x\n,c,\n"
        @test !isfile(joinpath(dir, "identifiability.csv"))
        @test read(joinpath(dir, "history_schema.csv"), String) == "schema_version,run_id\n44,r\n"
    end
end

@testset "refine! in process, resume and refusals" begin
    root = mktempdir()
    continuous = joinpath(root, "continuous")
    result = refine!(tiny_problem, ALGORITHM; run_dir=continuous, n_epochs=2,
                     n_validation_epochs=1, seed=20261021)

    @testset "run directory" begin
        @test result isa RefinementResult && result.run_dir == continuous
        n = length(result.epochs)
        @test [r.epoch for r in result.epochs] == 1:n
        @test last(result.epochs).validation && count(r -> r.validation, result.epochs) == 1
        @test all(r -> r.evaluation_accepted, result.epochs)
        @test sort(filter(startswith("epoch-"), readdir(checkpoints_dir(continuous)))) ==
              ["epoch-$(lpad(e, 3, '0'))" for e in 0:n]
        @test TOML.parsefile(joinpath(checkpoints_dir(continuous), "latest.toml")) ==
              Dict("epoch" => n, "path" => "epoch-$(lpad(n, 3, '0'))")
        best = TOML.parsefile(joinpath(checkpoints_dir(continuous), "best.toml"))
        @test best["epoch"] == result.best_epoch && best["loss"] == result.best_loss
        @test isfinite(result.best_loss)
        # Every checkpoint holds the jump step's state, whether or not the epoch jumped.
        header = TOML.parsefile(joinpath(checkpoints_dir(continuous), "epoch-001",
                                         "checkpoint.toml"))
        @test haskey(header, "jump")
        @test (header["epoch"], header["evaluated_epoch"], header["validation"]) == (1, 0, false)
        # Parameters round-trip exactly; the latest trained ones are the result's; only the
        #   trained ones change.
        training = findlast(r -> !r.validation, result.epochs)
        trained = Dict(read_named_values(joinpath(
            checkpoints_dir(continuous), "epoch-$(lpad(training, 3, '0'))", "parameters.csv")))
        @test all(trained[name] === value for (name, value) in result.parameters)
        initial = Dict(read_named_values(joinpath(
            checkpoints_dir(continuous), "epoch-000", "parameters.csv")))
        @test initial["atom_tip3p-H_σ"] == trained["atom_tip3p-H_σ"]
    end

    @testset "an interrupted run resumed reproduces the run; a finished one can be extended" begin
        # Cut after its first epoch and resumed with the same settings, the run continues
        #   as the uninterrupted one.
        cut = interrupted_copy(continuous, joinpath(root, "cut"), 1)
        continued = refine!(tiny_problem, ALGORITHM; run_dir=cut, n_epochs=2,
                            n_validation_epochs=1, seed=20261021,
                            resume=true)
        @test [r.epoch for r in continued.epochs] == [r.epoch for r in result.epochs[2:end]]
        @test continued.parameters == result.parameters
        @test (continued.best_epoch, continued.best_loss) ==
              (result.best_epoch, result.best_loss)
        cut_files, continuous_files = checkpoint_files(cut), checkpoint_files(continuous)
        @test keys(cut_files) == keys(continuous_files)
        @test all(without_versions(cut_files[k]) == without_versions(continuous_files[k])
                  for k in keys(continuous_files))
        @test history_rows(cut) == history_rows(continuous)
        # A run that ended after one training epoch is extended by a larger n_epochs. Its
        #   first epoch was its last, which takes no jump, so the extended run is not the
        #   two-epoch run; it has the same epochs.
        resumed = joinpath(root, "resumed")
        first_call = refine!(tiny_problem, ALGORITHM; run_dir=resumed, n_epochs=1,
                             n_validation_epochs=0, seed=20261021)
        @test [r.epoch for r in first_call.epochs] == [1]
        second_call = refine!(tiny_problem, ALGORITHM; run_dir=resumed, n_epochs=2,
                              n_validation_epochs=1, seed=20261021,
                              resume=true)
        @test [r.epoch for r in second_call.epochs] == [r.epoch for r in result.epochs[2:end]]
        # Every evaluation, the resumed ones too, replayed its frames against the window
        #   mixtures the sampler drew them from (visit control made them non-uniform).
        references = replay_reference_differences(resumed)
        @test length(references) >= length(result.epochs)
        @test all(<(1e-9), references)
        # Nothing is left to run: a larger n_epochs cannot extend finished training, and a
        #   changed problem setting is accepted.
        again = refine!(() -> tiny_problem(scale=6.0u"kJ/mol"), ALGORITHM; run_dir=resumed,
                        n_epochs=3, n_validation_epochs=1, seed=20261021,
                        resume=true)
        @test isempty(again.epochs) && again.parameters == second_call.parameters
    end

    @testset "validation epochs use their own settings" begin
        dir = mktempdir()
        longer() = tiny_problem(production_time=FT(4)u"ps")
        refine!(tiny_problem, ALGORITHM; run_dir=dir, n_epochs=1, n_validation_epochs=1,
                seed=20261021, validation=(; build_problem=longer))
        # Frames archived per epoch (`memory.csv`: epoch, process, phase, frame_count, …).
        frames = Dict(parse(Int, r[1]) => parse(Int, r[4])
                      for r in split.(readlines(joinpath(dir, "memory.csv"))[2:end], ',')
                      if r[3] == "result_ready")
        @test frames[2] > frames[1]
        # A validation problem with other targets is refused.
        @test_throws ArgumentError refine!(
            tiny_problem, ALGORITHM; run_dir=mktempdir(), n_epochs=1, seed=20261021,
            validation=(; build_problem=() -> tiny_problem(scale=6.0u"kJ/mol")))
    end

    @testset "refusals" begin
        message(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : rethrow() end
        run(dir; kwargs...) = () -> refine!(tiny_problem, ALGORITHM; run_dir=dir, n_epochs=2,
                                            seed=20261021, kwargs...)
        @test occursin("not empty", message(run(continuous)))
        @test occursin("no committed checkpoint", message(run(joinpath(root, "none");
                                                              resume=true)))
        # A changed checkpoint schema, seed or loss is refused, naming the field.
        mismatch = joinpath(root, "mismatch")
        cp(continuous, mismatch)
        @test occursin("seed", message(run(mismatch; resume=true, seed=1)))
        @test occursin("loss", message(() -> refine!(
            () -> tiny_problem(loss=HuberLoss(delta=1.0)), ALGORITHM; run_dir=mismatch,
            n_epochs=2, seed=20261021, resume=true)))
        latest = TOML.parsefile(joinpath(checkpoints_dir(mismatch), "latest.toml"))["path"]
        header_path = joinpath(checkpoints_dir(mismatch), latest, "checkpoint.toml")
        header = TOML.parsefile(header_path)
        header["schema_version"] = CHECKPOINT_SCHEMA_VERSION + 1
        open(io -> TOML.print(io, header), header_path, "w")
        @test occursin("schema_version", message(run(mismatch; resume=true)))
    end
end

# The tiny problem with monitored targets: the density and the total reduced potential of its
#   ensemble and, with `other`, the energy of a second ensemble that only they read.
function monitored_problem(; other=false)
    fitted = tiny_problem()
    liquid = fitted.ensembles.liquid
    monitored = AbstractTarget[
        AverageTarget(liquid, DensityLogger(1); states="T300", reference=1.0u"kg/L",
                      scale=0.01u"kg/L", family=:density, labels=["density_T300"]),
        AverageTarget(liquid, ReducedPotential(per=1); states=:all,
                      reference=fill(-90.0, 3) .* u"kJ/mol", scale=15.0u"kJ/mol",
                      family=:total_energy, labels=["total_energy_T$(T)" for T in TEMPERATURES])]
    ensembles = other ? (; liquid, other=water_ensemble()) : (; liquid)
    other && push!(monitored, AverageTarget(
        ensembles.other, ReducedPotential(per=3); states=:all,
        reference=fill(-30.0, 3) .* u"kJ/mol", scale=5.0u"kJ/mol", family=:other_energy,
        labels=["other_energy_T$(T)" for T in TEMPERATURES]))
    return RefinementProblem(; ensembles, targets=fitted.targets, parameters=fitted.parameters,
                             split=fitted.split, monitored)
end

@testset "monitored targets" begin
    @testset "target set" begin
        set = monitored_problem(other=true).target_set
        # Monitored targets are replayed without gradients, and an ensemble only they read
        #   gates nothing and stays out of the chain.
        @test set.legs[:liquid].gradient_names == tiny_problem().target_set.legs[:liquid].gradient_names
        @test isempty(set.legs[:other].gradient_names)
        @test fitted_legs(set) == (:liquid,)
        # Monitored averages add no ESS target state.
        liquid = tiny_problem().ensembles.liquid
        energy = AverageTarget(liquid, ReducedPotential(per=3); states="T290", reference=0.0,
                               scale=1.0, family=:energy, labels=["energy"])
        density = AverageTarget(liquid, DensityLogger(1); states="T310", reference=1.0,
                                scale=0.1, family=:density, labels=["density"])
        @test required_replay_target_states(TargetSet(
            [energy]; ensembles=(; liquid), monitored=[density]), nothing, :liquid) == [1]
        # A family is fitted or monitored; labels are unique across both.
        @test_throws ArgumentError TargetSet([energy]; ensembles=(; liquid),
                                             monitored=[AverageTarget(liquid, DensityLogger(1);
            states="T310", reference=1.0, scale=0.1, family=:energy, labels=["density"])])
        @test_throws ArgumentError TargetSet([energy]; ensembles=(; liquid),
                                             monitored=[AverageTarget(liquid, DensityLogger(1);
            states="T310", reference=1.0, scale=0.1, family=:density, labels=["energy"])])
        # Training and validation problems must monitor the same targets.
        @test_throws ArgumentError check_validation_problem(monitored_problem(), tiny_problem())
        @test isnothing(check_validation_problem(monitored_problem(), monitored_problem()))
    end

    root = mktempdir()
    run_kwargs = (; n_epochs=1, n_validation_epochs=1, seed=20261021)
    plain = joinpath(root, "plain")
    refine!(tiny_problem, ALGORITHM; run_dir=plain, run_kwargs...)

    @testset "monitored targets do not change the fit" begin
        dir = joinpath(root, "monitored")
        refine!(monitored_problem, ALGORITHM; run_dir=dir, run_kwargs...)
        # The loss, the chain, the split checks and the identifiability report are the
        #   plain run's, bit for bit (the monitored observables consume no random numbers).
        plain_rows, rows = history_rows(plain), history_rows(dir)
        for file in ("fresh_losses.csv", "optimizer_events.csv", "optimizer_targets.csv",
                     "optimizer_parameters.csv", "optimizer_monitoring.csv",
                     "split_diagnostics.csv", "identifiability.csv",
                     "archive_reachability.csv", "validity_diagnostics.csv")
            @test rows[file] == plain_rows[file]
        end
        @test checkpoint_files(dir)["epoch-001/parameters.csv"] ==
              checkpoint_files(plain)["epoch-001/parameters.csv"]
        # Recorded: every monitored entry at every evaluation.
        values = csv_table(joinpath(dir, "target_values.csv"))
        @test filter(row -> row["monitored"] == "false", values) ==
              csv_table(joinpath(plain, "target_values.csv"))
        monitored = filter(row -> row["monitored"] == "true", values)
        @test sort(unique(row["epoch"] for row in monitored)) == ["1", "2"]
        @test count(row -> row["epoch"] == "1", monitored) == 4
        @test all(row -> isfinite(parse(Float64, row["value"])) &&
                         isfinite(parse(Float64, row["standard_error"])), monitored)
    end

    @testset "an ensemble only monitored targets read" begin
        dir = joinpath(root, "other")
        refine!(() -> monitored_problem(other=true), ALGORITHM; run_dir=dir, run_kwargs...)
        values = csv_table(joinpath(dir, "target_values.csv"))
        other = filter(row -> row["ensemble"] == "other", values)
        @test length(other) == 6 && all(row -> row["monitored"] == "true", other)
        # It is sampled and carried, and is in no report of the fit.
        @test isfile(joinpath(checkpoints_dir(dir), "epoch-001", "ensemble-other.toml"))
        @test all(row -> row["ensemble"] != "other",
                  csv_table(joinpath(dir, "identifiability.csv")))
    end

    @testset "initial parameters" begin
        problem = tiny_problem()
        start = Dict(collect(problem.container))
        start["atom_tip3p-O_σ"] *= 1.01
        dir = joinpath(root, "start")
        # Given as a function: called by the setup only.
        refine!(tiny_problem, ALGORITHM; run_dir=dir, run_kwargs..., n_validation_epochs=0,
                initial_parameters=() -> start, initial_parameters_source="stage-1/epoch-007")
        epoch(n, file) = Dict(read_named_values(joinpath(
            checkpoints_dir(dir), checkpoint_dirname(n), file)))
        @test epoch(0, "parameters.csv") == start
        # The regularisation reference stays the problem's (force-field) values.
        reference = Dict(name => problem.container[name] for name in problem.active_names)
        @test epoch(0, "regularization_reference.csv") == reference
        @test epoch(1, "regularization_reference.csv") == reference
        # The first epoch samples and evaluates the given parameters.
        first_values(run) = [row["value"] for row in csv_table(joinpath(run, "target_values.csv"))
                             if row["epoch"] == "1"]
        @test first_values(dir) != first_values(plain)
        # Refused: a missing or unknown name, or a changed parameter that is not trained.
        message(parameters) = try
            refine!(tiny_problem, ALGORITHM; run_dir=mktempdir(), run_kwargs...,
                    initial_parameters=parameters)
            ""
        catch err
            err isa ArgumentError ? err.msg : rethrow()
        end
        @test occursin("missing: [\"atom_tip3p-O_σ\"]",
                       message(filter(p -> first(p) != "atom_tip3p-O_σ", start)))
        @test occursin("unknown: [\"atom_absent\"]", message(merge(start, Dict("atom_absent" => 1.0))))
        @test occursin("atom_tip3p-H_σ", message(merge(start, Dict("atom_tip3p-H_σ" => 0.1))))
    end
end

# `n_epochs = 0`: no training; the validation epochs evaluate the starting parameters.
@testset "evaluation only (n_epochs = 0)" begin
    dir = joinpath(mktempdir(), "evaluation")
    result = refine!(tiny_problem, ALGORITHM; run_dir=dir, n_epochs=0, n_validation_epochs=1,
                     seed=20261021)
    @test [(r.epoch, r.validation) for r in result.epochs] == [(1, true)]
    record = only(result.epochs)
    @test record.evaluation_accepted && record.accepted_proposals == 0 &&
          record.stop_reason == :no_chain
    @test isnothing(result.best_epoch) && result.best_loss == Inf
    header = TOML.parsefile(joinpath(checkpoints_dir(dir), "epoch-001", "checkpoint.toml"))
    @test (header["evaluated_epoch"], header["validation"]) == (0, true)
    parameters(n) = Dict(read_named_values(joinpath(checkpoints_dir(dir), checkpoint_dirname(n),
                                                    "parameters.csv")))
    @test parameters(1) == parameters(0) == Dict(collect(tiny_problem().container)) ==
          Dict(collect(result.parameters))
    # A finished evaluation has nothing left to run; a negative count is refused.
    @test isempty(refine!(tiny_problem, ALGORITHM; run_dir=dir, n_epochs=0,
                          n_validation_epochs=1, seed=20261021,
                          resume=true).epochs)
    @test_throws ArgumentError refine!(tiny_problem, ALGORITHM; run_dir=mktempdir(),
                                       n_epochs=-1, seed=20261021)
end

# A fitted target value less precise than `max_target_standard_error` scales extends the
#   production of the ensembles it reads, but never into a leg's last extension, kept for an
#   invalid evaluation.
@testset "target precision extends production" begin
    with_limit(limit) = ReplayTrustRegion(;
        (name => getfield(ALGORITHM, name) for name in fieldnames(ReplayTrustRegion))...,
        max_target_standard_error=limit)
    function production_rows(limit; production_extensions=2)
        dir = joinpath(mktempdir(), "precision")
        refine!(() -> tiny_problem(; production_extensions), with_limit(limit); run_dir=dir,
                n_epochs=1, n_validation_epochs=0, seed=20261021)
        rows = filter(row -> row["phase"] == "production_checkpoint",
                      csv_table(joinpath(dir, "validity_diagnostics.csv")))
        return [(row["action"], row["decision_reason"]) for row in rows]
    end
    # Two extensions: one for precision, the other kept.
    @test production_rows(1e-9) ==
          [("extend_production", "target_precision"), ("finish_epoch", "optimise")]
    # One extension is kept for an invalid evaluation: no precision extension.
    @test production_rows(1e-9; production_extensions=1) == [("finish_epoch", "optimise")]
end

# The legs a precision extension takes: those the imprecise target reads, with an
#   extension to spare beyond the last.
@testset "imprecise targets choose their own extendable legs" begin
    a, b = water_ensemble(; production_extensions=2), water_ensemble(; production_extensions=2)
    targets = [
        AverageTarget(a, ReducedPotential(per=3); states=:all,
                      reference=fill(-30.0, 3) .* u"kJ/mol", scale=5.0u"kJ/mol",
                      family=:energy, labels=["a_T$(T)" for T in TEMPERATURES]),
        AverageTarget(b, ReducedPotential(per=3); states="T300", reference=-30.0u"kJ/mol",
                      scale=2.0u"kJ/mol", family=:other, labels=["b_T300"])]
    set = TargetSet(targets; ensembles=(; a, b))
    run(ens, leg, used) = TSSEnsembleRun(ens, leg, nothing, (;), nothing, nothing, used, 1, false)
    runs(used_a, used_b) = (; a=run(a, :a, used_a), b=run(b, :b, used_b))
    # Entry scales 5, 5, 5, 2: errors of 1 are 0.2 and 0.5 scales.
    diagnostic = (; standard_errors=[1.0, 1.0, 1.0, 1.0])
    legs(limit; used_a=0, used_b=0, chosen_runs=runs(used_a, used_b)) =
        imprecise_target_legs(diagnostic, set, chosen_runs, limit).legs
    @test legs(0.1) == [:a, :b]
    @test legs(0.3) == [:b]
    @test legs((; energy=0.1)) == [:a]
    @test legs((; other=0.6)) == Symbol[] && legs(Inf) == Symbol[]
    found = imprecise_target_legs(diagnostic, set, runs(0, 0), 0.3)
    @test [e.label for e in found.entries] == ["b_T300"] && only(found.entries).ratio ≈ 0.5
    # A leg with only its last extension left is not extended for precision, nor a leg
    #   that sits out the epoch (not among the runs).
    @test legs(0.1; used_a=1) == [:b]
    @test legs(0.1; used_a=1, used_b=2) == Symbol[]
    @test legs(0.1; chosen_runs=(; a=run(a, :a, 0))) == [:a]
    # An evaluation without per-entry errors (invalid) asks for nothing.
    @test isempty(imprecise_target_legs((; standard_errors=Float64[]), set, runs(0, 0), 0.1).legs)
end

# The fresh loss's noise floor is the loss at residuals SE/scale over the fitted entries
#   (family weights included, monitored targets not), and the chain's loss-change SE is the
#   SE of the summed family changes.
@testset "noise floor and predicted loss-change SE of a run" begin
    fitted = tiny_problem()
    liquid = fitted.ensembles.liquid
    targets = [only(fitted.targets),
               AverageTarget(liquid, ReducedPotential(per=1); states=:all,
                             reference=fill(-90.0, 3) .* u"kJ/mol", scale=15.0u"kJ/mol",
                             family=:total_energy,
                             labels=["total_energy_T$(T)" for T in TEMPERATURES])]
    monitored = [AverageTarget(liquid, DensityLogger(1); states="T300", reference=1.0u"kg/L",
                               scale=0.01u"kg/L", family=:density, labels=["density_T300"])]
    problem = RefinementProblem(; ensembles=(; liquid), targets, monitored,
                                parameters=fitted.parameters,
                                family_weights=Dict(:energy => 1.0, :total_energy => 3.0),
                                split=SplitValidation(targets; tolerance_scale=1e6))
    dir = joinpath(mktempdir(), "noise_floor")
    refine!(() -> problem, ALGORITHM; run_dir=dir, n_epochs=2, n_validation_epochs=0,
            seed=20261021)
    convergence = csv_table(joinpath(dir, "convergence.csv"))
    values = csv_table(joinpath(dir, "target_values.csv"))
    weights = Dict("energy" => 1 / 4, "total_energy" => 3 / 4)
    for row in convergence
        entries = filter(r -> r["epoch"] == row["epoch"] && r["monitored"] == "false", values)
        @test length(entries) == 6
        expected = sum(entries) do r
            n = count(x -> x["family"] == r["family"], entries)
            weights[r["family"]] / n *
                (parse(Float64, r["standard_error"]) / parse(Float64, r["scale"]))^2
        end
        @test parse(Float64, row["noise_floor"]) ≈ expected rtol=1e-10
    end
    # A chain's prediction is calibrated at the next epoch, one row per fitted family: its
    #   loss change is the sum of the family changes, and the SE of a sum lies between the
    #   difference and the sum of the family SEs. Whether an epoch's chain made a
    #   prediction depends on the run; chain_diagnostics_checks.jl tests the family split
    #   on constructed inputs.
    calibration = csv_table(joinpath(dir, "replay_calibration.csv"))
    for row in convergence
        chain = filter(r -> r["epoch"] == string(parse(Int, row["epoch"]) + 1), calibration)
        isempty(chain) && continue
        @test sort([r["family"] for r in chain]) == ["energy", "total_energy"]
        @test parse(Float64, row["predicted_change"]) ≈
              sum(parse(Float64, r["predicted_change"]) for r in chain)
        family_se = [parse(Float64, r["change_se"]) for r in chain]
        total_se = parse(Float64, row["predicted_change_se"])
        @test abs(family_se[1] - family_se[2]) - 1e-12 <= total_se <= sum(family_se) + 1e-12
    end
end

@testset "an epoch whose chain keeps no step resamples" begin
    # A minimum step norm no direction reaches: every chain stops at once, without a step.
    no_step = ReplayTrustRegion(; merge(
        NamedTuple(name => getfield(ALGORITHM, name) for name in fieldnames(ReplayTrustRegion)),
        (; min_step_norm=1e6, max_no_step_epochs=2))...)
    dir = joinpath(mktempdir(), "resampled")
    run = refine!(tiny_problem, no_step; run_dir=dir, n_epochs=6, n_validation_epochs=1,
                  seed=20261021)
    # Two epochs resample with unchanged parameters; the third such epoch ends training.
    @test [(r.epoch, r.validation) for r in run.epochs] ==
          [(1, false), (2, false), (3, false), (4, true)]
    @test all(r -> r.accepted_proposals == 0 && r.stop_reason == :step_too_small,
              filter(r -> !r.validation, run.epochs))
    @test all(read_checkpoint_parameters(dir, e) == read_checkpoint_parameters(dir, 0)
              for e in 1:3)
    @test [TOML.parsefile(joinpath(checkpoints_dir(dir), "epoch-00$(e)", "checkpoint.toml"))[
               "no_step_epochs"] for e in 1:3] == [1, 2, 3]
    # Each epoch sampled afresh: the same parameters, three different fresh losses.
    fresh = [row["loss"] for row in csv_table(joinpath(dir, "fresh_losses.csv"))]
    @test allunique(fresh[1:3])
end

checkpoint_header(dir, e) = TOML.parsefile(joinpath(checkpoints_dir(dir), checkpoint_dirname(e),
                                                    "checkpoint.toml"))
checkpoint_named(dir, e, file) = Dict(read_named_values(joinpath(
    checkpoints_dir(dir), checkpoint_dirname(e), file)))
checkpoint_charges(dir, e, file) = TOML.parsefile(joinpath(
    checkpoints_dir(dir), checkpoint_dirname(e), file))

@testset "a pending jump in a run: rejection, acceptance, training ending on C" begin
    # A pending jump is written by hand into the checkpoint of a run's last training epoch
    #   (which never jumps): C is that checkpoint's parameters and charge model, B is C with
    #   the oxygen's σ raised by 1 %. The stored start loss fixes the judgement whatever the
    #   sampled loss at B and its SE: far below every fresh loss, B is rejected; far above,
    #   it is kept. jump_step_checks.jl tests the jump step and the judgement rule
    #   themselves; this tests how a run carries a pending jump through its checkpoints.
    root = mktempdir()
    seed = 20261021
    charged() = tiny_problem(charges=TINY_QEQ)
    base = joinpath(root, "base")
    refine!(charged, EXPECTED_LOSS_ALGORITHM; run_dir=base, n_epochs=1, n_validation_epochs=0,
            seed)
    pending_epoch, judged_epoch = 1, 2
    events(dir) = [(r["epoch"], r["event"], r["reason"], r["consequence"])
                   for r in csv_table(joinpath(dir, "epoch_events.csv"))]
    judgements(dir) = [(r["epoch"], r["decision"])
                       for r in csv_table(joinpath(dir, "jump_steps.csv"))
                       if r["event"] == "judgement"]
    function with_pending_jump(name, loss_start)
        dir = interrupted_copy(base, joinpath(root, name), pending_epoch)
        checkpoint = joinpath(checkpoints_dir(dir), checkpoint_dirname(pending_epoch))
        file(name) = joinpath(checkpoint, name)
        @test !haskey(TOML.parsefile(file("checkpoint.toml"))["jump"], "pending")
        cp(file("parameters.csv"), file("jump_fallback_parameters.csv"))
        cp(file("charge_model.toml"), file("jump_fallback_charge_model.toml"))
        named = read_named_values(file("parameters.csv"))
        write_named_values(file("parameters.csv"), first.(named),
                           [name == "atom_tip3p-O_σ" ? 1.01value : value
                            for (name, value) in named])
        header = TOML.parsefile(file("checkpoint.toml"))
        header["jump"]["pending"] = Dict{String,Any}(
            "loss_start" => loss_start, "loss_start_se" => 0.0, "predicted_change" => -1.0,
            "delta_s" => 1.0)
        write(file("checkpoint.toml"), toml_string(header))
        return dir
    end
    fallback = checkpoint_named(base, pending_epoch, "parameters.csv")
    fallback_charges = checkpoint_charges(base, pending_epoch, "charge_model.toml")

    # Rejected: the judging epoch samples B, runs no chain, and its checkpoint returns to C
    #   with C's charge model.
    rejecting = with_pending_jump("rejecting", -1e9)
    @test checkpoint_named(rejecting, pending_epoch, "parameters.csv") != fallback
    run = refine!(charged, EXPECTED_LOSS_ALGORITHM; run_dir=rejecting, n_epochs=judged_epoch,
                  n_validation_epochs=0, seed, resume=true)
    @test only(run.epochs).stop_reason == :no_chain
    @test judgements(rejecting) == [(string(judged_epoch), "reject")]
    @test any(e -> e[1:2] == (string(judged_epoch), "jump_rejected"), events(rejecting))
    @test checkpoint_named(rejecting, judged_epoch, "parameters.csv") == fallback
    @test checkpoint_charges(rejecting, judged_epoch, "charge_model.toml") == fallback_charges
    @test !haskey(checkpoint_header(rejecting, judged_epoch)["jump"], "pending")

    # Kept: the judging epoch continues from B as from any sampled point.
    keeping = with_pending_jump("keeping", 1e9)
    refine!(charged, EXPECTED_LOSS_ALGORITHM; run_dir=keeping, n_epochs=judged_epoch,
            n_validation_epochs=0, seed, resume=true)
    @test judgements(keeping) == [(string(judged_epoch), "accept")]
    @test !any(e -> e[2] == "jump_rejected", events(keeping))
    @test !haskey(checkpoint_header(keeping, judged_epoch)["jump"], "pending")

    # Training ended at the jump's epoch: the unjudged B is dropped, and the result and the
    #   validation epoch are C, with C's charge model; the end is recorded once.
    stopped = with_pending_jump("stopped", 0.0)
    result = refine!(charged, EXPECTED_LOSS_ALGORITHM; run_dir=stopped, n_epochs=pending_epoch,
                     n_validation_epochs=1, seed, resume=true)
    validation_epoch = pending_epoch + 1
    @test [(r.epoch, r.validation) for r in result.epochs] == [(validation_epoch, true)]
    @test Dict(name => value for (name, value) in result.parameters) == fallback
    # The validation checkpoint holds the values its systems were built with (Float32).
    validated = checkpoint_named(stopped, validation_epoch, "parameters.csv")
    @test keys(validated) == keys(fallback) &&
          all(isapprox(validated[k], fallback[k]; rtol=1e-6) for k in keys(fallback))
    @test checkpoint_charges(stopped, validation_epoch, "charge_model.toml") == fallback_charges
    unjudged = (string(pending_epoch), "jump_unjudged", "training_ended",
                "final_parameters_chain_end")
    @test count(==(unjudged), events(stopped)) == 1
    again = refine!(charged, EXPECTED_LOSS_ALGORITHM; run_dir=stopped, n_epochs=pending_epoch,
                    n_validation_epochs=1, seed, resume=true)
    @test isempty(again.epochs) &&
          Dict(name => value for (name, value) in again.parameters) == fallback
    @test count(==(unjudged), events(stopped)) == 1
end
