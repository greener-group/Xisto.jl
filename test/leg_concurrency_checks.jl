using Test

using Molly
using Random
using Unitful
using Xisto
using Xisto: OptimisationHistoryWriter, append_csv_row, archive, epoch_rng,
    internal_settings, leg_placements, place_leg, placed_ensembles, run_device,
    run_ensemble_epoch

include("refine_problem.jl")

#=
Concurrent legs (`refine!`'s `leg_devices`) on CPU arrays: the same sampling, checkpoints and
history as the serial legs, the failure of one leg, the placement checks and the history
writer under concurrent writes. Run with several threads (runtests.jl: 4).
=#

# Two legs of the tiny problem, each with its own energy target; two production extensions,
#   so that a precision limit no archive meets extends both legs once (concurrently).
function two_leg_problem(; failing=nothing, extensions=(liquid=2, warm=2))
    ensembles = (; liquid=water_ensemble(; production_extensions=extensions.liquid),
                 warm=water_ensemble(; production_extensions=extensions.warm))
    if !isnothing(failing)
        ens = getproperty(ensembles, failing)
        fields = Any[getfield(ens, name) for name in fieldnames(TSSEnsemble)]
        fields[findfirst(==(:equilibrate!), fieldnames(TSSEnsemble))] = FailingHook()
        ensembles = merge(ensembles, NamedTuple{(failing,)}((TSSEnsemble(fields...),)))
    end
    targets = [AverageTarget(getproperty(ensembles, leg), ReducedPotential(per=3);
                             states=:all, reference=fill(-30.0, 3) .* u"kJ/mol",
                             scale=5.0u"kJ/mol", family=Symbol(leg, :_energy),
                             labels=["$(leg)_energy_T$(T)" for T in TEMPERATURES])
               for leg in keys(ensembles)]
    return RefinementProblem(; ensembles, targets,
                             parameters=FitParameters(; bounds=SELECTION),
                             split=SplitValidation(targets; tolerance_scale=1e6))
end

struct LegFailure <: Exception end
struct FailingHook end
(::FailingHook)(states, rng; n_threads) = throw(LegFailure())

const PRECISION_ALGORITHM = ReplayTrustRegion(; merge(
    NamedTuple(name => getfield(ALGORITHM, name) for name in fieldnames(ReplayTrustRegion)),
    (; max_target_standard_error=1e-9))...)

frames_equal(a, b) = length(a) == length(b) &&
    all(all(getfield(x, f) == getfield(y, f) for f in fieldnames(typeof(x)))
        for (x, y) in zip(a, b))

# History rows with each file's rows sorted: concurrent legs write theirs in any order.
sorted_rows(dir) = Dict(file => [first(rows); sort(rows[2:end])]
                        for (file, rows) in history_rows(dir))

@testset "serial and concurrent legs sample alike" begin
    Threads.nthreads() > 1 || @warn "one thread: the legs' tasks do not run in parallel"
    problem = two_leg_problem()
    settings = internal_settings(PRECISION_ALGORITHM)
    function epoch_out(leg_devices; max_concurrent_legs=nothing)
        placements = leg_placements(keys(problem.ensembles), leg_devices)
        dir = mktempdir()
        out = run_ensemble_epoch(
            placed_ensembles(problem.ensembles, placements), epoch_rng(20261119, 1);
            targets=problem.target_set, parameter_training=problem.parameters,
            validity_settings=settings.validity, optimiser_settings=settings.optimiser,
            replay_settings=settings.replay, optimise=true,
            equilibration_policy=settings.equilibration_policy,
            replay_tasks=settings.replay_tasks, history_writer=OptimisationHistoryWriter(dir),
            epoch=1, n_threads=1, max_target_standard_error=1e-9,
            leg_devices=placements, max_concurrent_legs)
        return (; out, dir)
    end
    serial = epoch_out(nothing)
    # A precision limit no archive meets extends every leg within its own budget (all but
    #   the last extension, production_decision_checks.jl): once the leg with the smaller
    #   budget has spent it, only the other is extended again.
    let problem = two_leg_problem(; extensions=(liquid=2, warm=3))
        for leg_devices in (nothing, (default=:cpu,))
            placements = leg_placements(keys(problem.ensembles), leg_devices)
            out = run_ensemble_epoch(
                placed_ensembles(problem.ensembles, placements), epoch_rng(20261119, 1);
                targets=problem.target_set, parameter_training=problem.parameters,
                validity_settings=settings.validity, optimiser_settings=settings.optimiser,
                replay_settings=settings.replay, optimise=true,
                equilibration_policy=settings.equilibration_policy,
                replay_tasks=settings.replay_tasks,
                history_writer=OptimisationHistoryWriter(mktempdir()), epoch=1, n_threads=1,
                max_target_standard_error=1e-9, leg_devices=placements)
            @test (out.runs.liquid.production_extensions,
                   out.runs.warm.production_extensions) == (1, 2)
        end
    end
    for (leg_devices, max_concurrent_legs) in (((default=:cpu,), nothing),
                                               ((liquid=:keep, warm=:cpu), 1))
        concurrent = epoch_out(leg_devices; max_concurrent_legs)
        for leg in (:liquid, :warm)
            s, c = getproperty(serial.out.runs, leg), getproperty(concurrent.out.runs, leg)
            # The precision limit extended every leg once, in both modes.
            @test s.production_extensions == c.production_extensions == 1
            @test frames_equal(archive(s).frames, archive(c).frames)
            @test getproperty(serial.out.carry, leg) == getproperty(concurrent.out.carry, leg)
        end
        @test serial.out.result.fresh_loss_diagnostic.loss ==
              concurrent.out.result.fresh_loss_diagnostic.loss
        @test serial.out.result.final_parameters == concurrent.out.result.final_parameters
        @test sorted_rows(serial.dir) == sorted_rows(concurrent.dir)
    end

    # Whole runs, a training and a validation epoch: identical checkpoints and history.
    root = mktempdir()
    run(name; kwargs...) = refine!(two_leg_problem, ALGORITHM; run_dir=joinpath(root, name),
                                   n_epochs=1, n_validation_epochs=1, seed=20261021,
                                   kwargs...)
    plain = run("serial")
    placed = run("concurrent"; leg_devices=Dict(:default => :cpu))
    @test [(r.epoch, r.fresh_loss, r.decision) for r in plain.epochs] ==
          [(r.epoch, r.fresh_loss, r.decision) for r in placed.epochs]
    @test placed.parameters == plain.parameters
    plain_files, placed_files = checkpoint_files(plain.run_dir), checkpoint_files(placed.run_dir)
    @test keys(plain_files) == keys(placed_files)
    @test all(without_versions(plain_files[k]) == without_versions(placed_files[k])
              for k in keys(plain_files))
    @test sorted_rows(plain.run_dir) == sorted_rows(placed.run_dir)
end

@testset "a failing leg" begin
    # The original exception, not a TaskFailedException.
    @test_throws LegFailure refine!(() -> two_leg_problem(failing=:warm), ALGORITHM;
                                    run_dir=mktempdir(), n_epochs=1, seed=1,
                                    leg_devices=(default=:cpu,))
    # One leg at a time, the failing one first: the other one never starts.
    dir = joinpath(mktempdir(), "run")
    @test_throws LegFailure refine!(() -> two_leg_problem(failing=:liquid), ALGORITHM;
                                    run_dir=dir, n_epochs=1, seed=1,
                                    leg_devices=(default=:cpu,), max_concurrent_legs=1)
    @test !isfile(joinpath(dir, "validity_diagnostics.csv"))
end

@testset "placement checks" begin
    run(; run_dir=mktempdir(), kwargs...) = refine!(two_leg_problem, ALGORITHM; run_dir,
                                                    n_epochs=1, seed=1, kwargs...)
    message(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : rethrow() end
    # Refused before the run directory is set up.
    dir = mktempdir()
    @test occursin("[:cold]", message(() -> run(run_dir=dir,
                                                leg_devices=(cold=:cpu, liquid=:cpu))))
    @test isempty(readdir(dir))
    @test occursin(":cpu, :keep or a 0-based CUDA device ordinal",
                   message(() -> run(leg_devices=(liquid=:gpu,))))
    @test occursin("-1", message(() -> run(leg_devices=(liquid=-1,))))
    @test occursin("CUDA is not loaded", message(() -> run(leg_devices=(default=0,))))
    @test occursin("max_concurrent_legs", message(() -> run(max_concurrent_legs=0)))
    @test occursin("NamedTuple or a dictionary", message(() -> run(leg_devices=[:cpu])))
    # Unlisted legs take `default`, else `:keep`.
    @test leg_placements((:a, :b, :c), (a=:cpu, default=1)) == (a=:cpu, b=1, c=1)
    @test leg_placements((:a, :b), Dict("b" => :cpu)) == (a=:keep, b=:cpu)
    ens = water_ensemble()
    @test place_leg(ens, :keep) === ens
    # CPU templates are not rebuilt for :cpu (a rebuild would set up their shared
    #   constraints again); a GPU→CPU conversion can only be checked on a GPU.
    placed = place_leg(ens, :cpu)
    @test all(placed.thermo_states[i].system === ens.thermo_states[i].system
              for i in eachindex(ens.thermo_states))
    # The device a leg runs under: CPU templates kept stay unswitched; an ordinal is kept.
    @test run_device(ens, :keep) === :keep
    @test run_device(ens, :cpu) === :cpu && run_device(ens, 1) == 1
end

@testset "history rows from concurrent tasks" begin
    dir = mktempdir()
    writer = OptimisationHistoryWriter(dir)
    headers = (:epoch, :leg, :index, :text)
    @sync for task in 1:8
        Threads.@spawn for i in 1:200
            append_csv_row(writer, "rows.csv", headers,
                           (; epoch=1, leg="leg$task", index=i, text=repeat("x", 50)))
        end
    end
    lines = readlines(joinpath(dir, "rows.csv"))
    @test first(lines) == "epoch,leg,index,text"
    @test sort(lines[2:end]) == sort(["1,leg$task,$i,$(repeat("x", 50))"
                                      for task in 1:8 for i in 1:200])
end
