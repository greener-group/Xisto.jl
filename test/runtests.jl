using Test

# Each test file runs in its own Julia process: the example scripts define clashing
# globals (`ff`, `FT`, `DT`, ...), so files that include them cannot share a process.
#
# Groups:
# - `unit`: no example loaded; always run.
# - `examples`: include an example script; run when XISTO_INPUT_DIR (default: the
#   repository root) holds the untracked `ffields/` and `structures/` inputs.
# - `slow`: files that take minutes (examples, or several `refine!` epochs); also need
#   XISTO_SLOW_TESTS=1.
#
# The examples use the GPU when CUDA is installed in the default environment and
# functional (CUDA_VISIBLE_DEVICES selects it); XISTO_TEST_CUDA=0 runs them on CPU arrays.
const TEST_GROUPS = (
    unit=[
        "backend_checks.jl",
        "convergence_checks.jl",
        "ess_policy_checks.jl",
        "fisher_damping_checks.jl",
        "fit_parameters_checks.jl",
        "jump_step_checks.jl",
        "leg_concurrency_checks.jl",
        "objective_line_search_checks.jl",
        "observable_checks.jl",
        "target_checks.jl",
        "parameter_container_checks.jl",
        "pme_gradient_threading_checks.jl",
        "production_decision_checks.jl",
        "refine_checks.jl",
        "replay_test_split_checks.jl",
        "retention_retry_checks.jl",
        "secant_compressibility_checks.jl",
        "system_conversion_checks.jl",
        "tip3pfb_targets_checks.jl",
        "trust_region_step_checks.jl",
        "tss_ensemble_checks.jl",
    ],
    examples=[
        "alchemical_state_checks.jl",
        "coordinate_map_checks.jl",
        "coordinate_map_gradient_checks.jl",
        "dispersion_correction_checks.jl",
        "finite_difference_checks.jl",
        "finite_difference_ethanol_checks.jl",
        "parameterization_checks.jl",
        "validity_checks.jl",
    ],
    slow=[
        "chain_diagnostics_checks.jl",
        "epoch_driver_checks.jl",
        "equilibration_checks.jl",
    ],
)

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const INPUT_DIR = get(ENV, "XISTO_INPUT_DIR", REPOSITORY_ROOT)
const HAVE_INPUTS = all(isdir, joinpath.(INPUT_DIR, ("ffields", "structures")))
const RUN_SLOW = get(ENV, "XISTO_SLOW_TESTS", "0") == "1"
const TEST_THREADS = parse(Int, get(ENV, "XISTO_TEST_THREADS", "4"))
const USE_CUDA = get(ENV, "XISTO_TEST_CUDA", "1") == "1"
const CHECK_BOUNDS = get(ENV, "XISTO_TEST_CHECK_BOUNDS", "0") == "1"
const DEPWARN = get(ENV, "XISTO_TEST_DEPWARN", "0") == "1"

function test_environment()
    env = copy(ENV)
    # Unsupported force-field XML entries fail instead of warning.
    get!(env, "MOLLY_STRICTNESS", "error")
    if USE_CUDA
        # CUDA is not a package dependency. `Pkg.test` drops the default environment
        # from the load path; stack it back, as `--project=.` does, so that the examples
        # find CUDA there and use the GPU when it is functional.
        env["JULIA_LOAD_PATH"] = join(unique([LOAD_PATH..., "@v#.#", "@stdlib"]),
                                      Sys.iswindows() ? ';' : ':')
    else
        # Examples then see a non-functional CUDA and use CPU arrays.
        env["CUDA_VISIBLE_DEVICES"] = ""
    end
    return env
end

function run_test_file(file, env)
    # `Pkg.test` forces --check-bounds=yes and --depwarn=yes, and `Base.julia_cmd()` passes
    # them on; the later flags below override them unless XISTO_TEST_CHECK_BOUNDS=1 or
    # XISTO_TEST_DEPWARN=1. With --depwarn=yes every deprecated call takes a backtrace,
    # which doubles the run time of files with deprecated calls in hot loops.
    check_bounds = CHECK_BOUNDS ? `--check-bounds=yes` : `--check-bounds=auto`
    depwarn = DEPWARN ? `--depwarn=yes` : `--depwarn=no`
    cmd = `$(Base.julia_cmd()) $check_bounds $depwarn --project=$(Base.active_project())
           --threads=$TEST_THREADS $(joinpath(@__DIR__, file))`
    started = time()
    passed = success(pipeline(Cmd(cmd; env, dir=REPOSITORY_ROOT); stdout, stderr))
    return (; file, passed, seconds=round(Int, time() - started))
end

files = copy(TEST_GROUPS.unit)
if !HAVE_INPUTS
    @info "Skipping the `examples` and `slow` groups: no ffields/ and structures/ under " *
          "XISTO_INPUT_DIR=$INPUT_DIR"
else
    append!(files, TEST_GROUPS.examples)
    RUN_SLOW ? append!(files, TEST_GROUPS.slow) :
        @info "Skipping the `slow` group; set XISTO_SLOW_TESTS=1 to run it"
end

env = test_environment()
results = map(files) do file
    @info "Running $file"
    run_test_file(file, env)
end

for r in results
    println(rpad(r.file, 40), r.passed ? "pass" : "FAIL", "  ", r.seconds, " s")
end

@testset "Xisto" begin
    for r in results
        @testset "$(r.file)" begin
            @test r.passed
        end
    end
end
