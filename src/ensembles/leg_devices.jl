# Leg placement (`refine!`'s `leg_devices`): the device that holds each leg's systems and
#   runs its sampling, and the concurrent sampling of the legs of an epoch.

# Defined by the CUDA extension (ext/XistoCUDAExt.jl), loaded with CUDA.
function cuda_array_type end
function cuda_device_count end
function with_cuda_device end
function cuda_array_ordinal end

"""
Throw an `ArgumentError` unless `leg_devices` (see [`refine!`](@ref)) is `nothing` or a
`NamedTuple` or dictionary whose placements are `:cpu`, `:keep` or the ordinal of a visible
CUDA device (with CUDA loaded), and `max_concurrent_legs` is `nothing` or positive.
"""
function check_leg_devices(leg_devices, max_concurrent_legs)
    isnothing(max_concurrent_legs) || max_concurrent_legs >= 1 || throw(ArgumentError(
        "max_concurrent_legs must be positive, got $(max_concurrent_legs)"))
    isnothing(leg_devices) && return nothing
    leg_devices isa Union{NamedTuple,AbstractDict} || throw(ArgumentError(
        "leg_devices must be a NamedTuple or a dictionary by leg, got $(repr(leg_devices))"))
    for (leg, placement) in pairs(leg_devices)
        placement === :cpu || placement === :keep ||
            (placement isa Integer && placement >= 0) || throw(ArgumentError(
                "leg_devices: the placement of $(leg) must be :cpu, :keep or a 0-based " *
                "CUDA device ordinal, got $(repr(placement))"))
    end
    ordinals = sort!(unique(Int[p for p in values(leg_devices) if p isa Integer]))
    isempty(ordinals) && return nothing
    isnothing(Base.get_extension(@__MODULE__, :XistoCUDAExt)) && throw(ArgumentError(
        "leg_devices places legs on CUDA devices $(ordinals), but CUDA is not loaded: " *
        "`using CUDA` before refine!"))
    n = cuda_device_count()
    missing_devices = filter(>=(n), ordinals)
    isempty(missing_devices) || throw(ArgumentError(
        "leg_devices: no CUDA device $(join(missing_devices, ", ")); $(n) visible"))
    return nothing
end

"""
The placement of every leg of `legs` by `leg_devices` (checked by
[`check_leg_devices`](@ref)): its own entry, else the `default` entry, else `:keep`. An
`ArgumentError` names entries that are neither a leg nor `default`. `nothing` for
`nothing`.
"""
function leg_placements(legs, leg_devices)
    isnothing(leg_devices) && return nothing
    given = Dict{Symbol,Any}(Symbol(leg) => placement for (leg, placement) in pairs(leg_devices))
    unknown = sort!(collect(setdiff(keys(given), (legs..., :default))))
    isempty(unknown) || throw(ArgumentError(
        "leg_devices names $(unknown), which are not legs of the problem; its legs are " *
        "$(collect(legs)) (and `default` sets the unlisted ones)"))
    default = get(given, :default, :keep)
    return NamedTuple{Tuple(legs)}(map(leg -> get(given, leg, default), Tuple(legs)))
end

"""
Run `f()` with the device of `placement` selected in this task: for a CUDA ordinal,
`CUDA.device!` (task-local; restored afterwards), so that the arrays the leg allocates
(`similar`, `copy` and `deepcopy` of a `CuArray` allocate on the task's device, not the
source's) and its kernels are on that device. `:cpu`, `:keep` and `nothing` select none.
"""
with_leg_device(f, placement::Union{Nothing,Symbol}) = f()
with_leg_device(f, ordinal::Integer) = with_cuda_device(f, ordinal)

"""
The device a leg of `ens` placed by `placement` runs under: `placement` itself, except that
`:keep` becomes the CUDA ordinal of the templates' arrays when they are on a GPU, so that a
task that ran another leg on another device switches back to the templates' device.
"""
function run_device(ens::TSSEnsemble, placement)
    placement === :keep || return placement
    isnothing(Base.get_extension(@__MODULE__, :XistoCUDAExt)) && return placement
    ordinal = cuda_array_ordinal(first(ens.thermo_states).system.coords)
    return something(ordinal, placement)
end

"""The device each leg of `ensembles` runs under ([`run_device`](@ref)), by leg."""
run_devices(ensembles::NamedTuple, placements) = isnothing(placements) ? nothing :
    NamedTuple{keys(ensembles)}(map(leg -> run_device(getproperty(ensembles, leg),
                                                      getproperty(placements, leg)),
                                    keys(ensembles)))

"""
The ensemble `ens` with its template systems on the device of `placement`, converted by
Molly's `System(sys; array_type)` on that device (through the CPU, as Molly does not move a
system between two GPUs); `:keep` returns `ens`.
"""
function place_leg(ens::TSSEnsemble, placement)
    placement === :keep && return ens
    array_type = placement === :cpu ? Array : cuda_array_type()
    on_cpu(sys) = system_array_type(sys) <: Array ? sys : System(sys; array_type=Array)
    states = with_leg_device(placement) do
        map(ens.thermo_states) do ts
            sys = on_cpu(ts.system)
            thermo_state_with_system(
                ts, array_type === Array ? sys : System(sys; array_type))
        end
    end
    return TSSEnsemble(states, (getfield(ens, name) for name in fieldnames(TSSEnsemble)[2:end])...)
end

"""The ensembles placed by `placements` (by leg; `nothing`: unchanged)."""
placed_ensembles(ensembles::NamedTuple, placements) = isnothing(placements) ? ensembles :
    NamedTuple{keys(ensembles)}(map(leg -> place_leg(getproperty(ensembles, leg),
                                                     getproperty(placements, leg)),
                                    keys(ensembles)))

"""
`f(leg)` for every leg of `legs`, each under its device in `placements` (`with_leg_device`),
on `max_concurrent` (`nothing`: one per leg) tasks that start the legs in leg order; the
results by leg. Once a leg has failed, the legs not yet started are not started and the
running ones finish (tasks cannot be cancelled); then every failure is logged with its
backtrace and the first in leg order is rethrown as the original exception.
"""
function run_leg_tasks(f, legs, placements; max_concurrent=nothing)
    legs = Tuple(legs)
    isempty(legs) && return (;)
    queue = Channel{Symbol}(length(legs))
    foreach(leg -> put!(queue, leg), legs)
    close(queue)
    outcomes = Dict{Symbol,Any}()
    outcomes_lock = ReentrantLock()
    failed = Threads.Atomic{Bool}(false)
    tasks = map(1:min(something(max_concurrent, length(legs)), length(legs))) do _
        Threads.@spawn for leg in queue
            failed[] && break
            outcome = try
                (; value=with_leg_device(() -> f(leg), getproperty(placements, leg)))
            catch err
                failed[] = true
                (; error=err, backtrace=catch_backtrace())
            end
            lock(() -> outcomes[leg] = outcome, outcomes_lock)
        end
    end
    try
        foreach(wait, tasks)
    catch err
        # An interrupt (Ctrl-C) while waiting: start no more legs, let the running ones
        #   finish, so that none writes to the run directory after this returns.
        err isa InterruptException || rethrow()
        failed[] = true
        foreach(wait, tasks)
        rethrow()
    end
    errors = [(leg, outcomes[leg]) for leg in legs
              if haskey(outcomes, leg) && hasproperty(outcomes[leg], :error)]
    if !isempty(errors)
        for (leg, outcome) in errors
            @error "Leg $(leg) failed" exception=(outcome.error, outcome.backtrace)
        end
        throw(last(first(errors)).error)
    end
    return NamedTuple{legs}(map(leg -> outcomes[leg].value, legs))
end
