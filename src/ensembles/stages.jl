export TSSStage

"""
    TSSStage(; duration, n_replicas=1, frame_interval=nothing, max_extensions=0,
             extension=duration)

Sampling effort of one TSS stage of a [`TSSEnsemble`](@ref) (adaptive or production), in
physical time. `frame_interval` is the stride of the replay archive and of the
frame-paired loggers. `max_extensions` bounds how often the stage may be repeated
(adaptive: a fresh attempt of `duration`) or extended (production: by `extension`).
`frame_interval` and `extension` are ignored for the adaptive stage.

The times are converted to TSS cycles and MD steps with the ensemble's `dt`, `n_md_steps`
and `self_adjustment_steps` (see [`stage_schedule`](@ref)).
"""
struct TSSStage{D,E,F}
    duration::D
    n_replicas::Int
    frame_interval::F
    max_extensions::Int
    extension::E
end

function TSSStage(; duration, n_replicas=1, frame_interval=nothing, max_extensions=0,
                  extension=duration)
    duration > zero(duration) ||
        throw(ArgumentError("duration must be positive, got $(duration)"))
    extension > zero(extension) ||
        throw(ArgumentError("extension must be positive, got $(extension)"))
    n_replicas > 0 || throw(ArgumentError("n_replicas must be positive, got $(n_replicas)"))
    isnothing(frame_interval) || frame_interval > zero(frame_interval) ||
        throw(ArgumentError("frame_interval must be positive, got $(frame_interval)"))
    max_extensions >= 0 ||
        throw(ArgumentError("max_extensions must be non-negative, got $(max_extensions)"))
    return TSSStage(duration, Int(n_replicas), frame_interval, Int(max_extensions),
                    extension)
end

"""
    TSSStageSchedule(; n_cycles, n_md_steps, self_adjustment_steps=1, n_replicas=1,
                     frame_interval=nothing, max_extensions=0, extension_cycles=n_cycles)

Internal: a [`TSSStage`](@ref) converted to counts. `n_cycles`, `n_md_steps` and
`self_adjustment_steps` are the `TSSSimulation` keywords, `frame_interval` is the logger
and replay-frame stride in MD steps (`nothing` for an adaptive stage) and
`extension_cycles` is the length of one extension.
"""
struct TSSStageSchedule
    n_cycles::Int
    n_md_steps::Int
    self_adjustment_steps::Int
    n_replicas::Int
    frame_interval::Union{Nothing,Int}
    max_extensions::Int
    extension_cycles::Int
end

function TSSStageSchedule(; n_cycles, n_md_steps, self_adjustment_steps=1, n_replicas=1,
                          frame_interval=nothing, max_extensions=0,
                          extension_cycles=n_cycles)
    n_cycles > 0 || throw(ArgumentError("n_cycles must be positive, got $(n_cycles)"))
    n_md_steps > 0 || throw(ArgumentError("n_md_steps must be positive, got $(n_md_steps)"))
    self_adjustment_steps > 0 || throw(ArgumentError(
        "self_adjustment_steps must be positive, got $(self_adjustment_steps)"))
    n_replicas > 0 || throw(ArgumentError("n_replicas must be positive, got $(n_replicas)"))
    isnothing(frame_interval) || frame_interval > 0 ||
        throw(ArgumentError("frame_interval must be positive, got $(frame_interval)"))
    max_extensions >= 0 ||
        throw(ArgumentError("max_extensions must be non-negative, got $(max_extensions)"))
    extension_cycles > 0 || throw(ArgumentError(
        "extension_cycles must be positive, got $(extension_cycles)"))
    return TSSStageSchedule(
        Int(n_cycles), Int(n_md_steps), Int(self_adjustment_steps), Int(n_replicas),
        isnothing(frame_interval) ? nothing : Int(frame_interval), Int(max_extensions),
        Int(extension_cycles))
end

"""
    stage_schedule(stage::TSSStage, dt, n_md_steps, self_adjustment_steps; frozen)

Convert `stage` to a [`TSSStageSchedule`](@ref) with its rounding: cycles by
[`tss_cycles`](@ref), the frame stride by [`frame_log_steps`](@ref). A frozen stage needs
a `frame_interval`; a duration, or a frozen stage's extension, shorter than one cycle is an
error. An adaptive stage repeats its full duration, so its `extension_cycles = n_cycles`.
"""
function stage_schedule(stage::TSSStage, dt, n_md_steps, self_adjustment_steps; frozen)
    function cycles(time, name)
        n = tss_cycles(time, dt, n_md_steps, self_adjustment_steps)
        n > 0 || throw(ArgumentError(
            "stage $(name) $(time) is shorter than one TSS cycle " *
            "($(self_adjustment_steps) × $(n_md_steps) steps of $(dt))"))
        return n
    end
    frame_interval = if frozen
        isnothing(stage.frame_interval) &&
            throw(ArgumentError("a production stage needs a frame_interval"))
        frame_log_steps(stage.frame_interval, dt)
    else
        nothing
    end
    n_cycles = cycles(stage.duration, "duration")
    return TSSStageSchedule(;
        n_cycles, n_md_steps, self_adjustment_steps, stage.n_replicas, frame_interval,
        stage.max_extensions,
        extension_cycles=frozen ? cycles(stage.extension, "extension") : n_cycles)
end

"""Convert a physical duration to the number of MD integration steps of length `dt`."""
phase_steps(time, dt) = Int(floor(time / dt))

"""Convert a physical duration to complete TSS cycles."""
tss_cycles(time, dt, n_md_steps, self_adjustment_steps) =
    Int(floor(phase_steps(time, dt) / (self_adjustment_steps * n_md_steps)))

"""Logger stride, in MD steps of length `dt`, for a requested physical interval."""
frame_log_steps(interval, dt) = max(1, Int(floor(interval / dt)))
