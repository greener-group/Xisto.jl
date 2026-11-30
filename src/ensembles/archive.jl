using Molly
using LinearAlgebra
using Unitful

"""
    ReplayFrame

One archived TSS sample: the MD `step`, `replica_index`, CPU `coordinates` and
`boundary`, the `active_state` and `active_window`, the window's global
`state_indices`, the sample's `reduced_potentials` in those states, `log_den` and the
conditional window-state `weights`, as Molly reported them in its `TSSSample`.
"""
struct ReplayFrame{C, B, T}
    step::Int
    replica_index::Int
    coordinates::C
    boundary::B
    active_state::Int
    active_window::Int
    state_indices::Vector{Int}
    reduced_potentials::Vector{T}
    log_den::T
    weights::Vector{T}
end

# Molly reuses the sample's arrays and keeps GPU coordinates on the device: copy everything
function ReplayFrame(sample::Molly.TSSSample)
    return ReplayFrame(
        sample.step,
        sample.replica_index,
        Array(sample.system.coords),
        deepcopy(sample.system.boundary),
        sample.active_state,
        sample.active_window,
        collect(Int, sample.state_indices),
        collect(sample.reduced_potentials),
        sample.log_den,
        collect(sample.weights),
    )
end

"""
    ReplayFrameLogger(frame_interval)

A TSS sample logger for one replica: records a [`ReplayFrame`](@ref) for every sample
whose step is a multiple of `frame_interval`, the initial configuration included, so the
frames pair one to one with a system logger of the same interval.
"""
struct ReplayFrameLogger
    frame_interval::Int
    frames::Vector{ReplayFrame}
end

function ReplayFrameLogger(frame_interval::Integer)
    frame_interval > 0 ||
        throw(ArgumentError("frame_interval must be positive, got $(frame_interval)"))
    return ReplayFrameLogger(Int(frame_interval), ReplayFrame[])
end

function Molly.log_tss_sample!(logger::ReplayFrameLogger, sample::Molly.TSSSample)
    sample.step % logger.frame_interval == 0 && push!(logger.frames, ReplayFrame(sample))
    return logger
end

"""
    ReplayArchive(loggers)

The frames of a frozen TSS run, merged from the per-replica [`ReplayFrameLogger`](@ref)s
by step and then replica, so each replica's frames stay in step order. `values(archive)`
is the frame vector.
"""
struct ReplayArchive
    frame_interval::Int
    frames::Vector{ReplayFrame}
end

function ReplayArchive(loggers::AbstractVector{ReplayFrameLogger})
    isempty(loggers) && throw(ArgumentError("a replay archive needs at least one logger"))
    frame_interval = first(loggers).frame_interval
    all(logger -> logger.frame_interval == frame_interval, loggers) ||
        throw(ArgumentError("replay frame loggers have different frame intervals"))
    frames = reduce(vcat, (logger.frames for logger in loggers); init=ReplayFrame[])
    sort!(frames; by=frame -> (frame.step, frame.replica_index))
    return ReplayArchive(frame_interval, frames)
end

Base.values(archive::ReplayArchive) = archive.frames
Base.length(archive::ReplayArchive) = length(archive.frames)

function replica_logger_values_by_replica(sim, logger_name::Symbol)
    vals = []
    for (replica_i, replica) in pairs(sim.replicas)
        loggers = replica.active_state.active_sys.loggers
        hasproperty(loggers, logger_name) ||
            error("replica $(replica_i) has no $(logger_name) logger")
        push!(vals, collect(values(getproperty(loggers, logger_name))))
    end
    return vals
end

function has_replica_logger(sim, logger_name::Symbol)
    return all(replica -> hasproperty(replica.active_state.active_sys.loggers, logger_name),
               sim.replicas)
end

function replay_logger_values(vals_by_replica::AbstractVector, logger_name::Symbol, frames)
    sample_i = findfirst(vals -> !isempty(vals), vals_by_replica)
    isnothing(sample_i) && error("$(logger_name) logger has no values")

    positions = zeros(Int, length(vals_by_replica))
    vals = Vector{typeof(first(vals_by_replica[sample_i]))}(undef, length(frames))
    for (frame_i, frame) in pairs(frames)
        replica_i = frame.replica_index
        1 <= replica_i <= length(vals_by_replica) ||
            error("replay frame $(frame_i) has invalid replica index $(replica_i)")
        positions[replica_i] += 1
        positions[replica_i] <= length(vals_by_replica[replica_i]) ||
            error("$(logger_name) logger is shorter than replay archive for replica $(replica_i)")
        vals[frame_i] = vals_by_replica[replica_i][positions[replica_i]]
    end

    positions == length.(vals_by_replica) ||
        error("$(logger_name) logger and replay archive have different lengths")
    return vals
end

function replay_logger_values(sim, logger_name::Symbol, frames)
    return replay_logger_values(replica_logger_values_by_replica(sim, logger_name),
                                logger_name, frames)
end

function validate_tss_replay_archive(sim; logger_names=())
    archive = replay_archive(sim)
    isnothing(archive) && error("frozen TSS simulation has no replay archive")
    frames = collect(values(archive))
    isempty(frames) && error("frozen TSS replay archive is empty")

    requested_logger_names = logger_names isa Symbol ? (logger_names,) : Tuple(logger_names)
    logger_values = Dict{Symbol, Any}()
    for logger_name in unique(requested_logger_names)
        has_logger = has_replica_logger(sim, logger_name)
        if !has_logger
            error("frozen TSS simulation has no $(logger_name) logger")
        end
        vals_by_replica = replica_logger_values_by_replica(sim, logger_name)
        length(frames) == sum(length, vals_by_replica) ||
            error("replay archive and $(logger_name) logger have different lengths")
        logger_values[logger_name] =
            replay_logger_values(vals_by_replica, logger_name, frames)
    end

    all(frame -> isfinite(frame.log_den), frames) ||
        error("replay archive contains non-finite log denominators")

    isempty(requested_logger_names) && return frames
    return (frames=frames, logger_values=logger_values)
end
