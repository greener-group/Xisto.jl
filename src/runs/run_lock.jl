# The run lock of `refine!`: one `refine!` call per run directory at a time, and the
#   clean-up of what an interrupted call left.

const SUPERVISOR_LOCK = ".supervisor.lock"

"""
Run `f()` holding the supervisor lock of `run_dir` (`.supervisor.lock`: the holder's PID
and host), so that only one `refine!` call works on a run directory at a time. A lock left
by a process that no longer exists on this host is taken over; a lock held by a live
process, or written on another host, is an `ArgumentError`.
"""
function with_supervisor_lock(f, run_dir)
    path = joinpath(run_dir, SUPERVISOR_LOCK)
    for attempt in 1:2
        file = try
            Base.Filesystem.open(path, Base.Filesystem.JL_O_WRONLY |
                                       Base.Filesystem.JL_O_CREAT | Base.Filesystem.JL_O_EXCL,
                                 0o644)
        catch err
            err isa Base.IOError && err.code == Base.UV_EEXIST || rethrow()
            nothing
        end
        if !isnothing(file)
            try
                write(file, "$(getpid()) $(gethostname())")
            finally
                close(file)
            end
            try
                return f()
            finally
                rm(path; force=true)
            end
        end
        attempt == 1 && stale_supervisor_lock(path) || break
        terminal_warning("Removing the stale supervisor lock ", path, " (",
                         lock_holder(path), " no longer exists)")
        rm(path; force=true)
    end
    throw(ArgumentError(
        "run_dir $(run_dir) is in use by the refine! supervisor $(lock_holder(path)) " *
        "($(SUPERVISOR_LOCK)); remove that file only if that process no longer exists"))
end

lock_holder(path) = begin
    fields = split(try read(path, String) catch; "" end)
    length(fields) == 2 ? "PID $(fields[1]) on $(fields[2])" : "(unknown)"
end

function stale_supervisor_lock(path)
    fields = split(try read(path, String) catch; "" end)
    length(fields) == 2 && fields[2] == gethostname() || return false
    pid = tryparse(Cint, fields[1])
    return !isnothing(pid) && ccall(:uv_kill, Cint, (Cint, Cint), pid, 0) == Base.UV_ESRCH
end

"""
Remove what an interrupted run left in `run_dir`: the temporary files and checkpoints
(`*.tmp-<pid>`) of processes that no longer run. Call only while holding the supervisor
lock.
"""
function remove_interrupted_leftovers(run_dir)
    removed = String[]
    for dir in (run_dir, checkpoints_dir(run_dir))
        isdir(dir) || continue
        for name in readdir(dir)
            occursin(r"\.tmp-\d+$", name) || continue
            rm(joinpath(dir, name); recursive=true, force=true)
            push!(removed, name)
        end
    end
    isempty(removed) || terminal_info("Removed the leftovers of an interrupted run: ",
                                      join(removed, ", "))
    return removed
end
