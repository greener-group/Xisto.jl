export MinimizeAndSimulate, copy_configuration!

"""
    MinimizeAndSimulate(; minimizer=SteepestDescentMinimizer(), n_steps=10_000)

Default equilibration hook of a [`TSSEnsemble`](@ref), called as `hook(states, rng;
n_threads)`. Every state's system is minimised with `minimizer`, given velocities at its
integrator's temperature (if the integrator has one) and run for `n_steps` steps with its
own integrator.
"""
struct MinimizeAndSimulate{M}
    minimizer::M
    n_steps::Int
end

function MinimizeAndSimulate(; minimizer=SteepestDescentMinimizer(), n_steps=10_000)
    n_steps >= 0 || throw(ArgumentError("n_steps must be non-negative, got $(n_steps)"))
    return MinimizeAndSimulate(minimizer, Int(n_steps))
end

function (hook::MinimizeAndSimulate)(states, rng; n_threads=Threads.nthreads())
    for ts in states
        sys = ts.system
        simulate!(sys, hook.minimizer; n_threads)
        hasproperty(ts.integrator, :temperature) &&
            random_velocities!(sys, ts.integrator.temperature; rng)
        hook.n_steps > 0 && simulate!(sys, ts.integrator, hook.n_steps; rng, n_threads)
    end
    return states
end

"""
    copy_configuration!(states, from::Integer)

Copy the coordinates, velocities and boundary of `states[from].system` into the system of
every other state; returns `states`. Used by equilibration hooks that equilibrate one state
and start all states from its configuration.
"""
function copy_configuration!(states, from::Integer)
    checkbounds(states, from)
    source = states[from].system
    for (i, ts) in pairs(states)
        i == from && continue
        sys = ts.system
        length(sys) == length(source) || throw(ArgumentError(
            "state $i has $(length(sys)) atoms, state $from has $(length(source))"))
        copyto!(sys.coords, source.coords)
        copyto!(sys.velocities, source.velocities)
        sys.boundary = deepcopy(source.boundary)
    end
    return states
end
