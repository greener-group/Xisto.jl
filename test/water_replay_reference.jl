# Shared by the test files that replay fixed frames on the water example's problem.

"""
As the generic epoch driver after sampling, without injection or equilibration: the replay
reference of a TSS state over the problem's template states (initial free energies
`bias`) and its gradient context.
"""
function water_replay_reference(problem; bias=nothing)
    ens = problem.ensembles.water
    state = TSSState(Xisto.template_states(ens); graph=ens.graph, initial_f=bias,
                     ens.tss_kwargs...)
    run = Xisto.TSSEnsembleRun(ens, :water, state, (;), nothing, nothing, 0, 1, false)
    reference = Xisto.replay_reference(run)
    context = first(Xisto.parameter_training_context(
        reference, problem.parameters; gradient_float_type=Float64))
    return reference, context
end
