"""
    production_decision(result, extension, max_extensions; optimise, extension_time,
                        imprecise=false) -> (; action, reason, extra_time)

Decision after one production checkpoint evaluation. Rules, in order; the
first match wins:

1. an invalid evaluation extends production by one `extension_time` while
   extensions remain, else stops rejected;
2. a valid evaluation with a fitted target value less precise than required
   (`imprecise`: true only while an ensemble it reads has an extension to spare beyond the
   one kept for rule 1) extends production (`:target_precision`), in training and
   validation, while two extensions remain: the last one stays for rule 1, so an invalid
   evaluation after a precision extension can still be recovered;
3. validation (`optimise == false`) finishes;
4. otherwise the checkpoint is optimised.
"""
function production_decision(result, extension, max_extensions; optimise,
                             extension_time=1.0, imprecise=false)
    decide(action, reason; extra_time=nothing) = (; action, reason, extra_time)
    if !result.evaluation_valid
        extension < max_extensions &&
            return decide(:extend_production, :evaluation_invalid; extra_time=extension_time)
        return decide(:stop_rejected, :evaluation_invalid)
    end
    imprecise && extension < max_extensions - 1 &&
        return decide(:extend_production, :target_precision; extra_time=extension_time)
    optimise || return decide(:finish_validation, :validation)
    return decide(:finish_epoch, :optimise)
end

"""
Evaluate one production checkpoint and decide what the loop does next, taking
the decision **before** the replay chain, so a checkpoint that extends never
computes a chain it would throw away.

`evaluate(optimisation_gate)` runs the evaluation and must call
`optimisation_gate(result)` exactly once with the evaluated checkpoint before
any optimisation; the chain runs only if it returns `true` (the decision is
`:finish_epoch`). `imprecise(evaluated)` tells whether a fitted target value is
less precise than required (`production_decision`). Returns `(result, decision)`.
"""
function evaluate_and_decide(evaluate, extension, max_extensions; optimise, extension_time,
                             imprecise=Returns(false))
    decision = nothing
    function optimisation_gate(evaluated)
        isnothing(decision) || error("optimisation_gate called twice for one evaluation")
        decision = production_decision(
            evaluated, extension, max_extensions; optimise, extension_time,
            imprecise=evaluated.evaluation_valid && imprecise(evaluated))
        return decision.action == :finish_epoch
    end
    result = evaluate(optimisation_gate)
    isnothing(decision) && error("the evaluation did not call its optimisation gate")
    return result, decision
end
