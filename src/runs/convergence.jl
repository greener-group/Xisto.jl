export ConvergenceRule

"""
    ConvergenceRule(; patience=2, significance=1.0)

A noise-aware stopping rule for the training epochs of [`refine!`](@ref)
(`refine!(...; convergence=ConvergenceRule())`): training stops, and the validation epochs
run, after `patience` consecutive training epochs that each show no measurable progress.
A training epoch `k` (its fresh loss `L ± σ` evaluates the parameters of epoch `k − 1` on
epoch `k`'s new archive) shows none when any of these holds, with `z = significance`:

- `noise_floor`: `L − N ≤ z·σ`, where `N` is the loss that the target values' own
  delete-block standard errors add on average (the loss at residuals `SE_i / scale_i`;
  `Σ c_i (SE_i / scale_i)²` for [`MSELoss`](@ref)): the fresh loss cannot be told from the
  noise of its own estimate;
- `no_significant_improvement`: over the last `patience + 1` training epochs (this one
  included; those with an estimated fresh loss, at least two), the fresh loss does not
  fall significantly: `−b ≤ z·SE(b)`, with `b` the slope per epoch of the
  inverse-variance weighted least-squares line through their `L ± σ` and
  `SE(b) = 1/√(Σ wᵢ (kᵢ − k̄)²)` (fresh losses of different epochs come from independent
  archives). Two epochs give `L_prev − L ≤ z·√(σ_prev² + σ²)`. Unlike a comparison with the
  lowest earlier fresh loss, which is biased low by its selection, this is unbiased; its
  limitation is power: a steady decrease smaller than about `z·σ/√(n(n²−1)/12)` per epoch
  over the `n = patience + 1` epochs is not seen, and training stops while it lasts;
- `no_significant_prediction`: the epoch's replay chain accepted a step and predicts a
  decrease of the loss no larger than `z` times the delete-block standard error of that
  prediction.

An epoch whose fresh loss has no finite standard error gives no evidence for the first two
tests. The rule reads only what each committed training epoch recorded
(`convergence.csv`), so a resumed run takes the same decision, under the rule it is
resumed with; the stop is an `epoch_events.csv` row `training_converged` (its reason: the
tests of the last epoch). Without a rule, `convergence.csv` still records the evidence and
what the default rule would decide (`decision = report_only`).
"""
struct ConvergenceRule
    patience::Int
    significance::Float64
    function ConvergenceRule(patience::Integer, significance::Real)
        patience >= 1 || throw(ArgumentError("patience must be at least 1, got $patience"))
        isfinite(significance) && significance >= 0 || throw(ArgumentError(
            "significance must be finite and non-negative, got $significance"))
        return new(Int(patience), Float64(significance))
    end
end

ConvergenceRule(; patience::Integer=2, significance::Real=1.0) =
    ConvergenceRule(patience, significance)

const CONVERGENCE_HEADERS = (
    :epoch, :evaluated_checkpoint_epoch, :status, :loss, :standard_error, :noise_floor,
    :trend_first_epoch, :trend_epochs, :improvement, :improvement_se,
    :predicted_change, :predicted_change_se, :noise_floor_reached, :no_significant_improvement,
    :no_significant_prediction, :stalled, :stalled_epochs, :patience, :significance,
    :decision,
)

"""
The evidence of one training epoch for a [`ConvergenceRule`](@ref): its fresh-loss
`diagnostic` (with `noise_floor`) and its chain's `prediction` (`nothing` without a chain;
a chain that accepted no step predicts nothing).
"""
function convergence_evidence(epoch, evaluated_epoch, diagnostic, prediction)
    predicted_change, predicted_change_se = if isnothing(prediction) ||
                                               prediction.accepted_proposals == 0
        NaN, NaN
    else
        sum(values(prediction.final); init=0.0) - sum(values(prediction.initial); init=0.0),
        Float64(get(prediction, :loss_change_standard_error, NaN))
    end
    return (; epoch, evaluated_checkpoint_epoch=evaluated_epoch,
            status=Symbol(diagnostic.status), loss=Float64(diagnostic.loss),
            standard_error=Float64(diagnostic.standard_error),
            noise_floor=Float64(get(diagnostic, :noise_floor, NaN)),
            predicted_change=Float64(predicted_change),
            predicted_change_se=Float64(predicted_change_se))
end

informative(e) = e.status == :estimated && isfinite(e.loss) && isfinite(e.standard_error) &&
    e.standard_error > 0

"""
The fresh loss's decrease per epoch over `window` (informative epochs): minus the slope of
the inverse-variance weighted least-squares line through `(epoch, loss ± standard_error)`,
and its standard error.
"""
function fresh_loss_trend(window)
    w = [1 / e.standard_error^2 for e in window]
    k = [Float64(e.epoch) for e in window]
    y = [e.loss for e in window]
    k̄, ȳ = sum(w .* k) / sum(w), sum(w .* y) / sum(w)
    sxx = sum(w .* (k .- k̄) .^ 2)
    slope = sum(w .* (k .- k̄) .* (y .- ȳ)) / sxx
    return -slope, 1 / sqrt(sxx)
end

"""
The assessment of each training epoch of `evidence` (oldest first) under `rule`: the tests
of [`ConvergenceRule`](@ref), whether the epoch stalled, the number of consecutive stalled
epochs ending at it and whether training has converged there (`converged`), with the tests
that fired (`reasons`).
"""
function convergence_assessment(evidence, rule::ConvergenceRule)
    z = rule.significance
    rows = NamedTuple[]
    streak = 0
    for (i, e) in enumerate(evidence)
        current = informative(e)
        floor_reached = current && isfinite(e.noise_floor) &&
            e.loss - e.noise_floor <= z * e.standard_error
        window = filter(informative, evidence[max(1, i - rule.patience):i])
        trend = current && length(window) >= 2
        improvement, improvement_se = trend ? fresh_loss_trend(window) : (NaN, NaN)
        no_improvement = trend && improvement <= z * improvement_se
        no_prediction = isfinite(e.predicted_change) && isfinite(e.predicted_change_se) &&
            -e.predicted_change <= z * e.predicted_change_se
        reasons = Symbol[name for (name, fired) in (
            :noise_floor => floor_reached, :no_significant_improvement => no_improvement,
            :no_significant_prediction => no_prediction) if fired]
        stalled = !isempty(reasons)
        streak = stalled ? streak + 1 : 0
        push!(rows, merge(e, (;
            trend_first_epoch=trend ? first(window).epoch : nothing,
            trend_epochs=trend ? length(window) : 0,
            improvement, improvement_se, noise_floor_reached=floor_reached,
            no_significant_improvement=no_improvement,
            no_significant_prediction=no_prediction, stalled, stalled_epochs=streak,
            converged=streak >= rule.patience, reasons)))
    end
    return rows
end

"""The last assessed epoch of `evidence` if training has converged there under `rule`."""
function training_converged(evidence, rule)
    (isnothing(rule) || isempty(evidence)) && return nothing
    last_row = last(convergence_assessment(evidence, rule))
    return last_row.converged ? last_row : nothing
end

"""
Record the newest epoch of `evidence` in `convergence.csv`, assessed under `rule` (the
default rule, report only, without one), and report it.
"""
function record_convergence!(writer, evidence, rule)
    assessed = something(rule, ConvergenceRule())
    row = last(convergence_assessment(evidence, assessed))
    decision = isnothing(rule) ? :report_only : row.converged ? :stop_training : :continue
    terminal_info(
        "Convergence: epoch ", row.epoch, " | ",
        row.stalled ? "no measurable progress ($(join(row.reasons, ", ")))" : "progress",
        " | stalled epochs=", row.stalled_epochs, "/", assessed.patience,
        " | next=", decision)
    isnothing(writer) || append_csv_row(writer, "convergence.csv", CONVERGENCE_HEADERS,
        merge(row, (; assessed.patience, assessed.significance, decision)))
    return row
end

"""The training-epoch evidence recorded in `convergence.csv` before `first_epoch`."""
function previous_convergence_evidence(writer, first_epoch)
    rows = previous_history_rows(writer, "convergence.csv", first_epoch)
    evidence = [(; epoch=parse(Int, row["epoch"]),
                 evaluated_checkpoint_epoch=tryparse(Int, row["evaluated_checkpoint_epoch"]),
                 status=Symbol(row["status"]),
                 (Symbol(name) => parse_history_float(row[name]) for name in (
                     "loss", "standard_error", "noise_floor", "predicted_change",
                     "predicted_change_se"))...)
                for row in rows]
    return sort!(evidence; by=e -> e.epoch)
end

"""
Report the convergence stop at `stop` (an assessed row): an `epoch_events.csv` row
`training_converged` for its epoch, unless one is already there (a resumed run).
"""
function record_training_converged!(writer, stop)
    terminal_info("Training converged after epoch ", stop.epoch, " | reason=",
                  join(stop.reasons, "+"), " | stalled epochs=", stop.stalled_epochs,
                  " | next=validation")
    isnothing(writer) && return nothing
    path = joinpath(writer.dir, "epoch_events.csv")
    # `epoch` and `event` are the first and third columns (EPOCH_EVENT_HEADERS).
    recorded = isfile(path) && any(csv_records(read(path, String))) do record
        cells = split(record, ',')
        length(cells) >= 3 && tryparse(Int, cells[1]) == stop.epoch &&
            cells[3] == "training_converged"
    end
    recorded || record_epoch_event!(writer; epoch=stop.epoch, event=:training_converged,
                                    reason=join(stop.reasons, "+"),
                                    consequence=:run_validation)
    return nothing
end
