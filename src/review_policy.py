"""Question-aware review allocation using only observable deployment information.

Source calibration consumes held-out source labels. Deployment calibration consumes
only explicitly indexed pilot errors. Allocation consumes estimated risks, never
unreviewed answer labels. All selectors return the complete review set, including
paid pilot reviews. No statistical guarantee on true deployment errors is implied.
"""
from __future__ import annotations

import numpy as np


def _expit(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _logsumexp(x):
    x = np.asarray(x, dtype=float)
    z = np.max(x)
    return float(z + np.log(np.exp(x - z).sum()))


def _validate_probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be a finite one-dimensional array in [0,1].")
    return p


def _strata(p, n_bins):
    confidence = np.maximum(p, 1.0 - p)
    bins = np.minimum(((confidence - 0.5) * 2 * n_bins).astype(int), n_bins - 1)
    return (p >= 0.5).astype(int) * n_bins + bins


def _quadrature(tau, nodes=41):
    if tau == 0:
        return np.array([0.0]), np.array([0.0])
    if tau < 0:
        raise ValueError("tau must be nonnegative")
    x, w = np.polynomial.hermite.hermgauss(nodes)
    return np.sqrt(2.0) * tau * x, np.log(w) - 0.5 * np.log(np.pi)


def fit_source_calibrator(
    p_correct, y_true, question_ids=None, n_bins=5, prior_strength=2.0,
    tau_grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), quadrature_nodes=41,
):
    """Fit confidence strata and empirical-Bayes question-intercept variance.

    ``p_correct`` must be genuinely out-of-question source predictions. Strata
    distinguish predicted correct/incorrect and five fixed confidence intervals.
    Bin error means shrink by two observations toward the global source error rate.
    The random-intercept standard deviation maximizes marginal likelihood over a
    fixed grid using source question errors. All fitted quantities are frozen
    before accessing target labels. ``question_ids=None`` fixes tau to 1.0.
    """
    p = _validate_probabilities(p_correct)
    y = np.asarray(y_true)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or len(y) == 0:
        raise ValueError("Nonempty aligned binary source labels are required.")
    if n_bins < 1 or prior_strength <= 0:
        raise ValueError("n_bins and prior_strength must be positive.")
    error = ((p >= 0.5) != y).astype(float)
    strata = _strata(p, n_bins)
    global_error = float((error.sum() + 0.5) / (len(error) + 1.0))
    counts = np.bincount(strata, minlength=2 * n_bins)
    failures = np.bincount(strata, weights=error, minlength=2 * n_bins)
    bin_risks = (failures + prior_strength * global_error) / (counts + prior_strength)
    calibrator = {
        "n_bins": int(n_bins), "prior_strength": float(prior_strength),
        "global_error": global_error, "bin_risks": bin_risks.tolist(),
        "bin_counts": counts.tolist(), "tau": 1.0,
        "quadrature_nodes": int(quadrature_nodes),
    }
    if question_ids is not None:
        q = np.asarray(question_ids).astype(str)
        if q.shape != p.shape:
            raise ValueError("Question IDs must align with source predictions.")
        base_logit = _logit(bin_risks[strata])
        groups = [np.flatnonzero(q == name) for name in np.unique(q)]
        scores = []
        for tau in tau_grid:
            delta, log_weights = _quadrature(float(tau), quadrature_nodes)
            score = 0.0
            for idx in groups:
                logits = base_logit[idx, None] + delta[None, :]
                log_likelihood = (error[idx, None] * logits - np.logaddexp(0.0, logits)).sum(axis=0)
                score += _logsumexp(log_weights + log_likelihood)
            scores.append(float(score))
        # np.argmax resolves an exact tie toward the smaller prespecified tau.
        calibrator["tau"] = float(tau_grid[int(np.argmax(scores))])
        calibrator["tau_grid"] = list(map(float, tau_grid))
        calibrator["tau_log_marginal_likelihood"] = scores
    return calibrator


def predict_error(p_correct, calibrator):
    """Source-calibrated response error probability; target labels are unused."""
    p = _validate_probabilities(p_correct)
    return np.asarray(calibrator["bin_risks"])[_strata(p, int(calibrator["n_bins"]))]


def posterior_question_risk(
    base_risk, question_ids, pilot_indices, pilot_errors, tau=1.0,
    quadrature_nodes=41,
):
    """Posterior predictive error under a logistic question random intercept.

    Only the errors of already-reviewed pilot responses may be supplied. The
    posterior is a model-based estimate, not a risk certificate. Responses without
    a pilot in their question receive the prior predictive risk. Returned values
    at pilot positions are immaterial to allocation because pilots are excluded.
    """
    base = _validate_probabilities(base_risk)
    q = np.asarray(question_ids).astype(str)
    pilot = np.asarray(pilot_indices, dtype=int)
    errors = np.asarray(pilot_errors, dtype=float)
    if q.shape != base.shape or pilot.ndim != 1 or errors.shape != pilot.shape:
        raise ValueError("Question IDs and explicitly indexed pilot errors must align.")
    if len(np.unique(pilot)) != len(pilot) or np.any((pilot < 0) | (pilot >= len(base))):
        raise ValueError("Pilot indices must be unique and in range.")
    if not np.isin(errors, [0, 1]).all():
        raise ValueError("Pilot errors must be binary.")
    delta, log_weights = _quadrature(float(tau), quadrature_nodes)
    logit_base = _logit(base)
    out = np.empty_like(base)
    for name in np.unique(q):
        idx = np.flatnonzero(q == name)
        p_mask = q[pilot] == name
        p_idx = pilot[p_mask]
        log_posterior = log_weights.copy()
        if len(p_idx):
            logits = logit_base[p_idx, None] + delta[None, :]
            log_posterior += (errors[p_mask, None] * logits - np.logaddexp(0.0, logits)).sum(axis=0)
        weights = np.exp(log_posterior - _logsumexp(log_posterior))
        out[idx] = _expit(logit_base[idx, None] + delta[None, :]) @ weights
    return out


def _allocation_inputs(risk, question_ids, budget, already_reviewed):
    risk = _validate_probabilities(risk)
    q = np.asarray(question_ids).astype(str)
    if q.shape != risk.shape:
        raise ValueError("Question IDs must align with estimated risks.")
    if int(budget) != budget or not 0 <= budget <= len(risk):
        raise ValueError("The integer review budget must be between zero and N.")
    reviewed = np.asarray(already_reviewed, dtype=int)
    if reviewed.ndim != 1 or len(np.unique(reviewed)) != len(reviewed):
        raise ValueError("Already-reviewed indices must be a unique vector.")
    if np.any((reviewed < 0) | (reviewed >= len(risk))) or len(reviewed) > budget:
        raise ValueError("Pilot reviews must fit the total review budget.")
    marked = np.zeros(len(risk), dtype=bool)
    marked[reviewed] = True
    return risk, q, int(budget), reviewed, marked


def select_minimax(risk, question_ids, budget, already_reviewed=()):
    """Exactly minimize the largest estimated question burden at fixed budget.

    Burden is the sum of unreviewed estimated errors divided by ORIGINAL question
    size (including pilots), never by the number of remaining automated responses.
    Among minimax allocations, minimize total estimated residual errors. Stable
    ties use original array indices. The returned set includes pilot reviews.

    Within each question, sort remaining risks descending. Every optimal solution
    can be represented by a prefix. A threshold is attainable iff the sum of the
    minimal prefix lengths attaining it fits the remaining budget. Binary search
    over the finite union of residual-burden breakpoints finds the exact optimum.
    """
    risk, q, budget, reviewed, marked = _allocation_inputs(risk, question_ids, budget, already_reviewed)
    if budget == len(risk):
        return np.arange(len(risk), dtype=int)
    if len(risk) == 0:
        return np.array([], dtype=int)
    groups = []
    curves = []
    for name in np.unique(q):
        original = np.flatnonzero(q == name)
        idx = original[~marked[original]]
        order = idx[np.lexsort((idx, -risk[idx]))]
        # Reverse cumulative sum avoids cancellation and yields exact zero at full review.
        curve = np.concatenate((np.cumsum(risk[order][::-1])[::-1], [0.0])) / len(original)
        groups.append(order)
        curves.append(curve)
    candidates = np.unique(np.concatenate(curves))
    remaining_budget = budget - len(reviewed)

    def lengths(threshold):
        return [int(np.searchsorted(-curve, -threshold, side="left")) for curve in curves]

    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(lengths(candidates[mid])) <= remaining_budget:
            hi = mid
        else:
            lo = mid + 1
    required = lengths(candidates[lo])
    for order, count in zip(groups, required):
        marked[order[:count]] = True
    # Extra reviews cannot worsen minimax burden. Risk-descending fill is the
    # exact pooled-risk optimum subject to the minimal required question prefixes.
    extra = budget - int(marked.sum())
    if extra:
        available = np.flatnonzero(~marked)
        ranked = available[np.lexsort((available, -risk[available]))]
        marked[ranked[:extra]] = True
    return np.flatnonzero(marked)


def select_global(risk, question_ids, budget, already_reviewed=()):
    """Review highest estimated risks globally, with identical pilot accounting."""
    risk, _, budget, _, marked = _allocation_inputs(risk, question_ids, budget, already_reviewed)
    available = np.flatnonzero(~marked)
    ranked = available[np.lexsort((available, -risk[available]))]
    marked[ranked[:budget - int(marked.sum())]] = True
    return np.flatnonzero(marked)


def question_burdens(error_or_risk, question_ids, reviewed):
    """Residual errors per original question size; zero for fully reviewed questions."""
    values = _validate_probabilities(error_or_risk)
    q = np.asarray(question_ids).astype(str)
    if q.shape != values.shape:
        raise ValueError("Question IDs must align with errors or risks.")
    remaining = values.copy()
    remaining[np.asarray(reviewed, dtype=int)] = 0.0
    names = np.unique(q)
    return names, np.asarray([remaining[q == name].mean() for name in names])
