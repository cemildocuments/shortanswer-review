"""Post-hoc explanation of frozen review policies; never tunes a policy.

All label-dependent diagnostics are computed after the review sets are fixed.
The same 100 pilot seeds and primary UQ conditions as the original protocol
are retained. Outputs describe these benchmark replays, not new validation.
"""
from pathlib import Path
import json
import sys
import hashlib
import os

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT
sys.path.insert(0, str(PACKAGE / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "mpl-config"))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from review_policy import (fit_source_calibrator, predict_error,
                           posterior_question_risk, select_minimax,
                           question_burdens)
from evaluate import normalize_columns, quota_review, top_k

OUT = ROOT / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
DATA = PACKAGE / "data"
source = normalize_columns(pd.read_csv(DATA / "calibration_predictions.csv"))
target = normalize_columns(pd.read_csv(DATA / "predictions.csv"))
risk_rows, allocation_rows, question_rows = [], [], []
tau_rows = []

def corr(x, y):
    return float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else np.nan

for (corpus, model), frame in target[target.split == "uq"].groupby(["corpus", "model"], sort=True):
    frame = frame.sort_values(["question_id", "record_id"]).reset_index(drop=True)
    train = source[(source.corpus == corpus) & (source.model == model)]
    calibrator = fit_source_calibrator(train.p_correct.to_numpy(), train.y.to_numpy(), train.question_id.to_numpy())
    tau_rows.append(dict(corpus=corpus, model=model, tau=calibrator["tau"],
                         source_error=calibrator["global_error"]))
    p, y = frame.p_correct.to_numpy(), frame.y.to_numpy()
    pred = (p >= .5).astype(int)
    errors = (pred != y).astype(float)
    qids = frame.question_id.to_numpy()
    groups = [(q, np.flatnonzero(qids == q)) for q in np.unique(qids)]
    base = predict_error(p, calibrator)
    budget = int(np.floor(.3 * len(frame)))
    common = dict(corpus=corpus, model=model, split="uq", budget_fraction=.3,
                  pilot_per_question=5, n=len(frame), n_questions=len(groups))
    for seed in range(820000, 820100):
        rng = np.random.default_rng(seed)
        pilots = np.sort(np.concatenate([rng.choice(idx, min(5, len(idx)), replace=False)
                                         for _, idx in groups]).astype(int))
        posterior = posterior_question_risk(base, qids, pilots, errors[pilots], tau=calibrator["tau"])
        ispilot = np.isin(np.arange(len(frame)), pilots)
        unpiloted = ~ispilot
        for name, risk in [("source", base), ("posterior", posterior)]:
            qrisk, qerror = [], []
            for q, idx in groups:
                nonpilots = idx[~ispilot[idx]]
                if len(nonpilots):
                    qrisk.append(risk[nonpilots].mean())
                    qerror.append(errors[nonpilots].mean())
            risk_rows.append({**common, "seed": seed, "estimator": name,
                              "brier": np.mean((risk[unpiloted] - errors[unpiloted]) ** 2),
                              "mean_predicted_risk": risk[unpiloted].mean(),
                              "mean_observed_error": errors[unpiloted].mean(),
                              "calibration_bias": (risk[unpiloted] - errors[unpiloted]).mean(),
                              "question_mean_mae": np.mean(np.abs(np.array(qrisk) - qerror)),
                              "question_mean_spearman": corr(qrisk, qerror),
                              "response_error_auc": roc_auc_score(errors[unpiloted], risk[unpiloted])})
        # Selection is complete before any unreviewed outcome enters diagnostics.
        selected = {
            "pilot_minimax": select_minimax(posterior, qids, budget, already_reviewed=pilots),
            "pilot_global_error": top_k(posterior, budget, pilots),
            "pilot_question_quota": quota_review(posterior, qids, budget, pilots),
            "global_uncertainty": top_k(np.minimum(p, 1-p), budget),
        }
        for method, reviewed in selected.items():
            _, estimated = question_burdens(posterior, qids, reviewed)
            _, actual = question_burdens(errors, qids, reviewed)
            reviewed_mask = np.isin(np.arange(len(frame)), reviewed)
            allocation_rows.append({**common, "seed": seed, "method": method,
                                    "estimated_worst_burden": estimated.max(),
                                    "actual_worst_burden": actual.max(),
                                    "worst_burden_difference": actual.max()-estimated.max(),
                                    "estimated_pooled_burden": posterior[~reviewed_mask].sum()/len(frame),
                                    "actual_pooled_burden": errors[~reviewed_mask].sum()/len(frame),
                                    "residual_question_mae": np.abs(estimated-actual).mean(),
                                    "residual_question_max_abs_error": np.abs(estimated-actual).max()})
            for j, (q, idx) in enumerate(groups):
                rem = idx[~reviewed_mask[idx]]
                question_rows.append({**common, "seed": seed, "method": method,
                                      "question_id": q, "n_question": len(idx),
                                      "reviewed": int(reviewed_mask[idx].sum()),
                                      "initial_error": errors[idx].mean(),
                                      "estimated_burden": estimated[j], "actual_burden": actual[j],
                                      "mean_posterior_nonpilot": posterior[idx[~ispilot[idx]]].mean(),
                                      "mean_observed_nonpilot": errors[idx[~ispilot[idx]]].mean()})

R = pd.DataFrame(risk_rows)
A = pd.DataFrame(allocation_rows)
Q = pd.DataFrame(question_rows)
R.to_csv(OUT / "risk_diagnostics.csv", index=False)
A.to_csv(OUT / "allocation_diagnostics.csv", index=False)
Q.to_csv(OUT / "question_diagnostics.csv", index=False)
pd.DataFrame(tau_rows).to_csv(OUT / "source_calibrator_summary.csv", index=False)
rmetrics = ["brier", "mean_predicted_risk", "mean_observed_error", "calibration_bias",
            "question_mean_mae", "question_mean_spearman", "response_error_auc"]
ametrics = ["estimated_worst_burden", "actual_worst_burden", "worst_burden_difference",
            "estimated_pooled_burden", "actual_pooled_burden", "residual_question_mae",
            "residual_question_max_abs_error"]
def summarize(frame, keys, metrics):
    df = frame.groupby(keys)[metrics].agg(["mean", "std"])
    df.columns = ["_".join(x) for x in df.columns]
    return df.reset_index()
RS = summarize(R, ["corpus", "model", "estimator"], rmetrics)
AS = summarize(A, ["corpus", "model", "method"], ametrics)
QS = summarize(Q, ["corpus", "model", "method", "question_id", "n_question"],
               ["reviewed", "initial_error", "estimated_burden", "actual_burden",
                "mean_posterior_nonpilot", "mean_observed_nonpilot"])
RS.to_csv(OUT / "risk_summary.csv", index=False)
AS.to_csv(OUT / "allocation_summary.csv", index=False)
QS.to_csv(OUT / "question_summary.csv", index=False)
(OUT / "metadata.json").write_text(json.dumps({
    "analysis_status": "Post-hoc explanatory diagnostic; no policy parameters changed",
    "seeds": [820000, 820099], "seed_count": 100,
    "primary_condition": "Official unseen questions, five pilot labels per question, 30% total review",
    "brier_domain": "All nonpilot responses, including those subsequently selected for review",
    "calibration_bias_definition": "Predicted error probability minus observed error fraction",
    "estimated_worst_definition": "Maximum question sum of posterior error probabilities divided by original question size",
    "actual_worst_definition": "Maximum question count of remaining benchmark disagreements divided by original question size",
    "no_pilot_policy_note": "Posterior estimates shown for global_uncertainty are explanatory evaluations using the diagnostic pilot; global_uncertainty never receives pilot labels for selection. Shared-pilot policy comparisons are preferred for risk-accuracy interpretation.",
    "uncertainty": "Standard deviations across pilot seeds; no independent educational replications",
    "input_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
                      [DATA / "predictions.csv", DATA / "calibration_predictions.csv"]}
}, indent=2) + "\n")

# A diagnostic scatter uses one point per question after averaging the 100 pilots.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2), sharex=True, sharey=True)
colors = {"pilot_minimax": "#0072B2", "pilot_question_quota": "#E69F00"}
labels = {"pilot_minimax": "Q-Balance", "pilot_question_quota": "Question quota"}
for ax, ((corpus, model), sub) in zip(axes.flat, QS.groupby(["corpus", "model"], sort=True)):
    for method in colors:
        d = sub[sub.method == method]
        ax.scatter(d.estimated_burden_mean, d.actual_burden_mean,
                   s=15 + 45*d.n_question/d.n_question.max(),
                   alpha=.8, color=colors[method], label=labels[method])
    ax.plot([0,.6], [0,.6], color="#777777", lw=.8, ls="--")
    ax.set_xlim(0,.6); ax.set_ylim(0,.6)
    ax.set_title(("BEETLE" if corpus=="beetle" else "SciEntsBank") + " / " + model)
    ax.set_xlabel("Estimated residual question burden")
    ax.set_ylabel("Observed residual question burden")
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.15)
h,l = axes.flat[0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=[0,0,1,.96])
fig.savefig(OUT / "risk_diagnostics.pdf", bbox_inches="tight")
fig.savefig(OUT / "risk_diagnostics.png", bbox_inches="tight", dpi=300)
print(RS.to_string(index=False))
print(AS.to_string(index=False))
