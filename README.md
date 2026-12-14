# Q-Balance: Exact Review Trade-offs Across Assessment Questions

This package reproduces the experiments for **Q-Balance: Exact Review Trade-offs Across Assessment Questions**. Q-Balance distributes a fixed number of human reviews across assessment questions to minimize the largest estimated residual question error. Random pilot labels are charged against the same budget. The experiments compare review policies on frozen lexical and semantic graders for the BEETLE and SciEntsBank corpora from SemEval-2013 Task 7.

## Reproduce the review experiments

Use Python 3.12. Run the following commands from this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/verify_package.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/evaluate.py --workers 6 --output reproduced
python src/verify_reproduction.py --expected results --actual reproduced
```

The full evaluation uses 100 shared pilot seeds for each main condition, 30 seeds for sensitivity conditions, six main review budgets, and 2,000 paired question-bootstrap draws. `--workers` controls concurrent replay workers; lowering it changes runtime rather than the sampled conditions. The archived results were generated with six workers. A short diagnostic run is available with `--quick --output quick-results`; its five-seed summaries are distinct from the full reported experiment.

Replay uses the included held-out predictions and requires no model download. `verify_package.py` checks the SHA-256 manifest. `verify_reproduction.py` compares the numerical tables with the archived results, allowing only small floating-point differences; execution metadata is reported separately by each run.

## Refit the grading models

Install the additional training dependencies and rebuild into a separate directory to preserve the archived predictions:

```sh
python -m pip install -r requirements-train.txt
python src/download_data.py
python src/prepare_data.py --archive data/original/semeval-5way.zip --out retrained-data
python src/train_models.py --data retrained-data --cache cache --device cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/evaluate.py --predictions retrained-data/predictions.csv --calibration retrained-data/calibration_predictions.csv --output retrained-results --workers 6
```

The original archive is bundled and `download_data.py` verifies its pinned checksum. The lexical model uses source-fitted word TF-IDF features, answer/reference interactions, and lexical comparison statistics. The semantic model uses a frozen 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` encoder, answer/reference interactions, and the same lexical statistics. Four question-held-out outer folds generate calibration predictions; three-fold inner validation selects logistic-regression regularization from `{0.01, 0.1, 1.0}`. Final graders use all source training questions. All source tuning excludes target labels.

The included embedding cache preserves the exact features used in the archived run. To recompute embeddings, use a new cache directory, for example `--cache fresh-cache`; this downloads the encoder at revision `44eb4044493a3c34bc6d7faae1a71ec76665ebc6`. CPU extraction matches the archived configuration. Other supported devices can change floating-point results. Exact training reproduction depends on the recorded software versions and numerical libraries; the frozen-prediction replay is the direct route to the archived policy results.

## Reproduce the explanatory diagnostics

The archived `diagnostics/` tables compare estimated and observed question burdens and characterize risk calibration on the primary unseen-question conditions. This analysis was added after the main experiment to explain its behavior; it does not select policy parameters or replace the specified endpoints. Recreate the diagnostics and their scatter figure with:

```sh
python -m pip install -r requirements-analysis.txt
python src/calibration_diagnostics.py
```

This command writes the same-named files in `diagnostics/`. `metadata.json` records the diagnostic definitions and input fingerprints. The risk, allocation, and question tables contain all shared pilot seeds; the corresponding summary files report means and standard deviations.

## Files and outputs

| Path | Contents |
| --- | --- |
| `src/review_policy.py` | Source error calibration, pilot posterior risks, and exact minimax allocator. |
| `src/evaluate.py` | Budget-matched policy replay, sensitivity conditions, and paired question resampling. |
| `src/train_models.py` | Question-held-out model selection, frozen grading predictions, and training manifest. |
| `src/prepare_data.py` | Canonical XML parsing, binary label mapping, counts, and duplicate audit. |
| `src/download_data.py` | Pinned source archive download and checksum verification. |
| `src/verify_package.py` | Package checksum verification. |
| `src/verify_reproduction.py` | Numerical comparison of regenerated and archived result tables. |
| `src/calibration_diagnostics.py`, `diagnostics/` | Post-hoc risk and allocation diagnostics, numerical summaries, and scatter figure. |
| `tests/` | Exhaustive small-instance optimizer checks and evaluation/label-boundary checks. |
| `protocol.json` | Study settings, estimands, feasibility rule, and recorded amendments. |
| `data/original/` | Original five-way benchmark archive and its license. |
| `data/records.csv` | Parsed response records and source provenance. |
| `data/predictions.csv` | Frozen official target-split model probabilities and reference labels. |
| `data/calibration_predictions.csv` | Source question-held-out predictions used for risk calibration. |
| `data/dataset_counts.csv`, `data/duplicate_audit.csv` | Official split sizes and exact question/answer content overlap counts. |
| `data/model_manifest.json`, `data/training_folds.csv` | Model settings, software versions, and source-fold membership. |
| `cache/embeddings.npz` | Frozen semantic features with a text-set fingerprint. |
| `results/metrics.csv` | One row per policy, seed, budget, and evaluation condition. |
| `results/summary.csv` | Mean, standard deviation, minimum, and maximum over policy replays. |
| `results/question_metrics.csv.gz` | Per-question residual errors and review counts at the primary budget. |
| `results/model_baseline.csv`, `results/baseline_questions.csv` | Grader errors before review. |
| `results/infeasible.csv` | Conditions whose required pilot count exceeds the total review budget. |
| `results/paired_bootstrap.csv` | Paired differences and question-composition resampling intervals. |
| `results/reviewer_error_sensitivity.csv` | Expected-error scenarios with 2% or 5% hypothetical reviewer error. |
| `results/calibrators.json`, `results/run_metadata.json` | Frozen source risk parameters, evaluation arguments, and input hashes. |
| `MANIFEST.sha256` | Checksums of the distributed files. |

## Interpreting the experiment

The binary outcome is `correct=1`; every other original label maps to `0`. Partially correct responses therefore remain distinguishable in `original_label`, although the main endpoint concerns the fully-correct decision. Official splits are `ua` (unseen answers), `uq` (unseen questions), and `ud` (unseen domains). The primary conditions use the unseen-question splits, a total review budget of 30% of responses, and five random pilot responses per question. Every additional review and every pilot counts toward `floor(budget_fraction * N)`.

Residual question error divides uncorrected machine errors by the **original** question size. The maximum and worst-20%-question mean measure concentration; pooled error measures errors over all original responses. Reviewed outputs are replaced by benchmark annotations. This is a retrospective allocation experiment under ideal reference-label correction, not an observation of teacher accuracy, marking time, or learning gains. The oracle uses unavailable true errors and is solely a retrospective reference.

Operational policies receive only their designated pilot labels. Pilot repetition measures sensitivity to which responses are selected on the fixed benchmark. Question-bootstrap intervals describe sensitivity to benchmark question composition conditional on the fitted decisions; they are not generalization guarantees for new classrooms. The released answer identifiers do not establish globally unique learners. The duplicate audit reports exact question/answer content overlap, and the evaluator includes overlap-excluded sensitivity conditions where applicable.

## Data attribution and licenses

The experiment software is distributed under the MIT license in `LICENSE`. The original BEETLE/SciEntsBank data and adapted data files retain **Creative Commons Attribution-ShareAlike 3.0 Unported**; see `DATA_LICENSE.txt` and `DATA_ATTRIBUTION.md`. The software license does not replace those data terms. The optional encoder is separately distributed by its authors under the license specified in its model card.

SemEval source repository: https://github.com/myrosia/semeval-2013-task7

Task description: Dzikovska, M., Nielsen, R., Brew, C., Leacock, C., Giampiccolo, D., Bentivogli, L., Clark, P., Dagan, I., and Dang, H. T. (2013). *SemEval-2013 Task 7: The Joint Student Response Analysis and 8th Recognizing Textual Entailment Challenge*. Proceedings of SemEval 2013, 263-274. https://aclanthology.org/S13-2045/

Encoder model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
