# Post-hoc risk-estimation diagnostics

These analyses explain the frozen primary unseen-question experiment after its outcomes were available. They did not choose any model, policy, hyperparameter, pilot size, budget, or seed. All four corpus/model cells retain the original 100 seeds (820000–820099), five pilot reviews per question, and 30% total review budget. Labels outside the pilot enter diagnostic scoring only after the selection is fixed. Standard deviations in the CSV files describe pilot randomness on the fixed benchmark.

## Response-level improvement does not ensure useful question allocation

The pilot update improves mean Brier error-risk score in all four cells, including those where Q-Balance does not improve the realized maximum. Brier scores below are calculated on all nonpilot responses, before discarding any responses selected for subsequent review.

| Corpus | Grader | Source Brier | Posterior Brier | Source question-mean MAE | Posterior question-mean MAE |
|---|---|---:|---:|---:|---:|
| BEETLE | Lexical | 0.21854 | 0.20977 | 0.13945 | 0.11849 |
| BEETLE | Semantic | 0.17947 | 0.17871 | 0.08592 | 0.08399 |
| SciEntsBank | Lexical | 0.23983 | 0.23325 | 0.10930 | 0.10358 |
| SciEntsBank | Semantic | 0.21561 | 0.21011 | 0.11026 | 0.10082 |

For BEETLE semantic, the mean across-seed Spearman correlation between question-mean posterior risk and nonpilot empirical error is only 0.149 (source: 0.167). This is a descriptive correlation over only nine questions, not a significance result. Its source-fitted intercept standard deviation is 0.25, compared with 0.50 in the other three cells; this limits the size of an update from five labels. The study does not establish that selecting a different variance would improve out-of-sample allocation.

## Optimized estimates and realized question errors differ

The table reports the mean over seeds of each maximum, rather than the maximum of seed-averaged question values.

| Corpus | Grader | Q-Balance estimated worst burden | Q-Balance realized worst burden | Mean absolute question-burden discrepancy |
|---|---|---:|---:|---:|
| BEETLE | Lexical | 15.85% | 37.41% | 7.94 percentage points |
| BEETLE | Semantic | 10.85% | 32.93% | 7.16 percentage points |
| SciEntsBank | Lexical | 26.49% | 50.65% | 9.09 percentage points |
| SciEntsBank | Semantic | 22.97% | 35.96% | 7.61 percentage points |

The estimated and realized maxima are not the same estimand. Q-Balance minimizes the maximum posterior mean question burden. It does not minimize the posterior expected maximum realized burden. Even calibrated marginal risks would not eliminate all difference between a maximum of means and an observed maximum. Therefore the gaps in these columns must not be called pure calibration errors or proof that every discrepancy is bias. The question-level comparisons below and the nonpilot calibration diagnostics show directly where risk estimates differ from observed question frequencies.

In all four cells the estimated maximum is lower for Q-Balance than for the shared-pilot global and quota policies, as expected from the exact optimizer. This computational success coexists with different rankings on realized outcomes.

## A concrete adverse allocation

The BEETLE semantic question `DESCRIBE_GAP_LOCATE_PROCEDURE_Q` has 107 responses. It is selected here post hoc because it has the largest seed-averaged residual burden under Q-Balance in this adverse cell. The mean posterior nonpilot error estimate is 12.71%, whereas the observed nonpilot error rate is 36.31%. Q-Balance reviews an average of 8.85 responses (including the five pilots), while the quota policy reviews 32. The resulting question burden is 32.93% under Q-Balance and 22.90% under quotas. This example illustrates a policy reallocating attention away from a question whose error propensity is underestimated. It is not a prospectively selected case or causal evidence about teacher behavior.

The opposite allocation pattern occurs for BEETLE lexical: `DAMAGED_BULB_SWITCH_Q` receives 35.65 reviews with Q-Balance versus 28 under quotas; its burden falls from 42.96% to 36.27%. Both examples should be treated as explanations of the reported mixed results, not as additional independent replications.

## Files and reproducibility

- `risk_diagnostics.csv`: per-seed source and posterior Brier scores, calibration bias, question-mean error, rank association, and response-error AUC.
- `allocation_diagnostics.csv`: per-seed estimated and actual objectives for fixed review selections.
- `question_diagnostics.csv`: per-seed, per-question review counts, original error, and estimated/actual residual burden.
- `risk_summary.csv`, `allocation_summary.csv`, `question_summary.csv`: mean and standard deviation across seeds.
- `source_calibrator_summary.csv`: frozen source intercept variance and smoothed source error.
- `metadata.json`: analysis status, definitions, and input hashes.
- `risk_diagnostics.pdf` and `risk_diagnostics.png`: vector and raster diagnostic figure. Each point is one question's burden averaged across 100 seeds; point area increases with question size within each panel. The diagonal indicates agreement. This figure displays all unseen questions, not selected examples.

The script is `research/calibration_diagnostics.py`. It supports the project layout and a packaged layout when copied to `src/calibration_diagnostics.py` beside the other reproducibility modules. In the latter layout it writes to `results/posthoc_diagnostics`. The no-pilot confidence policy is selected without pilot labels; its posterior estimates in the diagnostic CSVs are retrospective explanatory quantities calculated with the diagnostic pilots and should not be treated as information available to that policy. The main interpretation above uses shared-pilot comparisons.

The diagnostic figure has been rendered and visually inspected. Per-seed BEETLE outcomes were checked against the main experiment: all 800 available matched method/seed pairs had exactly identical worst-question and pooled residual error. The SciEntsBank cases should be checked against the final evaluation outputs when the running main evaluation finishes.
