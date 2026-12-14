"""Budget-matched, question-level review replays on frozen grader predictions.

All operational policies receive predictions and designated random pilot labels
only. Full benchmark labels enter evaluation and the explicitly named oracle.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import heapq
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from review_policy import (fit_source_calibrator, predict_error,
                           posterior_question_risk, select_minimax)

SEED_START = 820000
BUDGETS = (.1, .2, .3, .4, .5, .6)
METHODS = ('random_review', 'global_uncertainty', 'global_error', 'pilot_global_error',
           'pilot_question_quota', 'pilot_base_rate_minimax', 'pilot_minimax',
           'oracle_minimax')
METRICS = ('pooled_error', 'macro_question_error', 'worst_question_error',
           'top20_question_error', 'fraction_questions_above_20pct',
           'false_correct_per_answer', 'false_incorrect_per_answer')


def normalize_columns(frame):
    frame = frame.copy()
    aliases = {'label': 'y', 'y_true': 'y', 'qid': 'question_id',
               'id': 'record_id', 'probability': 'p_correct', 'p': 'p_correct'}
    for a, b in aliases.items():
        if b not in frame and a in frame:
            frame = frame.rename(columns={a: b})
    need = {'corpus', 'model', 'question_id', 'p_correct', 'y'}
    if not need.issubset(frame.columns):
        raise ValueError(f'Missing fields: {need - set(frame.columns)}')
    if not set(frame.y.unique()).issubset({0, 1}):
        raise ValueError('Labels must be binary correct=1, otherwise=0')
    if frame.p_correct.isna().any() or not frame.p_correct.between(0, 1).all():
        raise ValueError('Invalid probabilities')
    frame['question_id'] = frame.question_id.astype(str)
    if 'record_id' not in frame:
        frame['record_id'] = frame.index.astype(str)
    # Always use the frozen binary decision rule, with the same tie handling.
    frame['pred'] = (frame.p_correct.to_numpy() >= .5).astype(int)
    return frame


def top_k(risk, budget, pilots=()):
    n = len(risk)
    reviewed = np.zeros(n, bool)
    reviewed[np.asarray(pilots, dtype=int)] = True
    if reviewed.sum() > budget:
        raise ValueError('Pilot cost exceeds budget')
    remaining = np.flatnonzero(~reviewed)
    order = remaining[np.lexsort((remaining, -np.asarray(risk)[remaining]))]
    reviewed[order[:budget-int(reviewed.sum())]] = True
    return np.flatnonzero(reviewed)


def quota_review(risk, qids, budget, pilots=()):
    """Equalize reviewed fractions subject to pilot minima; risk rank within q."""
    reviewed = np.zeros(len(risk), bool)
    reviewed[np.asarray(pilots, dtype=int)] = True
    groups = [np.flatnonzero(qids == q) for q in np.unique(qids)]
    orders, offsets, queue = [], [], []
    for j, idx in enumerate(groups):
        rem = idx[~reviewed[idx]]
        orders.append(rem[np.lexsort((rem, -risk[rem]))])
        offsets.append(0)
        count = int(reviewed[idx].sum())
        if len(rem):
            heapq.heappush(queue, (count / len(idx), j, count))
    for _ in range(budget-int(reviewed.sum())):
        _, j, count = heapq.heappop(queue)
        reviewed[orders[j][offsets[j]]] = True
        offsets[j] += 1
        count += 1
        if offsets[j] < len(orders[j]):
            heapq.heappush(queue, (count/len(groups[j]), j, count))
    return np.flatnonzero(reviewed)


def question_outcomes(y, pred, qids, reviewed):
    residual = (y != pred).astype(int)
    residual[np.asarray(reviewed, int)] = 0
    q, inv, n = np.unique(qids, return_inverse=True, return_counts=True)
    errors = np.bincount(inv, weights=residual, minlength=len(q))
    false_correct = np.bincount(inv, weights=residual*(pred == 1), minlength=len(q))
    false_incorrect = np.bincount(inv, weights=residual*(pred == 0), minlength=len(q))
    reviews = np.bincount(inv, weights=np.isin(np.arange(len(y)), reviewed), minlength=len(q))
    rates = errors/n
    metrics = metrics_from_questions(errors, n, false_correct, false_incorrect)
    return metrics, pd.DataFrame({'question_id': q, 'n': n, 'errors': errors,
                                 'error_rate': rates, 'false_correct': false_correct,
                                 'false_incorrect': false_incorrect, 'reviewed': reviews})


def metrics_from_questions(errors, n, fc=None, fi=None):
    errors, n = np.asarray(errors), np.asarray(n)
    rates = errors/n
    k = max(1, math.ceil(.2 * len(rates)))
    result = {'pooled_error': float(errors.sum()/n.sum()),
              'macro_question_error': float(rates.mean()),
              'worst_question_error': float(rates.max()),
              'top20_question_error': float(np.sort(rates)[-k:].mean()),
              'fraction_questions_above_20pct': float(np.mean(rates > .2))}
    if fc is not None:
        result['false_correct_per_answer'] = float(np.asarray(fc).sum()/n.sum())
        result['false_incorrect_per_answer'] = float(np.asarray(fi).sum()/n.sum())
    return result


def replay_seed(frame, calibrator, pilot_n, seed, budgets, keep_question_budget=.3):
    y, pred, qids = frame.y.to_numpy(), frame.pred.to_numpy(), frame.question_id.to_numpy()
    p = frame.p_correct.to_numpy()
    base = predict_error(p, calibrator)
    uncertainty = np.minimum(p, 1-p)
    errors = (y != pred).astype(int)
    rng = np.random.default_rng(seed)
    pilots = np.sort(np.concatenate([rng.choice(np.flatnonzero(qids == q),
                       min(pilot_n, np.sum(qids == q)), replace=False)
                       for q in np.unique(qids)]).astype(int))
    # This call has no access to unreviewed labels.
    posterior = posterior_question_risk(base, qids, pilots, errors[pilots],
                                       tau=calibrator['tau'])
    const = np.full(len(p), calibrator['source_error_rate'])
    base_rate = posterior_question_risk(const, qids, pilots, errors[pilots],
                                       tau=calibrator['tau'])
    rows, question_rows, unavailable = [], [], []
    for fraction in budgets:
        budget = int(np.floor(fraction*len(frame)))
        common = {'seed': seed, 'pilot_per_question': pilot_n, 'budget_fraction': fraction,
                  'budget': budget, 'n': len(frame), 'n_questions': len(np.unique(qids))}
        selections = {'random_review': np.random.default_rng(seed+10000000).permutation(len(frame))[:budget],
                      'global_uncertainty': top_k(uncertainty, budget),
                      'global_error': top_k(base, budget)}
        if len(pilots) <= budget:
            selections.update({
                'pilot_global_error': top_k(posterior, budget, pilots),
                'pilot_question_quota': quota_review(posterior, qids, budget, pilots),
                'pilot_base_rate_minimax': select_minimax(base_rate, qids, budget, already_reviewed=pilots),
                'pilot_minimax': select_minimax(posterior, qids, budget, already_reviewed=pilots),
                'oracle_minimax': select_minimax(errors.astype(float), qids, budget, already_reviewed=pilots)})
        else:
            unavailable.append({**common, 'pilot_cost': len(pilots), 'reason': 'pilot_cost_exceeds_total_budget'})
        for method, reviewed in selections.items():
            reviewed = np.asarray(reviewed, int)
            if len(np.unique(reviewed)) != budget:
                raise AssertionError(f'{method}: {len(reviewed)} selected, expected {budget}')
            if method.startswith('pilot') or method.startswith('oracle'):
                if not set(pilots).issubset(set(reviewed)):
                    raise AssertionError('Policy discarded reviewed pilot')
            metrics, qframe = question_outcomes(y, pred, qids, reviewed)
            row = {**common, 'method': method, 'pilot_cost': 0 if method.startswith('global') or method=='random_review' else len(pilots), **metrics}
            rows.append(row)
            if abs(fraction-keep_question_budget) < 1e-9:
                # Preserve original per-question n; batch metadata uses n_total.
                for key, value in {**common, 'method': method}.items():
                    qframe['n_total' if key=='n' else key] = value
                if int(qframe['n'].sum()) != len(frame):
                    raise AssertionError('Question denominators do not sum to batch size')
                question_rows.append(qframe)
    return rows, question_rows, unavailable


def summarize(metrics):
    keys = ['corpus', 'split', 'model', 'subset', 'pilot_per_question', 'budget_fraction', 'method']
    means = metrics.groupby(keys, observed=True)[list(METRICS)].agg(['mean', 'std', 'min', 'max'])
    means.columns = ['_'.join(c) for c in means.columns]
    return means.reset_index()


def paired_bootstrap(questions, draws=2000):
    """Resample questions; average the metric over shared random-pilot replays.

    Question resampling measures sensitivity to benchmark composition. Random
    replay seeds are integrated, not treated as independent educational samples.
    """
    keys = ['corpus', 'split', 'model', 'subset', 'pilot_per_question', 'budget_fraction']
    records = []
    rng = np.random.default_rng(829999)
    metric_names = ['pooled_error', 'macro_question_error', 'worst_question_error',
                    'top20_question_error', 'fraction_questions_above_20pct']
    for key, group in questions.groupby(keys, observed=True):
        methods = group.method.unique()
        if 'pilot_minimax' not in methods:
            continue
        # One row per seed and q required for each paired method.
        arrays = {}
        for method, sub in group.groupby('method', observed=True):
            sub = sub.sort_values(['seed', 'question_id'])
            matrix = sub.pivot(index='seed', columns='question_id', values='errors')
            sizes = sub.pivot(index='seed', columns='question_id', values='n')
            arrays[method] = (matrix.to_numpy(), sizes.to_numpy())
        err, n = arrays['pilot_minimax']
        ns, nq = err.shape
        ref = vector_metrics(err, n)
        eligible = [m for m in arrays if m != 'pilot_minimax']
        deltas = {m: np.empty((draws, len(metric_names))) for m in eligible}
        for b in range(draws):
            idx = rng.integers(0, nq, nq)
            candidate = vector_metrics(err[:, idx], n[:, idx]).mean(axis=0)
            for method in eligible:
                e0, n0 = arrays[method]
                deltas[method][b] = candidate-vector_metrics(e0[:, idx], n0[:, idx]).mean(axis=0)
        for method in eligible:
            e0, n0 = arrays[method]
            difference = (ref-vector_metrics(e0, n0)).mean(axis=0)
            low, high = np.quantile(deltas[method], [.025, .975], axis=0)
            for j, metric in enumerate(metric_names):
                records.append({**dict(zip(keys, key)), 'comparison': 'pilot_minimax - '+method,
                                'metric': metric, 'difference': difference[j], 'ci_low': low[j],
                                'ci_high': high[j], 'bootstrap_draws': draws,
                                'interval': 'paired question composition bootstrap'})
    return pd.DataFrame(records)


def vector_metrics(errors, n):
    rates = errors/n
    k = max(1, math.ceil(.2*rates.shape[1]))
    return np.stack((errors.sum(axis=1)/n.sum(axis=1), rates.mean(axis=1), rates.max(axis=1),
                     np.sort(rates, axis=1)[:, -k:].mean(axis=1), (rates>.2).mean(axis=1)), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions', type=Path, default=Path('data/predictions.csv'))
    ap.add_argument('--calibration', type=Path, default=Path('data/calibration_predictions.csv'))
    ap.add_argument('--output', type=Path, default=Path('results'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--primary-seeds', type=int, default=100)
    ap.add_argument('--sensitivity-seeds', type=int, default=30)
    ap.add_argument('--bootstrap-draws', type=int, default=2000)
    ap.add_argument('--primary-pilot', type=int, default=5)
    ap.add_argument('--quick', action='store_true', help='Diagnostic run only; five seeds, no sensitivity')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    test = normalize_columns(pd.read_csv(args.predictions))
    source = normalize_columns(pd.read_csv(args.calibration))
    if 'split' not in test:
        raise ValueError('Test data require official split column')
    metadata = {'arguments': vars(args).copy(), 'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [args.predictions, args.calibration]},
                'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__}
    metadata['arguments'] = {k: str(v) if isinstance(v, Path) else v for k,v in metadata['arguments'].items()}
    (args.output/'run_metadata.json').write_text(json.dumps(metadata, indent=2))
    rows, qframes, unavailable, baseline_frames, baseline_rows = [], [], [], [], []
    calibrators = {}
    for (corpus, model), cal in source.groupby(['corpus', 'model'], sort=True):
        calib = fit_source_calibrator(cal.p_correct.to_numpy(), cal.y.to_numpy(), cal.question_id.to_numpy())
        # Explicit aggregate for the question-base-rate ablation.
        calib['source_error_rate'] = float(np.mean(cal.pred.to_numpy() != cal.y.to_numpy()))
        calibrators[(corpus, model)] = calib
    for key, frame in test.groupby(['corpus', 'split', 'model'], sort=True):
        corpus, split, model = key
        frame = frame.sort_values(['question_id', 'record_id']).reset_index(drop=True)
        if (corpus, model) not in calibrators:
            raise ValueError(f'No source calibrator for {corpus}, {model}')
        calib = calibrators[(corpus, model)]
        bm, bq = question_outcomes(frame.y.to_numpy(), frame.pred.to_numpy(), frame.question_id.to_numpy(), [])
        baseline_rows.append({'corpus':corpus,'split':split,'model':model,**bm})
        for field,value in {'corpus':corpus,'split':split,'model':model}.items(): bq[field]=value
        baseline_frames.append(bq)
        print(f'Running {key}: n={len(frame)}, questions={frame.question_id.nunique()}', flush=True)
        settings = [(args.primary_pilot, 5 if args.quick else args.primary_seeds, 'all_questions', frame, BUDGETS)]
        if not args.quick:
            settings += [(m, args.sensitivity_seeds, 'all_questions', frame, (.3,)) for m in (0,2,10) if m != args.primary_pilot]
            sizes = frame.groupby('question_id').size()
            large = frame[frame.question_id.isin(sizes[sizes>=10].index)].reset_index(drop=True)
            if len(large):
                settings.append((args.primary_pilot, args.sensitivity_seeds, 'n_at_least_10', large, (.3,)))
            if 'content_hash' in frame.columns and 'content_hash' in source.columns:
                training_hashes=set(source.loc[source.corpus==corpus,'content_hash'])
                clean=frame[~frame.content_hash.isin(training_hashes)].reset_index(drop=True)
                if 0<len(clean)<len(frame):
                    settings.append((args.primary_pilot,args.sensitivity_seeds,'no_train_content_overlap',clean,(.3,)))
        for pilot, seeds, subset, current, budgets in settings:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(replay_seed, current, calib, pilot, SEED_START+s, budgets) for s in range(seeds)]
                for future in futures:
                    rr, qq, uu = future.result()
                    common = {'corpus': corpus, 'split': split, 'model': model, 'subset': subset}
                    rows.extend([{**r, **common} for r in rr])
                    unavailable.extend([{**u, **common} for u in uu])
                    for qf in qq:
                        for k,v in common.items(): qf[k] = v
                        qframes.append(qf)
            print(f'  completed pilot={pilot}, subset={subset}, seeds={seeds}', flush=True)
        # Persist complete groups so an interrupted run still has inspectable results.
        pd.DataFrame(rows).to_csv(args.output/'metrics.csv', index=False)
        pd.DataFrame(unavailable).to_csv(args.output/'infeasible.csv', index=False)
    metrics = pd.DataFrame(rows)
    questions = pd.concat(qframes, ignore_index=True)
    questions.to_csv(args.output/'question_metrics.csv.gz', index=False, compression='gzip')
    pd.DataFrame(baseline_rows).to_csv(args.output/'model_baseline.csv', index=False)
    pd.concat(baseline_frames, ignore_index=True).to_csv(args.output/'baseline_questions.csv', index=False)
    human_rows=[]
    hk=['corpus','split','model','subset','pilot_per_question','budget_fraction','seed','method']
    for key,sub in questions.groupby(hk, observed=True):
        for eta in (.02,.05):
            hm=metrics_from_questions(sub.errors.to_numpy()+eta*sub.reviewed.to_numpy(),sub.n.to_numpy())
            human_rows.append({**dict(zip(hk,key)),'reviewer_error':eta,**hm})
    pd.DataFrame(human_rows).to_csv(args.output/'reviewer_error_sensitivity.csv',index=False)
    summary = summarize(metrics)
    summary.to_csv(args.output/'summary.csv', index=False)
    serial_cal = {}
    for key, val in calibrators.items():
        serial_cal['/'.join(key)] = {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in val.items()}
    (args.output/'calibrators.json').write_text(json.dumps(serial_cal, indent=2))
    print('Computing paired question bootstrap', flush=True)
    bootstrap_questions=questions[(questions.subset=='all_questions') & (questions.pilot_per_question==args.primary_pilot)]
    paired_bootstrap(bootstrap_questions, 100 if args.quick else args.bootstrap_draws).to_csv(args.output/'paired_bootstrap.csv', index=False)
    print(f'Completed {len(metrics)} replay rows; {len(questions)} question rows.', flush=True)


if __name__ == '__main__':
    main()
