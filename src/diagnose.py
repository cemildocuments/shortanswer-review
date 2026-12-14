"""Exploratory diagnosis of frozen question-risk estimates, without policy tuning.

This analysis was added after the initial Beetle replay revealed mixed effects.
It does not select policies, priors, pilots, model settings, or reported splits.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from evaluate import normalize_columns,SEED_START
from review_policy import predict_error,posterior_question_risk

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--results',type=Path,default=Path('results'));a=ap.parse_args()
    frame=normalize_columns(pd.read_csv(a.data/'predictions.csv'))
    calibrators=json.loads((a.results/'calibrators.json').read_text())
    rows=[];details=[]
    for (corpus,split,model),f in frame.groupby(['corpus','split','model'],sort=True):
        if split not in ['uq','ud']:continue
        f=f.sort_values(['question_id','record_id']).reset_index(drop=True)
        qids=f.question_id.to_numpy();qnames=np.unique(qids)
        cal=calibrators[corpus+'/'+model];base=predict_error(f.p_correct.to_numpy(),cal)
        error=(f.y.to_numpy()!=f.pred.to_numpy()).astype(int)
        groups=[np.flatnonzero(qids==q) for q in qnames]
        for seed in range(SEED_START,SEED_START+100):
            rng=np.random.default_rng(seed)
            pilots=np.sort(np.concatenate([rng.choice(idx,min(5,len(idx)),replace=False) for idx in groups]))
            post=posterior_question_risk(base,qids,pilots,error[pilots],tau=cal['tau'])
            unreviewed=np.ones(len(f),bool);unreviewed[pilots]=False
            rates=[];bb=[];pp=[]
            for q,idx in zip(qnames,groups):
                left=idx[unreviewed[idx]]
                if not len(left):continue
                truth=float(error[left].mean());br=float(base[left].mean());pr=float(post[left].mean())
                rates.append(truth);bb.append(br);pp.append(pr)
                details.append(dict(corpus=corpus,split=split,model=model,seed=seed,question_id=q,
                                    unaudited_n=len(left),observed_error=truth,source_estimate=br,posterior_estimate=pr))
            yy=np.array(rates)
            for name,est in [('source',bb),('pilot_posterior',pp)]:
                xx=np.array(est)
                rho=float(spearmanr(xx,yy).statistic) if np.std(xx)>0 and np.std(yy)>0 else np.nan
                rows.append(dict(corpus=corpus,split=split,model=model,seed=seed,estimator=name,
                                 question_mae=float(np.abs(xx-yy).mean()),question_rmse=float(np.sqrt(np.mean((xx-yy)**2))),
                                 question_spearman=rho,underestimate_worst=float(yy[np.argmax(yy)]-xx[np.argmax(yy)]),
                                 tau=cal['tau']))
    pd.DataFrame(rows).to_csv(a.results/'risk_diagnostics.csv',index=False)
    pd.DataFrame(details).to_csv(a.results/'question_risk_diagnostics.csv',index=False)
    print(pd.DataFrame(rows).groupby(['corpus','split','model','estimator'])[['question_mae','question_spearman','underestimate_worst']].mean().round(4).to_string())
if __name__=='__main__':main()
