"""Tests of workload accounting and the policy-replay estimand."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from evaluate import metrics_from_questions, question_outcomes, quota_review, replay_seed, top_k
from review_policy import fit_source_calibrator

class EvaluationTests(unittest.TestCase):
    def test_original_denominator_after_review(self):
        metrics,q=question_outcomes(np.array([0,1,0,1]),np.array([1,1,1,0]),
                                   np.array(['a','a','b','b']),[0])
        self.assertEqual(metrics['pooled_error'],.5)
        self.assertEqual(metrics['macro_question_error'],.5)
        self.assertEqual(metrics['worst_question_error'],1.)
        self.assertEqual(metrics['false_correct_per_answer'],.25)
        self.assertEqual(metrics['false_incorrect_per_answer'],.25)
        self.assertEqual(q.loc[q.question_id=='a','n'].iloc[0],2)

    def test_quota_conserves_budget_and_pilots(self):
        risk=np.linspace(.01,.99,15)
        q=np.array(['a']*3+['b']*5+['c']*7)
        pilots=np.array([0,1,3,4,8,9])
        for budget in range(6,16):
            selected=quota_review(risk,q,budget,pilots)
            self.assertEqual(len(selected),budget)
            self.assertTrue(set(pilots).issubset(selected))

    def test_infeasible_pilot_never_receives_free_reviews(self):
        rng=np.random.default_rng(50);p=rng.uniform(.01,.99,120);y=rng.binomial(1,p)
        q=np.repeat(['a','b','c','d'],30)
        f=pd.DataFrame({'p_correct':p,'y':y,'pred':p>=.5,'question_id':q})
        c=fit_source_calibrator(p,y,q);c['source_error_rate']=float(np.mean((p>=.5)!=y))
        rows,_,unavailable=replay_seed(f,c,5,820000,(.1,))
        self.assertEqual(len(unavailable),1)
        self.assertEqual({r['method'] for r in rows},
                         {'random_review','global_uncertainty','global_error'})
        self.assertEqual(unavailable[0]['pilot_cost'],20)
        self.assertEqual(unavailable[0]['budget'],12)

    def test_question_outputs_preserve_denominators(self):
        rng=np.random.default_rng(50);p=rng.uniform(.01,.99,120);y=rng.binomial(1,p)
        q=np.repeat(['a','b','c','d'],30)
        f=pd.DataFrame({'p_correct':p,'y':y,'pred':p>=.5,'question_id':q})
        c=fit_source_calibrator(p,y,q);c['source_error_rate']=float(np.mean((p>=.5)!=y))
        rows,questions,_=replay_seed(f,c,5,820000,(.3,))
        for row,table in zip(rows,questions):
            self.assertTrue((table.n==30).all())
            self.assertTrue((table.n_total==120).all())
            self.assertAlmostEqual(row['worst_question_error'],(table.errors/table.n).max())
            self.assertAlmostEqual(row['pooled_error'],table.errors.sum()/table.n.sum())

    def test_global_ranking_obeys_paid_pilots(self):
        selected=top_k(np.array([.1,.2,.5,.9]),3,[0])
        self.assertEqual(set(selected),{0,2,3})

    def test_replay_question_records_preserve_denominators_and_metrics(self):
        # Unequal question sizes expose accidental replacement by batch metadata.
        rng=np.random.default_rng(51)
        p=rng.uniform(.01,.99,60)
        y=rng.integers(0,2,len(p))
        q=np.repeat(['a','b','c'],[10,20,30])
        frame=pd.DataFrame({'p_correct':p,'y':y,'pred':p>=.5,'question_id':q})
        calibrator=fit_source_calibrator(p,y,q)
        calibrator['source_error_rate']=float(np.mean((p>=.5)!=y))
        rows,question_frames,unavailable=replay_seed(frame,calibrator,2,820000,(.3,))
        self.assertFalse(unavailable)
        self.assertEqual(len(question_frames),len(rows))
        by_method={row['method']:row for row in rows}
        for questions in question_frames:
            method=questions['method'].iloc[0]
            with self.subTest(method=method):
                self.assertEqual(int(questions.n.sum()),len(frame))
                np.testing.assert_array_equal(questions.n.to_numpy(),[10,20,30])
                np.testing.assert_allclose(questions.errors/questions.n,questions.error_rate)
                self.assertEqual(int(questions.reviewed.sum()),by_method[method]['budget'])
                recomputed=metrics_from_questions(questions.errors.to_numpy(),
                    questions.n.to_numpy(),questions.false_correct.to_numpy(),
                    questions.false_incorrect.to_numpy())
                for metric,value in recomputed.items():
                    self.assertAlmostEqual(value,by_method[method][metric],places=14,
                                           msg=f'{method}: {metric}')

if __name__=='__main__':unittest.main()
