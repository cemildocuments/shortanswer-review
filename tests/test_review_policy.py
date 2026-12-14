"""Independent exhaustive checks of the optimization and information boundary."""
import inspect
import itertools
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from review_policy import (
    fit_source_calibrator, posterior_question_risk, predict_error,
    question_burdens, select_minimax,
)


class ReviewPolicyTests(unittest.TestCase):
    def test_minimax_and_pooled_tiebreak_against_exhaustive_search(self):
        rng = np.random.default_rng(113)
        for trial in range(50):
            n = 8
            questions = np.array(["a"] * 2 + ["b"] * 3 + ["c"] * 3)
            # Include ties and exact zero risks in addition to continuous risks.
            risks = rng.choice([0.0, 0.1, 0.2, 0.5, 0.9], n) if trial < 25 else rng.uniform(size=n)
            pilot = np.array([1, 4]) if trial % 2 else np.array([], dtype=int)
            for budget in range(len(pilot), n + 1):
                selected = select_minimax(risks, questions, budget, pilot)
                self.assertEqual(len(selected), budget)
                self.assertTrue(set(pilot).issubset(set(selected)))
                _, burdens = question_burdens(risks, questions, selected)
                remaining = risks.copy()
                remaining[selected] = 0.0
                observed = (float(burdens.max()), float(remaining.sum()))
                available = sorted(set(range(n)) - set(pilot))
                candidates = []
                for extras in itertools.combinations(available, budget - len(pilot)):
                    reviewed = np.array(list(pilot) + list(extras), dtype=int)
                    _, burdens = question_burdens(risks, questions, reviewed)
                    remaining = risks.copy()
                    remaining[reviewed] = 0.0
                    candidates.append((float(burdens.max()), float(remaining.sum())))
                minmax = min(x[0] for x in candidates)
                minsum = min(x[1] for x in candidates if abs(x[0] - minmax) < 1e-12)
                self.assertAlmostEqual(observed[0], minmax, places=12)
                self.assertAlmostEqual(observed[1], minsum, places=12)

    def test_stable_ties_and_original_denominator(self):
        risks = np.array([0.8, 0.8, 0.8, 0.8])
        q = np.array(["a", "a", "b", "b"])
        selected = select_minimax(risks, q, 2)
        np.testing.assert_array_equal(selected, [0, 2])
        names, burden = question_burdens(np.ones(4), q, selected)
        np.testing.assert_array_equal(names, ["a", "b"])
        np.testing.assert_array_equal(burden, [0.5, 0.5])

    def test_pilot_error_information_is_local(self):
        base = np.repeat(0.2, 6)
        questions = np.array(["a"] * 3 + ["b"] * 3)
        zero = posterior_question_risk(base, questions, [0], [0], tau=1.0)
        one = posterior_question_risk(base, questions, [0], [1], tau=1.0)
        self.assertTrue(np.all(one[:3] > zero[:3]))
        np.testing.assert_array_equal(one[3:], zero[3:])
        np.testing.assert_allclose(posterior_question_risk(base, questions, [0], [1], tau=0), base)
        # Deployment functions have no unreviewed/full-label input argument.
        self.assertNotIn("y_true", inspect.signature(posterior_question_risk).parameters)
        self.assertNotIn("y_true", inspect.signature(select_minimax).parameters)

    def test_calibrator_is_finite_and_serializable(self):
        import json
        p = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        y = np.array([0, 1, 0, 1, 1, 0, 1])
        c = fit_source_calibrator(p, y, ["a", "a", "a", "b", "b", "b", "b"])
        self.assertIsInstance(json.dumps(c), str)
        e = predict_error(p, c)
        self.assertTrue(np.all((e > 0) & (e < 1)))

    def test_infeasible_pilot_fails_explicitly(self):
        with self.assertRaises(ValueError):
            select_minimax([0.5, 0.5], ["a", "a"], 0, [0])


if __name__ == "__main__":
    unittest.main()
