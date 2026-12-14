"""Compare regenerated numerical result tables with the archived experiment."""
import argparse
from pathlib import Path
import pandas as pd

TABLES = (
    'metrics.csv', 'summary.csv', 'question_metrics.csv.gz',
    'model_baseline.csv', 'baseline_questions.csv', 'infeasible.csv',
    'paired_bootstrap.csv', 'reviewer_error_sensitivity.csv',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected', type=Path, default=Path('results'))
    parser.add_argument('--actual', type=Path, default=Path('reproduced'))
    args = parser.parse_args()
    for name in TABLES:
        expected = pd.read_csv(args.expected / name)
        actual = pd.read_csv(args.actual / name)
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False,
                                      check_exact=False, rtol=1e-10, atol=1e-12)
        print(f'PASS: {name} ({len(expected):,} rows)')
    print('All archived numerical result tables reproduced.')


if __name__ == '__main__':
    main()
