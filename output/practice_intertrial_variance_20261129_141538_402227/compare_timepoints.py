"""Compare early and late lateral variance at 200 normalized instants.

For each person the early/late labels swap for the entire variance curve
together. The reference statistic is the maximum absolute paired t over
all 200 instants. Each condition includes ten independent participants.
The sign-flip test assumes symmetry of the paired difference curves under
the null. Holm correction covers the three condition-level tests within
each analysis (all trials or common MT bands).
"""
from itertools import product
from pathlib import Path

from compare_intertrial_variance import (
    CONDITIONS, GRID, ROOT, all_trials_and_mt_strata, np, read_periods, write_csv,
)


def max_t_test(differences):
    n = len(differences)
    # Each sign pattern preserves the dependence among a person's 200 points.
    signs = np.array(list(product((1., -1.), repeat=n)))
    signed_means = (signs @ differences) / n
    sums_of_squares = np.square(differences).sum(axis=0)
    corrected_ss = sums_of_squares - n * np.square(signed_means)
    if np.any(corrected_ss <= 0):
        raise ValueError("A variance difference has zero spread across participants.")
    absolute_t = np.abs(signed_means) / np.sqrt(corrected_ss / (n * (n - 1)))
    maxima = absolute_t.max(axis=1)
    # Row zero uses the observed (all-positive) labeling; ties count in the tail.
    observed = absolute_t[0]
    peak = int(observed.argmax())
    bound = observed[peak] * (1. - 1e-12)
    return dict(n=n, normalized_time_at_peak_pct=100*GRID[peak],
                max_abs_t=observed[peak], sign_patterns=len(signs),
                p_across_time=float(np.mean(maxima >= bound)))


def main():
    out = Path(__file__).resolve().parent / 'timepoint_tests.csv'
    if out.exists():
        raise FileExistsError(out)
    groups, _ = read_periods(ROOT / 'inputCSV')
    curves = {}
    for (condition, person), blocks in sorted(groups.items()):
        for mode, early, late, *_ in all_trials_and_mt_strata(blocks):
            curves.setdefault((mode, condition), []).append(early - late)
    rows = []
    for mode in ('all', 'common_mt_bins'):
        family = []
        for condition in CONDITIONS:
            paired = np.stack(curves[mode, condition])
            row = dict(analysis=mode, condition=condition, **max_t_test(paired))
            family.append(row)
        last = 0.
        for rank, row in enumerate(sorted(family, key=lambda r: r['p_across_time'])):
            last = max(last, min(1., (len(family) - rank) * row['p_across_time']))
            row['p_holm_conditions'] = last
        rows.extend(family)
    write_csv(out, rows)
    for row in rows:
        print(row['analysis'], row['condition'], row['p_across_time'], row['p_holm_conditions'])


if __name__ == '__main__':
    main()
