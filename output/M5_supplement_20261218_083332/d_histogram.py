import json
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import supplement as S

COLORS = {'C1': '#1f77b4', 'C2': '#ff7f0e', 'C3': '#2ca02c'}


def main():
    rows = S.load_rows(S.root / 'inputCSV')
    rng = np.random.default_rng(S.SEED)
    res = S.run(rows, True, rng)
    summary, _ = S.summarize(res)
    saved = json.load(open(S.folder / 'results.json', encoding='utf-8'))['main']
    for c in S.CONDS:
        assert np.allclose(summary[c]['d_ci'], saved[c]['d_ci'])
    draws = {c: np.array([x['d'] for x in res['draws'][c]]) * 100 for c in S.CONDS}
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(S.folder / f'd_bootstrap_draws_{stamp}.csv', 'x', encoding='utf-8') as f:
        f.write('draw,' + ','.join(S.CONDS) + '\n')
        for i in range(S.BOOT):
            f.write(f'{i + 1},' + ','.join(f'{draws[c][i]:.6f}' for c in S.CONDS) + '\n')
    bins = np.arange(0, max(v.max() for v in draws.values()) + 2.5, 2.5)
    fig, ax = plt.subplots(figsize=(16, 10), dpi=100)
    for c in S.CONDS:
        a, w = S.GEOMETRY[c]
        lo, hi = summary[c]['d_ci']
        ax.hist(draws[c], bins=bins, color=COLORS[c], alpha=0.4, label=f'{c} (A={a}, W={w}): d={summary[c]["d"] * 100:.1f}%, 95% CI [{lo * 100:.1f}, {hi * 100:.1f}]')
        ax.hist(draws[c], bins=bins, color=COLORS[c], histtype='step', linewidth=2)
        ax.axvline(summary[c]['d'] * 100, color=COLORS[c], linewidth=3)
        for v in (lo, hi):
            ax.axvline(v * 100, color=COLORS[c], linewidth=2, linestyle='--')
    ax.set_xlabel('Post-break MT increase rate d (%)', fontsize=22)
    ax.set_ylabel('Bootstrap draws (of 2000)', fontsize=22)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=16)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    path = S.folder / f'd_bootstrap_histogram_{stamp}.png'
    with open(path, 'xb') as f:
        fig.savefig(f, format='png')
    print(path)
    for c in S.CONDS:
        print(c, 'median', round(float(np.median(draws[c])), 1), 'zero share', round(float(np.mean(draws[c] < 0.01)), 3))
    for a, b in (('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3')):
        lo = max(np.percentile(draws[a], 2.5), np.percentile(draws[b], 2.5))
        hi = min(np.percentile(draws[a], 97.5), np.percentile(draws[b], 97.5))
        print(a, b, 'CI overlap', [round(lo, 1), round(hi, 1)] if lo < hi else None)


if __name__ == '__main__':
    main()
