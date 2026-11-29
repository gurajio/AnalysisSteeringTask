"""同じ参加者・経路条件の試行を重ね，計測区間の幅方向の試行間分散を比べる。

序盤は第1～100試行，終盤は第301～400試行。成立試行のうち coreExitMs を
記録したものを対象とし，逸脱を含める。経路の固定中心線からの符号付き距離を
通過時間の200等間隔時点に線形補間する。時間平滑化・試行ごとの中心化はしない。
各時点で試行間の標本分散 (ddof=1) を計算し，その200時点の算術平均を
参加者の代表値とする。条件内の序盤－終盤を対応のある両側 t 検定で比較する。
Holm補正は主分析・MTをそろえた補助分析のそれぞれで3経路条件に適用する。

補助分析では100 ms刻みの固定MT帯のうち，両期に5試行以上ある帯だけを使う。
参加者・期・帯ごとに分散を求め，帯ごとの重みを両期の少ない方の試行数とする。
この重みを両期に共通して使う。比較可能な帯のない参加者は補助分析だけで除く。
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
from scipy.stats import ttest_rel

from analysis import load_rows
from app import task_geometry

CONDITIONS = {'C1': 'ベースライン', 'C2': '長距離', 'C3': '幅狭'}
PERIODS = ('early', 'late')
GRID = np.linspace(0.0, 1.0, 200)
BIN_WIDTH_MS = 100
MIN_PER_BIN = 5


def read_periods(folder):
    groups = defaultdict(lambda: {'early': [], 'late': []})
    seen = set()
    shapes = {}
    skipped = defaultdict(int)
    for row in load_rows(folder):
        if row['phase'] != 'practice' or row['condition'] not in CONDITIONS or not row['countedAsTrial']:
            continue
        n = row['n']
        if 1 <= n <= 100:
            period = 'early'
        elif 301 <= n <= 400:
            period = 'late'
        else:
            continue
        condition, person = row['condition'], row['participant']
        key = (condition, person, n)
        if key in seen:
            raise ValueError(f'Duplicate counted trial: {key}')
        seen.add(key)
        if row['coreExitMs'] is None:
            skipped[condition, period] += 1
            continue
        shape = (row['amplitude'], row['width'], row['experimentMode'])
        if shapes.setdefault(condition, shape) != shape:
            raise ValueError(f'Inconsistent path geometry: {key}')
        points = row['coreTrajectory']
        duration = row['coreMtMs']['MT']
        if points is None or len(points) < 2 or not duration:
            raise ValueError(f'Invalid core trajectory: {key}')
        t = points[:, 0]
        if not np.all(np.diff(t) > 0) or not np.isclose(t[-1] - t[0], duration):
            raise ValueError(f'Invalid core timestamps: {key}')
        _, origin, _, normal = task_geometry(shape[0], shape[1])
        lateral = (points[:, 1:3] - origin) @ normal
        trace = np.interp(GRID, (t - t[0]) / (t[-1] - t[0]), lateral)
        if not np.isfinite(trace).all():
            raise ValueError(f'Nonfinite interpolation: {key}')
        groups[condition, person][period].append((duration, trace))
    return groups, skipped


def all_trials_and_mt_strata(blocks):
    # Rows of each matrix are trials; columns are aligned time points.
    early_rows, late_rows = (blocks[period] for period in PERIODS)
    early = np.stack([trace for _, trace in early_rows])
    late = np.stack([trace for _, trace in late_rows])
    if min(len(early), len(late)) < 2:
        raise ValueError('At least two trials per period are needed.')
    yield ('all', early.var(axis=0, ddof=1), late.var(axis=0, ddof=1),
           len(early), len(late), [], [])
    early_bins = np.floor_divide([mt for mt, _ in early_rows], BIN_WIDTH_MS).astype(int)
    late_bins = np.floor_divide([mt for mt, _ in late_rows], BIN_WIDTH_MS).astype(int)
    early_curves, late_curves, weights, lower_bounds = [], [], [], []
    early_count = late_count = 0
    for band in np.intersect1d(early_bins, late_bins):
        e = early[early_bins == band]
        l = late[late_bins == band]
        weight = min(len(e), len(l))
        if weight < MIN_PER_BIN:
            continue
        weights.append(weight)
        lower_bounds.append(int(band) * BIN_WIDTH_MS)
        early_curves.append(e.var(axis=0, ddof=1))
        late_curves.append(l.var(axis=0, ddof=1))
        early_count += len(e)
        late_count += len(l)
    if weights:
        yield ('common_mt_bins', np.average(early_curves, axis=0, weights=weights),
               np.average(late_curves, axis=0, weights=weights),
               early_count, late_count, lower_bounds, weights)


def summarize(groups):
    participants = []
    curves = defaultdict(list)
    for (condition, person), periods in sorted(groups.items()):
        for mode, early, late, ne, nl, bands, weights in all_trials_and_mt_strata(periods):
            values = np.stack((early, late))
            curves[mode, condition].append(values)
            e, l = values.mean(axis=1)
            participants.append(dict(analysis=mode, condition=condition, participant=person,
                                     early_trials=ne, late_trials=nl, early_px2=e, late_px2=l,
                                     reduction_px2=e-l, mt_bin_lower_ms='|'.join(map(str, bands)),
                                     mt_bin_weights='|'.join(map(str, weights))))
    tests, series = [], []
    for mode in ('all', 'common_mt_bins'):
        family = []
        for condition in CONDITIONS:
            members = [r for r in participants if r['analysis'] == mode and r['condition'] == condition]
            if len(members) < 2:
                continue
            paired = np.array([[r['early_px2'], r['late_px2']] for r in members])
            e, l = paired.T
            test = ttest_rel(e, l)
            ci = test.confidence_interval(confidence_level=0.95)
            family.append(dict(analysis=mode, condition=condition, n=len(e),
                               early_trials=sum(r['early_trials'] for r in members),
                               late_trials=sum(r['late_trials'] for r in members),
                               early_mean_px2=e.mean(), late_mean_px2=l.mean(),
                               reduction_px2=(e-l).mean(),
                               paired_ci95_low_unadjusted=ci.low, paired_ci95_high_unadjusted=ci.high,
                               people_with_decrease=int((l<e).sum()),
                               t=test.statistic, df=len(e)-1, p_raw=test.pvalue))
            time_means = np.mean(curves[mode, condition], axis=0)
            for u, ve, vl in zip(GRID, *time_means):
                series.append(dict(analysis=mode, condition=condition, normalized_time_pct=100*u,
                                   early_mean_px2=ve, late_mean_px2=vl))
        prev = 0.0
        for i, row in enumerate(sorted(family, key=lambda v:v['p_raw'])):
            prev = max(prev, min(1.0, (len(family)-i) * row['p_raw']))
            row['p_holm'] = prev
        tests.extend(family)
    return participants, tests, series


@lru_cache
def jp(size, weight='W4'):
    family = 'ヒラギノ角ゴシック ' + weight + '.ttc'
    path = next((p for p in Path('/System/Library/Fonts').glob('*.ttc')
                 if unicodedata.normalize('NFC', p.name) == family), None)
    if path:
        return font_manager.FontProperties(fname=path, size=size)
    return font_manager.FontProperties(family='sans-serif', size=size)


def draw_figure(series, participants, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 8), dpi=125,
                             gridspec_kw={'height_ratios': [1.26, 0.91]})
    fig.subplots_adjust(left=.088, right=.972, top=.795, bottom=.14, wspace=.21, hspace=.57)
    ink = '#20272a'
    gray = '#556267'
    early_color, late_color = '#677983', '#087766'
    fig.text(.081, .95, '序盤と終盤における軌跡の試行間分散', fontproperties=jp(20,'W6'),
             ha='left', va='center', color=ink)
    group_values = [r[key] for r in series if r['analysis']=='all'
                    for key in ('early_mean_px2','late_mean_px2')]
    person_values = [r[key] for r in participants if r['analysis']=='all' for key in ('early_px2','late_px2')]
    tops = [ticker.MaxNLocator(nbins=4, steps=[1,2,2.5,5,10]).tick_values(0., max(v)*1.035)
            for v in (group_values, person_values)]
    for col, (condition, name) in enumerate(CONDITIONS.items()):
        top, bottom = axes[:, col]
        top.set_title(f'{name}（{condition}）', loc='left', color=ink,
                      fontproperties=jp(13,'W6'), pad=9)
        values = [r for r in series if r['analysis']=='all' and r['condition']==condition]
        times = [r['normalized_time_pct'] for r in values]
        top.plot(times,[r['early_mean_px2'] for r in values],label='序盤（第1～100試行）',
                 linestyle=(0,(4,2)),color=early_color,linewidth=1.85)
        top.plot(times,[r['late_mean_px2'] for r in values],label='終盤（第301～400試行）',
                 color=late_color,linewidth=2.05)
        top.set_xlim(0,100)
        top.set_xticks([0,25,50,75,100])
        top.set_xlabel('通過時間（%）', fontproperties=jp(10.5),color=gray)
        subset=[r for r in participants if r['analysis']=='all' and r['condition']==condition]
        values=np.array([[r['early_px2'],r['late_px2']] for r in subset])
        for a,b in values:
            bottom.plot([0,1],[a,b],color='#bec8cd',linewidth=.95,marker='o',markersize=2.5,zorder=2)
        bottom.plot([0,1],values.mean(axis=0),color='#333f44',linewidth=2.05,zorder=3)
        bottom.scatter([0,1],values.mean(axis=0),color=[early_color,late_color],s=25,zorder=4)
        bottom.set_xlim(-.22,1.22)
        bottom.set_xticks([0,1],['序盤','終盤'],fontproperties=jp(11))
        for rownum, ax in enumerate((top,bottom)):
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#e0e5e7',linewidth=.7)
            ax.set_yticks(tops[rownum])
            ax.set_ylim(0., tops[rownum][-1])
            ax.spines[['top','right']].set_visible(False)
            for side in ('left','bottom'):
                ax.spines[side].set_color('#a9b3b7')
                ax.spines[side].set_linewidth(.8)
            ax.tick_params(axis='both',labelcolor=gray,color='#a9b3b7',length=3.3,pad=4)
    axes[0,0].set_ylabel('試行間分散（px²）',fontproperties=jp(12),color=ink)
    axes[1,0].set_ylabel('時間平均分散（px²）',fontproperties=jp(12),color=ink)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='center left',bbox_to_anchor=(.081,.884),
               ncol=2,frameon=False,prop=jp(12),labelcolor=ink,handlelength=2.8,columnspacing=2)
    fig.text(.083,.045,'上段は各時点の試行間分散を参加者10名で平均した値。下段は200時点の平均分散で，細線が各参加者，太線が条件平均。',
             va='center',ha='left',fontproperties=jp(10.5),color=gray)
    fig.savefig(output, dpi=125, facecolor='white',metadata={'Title':'Trial-to-trial lateral trajectory variance'})
    plt.close(fig)


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'inputCSV')
    parser.add_argument('--output', type=Path, default=ROOT/'output'/('practice_intertrial_variance_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups, skipped=read_periods(args.input)
    participants, tests, series=summarize(groups)
    if any((args.output/name).exists() for name in ('condition_summary.csv','participant_pairs.csv','timecourse.csv','trajectory_variance.png')):
        raise FileExistsError('Choose a fresh output directory for this run.')
    write_csv(args.output/'condition_summary.csv', tests)
    write_csv(args.output/'participant_pairs.csv', participants)
    write_csv(args.output/'timecourse.csv', series)
    draw_figure(series, participants, args.output/'trajectory_variance.png')
    for condition in CONDITIONS:
        print(condition, 'missing exit, early/late', [skipped[condition,p] for p in PERIODS])
    for row in tests:
        print(row['analysis'],row['condition'],'n =',row['n'],'trials',row['early_trials'],row['late_trials'],
              'early, late, reduction, CI, t, p, Holm =',
              [round(float(row[k]),5) for k in ('early_mean_px2','late_mean_px2','reduction_px2',
               'paired_ci95_low_unadjusted','paired_ci95_high_unadjusted','t','p_raw','p_holm')],
              'decreased',row['people_with_decrease'])


if __name__ == '__main__':
    main()

