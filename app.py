import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.cache'))

import argparse
import base64
import io
import json
import re
import secrets
import tempfile
import webbrowser
from collections import OrderedDict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from analysis import DEVIATION_MODES, MT_OUTLIERS, analyze, analyze_regressions, load_rows, trial_range
from break_regression import analyze_breaks
from analysis import following_mean, speed_profile, task_geometry, unique_times

ROWS = []
REVISION = secrets.token_hex(16)
RESULTS = OrderedDict()
COLORS = {}
CONDITION_COLORS = {'C1': '#1f77b4', 'C2': '#ff7f0e', 'C3': '#2ca02c'}
PROFILE_PAGE_SIZE = 6


def style_axes(ax):
    ax.xaxis.label.set_size(22)
    ax.yaxis.label.set_size(22)
    ax.tick_params(axis='both', labelsize=18)


def draw_trial_guides(ax):
    left, right = ax.get_xlim()
    for trial in (100, 200, 300):
        if left <= trial <= right:
            ax.axvline(trial, color='0.65', linestyle='--', linewidth=1, zorder=0)


def series_label(series):
    if series['participant'] == 'Mean':
        return series['condition']
    return f"{series['participant']} / {series['condition']}"


def series_legend(ax):
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False,
                  ncols=(len(handles) + 24) // 25, fontsize=13)


def plot_result(result, key):
    learning = key in ('learning', 'learning_inverse_TPe')
    metric = ('1/TPe' if key == 'learning_inverse_TPe' else 'MT') if learning else key.split('_')[-1]
    fig = Figure(figsize=(16, 10), dpi=100, layout='constrained')
    ax = fig.subplots()
    style_axes(ax)
    options = result['options']
    conditions = options['conditions']
    labels = sorted({s['participant'] for s in result['summary']})
    styles = ['-', '--', ':', '-.']
    if key.startswith('mean_'):
        if options['mode'] == 'mean':
            for i, condition in enumerate(conditions):
                row = next((s for s in result['summary'] if s['participant'] == 'Mean' and s['condition'] == condition), None)
                value = row[metric] if row and row[metric] is not None else float('nan')
                ax.bar(i, value, width=.65, color=CONDITION_COLORS.get(condition, '#0f766e'))
        else:
            for j, label in enumerate(labels):
                xs, ys = [], []
                for i, condition in enumerate(conditions):
                    row = next((s for s in result['summary'] if s['participant'] == label and s['condition'] == condition), None)
                    xs.append(i + (j - (len(labels) - 1) / 2) * .65 / max(len(labels), 1))
                    ys.append(row[metric] if row and row[metric] is not None else float('nan'))
                ax.bar(xs, ys, width=.65 / max(len(labels), 1), label=label, color=COLORS.get(label, '#0f766e'))
        ax.set_xticks(range(len(conditions)), conditions)
        ax.set_xlabel('Condition')
    elif learning:
        for fit in result['inverseFits' if metric == '1/TPe' else 'fits']:
            label = series_label(fit)
            color = (CONDITION_COLORS.get(fit['condition'], '#0f766e') if options['mode'] == 'mean'
                     else COLORS.get(fit['participant'], '#0f766e'))
            ax.scatter(fit['observedX'], fit['observedY'], s=10, alpha=.3, color=color)
            if fit['ok']:
                ax.plot(fit['x'], fit['y'], color=color, linestyle=styles[conditions.index(fit['condition']) % 4], label=label)
        ax.set_xlabel('Trial number within condition')
    else:
        for line in result['series']:
            y = [v if v is not None else float('nan') for v in line[metric]]
            color = (CONDITION_COLORS.get(line['condition'], '#0f766e') if options['mode'] == 'mean'
                     else COLORS.get(line['participant'], '#0f766e'))
            linestyle = styles[conditions.index(line['condition']) % len(styles)]
            ax.plot(line['x'], y, marker='o', markersize=4, color=color,
                    linestyle=linestyle, label=series_label(line))
        ax.set_xlabel(f"Trial number ({options['bin']}-trial bin midpoint)")
    start, end = trial_range(options)
    if not key.startswith('mean_') and (start > 1 or end is not None):
        last = end if end is not None else max(
            [start] + [x for line in result['series'] for x in line['x']]
            + [x for fit in result['fits'] for x in fit['observedX']])
        ax.set_xlim(start - 1, max(last, start))
    if not key.startswith('mean_') and ax.has_data():
        draw_trial_guides(ax)
    unit = {'MT': 'ms', 'ER': '%', 'TPe': '1/s', '1/TPe': 's', 'IP': 'ms', 'MTVariance': 'ms²', 'We': 'px'}[metric]
    metric_label = {'MTVariance': 'Within-participant MT sample variance', 'We': 'Mean trial We',
                    'IP': 'IP, core MT / nominal ID'}.get(metric, metric)
    ax.set_ylabel(f'{metric_label} ({unit})')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    if metric == 'ER':
        ax.set_ylim(0, 100)
    elif not (learning and options.get('aBound') == 'free'):
        ax.set_ylim(bottom=0)
    series_legend(ax)
    if not result['summary']:
        ax.text(.5, .5, 'No data for the current selection', transform=ax.transAxes, ha='center')
    if metric == 'IP' and result['summary'] and all(v is None for line in result['series'] for v in line['IP']):
        ax.text(.5, .5, 'IP unavailable: valid core MT and nominal ID required', transform=ax.transAxes, ha='center')
    if metric in ('MTVariance', 'We') and result['summary'] and all(v is None for line in result['series'] for v in line[metric]):
        ax.text(.5, .5, 'Insufficient valid data for ' + metric_label, transform=ax.transAxes, ha='center')
    data = io.BytesIO()
    fig.savefig(data, format='png', dpi=100)
    return data.getvalue()


def plot_regression(result, model):
    fig = Figure(figsize=(16, 10), dpi=100, layout='constrained')
    ax = fig.subplots()
    style_axes(ax)
    options = result['options']
    conditions = options['conditions']
    styles = ['-', '--', ':', '-.']
    plotted = [fit for fit in result['regressionFits'][model] if fit['condition'] != 'C2+C3']
    for fit in plotted:
        color = (CONDITION_COLORS.get(fit['condition'], '#0f766e') if options['mode'] == 'mean'
                 else COLORS.get(fit['participant'], '#0f766e'))
        label = series_label(fit)
        ax.scatter(fit['observedX'], fit['observedY'], s=10, alpha=.3, color=color)
        if fit['ok']:
            ax.plot(fit['x'], fit['y'], color=color,
                    linestyle=styles[conditions.index(fit['condition']) % len(styles)],
                    label=label)
    start, end = trial_range(options)
    if start > 1 or end is not None:
        last = end if end is not None else max([start] + [x for fit in plotted for x in fit['observedX']])
        ax.set_xlim(start - 1, max(last, start))
    if ax.has_data():
        draw_trial_guides(ax)
    ax.set_xlabel('Trial number within condition')
    ax.set_ylabel('1/TPe (s)' if options.get('regressionMetric') == '1/TPe' else 'MT (ms)')
    ax.set_ylim(bottom=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    series_legend(ax)
    if not plotted:
        message = 'Regression is available for practice data only' if options['phase'] != 'practice' else 'No data for the current selection'
        ax.text(.5, .5, message, transform=ax.transAxes, ha='center')
    data = io.BytesIO()
    fig.savefig(data, format='png', dpi=100)
    return data.getvalue()


def trajectory_rows(data):
    if data.get('revision') != REVISION:
        raise ValueError('データが再読み込みされました。ページを再読み込みしてください')
    meta = metadata()
    if data.get('participant') not in meta['participants'] or data.get('condition') not in meta['conditions']:
        raise ValueError('参加者または条件が不正です')
    if data.get('phase') not in ('practice', 'post'):
        raise ValueError('phaseが不正です')
    return [(i, r) for i, r in enumerate(ROWS) if r['participant'] == data['participant']
            and r['condition'] == data['condition'] and r['phase'] == data['phase']]


def trajectory_catalog(data):
    return dict(rows=[dict(id=i, n=r['n'], attempt=r['attempt'], success=r['success'],
                          counted=r['countedAsTrial'], coreExit=r['coreExitMs'] is not None,
                          error=r['errorType'], source=r['source'], line=r['line'])
                      for i, r in trajectory_rows(data)])


def replay_records(data):
    if data.get('revision') != REVISION:
        raise ValueError('CSVが再読み込みされました。ページを再読み込みしてください')
    if data.get('criterion') not in ('failure', 'deviation'):
        raise ValueError('起点の定義が不正です')
    records = [(i, r) for i, r in enumerate(ROWS) if r['participant'] == data.get('participant')]
    if not records:
        raise ValueError('参加者の記録がありません')

    def chronological(item):
        row = item[1]
        stamp = datetime.fromisoformat(row['startedAtIso'])
        if stamp.tzinfo is None:
            raise ValueError('開始時刻のタイムゾーンがありません')
        return stamp, row['source'], row['line']

    try:
        return sorted(records, key=chronological), ''
    except (TypeError, ValueError):
        if len({r['source'] for _, r in records}) != 1:
            raise ValueError('開始時刻が不明なため、この参加者の複数CSVを時系列に並べられません')
        return sorted(records, key=lambda item: item[1]['line']), '開始時刻が揃わないため、同一CSVの記録順で表示しています。'


def replay_trigger(row, criterion):
    return not row['success'] if criterion == 'failure' else bool(row['deviationTimes'])


def replay_label(row):
    return dict(trial=row['n'], attempt=row['attempt'], phase=row['phase'], condition=row['condition'],
                success=row['success'], error=row['errorType'], counted=row['countedAsTrial'],
                source=row['source'], line=row['line'])


def replay_catalog(data):
    records, note = replay_records(data)
    anchors = [dict(replay_label(r), id=key, following=min(5, len(records) - i - 1))
               for i, (key, r) in enumerate(records) if replay_trigger(r, data['criterion'])]
    return dict(anchors=anchors, note=note)


def replay_window(data):
    records, _ = replay_records(data)
    if type(data.get('anchor')) is int:
        for i, (key, row) in enumerate(records):
            if key == data['anchor'] and replay_trigger(row, data['criterion']):
                return row, [r for _, r in records[i + 1:i + 6]]
    raise ValueError('選択した参加者・定義に該当する起点がありません')


def replay_trial(row):
    points = unique_times(row['trajectory'])
    mt = row['mtMs']['MT']
    span = max(mt or 0, float(points[-1, 0]) if len(points) else 0)
    geometry = None
    if row['amplitude'] and row['amplitude'] > 0 and row['width'] and row['width'] > 0:
        size, start, direction, normal = task_geometry(row['amplitude'], row['width'])
        geometry = dict(size=size.tolist(), start=start.tolist(), direction=direction.tolist(),
                        normal=normal.tolist(), width=row['width'], amplitude=row['amplitude'],
                        mode=row['experimentMode'])
    return dict(replay_label(row), points=points.tolist(), events=row['deviationTimes'],
                mt=mt, coreMt=row['coreMtMs']['MT'], span=span, geometry=geometry)


def replay_clip(data):
    origin, rows = replay_window(data)
    return dict(origin=replay_trial(origin), trials=[replay_trial(row) for row in rows])


def plot_speed(rows, curves, mean=None):
    origin = rows[0]
    colors = ['#b43542', '#3b719a', '#518978', '#a7793a', '#766994', '#596875']
    styles = ['-', '-', '--', '-.', ':', (0, (5, 2))]
    fonts = ['Hiragino Sans', 'Noto Sans CJK JP', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']
    with matplotlib.rc_context({'font.family': 'sans-serif', 'font.sans-serif': fonts}):
        fig = Figure(figsize=(8, 5), dpi=200, layout='constrained')
        ax = fig.subplots()
        for lo, hi in curves[0]['bands']:
            if hi > lo:
                ax.axvspan(lo, hi, facecolor='#c84c55', alpha=.13)
            else:
                ax.axvline(lo, color='#c84c55', alpha=.5, linewidth=1)
        for i, (row, curve) in enumerate(zip(rows, curves)):
            name = '起点' if i == 0 else f'+{i}'
            label = f"{name}  試行{row['n']}（試み{row['attempt']}）"
            if (row['phase'], row['condition']) != (origin['phase'], origin['condition']):
                label += f" {row['phase']}/{row['condition']}"
            if curve['issue']:
                continue
            color = '#888888' if mean is not None and i else colors[i]
            ax.plot(curve['x'], curve['speed'], color=color, linestyle=styles[i],
                    marker='.', markersize=1.8, linewidth=1.55 if i == 0 else .95,
                    alpha=.95 if i == 0 else .78, zorder=5 if i == 0 else 3, label=label)
        if mean is not None and np.isfinite(mean).any():
            ax.stairs(mean, np.arange(101), baseline=None, color='#1765b2', linewidth=1.8,
                      zorder=6, label='後続試行の平均（1%幅）')
        ax.set(xlim=(0, 100), xlabel='全経路進捗（%）', ylabel='カーソル速度（px/s）')
        ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1))
        ax.set_xticks(range(0, 101, 10))
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_title(f"P{origin['participant']}  {origin['phase']} / {origin['condition']}    "
                     f"逸脱試行 {origin['n']}（試み{origin['attempt']}）", loc='left', fontsize=14)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncol=3, fontsize=8, frameon=False)
        note = '0%＝開始境界、100%＝ゴール境界。薄い赤帯は起点試行の逸脱中に通過した位置。'
        if len({(r['phase'], r['condition'], r['amplitude'], r['width'], r['experimentMode']) for r in rows}) > 1:
            note += '\nフェーズ・条件・通路のいずれかが異なる試みを含みます。各試行の開始・ゴール境界を基準に表示。'
        fig.supxlabel(note, fontsize=8)
        stream = io.BytesIO()
        fig.savefig(stream, format='png', dpi=200)
    return stream.getvalue()


def speed_page(data, with_mean=False):
    phase, page = data.get('phase'), data.get('page', 1)
    if phase not in ('practice', 'post') or type(page) is not int or page < 1:
        raise ValueError('起点のphaseまたはページ番号が不正です')
    records, note = replay_records(dict(data, criterion='deviation'))
    anchors = [i for i, (_, r) in enumerate(records) if r['phase'] == phase and replay_trigger(r, 'deviation')]
    groups = [anchors[i:i + PROFILE_PAGE_SIZE] for i in range(0, len(anchors), PROFILE_PAGE_SIZE)]
    if page > max(1, len(groups)):
        raise ValueError('表示範囲がありません')
    pages = [dict(first=records[g[0]][1]['n'], last=records[g[-1]][1]['n']) for g in groups]
    cards, profiles, images, names = [], {}, {}, {}
    for pos in anchors[(page - 1) * PROFILE_PAGE_SIZE:page * PROFILE_PAGE_SIZE]:
        window = records[pos:pos + 6]
        rows = [r for _, r in window]
        for key, row in window:
            if key not in profiles:
                profiles[key] = speed_profile(row, with_bins=with_mean)
        curves = [profiles[key] for key, _ in window]
        series = [dict(replay_label(r), amplitude=r['amplitude'], width=r['width'], mode=r['experimentMode'],
                       issue=c['issue']) for r, c in zip(rows, curves)]
        origin = rows[0]
        key = f'profile_{window[0][0]}'
        card = dict(key=key, series=series, events=len(origin['deviationTimes']), located=len(curves[0]['bands']),
                    image=None)
        mean = None
        if with_mean:
            mean, counts = following_mean(curves[1:])
            card['counts'] = counts.tolist()
            card['anchor'] = window[0][0]
        if any(c['issue'] is None for c in curves):
            png = plot_speed(rows, curves, mean)
            images[key] = png
            names[key] = (f"speed_full-progress_P{origin['participant']}_{phase}_{origin['condition']}_"
                          f"N{origin['n']}_attempt{origin['attempt']}_line{origin['line']}_next{len(rows)-1}")
            if with_mean:
                names[key] += '_mean_1pct'
            card['image'] = base64.b64encode(png).decode()
        cards.append(card)
    token = None
    if images:
        token = secrets.token_hex(16)
        RESULTS[token] = (dict(profileNames=names), images)
        while len(RESULTS) > 12:
            RESULTS.popitem(last=False)
    return dict(page=page, pageSize=PROFILE_PAGE_SIZE, total=len(anchors), pages=pages,
                cards=cards, token=token, note=note)


def save_replay(data, mime, stream, length):
    origin, rows = replay_window(data)
    formats = {'video/mp4': 'mp4', 'video/quicktime': 'mov'}
    if mime not in formats or length < 12 or length > 256 * 1024 * 1024:
        raise ValueError('動画形式またはサイズが不正です（上限256 MiB）')
    header = stream.read(12)
    brand = b'isom' if mime == 'video/mp4' else b'qt  '
    valid = header[4:8] == b'ftyp' and header[8:12] == brand
    if len(header) != 12 or not valid:
        raise ValueError('動画のヘッダーを確認できません')
    stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    label = (f"replay_P{origin['participant']}_{data['criterion']}_{origin['phase']}_{origin['condition']}"
             f"_N{origin['n']}_attempt{origin['attempt']}_with-origin_next{len(rows)}")
    name = re.sub(r'[^a-zA-Z0-9_.-]', '_', label)[:180]
    folder = ROOT / 'output'
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}_{stamp}.{formats[mime]}"
    with tempfile.NamedTemporaryFile(dir=folder, prefix='.replay-') as temp:
        temp.write(header)
        remaining = length - len(header)
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise ValueError('動画の転送が途中で終了しました')
            temp.write(block)
            remaining -= len(block)
        temp.flush()
        os.link(temp.name, path)
    return dict(path=str(path))


def plot_trajectory(data):
    rows = trajectory_rows(data)
    block = data.get('block')
    ids = data.get('ids')
    if type(block) is not int or block < 1 or (block - 1) % 10:
        raise ValueError('10試行ブロックが不正です')
    if not isinstance(ids, list) or any(type(i) is not int for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('試行の選択が不正です')
    if data.get('scope') not in ('full', 'core'):
        raise ValueError('軌跡の区間が不正です')
    available = {i: r for i, r in rows if block <= r['n'] < block + 10}
    if not ids or any(i not in available for i in ids):
        raise ValueError('ブロック内の試行を選択してください')
    selected = [available[i] for i in ids]
    shapes = {(r['amplitude'], r['width'], r['experimentMode']) for r in selected}
    if len(shapes) != 1:
        raise ValueError('通路形状または実験モードが異なる記録は重ねられません')
    amplitude, width, mode = next(iter(shapes))
    size, origin, direction, normal = task_geometry(amplitude, width)
    fig = Figure(figsize=(16, 10), dpi=100)
    ax = fig.add_axes([.09, .19, .88, .79])
    style_axes(ax)
    ax.set_facecolor('#d8dce3')
    half = max(width, 8) / 2
    corners = np.array([[0, 0], [size[0], 0], [0, size[1]], size])
    along = (corners - origin) @ direction
    segments = [(along.min() - width, -100, '#e8f7ee', '#16794c'),
                (-100, amplitude + 100, '#eaf1ff', '#2f68c7'),
                (amplitude + 100, along.max() + width, '#fff2e3', '#c87300')]
    if mode == 'pilot':
        segments[1:2] = [(-100, 0, '#fff3ad', '#d6a500'), (0, amplitude, '#eaf1ff', '#2f68c7'),
                         (amplitude, amplitude + 100, '#fff3ad', '#d6a500')]
    for start, end, fill, edge in segments:
        a, b = origin + direction * start, origin + direction * end
        ax.add_patch(Polygon([a + normal * half, b + normal * half, b - normal * half, a - normal * half],
                             facecolor=fill, edgecolor=edge, linewidth=1))
    for value, label in [(0, 'core start'), (amplitude, 'core end')]:
        point = origin + direction * value
        ends = np.array([point - normal * half, point + normal * half])
        ax.plot(ends[:, 0], ends[:, 1], '--', color='#64748b', linewidth=.8)
        ax.text(*(point - normal * (half + 18)), label, fontsize=13, ha='center')
    missing, drawn_trials = [], set()
    palette = matplotlib.colormaps['tab10']
    for r in selected:
        points = r['trajectory' if data['scope'] == 'full' else 'coreTrajectory']
        label = f"N={r['n']} / attempt={r['attempt']}"
        if points is None or len(points) == 0:
            missing.append(label)
            continue
        ax.plot(points[:, 1], points[:, 2], color=palette((r['n'] - 1) % 10), alpha=.8,
                linewidth=1.3, marker='.' if len(points) == 1 else None,
                label=None if r['n'] in drawn_trials else f"N={r['n']}")
        drawn_trials.add(r['n'])
    ax.set(xlim=(0, size[0]), ylim=(size[1], 0), xlabel='Canvas X (px)', ylabel='Canvas Y (px)')
    ax.set_aspect('equal')
    if drawn_trials:
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=5, fontsize=13, frameon=False)
    else:
        ax.text(.5, .5, 'No drawable trajectories', transform=ax.transAxes, ha='center')
    stream = io.BytesIO()
    fig.savefig(stream, format='png', dpi=100)
    return stream.getvalue(), missing


def metadata():
    participants = sorted({r['participant'] for r in ROWS})
    conditions = sorted({r['condition'] for r in ROWS})
    by_condition = {condition: sorted({r['participant'] for r in ROWS
                                       if r['phase'] == 'practice' and r['condition'] == condition})
                    for condition in conditions}
    assigned = {participant for members in by_condition.values() for participant in members}
    unassigned = sorted(set(participants) - assigned)
    return dict(revision=REVISION, participants=participants, conditions=conditions, participantsByCondition=by_condition,
                unassignedParticipants=unassigned, rows=len(ROWS),
                files=len({r['source'] for r in ROWS}))


def validate(data):
    start, end = trial_range(data)
    data = dict(data, trialStart=start, trialEnd=end,
                excludeDeviation=data.get('excludeDeviation', False),
                deviationMode=data.get('deviationMode', 'scoped'),
                excludeBoundaryTrials=data.get('excludeBoundaryTrials', False),
                mtOutlier=data.get('mtOutlier', 'none'), curveModel=data.get('curveModel', 'shifted'),
                aBound=data.get('aBound', 'nonnegative'))
    if data['curveModel'] not in ('shifted', 'power'):
        raise ValueError('回帰式が不正です')
    if data['aBound'] not in ('nonnegative', 'free', 'fixed_core'):
        raise ValueError('Aの制約が不正です')
    meta = metadata()
    if data.get('scope') not in ('coreMtMs', 'mtMs') or data.get('phase') not in ('practice', 'post'):
        raise ValueError('対象区間またはphaseが不正です')
    if data.get('mode') not in ('individual', 'mean') or data.get('bin') not in (10, 50, 100):
        raise ValueError('表示方法または区間幅が不正です')
    if not all(isinstance(data.get(key), bool) for key in ('exclude', 'excludeDeviation', 'excludeBoundaryTrials')):
        raise ValueError('除外設定が不正です')
    if data.get('mtOutlier') not in MT_OUTLIERS:
        raise ValueError('MT外れ値除外の設定が不正です')
    if data['deviationMode'] not in DEVIATION_MODES:
        raise ValueError('逸脱試行の除外方式が不正です')
    for key in ('participants', 'conditions'):
        if not isinstance(data.get(key), list) or any(v not in meta[key] for v in data[key]):
            raise ValueError('選択が不正です')
        data[key] = sorted(set(data[key]))
    return {k: data[k] for k in ('scope', 'phase', 'mode', 'bin', 'exclude', 'excludeDeviation', 'excludeBoundaryTrials', 'mtOutlier', 'curveModel', 'aBound',
                                  'participants', 'conditions', 'trialStart', 'trialEnd', 'deviationMode')}


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, body, mime='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def trusted(self):
        host = self.headers.get('Host', '')
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        return host in allowed and (origin is None or origin in {'http://' + h for h in allowed})

    def do_GET(self):
        if not self.trusted():
            return self.respond(403, dict(error='ローカル接続のみ許可しています'))
        if self.path == '/':
            self.respond(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/error-report.js':
            self.respond(200, (ROOT / 'error-report.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif self.path in ('/regression', '/break-regression', '/inverse-break-regression'):
            self.respond(200, (ROOT / 'regression.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/trajectory':
            self.respond(200, (ROOT / 'trajectory.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/replay':
            self.respond(200, (ROOT / 'replay.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path in ('/speed-profiles', '/deviation-speed'):
            self.respond(200, (ROOT / 'speed-profiles.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path in ('/replay.js', '/replay-video.js', '/break-regression.js'):
            self.respond(200, (ROOT / self.path[1:]).read_bytes(), 'text/javascript; charset=utf-8')
        elif self.path == '/api/meta':
            self.respond(200, metadata())
        else:
            self.respond(404, dict(error='Not found'))

    def do_POST(self):
        global ROWS, REVISION
        if not self.trusted():
            return self.respond(403, dict(error='ローカル接続のみ許可しています'))
        try:
            length = int(self.headers.get('Content-Length', '0'))
            url = urlsplit(self.path)
            if url.path == '/api/replay/save':
                query = parse_qs(url.query)
                selection = {k: query[k][0] for k in ('revision', 'participant', 'criterion')}
                selection['anchor'] = int(query['anchor'][0])
                mime = self.headers.get_content_type()
                return self.respond(200, save_replay(selection, mime, self.rfile, length))
            if length <= 0 or length > 65536:
                raise ValueError('リクエストのサイズが不正です')
            data = json.loads(self.rfile.read(length))
            if self.path == '/api/reload':
                loaded = load_rows(ROOT / 'inputCSV')
                ROWS = loaded
                REVISION = secrets.token_hex(16)
                set_colors()
                RESULTS.clear()
                return self.respond(200, metadata())
            if self.path == '/api/trajectory/catalog':
                return self.respond(200, trajectory_catalog(data))
            if self.path == '/api/replay/catalog':
                return self.respond(200, replay_catalog(data))
            if self.path == '/api/replay':
                return self.respond(200, replay_clip(data))
            if self.path in ('/api/speed-profiles', '/api/deviation-speed'):
                return self.respond(200, speed_page(data, with_mean=self.path == '/api/deviation-speed'))
            if self.path == '/api/trajectory':
                png, missing = plot_trajectory(data)
                token = secrets.token_hex(16)
                RESULTS[token] = (dict(data, trajectory=True), {'trajectory': png})
                while len(RESULTS) > 12:
                    RESULTS.popitem(last=False)
                return self.respond(200, dict(token=token, image=base64.b64encode(png).decode(), missing=missing))
            if self.path == '/api/analyze':
                options = validate(data)
                result = analyze(ROWS, options, include_fits=False)
                keys = [f'{kind}_{metric}' for kind in ('mean', 'trend') for metric in ('MT', 'ER', 'TPe')]
                keys.extend(('trend_IP', 'trend_MTVariance', 'trend_We'))
                charts = {k: plot_result(result, k) for k in keys}
                result.pop('fits')
                result.pop('inverseFits')
                token = secrets.token_hex(16)
                RESULTS[token] = (options, charts)
                while len(RESULTS) > 4:
                    RESULTS.popitem(last=False)
                result['token'] = token
                result['charts'] = {k: base64.b64encode(v).decode() for k, v in charts.items()}
                return self.respond(200, result)
            if self.path in ('/api/regression', '/api/break-regression', '/api/inverse-break-regression'):
                options = validate(data)
                options['regressionMetric'] = data.get('regressionMetric', 'MT')
                if self.path != '/api/regression':
                    options['regressionMetric'] = '1/TPe' if self.path == '/api/inverse-break-regression' else 'MT'
                    result = analyze_breaks(ROWS, options)
                    charts = {}
                    for key, fits in result['regressionFits'].items():
                        if any(fit['ok'] for fit in fits):
                            charts['break_' + key] = plot_regression(result, key)
                        for fit in fits:
                            for field in ('observedX', 'observedY', 'x', 'y'):
                                fit.pop(field, None)
                else:
                    result = analyze_regressions(ROWS, options)
                    charts = ({f'regression_{key}': plot_regression(result, key) for key in result['regressionFits']}
                              if options['phase'] == 'practice' else {})
                token = secrets.token_hex(16)
                RESULTS[token] = (options, charts)
                while len(RESULTS) > 4:
                    RESULTS.popitem(last=False)
                result['token'] = token
                result['charts'] = {k: base64.b64encode(v).decode() for k, v in charts.items()}
                return self.respond(200, result)
            if self.path == '/api/save':
                if data.get('token') not in RESULTS:
                    raise ValueError('表示の保存期限が切れました。再分析してください')
                options, charts = RESULTS[data['token']]
                key = data.get('key')
                if key not in charts:
                    raise ValueError('図が見つかりません')
                stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
                if 'profileNames' in options or options.get('trajectory'):
                    if 'profileNames' in options:
                        name = f"{options['profileNames'][key][:180]}_{stamp}.png"
                    else:
                        name = f"trajectory_P{options['participant']}_{options['condition']}_{options['phase']}_{options['scope']}_trials{options['block']}-{options['block'] + 9}_all-records_{stamp}.png"
                    name = re.sub(r'[^a-zA-Z0-9_.-]', '_', name)
                    folder = ROOT / 'output'
                    folder.mkdir(exist_ok=True)
                    path = folder / name
                    with path.open('xb') as stream:
                        stream.write(charts[key])
                    return self.respond(200, dict(path=str(path)))
                boundary = 'boundary-excluded' if options['excludeBoundaryTrials'] else 'boundary-kept'
                deviation = 'dev-excl' if options.get('excludeDeviation') else 'dev-incl'
                if options.get('excludeDeviation') and options['deviationMode'] != 'scoped':
                    deviation = 'dev-' + options['deviationMode']
                if key == 'trend_IP':
                    key_name = 'trend_IP_coreMtMs_nominalID_ms'
                elif key.startswith('break_') and options.get('regressionMetric') == '1/TPe':
                    key_name = 'inverse_TPe_' + key
                else:
                    key_name = key
                name = f"{key_name}_{deviation}_{options['curveModel']}_A-{options['aBound']}_trials{options['trialStart']}-{options['trialEnd'] if options['trialEnd'] is not None else 'all'}_{options['phase']}_{options['scope']}_{'-'.join(options['conditions'])}_{options['mode']}_bin{options['bin']}_{'counted-core-exit' if options['exclude'] else 'all'}_{boundary}_{options['mtOutlier']}_P{'-'.join(options['participants'])}_{stamp}.png"
                name = re.sub(r'[^a-zA-Z0-9_.-]', '_', name)
                if len(name.encode()) > 240:
                    name = name[:170] + '_' + stamp + '.png'
                folder = ROOT / 'output'
                folder.mkdir(exist_ok=True)
                path = folder / name
                with path.open('xb') as stream:
                    stream.write(charts[key])
                return self.respond(200, dict(path=str(path)))
            self.respond(404, dict(error='Not found'))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.respond(400, dict(error=str(exc)))
        except Exception as exc:
            self.log_error('Analysis failed: %s', exc)
            self.respond(500, dict(error='分析中にエラーが発生しました。ターミナルのログを確認してください'))


def set_colors():
    global COLORS
    palette = matplotlib.colormaps['tab20']
    COLORS = {p: palette(i % 20) for i, p in enumerate(metadata()['participants'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    print('使用コア数: 1（数値計算の内部並列化も1に制限）', flush=True)
    ROWS = load_rows(ROOT / 'inputCSV')
    set_colors()
    server = HTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{args.port}'
    print(f"{len(ROWS)}行を読み込みました。{url}  終了: Ctrl+C", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
