import os, sys, json, time, warnings
from pathlib import Path
from collections import defaultdict
from datetime import datetime
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from scipy.optimize import least_squares
folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from analysis import analyze, load_rows

CONDS = ['C1', 'C2', 'C3']
GEOMETRY = {'C1': (675, 70), 'C2': (1350, 70), 'C3': (675, 35)}
PARTICIPANTS = [f'{i:03}' for i in range(1, 31)]
N = np.arange(1, 401)
K = (N - 1) % 100
BOOT = int(os.environ.get('BOOT', '2000'))
SEED = 20261218
STARTS = [(.01, .2, .35), (.003, .03, .1), (.04, .8, .45), (.015, 4., .2), (.06, .005, .3), (.008, .12, .05)]
PRE = np.isin(N, [n for s in (100, 200, 300) for n in range(s - 4, s + 1)])
POST = np.isin(N, [n for s in (101, 201, 301) for n in range(s, s + 5)])
HOLDOUTS = [(N >= s) & (N < s + 100) for s in (101, 201, 301)]


# Replicates analyze(): basic exclusion, excessive/mid-path exclusion, optional deviation exclusion
def select(rows, exclude_deviation):
    er_rows, perf_rows = defaultdict(list), defaultdict(list)
    for r in rows:
        if r['phase'] != 'practice' or r['condition'] not in CONDS or not 1 <= r['n'] <= 400 or r['participant'] not in PARTICIPANTS:
            continue
        if not r['countedAsTrial'] or (r['coreExitMs'] is None and r['errorType'] != 'near_goal_pointerup'):
            continue
        if r['errorType'] in ('excessive_deviation', 'pointerup_mid_path'):
            continue
        key = (r['condition'], r['participant'])
        er_rows[key].append(r)
        if not (exclude_deviation and r['coreMtMs']['ER'] == 1):
            perf_rows[key].append(r)
    return er_rows, perf_rows


def curves(perf_rows):
    out = {}
    for cond in CONDS:
        people = sorted(p for c, p in perf_rows if c == cond)
        mat = np.full((len(people), 400), np.nan)
        for i, p in enumerate(people):
            local = defaultdict(list)
            for r in perf_rows[(cond, p)]:
                v = r['coreMtMs']['MT']
                if v is not None and np.isfinite(v) and v > 0:
                    local[r['n']].append(v / 1000)
            for n, vals in local.items():
                mat[i, n - 1] = np.mean(vals)
        out[cond] = (people, mat)
    return out


def group_mean(mat):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(mat, axis=0)


# Single-condition M5 (mul) or M3 (add) with analytic Jacobian; x = [a, b, log c, d, log f]
def fit_single(y, kind='mul', train=None):
    ok = np.isfinite(y) & (np.ones(400, bool) if train is None else train)
    t, w, target = N[ok], K[ok], y[ok]
    def parts(x, t, w):
        a, b, c, d, f = x[0], x[1], np.exp(x[2]), x[3], np.exp(x[4])
        L = np.exp(-c * t)
        Bv = a + b * L
        R = (t > 100) * np.exp(-f * w)
        return a, b, c, d, f, L, Bv, R
    def model(x, t, w):
        a, b, c, d, f, L, Bv, R = parts(x, t, w)
        return Bv * (1 + d * R) if kind == 'mul' else Bv + d * R
    def jac(x):
        a, b, c, d, f, L, Bv, R = parts(x, t, w)
        if kind == 'mul':
            Q = 1 + d * R
            return np.column_stack([Q, L * Q, -b * c * t * L * Q, Bv * R, -Bv * d * R * f * w])
        return np.column_stack([np.ones_like(L), L, -b * c * t * L, R, -d * R * f * w])
    a0 = np.nanmean(target[-40:])
    b0 = max(np.nanmean(target[:20]) - a0, 1e-3)
    low = [0, 0, np.log(1e-6), 0, np.log(1e-6)]
    high = [np.inf, np.inf, np.log(5.), np.inf, np.log(5.)]
    best = None
    for c0, f0, d0 in STARTS:
        x0 = np.array([a0, b0, np.log(c0), d0 if kind == 'mul' else d0 * a0, np.log(f0)])
        opt = least_squares(lambda x: model(x, t, w) - target, x0, jac=jac, bounds=(low, high),
                            max_nfev=1500, ftol=1e-11, xtol=1e-11, x_scale='jac')
        if opt.success and (best is None or opt.cost < best.cost):
            best = opt
    if best is None:
        return None
    x = best.x
    return dict(a=x[0], b=x[1], c=np.exp(x[2]), d=x[3], f=np.exp(x[4]), pred=model(x, N, K), sse=2 * best.cost, points=int(ok.sum()))


def break_increase_ms(p):
    base = p['a'] + p['b'] * np.exp(-p['c'] * np.array([101, 201, 301]))
    return 1000 * base * p['d']


# Joint 3-condition fit; d = D @ theta, condition rows of D that are all zero have no break term
def fit_joint(Y, D, kind='mul', train=None):
    m, q = D.shape[0], D.shape[1]
    active = np.abs(D).sum(1) > 0
    na = int(active.sum())
    ok = np.isfinite(Y) & (np.ones(400, bool) if train is None else train)[None, :]
    def unpack(x):
        a, b, c = x[:m], x[m:2 * m], np.exp(x[2 * m:3 * m])
        f = np.zeros(m)
        f[active] = np.exp(x[3 * m:3 * m + na])
        d = D @ x[3 * m + na:]
        return a, b, c, d, f
    def model(x):
        a, b, c, d, f = [v[:, None] for v in unpack(x)]
        Bv = a + b * np.exp(-c * N[None, :])
        R = (N[None, :] > 100) * np.exp(-f * K[None, :])
        return Bv * (1 + d * R) if kind == 'mul' else Bv + d * R
    target = np.where(ok, Y, 0)
    def residual(x):
        return (model(x) - target)[ok]
    a0 = np.array([np.nanmean(Y[i, -40:]) for i in range(m)])
    b0 = np.maximum(np.array([np.nanmean(Y[i, :20]) for i in range(m)]) - a0, 1e-3)
    low = np.r_[np.zeros(2 * m), [np.log(1e-6)] * (m + na), np.zeros(q)]
    high = np.r_[[np.inf] * (2 * m), [np.log(5.)] * (m + na), [np.inf] * q]
    best = None
    for c0, f0, d0 in STARTS:
        x0 = np.r_[a0, b0, [np.log(c0)] * m, [np.log(f0)] * na, [d0 if kind == 'mul' else d0 * a0.mean()] * q]
        opt = least_squares(residual, x0, bounds=(low, high), max_nfev=1500 * len(x0), ftol=1e-11, xtol=1e-11, x_scale='jac')
        if opt.success and (best is None or opt.cost < best.cost):
            best = opt
    a, b, c, d, f = unpack(best.x)
    f[~active] = np.nan
    return dict(a=a, b=b, c=c, d=d, f=f, pred=model(best.x), p=len(best.x))


def evaluate_joint(Y, D, kind):
    full = fit_joint(Y, D, kind)
    ok = np.isfinite(Y)
    err = (full['pred'] - Y)[ok] * 1000
    cv = []
    for hold in HOLDOUTS:
        part = fit_joint(Y, D, kind, train=~hold)
        mask = ok & hold[None, :]
        cv.append((part['pred'] - Y)[mask] * 1000)
    cv = np.concatenate(cv)
    n, p = err.size, full['p']
    Kp = p + 1
    aicc = n * np.log(np.mean(err ** 2)) + 2 * Kp * n / (n - Kp - 1)
    return dict(p=p, rmse=float(np.sqrt(np.mean(err ** 2))), cv=float(np.sqrt(np.mean(cv ** 2))), aicc=float(aicc),
                d=full['d'].tolist(), f=full['f'].tolist())


def window_stats(er_rows, perf_rows, mats):
    out = {}
    for cond in CONDS:
        people, mat = mats[cond]
        rec = []
        for i, p in enumerate(people):
            def er(mask_n):
                vals = [r['coreMtMs']['ER'] for r in er_rows[(cond, p)] if mask_n[r['n'] - 1]]
                known = [v for v in vals if v is not None]
                return (100 * np.mean(known) if known else np.nan), len(vals) - len(known)
            def we(mask_n):
                vals = [r['coreMtMs']['We'] for r in perf_rows[(cond, p)] if mask_n[r['n'] - 1] and r['coreMtMs']['We'] is not None]
                return np.mean(vals) if vals else np.nan
            er_pre, miss_pre = er(PRE)
            er_post, miss_post = er(POST)
            mt_pre, mt_post = np.nanmean(mat[i, PRE]) * 1000, np.nanmean(mat[i, POST]) * 1000
            rec.append(dict(participant=p, mt_pre=mt_pre, mt_post=mt_post, mt_diff=mt_post - mt_pre, mt_ratio=100 * (mt_post / mt_pre - 1),
                            er_pre=er_pre, er_post=er_post, er_diff=er_post - er_pre, er_unknown=miss_pre + miss_post,
                            we_pre=we(PRE), we_post=we(POST), we_diff=we(POST) - we(PRE)))
        out[cond] = rec
    return out


def ci(values, lo=2.5, hi=97.5):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v.size else [np.nan, np.nan]


def bootstrap(mats, windows, rng):
    draws = {c: [] for c in CONDS}
    draws['failed'] = {c: 0 for c in CONDS}
    for cond in CONDS:
        people, mat = mats[cond]
        rec = windows[cond]
        for _ in range(BOOT):
            idx = rng.integers(0, len(people), len(people))
            p = fit_single(group_mean(mat[idx]))
            if p is None:
                draws['failed'][cond] += 1
                continue
            sub = [rec[i] for i in idx]
            draws[cond].append(dict(d=p['d'], f=p['f'], inc=float(np.mean(break_increase_ms(p))),
                                    **{k: float(np.nanmean([s[k] for s in sub])) for k in ('mt_diff', 'mt_ratio', 'er_diff', 'we_diff')}))
    return draws


def run(rows, exclude_deviation, rng, with_boot=True):
    er_rows, perf_rows = select(rows, exclude_deviation)
    mats = curves(perf_rows)
    opts = dict(scope='coreMtMs', phase='practice', mode='mean', bin=10, exclude=True, excludeDeviation=exclude_deviation,
                excludeBoundaryTrials=False, mtOutlier='none', deviationMode='all', participants=PARTICIPANTS,
                conditions=CONDS, trialStart=1, trialEnd=400)
    obs = []
    result = analyze(rows, opts, include_fits=False, observations=obs, observation_metric='MT')
    for o, cond in zip(obs, CONDS):
        assert o['condition'] == cond and o['observedX'] == N.tolist()
        assert np.allclose(np.array(o['observedY']) / 1000, group_mean(mats[cond][1]))
        assert len(mats[cond][0]) == 10
    assert result['included'] == sum(map(len, perf_rows.values())) and result['erIncluded'] == sum(map(len, er_rows.values()))
    point = {c: fit_single(group_mean(mats[c][1])) for c in CONDS}
    windows = window_stats(er_rows, perf_rows, mats)
    draws = bootstrap(mats, windows, rng) if with_boot else None
    return dict(mats=mats, point=point, windows=windows, draws=draws, included=result['included'], er_included=result['erIncluded'])


def summarize(res):
    s = {}
    for cond in CONDS:
        p, dr, rec = res['point'][cond], res['draws'][cond], res['windows'][cond]
        dvals = [x['d'] for x in dr]
        s[cond] = dict(failed=res['draws']['failed'][cond], d=p['d'], d_ci=ci(dvals), d_upper95=float(np.percentile(dvals, 95)),
                       d_zero_share=float(np.mean(np.array(dvals) < 1e-4)), f=p['f'], f_ci=ci([x['f'] for x in dr]),
                       a=p['a'] * 1000, b=p['b'] * 1000, c=p['c'],
                       inc=break_increase_ms(p).tolist(), inc_mean=float(np.mean(break_increase_ms(p))), inc_ci=ci([x['inc'] for x in dr]))
        for k in ('mt_diff', 'mt_ratio', 'er_diff', 'we_diff'):
            vals = [r[k] for r in rec]
            s[cond][k] = float(np.nanmean(vals))
            s[cond][k + '_ci'] = ci([x[k] for x in dr])
            s[cond][k + '_pos'] = int(np.sum(np.array(vals) > 0))
            s[cond][k + '_n'] = int(np.sum(np.isfinite(vals)))
        for k in ('mt_pre', 'mt_post', 'er_pre', 'er_post', 'we_pre', 'we_post'):
            s[cond][k] = float(np.nanmean([r[k] for r in rec]))
        s[cond]['er_unknown'] = int(sum(r['er_unknown'] for r in rec))
    diffs = {}
    for a, b in (('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3')):
        da = np.array([x['d'] for x in res['draws'][a]])
        db = np.array([x['d'] for x in res['draws'][b]])
        m = min(len(da), len(db))
        da, db = da[:m], db[:m]
        diffs[f'{a}-{b}'] = dict(est=s[a]['d'] - s[b]['d'], ci=ci(da - db))
    return s, diffs


def individual_fits(mats):
    out = []
    for cond in CONDS:
        people, mat = mats[cond]
        for i, p in enumerate(people):
            r = fit_single(mat[i])
            if r is None:
                out.append(dict(condition=cond, participant=p, a=np.nan, b=np.nan, c=np.nan, d=np.nan, f=np.nan, rmse=np.nan, points=int(np.isfinite(mat[i]).sum()), note='収束せず'))
                continue
            resid = (r['pred'] - mat[i])[np.isfinite(mat[i])] * 1000
            out.append(dict(condition=cond, participant=p, a=r['a'] * 1000, b=r['b'] * 1000, c=r['c'], d=r['d'], f=r['f'],
                            rmse=float(np.sqrt(np.mean(resid ** 2))), points=r['points'],
                            note='d≈0（fは識別不能）' if r['d'] < 1e-4 else 'f上限' if np.isclose(r['f'], 5) else 'f下限' if r['f'] < 1e-5 else ''))
    return out


VARIANTS = [
    ('M5', '条件別（C1・C2・C3を個別）', [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ('M5', 'C1=C2（幅が同じ）、C3は個別', [[1, 0], [1, 0], [0, 1]]),
    ('M5', 'C1=C2、C3=0（幅が狭いと休憩項なし）', [[1], [1], [0]]),
    ('M5', 'C1=C3（距離が同じ）、C2は個別', [[1, 0], [0, 1], [1, 0]]),
    ('M5', 'C2=C3（IDが同じ）、C1は個別', [[1, 0], [0, 1], [0, 1]]),
    ('M5', '全条件で共通', [[1], [1], [1]]),
    ('M1', '休憩項なし（d=0）', [[], [], []]),
    ('M3', '条件別（加算・ms）', [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ('M3', 'C3=0（加算・ms）', [[1, 0], [0, 1], [0, 0]]),
]


def compare(mats):
    Y = np.array([group_mean(mats[c][1]) for c in CONDS])
    out = []
    for family, label, D in VARIANTS:
        D = np.array(D, float).reshape(3, -1)
        r = evaluate_joint(Y, D, 'add' if family == 'M3' else 'mul')
        r.update(family=family, label=label)
        out.append(r)
    best = min(r['aicc'] for r in out)
    for r in out:
        r['daicc'] = r['aicc'] - best
    return out


def table(headers, rows):
    return '<div><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def fmt_ci(v, digits=1, scale=1):
    return f'[{v[0] * scale:.{digits}f}, {v[1] * scale:.{digits}f}]'


def report(main, robust, diffs, rdiffs, indiv, comparison, meta):
    s, r = main, robust
    sec = []
    sec.append('<section><h2>1・2　休憩直後の増加率 d の不確かさ</h2><p>条件ごとに参加者10名を復元抽出し、参加者等重みの平均曲線へ M5 を当てはめ直した（' + str(BOOT) + '回、パーセンタイル区間）。どの初期値でも収束しなかった抽出は除いて数え、件数を表に示す。条件間の差は各条件の独立な抽出を組にして算出。C3 は下限 0 に張り付くため、片側95%の上限を併記する。</p>' + table(
        ['条件', 'A', 'W', 'd (%)', '95% CI (%)', '片側95%上限 (%)', 'd≈0となった抽出の割合', 'f', 'f の95% CI', '収束しなかった抽出'],
        [[c, *GEOMETRY[c], f"{s[c]['d'] * 100:.1f}", fmt_ci(s[c]['d_ci'], 1, 100), f"{s[c]['d_upper95'] * 100:.1f}",
          f"{s[c]['d_zero_share'] * 100:.1f}%", f"{s[c]['f']:.3f}" if s[c]['d'] > 1e-4 else '識別不能', fmt_ci(s[c]['f_ci'], 3), s[c]['failed']] for c in CONDS])
        + table(['差', '点推定 (%pt)', '95% CI (%pt)', '比較の意味'],
                [[k, f"{v['est'] * 100:.1f}", fmt_ci(v['ci'], 1, 100), m] for (k, v), m in zip(diffs.items(), ['距離のみ異なる', '幅のみ異なる', 'IDが同じ（距離と幅が異なる）'])]) + '</section>')
    sec.append('<section><h2>3　休憩直後の絶対増加量（モデル）</h2><p>各休憩直後（101・201・301試行目）の学習曲線上の値 a+b·exp(−cn) に d を掛けた増加量（ms）。</p>' + table(
        ['条件', '101試行目', '201試行目', '301試行目', '3回の平均', '平均の95% CI'],
        [[c, *[f'{v:.0f}' for v in s[c]['inc']], f"{s[c]['inc_mean']:.0f}", fmt_ci(s[c]['inc_ci'], 0)] for c in CONDS]) + '</section>')
    sec.append('<section><h2>3・4　休憩前後の実測（モデルなし）</h2><p>休憩直前（各ブロック末尾5試行：96〜100、196〜200、296〜300）と休憩直後（各ブロック先頭5試行：101〜105、201〜205、301〜305）を参加者ごとに比べ、条件内で等重み平均した。MT・We は逸脱除外後の行、ER は逸脱を含む行（基本除外のみ）。「増加した人数」は直後−直前が正の参加者数。</p>' + table(
        ['条件', 'MT 直前→直後 (ms)', '差 (ms)', '差の95% CI', '増加率 (%)', '増加率の95% CI', '増加した人数'],
        [[c, f"{s[c]['mt_pre']:.0f} → {s[c]['mt_post']:.0f}", f"{s[c]['mt_diff']:+.0f}", fmt_ci(s[c]['mt_diff_ci'], 0), f"{s[c]['mt_ratio']:+.1f}", fmt_ci(s[c]['mt_ratio_ci'], 1), f"{s[c]['mt_diff_pos']}/{s[c]['mt_diff_n']}"] for c in CONDS])
        + table(['条件', 'ER 直前→直後 (%)', '差 (%pt)', '差の95% CI', '増加した人数', 'ER判定不能の行'],
                [[c, f"{s[c]['er_pre']:.1f} → {s[c]['er_post']:.1f}", f"{s[c]['er_diff']:+.1f}", fmt_ci(s[c]['er_diff_ci'], 1), f"{s[c]['er_diff_pos']}/{s[c]['er_diff_n']}", s[c]['er_unknown']] for c in CONDS])
        + table(['条件', 'We 直前→直後 (px)', '差 (px)', '差の95% CI', '増加した人数'],
                [[c, f"{s[c]['we_pre']:.1f} → {s[c]['we_post']:.1f}", f"{s[c]['we_diff']:+.1f}", fmt_ci(s[c]['we_diff_ci'], 1), f"{s[c]['we_diff_pos']}/{s[c]['we_diff_n']}"] for c in CONDS]) + '</section>')
    sec.append('<section><h2>5　逸脱試行を除外しない場合</h2><p>基本除外のみ（選択区間の逸脱除外なし）で同じ推定と抽出を行った。採用件数 ' + f"{meta['robust_included']}" + '件（主解析 ' + f"{meta['main_included']}" + '件）。</p>' + table(
        ['条件', 'd (%)', '95% CI (%)', '片側95%上限 (%)', '主解析の d (%)', '実測MT増加率 (%)', 'その95% CI', '収束しなかった抽出'],
        [[c, f"{r[c]['d'] * 100:.1f}", fmt_ci(r[c]['d_ci'], 1, 100), f"{r[c]['d_upper95'] * 100:.1f}", f"{s[c]['d'] * 100:.1f}", f"{r[c]['mt_ratio']:+.1f}", fmt_ci(r[c]['mt_ratio_ci'], 1), r[c]['failed']] for c in CONDS])
        + table(['差', '点推定 (%pt)', '95% CI (%pt)'], [[k, f"{v['est'] * 100:.1f}", fmt_ci(v['ci'], 1, 100)] for k, v in rdiffs.items()]) + '</section>')
    sec.append('<section><h2>6　d の制約によるモデル比較</h2><p>3条件の平均曲線（計1,200点）に同時推定。a・b・c・f は条件別。M3 は加算型 a+b·exp(−cn)+d·exp(−fk)（d は ms）、M1 は休憩項なし。CV は休憩後の各100試行を3条件同時に保留して再推定した900点の RMSE。AICc=N ln(SSE/N)+2KN/(N−K−1)、K=p+1。</p>' + table(
        ['モデル', 'd の制約', 'p', 'RMSE (ms)', 'CV RMSE (ms)', 'AICc', 'ΔAICc', 'd（C1, C2, C3）'],
        [[x['family'], x['label'], x['p'], f"{x['rmse']:.2f}", f"{x['cv']:.2f}", f"{x['aicc']:.1f}", f"{x['daicc']:.1f}",
          ', '.join((f'{v * 100:.1f}%' if x['family'] == 'M5' else f'{v * 1000:.0f} ms') for v in x['d']) if x['family'] != 'M1' else '—']
         for x in sorted(comparison, key=lambda x: x['aicc'])]) + '</section>')
    rows = []
    for c in CONDS:
        ds = np.array([x['d'] for x in indiv if x['condition'] == c and np.isfinite(x['d'])])
        rows.append([c, f'{np.median(ds) * 100:.1f}', f'{np.percentile(ds, 25) * 100:.1f} – {np.percentile(ds, 75) * 100:.1f}',
                     f'{int(np.sum(ds > 1e-4))}/{ds.size}', f'{int(np.sum(ds > 0.1))}/{ds.size}', f"{s[c]['mt_diff_pos']}/10"])
    sec.append('<section><h2>7　参加者ごとの確認</h2><p>参加者ごとの試行別 MT（再試行は平均）へ M5 を個別に当てはめた。個人の曲線はばらつきが大きく、f が識別できない場合がある。右端は3・4節の実測で休憩直後に MT が増えた人数。</p>' + table(
        ['条件', 'd の中央値 (%)', '四分位範囲 (%)', 'd>0 の人数', 'd>10% の人数', '実測で増加した人数'], rows)
        + table(['条件', '参加者', 'a (ms)', 'b (ms)', 'c', 'd (%)', 'f', 'RMSE (ms)', '点数', '注意'],
                [[x['condition'], x['participant'], f"{x['a']:.0f}", f"{x['b']:.0f}", f"{x['c']:.4f}", f"{x['d'] * 100:.1f}", f"{x['f']:.3f}", f"{x['rmse']:.0f}", x['points'], x['note']] for x in indiv]) + '</section>')
    html = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M5の休憩直後の増加率 d の補足分析</title>
<style>body{max-width:1200px;margin:3vw auto;padding:0 3vw;font:15px/1.75 system-ui;color:#19384a;background:#f3f6f7}section{background:white;border-radius:12px;padding:18px;margin:12px 0}div{overflow:auto;margin:8px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid #dae5e9}th{background:#173e49;color:white}td:first-child,th:first-child{text-align:left}h2{margin:0 0 8px}p{max-width:90ch}small{color:#026b5c}</style>
<small>STEERING TASK　/　PRACTICE　/　CORE MT　/　M5 = (a + b·exp(−cn))(1 + d·exp(−fk))</small><h1>休憩直後の増加率 d の補足分析</h1>
<section><p>各条件10名、practice の core MT、1〜400試行。基本除外と選択区間の逸脱除外（すべてのエラー種別）を適用し、MT外れ値・境界周辺の除外はなし（5節を除く）。再試行は参加者内で試行番号ごとに平均し、条件内で参加者を等重み平均した。最初の100試行は休憩項なし、k は101・201・301試行目で0に戻る。</p>
<p>結果を見た後に追加した探索的分析であり、検定や同等性の証明ではない。幅と距離は各2水準、参加者間計画（各群10名）。採用件数 """ + str(meta['main_included']) + """件、使用コア数 1、乱数シード """ + str(SEED) + """、計算時間 """ + f"{meta['seconds']:.0f}" + """ 秒。</p></section>""" + ''.join(sec) + '</html>'
    path = folder / ('M5_supplement_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.html')
    with path.open('x', encoding='utf-8') as f:
        f.write(html)
    return path


def main():
    print('使用コア数 1', 'ブートストラップ', BOOT)
    t0 = time.time()
    rows = load_rows(root / 'inputCSV')
    rng = np.random.default_rng(SEED)
    res = run(rows, True, rng)
    rob = run(rows, False, rng)
    s, diffs = summarize(res)
    rs, rdiffs = summarize(rob)
    indiv = individual_fits(res['mats'])
    comparison = compare(res['mats'])
    meta = dict(main_included=res['included'], robust_included=rob['included'], seconds=time.time() - t0, boot=BOOT, seed=SEED)
    for c in CONDS:
        print(c, 'd', round(s[c]['d'] * 100, 2), [round(v * 100, 1) for v in s[c]['d_ci']], 'upper', round(s[c]['d_upper95'] * 100, 1), 'robust d', round(rs[c]['d'] * 100, 2))
    with (folder / 'results.json').open('x', encoding='utf-8') as f:
        json.dump(dict(meta=meta, main=s, main_diffs=diffs, robust=rs, robust_diffs=rdiffs, comparison=comparison,
                       individual=indiv, windows=res['windows']), f, ensure_ascii=False, indent=1, default=float)
    print(report(s, rs, diffs, rdiffs, indiv, comparison, meta))
    print('秒', round(time.time() - t0))


if __name__ == '__main__':
    main()
