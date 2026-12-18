import os, sys, csv, json, time, hashlib
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
from datetime import datetime
import numpy as np
import scipy
from scipy import stats
folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root / 'output' / 'M5_supplement_20261218_083332'))
import supplement as sup
from analysis import load_rows

CONDS = sup.CONDS
GEOMETRY = sup.GEOMETRY
WINDOWS = (3, 5, 10)
PAIRS = (('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3'))
PAIR_NOTE = {'C1-C2': '距離のみ異なる', 'C1-C3': '幅のみ異なる', 'C2-C3': 'IDが同じ（距離と幅が異なる）'}
ALPHA = 0.05


# Trial masks for the last / first w trials around the breaks at 101, 201, 301
def masks(w):
    n = sup.N
    pre = np.isin(n, [t for s in (100, 200, 300) for t in range(s - w + 1, s + 1)])
    post = np.isin(n, [t for s in (101, 201, 301) for t in range(s, s + w)])
    return pre, post


# Per participant: pooled mean MT over the 3w trials before and after the breaks, and log(post/pre)
def log_ratios(mats, w):
    pre, post = masks(w)
    out = {}
    for cond in CONDS:
        people, mat = mats[cond]
        rec = []
        for i, p in enumerate(people):
            a, b = mat[i, pre], mat[i, post]
            mpre, mpost = np.nanmean(a) * 1000, np.nanmean(b) * 1000
            rec.append(dict(participant=p, pre_ms=mpre, post_ms=mpost, pre_points=int(np.isfinite(a).sum()),
                            post_points=int(np.isfinite(b).sum()), log_ratio=float(np.log(mpost / mpre))))
        out[cond] = rec
    return out


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, running = len(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def within(values):
    x = np.asarray(values)
    n, mean, sd = x.size, x.mean(), x.std(ddof=1)
    t = stats.ttest_1samp(x, 0, alternative='greater')
    lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=sd / np.sqrt(n))
    w = stats.wilcoxon(x, alternative='greater', method='exact')
    ranks = stats.rankdata(np.abs(x))
    rpos, rneg = ranks[x > 0].sum(), ranks[x < 0].sum()
    return dict(n=n, mean=mean, sd=sd, ci=[lo, hi], dz=mean / sd, t=t.statistic, df=n - 1, p_t=t.pvalue,
                W=w.statistic, p_w=w.pvalue, r_rb=(rpos - rneg) / ranks.sum(), positive=int((x > 0).sum()),
                zeros=int((x == 0).sum()), ties=int(len(ranks) - len(np.unique(ranks))))


def between(x, y):
    x, y = np.asarray(x), np.asarray(y)
    t = stats.ttest_ind(x, y, equal_var=False)
    lo, hi = t.confidence_interval(0.95)
    n1, n2 = x.size, y.size
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    d = (x.mean() - y.mean()) / sp
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    return dict(diff=x.mean() - y.mean(), ci=[lo, hi], t=t.statistic, df=t.df, p=t.pvalue, g=g)


def analyse(mats, w):
    ratios = log_ratios(mats, w)
    inside = {c: within([r['log_ratio'] for r in ratios[c]]) for c in CONDS}
    pairs = {f'{a}-{b}': between([r['log_ratio'] for r in ratios[a]], [r['log_ratio'] for r in ratios[b]]) for a, b in PAIRS}
    return dict(ratios=ratios, within=inside, between=pairs)


def pct(v):
    return 100 * (np.exp(v) - 1)


def table(headers, rows):
    return '<div><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def fp(p):
    return f'{p:.4f}' if p >= 0.0001 else '<0.0001'


def verdict(p):
    return '有意' if p < ALPHA else '検出されず'


def report(results, meta):
    sec = []
    for w in WINDOWS:
        r = results[w]
        rows = []
        for c in CONDS:
            v = r['within'][c]
            rows.append([c, *GEOMETRY[c], v['n'], f"{v['mean']:.4f}", f"{pct(v['mean']):+.1f}", f"[{pct(v['ci'][0]):+.1f}, {pct(v['ci'][1]):+.1f}]",
                         f"{v['dz']:.2f}", f"{v['t']:.2f}", fp(v['p_t']), verdict(v['p_t']),
                         f"{v['W']:.0f}", fp(v['p_w']), verdict(v['p_w']), f"{v['r_rb']:.2f}", f"{v['positive']}/{v['n']}"])
        brows = []
        for k, v in r['between'].items():
            brows.append([k, PAIR_NOTE[k], f"{v['diff']:+.4f}", f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]", f"{pct(v['diff']):+.1f}",
                          f"[{pct(v['ci'][0]):+.1f}, {pct(v['ci'][1]):+.1f}]", f"{v['g']:.2f}", f"{v['t']:.2f}", f"{v['df']:.1f}",
                          fp(v['p']), verdict(v['p'])])
        sec.append(f'<section><h2>N = {w}（直前 {", ".join(f"{s - w + 1}〜{s}" for s in (100, 200, 300))}、直後 {", ".join(f"{s}〜{s + w - 1}" for s in (101, 201, 301))}）</h2>'
                   '<h3>1. 条件内：増加 &gt; 0（片側）</h3>' + table(
                       ['条件', 'A', 'W', 'n', '平均 log比', '比の増加 (%)', '95% CI (%)', 'd<sub>z</sub>', 't', 'p', 't検定',
                        'W⁺', 'p', 'Wilcoxon', '順位双列相関', '増加した人数'], rows)
                   + '<h3>2. 条件間：Welch の t 検定（両側、補正なし）</h3>' + table(
                       ['比較', '違い', 'log比の差', '95% CI', '比の比 (%)', '95% CI (%)', 'Hedges g', 't', 'df', 'p', '判定'], brows) + '</section>')
    summary = []
    for c in CONDS:
        summary.append([c] + [f"{pct(results[w]['within'][c]['mean']):+.1f}%（t {verdict(results[w]['within'][c]['p_t'])}／W {verdict(results[w]['within'][c]['p_w'])}）" for w in WINDOWS])
    for k in results[WINDOWS[0]]['between']:
        summary.append([k] + [f"{pct(results[w]['between'][k]['diff']):+.1f}%（p={fp(results[w]['between'][k]['p'])}、{verdict(results[w]['between'][k]['p'])}）" for w in WINDOWS])
    prow = []
    for w in WINDOWS:
        for c in CONDS:
            for x in results[w]['ratios'][c]:
                prow.append([w, c, x['participant'], f"{x['pre_ms']:.0f}", f"{x['post_ms']:.0f}", x['pre_points'], x['post_points'], f"{x['log_ratio']:+.4f}", f"{pct(x['log_ratio']):+.1f}"])
    html = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>休憩前後のMT増加の検定（探索的）</title>
<style>body{max-width:1300px;margin:3vw auto;padding:0 3vw;font:15px/1.75 system-ui;color:#19384a;background:#f3f6f7}section{background:white;border-radius:12px;padding:18px;margin:12px 0}div{overflow:auto;margin:8px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid #dae5e9}th{background:#173e49;color:white}td:first-child,th:first-child{text-align:left}h2{margin:0 0 8px}h3{margin:14px 0 4px;font-size:16px}p{max-width:95ch}small{color:#026b5c}details{margin-top:8px}</style>
<small>STEERING TASK　/　PRACTICE　/　CORE MT　/　BREAKS AT 101・201・301</small><h1>休憩前後のMT増加の検定（探索的分析）</h1>
<section><p>結果（M5 補足分析の実測増加率）を見た後に決めた探索的分析であり、確認的検証ではない。条件内・条件間とも多重比較補正は行っていない。、過去の分析選択全体の多重性は補正していない。</p>
<p>対象：practice の coreMtMs、1〜400試行、各条件10名（参加者間計画）。基本除外と選択区間の逸脱除外（すべてのエラー種別）を適用し、MT外れ値・境界周辺の除外はなし。再試行は参加者内で試行番号ごとに平均（<code>supplement.select()</code>・<code>curves()</code> を再利用）。</p>
<p>指標：参加者ごとに、3回の休憩の直前 N 試行（計3N試行）の平均 MT と直後 N 試行の平均 MT を求め、log(直後/直前) とした（3回の休憩をまとめて平均）。比の増加 (%) は 100·(exp(平均 log比)−1) で、幾何平均の比に当たる。</p>
<p>検定：(1) 条件内は 1標本 t 検定（片側、H1: 平均 log比 &gt; 0）と補助の Wilcoxon 符号付き順位検定（片側、正確法）。各条件の増加を個別の問いとして扱い、条件内検定には多重比較補正を行わない（補正なしの p）。補助検定で主検定を置き換えない。95% CI は両側・未補正の t 区間。効果量 d<sub>z</sub>=平均/SD、Wilcoxon は順位双列相関。(2) 条件間は 3ペアの Welch t 検定（両側）、多重比較補正なし。効果量 Hedges g（併合SD）、95% CI は未補正の Welch 区間。有意水準 5%。</p>
<p>解釈の規則：条件内で有意な条件と有意でない条件があることから条件間の差を結論しない。条件間の差は (2) の結果のみで判断する。有意でない結果は「増加は検出されなかった」とし、増加がない・条件が同等であるとは主張しない。</p>
<p>採用件数 """ + str(meta['included']) + """行、使用コア数 1、Python """ + meta['python'] + """、NumPy """ + meta['numpy'] + """、SciPy """ + meta['scipy'] + """、入力CSV SHA-256 は results.json に記録。</p></section>
<section><h2>N による結論の違い</h2>""" + table(['', *[f'N = {w}' for w in WINDOWS]], summary) + '<p>条件内は補正なしの t 検定と Wilcoxon の判定、条件間は補正なしの Welch t 検定の p。</p></section>' + ''.join(sec) + \
        '<section><h2>参加者別の値</h2><details><summary>表示</summary>' + table(['N', '条件', '参加者', '直前 MT (ms)', '直後 MT (ms)', '直前の点数', '直後の点数', 'log比', '比の増加 (%)'], prow) + '</details></section></html>'
    path = folder / ('break_tests_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.html')
    with path.open('x', encoding='utf-8') as f:
        f.write(html)
    return path


def main():
    print('使用コア数 1')
    t0 = time.time()
    rows = load_rows(root / 'inputCSV')
    # run() checks select()/curves() against analyze(); the fixed seed makes its unused generator reproducible
    base = sup.run(rows, True, np.random.default_rng(sup.SEED), with_boot=False)
    mats = base['mats']
    results = {w: analyse(mats, w) for w in WINDOWS}
    for c, rec in zip(CONDS, (results[5]['ratios'][c] for c in CONDS)):
        ref = base['windows'][c]
        assert [r['participant'] for r in rec] == [r['participant'] for r in ref]
        assert np.allclose([np.exp(r['log_ratio']) - 1 for r in rec], [r['mt_ratio'] / 100 for r in ref])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / 'inputCSV').glob('*.csv'))}
    meta = dict(included=base['included'], python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                windows=WINDOWS, alpha=ALPHA, input_sha256=hashes, exploratory=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with (folder / f'participants_{stamp}.csv').open('x', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(['window', 'condition', 'participant', 'pre_ms', 'post_ms', 'pre_points', 'post_points', 'log_ratio'])
        for w in WINDOWS:
            for c in CONDS:
                for x in results[w]['ratios'][c]:
                    out.writerow([w, c, x['participant'], x['pre_ms'], x['post_ms'], x['pre_points'], x['post_points'], x['log_ratio']])
    clean = {w: dict(within=results[w]['within'], between=results[w]['between']) for w in WINDOWS}
    with (folder / f'results_{stamp}.json').open('x', encoding='utf-8') as f:
        json.dump(dict(meta=meta, results=clean), f, ensure_ascii=False, indent=1, default=float)
    for w in WINDOWS:
        for c in CONDS:
            v = results[w]['within'][c]
            print(w, c, f"{pct(v['mean']):+.1f}%", 'p_t', round(v['p_t'], 4), 'p_w', round(v['p_w'], 4), 'dz', round(v['dz'], 2))
        for k, v in results[w]['between'].items():
            print(w, k, f"{pct(v['diff']):+.1f}%", 'p', round(v['p'], 4), 'g', round(v['g'], 2))
    meta['seconds'] = time.time() - t0
    print(report(results, meta))
    print('秒', round(meta['seconds'], 1))


if __name__ == '__main__':
    main()
