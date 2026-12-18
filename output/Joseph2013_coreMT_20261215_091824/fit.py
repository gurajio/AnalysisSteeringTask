import sys, os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
print('使用コア数 1')
root=next(p for p in [Path.cwd(), *Path(__file__).resolve().parents] if (p/'analysis.py').exists() and (p/'inputCSV').is_dir())
sys.path.insert(0,str(root))
from analysis import analyze, load_rows
import numpy as np
from scipy.optimize import least_squares, nnls, differential_evolution

def design(n, eq, rates):
    z = np.log(n) if eq == 2 else n
    cols = [np.ones(len(n)), np.exp(-rates[0] * z)]
    if eq == 1:
        block = (n - 1) // 100
        fast = np.exp(-rates[1] * ((n - 1) % 100 + 1))
        cols.extend(fast * (block == j) for j in range(4))
    return np.column_stack(cols)

def fit(n, y, eq, ordered=False):
    def solve(log_rates):
        rates = np.exp(log_rates)
        x = design(n, eq, rates)
        beta = nnls(x, y)[0]
        return x @ beta - y, beta, rates
    starts = [[.1],[.5],[1.5]] if eq == 2 else [[.002],[.025],[.15]]
    if eq == 1:
        starts = [[s,f] for s in (.002,.02,.1) for f in (.03,.25,1.)]
    fits = []
    if eq == 1:
        def objective(logs):
            if ordered and logs[1] <= logs[0]:
                return np.inf
            err = solve(logs)[0]
            return err @ err
        for seed in (29, 77, 151):
            opt = differential_evolution(objective, [(np.log(1e-6), np.log(5))]*2,
                                         seed=seed, tol=1e-10, workers=1)
            starts.append(np.exp(opt.x))
            err, beta, rates = solve(opt.x)
            if not np.isclose(*rates) and (not ordered or rates[1] > rates[0]):
                fits.append((err @ err, beta, rates))
    for init in starts:
        opt = least_squares(lambda p: solve(p)[0],np.log(init),bounds=(np.log(.001 if eq==2 else 1e-6),np.log(5.)),max_nfev=1500,ftol=1e-12,xtol=1e-12)
        if opt.success:
            err,beta,rates = solve(opt.x)
            if eq != 1 or (not np.isclose(*rates) and (not ordered or rates[1] > rates[0])):
                fits.append((err @ err, beta, rates))
    return min(fits,key=lambda x:x[0])

options=dict(scope='coreMtMs',phase='practice',mode='mean',bin=10,exclude=True,excludeDeviation=True,
             excludeBoundaryTrials=False,mtOutlier='none',curveModel='shifted',aBound='nonnegative',
             participants=[f'{i:03}' for i in range(1,31)],conditions=['C1','C2','C3'],
             trialStart=1,trialEnd=400,deviationMode='all',regressionMetric='MT')
obs=[]
result=analyze(load_rows(root/'inputCSV'),options,include_fits=False,observations=obs,observation_metric='MT',include_c2_c3=True)
print(result['included'],[(s['condition'],s['MTParticipants']) for s in result['summary']])
assert len(obs)==4 and all(s['MTParticipants']==10 for s in result['summary'])
groups={}
for series in obs:
    cond='C2・C3平均' if series['condition']=='C2+C3' else series['condition']
    n=np.array(series['observedX'])
    y=np.array(series['observedY'])
    assert np.array_equal(n,np.arange(1,401))
    fits=[]
    for eq in (1,2,3):
        sse,beta,rates=fit(n,y,eq)
        pred=design(n,eq,rates)@beta
        N=len(y)
        p=len(beta)+len(rates)
        K=p+1
        r2=1-sse/np.sum((y-y.mean())**2)
        adj=1-(1-r2)*(N-1)/(N-p)
        aic=N*np.log(sse/N)+2*K
        aicc=aic+2*K*(K+1)/(N-K-1)
        metrics=[r2,adj,np.sqrt(sse/N),aic,aicc]
        fits.append((metrics,beta,rates,pred))
        print(cond,eq,np.round(metrics,5),beta,rates)
        if eq==1: print('first',beta[2:]*np.exp(-rates[1]))
    groups[cond]=(y,fits)
sse,beta,rates=fit(n,groups['C3'][0],1,True)
print('C3 ordered',np.sqrt(sse/400),400*np.log(sse/400)+18+180/390,beta,rates)
ordered_rmse=np.sqrt(sse/400)
ordered_aicc=400*np.log(sse/400)+18+180/390
names=['式1　二時間尺度','式2　べき乗','式3　指数']
colors=['#1676ad','#ce6400','#20843c']
def table(headers,rows):
    return '<div><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def chart(j):
    plotted={cond:groups[cond] for cond in options["conditions"]}
    top=500*np.ceil(max(max(max(y),max(f[3])) for y,fits in plotted.values() for f in fits)/500)
    def point(i,v):
        return f'{65+i*2.27:.2f},{305-275*v/top:.2f}'
    parts=['<svg viewBox="0 0 1000 350" role="img" aria-label="3条件の平均core MTと選択式の回帰曲線"><text x="10" y="16">ms</text>']
    for v in np.arange(0,top+1,500):
        h=305-275*v/top
        parts.append(f'<path d="M65 {h}H973" stroke="#e1e7eb"/><text x="55" y="{h+5}" text-anchor="end">{v:.0f}</text>')
    for i in range(0,401,100):
        x=65+i*2.27
        parts.append(f'<path d="M{x} 30V305" stroke="#9caeb5" stroke-dasharray="4 4"/><text x="{x}" y="325" text-anchor="middle">{i}</text>')
    for color,(cond,(y,fits)) in zip(colors,plotted.items()):
        for i,v in zip(n,y):
            x,h=point(i,v).split(',')
            parts.append(f'<circle cx="{x}" cy="{h}" r="1.8" fill="{color}" opacity=".28"><title>{cond}　n={i}　{v:.2f} ms</title></circle>')
    for i,(y,fits) in enumerate(plotted.values()):
        points=' '.join(point(trial,v) for trial,v in zip(n,fits[j][3]))
        dash=['none','8 4','2 4'][i]
        parts.append(f'<polyline points="{points}" stroke="{colors[i]}" stroke-width="2.5" stroke-dasharray="{dash}" fill="none"/>')
    return ''.join(parts)+'<text x="510" y="345" text-anchor="middle">練習試行番号</text></svg>'

html="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>core MT｜二時間尺度モデルの比較</title><style>
body{font:16px/1.7 system-ui,sans-serif;color:#183347;background:#f4f7f9;margin:0 auto;padding:3vw;max-width:1080px}
section{background:white;padding:2vw;border-radius:14px;margin:22px 0;break-inside:avoid}h1,h2,h3{line-height:1.4}h2{margin-top:0}
div{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap;font-size:15px}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #dce5eb}th{background:#ecf2f4}td:first-child,th:first-child{text-align:left}
small,b{color:#006e69}svg{width:100%;font:14px system-ui;fill:#294354}aside{padding:12px 18px;background:#fff1d8;border-left:4px solid #c67d12}
nav,.legend{display:flex;gap:16px;flex-wrap:wrap}nav a{padding:7px 12px;background:#e8f3f0;border-radius:6px;color:#005950;text-decoration:none}
.formula{font:21px Georgia,serif;color:#16575c}section{scroll-margin-top:12px}
tbody tr:nth-child(1) td:first-child{color:#1676ad}tbody tr:nth-child(2) td:first-child{color:#ac5200}tbody tr:nth-child(3) td:first-child{color:#20843c}
tbody tr:nth-child(4) td:first-child{color:#7651a6}td:first-child{font-weight:bold}aside{margin-top:20px}svg{margin-top:15px}h3{margin-bottom:8px}
.ranks a{color:#145354;text-decoration:none;display:block}.ranks a:hover{text-decoration:underline}
.ranks tbody tr:first-child{background:#e1f3ee;font-weight:bold}.ranks tr td:first-child{color:#183347}
@media print{body{background:white;font-size:12px}td,th{font-size:11px;padding:4px}section{padding:0}}</style>
<small>STEERING TASK　 /　 PRACTICE　 /　 CORE MT</small>
<h1>反復練習とブロック開始時のMT変化</h1>
<p>Joseph, King &amp; Newell（2013）「Task Difficulty and the Time Scales of Warm-Up and Motor Learning」pp.233–235 の式（1）〜（3）を条件別とC2・C3の平均に適用。</p>
<section><h2>3式の適合度</h2><p>全30名、各条件10名。C2・C3平均は、各試行でC2・C3の有効な参加者だけを等重みで平均し、得られた400点に直接回帰。C2・C3平均は表とランキングにのみ表示。RMSEはms単位。ΔAICcは同一条件の最小値との差。</p>"""
formulas=['V∞ + αₛ exp(−γₛ n) + αⱼ exp(−γ𝒻 t)','V∞ + α n<sup>−γ</sup>','V∞ + α exp(−γ n)']
rankings=[]
for cond,(_,fits) in groups.items():
    order=sorted(range(len(fits)),key=lambda j:fits[j][0][1],reverse=True)
    rankings.append([f'<a href="#model{j+1}">{names[j]}　{fits[j][0][1]:.6f}</a>' for j in order])
html+='<h3>調整済み R² ランキング</h3><div class="ranks">'
html+=table(['順位',*groups],[[i+1,*row] for i,row in enumerate(zip(*rankings))])
html+='</div><p>各列を調整済み R² の高い順に表示。式名から条件比較へ移動できます。</p>'
html+='<nav>'+''.join(f'<a href="#model{j+1}">{name}</a>' for j,name in enumerate(names))+'</nav>'
html+='''<p>3条件とも式1のAICcが最小。C3では長期と短期に想定した速度の順序が逆転したため、成分の解釈に注意が必要。</p>
<p>n は累積試行番号、j はブロック番号、t = n − 100(j − 1)。原論文の練習日を100試行のブロックに対応させ、第1ブロックから t = 1〜100 とした。表1の係数数と本文の説明から、ブロック別に振幅を変え、速度は共通とした。式1は8係数、式2・3は各3係数。</p></section>'''
labels=['C1 ベースライン','C2 長距離・幅広','C3 短距離・幅狭']
for j,name in enumerate(names):
    html+=f'<section id="model{j+1}"><h2>{name}</h2><p class="formula">{formulas[j]}</p>'
    metrics,coeffs,amplitudes,first=[],[],[],[]
    for cond,(y,fits) in groups.items():
        m,b,r,pred=fits[j]
        best=min(f[0][-1] for f in fits)
        metrics.append([cond,f'{m[0]:.4f}',f'{m[1]:.4f}',*[f'{v:.2f}' for v in m[2:]],f'{m[-1]-best:.2f}'])
        coeffs.append([cond,f'{b[0]:.2f}',f'{b[1]:.2f}',f'{r[0]:.7f}',f'{r[1]:.7f}' if j==0 else '—'])
        if j==0:
            amplitudes.append([cond,*[f'{v:.2f}' for v in b[2:]]])
            first.append([cond,*[f'{v:.2f}' for v in b[2:]*np.exp(-r[1])]])
    html+=table(['条件','R²','調整済みR²','RMSE (ms)','AIC','AICc','ΔAICc'],metrics)
    html+='<h3>観測値と回帰曲線</h3><p>点は試行別平均、線は推定値</p>'
    html+='<div class="legend">'+''.join(f'<strong style="color:{c}">{label}</strong>' for label,c in zip(labels,colors))+'</div>'+chart(j)
    html+='<h3>推定係数</h3>'+table(['条件','V∞ (ms)','αₛ (ms)' if j==0 else 'α (ms)','γₛ' if j==0 else 'γ','γ𝒻'],coeffs)
    if j==0:
        for label,values in [('振幅 αⱼ',amplitudes),('各ブロック第1試行の上乗せ分',first)]:
            html+=f'<h3>{label}（ms）</h3>'+table(['条件','1〜100','101〜200','201〜300','301〜400'],values)
        html+=f'<aside><b>C3</b>　γₛ は上限5に達し、全体の指数項はほぼ初回だけに適合。γ𝒻 は γₛ より小さい。γ𝒻 &gt; γₛ を課す補足推定でもRMSE {ordered_rmse:.2f} ms、AICc {ordered_aicc:.2f} で、V∞ は下限0に達した。長期習熟と一時的な回復を明瞭に分離できたとはいえない。</aside>'
    html+='</section>'
html+=f'''<section><h2>集計と推定方法</h2><p>practice・coreMtMs。基本除外と選択区間の逸脱除外を適用。境界周辺とMT外れ値の追加除外なし。対象は{result['included']:,}件。同じ試行番号の記録を参加者内で平均し、有効な参加者を等重みで平均。元の試行番号を使用した。</p>
<p>原論文の個人別の最大MT基準の変換は行わず、式2・3も減少側を元のMT尺度に戻し、全式でms単位の残差平方和を最小化。振幅と漸近値は非負。指数速度は10⁻⁶〜5、べき指数は0.001〜5。式1は異なる2速度を推定し、順序は主分析で固定しない。C2とC3の式2はV∞が下限0に到達。</p>
<p>N=400、平均関数の係数数をp、K=p+1（誤差分散を含む）とし、調整済みR² = 1 − (1 − R²)(N − 1)/(N − p)。AIC = N ln(SSE/N) + 2K、AICc = AIC + 2K(K+1)/(N−K−1)。共通定数を省略。前回の20式と同じ基準を使用した。系列相関や境界推定がある場合は情報量規準を参考値として扱う。</p>
<p>全点での適合度比較であり、交差検証や条件差の有意差検定は行っていない。ブロック冒頭の上乗せ分はモデル上の推定値であり、休憩の因果効果を示すものではない。</p></section></html>'''
from datetime import datetime
report=Path(__file__).with_name('coreMT_C2_C3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.html')
with report.open('x',encoding='utf-8') as fp:
    fp.write(html)
print(report)
