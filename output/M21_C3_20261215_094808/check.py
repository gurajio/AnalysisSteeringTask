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
options=dict(scope='coreMtMs',phase='practice',mode='mean',bin=10,exclude=True,excludeDeviation=True,
             excludeBoundaryTrials=False,mtOutlier='none',curveModel='shifted',aBound='nonnegative',
             participants=[f'{i:03}' for i in range(1,31)],conditions=['C1','C2','C3'],
             trialStart=1,trialEnd=400,deviationMode='all',regressionMetric='MT')
obs=[]
result=analyze(load_rows(root/'inputCSV'),options,include_fits=False,observations=obs,observation_metric='MT',include_c2_c3=True)
print(result['included'],[(s['condition'],s['MTParticipants']) for s in result['summary']])
assert len(obs)==4 and all(s['MTParticipants']==10 for s in result['summary'])
from datetime import datetime
from break_regression import fit_blocks
n=np.arange(1,401)
assert all(series['observedX']==n.tolist() for series in obs)
data={o['condition']:np.array(o['observedY']) for o in obs}
y=data['C3']
seeds=(29,77,151)

def solve(values,g,h):
    block=(n-1)//100
    t=(n-1)%100
    cols=[np.ones(400),np.exp(-g*(n-1))]
    cols.extend(np.exp(-h*t)*(block==j) for j in range(4))
    beta,err=nnls(np.column_stack(cols),values)
    return err/20,beta

def search(cap,ordered,shared):
    series=list(data.values())[:3] if shared else [y]
    def cost(logs):
        *gs,h=np.exp(logs)
        if ordered and max(gs)>=h:
            return np.inf
        return sum(solve(v,g,h)[0]**2 for v,g in zip(series,gs))
    fits=[]
    for seed in seeds:
        res=differential_evolution(cost,[(np.log(1e-6),np.log(cap))]*(len(series)+1),
                                   seed=seed,tol=1e-10,workers=1)
        assert res.success
        g,h=np.exp(res.x[-2:])
        rmse,b=solve(y,g,h)
        fits.append((res.fun,g,h,rmse,b))
    _,g,h,rmse,b=min(fits,key=lambda row:row[0])
    print(cap,ordered,shared,[(round(g,6),round(h,6),round(e,6)) for _,g,h,e,_ in fits])
    return g,h,rmse,b

cases=[('M21・上限5',5,False,False),('上限10',10,False,False),('上限20',20,False,False),
       ('速度の順序を指定',5,True,False),('順序指定＋短期速度を3条件で共有',5,True,True)]
rows=[]
for label,cap,ordered,shared in cases:
    g,h,rmse,b=search(cap,ordered,shared)
    rows.append([label,f'{g:.6f}',f'{h:.6f}',f'{b[0]:.2f}',f'{b[1]*np.exp(g):.5g}',f'{rmse:.5f}',*[f'{v:.2f}' for v in b[2:]]])
p=fit_blocks(n,y)
assert np.allclose(p[6:],[float(x) for x in rows[0][1:3]],atol=1e-6)
headers=['推定条件','γₛ','γ𝒻','V∞','αₛ','RMSE','1試行目','101試行目','201試行目','301試行目']
html="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C3の二時間尺度モデル</title><style>body{margin:4vw auto;padding:0 4vw;max-width:1180px;font:16px/1.8 system-ui;color:#153e41}div{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:10px;border-bottom:1px solid #dae4e5;font-size:14px}td:first-child,th:first-child{text-align:left}th{background:#153e41;color:white}tbody tr:first-child{background:#e1f5ed}h2{font-size:19px}p{max-width:78ch}</style>
<small>STEERING TASK　/　PRACTICE　/　CORE MT</small><h1>C3の二時間尺度モデルと制約の影響</h1>
<p>長期速度の上限を5から20に変えても、RMSEの改善は約0.013 ms。長期項の振幅が極端に増加し、速度を一意に解釈する根拠は弱い。回帰ページには従来のM21を掲載し、ほかの4行は探索的な比較とした。</p>
<div><table><thead><tr>"""
html+=''.join(f'<th>{x}</th>' for x in headers)+'</tr></thead><tbody>'
html+=''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)
html+='''</tbody></table></div><p>γは1試行あたりの速度。V∞、αₛ、RMSEはms。右端4列は各ブロックの冒頭で短期項が加える時間 αⱼ exp(−γ𝒻)（ms）。0は非負制約下の推定値で、効果がないことの証明ではない。</p>
<h2>結果の読み方</h2><p>C3の初回平均は2264.67 ms、2試行目は1533.71 ms。上限5の長期項は初回に約522 msを加えるが、2試行目には約3.5 msに縮む。速度の順序を γ𝒻 &gt; γₛ にすると V∞ が0に達した。</p>
<p>最下行はC1・C2・C3それぞれの条件平均400点を用い、短期速度だけを共有して3条件の残差平方和の合計を最小化した。C2・C3平均を重複して含めていない。速度の推定は安定した一方、C3の第2・第3ブロックで振幅が下限の0になった。C3だけから2速度を識別できたとはいえない。</p>
<h2>再現方法</h2><p>各条件10名。基本除外・選択区間の逸脱除外あり、境界・MT外れ値除外なし。試行ごとに有効参加者を等重みで平均。速度下限は10⁻⁶。各速度の組で非負最小二乗法を使い、差分進化法の乱数シード29・77・151で探索。数値安定化のため各指数の起点を1試行ずらして振幅を推定し、表のαₛは元の定義に戻した。3回の一致は探索の再現性を示し、参加者間の不確実性は評価していない。</p></html>'''
out=Path(__file__).with_name('C3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.html')
with out.open('x',encoding='utf-8') as f:
    f.write(html)
print(out)
