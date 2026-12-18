import os, sys
from pathlib import Path
from itertools import product
from datetime import datetime
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.optimize import least_squares
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from analysis import analyze, load_rows

conditions=['C1','C2','C3']
ids=np.array([675/70,1350/70,675/35])
matrices=[np.eye(3),np.array([[1.,0],[0,1],[0,1]]),(ids/ids[0])[:,None]]
names=['条件別','一次式','比例式']
n=np.arange(1,401)
k=(n-1)%100

def observations():
    rows=load_rows(root/'inputCSV')
    options=dict(scope='coreMtMs',phase='practice',mode='mean',bin=10,exclude=True,excludeDeviation=True,
                 excludeBoundaryTrials=False,mtOutlier='none',deviationMode='all',participants=[f'{i:03}' for i in range(1,31)],
                 conditions=conditions,trialStart=1,trialEnd=400)
    obs=[]
    result=analyze(rows,options,include_fits=False,observations=obs,observation_metric='MT')
    assert [o['condition'] for o in obs]==conditions and all(o['observedX']==n.tolist() for o in obs)
    for i,cond in enumerate(conditions):
        group=[r for r in rows if r['phase']=='practice' and r['condition']==cond]
        assert len(set(r['participant'] for r in group))==10
        assert all(np.isclose(r['amplitude']/r['width'],ids[i]) for r in group)
    print('採用件数',result['included'])
    return np.array([o['observedY'] for o in obs])/1000,result['included']

def fit(y,key,train):
    h1,h2,shared=key
    A,S=matrices[h1],matrices[h2]
    u=A.shape[1]
    v=u+S.shape[1]
    t=n[train]
    w=k[train]
    target=y[:,train]
    def unpack(x):
        a=A@x[:u]
        s=S@x[u:v]
        c=np.exp(x[v:v+3])
        d=x[v+3:v+6]
        f=c if shared else np.exp(x[v+6:])
        return a,s,c,d,f
    def calc(x,t,w,jac=False):
        a,s,c,d,f=[z[:,None] for z in unpack(x)]
        L=np.exp(-c*t)
        B=a+(s-a)*L
        R=(t>100)*np.exp(-f*w)
        Q=1+d*R
        if not jac:
            return B*Q
        J=np.zeros((3,len(t),len(x)))
        J[:,:,:u]=((1-L)*Q)[:,:,None]*A[:,None,:]
        J[:,:,u:v]=(L*Q)[:,:,None]*S[:,None,:]
        for i in range(3):
            J[i,:,v+i]=(-(s-a)*L*Q*c*t)[i]
            J[i,:,v+3+i]=(B*R)[i]
            J[i,:,v+i if shared else v+6+i]+=(-B*d*R*f*w)[i]
        return J.reshape(-1,len(x))
    def residual(x):
        return (calc(x,t,w)-target).ravel()
    def jac(x):
        return calc(x,t,w,True)
    low=np.r_[np.zeros(v),[np.log(1e-6)]*3,[0.]*3,[] if shared else [np.log(1e-6)]*3]
    high=np.r_[[np.inf]*v,[np.log(5.)]*3,[np.inf]*3,[] if shared else [np.log(5.)]*3]
    a0=np.linalg.lstsq(A,target[:,-40:].mean(1),rcond=None)[0]
    s0=np.linalg.lstsq(S,target[:,:20].mean(1),rcond=None)[0]
    sols=[]
    for c0,f0,d0 in [(.01,.2,.35),(.003,.03,.1),(.04,.8,.45),(.015,4.,.2),(.06,.005,.3),(.008,.12,.05)]:
        x0=np.r_[a0,s0,[np.log(c0)]*3,[d0]*3,[] if shared else [np.log(f0)]*3]
        opt=least_squares(residual,x0,jac=jac,bounds=(low,high),max_nfev=1500,ftol=1e-11,xtol=1e-11,x_scale='jac')
        a,s,*_=unpack(opt.x)
        if opt.success and np.all(s>=a):
            sols.append(opt)
    if not sols:
        raise ValueError((key,train.sum(),'非負制約と収束を確認'))
    best=min(sols,key=lambda opt:opt.cost)
    a,s,c,d,f=unpack(best.x)
    assert not shared or np.array_equal(c,f)
    return calc(best.x,n,k),np.array([a*1000,s*1000,(s-a)*1000,c,d,f]).T,len(best.x)

def evaluate(y,key):
    pred,params,p=fit(y,key,n>0)
    err=(pred-y)*1000
    cv=np.zeros_like(err)
    for start in (101,201,301):
        test=(n>=start)&(n<start+100)
        holdout,_,_=fit(y,key,~test)
        cv[:,test]=(holdout[:,test]-y[:,test])*1000
    N=y.size
    K=p+1
    mse=np.mean(err**2)
    aicc=N*np.log(mse)+2*K*N/(N-K-1)
    r2=1-mse/np.var(y*1000)
    adj=1-(1-r2)*(N-1)/(N-p)
    rms=np.sqrt(np.mean(err**2,axis=1))
    cv_rms=np.sqrt(np.mean(cv[:,100:]**2,axis=1))
    return dict(key=key,p=p,params=params,pred=pred*1000,rms=rms,cv_rms=cv_rms,
                rmse=np.sqrt(mse),cv=np.sqrt(np.mean(cv_rms**2)),aicc=aicc,adj=adj,r2=r2)

if __name__=='__main__':
    print('使用コア数 1')
    y,count=observations()
    results=[evaluate(y,key) for key in product(range(3),range(3),range(2))]
    for r in sorted(results,key=lambda r:r['aicc']):
        print(r['key'],r['p'],*(round(r[m],5) for m in ['rmse','adj','aicc','cv']),r['rms'].round(2),r['cv_rms'].round(2))
    print(results[0]['params'])

def table(headers,rows):
    head=''.join(f'<th>{h}</th>' for h in headers)
    body=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def formula(values,mode):
    if not mode:
        return '条件ごとに推定'
    slope=(values[1]-values[0])/(ids[1]-ids[0])
    offset=values[0]-slope*ids[0]
    assert np.allclose(offset+slope*ids,values)
    return (f'{offset:.3f} + ' if mode==1 else '')+f'{slope:.3f} × ID'

def chart(y,r,base):
    parts=['<svg viewBox="0 0 1050 310" role="img" aria-label="3条件の観測点と制約あり・なしの回帰曲線">']
    for i,cond in enumerate(conditions):
        left=42+350*i
        def xy(t,v):
            return left+t*.73,265-.097*v
        parts.append(f'<text x="{left}" y="19" font-weight="bold">{cond}</text>')
        for tick in range(0,2501,500):
            x,h=xy(0,tick)
            parts.append(f'<path d="M{x} {h}h292" stroke="#dbe4e8"/><text x="{x-6}" y="{h+4}" text-anchor="end">{tick}</text>')
        for t in range(0,401,100):
            x,h=xy(t,0)
            parts.append(f'<path d="M{x} 23V265" stroke="#b3bec9" stroke-dasharray="3 4"/><text x="{x}" y="284" text-anchor="middle">{t}</text>')
        for t,v in zip(n,y[i]*1000):
            x,h=xy(t,v)
            parts.append(f'<circle cx="{x:.1f}" cy="{h:.1f}" r="1.35" fill="#8094ac" opacity=".5"><title>{cond} · {t}　{v:.2f} ms</title></circle>')
        for series,color,dash in [(base,'#b65018','5 3'),(r,'#006e66','none')]:
            pts=' '.join('%.2f,%.2f'%xy(t,v) for t,v in zip(n,series['pred'][i]))
            parts.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.1" stroke-dasharray="{dash}" fill="none"/>')
    return ''.join(parts)+'<text x="525" y="305" text-anchor="middle">練習試行番号</text></svg>'

def report(y,count,results):
    order=sorted(results,key=lambda r:r['aicc'])
    base=results[0]
    html="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>M5｜経路IDと速度の制約</title>
<style>body{font:15px/1.75 system-ui,sans-serif;color:#19344a;background:#f3f6f7;margin:auto;max-width:1180px;padding:3vw}h1,h2,h3{line-height:1.4}h1{font-size:clamp(24px,3vw,36px)}small,a,b{color:#006961}small{letter-spacing:.12em}section,details{padding:18px 22px;background:white;border:1px solid #dae3e7;border-radius:12px;margin:14px 0}summary{cursor:pointer;font-weight:bold}details[open] summary{border-bottom:1px solid #dae3e7;padding-bottom:10px}.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #e3eaee}th{background:#193c4d;color:white}td:first-child,th:first-child{text-align:left}tbody tr:hover,.rank tbody tr:first-child{background:#e3f4ef}.rank tbody tr:nth-child(2){background:#fff3dd}svg{width:100%;min-width:760px;font:12px system-ui;fill:#2d485e}a{text-underline-offset:3px}p{max-width:90ch}.eq{font:21px Georgia,serif}details{scroll-margin-top:12px}em{color:#b65018;font-style:normal}@media print{body{background:white;font-size:12px}td,th{font-size:10px;padding:4px}details{break-inside:avoid}svg{min-width:0}}</style>
<small>STEERING TASK　 /　 PRACTICE　 /　 CORE MT</small>
<h1>M5の係数を経路IDと共通速度で説明できるか</h1>
<p>各条件10名、1〜400試行。条件ごとに有効な参加者を等重みで平均し、3条件の計1,200点を同時に推定した。C2・C3平均は重複するため含めていない。</p>
<section><h2>結果の要点</h2>
<p>全18通りで、制約のないM5がAICc、交差検証RMSEともに最小だった。係数を減らすなら、開始時のモデル値 a+b だけをIDに比例させる案が最も近い。2係数を削減する代わりに、CV RMSEが1.38 ms増えた。</p>
<p>同じIDのC2とC3では、制約なしの漸近値 a に約157 msの開きがある。IDだけで両条件を同じ漸近値にすると、特にC3の適合が悪化した。速度を共通にする制約はC2での予測誤差を大きくした。</p>
<p class="eq">MT = a + b exp(−cn)　（n ≤ 100）<br>MT = [a + b exp(−cn)] [1 + d exp(−fk)]　（n &gt; 100）</p>
<p>n は通算試行番号。k は101、201、301試行目に0に戻る。a+b は n=0 に外挿した値で、1試行目の予測は a+b exp(−c)。d は休憩直後の増加率。共通速度は各条件内で c=f とする。</p>
<h3>条件別に自由に推定したときの係数</h3>"""
    html+=table(['経路','A','W','ID','a (ms)','a+b (ms)','c','d (%)','f'],[[conditions[i],[675,1350,675][i],[70,70,35][i],f'{ids[i]:.4f}',f'{a:.2f}',f'{s:.2f}',f'{c:.5f}',f'{d*100:.2f}',f'{f:.5f}' if d>1e-6 else '識別困難'] for i,(a,s,b,c,d,f) in enumerate(base['params'])])
    html+='''<p>公称IDは A/W。切片あり一次式は α+β×ID、比例式は β×ID。仮説1と2は別々の係数を持つ。IDは2水準しかなく、一次式で検証できるのは実質的に C2=C3 という制約のみ。比例式には C2=C3=2×C1 も課す。</p></section>
<section class="rank"><h2>全18通りの比較</h2><p>AICcの小さい順。順位から各モデルの係数・図・条件別の誤差へ移動できる。pは3条件を合わせた平均関数の自由パラメータ数。誤差はms。</p>'''
    rows=[]
    for rank,r in enumerate(order,1):
        i,j,h=r['key']
        rows.append([f'<a href="#r{rank}">{rank}位 ↘</a>',names[i],names[j],'共通' if h else '別々',r['p'],f"{r['adj']:.6f}",f"{r['rmse']:.2f}",f"{r['cv']:.2f}",f"{r['aicc']:.2f}",f"{r['aicc']-order[0]['aicc']:.2f}"])
    html+='<div id="rank">'+table(['順位','仮説1 · a','仮説2 · a+b','仮説3 · c,f','p','調整済みR²','RMSE','CV RMSE','AICc','ΔAICc'],rows)+'</div></section>'
    html+='''<section><h2>読み方と限界</h2><p>前回と同じ基本除外・core区間の逸脱除外あり、MT外れ値・境界除外なし。採用件数は'''+f'{count:,}'+'''件。再試行は参加者内で平均。欠測を詰めず、各条件・各試行を等重みで扱った。振幅・漸近値は非負、速度は10⁻⁶〜5。6組の初期値から残差平方和の最小解を採用。</p>
<p>CVは休憩後の各100試行を3条件同時に1ブロックずつ外して再推定し、全900保留点から算出。別の参加者・未知のIDへの予測性能は未検証。調整済みR²は3条件をまとめた総平均基準で条件間の水準差も含む。個別のR²とは比較できない。</p>
<p>誤差分散を共通とし、N=1,200、K=p+1、AICc=N ln(SSE/N)+2KN/(N−K−1)。共通定数を省略した。時系列相関や条件間の分散差、d が0付近での f の識別困難があるため情報量規準は参考値。結果は探索的で、有意差や同等性を検定したものではない。</p></section>'''
    for rank,r in enumerate(order,1):
        i,j,h=r['key']
        html+=f'<details id="r{rank}" {"open" if rank<=2 else ""}><summary>{rank}位　a は{names[i]}　｜　a+b は{names[j]}　｜　{"c=f" if h else "c と f は別々に推定"}</summary>'
        html+=f'<p>a　{formula(r["params"][:,0],i)} ms<br>a+b　{formula(r["params"][:,1],j)} ms</p>'
        rows=[]
        for z,(a,s,b,c,d,f) in enumerate(r['params']):
            note='d≈0、fの識別困難' if d<1e-6 and not h else 'd≈0' if d<1e-6 else ''
            rows.append([conditions[z],f'{a:.2f}',f'{s:.2f}',f'{b:.2f}',f'{c:.6f}',f'{d*100:.3f}',f'{f:.6f}',f"{r['rms'][z]:.2f}",f"{r['cv_rms'][z]:.2f}",note])
        html+=table(['条件','a','a+b','b','c','d (%)','f','RMSE','CV RMSE','注意'],rows)
        html+='<p>平均core MT（ms）　灰色の点は実測値　<b>緑の実線は選択モデル</b>　<em>橙の破線は制約なし</em></p><div class="scroll">'+chart(y,r,base)+'</div><a href="#rank">順位表へ戻る</a></details>'
    html+="""<script>function showRank(){const d=document.getElementById(location.hash.slice(1));if(d?.tagName==='DETAILS'){d.open=true;d.scrollIntoView()}}addEventListener('hashchange',showRank);showRank()</script></html>"""
    path=folder/('M5_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.html')
    with path.open('x',encoding='utf-8') as f:
        f.write(html)
    print(path)

if __name__=='__main__':
    report(y,count,results)
