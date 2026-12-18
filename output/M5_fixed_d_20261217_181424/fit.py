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
    h1,h2,shared,rule=key
    fixed=rules[rule]
    active=np.ones(3,dtype=bool) if fixed is None else fixed>0
    A,S=matrices[h1],matrices[h2]
    u=A.shape[1]
    v=u+S.shape[1]
    t=n[train]
    w=k[train]
    target=y[:,train]
    free=np.ones(v+6+(0 if shared else 3),dtype=bool)
    if fixed is not None:
        free[v+3:v+6]=False
        if not shared:
            free[v+6:]=active
    def unpack(x):
        full=np.zeros(len(free))
        full[free]=x
        if fixed is not None:
            full[v+3:v+6]=fixed
        x=full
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
        J=np.zeros((3,len(t),len(free)))
        J[:,:,:u]=((1-L)*Q)[:,:,None]*A[:,None,:]
        J[:,:,u:v]=(L*Q)[:,:,None]*S[:,None,:]
        for i in range(3):
            J[i,:,v+i]=(-(s-a)*L*Q*c*t)[i]
            J[i,:,v+3+i]=(B*R)[i]
            J[i,:,v+i if shared else v+6+i]+=(-B*d*R*f*w)[i]
        return J[:,:,free].reshape(-1,len(x))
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
        opt=least_squares(residual,x0[free],jac=jac,bounds=(low[free],high[free]),max_nfev=1500,ftol=1e-11,xtol=1e-11,x_scale='jac')
        a,s,*_=unpack(opt.x)
        if opt.success and np.all(s>=a):
            sols.append(opt)
    if not sols:
        raise ValueError((key,train.sum(),'非負制約と収束を確認'))
    best=min(sols,key=lambda opt:opt.cost)
    a,s,c,d,f=unpack(best.x)
    assert not shared or np.array_equal(c,f)
    if fixed is not None:
        assert np.array_equal(d,fixed)
        if not shared:
            f[~active]=np.nan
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

rules={'条件別推定':None,'幅別固定':np.array([.4,.4,0]),'幅に比例':np.array([.4,.4,.2]),'全条件40%':np.full(3,.4)}

def run():
    print('使用コア数 1')
    y,count=observations()
    results={}
    for key in product(range(3),range(3),range(2),rules):
        r=evaluate(y,key)
        results[key]=r
        if key[:3] in [(0,0,0),(2,2,1),(0,2,0)]:
            print(key,r['p'],*(round(r[m],5) for m in ['rmse','adj','aicc','cv']),r['rms'].round(2),r['cv_rms'].round(2),r['params'][:,4:].round(4).tolist())
    for r in sorted(results.values(),key=lambda x:x['aicc'])[:7]:
        print('top',r['key'],r['aicc'],r['cv'])
    return results

if __name__=='__main__':
    results=run()

def table(headers,rows):
    return '<div><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def report(results):
    ranked=sorted(results.values(),key=lambda r:r['aicc'])
    html="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M5の休憩直後の増加率を固定する</title>
<style>body{max-width:1200px;margin:3vw auto;padding:0 3vw;font:15px/1.75 system-ui;color:#19384a;background:#f3f6f7}section,details{background:white;border-radius:12px;padding:18px;margin:12px 0}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}th,td{text-align:right;padding:8px;border-bottom:1px solid #dae5e9}th{background:#173e49;color:white}td:first-child,th:first-child{text-align:left}tbody tr:hover,tbody tr:first-child{background:#e3f5ed}a,b,small{color:#026b5c}summary{cursor:pointer}details{scroll-margin-top:16px}h2{margin:0 0 8px}p{max-width:85ch}</style>
<small>STEERING TASK　 /　 CORE MT　 /　 M5</small><h1>休憩直後のMT増加率 d を固定できるか</h1>
<section><h2>今回のデータでの結果</h2><p>元のM5でC1・C2を40%、C3を0%に固定すると、RMSEは114.246 msから114.250 msに変化した。C3の休憩項が消えて f も推定不要になり、名目上の係数数は15から11に減る。直前の両比例・速度共通モデルに同じ固定を加えると、RMSEは124.44 msから130.20 msに増える。</p>
<p><b>固定値は同じデータでの推定結果から選んだ。</b> 下記のAICcは選択過程を係数数に含めていない。CVも固定値の選択に保留データの情報が入っており、いずれも探索的な参考値。幅は2水準で、未知の幅への一般化やC3の真の効果がゼロであることは検証できない。</p>
<p>practice・各条件10名のcore MT。1〜400試行、基本除外・選択区間の逸脱除外あり。外れ値・境界周辺の追加除外なし。各試行を参加者等重みで平均し、全3条件の1,200点に同時回帰。C2・C3平均は含めない。</p>
<p>MT = (a + b exp(−cn))(1 + d exp(−fk))。最初の100試行は休憩項を無効化。k は101、201、301で0に戻る。幅別固定は d=(0.4, 0.4, 0)、幅に比例は d=0.4W/70、全条件40%は d=0.4。いずれも C1・C2・C3 の順。ID=A/W、一次式は切片あり、比例式は切片なし。速度共通は各条件内で c=f。</p></section>
<section id="rank"><h2>18通りの制約 × 4通りの d</h2><p>順位を選ぶと条件別の係数と誤差を表示。pは平均関数の係数数。AICcは共通の誤差分散を1係数に含め、共通定数を省略。Δは最小AICcとの差。調整済みR²は3条件をまとめた総平均を基準とする。CVは休憩後の100試行を3条件同時に順に保留し、残る係数を再推定した900点のRMSE。すべての時間はms。</p>"""
    rows=[]
    sections=[]
    for rank,r in enumerate(ranked,1):
        i,j,h,rule=r['key']
        label=[names[i],names[j],'共通' if h else '別々',rule]
        rows.append([f'<a href="#m{rank}">{rank}位</a>',*label,r['p'],f"{r['adj']:.5f}",*[f"{r[x]:.3f}" for x in ('rmse','cv','aicc')],f"{r['aicc']-ranked[0]['aicc']:.2f}"])
        sub=[]
        for z,(a,s,b,c,d,f) in enumerate(r['params']):
            note='休憩項なし' if rules[rule] is not None and d==0 else 'f 識別困難' if d<1e-6 and not h else 'f 上限' if np.isclose(f,5) else ''
            sub.append([conditions[z],f'{a:.2f}',f'{s:.2f}',f'{b:.2f}',f'{c:.6f}',f'{100*d:.3f}',f'{f:.6f}' if np.isfinite(f) else '—',f"{r['rms'][z]:.3f}",f"{r['cv_rms'][z]:.3f}",note])
        sections.append(f'<details id="m{rank}"><summary>{rank}位　a は{label[0]}　｜　a+b は{label[1]}　｜　速度は{label[2]}　｜　d は{rule}</summary>'+table(['条件','a','a+b','b','c','d (%)','f','RMSE','CV RMSE','注意'],sub)+'<a href="#rank">順位表へ</a></details>')
    html+=table(['順位','a','a+b','c, f','d','p','調整済みR²','RMSE','CV RMSE','AICc','ΔAICc'],rows)+'</section>'+''.join(sections)
    html+="""<script>function show(){const el=document.getElementById(location.hash.slice(1));if(el?.tagName==='DETAILS'){el.open=true;el.scrollIntoView()}}addEventListener('hashchange',show);show()</script></html>"""
    assert len(results)==72 and html.count('<details')==72
    path=folder/('M5_d_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.html')
    with path.open('x',encoding='utf-8') as f:
        f.write(html)
    print(path)

if __name__=='__main__':
    report(results)
