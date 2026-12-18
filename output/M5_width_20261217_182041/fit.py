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
    if rule=="幅係数推定":
        free[v+4:v+6]=False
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
        d=x[v+3]*ratio if rule=="幅係数推定" else x[v+3:v+6]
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
        if rule=="幅係数推定":
            J[:,:,v+3]=B*R*ratio[:,None]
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

ratio=np.array([1.,1.,.5])
rules['幅係数推定']=None
print('使用コア数 1')
y,_=observations()
models=[evaluate(y,(0,0,0,key)) for key in ['条件別推定','幅に比例','幅係数推定']]
for m in models:
    print(m['key'],m['p'],m['rmse'],m['aicc'],m['cv'],m['params'][:,4:],m['rms'])
q=models[2]['params'][0,4]
assert models[2]['p']==13
profile=[]
for v in sorted(set([.1,.2,.25,.3,.32,.33,.34,.35,.36,.37,.38,.39,.4,.45,.5,.6,q])):
    rules['固定']=v*ratio
    pred,par,p=fit(y,(0,0,0,'固定'),n>0)
    mse=np.mean(((pred-y)*1000)**2)
    K=p+1
    score=y.size*np.log(mse)+2*K*y.size/(y.size-K-1)
    profile.append([v,v/2,score,np.sqrt(mse)])
    print(v,score)
assert np.isclose(min(v[3] for v in profile),models[2]['rmse'],atol=1e-6,rtol=0)
