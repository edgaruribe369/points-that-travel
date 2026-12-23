"""The exam. Input: a feed in the format of FrontierHarness v1.1 (or a simulated one, --sim).
Output: every number that marks.md asks for. No choices are made here after the outcomes are opened."""
import sys,json
import numpy as np
from who import swaps,pool,account,arrive_J,jackknife

def load(path):
    j=json.load(open(path)); C={f:i for i,f in enumerate(j['finished_fields'])}
    M,H,T,A=len(j['models']),len(j['harnesses']),len(j['tasks']),j['attempts']
    X=np.full((M,H,T,A),np.nan); infra=flag=0
    for r in j['finished']:
        o=j['outcomes'][r[C['outcome']]]; m,h,t,a=r[C['model']],r[C['harness']],r[C['task']],r[C['attempt']]-1
        if o=='infra': infra+=1; continue
        ok=(o=='pass')
        if ok and r[C['lookup']]: ok=False; flag+=1          # the site counts a looked-up solution as a failure
        X[m,h,t,a]=ok
    return X,dict(infra=infra,flagged=flag,filled=int(np.isfinite(X).sum()))

def simulate(P0,seed,M=5,H=22,T=62,A=4,sm=0.35,sh2=0.055):
    """a board whose portability is about P0"""
    g=np.random.default_rng(seed); vh=sh2*P0; vp=sh2*(1-P0)
    x=g.normal(0.4,2.2,T)[None,None]+g.normal(0,sm,M)[:,None,None]+g.normal(0,np.sqrt(vh),H)[None,:,None]+g.normal(0,np.sqrt(vp),(M,H))[:,:,None]+g.normal(0,0.7,(M,H,T))
    return (g.random((M,H,T,A))<1/(1+np.exp(-x))[...,None]).astype(float)

def sk(X,at=None):
    Y=X if at is None else X[...,at]
    return np.nansum(Y,-1),np.isfinite(Y).sum(-1).astype(float)

def gains(S):                                   # S (H,) -> all 231 gains
    i,j=np.triu_indices(len(S),1); return S[i]-S[j]

def score(X,at=None):                            # points of each cell, all tasks weigh the same
    s,k=sk(X,at)
    with np.errstate(invalid='ignore',divide='ignore'): return np.nanmean(s/k,-1)

def params(X,at=None):
    """portability, luck/true for ONE run per task, from the models in X only"""
    s,k=sk(X,at); a=pool(swaps(s,k,1)); t=max(a['obs']-a['luck'],1e-12)
    P=float(np.clip(a['com']/t,0,1)); lam=max(a['luck'],0)/t
    return P,lam*k[k>0].mean(),t,a

def exam(X,say=print,draws=200,seed=1,errors=True):
    g=np.random.default_rng(seed); M,H,T,A=X.shape; out={}
    s,k=sk(X); a=pool(swaps(s,k,1)); b=pool(swaps(s,k,0)); at=pool(swaps(s,k,1,'tasks')); bt=pool(swaps(s,k,0,'tasks'))
    out['A1 arrival of a harness gain, points']=a['arrival']; out['portability of harness gains']=a['portability']; out['reliability of a harness gain']=a['reliability']
    out['A2 arrival of a model gap, points']=b['arrival']; out['portability of model gaps']=b['portability']
    out['arrival of harness gain, task by task']=at['arrival']; out['portability of harness gain, task by task']=at['portability']; out['portability of model gap, task by task']=bt['portability']
    out['typical harness gain seen (rms points)']=100*np.sqrt(a['obs']); out['typical harness gain true (rms points)']=100*np.sqrt(max(a['obs']-a['luck'],0)); out['typical model gap true (rms points)']=100*np.sqrt(max(b['obs']-b['luck'],0))
    for lv in ('points','tasks'): out['shares '+lv]=account(s,k,'swap',lv)
    # ---- hidden models
    E=dict(zero=0,full=0,ours=0); per=[]; E1=dict(zero=0,full=0,ours=0); D={'1x4':0,'4x1':0,'zero':0}; perD=[]; pred=[]
    S4=score(X); S1=[score(X,[q]) for q in range(A)]
    for B in range(M):
        o=[m for m in range(M) if m!=B]; P,lam1,t2,_=params(X[o]); J=len(o); y=gains(S4[B]); mg=gains(S4[o].mean(0))
        c,r=arrive_J(P,lam1,J,A); e=[(y**2).mean(),((y-mg)**2).mean(),((y-c*mg)**2).mean()]; per.append(e+[c,P])
        for q,v in zip(('zero','full','ours'),e): E[q]+=v
        c1,r1=arrive_J(P,lam1,1,A)
        for m in o:
            x=gains(S4[m]); E1['zero']+=(y**2).mean(); E1['full']+=((y-x)**2).mean(); E1['ours']+=((y-c1*x)**2).mean()
        # same price: one model four times, or four models once
        cm,rm=arrive_J(P,lam1,J,1); d41=np.mean([((y-cm*gains(S1[q][o].mean(0)))**2).mean() for q in range(A)])
        d14=np.mean([((y-c1*gains(S4[m]))**2).mean() for m in o]); D['1x4']+=d14; D['4x1']+=d41; D['zero']+=(y**2).mean(); perD.append((d14,d41)); pred.append((r1,rm,t2))
    tot=E['zero']; out['A3 error zero : full : ours (four known models)']=[1.0,E['full']/tot,E['ours']/tot]; out['A3 hidden models where ours beats zero, full']=[int(sum(p[2]<p[0] for p in per)),int(sum(p[2]<p[1] for p in per))]; out['A3 multipliers']=[round(p[3],3) for p in per]; out['A3 portability from the four others']=[round(p[4],3) for p in per]
    out['A4 error zero : full : ours (one known model)']=[1.0,E1['full']/E1['zero'],E1['ours']/E1['zero']]
    out['A5 error left, one model x 4 runs']=D['1x4']/D['zero']; out['A5 error left, 4 models x 1 run']=D['4x1']/D['zero']; out['A5 hidden models where 4x1 wins']=int(sum(p[1]<p[0] for p in perD))
    pr=np.array(pred); out['A5 formula: explained share of the true gain 1x4, 4x1']=[float(pr[:,0].mean()),float(pr[:,1].mean())]
    # ---- winner's lead
    lead=arr=0
    for m in range(M):
        w=int(np.argmax(S4[m]))
        for B in range(M):
            if B!=m: lead+=S4[m][w]-S4[m].mean(); arr+=S4[B][w]-S4[B].mean()
    out['A6 share of the winner\'s lead that arrives on the next model']=arr/lead
    # ---- sign agreement between two models
    ag=n=0
    for m in range(M):
        for q in range(m+1,M):
            x,y=gains(S4[m]),gains(S4[q]); u=(x!=0)&(y!=0); ag+=(np.sign(x[u])==np.sign(y[u])).sum(); n+=u.sum()
    out['A7 two models agree which harness is better']=ag/n; out['A7 formula 1/2+arcsin(arrival)/pi']=0.5+np.arcsin(np.clip(a['arrival'],-1,1))/np.pi
    # ---- halves of the attempts
    for lv in ('tasks','points'):
        q=[account(*sk(X,z),'swap',lv) for z in ([0,1],[2,3])]; out['A8 shares '+lv+' attempts 1-2 | 3-4']=[{u:round(v[u],3) for u in ('model','harness','pair','luck')} for v in q]
        out['A8 largest difference '+lv]=max(abs(q[0][u]-q[1][u]) for u in ('model','harness','pair','luck'))
    # ---- shared luck: same attempt number against different attempt number, different cells
    F=X.reshape(M*H,T,A); same=diff=0.0; ns=nd=0
    mu=F-np.nanmean(F,-1,keepdims=True); mu=np.where(np.isfinite(mu),mu,0)     # deviations of an attempt from its own cell and task
    tot_sum=mu.sum(0); cs=((tot_sum**2)-(mu**2).sum(0)); npair=(M*H)*(M*H-1)*T*A; r_same=cs.sum()/npair   # mean product, same number
    out['A9 shared luck of attempts with the same number (share of p(1-p))']=float(r_same*A/(A-1)/max(np.nanmean(np.nanmean(F,-1)*(1-np.nanmean(F,-1)))*A/(A-1),1e-12))
    # ---- 400 random reruns on a one-run board
    s1,k1=sk(X,[0]); full=np.nanmean([X[...,i]!=X[...,j] for i in range(A) for j in range(i+1,A)]); L=[]
    ok=np.argwhere(np.isfinite(X[...,0])&np.isfinite(X[...,1]))
    for _ in range(draws):
        i=ok[g.choice(len(ok),400,replace=False)]; L.append((X[i[:,0],i[:,1],i[:,2],0]!=X[i[:,0],i[:,1],i[:,2],1]).mean())
    L=np.array(L); se=np.sqrt(full*(1-full)/400); out['A10 flips of a rerun, all attempts']=float(full); out['A10 400 random reruns: mean, sd, share within 2 errors']=[float(L.mean()),float(L.std()),float((abs(L-full)<=2*se).mean())]
    # ---- one-run board: ceiling for luck from other people's runs
    Y=X[...,0]; fin=np.isfinite(Y); feats=[]
    def loo(axis_mask):                       # mean of the other cells of the same task that share something
        num=np.zeros_like(Y); den=np.zeros_like(Y); Z=np.where(fin,Y,0)
        if axis_mask=='task': num=Z.sum((0,1))[None,None]-Z; den=fin.sum((0,1))[None,None]-fin
        if axis_mask=='model': num=Z.sum(1)[:,None]-Z; den=fin.sum(1)[:,None]-fin
        if axis_mask=='harness': num=Z.sum(0)[None]-Z; den=fin.sum(0)[None]-fin
        return num/np.maximum(den,1)
    feats=[loo('task'),loo('model'),loo('harness')]
    fold=np.arange(T)%10; err=np.zeros_like(Y)
    for f in range(10):
        tr=np.zeros_like(fin); tr[:,:,fold!=f]=True; tr&=fin; te=np.zeros_like(fin); te[:,:,fold==f]=True; te&=fin
        Atr=np.stack([np.ones(tr.sum())]+[q[tr] for q in feats],1); Ate=np.stack([np.ones(te.sum())]+[q[te] for q in feats],1)
        c=np.linalg.solve(Atr.T@Atr+1e-3*np.eye(4),Atr.T@Y[tr]); err[te]=(Y[te]-np.clip(Ate@c,0,1))**2
    out['A11 ceiling for luck p(1-p) from a one-run board, true value, ratio']=[float(err[fin].mean()),float(full/2),float(err[fin].mean()/(full/2))]
    # ---- price of own tests: tasks of your own that equal four published models (one run per task and harness)
    ns=list(range(4,T+1,2)); curve=np.zeros(len(ns)); eo=0; form=[]; ii,jj=np.triu_indices(H,1)
    for B in range(M):
        o=[m for m in range(M) if m!=B]; P,lam1,t2,_=params(X[o]); c,r=arrive_J(P,lam1,len(o),A)
        y=gains(score(X,[1,2,3])[B]); eo+=((y-c*gains(S4[o].mean(0)))**2).mean()
        d=np.nan_to_num(X[B][ii][:,:,0]-X[B][jj][:,:,0]); sig=np.nanvar(d,axis=1,ddof=1).mean(); form.append((sig/t2,r))
        for u,n in enumerate(ns):
            nv=sig/n; w=t2/(t2+nv)
            for _ in range(12): curve[u]+=((y-w*d[:,g.choice(T,n,replace=False)].mean(1))**2).mean()/12
    hit=[n for n,e in zip(ns,curve) if e<=eo]; q=np.array(form); r=q[:,1].mean(); out['A12 own tasks worth four published models: found, formula']=[float(hit[0]) if hit else 999.0,float(q[:,0].mean()*r/(1-r))]
    # ---- controls
    Z=X.copy()
    for m in range(M): Z[m]=Z[m][g.permutation(H)]
    s0,k0=sk(Z); out['control: arrival with shuffled harness names']=pool(swaps(s0,k0,1))['arrival']
    if not errors: return out
    f=lambda ax: (lambda q:pool(swaps(*(np.compress(q,z,axis=ax) for z in (s,k)),1))['arrival'])
    out['errors of the arrival (leave one out): harness, model, task']=[jackknife(f(1),H)[1],jackknife(f(0),M)[1],jackknife(f(2),T)[1]]
    fp=lambda ax: (lambda q:pool(swaps(*(np.compress(q,z,axis=ax) for z in (s,k)),1))['portability'])
    out['errors of the portability (leave one out): harness, model, task']=[jackknife(fp(1),H)[1],jackknife(fp(0),M)[1],jackknife(fp(2),T)[1]]
    if say:
        for q,v in out.items(): say(f'{q}:',json.dumps(v,default=lambda z:round(float(z),4)) if not isinstance(v,float) else round(v,4))
    return out
if __name__=='__main__':
    if sys.argv[1]=='--sim':
        X=simulate(float(sys.argv[2]),int(sys.argv[3])); exam(X)
    else:
        X,info=load(sys.argv[1]); print('loaded',X.shape,info); exam(X)
