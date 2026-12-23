"""Who earned the points: model, harness, pair or luck?   numpy only.
A board is two arrays s, k of shape (models, harnesses, tasks): solved attempts and attempts (k=0: never run).
Everything is built from squares {two models} x {two harnesses} in which all four cells were run on the same tasks."""
import numpy as np

def cells(s,k):
    """points per cell and task, and an unbiased estimate of p(1-p)/k (nan where there was no rerun)"""
    with np.errstate(invalid='ignore',divide='ignore'):
        p=np.where(k>0,s/np.maximum(k,1),np.nan)
        v=np.where(k>1,p*(1-p)/np.maximum(k-1,1),np.nan)
    return p,v

def swaps(s,k,axis,level='points',min_common=2,cover=0.8):
    """All swaps along `axis` (1: harness swap, 0: model swap). One row per swap:
    first, second, n entries, com, obs, luck
      com : mean over ordered pairs of DIFFERENT entries of gain*gain'  (luck cancels, no rerun needed)
      obs : mean squared gain as it is seen                             (contains luck)
      luck: unbiased part of obs that is only luck                      (nan if nobody was rerun)
    level 'points': gain of the whole score; level 'tasks': gain task by task, then averaged over tasks"""
    if axis==0: s=s.transpose(1,0,2); k=k.transpose(1,0,2)
    M,H,T=s.shape; p,v=cells(s,k); have=(k>0); rows=[]
    for h in range(H):
        for g in range(h+1,H):
            both=have[:,h]&have[:,g]; ms=np.where(both.sum(1)>=cover*T)[0]
            if len(ms)<min_common: continue
            tt=both[ms].all(0)
            if tt.sum()<0.5*T: continue
            d=(p[ms,h]-p[ms,g])[:,tt]; vv=(v[ms,h]+v[ms,g])[:,tt]; n=len(ms); nt=int(tt.sum())
            ok=np.isfinite(vv).mean()>0.5                      # luck from the tasks that were rerun, scaled up to all
            mv=np.nanmean(vv) if ok else np.nan
            if level=='points':
                G=d.mean(1); obs=(G**2).mean(); com=(G.sum()**2-(G**2).sum())/(n*(n-1)); luck=mv/nt
            else:
                obs=(d**2).mean(); com=((d.sum(0)**2-(d**2).sum(0))/(n*(n-1))).mean(); luck=mv
            rows.append((h,g,n,com,obs,luck))
    return np.array(rows)

def pool(r,weight='swap'):
    w={'square':r[:,2]*(r[:,2]-1)/2,'swap':np.ones(len(r)),'entry':r[:,2]}[weight]
    ok=np.isfinite(r[:,5]); a=dict(com=float(w@r[:,3]/w.sum()),obs=float(w@r[:,4]/w.sum()),swaps=len(r),squares=float((r[:,2]*(r[:,2]-1)/2).sum()))
    a['luck']=float(w[ok]@r[ok,5]/w[ok].sum()) if ok.sum()>0.5*len(r) else float('nan')
    a['arrival']=a['com']/a['obs']; t=a['obs']-a['luck']; a['reliability']=t/a['obs']; a['portability']=a['com']/t if t>0 else float('nan')
    return a

def account(s,k,weight='swap',level='points'):
    """Shares of the mean squared gap between two entries that differ in model AND harness."""
    h=pool(swaps(s,k,1,level),weight); m=pool(swaps(s,k,0,level),weight)
    luck=(h['luck']+m['luck'])/2; pair=((h['obs']-h['luck']-h['com'])+(m['obs']-m['luck']-m['com']))/2
    tot=h['com']+m['com']+pair+luck
    return dict(model=m['com']/tot,harness=h['com']/tot,pair=pair/tot,luck=luck/tot,total=tot,pair_or_luck=(pair+luck)/tot)

def arrive_J(P,lam,J,runs=1):
    """best multiplier and explained share of the true gain when J other models were tested, `runs` runs each.
    P portability, lam = luck / true squared gain for one run"""
    den=1+(J-1)*P+lam/runs
    return J*P/den, J*P*P/den

def jackknife(f,n):
    full=f(np.ones(n,bool)); vals=[]
    for i in range(n):
        q=np.ones(n,bool); q[i]=False
        try: x=f(q)
        except Exception: x=np.nan
        if np.isfinite(x): vals.append(x)
    vals=np.array(vals); m=len(vals)
    return full, float(np.sqrt((m-1)/m*((vals-vals.mean())**2).sum()))
