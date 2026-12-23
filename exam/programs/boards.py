"""Loaders: every public board becomes (s,k,models,harnesses,tasks). Paths are arguments; files are only read."""
import json,re
import numpy as np
def build(rows):
    """rows: (model, harness, task, solved, attempts)"""
    ms=sorted({r[0] for r in rows}); hs=sorted({r[1] for r in rows}); ts=sorted({r[2] for r in rows})
    mi={x:i for i,x in enumerate(ms)}; hi={x:i for i,x in enumerate(hs)}; ti={x:i for i,x in enumerate(ts)}
    s=np.zeros((len(ms),len(hs),len(ts))); k=np.zeros_like(s)
    for m,h,t,a,b in rows: s[mi[m],hi[h],ti[t]]+=a; k[mi[m],hi[h],ti[t]]+=b
    return s,k,ms,hs,ts
def tb2(path,drop_multi=True):
    rows=[]; seen={}
    for l in open(path):
        x=json.loads(l); md=x['metadata']; m=md['model'].strip(); h=re.sub(r'[\s_-]+','',md['agent'].strip().lower())
        if drop_multi and (m.lower()=='multiple' or ',' in m): continue
        seen[(m,h)]=seen.get((m,h),0)+1
        if seen[(m,h)]>1: continue            # rows are in rank order; a second submission of the same pair is kept apart
        for t,r in x['responses'].items():
            if r['trials']>0: rows.append((m,h,t,r['successes'],r['trials']))
    return build(rows)+({c:n for c,n in seen.items() if n>1},)
