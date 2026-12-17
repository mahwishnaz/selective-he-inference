"""Resolve rows left open by oracle.py; distinguish unrestricted and box-constrained witnesses."""
import argparse, gzip, json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import sparse
from oracle import Q,R,T,Check,Engine,dev_only

def box_check(ck,row,pair,moments):
    u,q,r=[np.array(b,dtype=object) for b in moments]
    assert all(type(v)==int for b in moments for v in b)
    assert (np.abs(u)<=r).all() and (q>=r*r).all()
    c,d=ck.gap(pair)
    err=T*(ck.F@u)-ck.G@q-ck.H[row]*(T//Q)**2
    # Any |p|<=3 pays at most 3*sum_j(max(0, |residual_j|-eta))
    # over the mismatch-free upper bound.
    excess=np.maximum(0,np.abs(err)-(T*T*Q//R)).sum()
    return (2*c*T+d@(u+r))*T+6*excess

def box_solve(ck,row,pair):
    import clarabel as cl
    F=ck.F.astype(float)/Q
    G=ck.G.astype(float)/Q
    m,n=F.shape
    y=ck.H[row].astype(float)/(Q**3)
    c,d=ck.gap(pair)
    d=d.astype(float)/Q
    Z=sparse.csc_matrix((n,n)); I=sparse.eye(n,format='csc')
    B=sparse.hstack([F,-G,sparse.csc_matrix((m,n))])
    J=sparse.bmat([[I,Z,-I],[-I,Z,-I]])
    K=sparse.bmat([[Z,-I,Z],[Z,Z,-2*I],[Z,I,Z]],format='csr')
    K=K[np.arange(3*n).reshape(3,n).T.ravel()]
    A=sparse.bmat([[B,-sparse.eye(m)],[-B,-sparse.eye(m)],[sparse.vstack([J,K]),sparse.csc_matrix((5*n,m))]],format='csc')
    b=np.r_[y,-y,np.zeros(2*n),np.tile([1.,0.,1.],n)]
    cones=[cl.NonnegativeConeT(2*m+2*n)]+[cl.SecondOrderConeT(3) for _ in range(n)]
    settings=cl.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    sol=cl.DefaultSolver(sparse.csc_matrix((3*n+m,3*n+m)),np.r_[d*.5,np.zeros(n),d*.5,3*np.ones(m)],A,b,cones,settings).solve()
    x=sol.x
    u=[round(v*T) for v in x[:n]]
    r=[max(abs(a),round(v*T)) for v,a in zip(x[2*n:3*n],u)]
    q=[max(a*a,round(v*T*T)) for v,a in zip(x[n:2*n],r)]
    mom=[u,q,r]
    if box_check(ck,row,pair,mom)<=0:
        return mom,None
    opt=np.asarray(sol.z[m:2*m])-np.asarray(sol.z[:m])
    anchor=ck.P[0,pair].astype(float)/R
    for eps in [0]+[2.**(-j) for j in range(20,0,-1)]:
        p=(1-eps)*opt+eps*anchor
        pq=[round(t*R) for t in np.clip(p,-3,3)]
        v=ck.lower(row,pair,pq)
        if v is not None and v>0:return None,pq
    return None,None

def loose_solve(ck,engine,row,pair):
    c,d=ck.gap(pair)
    n=engine.n
    engine.b[:14]=engine.h[row]
    d=d.astype(float)/Q
    engine.solver.update(q=np.r_[d*.5,np.zeros(n),d*.5],b=engine.b)
    result=engine.solver.solve()
    opt=-np.asarray(result.z[:14])
    anchor=ck.P[0,pair].astype(float)/R
    for eps in [0]+[2.**(-j) for j in range(20,0,-1)]:
        p=(1-eps)*opt+eps*anchor
        pq=[round(t*R) for t in p]
        if max(map(abs,pq))>32*R:continue
        v=ck.lower(row,pair,pq,32)
        if v is not None and v>0: return pq
    return None

def main(args):
    dev=dev_only(args.data)
    records=[]
    for audit in sorted(args.out.glob('drybean-h*-seed*.jsonl.gz')):
        stem=audit.name.split('.')[0]
        grouped={}
        for rec in map(json.loads,gzip.open(audit,'rt')):
            grouped.setdefault(rec['row'],{})[rec['pair']]=rec['status']
        unresolved=[(row,p) for row,g in grouped.items() if 'blocked' not in g.values()
                    for p,status in g.items() if status=='unknown']
        if not unresolved: continue
        ck=Check(args.models/(stem+'.npz'),dev)
        if not args.verify: engine=Engine(ck)
        for row,pair in unresolved:
            d=dict(model=stem,row=row,pair=pair)
            if not args.verify:
                d['box_upper'],d['box_lower']=box_solve(ck,row,pair)
                d['loose_lower']=loose_solve(ck,engine,row,pair)
            else:
                saved=json.loads((args.out/'extension.json').read_text())[len(records)]
                assert all(saved[k]==v for k,v in d.items());d=saved
            up=d['box_upper']; lo=d['loose_lower']
            if d['box_lower']:
                boxlo=ck.lower(row,pair,d['box_lower'])
                assert boxlo is not None and boxlo>0 and up is None
            if up:
                value=box_check(ck,row,pair,up)
                assert value<=0
            if lo:
                val=ck.lower(row,pair,lo,32)
                assert val is not None and val>0
            print(stem,row,pair,'box_upper',value/(2*T*T*Q) if up else ('rescued' if d['box_lower'] else 'unknown'),'loose_lower',val/(R*Q**3) if lo else 'unknown','max_coeff',max(map(abs,lo))/R if lo else None)
            records.append(d)
    if not args.verify:(args.out/'extension.json').write_text(json.dumps(records))
    else: assert len(records)==len(json.loads((args.out/'extension.json').read_text()))
    print('Unresolved rivals analyzed:',len(records))

if __name__=='__main__':
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    main(p.parse_args())
