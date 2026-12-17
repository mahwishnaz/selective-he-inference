"""Owner-only certificate diagnostics for Dry Bean development rows.

Uses original split, frozen model files, Q16 witnesses and eta=2^-16. The point
hhat is the ideal dyadic h, not an actual CKKS decryption. Solver output is a
candidate only; all decisions are checked in integer arithmetic.
"""
import argparse, csv, gzip, hashlib, json, sys, time, zipfile
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy import sparse

Q, R, T = 2**24, 2**16, 2**38
ETA = 2**-16
SHA = '0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f'


def dev_only(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("wrong UCI archive")
    n=13611
    ids=set(np.random.default_rng(20261215).permutation(n)[int(.7*n):int(.7*n)+int(.15*n)])
    rows=[]
    with zipfile.ZipFile(path) as f, f.open('DryBeanDataset/Dry_Bean_Dataset.arff') as stream:
        for line in stream:
            if line.strip().lower()==b'@data': break
        i=0
        for line in stream:
            if not line.strip(): continue
            if i in ids:
                rows.append([float(v) for v in line.decode('ascii').strip().split(',')[:16]])
            i+=1
    assert i==n and len(rows)==2041
    return np.array(rows)


def qi(x):
    x=x*Q
    assert (np.rint(x)==x).all() and np.max(abs(x))<2**62
    return x.astype(np.int64).astype(object)


class Check:
    def __init__(self, path, dev):
        with np.load(path, allow_pickle=False) as a:
            x=np.rint(np.clip((dev-a['mu'])/a['sd'],-4,4)*256)/256
            # Exact dyadic reference, preactivations and ideal features.
            n=qi(x)@qi(a['W1']).T
            assert (n%Q==0).all()
            z=n//Q+qi(a['b1'])
            self.F,self.G=qi(a['F']),qi(a['G'])
            self.W,self.v=qi(a['W']),qi(a['v'])
            self.f=np.maximum(z,0)@self.W.T + self.v*Q
            self.H=Q*(z@self.F.T)-(z*z)@self.G.T
            self.P=a['P_q16'].astype(object)
            self.off=a['off_q40'].astype(object)
        self.ii,self.jj=np.where(~np.eye(len(self.W),dtype=bool))
        assert self.P.shape==(10,42,14)
        self.truth=self.f.argmax(1)
        assert (np.sum(self.f==self.f.max(1)[:,None],axis=1)==1).all()
        self.failures={}
        for i in range(len(self.W)):
            ix=np.where(self.truth==i)[0]
            pairs=np.where(self.ii==i)[0]
            for pair in pairs:
                P=self.P[:,pair]
                off=self.off[:,pair]
                # Verify original bank before relying on its accepted results.
                a=P@self.F; k=P@self.G
                c,d=self.gap(pair)
                assert (k>0).all()
                mag=np.maximum(0,np.maximum(-a,a-d*R))
                assert (off==c*R-((mag*mag+4*k-1)//(4*k)).sum(1)).all()
                scores=self.H[ix]@P.T+off*Q**2-(Q**3//R)*np.abs(P).sum(1)
                for row,which in zip(ix[scores.max(1)<=0],scores.argmax(1)[scores.max(1)<=0]):
                    self.failures.setdefault(int(row),{})[int(pair)]=int(which)

    def gap(self,pair):
        i,j=self.ii[pair],self.jj[pair]
        return self.v[i]-self.v[j], self.W[i]-self.W[j]

    def lower(self,row,pair,p,box=3):
        assert len(p)==14 and all(type(v)==int and abs(v)<=box*R for v in p)
        P=np.array(p,dtype=object)
        c,d=self.gap(pair)
        a=P@self.F; k=P@self.G
        if not (k>0).all(): return None
        mag=np.maximum(0,np.maximum(-a,a-d*R))
        off=c*R-((mag*mag+4*k-1)//(4*k)).sum()
        if abs(off)>=2**63: return None
        val=P@self.H[row]+off*Q**2-(Q**3//R)*np.abs(P).sum()
        assert val <= (self.f[row,self.ii[pair]]-self.f[row,self.jj[pair]])*Q*R
        return val

    def upper(self,row,pair,pseudo):
        # u,r have denominator T; q has denominator T^2. The same r handles
        # both signs of d: |u| <= r <= sqrt(q). For d>=0 use ReLU(u);
        # for d<0 mix +sqrt(q),-sqrt(q) with mean u to upper bound.
        assert len(pseudo)==3 and all(len(b)==self.F.shape[1] for b in pseudo)
        assert all(type(n)==int for b in pseudo for n in b)
        u,q,r=[np.array(b,dtype=object) for b in pseudo]
        if not ((np.abs(u)<=r).all() and (r*r<=q).all()):return None
        err=T*(self.F@u)-self.G@q-self.H[row]*(T//Q)**2
        if np.max(np.abs(err))>T*T*Q//R:return None
        c,d=self.gap(pair)
        val=2*c*T+d@(u+r)
        return val

    def check(self,row,pair,record):
        assert pair in self.failures[row]
        s=record['status']
        if s=='rescue':
            v=self.lower(row,pair,record['p'])
            assert v is not None and v>0
        elif s=='blocked':
            v=self.upper(row,pair,record['moments'])
            assert v is not None and v<=0
        else: assert s=='unknown'
        return s


class Engine:
    def __init__(self,check):
        import clarabel as cl
        self.ck=check
        self.F=check.F.astype(float)/Q
        self.G=check.G.astype(float)/Q
        self.h=check.H.astype(float)/(Q**3)
        m,n=self.F.shape
        self.n=n
        # Minimize d·(u+r)/2; |u|<=r, q>=r^2. Force h alignment at center;
        # the integer checker after rounding allows at most eta mismatch.
        Z=sparse.csc_matrix((n,n)); I=sparse.eye(n,format='csc')
        B=sparse.hstack([self.F,-self.G,sparse.csc_matrix((m,n))])
        J=sparse.bmat([[I,Z,-I],[-I,Z,-I]])
        K=sparse.bmat([[Z,-I,Z],[Z,Z,-2*I],[Z,I,Z]],format='csr')
        K=K[np.arange(3*n).reshape(3,n).T.ravel()]
        A=sparse.vstack([B,J,K],format='csc')
        self.b=np.r_[np.zeros(m+2*n),np.tile([1.,0.,1.],n)]
        cones=[cl.ZeroConeT(m),cl.NonnegativeConeT(2*n)]+[cl.SecondOrderConeT(3) for _ in range(n)]
        settings=cl.DefaultSettings()
        settings.verbose=False
        settings.max_threads=1
        self.solver=cl.DefaultSolver(sparse.csc_matrix((3*n,3*n)),np.zeros(3*n),A,self.b,cones,settings)
        self.constraints=LinearConstraint(self.G.T,1.e-4,np.inf)

    def solve(self,row,pair,best):
        c,d=self.ck.gap(pair)
        d=d.astype(float)/Q
        y=self.h[row]
        n=self.n
        self.b[:len(y)]=y
        self.solver.update(q=np.r_[d*.5,np.zeros(n),d*.5],b=self.b)
        result=self.solver.solve()
        x=np.asarray(result.x)
        if np.isfinite(x).all():
            u=[round(v*T) for v in x[:n]]
            r=[max(abs(a),round(v*T)) for v,a in zip(x[2*n:],u)]
            q=[max(a*a,round(v*T*T)) for v,a in zip(x[n:2*n],r)]
            candidate=[u,q,r]
            val=self.ck.upper(row,pair,candidate)
            if val is not None and val<=0:
                return dict(status='blocked',moments=candidate)
        def objective(p):
            a=p@self.F
            k=p@self.G
            # First-order extension of denominator when iterates leave domain.
            g=np.maximum(1.e-7,k)
            r=np.maximum(0,np.maximum(-a,a-d))
            t=r/(2*g)
            sign=np.where(-a>a-d,-1.,1.)
            loss=r@t*.5 - p@y + ETA*np.abs(p).sum()
            grad=self.F@(sign*t)-self.G@(t*t)-y+ETA*np.sign(p)
            return loss,grad
        starts=[self.ck.P[best,pair].astype(float)/R,-np.asarray(result.z[:len(y)])]
        for idx,p0 in enumerate(starts):
            if not np.isfinite(p0).all():continue
            p0=np.clip(p0,-3,3)
            opt=minimize(objective,p0,method='SLSQP',jac=True,bounds=[(-3,3)]*len(p0),constraints=self.constraints,options={'maxiter':180,'ftol':1e-9})
            for p in [opt.x,p0]:
                if not np.isfinite(p).all():continue
                pq=[round(t*R) for t in np.clip(p,-3,3)]
                value=self.ck.lower(row,pair,pq)
                if value is not None and value>0:
                    return dict(status='rescue',p=pq,source='SLSQP' if p is opt.x else 'dual')
        return dict(status='unknown')


def run(args):
    base,data,out,width,seed,verify=args
    stem=f'drybean-h{width}-seed{seed}'
    path=base/(stem+'.npz')
    audit=out/(stem+'.jsonl.gz')
    start=time.monotonic()
    ck=Check(path,dev_only(data))
    if not verify:
        engine=Engine(ck)
        with gzip.open(audit,'wt') as f:
            for row,items in sorted(ck.failures.items()):
                for pair,best in items.items():
                    record=engine.solve(row,pair,best)
                    ck.check(row,pair,record)
                    print(json.dumps(dict(row=row,pair=pair,**record),separators=(',',':')),file=f)
    rows={}; pairs=Counter()
    with gzip.open(audit,'rt') as f:
        for line in f:
            rec=json.loads(line)
            row,pair=rec['row'],rec['pair']
            status=ck.check(row,pair,rec)
            assert pair not in rows.setdefault(row,{})
            rows[row][pair]=status; pairs[status]+=1
    assert rows.keys()==ck.failures.keys()
    counts=Counter()
    for row,items in rows.items():
        assert items.keys()==ck.failures[row].keys()
        states=set(items.values())
        if 'blocked' in states: counts['blocked']+=1
        elif 'unknown' in states: counts['unknown']+=1
        else: counts['rescue']+=1
    info=dict(width=width,seed=seed,n=len(ck.H),bank=len(ck.H)-len(rows),failed=len(rows),**{s:counts[s] for s in ('rescue','blocked','unknown')},**{s+'_pairs':pairs[s] for s in ('rescue','blocked','unknown')},model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(stem,info,f'{time.monotonic()-start:.2f} s',flush=True)
    return info


if __name__=='__main__':
    if not __debug__: raise RuntimeError("Assertions required for certificate checking")
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--widths',type=int,nargs='+',default=[16,32,64])
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,8,9])
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(args.models,args.data,args.out,w,s,args.verify) for w in args.widths for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(run,jobs))
    target=args.out/('verified.csv' if args.verify else 'summary.csv')
    with open(target,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)
