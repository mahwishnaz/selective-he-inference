"""Fixed-reference paired equal-output and equal-rule assessments. No HE."""
import argparse, csv, hashlib, json, os, struct, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np

def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def classify(edge,ref):
    # Strict direct comparisons; diagonal has value zero, is excluded.
    ok=(edge>0).sum(2)==6
    assert (ok.sum(1)<=1).all()
    result=np.where(ok.any(1),ok.argmax(1),-1)
    assert ((result==-1)|(result==ref)).all()
    return result


def gate(scores,pairs,ref,ff,scale,closure=False):
    # Scores are arbitrary-precision integers. -INF safely dominates all
    # finite paths on these 7 vertices (there are no positive cycles).
    neg=-(1<<200)
    edge=np.full((len(ref),7,7),neg,dtype=object)
    for i in range(7):edge[:,i,i]=0
    assert np.max(np.abs(scores))<1<<160
    for k,(i,j) in enumerate(pairs):
        edge[:,i,j]=np.maximum(edge[:,i,j],scores[:,k])
    assert (edge*Q2 <= (ff[:,:,None]-ff[:,None,:])*scale).all()
    y=classify(edge,ref)
    if not closure:return y,y
    for k in range(7):
        edge=np.maximum(edge,edge[:,:,k,None]+edge[:,None,k,:])
    assert (edge*Q2 <= (ff[:,:,None]-ff[:,None,:])*scale).all()
    yc=classify(edge,ref)
    assert np.all((y==-1)|(y==yc))
    return y,yc


Q=2**24
Q2=Q**2
R=2**16
def run(config):
    src,data,models,out,width,seed=config
    sys.path.insert(0,str(src.resolve()))
    from beans import read
    from sparse import sparse_model
    from rank import compile_basis,iq
    X,_,Xd,_,mu,sd=read(data)
    path=models/f'drybean-h{width}-seed{seed}.npz'
    with np.load(path,allow_pickle=False) as model:
        W1,b1,W,v=(model[k] for k in ('W1','b1','W','v'))
        assert np.array_equal(model['mu'],mu) and np.array_equal(model['sd'],sd)
    z=X@W1.T+b1
    t=(z.clip(min=0)@W.T+v).argmax(1)
    zd=Xd@W1.T+b1
    Z=iq(zd,Q)
    assert (Z*256==iq(Xd,256)@iq(W1,Q).T+iq(b1,Q)*256).all()
    ff=np.maximum(Z,0)@iq(W,Q).T+iq(v,Q)*Q
    ref=ff.argmax(1)
    assert (np.sum(ff==ff.max(1)[:,None],axis=1)==1).all()
    items=sparse_model(z,t,W,v)[:512]
    head,pair,piv,other,N,penalty,info=compile_basis(W1,b1,items)
    r=len(piv)
    assert r==width+16
    n=min(len(other),(131072-16-r)//(4*r+9))
    order=np.r_[piv,other[:n]]
    assert len(order)==(478 if width==64 else len(items))
    S=1<<info['qbits']
    ids=np.array([7*i+j for i,j in pair[order]],dtype=np.uint8)
    decoder=struct.pack('<4sHHHHI',b'RDB1',r,n,info['qbits'],width,65536)+ids.tobytes()+N[:n].astype('<i4').tobytes()+penalty[:n].astype('<i8').tobytes()
    assert len(decoder)<=131072
    if width==64 and (src/f'he/dry{seed}.bin').exists():
        assert decoder==(src/f'he/dry{seed}.bin').read_bytes()
    A,B,c=head
    # Exact Q72 direct response; round to Q24, subtract eta plus one unit.
    e=(Z@iq(A,Q).T)*Q-(Z*Z)@iq(B,Q).T+iq(c,Q)*Q2
    fixed=(e+Q2//2)//Q2
    assert (np.abs(fixed*Q2-e)<=Q2//2).all()
    direct=fixed-Q//65536-1
    factor=S*R
    decoded=(fixed[:,piv]@N[:n].astype(object).T)*R-penalty[:n].astype(object)*S
    graded=np.column_stack([direct[:,piv]*factor,decoded])
    results={}
    for budget in [32,42,48,80]:
        iii=np.arange(budget)
        results[f'prefix{budget}']=(budget,iii,*gate(direct[:,iii],pair[iii],ref,ff,Q,True))
    results['pivots']=(r,piv,*gate(direct[:,piv],pair[piv],ref,ff,Q,True))
    results['same_direct']=(len(order),order,*gate(direct[:,order],pair[order],ref,ff,Q,True))
    results['rank']=(r,order,*gate(graded,pair[order],ref,ff,Q*factor,True))
    # Retain exact per-row labels and rule indices for reproducible paired counts.
    record={'ref':ref.astype(np.int8),'pivot_indices':piv,'deployed_indices':order,'pairs':pair}
    bench=results['rank'][2]
    # Paired counts compare every label or abstention, not just totals.
    if (src/f'results/rank{width}_{seed}.csv').exists():
        with (src/f'results/rank{width}_{seed}.csv').open() as stream:
            old=next(a for a in csv.DictReader(stream) if int(a['cap'])==131072)
            assert int(old['accepted'])==np.sum(bench>=0) and int(old['witnesses'])==len(order)
    rows=[]
    for name,(count,indices,pred,closure) in results.items():
        record[name]=pred.astype(np.int8)
        record[name+'_path']=closure.astype(np.int8)
        pairs=len(np.unique(pair[indices],axis=0))
        rows.append(dict(width=width,seed=seed,method=name,outputs=count,ordered_pairs=pairs,rules=len(indices),n=len(ref),yes=int(np.sum(pred>=0)),
                         yes_path=int(np.sum(closure>=0)),wrong=int(np.sum((pred>=0)&(pred!=ref))),
                         rank_only=int(np.sum((pred<0)&(bench>=0))),comparator_only=int(np.sum((pred>=0)&(bench<0))),
                         changed_vs_rank=int(np.sum(pred!=bench)),path_changed_vs_rank=int(np.sum(closure!=results['rank'][3])),
                         decoder_bytes=len(decoder) if name=='rank' else len(indices),
                         model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         decoder_sha256=hashlib.sha256(decoder).hexdigest() if name=='rank' else ''))
    np.savez_compressed(out/f'paired{width}_{seed}.npz',**record)
    print(width,seed,[(d['method'],d['yes'],d['yes_path']) for d in rows],flush=True)
    return rows


def summary(rows):
    agg=[]
    for width in (16,32,64):
        methods=defaultdict(list)
        for row in rows:
            if row['width']==width:methods[row['method']].append(row)
        for name,part in methods.items():
            d={k:sum(a[k] for a in part) for k in ['n','yes','yes_path','rank_only','comparator_only','changed_vs_rank','path_changed_vs_rank','wrong']}
            rg=lambda k: '/'.join(str(a[k]) for a in part)
            agg.append(dict(width=width,method=name,outputs=rg('outputs'),rules=rg('rules'),ordered_pairs=rg('ordered_pairs'),**d,coverage_pct=round(100*d['yes']/d['n'],4),path_pct=round(100*d['yes_path']/d['n'],4)))
    return agg


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without Python -O.')
    p=argparse.ArgumentParser()
    for field in ['src','models','data','out']:p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--widths',type=int,nargs='+',default=[16,32,64])
    p.add_argument('--seeds',type=int,nargs='+',default=[7,8,9])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    configs=[(a.src,a.data,a.models,a.out,w,s) for w in a.widths for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:rows=sum(pool.map(run,configs),[])
    write(a.out/'seeds.csv',rows)
    write(a.out/'coverage.csv',summary(rows))
