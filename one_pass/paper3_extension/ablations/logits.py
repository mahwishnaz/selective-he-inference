"""Evaluate train-fitted affine decoders of the existing polynomial logits.

Constrain only the input domain. The finite cutting-plane LP proposes affine
weights, then rational endpoint/vertex checks certify the actual quantized row.
"""
import sys
import time
import warnings
from fractions import Fraction
import math
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from controls import load, save, Q, R, S

def get_basis(method, w, v, alpha):
    first = w * alpha[:,1]
    second = -w * alpha[:,2]
    bias = v + w @ alpha[:,0]
    if method == "fast10":
        return first, second, bias
    if method == "fast20":
        extra = np.vstack([w[:9]-w[9],np.zeros((1,16))])
        energy = np.zeros_like(extra)
        energy[-1] = 1 / 16
        return np.vstack([first,extra]),np.vstack([second,energy]),np.r_[bias,np.zeros(10)]
    raise ValueError(method)

def choose(F,G,left,right,diff,group):
    low = left.copy()
    high = right.copy()
    split = np.clip(0.,low,high)
    support = np.stack([low,split,high,*[low+ratio*(high-low) for ratio in (.25,.5,.75)]])
    dim = len(F)
    target = np.r_[-group.mean(axis=0),np.ones(16)]
    intervals = [(-3,3)]*dim+[(None,None)]*16
    for _ in range(4):
        points = support.reshape(-1,1)
        units = np.tile(np.arange(16),len(support))
        matrix = np.column_stack([points * F.T[units] - points**2 * G.T[units], -np.eye(16)[units]])
        rhs = np.maximum(points[:,0],0) * diff[units]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",OptimizeWarning)
            result = linprog(target,A_ub=matrix,b_ub=rhs,bounds=intervals,method="highs",
                             options={"threads":1})
        if not result.success:
            raise ArithmeticError(result.message)
        p = result.x[:dim]
        a, k = p @ F, p @ G
        roots = np.vstack([a,a-diff]) / (2*np.where(k>0,k,1.0))
        negative = np.clip(roots[0],low,split)
        positive = np.clip(roots[1],split,high)
        extra = np.stack([negative,positive])
        gap = a * extra - k * extra**2 - diff*np.maximum(extra,0)-result.x[dim:]
        if gap.max()<1e-8:
            break
        support = np.vstack([support,extra])
    return p

def iq(x,scale):
    assert (np.rint(x*scale)==x*scale).all()
    return np.rint(x*scale).astype(np.int64).astype(object)

def offsets(P,F,G,constant,diffs,bias,left,right):
    M = R*S
    first,second = P @ iq(F,S), P @ iq(G,S)
    diff = iq(diffs,M)
    init = iq(bias,M) - P @ iq(constant,S)
    lo,hi = iq(left,Q),iq(right,Q)
    split = np.maximum(lo,np.minimum(hi,0))
    penalties = []
    for values in (lo,split,hi):
        raw = first*values*Q - second*values**2 - diff*np.maximum(values,0)*Q
        penalties.append(-((-raw)//(Q**2*R)))
    for deriv,lower,upper in ((first,lo,split),(first-diff,split,hi)):
        valid = (second > 0) & (deriv*Q>=2*second*lower) & (deriv*Q<=2*second*upper)
        penalty = -((-deriv**2)//(4*np.where(valid,second,1)*R))
        penalties.append(np.where(valid,penalty,penalties[0]))
    off = init//R-np.maximum.reduce(penalties).sum(axis=1)
    assert max(abs(off))<2**60
    return off

def run(dataset,seed,method):
    start = time.monotonic()
    z, u, oracle, W, v, clusters, left, right, alpha = load(dataset, seed)
    F,G,constant=get_basis(method,W,v,alpha)
    inputs=z @ F.T-z**2 @ G.T
    by_class=[inputs[oracle==cand] for cand in range(10)]
    ii,jj=np.where(~np.eye(10,dtype=bool))
    Z=iq(u,Q)
    exact=(Z @ iq(F,S).T)*Q - (Z**2 @ iq(G,S).T)+iq(constant,S)*Q**2
    truth=(np.maximum(Z,0)@iq(W,Q).T+iq(v,Q)*Q)*(R*S)
    limits=truth[:,ii]-truth[:,jj]
    best=None
    rows=[]
    for layer in range(10):
        if layer==0:
            P=np.eye(len(F))[ii]-np.eye(len(F))[jj]
        else:
            proposed=[]
            for cand,rival in zip(ii,jj):
                group=by_class[cand]
                if layer>1:
                    group=group[clusters[cand]==layer-2]
                proposed.append(choose(F,G,left,right,W[cand]-W[rival],group))
            P=np.vstack(proposed)
        P=np.rint(P*R).astype(np.int64).astype(object)
        off=offsets(P,F,G,constant,W[ii]-W[jj],v[ii]-v[jj],left,right)
        lower=exact @ P.T + off*R*Q**2
        assert (lower<=limits).all()
        lower-=np.abs(P).sum(axis=1)*(S*Q**2//65536)
        best=lower if best is None else np.maximum(lower,best)
        scores=best.reshape(len(Z),10,9).min(axis=2)
        sel=scores.max(axis=1)>0
        wrong=(scores.argmax(axis=1)[sel]!=truth.argmax(axis=1)[sel]).sum()
        assert wrong==0
        rows.append(dict(dataset=dataset,seed=seed,method=method,scalar_outputs=len(F),witnesses=layer+1,
                         val_n=len(Z),certified=int(sel.sum()),disagreements=int(wrong),solver_not_success=0,
                         elapsed=round(time.monotonic()-start,2)))
    save(dataset,seed,method,rows)

if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
