"""Small NumPy MLP training and polynomial fitting, deliberately separate from proofs."""
from __future__ import annotations

import time
import math
from pathlib import Path
import numpy as np

from .exact import F, fs, save_json
from .model import Model, Profile
from .data import load_role


def float_weights(model):
    return [np.array(a, dtype=np.float64) for a in [model.w1, model.b1, model.w2, model.b2]]


def reference_float(model, x):
    w1,b1,w2,b2 = float_weights(model)
    return np.maximum(0, np.asarray(x, dtype=np.float64) @ w1.T + b1) @ w2.T + b2


def polynomial_float(model, profile, x):
    w1,b1,w2,b2 = float_weights(model)
    z = np.asarray(x, dtype=np.float64) @ w1.T + b1
    h = np.empty_like(z)
    for t, coefficients in enumerate(profile.coefficients):
        h[:,t] = np.polynomial.polynomial.polyval(z[:,t], np.array(coefficients, dtype=float))
    return h @ w2.T + b2


def train_mlp(dataset_dir, output_dir, hidden=16, epochs=200, batch_size=128, learning_rate=0.01,
              l2=1e-4, seed=7, weight_bits=16):
    if any(type(v) is not int for v in (hidden,epochs,batch_size,seed,weight_bits)):
        raise ValueError("Architecture, iteration counts, seed, and weight_bits must be integers")
    if hidden < 1 or epochs < 1 or batch_size < 1 or seed < 0 or not (0 <= weight_bits <= 40):
        raise ValueError("Invalid model/training configuration")
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (learning_rate,l2)) or learning_rate <= 0 or l2 < 0:
        raise ValueError("Learning rate must be positive and L2 nonnegative")
    x,y,meta = load_role(dataset_dir,"train")
    d, k = x.shape[1], len(meta["class_labels"])
    rng=np.random.default_rng(seed)
    parameters=[rng.normal(0,np.sqrt(2/d),(d,hidden)), np.zeros(hidden),
                rng.normal(0,np.sqrt(1/hidden),(hidden,k)), np.zeros(k)]
    moments=[np.zeros_like(p) for p in parameters]; variances=[np.zeros_like(p) for p in parameters]
    history=[]; step=0; start=time.perf_counter()
    for epoch in range(epochs):
        order=rng.permutation(len(x)); total=0.0
        for offset in range(0,len(x),batch_size):
            ids=order[offset:offset+batch_size]; xb=x[ids]; yb=y[ids]
            w1,b1,w2,b2=parameters
            z=xb @ w1+b1; h=np.maximum(z,0); logits=h @ w2+b2
            shifted=logits-logits.max(axis=1,keepdims=True)
            exp=np.exp(shifted); probability=exp/exp.sum(axis=1,keepdims=True)
            loss=np.log(exp.sum(axis=1))-shifted[np.arange(len(ids)),yb]
            total+=float(loss.sum())
            dl=probability.copy(); dl[np.arange(len(ids)),yb]-=1; dl/=len(ids)
            dh=(dl @ w2.T)*(z>0)
            gradients=[xb.T @ dh+l2*w1,dh.sum(axis=0),h.T @ dl+l2*w2,dl.sum(axis=0)]
            step+=1
            # Fixed schedule, no validation/test feedback in the training loop.
            rate=learning_rate/(1+0.01*epoch)
            for j,(p,g) in enumerate(zip(parameters,gradients)):
                moments[j]*=.9; moments[j]+=.1*g
                variances[j]*=.999; variances[j]+=.001*g*g
                p-=rate*(moments[j]/(1-.9**step))/(np.sqrt(variances[j]/(1-.999**step))+1e-8)
        if epoch==0 or (epoch+1)%10==0 or epoch==epochs-1:
            history.append({"epoch":epoch+1,"train_cross_entropy":total/len(x)})
    if not all(np.isfinite(p).all() for p in parameters):
        raise RuntimeError("Training produced nonfinite weights")
    quantum=2.0**weight_bits
    frozen=[np.rint(p*quantum)/quantum for p in parameters]
    w1,b1,w2,b2=frozen
    model=Model(w1.T.tolist(),b1.tolist(),w2.T.tolist(),b2.tolist(),meta["lower"],meta["upper"],
                class_labels=meta["class_labels"],preprocess_id=meta["preprocess_id"],name=f'{meta["name"]}-mlp-{hidden}-seed{seed}')
    metrics={}
    # Test is deliberately absent here. It is evaluated only by an explicit later command.
    for role in ["train","dev","val"]:
        xr,yr,_=load_role(dataset_dir,role)
        metrics[role]={"n":len(yr),"floating_reference_accuracy":float(np.mean(np.argmax(reference_float(model,xr),axis=1)==yr))}
    report={"schema":"selective-he/training-v1","model_id":model.model_id,
            "dataset":meta["name"],"configuration":{"hidden":hidden,"epochs":epochs,"batch_size":batch_size,
            "learning_rate":learning_rate,"l2":l2,"seed":seed,"weight_bits":weight_bits},
            "seconds":time.perf_counter()-start,"history":history,"metrics":metrics,
            "reference_semantics":"frozen quantized dyadic weights interpreted as exact reals; metrics above use NumPy arithmetic",
            "test_used":False,"numpy_version":np.__version__}
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    save_json(output_dir/"model.json",model.to_dict());save_json(output_dir/"training.json",report)
    return model,report


def affine_ranges(model):
    lo=[];hi=[]
    for row,b in zip(model.w1,model.b1):
        lo.append(b+sum(w*(l if w>=0 else u) for w,l,u in zip(row,model.lower,model.upper)))
        hi.append(b+sum(w*(u if w>=0 else l) for w,l,u in zip(row,model.lower,model.upper)))
    return lo,hi


def fit_profile(model, degree=2, eta="1/65536", coefficient_bits=24, grid_points=257,
                name="fast", execution_evidence="ASSUMED"):
    """Fit on a grid; the fit is HEURISTIC. verify_box supplies the whole-box proof later."""
    if any(type(v) is not int for v in (degree,coefficient_bits,grid_points)):
        raise ValueError("Degree, coefficient_bits, and grid_points must be integers")
    if degree<1 or degree>12 or coefficient_bits<1 or coefficient_bits>48 or grid_points<=degree:
        raise ValueError("Invalid polynomial fitting configuration")
    lo,hi=affine_ranges(model);coefficients=[];info=[]
    for lower,upper in zip(lo,hi):
        if upper<=0:
            c=np.zeros(degree+1)
        elif lower>=0:
            c=np.zeros(degree+1);c[1]=1.0
        elif lower==upper:
            c=np.zeros(degree+1);c[0]=max(0,float(lower))
        else:
            grid=np.linspace(float(lower),float(upper),grid_points)
            approximation=np.polynomial.Chebyshev.fit(grid,np.maximum(grid,0),deg=degree,domain=[float(lower),float(upper)])
            c=approximation.convert(kind=np.polynomial.Polynomial).coef
            c=np.pad(c,(0,degree+1-len(c)))
        c=np.rint(c*(2.0**coefficient_bits))/(2.0**coefficient_bits)
        if not np.isfinite(c).all():raise RuntimeError("Nonfinite fitted coefficient")
        coefficients.append(c.tolist());info.append({"lower":fs(lower),"upper":fs(upper)})
    profile=Profile(model.model_id,coefficients,eta,name=name,execution_evidence=execution_evidence,
                    execution_model_id="not-instantiated-circuit-noise-model")
    report={"profile_id":profile.profile_id,"model_id":model.model_id,"degree":degree,"eta":fs(F(eta)),
            "coefficient_bits":coefficient_bits,"grid_points":grid_points,"fit_method":"Chebyshev least-squares then power conversion and dyadic coefficient freezing",
            "fitting_is_not_certification":True,"preactivation_intervals":info}
    return profile,report


def make_toy():
    """Document0-shaped one-dimensional reference; -0.2 is the exact stored binary64 value."""
    model=Model([[1]],[0],[[2],[1]],[-0.2,0],[-1],[1],class_labels=["0","1"],name="relu-quadratic-toy")
    fast=Profile(model.model_id,[[0.25,0.5,0.25]],"1/65536",name="fast-degree2",
                 execution_evidence="ASSUMED",execution_model_id="synthetic-or-uninstantiated-HE")
    precise,report=fit_profile(model,degree=6,eta="1/1048576",name="precise-degree6")
    return model,fast,precise
