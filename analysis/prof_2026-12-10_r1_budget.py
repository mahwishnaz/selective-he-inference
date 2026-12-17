import json
G='/path/to/selective-he-inference/work/SelectiveHE/runs/guide'
be=json.load(open(G+'/review1/aggregates.json'))['break_even']['b16']
F,P,R=be['F'],be['P'],be['R']
a_val=2/128
s5=json.load(open('/path/to/selective-he-inference/work/SelectiveHE/runs/stage5/stage5_summary.json'))['per_seed']
z6=json.load(open(G+'/review3/analyses_des.json'))['z6']
print(f"F (fast batch, b=16)          = {F:.4f} s  [review1/aggregates.json break_even.b16.F]")
print(f"P (precise batch, b=16)       = {P:.4f} s")
print(f"R (retry coordination)        = {R:.2e} s")
print(f"validation pass rate a        = 2/128 = {a_val:.5f}")
print(f"budget a*P (F+R must be below)= {a_val*P:.4f} s per batch of 16")
print(f"fast batch / budget           = {F/(a_val*P):.1f}x")
print(f"max saving (F=R=0): a         = {100*a_val:.4f} % of always-precise work")
print(f"pooled threshold (F+R)/P      = {(F+R)/P:.4f}  (aggregates point {be['pooled']['point']:.4f})")
print(f"batch-local threshold n=16    = {((F+R)/(P+R))**(1/16):.4f}  (aggregates point {be['batch_local_16']['point']:.4f})")
for ds in ('optdigits','pendigits'):
    r=[(sd,b['ckks']['fast_accepted'],b['n'],b['ckks']['fast_coverage_all']) for sd,b in s5[ds].items()]
    print(ds,'test fast pass rates:',', '.join(f"seed {s}: {k}/{n} = {100*c:.3f} %" for s,k,n,c in r))
for r,v in z6.items(): print(f"X17 (review3 z6) rho={r}: first tested a with P3 below least-work P1 = {v['smallest_a_P3_below_least_P1_work']}; least-work P1 = {v['least_work_P1']:.3f} s")
