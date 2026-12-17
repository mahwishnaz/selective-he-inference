#!/usr/bin/env python3
"""Explain nonacceptance in a saved comparison without changing any bounds."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from selective_he.exact import F,load_json,save_json
from selective_he.artifact import lookup_bounds
from selective_he.experiments import percentile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--run",required=True,help="experiment directory containing scores_fast.private.json")
p.add_argument("--method",default="sparse_bundle")
p.add_argument("--out")
a=p.parse_args();root=Path(a.run)
cache=load_json(root/"scores_fast.private.json")
artifact=load_json(root/"public"/(a.method+".json"))
report=load_json(root/(a.method+".evaluation.private.json"))
blockers=Counter();slack=[];ranges=[];per_row=[]
for record,outcome in zip(cache["records"],report["outcomes"]):
    if outcome["reason"]=="UNSUPPORTED_INPUT":continue
    b=lookup_bounds(artifact,record["x"]);scores=[F(v) for v in record["returned"]]
    winner=outcome["candidate"];eta=F(artifact["eta"])
    values=[scores[winner]-scores[j]+b["pair_lower"][winner][j]-2*eta for j in range(len(scores)) if j!=winner]
    minimum=min(values);slack.append(float(minimum))
    blockers.update(",".join(map(str,pair)) for pair in outcome["blocking_pairs"])
    for j in range(len(scores)):
        if j!=winner:ranges.append(float(b["pair_upper"][winner][j]-b["pair_lower"][winner][j]))
    per_row.append({"index":record["index"],"minimum_gate_slack":str(minimum),"accepted":outcome["accepted"],"path":outcome["path"]})
result={"method":a.method,"n_attempted":report["n_attempted"],"n_accepted":report["n_accepted"],
        "blocking_pairs":dict(blockers.most_common()),"gate_slack_p05_p50_p95":[percentile(slack,q) for q in [.05,.5,.95]],
        "gap_bound_width_p50_p95":[percentile(ranges,q) for q in [.5,.95]],"rows":per_row,
        "interpretation":"nonpositive minimum slack blocks acceptance; diagnostics are empirical and must never overwrite verified bounds"}
destination=Path(a.out) if a.out else root/(a.method+".diagnostics.private.json")
save_json(destination,result)
print({k:v for k,v in result.items() if k!="rows"});print("Saved:",destination)
