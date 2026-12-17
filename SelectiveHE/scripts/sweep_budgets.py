#!/usr/bin/env python3
"""Budget frontier on a fixed model/profile/cache; defaults to validation only."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from selective_he.cli import _model,_profile,_select,_compile_one
from selective_he.exact import save_json
from selective_he.experiments import score_cache,evaluate_artifact

p=argparse.ArgumentParser(description=__doc__)
for name in ["model","profile","data","out"]:p.add_argument("--"+name,required=True)
p.add_argument("--role",choices=["val","test"],default="val")
p.add_argument("--byte-budgets",default="4096,8192,16384,32768")
p.add_argument("--proof-budgets",default="17,33,65")
p.add_argument("--methods",default="global_pair_interval,width,dense_greedy,sparse_single,sparse_bundle")
p.add_argument("--limit",type=int,default=128);p.add_argument("--development-limit",type=int,default=128)
p.add_argument("--max-features",type=int,default=4);p.add_argument("--max-depth",type=int,default=5)
p.add_argument("--lookahead",action="store_true");p.add_argument("--seed",type=int,default=0)
a=p.parse_args();model=_model(a.model);profile=_profile(a.profile);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
dx,_,dm,di=_select(a.data,"dev",a.development_limit)
x,y,meta,ids=_select(a.data,a.role,a.limit)
if meta["preprocess_id"]!=model.preprocess_id:raise ValueError("Preprocessing mismatch")
cache=score_cache(model,profile,x,y,"ideal",provenance={"role":a.role,"indices_within_role":ids})
save_json(out/"scores.private.json",cache)
rows=[]
for budget in map(int,a.byte_budgets.split(",")):
    for proof in map(int,a.proof_budgets.split(",")):
        for method in a.methods.split(","):
            key=f"{method}_bytes{budget}_proofs{proof}"
            opts={"method":method,"max_bytes":budget,"max_verify_calls":proof,"max_depth":a.max_depth,
                  "max_features":a.max_features,"thresholds_per_feature":1,"seed":a.seed,
                  "lookahead":a.lookahead and method in {"dense_greedy","sparse_single","sparse_bundle"}}
            try:
                artifact,log=_compile_one(model,profile,dx,opts,out/"public"/(key+".json"))
                report=evaluate_artifact(artifact,cache);save_json(out/(key+".evaluation.private.json"),report)
                row={"method":method,"max_bytes":budget,"max_verify_calls":proof,"status":"ok",
                     "actual_bytes":report["public_bytes"],"accepted":report["n_accepted"],"n":report["n_attempted"],
                     "coverage":report["coverage_all"],"accepted_wrong_reference":report["accepted_wrong_reference"],"detail":""}
            except ValueError as exc:
                # Malformed settings and root-budget failures are visible, never scored as successes.
                row={"method":method,"max_bytes":budget,"max_verify_calls":proof,"status":"invalid_or_infeasible",
                     "actual_bytes":None,"accepted":None,"n":len(x),"coverage":None,"accepted_wrong_reference":None,"detail":str(exc)}
            rows.append(row);print(key,row["status"],row["coverage"],flush=True)
with (out/"frontier.csv").open("w",newline="",encoding="utf-8") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
save_json(out/"sweep.private.json",{"arguments":vars(a),"cache_id":cache["cache_id"],"development_indices":di,"rows":rows,
          "scope":"fixed-model validation frontier; no trained-seed uncertainty or measured HE cost"})
