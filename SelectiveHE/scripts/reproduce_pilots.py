#!/usr/bin/env python3
"""Reproduce the declared release pilots; no official test role is evaluated."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import json

REPO=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out-root",default="runs/reproduction")
p.add_argument("--he-binary",help="Optional already built actual OpenFHE executable")
a=p.parse_args();root=Path(a.out_root).resolve();root.mkdir(parents=True,exist_ok=True)
environment=os.environ.copy()
if a.he_binary:environment["SELECTIVE_HE_OPENFHE_BINARY"]=str(Path(a.he_binary).resolve())
commands=[]
def run(arguments):
    command=[sys.executable,*arguments]
    commands.append(command)
    print("RUN",command,flush=True)
    subprocess.run(command,cwd=REPO,env=environment,check=True)
run(["-m","unittest","discover","-s","tests","-v"])
run(["-m","selective_he","toy","--limit","129","--out",str(root/"toy")])
for dataset in ["synthetic","pendigits","optdigits","optdigits_cnn"]:
    run(["-m","selective_he","pipeline","--config",f"configs/{dataset}_pilot.json","--out",str(root/dataset)])
if a.he_binary:
    s=root/"synthetic"
    common=["--model",str(s/"model/model.json"),"--data",str(s/"dataset"),"--role","val","--limit","16",
            "--binary",str(Path(a.he_binary).resolve())]
    run(["-m","selective_he","he-policy",*common,
         "--profile",str(s/"model/fast.json"),"--artifact",str(s/"experiment/public/sparse_bundle.json"),
         "--precise-profile",str(s/"model/precise.json"),"--precise-artifact",str(s/"experiment/public/precise_global.json"),
         "--settings","configs/he_fast.json","--precise-settings","configs/he_precise.json","--out",str(root/"he_synthetic")])
    run(["-m","selective_he","he",*common,"--profile",str(s/"model/precise.json"),
         "--artifact",str(s/"experiment/public/precise_global.json"),"--settings","configs/he_precise.json",
         "--out",str(root/"he_synthetic_always_precise")])
(root/"commands.json").write_text(json.dumps({"commands":commands,"cwd":str(REPO),
       "scope":"declared validation pilots; timing and encrypted outputs vary; no final-test result"},indent=2))
print("Finished",root)
