"""Student-facing commands. Run ``python -m selective_he --help``."""
from __future__ import annotations

import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path
import sys
import time

from .exact import F, fs, load_json, save_json, fingerprint
from .model import Model, Profile


def _model(path): return Model.from_dict(load_json(path))
def _profile(path): return Profile.from_dict(load_json(path))


def _select(data, role, limit=None, seed=101):
    import numpy as np
    from .data import load_role
    x,y,meta=load_role(data,role)
    if limit is not None and limit<1: raise ValueError("limit must be positive")
    indices=np.arange(len(y))
    if limit is not None and limit<len(y):
        indices=np.sort(np.random.default_rng(seed).choice(len(y),size=limit,replace=False))
    return x[indices],y[indices],meta,indices.tolist()


def _summary(report):
    return {k:v for k,v in report.items() if k not in {"outcomes","records","rows","history","preactivation_intervals"}}


def _print(value): print(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))


def _compile_one(model,profile,x,options,output):
    from .compiler import CompileOptions,compile_artifact
    artifact,log=compile_artifact(model,profile,x,CompileOptions(**options))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    save_json(output,artifact);save_json(output.with_suffix(".private.json"),log)
    return artifact,log


def _write_comparison(path, reports):
    fields=["method","n_attempted","n_accepted","coverage_all","accepted_wrong_reference","accepted_reference_disagreement_rate",
            "accepted_ground_truth_accuracy","execution_eta_exceedances","public_bytes","tree_nodes"]
    with Path(path).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,report in reports.items():writer.writerow({"method":name,**{k:report[k] for k in fields[1:]}})


def compare(model,profile,dev_inputs,eval_inputs,labels,output,options,methods,backend="ideal",seed=11,precise=None):
    from .experiments import score_cache,evaluate_artifact,policy_replay,paired_coverage_bootstrap
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cache=score_cache(model,profile,eval_inputs,labels,backend,seed)
    save_json(output/"scores_fast.private.json",cache)
    reports={};artifacts={};logs={}
    for method in methods:
        selected={**options,"method":method}
        if method not in {"dense_greedy","sparse_single","sparse_bundle"}:selected["lookahead"]=False
        artifact,log=_compile_one(model,profile,dev_inputs,selected,output/"public"/(method+".json"))
        report=evaluate_artifact(artifact,cache)
        save_json(output/(method+".evaluation.private.json"),report)
        reports[method]=report;artifacts[method]=artifact;logs[method]=log
        print(f"{method}: accepted {report['n_accepted']}/{report['n_attempted']}, bytes={report['public_bytes']}",file=sys.stderr,flush=True)
    policies={}
    if precise is not None:
        # A fixed strong global comparator; being named precise does not force acceptance.
        pa,pl=_compile_one(model,precise,dev_inputs,{**options,"method":"global_pair_interval","lookahead":False},output/"public"/"precise_global.json")
        pc=score_cache(model,precise,eval_inputs,labels,backend,seed+1)
        save_json(output/"scores_precise.private.json",pc)
        save_json(output/"precise.evaluation.private.json",evaluate_artifact(pa,pc))
        for method,artifact in artifacts.items():
            result=policy_replay(artifact,pa,cache,pc);save_json(output/(method+".policy.private.json"),result)
            policies[method]=_summary(result)
    pairs={}
    for other in ["global_pair_interval","dense_greedy","sparse_single"]:
        if "sparse_bundle" in reports and other in reports:
            pairs["sparse_bundle-minus-"+other]=paired_coverage_bootstrap(reports["sparse_bundle"],reports[other])
    _write_comparison(output/"comparison.csv",reports)
    result={"schema":"selective-he/comparison-v1","model_id":model.model_id,"profile_id":profile.profile_id,
            "backend":backend,"methods":{k:_summary(v) for k,v in reports.items()},"policies":policies,
            "paired_exploratory_intervals":pairs,"compiler_options":options,
            "scope":"pilot comparison on the declared role; no claim of statistical superiority or HE speedup"}
    save_json(output/"comparison.json",result)
    return result


def run_pipeline(config_path, output_override=None):
    from .data import prepare_uci,prepare_synthetic
    from .training import train_mlp,fit_profile
    from .experiments import environment_record
    configuration=load_json(config_path)
    output=Path(output_override or configuration["output"]).resolve();output.mkdir(parents=True,exist_ok=True)
    # Relative archive paths are relative to the caller's working directory, as are CLI paths.
    dataset=configuration["dataset"]
    if dataset=="synthetic":
        manifest=prepare_synthetic(output/"dataset",**configuration.get("data_options",{}))
    else:
        manifest=prepare_uci(dataset,configuration["archive"],output/"dataset",seed=configuration.get("split_seed",42))
    architecture=configuration.get("architecture","mlp")
    if architecture=="cnn":
        from .cnn import train_cnn
        model,train_report=train_cnn(output/"dataset",output/"model",**configuration.get("training",{}))
    elif architecture=="mlp":model,train_report=train_mlp(output/"dataset",output/"model",**configuration.get("training",{}))
    else:raise ValueError("Architecture must be mlp or cnn")
    profiles=[]
    for name,default in [("fast",2),("precise",6)]:
        opts={"degree":default,"name":name,**configuration.get(name,{})}
        profile,report=fit_profile(model,**opts);profiles.append(profile)
        save_json(output/"model"/(name+".json"),profile.to_dict())
        save_json(output/"model"/(name+"_fit.private.json"),report)
    dev,_,_,dev_ids=_select(output/"dataset","dev",configuration.get("development_limit"),configuration.get("subset_seed",101))
    role=configuration.get("evaluation_role","val")
    if role not in {"val","test"}:raise ValueError("Pipeline reporting role must be val or explicitly test")
    x,y,_,eval_ids=_select(output/"dataset",role,configuration.get("evaluation_limit"),configuration.get("subset_seed",101))
    frozen={"configuration":configuration,"config_sha256":fingerprint(configuration),"dataset":manifest,
            "model_id":model.model_id,"profile_ids":[p.profile_id for p in profiles],
            "development_indices_within_role":dev_ids,"evaluation_indices_within_role":eval_ids,
            "evaluation_role":role,"environment":environment_record(),
            "freeze_scope":"records this run; does not prevent a user from later tuning on reported data"}
    save_json(output/"run_manifest.private.json",frozen)
    result=compare(model,profiles[0],dev,x,y,output/"experiment",configuration.get("compiler",{}),configuration["methods"],
                   configuration.get("backend","ideal"),configuration.get("noise_seed",11),profiles[1])
    return {"output":str(output),"evaluation_role":role,"n_development":len(dev),"n_evaluation":len(x),
            "training":train_report["metrics"],"results":str(output/"experiment"/"comparison.json")}


def run_toy(output,backend="bounded",limit=257):
    import numpy as np
    from .training import make_toy
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model,fast,precise=make_toy()
    for name,obj in [("model",model),("fast",fast),("precise",precise)]:save_json(output/(name+".json"),obj.to_dict())
    x=np.linspace(-1,1,limit).reshape(-1,1)
    dev=np.linspace(-1,1,65).reshape(-1,1)
    methods=["global_uniform","global_coordinate","global_pair_abs","global_pair_interval","uniform","width","dense_greedy","sparse_single","sparse_bundle"]
    return compare(model,fast,dev,x,None,output/"experiment",{"max_bytes":8192,"max_verify_calls":65,"max_depth":4,
                   "bound_bits":20,"subdivisions":1,"thresholds_per_feature":1,"seed":0},methods,backend,precise=precise)


def he_policy(model,fast,precise,fa,pa,x,y,binary,output,fast_settings=None,precise_settings=None):
    """Route locally, execute only supported work, and preserve terminal states.

    Inputs outside the fast domain but inside the precise domain go directly to
    P; they are not retries. If F completed but P is unavailable, the result is
    INCONCLUSIVE. UNSUPPORTED means neither profile was admissible initially.
    Every invoked batch has a fresh local setup; this is not a two-host service.
    """
    from .openfhe import run_openfhe,OpenFHEExecutionError
    from .experiments import score_cache,evaluate_artifact
    from .artifact import validate_artifact,lookup_bounds
    from .model import validate_profile
    from collections import Counter
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    x=list(x);y=None if y is None else list(y)
    if not x or (y is not None and len(y)!=len(x)):
        raise ValueError("HE policy requires nonempty inputs and matching optional labels")
    for profile,artifact in [(fast,fa),(precise,pa)]:
        validate_profile(model,profile)
        validate_artifact(artifact,model.model_id,profile.profile_id)
        if artifact["preprocess_id"]!=model.preprocess_id or F(artifact["eta"])!=profile.eta:
            raise ValueError("HE policy artifact preprocessing/eta disagrees with its profile")
    start=time.perf_counter()

    def supported(artifact,point):
        try:lookup_bounds(artifact,point)
        except (ValueError,TypeError):return False
        return True

    fast_support=[supported(fa,point) for point in x]
    precise_support=[supported(pa,point) for point in x]
    fast_indices=[i for i,eligible in enumerate(fast_support) if eligible]
    direct_indices=[i for i in range(len(x)) if not fast_support[i] and precise_support[i]]
    base={"schema":"selective-he/actual-he-policy-v1","n_attempted":len(x),"model_id":model.model_id,
          "fast_profile_id":fast.profile_id,"precise_profile_id":precise.profile_id,
          "scope":"actual local CKKS; fresh setup per invoked profile; no network; formal eta not instantiated"}

    def execute(profile,artifact,indices,settings,stage):
        if not indices:return None,{},None,0.0
        points=[x[i] for i in indices]
        labels=None if y is None else [y[i] for i in indices]
        attempted=time.perf_counter()
        try:
            run=run_openfhe(model,profile,points,binary,output/stage,settings)
        except (OpenFHEExecutionError,OSError) as exc:
            elapsed=time.perf_counter()-attempted
            failure={"stage":stage,"request_indices":indices,"message":str(exc),
                     "attempt_wall_seconds":elapsed,
                     "scope":"failed attempt; partial internal work may have occurred; no valid score vectors"}
            save_json(output/(stage+".failure.private.json"),failure)
            return None,{},failure,elapsed
        cache=score_cache(model,profile,points,labels,"decoded",decoded_scores=run["scores"],
                          provenance={"backend":"OpenFHE","adapter":run["adapter"],
                                      "original_request_indices":indices})
        report=evaluate_artifact(artifact,cache)
        save_json(output/(stage+".cache.private.json"),cache)
        save_json(output/(stage+".evaluation.private.json"),report)
        return run,{i:r for i,r in zip(indices,report["outcomes"])},None,time.perf_counter()-attempted

    fr,fast_map,fast_failure,fast_wall=execute(fast,fa,fast_indices,fast_settings,"fast")
    retry_indices=[i for i in fast_indices if i in fast_map and not fast_map[i]["accepted"] and precise_support[i]]
    precise_indices=sorted(direct_indices+retry_indices)
    pr,precise_map,precise_failure,precise_wall=execute(precise,pa,precise_indices,precise_settings,"precise")
    rows=[]
    for i in range(len(x)):
        chosen=None
        if not fast_support[i] and not precise_support[i]:
            state="UNSUPPORTED";reason="outside_all_profile_domains"
        elif fast_support[i] and fast_failure is not None:
            state="EXECUTION_FAILURE";reason="fast_execution_failed"
        elif i in fast_map and fast_map[i]["accepted"]:
            state="ACCEPT_FAST";chosen=fast_map[i];reason="fast_gate_passed"
        elif not precise_support[i]:
            state="INCONCLUSIVE";chosen=fast_map[i];reason="precise_profile_unavailable"
        elif precise_failure is not None:
            state="EXECUTION_FAILURE";reason="precise_execution_failed"
        else:
            chosen=precise_map[i]
            state="ACCEPT_PRECISE" if chosen["accepted"] else "INCONCLUSIVE"
            reason="precise_gate_passed" if chosen["accepted"] else "precise_gate_inconclusive"
        accepted=state.startswith("ACCEPT")
        rows.append({"index":i,"state":state,"reason":reason,
                     "fast_eligible":fast_support[i],"precise_eligible":precise_support[i],
                     "direct_precise":i in direct_indices,"retried":i in retry_indices,
                     "candidate":chosen["candidate"] if chosen and accepted else None,
                     "agrees_with_unique_reference":chosen["agrees_with_unique_reference"] if chosen and accepted else None,
                     "execution_premise_holds_on_row":None if chosen is None else chosen["execution_premise_holds_on_row"]})
    accepted=sum(r["state"].startswith("ACCEPT") for r in rows)
    result={**base,"states":dict(Counter(r["state"] for r in rows)),
            "fast_attempted_rows":len(fast_indices),"precise_attempted_rows":len(precise_indices),
            "fast_executed_rows":len(fast_indices) if fr is not None else 0,
            "precise_executed_rows":len(precise_indices) if pr is not None else 0,
            "executed_rows_scope":"successfully returned valid score vectors; failed attempts counted separately",
            "fast_eligibility_fraction":len(fast_indices)/len(x),"direct_precise_rows":len(direct_indices),
            "direct_precise_fraction":len(direct_indices)/len(x),"retry_rows":len(retry_indices),
            "retry_fraction":len(retry_indices)/len(x),"final_coverage_all":accepted/len(x),
            "execution_evidence":"EMPIRICAL_HE" if fr is not None or pr is not None else "NO_VALID_HE_OUTPUT",
            "whole_domain_execution_bound_proved":False,
            "coverage_scope":"conditional gate acceptance; empirical HE observations do not establish agreement-certified coverage",
            "accepted_wrong_reference":sum(r["agrees_with_unique_reference"] is False for r in rows),
            "fast_observed_execution_error":None if fr is None else fr["observed_execution_error"],
            "precise_observed_execution_error":None if pr is None else pr["observed_execution_error"],
            "fast_timings_seconds":None if fr is None else fr["timings_seconds"],"precise_timings_seconds":None if pr is None else pr["timings_seconds"],
            "fast_serialized_bytes":None if fr is None else fr["serialized_bytes"],"precise_serialized_bytes":None if pr is None else pr["serialized_bytes"],
            "fast_attempt_wall_seconds_including_oracle_audits":fast_wall,
            "precise_attempt_wall_seconds_including_oracle_audits":precise_wall,
            "driver_wall_seconds_including_oracle_audits":time.perf_counter()-start,
            "fast_execution_failure":fast_failure,"precise_execution_failure":precise_failure,"rows":rows}
    save_json(output/"policy.private.json",result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description="Selective HE research starter: exact bounds, honest evidence, reproducible pilots")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("doctor");p.add_argument("--he-binary")
    p=sub.add_parser("prepare");p.add_argument("dataset",choices=["synthetic","pendigits","optdigits"]);p.add_argument("--archive");p.add_argument("--out",required=True);p.add_argument("--seed",type=int,default=42)
    p=sub.add_parser("train");p.add_argument("--data",required=True);p.add_argument("--out",required=True);p.add_argument("--architecture",choices=["mlp","cnn"],default="mlp");p.add_argument("--options",help="JSON training options")
    p=sub.add_parser("fit");p.add_argument("--model",required=True);p.add_argument("--out",required=True);p.add_argument("--degree",type=int,default=2);p.add_argument("--eta",default="1/65536");p.add_argument("--name",default="fast");p.add_argument("--coefficient-bits",type=int,default=24)
    p=sub.add_parser("verify");p.add_argument("--model",required=True);p.add_argument("--profile",required=True);p.add_argument("--out",required=True);p.add_argument("--subdivisions",type=int,default=1)
    p=sub.add_parser("compile");p.add_argument("--model",required=True);p.add_argument("--profile",required=True);p.add_argument("--data",required=True);p.add_argument("--out",required=True);p.add_argument("--options",help="JSON CompileOptions");p.add_argument("--method",default="sparse_bundle");p.add_argument("--limit",type=int,default=128)
    p=sub.add_parser("evaluate");p.add_argument("--model",required=True);p.add_argument("--profile",required=True);p.add_argument("--artifact",required=True);p.add_argument("--data",required=True);p.add_argument("--role",choices=["val","test"],default="val");p.add_argument("--backend",choices=["ideal","bounded","float"],default="ideal");p.add_argument("--limit",type=int);p.add_argument("--out",required=True)
    p=sub.add_parser("pipeline");p.add_argument("--config",required=True);p.add_argument("--out")
    p=sub.add_parser("toy");p.add_argument("--out",default="runs/toy");p.add_argument("--backend",choices=["ideal","bounded","float"],default="bounded");p.add_argument("--limit",type=int,default=257)
    p=sub.add_parser("cost");p.add_argument("--alpha",type=float,required=True)
    for field,default in [("cf",2),("cc",.1),("cp",10),("cr",.4),("setup",.2),("eligibility",1),("domain-check",0)]:p.add_argument("--"+field,type=float,default=default)
    for command in ["he","he-policy"]:
        p=sub.add_parser(command);p.add_argument("--model",required=True);p.add_argument("--profile",required=True);p.add_argument("--artifact",required=True);p.add_argument("--data",required=True);p.add_argument("--role",choices=["val","test"],default="val");p.add_argument("--limit",type=int,default=16);p.add_argument("--binary",required=True);p.add_argument("--out",required=True);p.add_argument("--settings",help="JSON OpenFHESettings")
        if command=="he-policy":p.add_argument("--precise-profile",required=True);p.add_argument("--precise-artifact",required=True);p.add_argument("--precise-settings")
    p=sub.add_parser("audit");p.add_argument("--artifact",required=True)
    args=parser.parse_args(argv)
    if args.command=="doctor":
        from .experiments import environment_record
        result=environment_record();result["working_directory"]=str(Path.cwd());result["he_binary_exists"]=None if not args.he_binary else Path(args.he_binary).is_file();_print(result)
    elif args.command=="prepare":
        from .data import prepare_uci,prepare_synthetic,download_archive
        if args.dataset=="synthetic":result=prepare_synthetic(args.out,args.seed)
        else:
            archive=args.archive or str(Path(args.out)/"raw.zip")
            if not args.archive:download_archive(args.dataset,archive)
            result=prepare_uci(args.dataset,archive,args.out,args.seed)
        _print(result)
    elif args.command=="train":
        options={} if not args.options else load_json(args.options)
        if args.architecture=="mlp":
            from .training import train_mlp
            model,report=train_mlp(args.data,args.out,**options)
        else:
            from .cnn import train_cnn
            model,report=train_cnn(args.data,args.out,**options)
        _print(_summary(report))
    elif args.command=="fit":
        from .training import fit_profile
        profile,report=fit_profile(_model(args.model),args.degree,args.eta,args.coefficient_bits,name=args.name)
        save_json(args.out,profile.to_dict());save_json(Path(args.out).with_suffix(".fit.private.json"),report);_print(_summary(report))
    elif args.command=="verify":
        from .verify import verify_box
        certificate=verify_box(_model(args.model),_profile(args.profile),subdivisions=args.subdivisions)
        save_json(args.out,certificate.to_dict());_print({"certificate":args.out,"scope":"whole model domain; mathematical approximation only"})
    elif args.command=="compile":
        options={} if not args.options else load_json(args.options);options["method"]=args.method
        x,_,meta,_=_select(args.data,"dev",args.limit);model=_model(args.model)
        if meta["preprocess_id"]!=model.preprocess_id:raise ValueError("Dataset/model preprocessing mismatch")
        artifact,log=_compile_one(model,_profile(args.profile),x,options,args.out)
        _print({"public_artifact":args.out,"artifact_id":artifact["artifact_id"],"public_bytes":Path(args.out).stat().st_size,"nodes":len(artifact["nodes"])})
    elif args.command=="evaluate":
        from .experiments import score_cache,evaluate_artifact
        x,y,meta,ids=_select(args.data,args.role,args.limit);model=_model(args.model)
        if meta["preprocess_id"]!=model.preprocess_id:raise ValueError("Dataset/model preprocessing mismatch")
        cache=score_cache(model,_profile(args.profile),x,y,args.backend,provenance={"role":args.role,"indices_within_role":ids})
        report=evaluate_artifact(load_json(args.artifact),cache);save_json(args.out,report);save_json(Path(args.out).with_suffix(".cache.private.json"),cache);_print(_summary(report))
    elif args.command=="pipeline":_print(run_pipeline(args.config,args.out))
    elif args.command=="toy":
        result=run_toy(args.out,args.backend,args.limit)
        _print({"output":args.out,"comparison":str(Path(args.out)/"experiment/comparison.json"),
                "methods":{k:{field:v[field] for field in ("n_attempted","n_accepted","public_bytes","accepted_wrong_reference")} for k,v in result["methods"].items()},
                "scope":result["scope"]})
    elif args.command=="cost":
        from .experiments import work_model
        _print(work_model(args.alpha,args.cf,args.cc,args.cp,args.cr,args.setup,args.eligibility,args.domain_check))
    elif args.command in {"he","he-policy"}:
        from .openfhe import run_openfhe
        from .experiments import score_cache,evaluate_artifact
        from .artifact import validate_artifact
        from .model import validate_profile
        model=_model(args.model);profile=_profile(args.profile);artifact=load_json(args.artifact)
        validate_profile(model,profile)
        validate_artifact(artifact,model.model_id,profile.profile_id)
        if artifact["preprocess_id"]!=model.preprocess_id or F(artifact["eta"])!=profile.eta:
            raise ValueError("Artifact preprocessing/eta disagrees with the requested model/profile")
        x,y,meta,ids=_select(args.data,args.role,args.limit)
        if meta["preprocess_id"]!=model.preprocess_id:raise ValueError("Dataset/model preprocessing mismatch")
        settings=None if not args.settings else load_json(args.settings)
        if args.command=="he-policy":
            result=he_policy(model,profile,_profile(args.precise_profile),artifact,load_json(args.precise_artifact),x,y,args.binary,args.out,settings,None if not args.precise_settings else load_json(args.precise_settings));_print(_summary(result))
        else:
            result=run_openfhe(model,profile,x,args.binary,args.out,settings)
            cache=score_cache(model,profile,x,y,"decoded",decoded_scores=result["scores"],provenance={"backend":"OpenFHE","role":args.role,"indices_within_role":ids,"adapter":result["adapter"]})
            report=evaluate_artifact(artifact,cache);save_json(Path(args.out)/"evaluation.private.json",report);save_json(Path(args.out)/"cache.private.json",cache)
            _print({"gate":_summary(report),"actual_he_timings":result["timings_seconds"],"observed_error":result["observed_execution_error"]})
    elif args.command=="audit":
        from .artifact import validate_artifact,artifact_bytes
        artifact=load_json(args.artifact);validate_artifact(artifact)
        _print({"artifact_id":artifact["artifact_id"],"canonical_public_bytes":len(artifact_bytes(artifact)),"file_bytes":Path(args.artifact).stat().st_size,
                "format_and_identity_valid":True,"publisher_truth_or_server_execution_attested":False})


if __name__=="__main__":main()
