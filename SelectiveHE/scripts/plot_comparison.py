#!/usr/bin/env python3
"""Export shareable static plots from measured result tables (optional dependency)."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__);p.add_argument("--csv",required=True);p.add_argument("--out",required=True)
a=p.parse_args()
with open(a.csv,newline="",encoding="utf-8") as stream:rows=list(csv.DictReader(stream))
fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
names=[r["method"] for r in rows];coverage=[100*float(r["coverage_all"]) for r in rows];sizes=[int(r["public_bytes"]) for r in rows]
labels=[f"{i}. {name}" for i,name in enumerate(names,1)]
axes[0].barh(labels,coverage,color="#315b7b");axes[0].set_xlim(0,100);axes[0].set_xlabel("Accepted inputs (%)");axes[0].invert_yaxis()
groups={}
for i,(x,y) in enumerate(zip(sizes,coverage),1):groups.setdefault((x,y),[]).append(str(i))
axes[1].scatter([p[0] for p in groups],[p[1] for p in groups],color="#a54f2d")
from collections import Counter
height_counts=Counter(y for x,y in groups);height_seen=Counter()
for (x,y),indices in sorted(groups.items()):
    vertical=0
    if height_counts[y]>1:
        vertical=9 if height_seen[y]%2 else -9
        height_seen[y]+=1
    axes[1].annotate(",".join(indices),(x,y),xytext=(5,vertical),textcoords="offset points",fontsize=8,va="center")
axes[1].set_xlim(0,max(sizes)*1.15)
axes[1].set_title("Numbers refer to the method list; ties share a point",fontsize=9)
axes[1].set_xlabel("Canonical public JSON bytes");axes[1].set_ylabel("Accepted inputs (%)");axes[1].set_ylim(-2,103)
fig.suptitle("Pilot coverage and public metadata size (not HE speedup)")
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=180);plt.close(fig);print(out)
