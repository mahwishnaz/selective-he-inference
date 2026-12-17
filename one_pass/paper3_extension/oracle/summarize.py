"""Combine exact-check results after running both scripts in --verify mode."""
from pathlib import Path
import argparse, csv, json
from collections import Counter
p=argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
folder=p.parse_args().out
rows=list(csv.DictReader((folder/'verified.csv').open()))
extra=json.loads((folder/'extension.json').read_text())
for box in (3,None):
    by_width={}
    for row in rows:
        w=int(row['width'])
        key=f"drybean-h{w}-seed{row['seed']}"
        status=Counter({k:int(row[k]) for k in ['n','bank','failed','rescue','blocked','unknown']})
        grouped={}
        for item in extra:
            if item['model']==key:
                answer=('blocked' if item['box_upper'] else 'rescue' if item['box_lower'] else 'unknown') if box==3 else 'rescue' if item['loose_lower'] else 'unknown'
                grouped.setdefault(item['row'],set()).add(answer)
        assert len(grouped)==status['unknown']
        for answers in grouped.values():
            status['unknown']-=1
            status['blocked' if 'blocked' in answers else 'unknown' if 'unknown' in answers else 'rescue']+=1
        assert status['bank']+status['failed']==status['n']
        assert status['rescue']+status['blocked']+status['unknown']==status['failed']
        by_width.setdefault(w,Counter()).update(status)
    lines=[]
    for w,d in sorted(by_width.items()):
        lines.append(dict(width=w,**{k:d[k] for k in ['n','bank','failed','rescue','blocked','unknown']},
                          bank_pct=round(100*d['bank']/d['n'],4),
                          oracle_lower_pct=round(100*(d['bank']+d['rescue'])/d['n'],4),
                          oracle_upper_pct=round(100*(d['n']-d['blocked'])/d['n'],4),
                          blocked_fraction_of_misses_pct=round(100*d['blocked']/d['failed'],4)))
    with (folder/('final_box3.csv' if box else 'final_unbounded.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=lines[0])
        out.writeheader();out.writerows(lines)
        print('coefficient box:',box,lines)
