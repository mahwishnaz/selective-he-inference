import json, re
W='/path/to/selective-he-inference/work'
d=json.load(open(W+'/SelectiveHE/runs/stage5/stage5_summary.json'))
tex=open(W+'/paper/tables/stage5_coverage.tex').read()
den=[int(m) for m in re.findall(r'& 0/(\d+) \\\\',tex.replace('{,}',''))]
rows=[];i=0;ok=True
for ds in ['optdigits','pendigits','optdigits_cnn']:
    for sd,b in d['per_seed'][ds].items():
        n=b['n']
        if 'ckks' in b:
            c=b['ckks']; fast=c['fast_accepted']; prec=c['precise_accepted']
            final=round(c['final_selective']*n); wrong=sum(c['accepted_wrong_reference'].values())
        else:
            r=b['ideal']['global_pair_abs']; p=b['ideal']['precise_global']
            fast=r['accepted']; prec=p['accepted']; final=round(b['ideal_final_selective']*n)
            wrong=r['accepted_wrong_reference']+p['accepted_wrong_reference']
        tot=final+fast; match=(tot==den[i]) and (final==prec)
        ok&=match
        rows.append((ds,sd,final,fast,tot,den[i],wrong,match)); i+=1
print(f"{'model':14}{'seed':>5}{'final acc.':>11}{'fast':>6}{'sum':>6}{'Table 9':>9}{'disagr':>8}  ok")
for r in rows: print(f"{r[0]:14}{r[1]:>5}{r[2]:>11}{r[3]:>6}{r[4]:>6}{r[5]:>9}{r[6]:>8}  {r[7]}")
mlp=[r for r in rows if r[0]!='optdigits_cnn']
print('MLP totals: accepting gate evaluations', sum(r[4] for r in mlp), ' fast passes', sum(r[3] for r in mlp), ' disagreements', sum(r[6] for r in mlp))
print('ALL ROWS MATCH' if ok else 'MISMATCH')
