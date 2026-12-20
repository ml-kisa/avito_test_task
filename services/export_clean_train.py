"""Optional local audit export; never commit the result or the original dialogues."""
import argparse,csv,json
from pathlib import Path
import services_domain as domain
import domain_v2
import price_candidate as base

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=base.read(a.train);assert a.output.resolve()!=a.train.resolve()
    svc=[r for r in rows if r['vertical']=='Services'];domain_v2.install();cleaned,audit=domain.clean(svc,'clean');by_idx=dict(cleaned);out=[];i=0
    for r in rows:
        if r['vertical']!='Services':out.append(r)
        else:
            if i in by_idx:out.append(by_idx[i])
            i+=1
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(out)
    print(json.dumps({'original':len(rows),'cleaned':len(out),'corrected':sum(x[1]=='correct' for x in audit),'excluded':len(rows)-len(out)},ensure_ascii=False))
if __name__=='__main__':main()
