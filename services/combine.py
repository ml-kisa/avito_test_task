"""Combine a cross-category model and a Services specialist, preserving literal CSV output."""
import argparse,csv,json
from pathlib import Path
from services_domain import choose_threshold,classify_top
import price_candidate as base

def read_split(folder,split,rows,only_services=False):
    p=folder/('train_oof_candidates.csv' if split=='train' else split+'_candidates.csv')
    predictions=base.read(p)
    if only_services and len(predictions)!=len(rows):predictions=[r for r in predictions if r['vertical']=='Services']
    if [r['chat_id'] for r in predictions]!=[r['chat_id'] for r in rows]:raise ValueError(f'ID/order mismatch: {p}')
    return predictions

def validate_literal(rows,preds):
    for row,p in zip(rows,preds):
        if not p:raise ValueError(f'Empty prediction: {row["chat_id"]}')
        if p!='NONE' and not any(m['side'] is False and p in m['text'] for m in json.loads(row['payload'])):raise ValueError(f'Not a literal buyer span: {row["chat_id"]}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--global-dir',type=Path,required=True);p.add_argument('--specialist-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--no-prior-adjust',action='store_true');a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    data={s:base.read(a.data_dir/(s+'.csv')) for s in ('train','val','test')}
    svc={s:[r for r in rows if r['vertical']=='Services'] for s,rows in data.items()}
    tr=svc['train'];va=svc['val'];pt=sum(r['target']!='NONE' for r in tr)/len(tr);pv=sum(r['target']!='NONE' for r in va)/len(va)
    prior=(pv/(1-pv))/(pt/(1-pt)) if not a.no_prior_adjust else 1.
    trainp=read_split(a.specialist_dir,'train',tr,True);top=[(r['candidate'],float(r['score'])) for r in trainp];threshold,oof=choose_threshold(tr,top,prior)
    results={}
    for s in ('val','test'):
        rows=data[s];g=read_split(a.global_dir,s,rows);sp=read_split(a.specialist_dir,s,svc[s],True);svc_pred=classify_top([(r['candidate'],float(r['score'])) for r in sp],threshold)
        by_id={r['chat_id']:v for r,v in zip(svc[s],svc_pred)}
        if len(by_id)!=len(svc[s]):raise ValueError(f'Duplicate Services chat IDs in {s}')
        pred=[by_id[r['chat_id']] if r['vertical']=='Services' else x['target_price'] for r,x in zip(rows,g)];validate_literal(rows,pred)
        if s=='val':
            metrics,macro=base.metric(rows,pred);results={'validation':metrics,'macro_f1':macro,'services_oof_prior_f1':oof,'services_threshold':threshold,'training_positive_prior':pt,'validation_positive_prior':pv,'prior_weight':prior}
        else:
            ids=[r['chat_id'] for r in rows]
            if len(set(ids))!=len(ids):raise ValueError('Duplicate test chat IDs')
            with (a.out_dir/'answer.csv').open('w',encoding='utf-8',newline='') as h:
                w=csv.writer(h);w.writerow(['chat_id','target_price']);w.writerows(zip(ids,pred))
            out=base.read(a.out_dir/'answer.csv');assert list(out[0])==['chat_id','target_price'] and [r['chat_id'] for r in out]==ids and [r['target_price'] for r in out]==pred
            results['test_rows']=len(out)
    (a.out_dir/'metrics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
