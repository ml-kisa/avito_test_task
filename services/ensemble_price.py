"""Cross-fitted ensemble of original and expanded-context candidate classifiers."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import price_candidate as base
import improved_price as new

def align(old_scores,old_rec,old_st,new_rec,new_st):
    out=np.zeros(len(new_rec),dtype=float)
    for a,b,c,d in zip(old_st[:-1],old_st[1:],new_st[:-1],new_st[1:]):
        per={}
        for i in range(a,b):per[old_rec[i]]=max(per.get(old_rec[i],0),old_scores[i])
        for i in range(c,d):out[i]=per.get(new_rec[i],0.)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--folds',type=int,default=5);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    train=base.read(a.data_dir/'train.csv');val=base.read(a.data_dir/'val.csv');test=base.read(a.data_dir/'test.csv');print('Preparing both feature sets',flush=True)
    f,y,r,s=base.features(train);fv,yv,rv,sv=base.features(val);ft,yt,rt,st=base.features(test)
    F,Y,R,S=new.features(train);FV,YV,RV,SV=new.features(val);FT,YT,RT,ST=new.features(test)
    print('Old/new candidates',len(y),len(Y),flush=True)
    O=np.zeros(len(y));V=np.zeros(len(yv));T=np.zeros(len(yt));OO=np.zeros(len(Y));VV=np.zeros(len(YV));TT=np.zeros(len(YT))
    strata=[x['vertical']+'|'+str(x['target']!='NONE') for x in train];groups=[x['payload'] for x in train]
    folds=StratifiedGroupKFold(n_splits=a.folds,shuffle=True,random_state=42)
    for j,(ia,ib) in enumerate(folds.split(train,strata,groups)):
        ca=new.indices_for(s,ia);cb=new.indices_for(s,ib);m=base.CandidateModel();m.fit(new.take_features(f,ca),y[ca]);O[cb]=m.score(new.take_features(f,cb));V+=m.score(fv)/a.folds;T+=m.score(ft)/a.folds
        ca=new.indices_for(S,ia);cb=new.indices_for(S,ib);m2=new.RankModel();m2.cls.fit(m2.matrix(new.take_features(F,ca),True),Y[ca]);OO[cb]=m2.cls.predict_proba(m2.matrix(new.take_features(F,cb)))[:,1];VV+=m2.cls.predict_proba(m2.matrix(FV))[:,1]/a.folds;TT+=m2.cls.predict_proba(m2.matrix(FT))[:,1]/a.folds
        print('Finished fold',j+1,flush=True)
    AO=align(O,r,s,R,S);AV=align(V,rv,sv,RV,SV);AT=align(T,rt,st,RT,ST)
    best_w=None;best_sc=-1;best_th=None
    for w in (0.,.25,.5,.75,1.):
        o=base.best(AO*(1-w)+OO*w,R,S);th=base.thresholds(train,o);d,sc=base.metric(train,base.classify(train,o,th));print('OOF weight',w,'Macro F1',sc,{k:round(z['f1'],4) for k,z in d.items()},flush=True)
        if sc>best_sc:best_sc=sc;best_w=w;best_th=th
    print('Selected',best_w,best_th,flush=True)
    oo=base.best(AO*(1-best_w)+OO*best_w,R,S);base.write(a.out_dir/'train_oof_candidates.csv',train,oo,base.classify(train,oo,best_th))
    v=base.best(AV*(1-best_w)+VV*best_w,RV,SV);pred=base.classify(val,v,best_th);d,sc=base.metric(val,pred);print('External validation',json.dumps({'categories':d,'macro_f1':sc}),flush=True);base.write(a.out_dir/'val_candidates.csv',val,v,pred)
    t=base.best(AT*(1-best_w)+TT*best_w,RT,ST);pred=base.classify(test,t,best_th);base.write(a.out_dir/'test_candidates.csv',test,t,pred)
    with open(a.out_dir/'answer.csv','w',encoding='utf-8',newline='') as h:
        w=csv.writer(h);w.writerow(['chat_id','target_price']);w.writerows((row['chat_id'],v) for row,v in zip(test,pred))
    (a.out_dir/'metrics.json').write_text(json.dumps({'validation':d,'macro_f1':sc,'oof_f1':best_sc,'weight':best_w,'thresholds':best_th},indent=2))
if __name__=='__main__':main()
