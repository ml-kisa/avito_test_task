"""Contextual, pairwise candidate ranking for exact price extraction."""
import argparse,csv,json,math,re,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import hstack,vstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
from price_candidate import CATS,spans,amount,read,metric,thresholds,classify,write,best,norm
S=r'[ \u00a0\u202f]'
TOKEN=re.compile(r'\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]',re.UNICODE)
# Supplement original regex with expressions frequently missed by its suffix boundaries.
CORE=rf'(?:\d+(?:[.,:\'’]{S}*\d{{3}}|{S}+\d{{3}})+|\d+(?:[.,]\d+)?)'
NUM=re.compile(rf'(?<!\d){CORE}',re.I)
SUF=re.compile(rf'^{S}*(?:тысяч(?:ами|ах|ам|ей|а|и|у)?|тысч|тыс|тыщ(?:а|и|у)?|миллион(?:ов|а|у)?|млн|мил|миль|мл|лям(?:а|ов)?|т\.?{S}*р|т\.?{S}*руб|тр|рублей|рубля|рубль|руб|рэ|р|[кkтmмp]|₽|€|\$|usd|eur|доллар(?:ов|а)?|дирхам)(?:\.)?(?![а-яёa-z])',re.I)
WORD_NUM=r'(?:один|одна|одно|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|полтинник|десятк[ауи]|сотк[ауы]|тысяч[ауи]|миллион(?:а|ов)?|лям(?:а|ов)?|полмиллиона|мильон)'
WNUM=re.compile(rf'(?<![а-яёa-z]){WORD_NUM}(?:{S}+{WORD_NUM}){{0,3}}(?![а-яёa-z])',re.I)
PERIOD=re.compile(rf'^{S}*(?:/\s*(?:мес\.?|сут\.?|час)|в\s+(?:месяц|день|час|сутки)|за\s+(?:месяц|день|час|сутки|квадрат|1\s*кв\.?\s*м)|нал(?:ом)?|максимум)(?![а-яёa-z])',re.I)
COMPOUND=re.compile(rf'(?<!\d){CORE}{S}*(?:млн\.?|миллион(?:а|ов)?|лям|мл\.?|м|мил\.?){S}*\d{{1,3}}(?:{S}*(?:тыс\.?|тр\.?|т\.?{S}*р\.?|руб\.?|₽))?(?!\d)',re.I)
RANGE=re.compile(rf'(?<!\d){CORE}{S}*[-–—]{S}*{CORE}{S}*(?:к|тыс\.?|тр\.?|т\.?{S}*р\.?|руб\.?|₽|млн\.?)?(?!\d)',re.I)

def expand_spans(s):
    out=set(spans(s))
    for pat in [NUM,WNUM,COMPOUND,RANGE]:
        for m in pat.finditer(s):
            a,b=m.span(); b-=len(m.group())-len(m.group().rstrip());ends={b};p=b
            for _ in range(2):
                suf=SUF.match(s[p:]);
                if not suf:break
                p+=suf.end();ends.add(p)
                if s[p-1:p]=='.':ends.add(p-1)
            if pat==WNUM:
                for tok in re.finditer(r'\S+',s[a:b]):ends.add(a+tok.end())
            for e in list(ends):
                per=PERIOD.match(s[e:]);
                if per:ends.add(e+per.end())
            for e in ends:
                if e>a:out.add((a,e))
    return sorted(out)

def shape(s):return re.sub(r'\d','9',s.lower())
def word(s):return re.sub(r'\d+(?:[.,]\d+)*','NUM',s.lower().replace('ё','е'))
def toks(s):return [word(m.group()) for m in TOKEN.finditer(s)]
def safe_log(n):return math.log1p(max(0,n))

SIGNALS={
 'offer':r'(?i)\b(?:предлага|готов|могу|могли|дад|дам|даю|давай|соглас|устро|договор|возьм|забер|купл|покуп|отдад|отда[шй]|продад|продашь|рассмотр|уступ|скин|торг|забрать|сдела|выкуп|бюджет|предлож|максимум|потолок|рассчитыва|потян|имею|есть|могу заплат)\w*',
 'preposition':r'(?i)\b(?:за|до|по|около|в районе|не дороже|не больше|не более|в пределах|на сумму|максимум|больше)\s*$',
 'nonprice':r'(?i)\b(?:км|километр|метр|м2|кв\.?|см|мм|год|лет|месяц|дней|час|минут|процент|шт|штук|человек|этаж|комнат|расстояни|размер|модель|номер|дата|пробег|объем|мощност|вес|скорост|телефон|адрес|код|артикул)\w*',
 'delivery_exchange':r'(?i)\b(?:достав|пересыл|перевоз|обмен|доплат|скидк|снижени)\w*',
 'priceword':r'(?i)\b(?:цена|цену|стоимост|стоит|руб|тыс|млн|оплат|плат|денег|деньги|налич|налом)\w*',
}
SIGNALS={k:re.compile(v) for k,v in SIGNALS.items()}

def features(rows):
    records=[]; starts=[0]; labels=[]; text=[]; context=[]; local=[]; sparse=[]
    for row in rows:
        v=row['vertical']; messages=json.loads(row['payload']); cand=[];seller=[]
        for i,m in enumerate(messages):
            s=m['text']; ss=expand_spans(s)
            if m['side'] is not False:
                seller.extend((i,amount(s[a:b])) for a,b in ss if amount(s[a:b])>0);continue
            for a,b in ss:
                raw=s[a:b];cand.append((i,a,b,raw,amount(raw)))
        maxamt=max((c[4] for c in cand),default=0);cand_count=len(cand);buyer_count=sum(m['side'] is False for m in messages)
        same=Counter(c[3] for c in cand);start_counts=Counter((c[0],c[1]) for c in cand);end_counts=Counter((c[0],c[2]) for c in cand)
        longest_st={};shortest_st={};longest_en={}
        for i,a,b,raw,amt in cand:
            longest_st[(i,a)]=max(longest_st.get((i,a),0),b-a);shortest_st[(i,a)]=min(shortest_st.get((i,a),10**9),b-a);longest_en[(i,b)]=max(longest_en.get((i,b),0),b-a)
        for rank,(i,a,b,raw,amt) in enumerate(cand):
            s=messages[i]['text']; l=s[max(0,a-120):a]; r=s[b:b+120];left=norm(l);right=norm(r);nr=norm(raw);sh=shape(raw)
            marked=left+' CAND '+nr+' ENDCAND '+right
            prev=' '.join(('BUY ' if not m['side'] else 'SELL ')+norm(m['text'][-180:]) for m in messages[max(0,i-2):i])
            nxt=' '.join(('BUY ' if not m['side'] else 'SELL ')+norm(m['text'][:180]) for m in messages[i+1:i+3])
            text.append(marked);context.append(v+' '+prev+' CUR '+marked+' NEXT '+nxt);local.append(left[-36:]+' CAND '+nr+' ENDCAND '+right[:36])
            d={'cat='+v:1.,'shape='+sh:1.,'raw_norm='+nr:1.,'catshape='+v+'|'+sh:1., 'logamount':safe_log(amt)/5,'max_rel':safe_log(amt)/max(safe_log(maxamt),1.),'max_amt':float(amt==maxamt), 'msg_pos':i/max(len(messages)-1,1),'char_pos':a/max(len(s),1), 'char_end':b/max(len(s),1),'cand_count':safe_log(cand_count),'buyer_count':safe_log(buyer_count),'msg_len':safe_log(len(s)), 'span_len':safe_log(len(raw)), 'n_digits':sum(c.isdigit() for c in raw)/8., 'numeric_only':float(bool(re.fullmatch(r'[\d., \u00a0\u202f]+',raw))), 'question':float('?' in s),'has_other_nums':float(bool(re.search(r'\d',l+r))), 'first_msg':float(i==0),'last_msg':float(i==len(messages)-1), 'left_boundary='+str(l[-1:] or '^'):1., 'right_boundary='+str(r[:1] or '$'):1.,'same_count':safe_log(same[raw]),'same_start':safe_log(start_counts[(i,a)]),'same_end':safe_log(end_counts[(i,b)]),'longest_start':float(b-a==longest_st[(i,a)]),'shortest_start':float(b-a==shortest_st[(i,a)]),'longest_end':float(b-a==longest_en[(i,b)]),'candidate_rank':rank/max(cand_count-1,1),'space_before':float(a>0 and s[a-1].isspace()),'space_after':float(b<len(s) and s[b].isspace()),'digit_before':float(a>0 and s[a-1].isdigit()),'digit_after':float(b<len(s) and s[b].isdigit()),'letter_before':float(a>0 and s[a-1].isalpha()),'letter_after':float(b<len(s) and s[b].isalpha())}
            d['amount_'+v]=d['logamount'];d['max_'+v]=d['max_rel']
            # Seller price comparison, including ambiguous short offers such as «за 20?».
            previous=[u for j,u in seller if j<i and u>0]; following=[u for j,u in seller if j>i and u>0]
            for group,nums in [('prev',previous),('next',following)]:
                if nums:
                    near=nums[-1] if group=='prev' else nums[0];d[group+'_seller_count']=safe_log(len(nums));d[group+'_seller_logratio']=max(-15,min(15,safe_log(amt)-safe_log(near)))/5;d[group+'_seller_eq']=float(amt==near);d[group+'_seller_smaller']=float(0<amt<near)
            # Position-specific lexical features; the neighbour immediately around the candidate matters much more than words far away.
            lt=toks(l);rt=toks(r)
            for side,tt in [('L',lt[::-1]),('R',rt)]:
                for j,w in enumerate(tt[:6]):
                    d[f'{side}{j}={w}']=1.;
                    if j<3:d[f'{v}|{side}{j}={w}']=1.
                    if len(w)>=2:
                        for n in (2,3,4):
                            if len(w)>=n:d[f'{side}{j}:pre={w[:n]}']=1.;d[f'{side}{j}:suf={w[-n:]}']=1.
                for j in range(min(3,len(tt)-1)):d[f'{side}big{j}={tt[j]}|{tt[j+1]}']=1.
            for k,pat in SIGNALS.items():
                for side,lx in [('L',l[-60:]),('R',r[:60]),('prev',prev),('next',nxt)]:
                    if pat.search(lx):d[f'{k}:{side}']=1.;d[f'{v}|{k}:{side}']=1.
            for expr in ('торг','уступ','скид','достав','обмен','доплат','бюджет','готов','забер','возьм','купл','отдад','предлож','догово','за ','до ','максим','цена','стоит','км','час','метр','год','размер'):
                if expr in l[-75:].lower():d['left='+expr]=1.;d[v+'|left='+expr]=1.
                if expr in r[:75].lower():d['right='+expr]=1.;d[v+'|right='+expr]=1.
            sparse.append(d);records.append(raw);labels.append(int(raw==row.get('target','NONE')))
        starts.append(len(records))
    return (text,context,local,sparse),np.array(labels,dtype=np.int8),records,np.array(starts)

class RankModel:
    def __init__(self):
        self.char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=130000,dtype=np.float32)
        self.word=TfidfVectorizer(ngram_range=(1,3),token_pattern=r'(?u)\b\w+\b|[^\w\s]',min_df=3,sublinear_tf=True,max_features=100000,dtype=np.float32)
        self.local=TfidfVectorizer(analyzer='char',ngram_range=(2,6),min_df=3,sublinear_tf=True,max_features=120000,dtype=np.float32)
        self.dv=DictVectorizer(dtype=np.float32)
        self.cls=LogisticRegression(C=5,solver='liblinear',max_iter=150,random_state=42)
        self.rank=LogisticRegression(C=5,solver='liblinear',max_iter=150,random_state=42)
    def matrix(self,f,fit=False):
        t,c,l,d=f
        if fit:return hstack((self.char.fit_transform(t),self.word.fit_transform(c),self.local.fit_transform(l),self.dv.fit_transform(d)),format='csr')
        return hstack((self.char.transform(t),self.word.transform(c),self.local.transform(l),self.dv.transform(d)),format='csr')
    def fit(self,f,y,starts):
        X=self.matrix(f,True);self.cls.fit(X,y)
        pa=[];pb=[];weights=[]
        for lo,hi in zip(starts[:-1],starts[1:]):
            pos=[i for i in range(lo,hi) if y[i]];neg=[i for i in range(lo,hi) if not y[i]]
            if pos and neg:
                for a in pos:
                    for b in neg:
                        pa.append(a);pb.append(b);weights.append(1./len(pos))
        D=X[pa]-X[pb];w=np.array(weights,dtype=np.float32)*.6
        self.rank.fit(vstack([X,D,-D],format='csr'),np.concatenate([y,np.ones(len(pa)),np.zeros(len(pa))]),sample_weight=np.concatenate([np.ones(len(y)),w,w]))
    def score(self,f):
        if not len(f[0]):return np.zeros((0,2))
        X=self.matrix(f);return np.stack([self.cls.predict_proba(X)[:,1],self.rank.predict_proba(X)[:,1]],axis=1)

def indices_for(starts, ids):return np.concatenate([np.arange(starts[i],starts[i+1]) for i in ids])
def take_features(f,indices):return tuple([x[i] for i in indices] for x in f)
def subset_starts(starts,ids):return np.r_[0,np.cumsum([starts[i+1]-starts[i] for i in ids])]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--folds',type=int,default=5);args=parser.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    train=read(args.data_dir/'train.csv');val=read(args.data_dir/'val.csv');test=read(args.data_dir/'test.csv');print('Preparing expanded candidates and features',flush=True)
    f,y,r,s=features(train);fv,yv,rv,sv=features(val);ft,yt,rt,st=features(test)
    print('Train candidates',len(y),'positives',int(y.sum()),'val coverage',sum(any(rv[j]==row['target'] for j in range(sv[i],sv[i+1])) for i,row in enumerate(val) if row['target']!='NONE'),flush=True)
    oof=np.zeros((len(y),2));vs=np.zeros((len(yv),2));ts=np.zeros((len(yt),2));groups=[x['payload'] for x in train]
    strata=[x['vertical']+'|'+str(x['target']!='NONE') for x in train]
    if args.folds==1:
        a,b=train_test_split(np.arange(len(train)),test_size=.2,random_state=42,stratify=strata);splits=[(a,b)]
    else:splits=list(StratifiedGroupKFold(n_splits=args.folds,shuffle=True,random_state=42).split(train,strata,groups))
    for j,(a,b) in enumerate(splits):
        ia=indices_for(s,a);ib=indices_for(s,b);m=RankModel();m.fit(take_features(f,ia),y[ia],subset_starts(s,a));oof[ib]=m.score(take_features(f,ib));vs+=m.score(fv)/len(splits);ts+=m.score(ft)/len(splits);print('Finished fold',j+1,flush=True)
    chosen=None;score=-1
    for w in (0.,.5,1.):
        v=oof[:,0]*(1-w)+oof[:,1]*w;top=best(v,r,s)
        if args.folds==1: rr=[train[i] for i in b];tt=[top[i] for i in b]
        else:rr=train;tt=top
        th=thresholds(rr,tt);d,m=metric(rr,classify(rr,tt,th));print('Internal weight',w,m,{k:round(z['f1'],4) for k,z in d.items()},flush=True)
        if m>score:chosen=(w,th);score=m
    w,th=chosen;print('Selected weight',w,'thresholds',th,flush=True)
    vp=best(vs[:,0]*(1-w)+vs[:,1]*w,rv,sv);pred=classify(val,vp,th);metrics,macro=metric(val,pred);print('External validation',json.dumps({'categories':metrics,'macro_f1':macro},ensure_ascii=False),flush=True)
    write(args.out_dir/'val_candidates.csv',val,vp,pred);tp=best(ts[:,0]*(1-w)+ts[:,1]*w,rt,st);testpred=classify(test,tp,th);write(args.out_dir/'test_candidates.csv',test,tp,testpred)
    with open(args.out_dir/'answer.csv','w',encoding='utf-8',newline='') as h:
        ww=csv.writer(h);ww.writerow(['chat_id','target_price']);ww.writerows((row['chat_id'],prediction) for row,prediction in zip(test,testpred))
    with open(args.out_dir/'metrics.json','w') as h:json.dump({'validation':metrics,'macro_f1':macro,'thresholds':th,'ranking_weight':w,'internal_f1':score},h,indent=2)
if __name__=='__main__':main()
