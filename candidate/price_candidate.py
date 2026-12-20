"""Supervised candidate extraction; no language-model inference. Train and tune on train.csv only."""
import argparse, csv, json, math, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

CATS = ('Goods','Transport','Realty','Services')
SPACE = r'[ \u00a0\u202f]'
CORE = rf'(?:\d+(?:(?:{SPACE}|[.\'’])\d{{3}})+|\d+(?:[.,]\d+)?)'
NUM = re.compile(rf'(?<!\d){CORE}', re.I)
# Suffixes are separated into pieces so that both bare numbers and exact currency spans remain available.
SUFFIX = re.compile(rf'^{SPACE}*(?:тысяч(?:ами|ах|ам|ей|а|и|у)?|тыс\.?|тыщ(?:а|и|у)?|миллион(?:ов|а|у)?|млн\.?|мл\.?|мил\.?|лям(?:а|ов)?|т\.?{SPACE}*р\.?|тр\.?|рублей|рубля|рубль|руб\.?|usd|eur|доллар(?:ов|а)?|₽|€|\$|[кkтmмрp])\b|^'+SPACE+r'*[₽€$]', re.I)
PERIOD = re.compile(rf'^{SPACE}*(?:/\s*(?:мес\.?|сут\.?|час)|в\s+(?:месяц|день|час|сутки)|за\s+(?:месяц|день|час|сутки))', re.I)
WORDS = re.compile(r'(?<![\w])(?:один|одна|одно|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|полтинник|сотк[ауы]|тысяч[ауи]|миллион(?:а|ов)?|лям(?:а|ов)?)(?:\s+(?:тысяч[ауи]?|миллион(?:а|ов)?|рублей|рубля|рубль|тыс\.?))?(?![а-яё])',re.I)
DIGITS = re.compile(r'\d+(?:[.,]\d+)?')

def norm(s):
    s = s.lower().replace('ё','е')
    s = DIGITS.sub(' NUM ',s)
    return ' '.join(s.split())

def spans(s):
    out=set()
    for m in NUM.finditer(s):
        a,b=m.span(); ends={b}
        p=b
        for _ in range(2):
            su=SUFFIX.match(s[p:])
            if su is None or not su.end():break
            p+=su.end(); ends.add(p)
            if s[p-1:p]=='.':ends.add(p-1)
            if p<len(s) and s[p].isalpha():break
        for e in list(ends):
            su=PERIOD.match(s[e:])
            if su:ends.add(e+su.end())
        # Numeric components inside grouped/compound amounts are also candidates.
        for k in re.finditer(r'\d+',m.group()):
            if k.end()<len(m.group()) and s[a+k.end():a+k.end()+1] in ' \u00a0\u202f':ends.add(a+k.end())
        for e in ends:
            if e>a:out.add((a,e))
    for m in WORDS.finditer(s):
        out.add(m.span())
        if ' ' in m.group():out.add((m.start(),m.start()+len(m.group().split()[0])))
    return sorted(out)

def amount(s):
    n=re.search(r'\d[\d \u00a0\u202f.,\'’]*',s)
    if n is None:return 0.
    raw=re.sub(r"[ \u00a0\u202f'’]",'',n.group()).rstrip('.,')
    if raw.count('.')>1 or re.fullmatch(r'\d{1,4}(?:\.\d{3})+',raw):raw=raw.replace('.','')
    if raw.count(',')>1 or re.fullmatch(r'\d{1,4}(?:,\d{3})+',raw):raw=raw.replace(',','')
    try:v=float(raw.replace(',','.'))
    except ValueError:return 0.
    if re.search(r'(?:млн|миллион|лям|\d\s*[мm](?![а-яёa-z]))',s,re.I):v*=10**6
    elif re.search(r'(?:тыс|тыщ|тр\b|т\.?\s*р|\d\s*[кkт](?![а-яёa-z]))',s,re.I):v*=1000
    return min(v,1e15)

def features(rows):
    records=[]; starts=[0]; labels=[]; text=[]; context=[]; sparse=[]
    for row in rows:
        v=row['vertical']; messages=json.loads(row['payload']); cand=[]
        for i,m in enumerate(messages):
            if m['side'] is not False:continue
            s=m['text']
            for a,b in spans(s):
                raw=s[a:b];cand.append((i,a,b,raw,amount(raw)))
        maxamt=max((c[4] for c in cand),default=0)
        cand_count=len(cand); buyer_count=sum(m['side'] is False for m in messages)
        for i,a,b,raw,amt in cand:
            s=messages[i]['text']; l=s[max(0,a-120):a]; r=s[b:b+120]
            # Keep candidate surface form shape but mask actual digits in lexical context.
            shape=re.sub(r'\d','9',raw.lower()); left=norm(l); right=norm(r); nr=norm(raw)
            marked=left+' CAND '+nr+' ENDCAND '+right
            prev=' '.join(('BUY ' if not m['side'] else 'SELL ')+norm(m['text'][-180:]) for m in messages[max(0,i-2):i])
            nxt=' '.join(('BUY ' if not m['side'] else 'SELL ')+norm(m['text'][:180]) for m in messages[i+1:i+3])
            text.append(marked)
            context.append(v+' '+prev+' CUR '+marked+' NEXT '+nxt)
            d={'cat='+v:1.,'shape='+shape:1.,'catshape='+v+'|'+shape:1., 'logamount':math.log1p(amt)/5,'max_rel':math.log1p(amt)/max(math.log1p(maxamt),1.),'max_amt':float(amt==maxamt), 'msg_pos':i/max(len(messages)-1,1),'char_pos':a/max(len(s),1), 'char_end':b/max(len(s),1),'cand_count':math.log1p(cand_count),'buyer_count':math.log1p(buyer_count),'msg_len':math.log1p(len(s)), 'span_len':math.log1p(len(raw)), 'n_digits':sum(c.isdigit() for c in raw)/8., 'numeric_only':float(bool(re.fullmatch(r'[\d., \u00a0\u202f]+',raw))), 'question':float('?' in s),'has_other_nums':float(bool(re.search(r'\d',l+r))), 'first_msg':float(i==0),'last_msg':float(i==len(messages)-1), 'left_boundary='+str(l[-1:] or '^'):1., 'right_boundary='+str(r[:1] or '$'):1.}
            # Category-conditioned amount and length features.
            d['amount_'+v]=d['logamount'];d['max_'+v]=d['max_rel']
            for expr in ('торг','уступ','скид','достав','обмен','доплат','бюджет','готов','забер','возьм','купл','отдад','предлож','догово','за ','до ','максим','цена','стоит','км','час','метр','год','размер'):
                if expr in l[-75:].lower():d['left='+expr]=1.;d[v+'|left='+expr]=1.
                if expr in r[:75].lower():d['right='+expr]=1.;d[v+'|right='+expr]=1.
            sparse.append(d);records.append(raw);labels.append(int(raw==row.get('target','NONE')))
        starts.append(len(records))
    return (text,context,sparse),np.array(labels,dtype=np.int8),records,np.array(starts)

class CandidateModel:
    def __init__(self):
        self.char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=130000,dtype=np.float32)
        self.word=TfidfVectorizer(ngram_range=(1,3),token_pattern=r'(?u)\b\w+\b|[^\w\s]',min_df=3,sublinear_tf=True,max_features=110000,dtype=np.float32)
        self.dv=DictVectorizer(dtype=np.float32)
        self.model=LogisticRegression(C=8,solver='liblinear',max_iter=150,random_state=42)
    def matrix(self,f,fit=False):
        t,c,d=f
        if fit:return hstack((self.char.fit_transform(t),self.word.fit_transform(c),self.dv.fit_transform(d)),format='csr')
        return hstack((self.char.transform(t),self.word.transform(c),self.dv.transform(d)),format='csr')
    def fit(self,f,y):self.model.fit(self.matrix(f,True),y)
    def score(self,f):return self.model.predict_proba(self.matrix(f))[:,1] if len(f[0]) else np.array([])

def best(scores,records,starts):
    out=[]
    for a,b in zip(starts[:-1],starts[1:]):
        if b<=a:out.append(('NONE',0.));continue
        idx=a+int(np.argmax(scores[a:b]));out.append((records[idx],float(scores[idx])))
    return out

def metric(rows,pred):
    dd={}
    for v in CATS:
        z=[(r['target'],p) for r,p in zip(rows,pred) if r['vertical']==v]
        P=sum(p!='NONE' for y,p in z);T=sum(y!='NONE' for y,p in z);C=sum(y==p and y!='NONE' for y,p in z)
        dd[v]={'f1':2*C/(P+T) if P+T else 0,'p':P,'t':T,'c':C,'precision':C/P if P else 0,'recall':C/T if T else 0}
    return dd,sum(d['f1'] for d in dd.values())/len(dd)

def thresholds(rows,top):
    result={}
    for v in CATS:
        z=[(r['target'],p,s) for r,(p,s) in zip(rows,top) if r['vertical']==v]
        T=sum(y!='NONE' for y,p,s in z); pp=0;cc=0; bestscore=-1;threshold=.5
        vals=sorted((s,y,p) for y,p,s in z if p!='NONE')[::-1]
        for i,(s,y,p) in enumerate(vals):
            pp+=1;cc+=int(y==p and y!='NONE')
            if i+1<len(vals) and vals[i+1][0]==s:continue
            score=2*cc/(pp+T) if pp+T else 0
            if score>bestscore:bestscore=score;threshold=s
        result[v]=threshold
    return result

def classify(rows,top,th):return [p if s>=th[r['vertical']] else 'NONE' for r,(p,s) in zip(rows,top)]
def read(path):
    with open(path,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def write(path,rows,top,pred):
    with open(path,'w',encoding='utf-8',newline='') as h:
        w=csv.writer(h);w.writerow(['chat_id','vertical','candidate','score','target_price']);w.writerows((r['chat_id'],r['vertical'],p,s,y) for r,(p,s),y in zip(rows,top,pred))

def indices_for(starts, ids):
    return np.concatenate([np.arange(starts[i],starts[i+1]) for i in ids])

def take_features(f,indices):
    return tuple([x[i] for i in indices] for x in f)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--folds',type=int,default=5);args=parser.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    train=read(args.data_dir/'train.csv');val=read(args.data_dir/'val.csv');test=read(args.data_dir/'test.csv')
    print('Preparing candidate spans',flush=True)
    f,y,r,s=features(train);fv,yv,rv,sv=features(val);ft,yt,rt,st=features(test)
    print('Train candidates',len(y),'positives',int(y.sum()),flush=True)
    oof=np.zeros(len(y));vs=np.zeros(len(yv));ts=np.zeros(len(yt));folds=StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=42)
    for i,(a,b) in enumerate(folds.split(train,[x['vertical']+'|'+str(x['target']!='NONE') for x in train])):
        ia=indices_for(s,a);ib=indices_for(s,b);m=CandidateModel();m.fit(take_features(f,ia),y[ia]);oof[ib]=m.score(take_features(f,ib));vs+=m.score(fv)/args.folds;ts+=m.score(ft)/args.folds
        print('Finished fold',i+1,flush=True)
    top=best(oof,r,s);th=thresholds(train,top);print('OOF thresholds',th,flush=True)
    print('OOF',metric(train,classify(train,top,th)),flush=True)
    vp=best(vs,rv,sv);pred=classify(val,vp,th);metrics,macro=metric(val,pred);print('External validation',json.dumps({'categories':metrics,'macro_f1':macro},ensure_ascii=False),flush=True)
    write(args.out_dir/'val_candidates.csv',val,vp,pred)
    tp=best(ts,rt,st);testpred=classify(test,tp,th);write(args.out_dir/'test_candidates.csv',test,tp,testpred)
    with open(args.out_dir/'answer.csv','w',encoding='utf-8',newline='') as h:
        w=csv.writer(h); w.writerow(['chat_id','target_price']); w.writerows((row['chat_id'],prediction) for row,prediction in zip(test,testpred))
    with open(args.out_dir/'metrics.json','w') as h:json.dump({'validation':metrics,'macro_f1':macro,'thresholds':th},h,indent=2)
if __name__=='__main__':main()
