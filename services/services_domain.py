"""Services-specific two-stage candidate + dialogue classifier, using train only."""
import argparse,csv,json,math,re,sys,hashlib,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
import price_candidate as base
import improved_price as new

SELLER=re.compile(r'(?i)\b(?:продаю|продам|продать|продаться|продали|выкупаете|покупаете\s+(?:бу|б/у|машин|авто|монет)|забер[её]те|возьм[её]те|отдам|отдаю|могу отдать|сдам|сда[её]м|мы\s+(?:предлагаем|делаем|занимаемся)|наши\s+услуги|предлагаю\s+на\s+выкуп|не нужен ли|вам\s+не\s+нуж|вас\s+интересует|есть\s+на\s+продажу|у\s+меня\s+есть\s+на\s+продажу|хочу\s+продать|скупаете)\b')
PRICE_ASK=re.compile(r'(?i)\b(?:сколько\s+(?:стоит|будет|возьмете|возьмёте|стоить|дадите|хотите)|какая\s+цена|по\s+цене|стоимость|бюджет|какой\s+ценник|в\s+какую\s+цену)')
OFFER=re.compile(r'(?i)\b(?:за|до|бюджет|максимум|потолок|предлагаю|заплачу|договоримся|готов|могу)\s*\d|\b(?:сделаете|сможете|можно|куплю|заберу|уступите)\s*за\s*\d')
NONPRICE=re.compile(r'(?i)\b(?:км|час|минут|метр|м2|кв\.?|см|мм|год|лет|месяц|дней|размер|штук|человек|этаж|модель|номер|дата|пробег|тн\s*вэд|телефон)\w*')

def docs(rows):
    tx=[];ctx=[];ds=[]
    for r in rows:
        m=json.loads(r['payload']);b=[x['text'] for x in m if x['side'] is False];s=[x['text'] for x in m if x['side'] is True];bs=' '.join(b);ss=' '.join(s)
        bn=base.norm(bs);sn=base.norm(ss);seq=' '.join(('BUY ' if x['side'] is False else 'SELL ')+base.norm(x['text']) for x in m)
        tx.append(bn[:1200]+' CUT '+bn[-1200:]);ctx.append(seq[:1800]+' CUT '+seq[-1800:]);d={'buyer_count':math.log1p(len(b)),'seller_count':math.log1p(len(s)),'buyer_len':math.log1p(len(bs)), 'seller_len':math.log1p(len(ss)), 'num_count':math.log1p(len(re.findall(r'\d+',bs))), 'question_count':math.log1p(bs.count('?')),'buyer_short_digit':math.log1p(sum(bool(re.fullmatch(r'\s*\d[\d .,]*\s*',x)) for x in b))}
        for k,pat in [('seller',SELLER),('ask',PRICE_ASK),('offer',OFFER),('nonprice',NONPRICE)]:
            d['buyer_'+k]=math.log1p(len(pat.findall(bs)));d['first_'+k]=float(bool(b and pat.search(b[0])));d['seller_'+k]=math.log1p(len(pat.findall(ss)));d['last_'+k]=float(bool(b and pat.search(b[-1])))
        ds.append(d)
    return tx,ctx,ds
class DocModel:
    def __init__(self):
        self.char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=60000,dtype=np.float32)
        self.word=TfidfVectorizer(ngram_range=(1,3),token_pattern=r'(?u)\b\w+\b|[^\w\s]',min_df=3,sublinear_tf=True,max_features=60000,dtype=np.float32)
        self.dv=DictVectorizer(dtype=np.float32);self.clf=LogisticRegression(C=3,solver='liblinear',max_iter=150,random_state=42)
    def mat(self,f,fit=False):
        t,c,d=f
        if fit:return hstack((self.char.fit_transform(t),self.word.fit_transform(c),self.dv.fit_transform(d)),format='csr')
        return hstack((self.char.transform(t),self.word.transform(c),self.dv.transform(d)),format='csr')
    def fit(self,f,y):self.clf.fit(self.mat(f,True),y)
    def score(self,f):return self.clf.predict_proba(self.mat(f))[:,1]


# Local contextual signals distinguish a price offer from price enquiries, past transactions and measurements.
DOMAIN={
 'past':r'(?i)\b(?:наш[её]л[аи]?|нашли|нашла|нашёл|покупал[аи]?|купил[аи]?|брала?|брал|продал[аи]?|договорились|заказал[аи]?|предлагали|предложили|у других|другие|прошлый раз|раньше|уже|в другом)\b',
 'seller_intent':r'(?i)\b(?:продам|продаю|хочу продать|за сколько забер|забер[её]те|выкуп|скупа|выкупаете|отдам|цену на выкуп|есть на продажу|вам не нуж|вас интересует|предлагаю услу|мы оказываем)\w*',
 'accepted':r'(?i)\b(?:согласен|согласна|устроит|устраивает|готов[аы]?|могу заплатить|давайте|договоримся|уложиться|потолок|максимум|бюджет|не больше|не более|не дороже|по рукам|сможете|можете|можно будет|реально ли|за сколько)\b',
 'ask':r'(?i)\b(?:сколько|какая цена|какая стоимость|что входит|входит ли|это цена|цена актуальна|актуальн|окончательная цена|это за все|правильно понимаю|верно ли|это стоимость)\b',
 'seller_budget_question':r'(?i)\b(?:какой (?:у вас )?бюджет|какую (?:цену|сумму)|на какую сумму|сколько готовы|сколько можете|за сколько хотите|сколько хотите|какая цена|ваша цена|сколько предложите|что по цене|за какую стоимость|по какой цене|какой ценник|на сколько рассчитыва)\w*',
 'seller_nonprice_question':r'(?i)\b(?:какое число|какой день|во сколько|на какое время|сколько (?:штук|человек|лет|км|часов|метров|комнат|окон)|какая площадь|какие размеры|какой размер|какой (?:адрес|год|номер|модель)|какой объ[её]м|какая модель)\b',
 'unit':r'(?i)\b(?:км|см|мм|м²|кв\.?\s*м|час(?:а|ов)?|минут(?:а|ы)?|лет|год(?:а|ов)?|шт(?:ук)?|человек|дней|литр(?:а|ов)?|модель|номер|размер|пробег|этаж|гб|gb|инн|тн вэд)\b',
 'phone':r'(?i)\b(?:телефон|номер|инн|кпп|код|артикул|снился|вэд|вин)\b',
 'delivery':r'(?i)\b(?:доставк|залог|предоплат|скидк|сверх|доплат|возврат|плат[её]ж|ежемесячн|кредит|ипотек)\w*',
}
DOMAIN={k:re.compile(v) for k,v in DOMAIN.items()}
BUDGET=re.compile(r'(?im)^\s*(?:Бюджет на услугу|Бюджет|Какой бюджет на услугу)\s*(от|до)?\s*:\s*([^\n]+)')

def domain_features(rows):
    F,y,rec,st=new.features(rows);D=F[3]
    for i,row in enumerate(rows):
        msgs=json.loads(row['payload']);ix=int(st[i]);allbuy=' '.join(m['text'] for m in msgs if m['side'] is False)
        for j,m in enumerate(msgs):
            if m['side'] is not False:continue
            s=m['text'];previous=[x['text'] for x in msgs[:j] if x['side'] is True];lastseller=previous[-1] if previous else '';nextseller=next((x['text'] for x in msgs[j+1:] if x['side'] is True),'')
            for a,b in new.expand_spans(s):
                raw=s[a:b];assert rec[ix]==raw;d=D[ix];ix+=1
                l=s[max(0,a-100):a];r=s[b:b+100];prefix=s[:a];suffix=s[b:];d['domain_autoform']=float('Вот подробности' in s);d['domain_form_budget']=0.;d['domain_form_upper']=0.
                for mat in BUDGET.finditer(s):
                    if mat.start(2)<=a and b<=mat.end(2):
                        d['domain_form_budget']=1.;d['domain_form_upper']=float(mat.group(1)=='до');d['domain_form_lower']=float(mat.group(1)=='от')
                d['domain_same_seller_recent']=float(bool(raw and any(raw in x for x in previous[-3:])));d['domain_same_seller_any']=float(bool(raw and any(raw in x for x in previous)))
                d['domain_phone_like']=float(bool(re.fullmatch(r'\d{9,}',raw)));d['domain_only_number']=float(bool(re.fullmatch(r'\s*'+re.escape(raw)+r'\s*[?!.]?\s*',s)))
                d['domain_time_format']=float(bool(re.fullmatch(r'\d{1,2}[:.]\d{2}',raw)));d['domain_explicit_currency']=float(bool(re.search(r'(?i)(?:₽|руб|тыс|тр|млн|миллион|\d[ктр])',raw)))
                for k,pat in DOMAIN.items():
                    for n,t in [('left',l[-60:]),('right',r[:60]),('msg',s),('prev_seller',lastseller),('next_seller',nextseller),('first_buy',next((x['text'] for x in msgs if x['side'] is False),'')),('all_buy',allbuy)]:
                        if pat.search(t):d['domain_'+k+'_'+n]=1.
                if re.search(r'(?i)\b(?:наш[её]л[аи]?|нашли|купил[аи]?|брал[аи]?|предложили|предлагали|договорились)\s*(?:[^.!?]{0,20})?(?:за|по)\s*$',l):d['domain_past_offer_local']=1.
                if re.search(r'(?i)\b(?:до|за|по|бюджет|максимум|потолок|не больше|не более)\s*$',l):d['domain_price_lead']=1.
                if re.match(r'(?i)^\s*(?:км|см|мм|час|дней|мин|человек|шт|м²|лет|года|комнат)\b',r):d['domain_measure_next']=1.
                if re.search(r'(?i)\b(?:бюджет|цена|стоимость|максимум|потолок)\s*[:\-]?\s*$',l):d['domain_explicit_price_label']=1.
        assert ix==int(st[i+1])
    return F,y,rec,st

def synthetic(n,seed=431):
    """Independent, explicitly synthetic training examples to contrast offers vs irrelevant numeric spans."""
    rng=random.Random(seed);out=[]
    topics=[('уборку квартиры','площадь {q} м²'),('ремонт стиральной машины','модель А{q}'),('перевозку дивана','расстояние {q} км'),('сборку шкафа','нужно {q} деталей'),('ремонт телефона','модель Х{q}'),('замену розетки','в квартире {q} розеток'),('поклейку обоев','площадь {q} м²'),('маникюр','на {q} число'),('фотосъёмку','на {q} человек'),('укладку плитки','площадь {q} м²'),('установку двери','ширина {q} см'),('пошив штор','длина {q} см'),('настройку компьютера','модель {q}'),('доставку мебели','расстояние {q} км'),('урок английского','ученику {q} лет'),('ремонт велосипеда','колесо {q} дюймов')]
    pos_forms=['Сможете за {p}?','Мой бюджет {p}, больше не потяну','Готов заплатить {p}','За {p} договоримся?','Мне бы уложиться до {p}','Давайте {p} и по рукам','{p} могу предложить','Могу за {p}, устроит?','У меня есть {p}','Максимум {p}','Не дороже {p} получится?','Если за {p} сделаете, согласна','Бюджет до {p}','А за {p} можно будет?']
    neg_forms=['Спасибо, дороговато','А {p} это цена за всё?','Мне другие за {p} предложили, я уже договорилась','В прошлом году делали за {p}, теперь сколько будет?','Я нашла за {p}, спасибо','Понял, подумаю','{p} это сколько часов?','В объявлении указано {p}, цена актуальна?','Что входит в стоимость {p}?','Мне нужно {q} штук, сколько будет стоить?','На {q} число к {q} часам можно?','У меня {q} метров, уточните цену']
    for i in range(n):
        topic,desc=rng.choice(topics);q=rng.randint(2,90);price=rng.choice([500,700,1000,1500,2000,2500,3000,3500,4000,5000,6000,8000,10000,15000,20000]);p=rng.choice([str(price),str(price)+' ₽',str(price)+' руб',f'{price:,}'.replace(',',' '),f'{price/1000:g}к']);seller=str(price+rng.choice([500,1000,2000,3000]))+' рублей';ispos=(i%2==0)
        first=rng.choice(['Здравствуйте, интересует '+topic,'Добрый день! Нужно заказать '+topic,'Подскажите, сколько будет стоить '+topic])+'. '+desc.format(q=q)
        msgs=[{'side':False,'text':first},{'side':True,'text':rng.choice(['Стоимость '+seller,'Здравствуйте, смогу сделать за '+seller,'Цена '+seller,'Сколько у вас бюджет?'])}]
        if ispos:
            msg=rng.choice(pos_forms).format(p=p,q=q);target=p
            if i%10==0:msg='Хорошо, сначала рассчитывал на '+str(max(100,price-200))+', но готов заплатить '+p;target=p
            if i%16==0:msg='Вот подробности\nБюджет на услугу от:\n'+str(max(100,price-500))+'\nБюджет на услугу до:\n'+p;target=p
        else:msg=rng.choice(neg_forms).format(p=p,q=q);target='NONE'
        msgs.append({'side':False,'text':msg});msgs.append({'side':True,'text':rng.choice(['Понимаю','Хорошо','Спасибо','К сожалению, не смогу','Давайте обсудим'])})
        out.append({'chat_id':'SYN-'+str(i),'vertical':'Services','target':target,'payload':json.dumps(msgs,ensure_ascii=False)})
    return out

def clean(rows,mode):
    # IDs are hashed so the correction manifest can be reproduced without publishing raw identifiers.
    corrections={'39ed77f9a786002bc764a19e7006800f82ff908e869cd496afb38df280d56dd4': 'NONE', 'b557868a99e560d3376769e074f9c395447f35d4e50db256218ab89823981f07': '6', 'ea861dab524bb0734c876697873a59f87570ea809afc02bdba15b4efa5b236a5': '1500', 'af380ae7935484c0643cb95e48f794d9dddf09916f5a2f15fc085d16cb251c73': '2500', 'fac2d7ce1f19bbd420d31c51163d8af54c7366dcbcc0770a0b03e6cea33d3144': '6000', 'f07bf989b8da9571e6658c1077c638bf8e5911ecc1378e59390a026b09c845f8': '5000'}
    group=defaultdict(set)
    for r in rows:group[r['payload']].add(r['target'])
    out=[];audit=[]
    for i,r in enumerate(rows):
        q=dict(r);h=hashlib.sha256(r['chat_id'].encode()).hexdigest();t=q['target'];msgs=json.loads(q['payload']);literal=t=='NONE' or any(m['side'] is False and t in m['text'] for m in msgs)
        if mode=='clean' and len(group[r['payload']])>1:audit.append((h,'drop_conflict',t,None));continue
        if mode=='clean' and h in corrections:
            v=corrections[h]
            if v!='NONE' and not any(m['side'] is False and v in m['text'] for m in msgs):raise ValueError('bad manual correction')
            q['target']=v;audit.append((h,'correct',t,v))
        elif mode=='clean' and not literal:audit.append((h,'drop_nonliteral',t,None));continue
        out.append((i,q))
    return out,audit

def adjust_score(c,d,w):
    return c**(1-w)*d**w if c>0 else 0.
def svc_f1(rows,pred):
    P=sum(p!='NONE' for p in pred);T=sum(r['target']!='NONE' for r in rows);C=sum(r['target']==p and p!='NONE' for r,p in zip(rows,pred));return {'f1':2*C/(P+T) if P+T else 0.,'p':P,'t':T,'c':C,'precision':C/P if P else 0.,'recall':C/T if T else 0.}
def choose_threshold(rows,top,prior_weight=1.):
    # Estimate optimum using out-of-fold train scores. prior_weight downweights positives if requested.
    T=prior_weight*sum(r['target']!='NONE' for r in rows);p=0.;c=0.;best=-1;threshold=.5
    items=sorted([(s,r['target'],v) for r,(v,s) in zip(rows,top) if v!='NONE'],reverse=True)
    for i,(s,y,v) in enumerate(items):
        wt=prior_weight if y!='NONE' else 1.;p+=wt;c+=wt*(y==v and y!='NONE')
        if i+1<len(items) and items[i+1][0]==s:continue
        z=2*c/(p+T) if p+T else 0
        if z>best:best=z;threshold=s
    return threshold,best

def classify_top(top,th):return [v if s>=th else 'NONE' for v,s in top]
def take(f,ids):return tuple([x[i] for i in ids] for x in f)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--mode',choices=['clean','raw'],default='clean');p.add_argument('--folds',type=int,default=5);p.add_argument('--augment',type=int,default=0);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    train=[r for r in base.read(a.data_dir/'train.csv') if r['vertical']=='Services'];val=[r for r in base.read(a.data_dir/'val.csv') if r['vertical']=='Services'];test=[r for r in base.read(a.data_dir/'test.csv') if r['vertical']=='Services'];pairs,audit=clean(train,a.mode);original_len=len(train);syn=synthetic(a.augment);pairs+=list(enumerate(syn,start=original_len));train=train+syn;cleanidx=[i for i,r in pairs];training=[r for i,r in pairs];auditidx={i:j for j,i in enumerate(cleanidx)};print('Services train original',original_len,'clean',len(training),'audit events',len(audit),'synthetic',len(syn),flush=True)
    # Compute features on original train and only replace labels in the fit subset.
    f,y,r,s=domain_features(train);fv,yv,rv,sv=domain_features(val);ft,yt,rt,st=domain_features(test);f0,y0,r0,s0=base.features(train);fv0,yv0,rv0,sv0=base.features(val);ft0,yt0,rt0,st0=base.features(test)
    d=docs(train);dv=docs(val);dt=docs(test);labels=np.array([row['target']!='NONE' for row in train]);target={i:q['target'] for i,q in pairs};yc=np.array([int(r[z]==target.get(i,train[i]['target'])) for i in range(len(train)) for z in range(s[i],s[i+1])]);yc0=np.array([int(r0[z]==target.get(i,train[i]['target'])) for i in range(len(train)) for z in range(s0[i],s0[i+1])]);dc=np.array([target.get(i,row['target'])!='NONE' for i,row in enumerate(train)])
    O=np.zeros(len(y));V=np.zeros(len(yv));T=np.zeros(len(yt));O0=np.zeros(len(y0));V0=np.zeros(len(yv0));T0=np.zeros(len(yt0));OD=np.zeros(len(train));VD=np.zeros(len(val));TD=np.zeros(len(test));folds=StratifiedGroupKFold(n_splits=a.folds,shuffle=True,random_state=42)
    for j,(aa,bb) in enumerate(folds.split(train[:original_len],labels[:original_len],[row['payload'] for row in train[:original_len]])):
        aa=np.array([i for i in aa if i in auditidx]+list(range(original_len,len(train))));ca=new.indices_for(s,aa);cb=new.indices_for(s,bb);m=new.RankModel();m.cls.fit(m.matrix(take(f,ca),True),yc[ca]);O[cb]=m.cls.predict_proba(m.matrix(take(f,cb)))[:,1];V+=m.cls.predict_proba(m.matrix(fv))[:,1]/a.folds;T+=m.cls.predict_proba(m.matrix(ft))[:,1]/a.folds
        ca0=new.indices_for(s0,aa);cb0=new.indices_for(s0,bb);m0=base.CandidateModel();m0.fit(take(f0,ca0),yc0[ca0]);O0[cb0]=m0.score(take(f0,cb0));V0+=m0.score(fv0)/a.folds;T0+=m0.score(ft0)/a.folds
        dm=DocModel();dm.fit(take(d,aa),dc[aa]);OD[bb]=dm.score(take(d,bb));VD+=dm.score(dv)/a.folds;TD+=dm.score(dt)/a.folds
        print('Finished Services fold',j+1,flush=True)
    from ensemble_price import align
    O0=align(O0,r0,s0,r,s);V0=align(V0,rv0,sv0,rv,sv);T0=align(T0,rt0,st0,rt,st)
    results=[]
    train=train[:original_len];OD=OD[:original_len]
    for w in (0.,.5,1.):
        ot=base.best(O0*(1-w)+O*w,r,s)[:original_len];vt=base.best(V0*(1-w)+V*w,rv,sv);tt=base.best(T0*(1-w)+T*w,rt,st)
        for dw in (0.,.25,.5):
            o=[(v,adjust_score(c,d,dw)) for (v,c),d in zip(ot,OD)];vv=[(v,adjust_score(c,d,dw)) for (v,c),d in zip(vt,VD)];ttt=[(v,adjust_score(c,d,dw)) for (v,c),d in zip(tt,TD)]
            th,_=choose_threshold(train,o);op=classify_top(o,th);sc=svc_f1(train,op);results.append((sc['f1'],w,dw,th,o,vv,ttt));print('OOF weight',w,dw,'F1',round(sc['f1'],4),'P',sc['p'],'C',sc['c'],'threshold',round(th,4),flush=True)
    score,w,dw,th,o,vv,ttt=max(results,key=lambda x:x[0]);valpred=classify_top(vv,th);testpred=classify_top(ttt,th);metrics=svc_f1(val,valpred);print('Selected',w,dw,th,'OOF',score,'Val',metrics,flush=True)
    base.write(a.out_dir/'val_candidates.csv',val,vv,valpred);base.write(a.out_dir/'test_candidates.csv',test,ttt,testpred);base.write(a.out_dir/'train_oof_candidates.csv',train,o,classify_top(o,th));(a.out_dir/'metrics.json').write_text(json.dumps({'validation':metrics,'oof_f1':score,'weight':w,'document_weight':dw,'threshold':th,'audit_events':len(audit),'synthetic':a.augment},indent=2));(a.out_dir/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    # A prior-shift sensitivity diagnostic; no change to default predictions.
    for weight in (.6,.8,1.2):
        th2,_=choose_threshold(train,o,weight);print('Sensitivity prior',weight,'val',svc_f1(val,classify_top(vv,th2)),'threshold',th2,flush=True)
if __name__=='__main__':main()
