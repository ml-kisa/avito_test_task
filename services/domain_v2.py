"""Conservative extra train audit and general candidate coverage extension."""
import re, json, hashlib, sys
from pathlib import Path
import numpy as np
import services_domain as domain
import improved_price as new
from services_domain import DOMAIN

# Additional audit after reading contextual disagreements. IDs are hashed.
_EXTRA={
'3c39c57802045c9363b9e7666e192a586a4371754a125250cab9b0f34491c476':'NONE', # requested loan principal, not price
'da199f274a244b759cf173887de3ff7334b6c2d7a29325f5397b50d3fe0dc986':'NONE', # explicit refusal at the amount
'409e8f255c1d41e219dfe613588e0ae224b7262fbda03326bae0085f0ba34bf4':'NONE', # recommendation for listing price, not purchase offer
'52c329cfb705fc281645f33e8fe516ba255d16f7a13ee6b534847f12face053f':'NONE', # question about listing price; quote corrected by seller
'51cfc2c0f05259e040b5f9268b3702d7b994da1e2cc222c3cf0af3c03155ebf8':'NONE', # asks whether an advertised price is correct, then rejects it
'6e163936b86a8292b5f9f1eca671a3ae458c0e119dd72b37d173cf4222de813d':'NONE', # listing price complaint, no own offer
'd08807918a3eca8d3697eef4525f5bd522612315eddaa75659fafc849df5b0ec':'30000', # explicit corrected total rather than partial digit substring
}
_old_clean=domain.clean
def clean(rows,mode):
    pairs,audit=_old_clean(rows,mode);out=[]
    for i,r in pairs:
        h=hashlib.sha256(r['chat_id'].encode()).hexdigest();t=r['target']
        if mode=='clean' and h in _EXTRA:
            q=dict(r);target=_EXTRA[h]
            assert target=='NONE' or any(m['side'] is False and target in m['text'] for m in json.loads(q['payload']))
            q['target']=target;audit.append((h,'correct',t,target));out.append((i,q))
        else:out.append((i,r))
    return out,audit

_old_expand=new.expand_spans
PREFIX=re.compile(r'(?i)\b(?:тысяч(?:а|и|у)?|тыс\.?|тыщ(?:а|и)?|миллион(?:а|ов)?|млн\.?|мил\.?|рублей|рубля|руб\.?|пару|пар[ау])\s+(?:в\s+)?(?:\d+(?:[.,]\d+)?|один|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|[тк])\b')
SUF=re.compile(r'(?i)^(?:\s*(?:за\s+(?:человека|штуку|единицу|км|метр|квадрат|куб|комплект)|с\s+(?:человека|штуки)|/\s*(?:час|ч\b|км|шт|м2|м²|кв\.?\s*м)|камень|\+\- |\+\-|±|тым|ток))')
DIGITS=re.compile(r'(?<!\d)\d+(?:[.,]\d+)?')
def expand(s):
    out=set(_old_expand(s))
    for m in PREFIX.finditer(s):out.add(m.span())
    for m in DIGITS.finditer(s):
        a,b=m.span();out.add((a,b))
        # Also recognize a component after a space/punctuation in a combined match.
        for su in (new.SUF.match(s[b:]),SUF.match(s[b:])):
            if su:out.add((a,b+su.end()))
    for a,b in list(out):
        su=SUF.match(s[b:])
        if su:
            e=b+su.end()
            while e>b and s[e-1].isspace():e-=1
            if e>b:out.add((a,e))
    return sorted(out)

_old_features=domain.domain_features
def features(rows):
    F,y,R,S=_old_features(rows);D=F[3]
    for i,row in enumerate(rows):
        msgs=json.loads(row['payload']);ix=int(S[i]);b=[m['text'] for m in msgs if m['side'] is False];ss=' '.join(m['text'] for m in msgs if m['side'] is True)
        role=re.search(r'(?i)\b(?:скупаете|скупаите|выкупаете|выкуп|скупка|покупаете|хочу продать|хотел продать|продаю|предлагаю на выкуп|есть на продажу|собираюсь продать|нужно срочно продать|сколько забер[её]те|сколько возьм[её]те|сколько купите)\b',' '.join(b[:2]))
        role2=re.search(r'(?i)\b(?:сколько (?:вы )?хотите за|сколько хотите продать|за сколько готовы продать|за сколько продаете|за сколько продаёте|сколько хотите получить|мы (?:скупаем|покупаем|выкупаем)|готовы (?:купить|забрать|выкупить|предложить)|за сколько отдадите)\b',ss)
        for j,m in enumerate(msgs):
            if m['side'] is not False:continue
            t=m['text'];prev=next((x['text'] for x in reversed(msgs[:j]) if x['side'] is True),'');nxt=next((x['text'] for x in msgs[j+1:] if x['side'] is True),'')
            for a,b2 in expand(t):
                d=D[ix];raw=t[a:b2];assert raw==R[ix];ix+=1
                l=t[max(0,a-80):a];r=t[b2:b2+80];d['domain_role_first']=float(bool(role));d['domain_role_seller']=float(bool(role2));d['domain_role_both']=float(bool(role and role2))
                d['domain_prefix_currency']=float(bool(PREFIX.fullmatch(raw)))
                d['domain_unit_suffix']=float(bool(SUF.search(raw)))
                d['domain_standalone_price']=float(bool(re.fullmatch(r'\s*'+re.escape(raw)+r'\s*[?!.]?\s*',t)))
                d['domain_refusal_local']=float(bool(re.search(r'(?i)(?:дорого|дороговато|не потяну|откажусь|не готов|не устроит|не подходит|не буду платить|не приемлем|слишком дорого)',l[-40:]+' '+r[:40])))
                d['domain_refusal_right']=float(bool(re.search(r'(?i)(?:дорого|дороговато|не потяну|откажусь|не готов|не устроит|не подходит|не буду платить|слишком дорого)',r[:50])))
                d['domain_refusal_left']=float(bool(re.search(r'(?i)(?:дорого|дороговато|не потяну|откажусь|не готов|не устроит|не подходит|не буду платить|слишком дорого)',l[-50:])))
                d['domain_listing']=float(bool(re.search(r'(?i)\b(?:в объявлении|указано|написано|на сайте|цена актуальна|это цена|правильно понимаю)\b',t)))
                d['domain_reply_budget']=float(bool(DOMAIN['seller_budget_question'].search(prev)))
                d['domain_reply_number']=d['domain_reply_budget']*d['domain_standalone_price']
                d['domain_question_offer']=float(bool(re.search(r'(?i)(?:можно|сможете|устроит|реально|договор|возьм[её]те|забер[её]те|уступите|подойд[её]т|сделаете)',l[-45:]+' '+r[:45]) and re.search(r'(?i)(?:за|до|по)\s*$',l)))
                d['domain_other_offer']=float(bool(re.search(r'(?i)\b(?:друг(?:ой|ие|ая|им)|наш[её]л[аи]?|нашли|предлагали|предложили|договорил[аи]?сь)\b',t)))
                d['domain_corrected_amount']=float(bool(re.search(r'(?i)(?:опечат|ошиб|неправильно|точнее|вернее|имел[аи]? в виду)',t)))
                d['domain_explicit_budget']=float(bool(re.search(r'(?i)(?:рассчитыва|расчитыва|бюджет|выдел|готов[аы]? (?:платить|оплатить)|потолок|максимум|уложиться)',l[-40:]+' '+r[:40])))
                d['domain_seller_reject']=float(bool(re.search(r'(?i)\b(?:дорого|мало|не получится|не смогу|не сможем|не интерес|не подходит|не реально|нереально|не договор)',nxt)))
                d['domain_loan_question']=float(bool(re.search(r'(?i)\b(?:какая сумма нужна|сколько нужно денег|сумма кредита|сумма займа|размер кредита|ежемесячный платеж|ежемесячный платёж)\b',prev)))
        assert ix==int(S[i+1])
    return F,y,R,S

def install():
    new.expand_spans=expand
    domain.domain_features=features
    domain.clean=clean
if __name__=='__main__':
    install()
    domain.main()
