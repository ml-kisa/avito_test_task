"""Services adaptation: contrastive synthetic contexts for budget, scheduling and price rejection."""
import re, json,random,math
from pathlib import Path
import services_domain as domain
import domain_v2
import improved_price as new
from services_domain import DOMAIN

_original_synthetic=domain.synthetic
def synthetic(n,seed=431):
    old=_original_synthetic(n//2,seed);rng=random.Random(seed+87);out=[]
    topics=[('покраска стены','площадь {q} кв м'),('монтаж светильника','потолок {q} см'),('перевозка мебели','расстояние {q} км'),('настройка ноутбука','память {q} гб'),('аренда зала','на {q} человек'),('урок с репетитором','ученику {q} лет'),('фотосессия','длительность {q} минут'),('ремонт холодильника','модель {q}'),('установка мебели','нужно {q} деталей'),('стрижка','длина {q} см'),('прокат оборудования','на {q} число'),('доставка вещей','{q} коробок'),('пошив', 'размер {q}'),('услуги дизайнера','{q} страниц')]
    accepted=[
        'По бюджету ориентир {p}. В эту сумму реально уложиться?',
        'Рассчитываю на {p}, больше сейчас нет.',
        'Думала примерно в пределах {p}, сможете сделать?',
        'Предпочтительно ближе к {p}, если получится.',
        'Потолок бюджета {p}.',
        'Мне комфортно {p}.',
        'Если стоимость {p}, то запишите на завтра пожалуйста.',
        '{p} за работу, правильно? Если так, то готовы заказать.',
        'Общая сумма {p}? Тогда давайте согласуем время.',
        'Возможно за {p} на следующей неделе, есть свободное время?',
        'Хотела потратить порядка {p}, можно подобрать вариант?',
        'Если получится в пределах {p}, мы согласны.',
        'Примерно {p} планировал, какая дата свободна?',
        'Наш бюджет где-то {p}.',
        'Устроит {p}, остальные вопросы решим на месте.',
        'Предлагали за {p}, по такой сумме готов заказать и у вас.',
        'Могут сделать за {p}; эта сумма подходит, вы сможете за нее?',
        'По стоимости до {p} было бы отлично.',
        'Можно за {p} на час, получится?',
        'У меня на это есть {p}, вас устроит?']
    rejected=[
        'В объявлении было указано {p}. Это минимальная цена?',
        'Цена {p}? Нет, для нас это слишком дорого.',
        'Если будет {p}, тогда придется отказаться.',
        'В прошлый раз брали {p}, сколько сейчас стоит?',
        'Вижу похожее объявление за {p}, но ищу другой вариант.',
        'Мне называли цену {p}, но столько платить не хочу.',
        'Это стоимость {p} за час или за весь день?',
        'На сайте цена {p}, почему здесь другая?',
        'Мне сказали {p} за другой вариант, этот интересует.',
        'Я не готов платить {p}, благодарю за ответ.',
        'Вы сказали {p}? Подумаю, пока не готова заказывать.',
        'Я просто интересовался, сколько получается: {p}?',
        'Сколько будет за {q} часов, есть свободные даты?',
        'Для такого размера {q} сколько будет стоить?',
        'Такая цена {p} нам не подходит.',
        'Я уже купил другой товар за {p}, подскажите по ремонту.',
        'Видел у других цену {p}, но это другая услуга.',
        'Не могу согласиться на {p}, давайте позже.',
        'Услуга стоит {p} в объявлении, верно поняла?',
        'Время {q} минут, сколько будет стоить?']
    for i in range(n-len(old)):
        topic,desc=rng.choice(topics);q=rng.randint(2,90);price=rng.choice([600,800,1200,1500,2000,3000,3500,4500,5000,8000,10000,15000,25000,30000,45000])
        p=rng.choice([str(price),str(price)+' ₽',str(price)+' руб',f'{price:,}'.replace(',',' '),f'{price/1000:g}к',f'{price/1000:g}',f'{price/1000:g} тыс'])
        seller=str(price+rng.choice([500,1000,2000,3000]))+' рублей';ispos=i%2==0
        msgs=[{'side':False,'text':rng.choice(['Здравствуйте, интересует '+topic,'Добрый день! Нужна услуга: '+topic,'Подскажите, сколько примерно стоит '+topic])+'. '+desc.format(q=q)}]
        if i%3==0:
            msgs += [{'side':True,'text':'Когда вам удобно? Подскажите детали.'},{'side':False,'text':f'На {rng.randint(2,28)} число, желательно после {rng.randint(9,20)} часов.'},{'side':True,'text':'Есть разные варианты, сколько человек?'},{'side':False,'text':str(rng.randint(1,8))+' человека, ещё нужно уточнить.'}]
        msgs.append({'side':True,'text':rng.choice(['Цена примерно '+seller,'Стоимость '+seller,'Какой у вас приблизительный бюджет?','По какой цене вы рассчитывали?','Что включить в стоимость?'])})
        msg=rng.choice(accepted if ispos else rejected).format(p=p,q=q)
        if i%4==0:msg='По размерам уточню: '+desc.format(q=q)+'. '+msg
        msgs.append({'side':False,'text':msg});msgs.append({'side':True,'text':rng.choice(['Хорошо, можем обсудить.','Спасибо, к сожалению не получится.','Понимаю.','Есть свободное время.','Уточню и отвечу.'])})
        if i%3==0:msgs += [{'side':False,'text':rng.choice(['Хорошо, спасибо!','Можете прислать фото?','Понял вас','Скажите ещё адрес, пожалуйста'])},{'side':True,'text':'Хорошо.'}]
        out.append({'chat_id':'SYN-B-'+str(i),'vertical':'Services','target':p if ispos else 'NONE','payload':json.dumps(msgs,ensure_ascii=False)})
    return old+out

def install():
    domain_v2.install()
    old=domain.domain_features
    def features(rows):
        F,y,R,S=old(rows);D=F[3]
        for i,row in enumerate(rows):
            msgs=json.loads(row['payload']);ix=int(S[i])
            for j,m in enumerate(msgs):
                if m['side'] is not False:continue
                t=m['text'];prev=next((x['text'] for x in reversed(msgs[:j]) if x['side'] is True),'');nxt=next((x['text'] for x in msgs[j+1:] if x['side'] is True),'');following=' '.join(x['text'] for x in msgs[j+1:j+5] if x['side'] is False);recent=' '.join(x['text'] for x in msgs[max(0,j-5):j] if x['side'] is True)
                for a,b in new.expand_spans(t):
                    raw=t[a:b];d=D[ix];assert raw==R[ix];ix+=1;l=t[max(0,a-90):a];r=t[b:b+90]
                    d['domain_soft_budget_left']=float(bool(re.search(r'(?i)\b(?:думал[аи]?|ориентир|ориентировочн\w*|примерно|порядка|в рай[о]?не|пределах|ближе к|надеял\w*|расс?читыва\w*|хотел\w*|предпочтительно|комфортно|потратить|планировал\w*)\s*(?:[^.!?]{0,20})?$',l[-55:])))
                    d['domain_budget_post']=float(bool(re.search(r'(?i)^\s*(?:край|потолок|максимум|будет достаточно|хватит|устроит|подойд[её]т|сойд[её]т|можем|смогу|готов[аы]?|могу)',r[:45])))
                    d['domain_booking_local']=float(bool(re.search(r'(?i)\b(?:запиш\w*|согласуем|закаж\w*|заказать|удобно|свободн\w* (?:время|дат\w*)|можно на|сможем на|приед\w*|приехать|согласн\w*|давайте)\b',t)))
                    d['domain_booking_after']=float(bool(re.search(r'(?i)\b(?:запиш\w*|закаж\w*|заказать|давайте|согласен|согласна|подходит|устраивает|адрес|приед\w*)\b',following)))
                    d['domain_seller_asks_recent']=float(bool(DOMAIN['seller_budget_question'].search(recent)))
                    d['domain_seller_confirm']=float(bool(re.search(r'(?i)^\s*(?:здравствуйте[!,. ]+)?(?:да\b|верно\b|правильно\b|хорошо\b|можно\b|сможем\b|договорились\b)',nxt)))
                    d['domain_condition_accept']=float(bool(re.search(r'(?i)(?:если|при условии|в случае)',l[-45:]+' '+r[:45]) and re.search(r'(?i)(?:давайте|можно|соглас|устро|подход|запиш|закаж|готов)',t)))
                    d['domain_unit_price_query']=float(bool(re.search(r'(?i)^\s*(?:за|ха|в|/|на)\s*(?:сутки|час|день|месяц|работу|услугу|человек|штуку)',r) and '?' in t))
                    d['domain_cond_reject']=float(bool(re.search(r'(?i)(?:если|при условии|в случае)',l+' '+r) and re.search(r'(?i)(?:откаж|не буду|не готов|не смогу|не подойд|не устраи)',r)))
                assert ix<=int(S[i+1])
            assert ix==int(S[i+1])
        return F,y,R,S
    domain.domain_features=features
    domain.synthetic=synthetic

if __name__=='__main__':
    install()
    domain.main()
