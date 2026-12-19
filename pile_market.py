"""Independent A-share research screen for the four most recent trading sessions.

Only public market symbols and dates are used by the quote adapters. A failed adapter
never changes the trading engine, the scoring universe, or the paper account.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from datetime import date
from decimal import Decimal
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if __package__:
    from . import pile_driver as rule
else:
    import pile_driver as rule

A_CODE=re.compile(r'(?:(?:60[0135]|68[89])\d{3}\.SH|(?:00[0123]|30[0-9])\d{3}\.SZ|920\d{3}\.BJ)')
MARKET='沪深京 A 股'
BASE='https://money-tree.eyunzhu.com/'

def get_bytes(url,ref,timeout):
    req=Request(url,headers={'Referer':ref,'User-Agent':'Mozilla/5.0 (compatible; paper-market-scan/1.0)'})
    with urlopen(req,timeout=timeout) as res:
        if not res.geturl().startswith('https://'):
            raise ValueError('insecure redirect')
        data=res.read(8_000_001)
    if len(data)>8_000_000:
        raise ValueError('response too large')
    return data

def read_csv(data):
    return csv.DictReader(io.StringIO(data.decode('utf-8-sig')))

def panel(data,day):
    daykey=date.fromisoformat(day).strftime('%Y%m%d')
    by_id={}
    for r in read_csv(data):
        code=r['symbol']
        if not A_CODE.fullmatch(code):
            if re.fullmatch(r'(?:900\d{3}\.SH|200\d{3}\.SZ)',code):
                continue
            raise ValueError('unknown ticker type')
        if r['trade_date']!=daykey or code in by_id:
            raise ValueError('duplicate or stale market row')
        v=rule._units(r['vol'],100)
        o,h,l,c,pc=[rule.cents(r[k]) for k in ('open','high','low','close','pre_close')]
        if not (v>0 and pc>0 and 0<l<=min(o,c)<=max(o,c)<=h):
            raise ValueError('invalid market row')
        by_id[code]=dict(open=o,high=h,low=l,close=c,preclose=pc,vol=v)
    counts={k:sum(x.endswith(k) for x in by_id) for k in ('.SH','.SZ','.BJ')}
    if counts['.SH']<2000 or counts['.SZ']<2500 or counts['.BJ']<250:
        raise ValueError('incomplete exchange coverage')
    return by_id

def read_names(data):
    result={}
    for r in read_csv(data):
        sym=r['symbol']
        if A_CODE.fullmatch(sym):
            if sym in result:raise ValueError('duplicate reference data')
            result[sym]=(''.join(r['name'].split()),r['list_date'])
    return result

def screen(days,panels,names,*,expected=None,bounds=(2,300),young=()):
    if len(days)!=4 or list(days)!=sorted(set(days)) or len(panels)!=4:
        raise ValueError('four distinct exchange sessions required')
    for day in days:date.fromisoformat(day)
    first,second,prev,now=panels
    day=days[-1]
    hits=[]
    report=dict(session=day,recent_sessions=days,rules=rule.RULES,market=MARKET,
                status='daily_only',source='MoneyTree 不复权日线',traded=len(now),
                exchanges={k:sum(x.endswith('.'+k) for x in now) for k in ('SH','SZ','BJ')},
                checked=0,no_reference=[],missing=[],outside_count=0,candidates=hits)
    main={k for k in now if not k.endswith('.BJ')}
    if expected is not None and main!=set(expected):
        raise ValueError('Shanghai/Shenzhen list differs from exchange session')
    for k,t in now.items():
        name,ipo=names.get(k,('', ''))
        if k not in prev:
            report['no_reference'].append(k)
            continue
        y=prev[k]
        report['checked']+=1
        if not (t['open']<t['preclose'] and t['low']<y['low'] and t['high']>y['high'] and t['vol']>y['vol']):
            continue
        report['outside_count']+=1
        v3=[d.get(k,{}).get('vol') for d in (first,second)]
        h=rule.daily(k[:6],name or k,day,*[Decimal(t[x])/100 for x in ('open','high','low','close','preclose')],
                     Decimal(y['high'])/100,Decimal(y['low'])/100,t['vol'],y['vol'],v3,bounds=bounds)
        if h is None:continue
        h['ticker']=k
        if not name:
            report['missing'].append(k)
            h['exclusions'].append('证券名称未核实')
        if y['close']!=t['preclose']:
            h['exclusions'].append('昨收参考价变化，需复核除权除息')
        if k[:6] in young:
            h['exclusions'].append('上市未满 80 个交易日')
        if t['low']>=t['open']:
            h.update(rule.intraday(h,[]))
        hits.append(h)
    if report['missing']:report['status']='partial'
    return rule.summarise(report)

def east_rows(item,data):
    ticker=item['ticker']
    if data['code']!=item['symbol'] or int(data['market'])!=int(ticker.endswith('.SH')):
        raise ValueError('wrong instrument')
    rows=[]
    for rec in data['trends']:
        r=rec.split(',')
        if r[0].startswith(item['session']+' '):
            rows.append([ticker,item['name'],r[0],r[1],r[3],r[4],r[2],rule._units(r[5],100)])
    return rows

def sina_rows(item,data):
    return [[item['ticker'],item['name'],r['day'][:16],r['open'],r['high'],r['low'],r['close'],r['volume']]
            for r in data if r['day'].startswith(item['session']+' ')]

def fetch_minutes(item,source,timeout):
    k=item['ticker']
    if not A_CODE.fullmatch(k):raise ValueError('ticker')
    if source=='东方财富':
        params=dict(secid=('1.' if k.endswith('.SH') else '0.')+k[:6],
                    fields1='f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13',
                    fields2='f51,f52,f53,f54,f55,f56,f57,f58',ndays=2,iscr=0,iscca=0)
        raw=get_bytes('https://push2his.eastmoney.com/api/qt/stock/trends2/get?'+urlencode(params),
                      'https://quote.eastmoney.com/',timeout)
        return east_rows(item,json.loads(raw)['data'])
    params=dict(symbol=k[-2:].lower()+k[:6],scale=1,ma='no',datalen=485)
    raw=get_bytes('https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/CN_MarketDataService.getKLineData?'+urlencode(params),
                  'https://finance.sina.com.cn/',timeout).decode('utf-8')
    # Parse only a JSON array. Never run JSONP as script.
    return sina_rows(item,json.loads(raw[raw.index('['):raw.rindex(']')+1]))

def fetch_reference(item,timeout):
    k=item['ticker']
    if not A_CODE.fullmatch(k):raise ValueError('ticker')
    sym=k[-2:].lower()+k[:6]
    raw=get_bytes('https://web.ifzq.gtimg.cn/appstock/app/day/query?code='+sym,
                  'https://gu.qq.com/',timeout)
    days=json.loads(raw)['data'][sym]['data']
    day,=[d for d in days if d['date']==item['session'].replace('-','')]
    return day['data']

def reconcile_sina(item,rows,records):
    """Use a second, dated closing-price series only inside validated minute ranges."""
    times={t.replace(':','') for t in rule.SESSION_TIMES}
    prices={}
    lots=0
    for rec in records:
        parts=rec.split()
        stamp=parts[0]
        # Ignore the lunch placeholder and transactions after the closing auction.
        if stamp not in times:
            continue
        qty=rule._units(parts[2],1)
        if qty<lots or stamp in prices:
            raise ValueError('reference volume or timestamp out of order')
        lots=qty
        prices[stamp]=rule.cents(parts[1])
    if (list(prices)!=[t.replace(':','') for t in rule.SESSION_TIMES]
            or abs(lots*100-item['volume'])>50
            or prices['0930']!=rule.cents(item['open'])
            or prices['1500']!=rule.cents(item['close'])):
        raise ValueError('unverified reference clock, volume or prices')
    corrected=[]
    changes=0
    for rec in rows:
        c=prices[rec[2][-5:].replace(':','')]
        if not rule.cents(rec[5])<=c<=rule.cents(rec[4]):
            raise ValueError('close outside minute range')
        changes+=int(rule.cents(rec[6])!=c)
        corrected.append([*rec[:6],Decimal(c)/100,rec[7]])
    check=rule.intraday(item,corrected,source='新浪财经',closing_lots=lots)
    check.update(source='新浪财经＋腾讯财经',minute_close_changes=changes,
                 reference_volume_delta=lots*100-item['volume'])
    return check

def add_minutes(out,deadline,fetch=fetch_minutes,reference=fetch_reference):
    failures={'东方财富':0,'新浪财经':0}
    for hit in sorted(out['candidates'],key=lambda h:(bool(h['exclusions']),not h['preferred'])):
        if hit['intraday']!='unverified':continue
        hit['reason']='未取得可核验的分钟数据'
        for source in ('东方财富','新浪财经'):
            if failures[source]>=2:continue
            left=deadline-time.monotonic()
            if left<2:break
            try:
                rows=fetch(hit,source,min(left-1,7))
                check=rule.intraday(hit,rows,source=source)
                failures[source]=0
                hit.update(check)
            except (OSError,ValueError,TypeError,KeyError,IndexError,ArithmeticError):
                failures[source]+=1
                continue
            finally:
                time.sleep(1)
            left=deadline-time.monotonic()
            if source=='新浪财经' and check.get('reason')=='分时总量未通过复核' and left>=2:
                try:
                    check=reconcile_sina(hit,rows,reference(hit,min(left-1,7)))
                    hit.update(check)
                except (OSError,ValueError,TypeError,KeyError,IndexError,ArithmeticError,AttributeError):
                    pass
            if check['intraday']!='unverified':
                if check['intraday']=='confirmed':hit.pop('reason',None)
                break
    return finish(out)

def finish(out):
    if out['missing']:out['status']='partial'
    elif any(x['intraday']=='unverified' for x in out['candidates']):out['status']='partial_minutes'
    else:out['status']='verified'
    return rule.summarise(out)

def online(days,expected,bounds,young,seconds=105):
    # Called only after the calendar, daily universe and original scores have been checked.
    deadline=time.monotonic()+seconds
    def download(path):
        left=deadline-time.monotonic()
        if left<2:raise TimeoutError('market deadline')
        return get_bytes(BASE+path,BASE,min(12,left))
    panels=[]
    for day in reversed(days):
        path='daily_kline/date/'+date.fromisoformat(day).strftime('%Y%m%d')+'.csv'
        panels.insert(0,panel(download(path),day))
    names=read_names(download('stocks/stocks_list.csv'))
    out=screen(days,panels,names,expected=expected,bounds=bounds,young=young)
    return add_minutes(out,deadline)
