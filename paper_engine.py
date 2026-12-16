"""Only consumes verified paper inputs. No broker interface."""
import json, hashlib, re, math
from copy import deepcopy
from pathlib import Path
from datetime import datetime, date
from zoneinfo import ZoneInfo
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR

def require(ok, reason):
    if not ok: raise ValueError(reason)

def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0

def source(x):
    return isinstance(x,str) and x.startswith("https://") and len(x)>10

def slip(x,buy):
    return float((D(str(x))*D('1.001' if buy else '0.999')).quantize(
        D('.01'),rounding=ROUND_CEILING if buy else ROUND_FLOOR))

def fee(v,buy):
    return round(max(5,v*.00025)+(0 if buy else v*.0005),2)

def size_ok(a,o,px,marks):
    rules=a['rules']
    v=round(o['qty']*px,2)
    cost=v+fee(v,True)
    held=sum(t['qty']*marks[t['symbol']] for t in a['positions'])
    sector=sum(t['qty']*marks[t['symbol']] for t in a['positions'] if t['industry']==o['industry'])
    eq=held+a['cash']
    risk=v*o['stop']+fee(v,True)+fee(v,False)+v*.002
    return (all(t['symbol']!=o['symbol'] for t in a['positions'])
        and cost<=eq*min(rules['initial_position_pct'],rules['max_single_pct'])
        and risk<=min(o['budget'],eq*rules['risk_per_trade_pct'])
        and a['cash']-cost>=eq*rules['min_cash_pct']
        and sector+v<=eq*rules['max_industry_pct']
        and held+v<=eq*rules['max_total_pct'][o['market']])

def process(book,r,scan,request,now):
    b=deepcopy(book)
    day,nxt=r['session'],r['next']
    for x in (day,nxt):
        require(date.fromisoformat(x).isoformat()==x,'date format')
    require(b['simulation_only'] is True and set(b['accounts'])=={'offensive','defensive'},'paper only')
    prev=b['last_processed_session']
    require(source(r['calendar']) and prev<=day<nxt and now>=day+'T15:00','calendar')
    require(prev==day or r['previous']==prev,'missing session')
    require(not any(a['positions'] or a['pending_orders'] for a in b['accounts'].values())
            or prev==day or now<nxt+'T09:15','late orders require manual reconciliation')
    new=prev!=day
    entries=r.get('entries',{})
    require(set(entries)<=set(b['accounts']),'account')
    if entries:
        require(now<nxt+'T09:15' and now[:10]<=nxt and r['session']==scan['session']==request['session']
            and r['scan_id']==scan['request_id']==request['request_id']
            and scan['status']=='technical_scan_complete' and scan['session_verified'] is True
            and scan['technical_complete_count']==scan['eligible_or_unresolved_count']>0
            and scan['missing_count']==0 and not scan.get('error')
            and scan['finished_at'][:10]==day and scan['finished_at'][11:16]>='15:00'
            and r['full_risk_coverage'] is True and source(r['risk_source']),'scan or risk incomplete')
    quotes=r.get('quotes',{})
    def quote(s):
        q=quotes[s]
        require(q['date']==day and source(q['source']) and positive(q['close']),'unverified quote')
        return q
    totals={}
    for key,a in b['accounts'].items():
        off=key=='offensive'
        require(a['last_processed_session']==prev and a['equity_history'][-1]['date']==prev,'ledger mismatch')
        pos=a['positions']
        pending=a['pending_orders']
        if new:
            require(not any(h['date']==day for h in a['equity_history']),'duplicate date')
            a['pending_orders']=[]
            for o in pending:
                s=o['symbol']
                buy=o['side']=='buy'
                require(o['side'] in ('buy','sell') and o['for']==day and o['created'][:10]>=prev and
                    o['created']<day+'T09:15' and o['signal']==prev,'invalid order time')
                qty=o['qty']
                require(type(qty)==int and qty>0 and qty%100==0,'lot')
                q=quote(s)
                op=q.get('open')
                ok=q.get('executable') is True and positive(op) and positive(q.get('lower')) and positive(q.get('upper')) and q['lower']<op<q['upper']
                if ok:
                    px=slip(op,buy)
                    ok=q['lower']<=px<=q['upper']
                if buy and ok:
                    marks={t['symbol']:quote(t['symbol'])['open'] for t in pos}
                    ok=(q.get('entry_safe') is True and all(positive(v) for v in marks.values())
                        and o['lo']<=op<=o['hi'] and size_ok(a,o,px,marks))
                if not ok:
                    a.setdefault('unfilled',[]).append(o)
                    if not buy:
                        a['pending_orders'].append(dict(o,signal=day,created=now,**{'for':nxt}))
                    continue
                value=round(px*qty,2)
                fees=fee(value,buy)
                if buy:
                    pos.append(dict(symbol=s,industry=o['industry'],qty=qty,price=px,bought=day,
                                    stop=o['stop'],age=0,strategy=o['strategy']))
                else:
                    t=next(p for p in pos if p['symbol']==s)
                    require(t['bought']<day and t['qty']>=qty,'T+1 or inventory')
                    t['qty']-=qty
                    if not t['qty']: pos.remove(t)
                a['cash']=round(a['cash']+(-value if buy else value)-fees,2)
                require(a['cash']>=0,'negative cash')
                a['trades'].append(dict(date=day,order=o,actual_open=op,price=px,fees=fees,source=q['source']))
            mv=0
            for p in pos:
                s=p['symbol']
                q=quote(s)
                c=q['close']
                p['close']=c
                mv+=c*p['qty']
                p['age']+=1
                if any(o['symbol']==s for o in a['pending_orders']): continue
                partial=False
                if p['strategy']=='ma10':
                    require(positive(q['ma10']) and positive(q['ma5']) and type(q['volume_expanded'])==bool,'MA data')
                    exit_now=c<q['ma10']
                    partial=p.get('above5',False) and c<q['ma5'] and q['volume_expanded']
                    p['above5']=c>=q['ma5']
                else:
                    ret=c/p['price']-1
                    exit_now=ret<=-p['stop'] or ret>=(.15 if off else .12) or p['age']>=(10 if off else 20)
                    partial=ret>=.08 and not p.get('trimmed')
                if exit_now or partial:
                    qty=p['qty'] if exit_now else max(100,p['qty']//200*100)
                    p['trimmed']=True
                    a['pending_orders'].append(dict(symbol=s,qty=qty,side='sell',signal=day,created=now,
                        reason='exit' if exit_now else 'trim',**{'for':nxt}))
            eq=round(a['cash']+mv,2)
            a['equity_history'].append(dict(date=day,cash=a['cash'],market_value=round(mv,2),equity=eq,
                                           return_pct=round(100*(eq/a['initial_cash']-1),5)))
            a['last_processed_session']=day
        totals[key]=a['equity_history'][-1]['equity']
        if key not in entries: continue
        e=entries[key]
        require(not a['pending_orders'] and all(source(e['sources'][k]) for k in
            ('announcements','financial','limits','corporate','strategy')) and
            e['all_checks_passed'] is True,'unverified entry')
        s=e['symbol']
        require(re.fullmatch(r'(600|601|603|605|000|001|002|003)\d{3}',s),'symbol')
        strategy=e.get('strategy','ma10' if off else 'defensive')
        require(strategy in (('ma10','trend','relay') if off else ('defensive',)),'strategy')
        if strategy in ('trend','relay'):
            t=next(x for x in scan['trend_candidates'] if x['symbol']==s)
            require(not scan.get('score_error') and scan.get('scored_count',0)>0 and
                    source(e['sources'].get('quality')) and source(e['sources'].get('flow')),'factor evidence')
            if strategy=='relay':
                require(t['signal']=='RELAY_CANDIDATE' and t['relay_score']>=70 and
                        source(e['sources'].get('auction')) and e.get('limit_verified') is True,'relay')
            else:
                require(t['signal']=='BUY_CANDIDATE' and t['rule_score']>=75,'trend')
        else:
            t=next(x for x in scan['ma10_candidates' if off else 'defensive_precheck_candidates'] if x['symbol']==s)
            require(t['ma10_technical_pass' if off else 'defensive_trend_precheck'] is True,'technical signal')
        require(t['industry'] and positive(t['atr14']) and positive(t['close']),'signal')
        require(positive(e['lo']) and positive(e['hi']) and e['lo']<=e['hi'],'range')
        eq=totals[key]
        stop=min(.06,max(.03 if off else .04,2*t['atr14']/t['close']))
        o=dict(symbol=s,signal=day,created=now,side='buy',strategy=strategy,
            industry=t['industry'],lo=e['lo'],hi=e['hi'],market=r['market'],stop=stop,
            budget=round(eq*a['rules']['risk_per_trade_pct'],2),sources=e['sources'],scan_id=r['scan_id'],**{'for':nxt})
        px=slip(e['hi'],True)
        require(px>=.01,'price')
        marks={t['symbol']:t['close'] for t in pos}
        for n in range(int(eq*a['rules']['initial_position_pct']/px/100),0,-1):
            o['qty']=100*n
            if size_ok(a,o,px,marks):
                a['pending_orders'].append(o)
                break
        else: raise ValueError('no affordable lot')
    if new:
        b['last_processed_session']=day
        total=round(sum(totals.values()),2)
        b['combined_equity_history'].append(dict(date=day,offensive_equity=totals['offensive'],
            defensive_equity=totals['defensive'],total_equity=total,total_return_pct=round(100*(total/b['total_initial_cash']-1),5)))
        b['last_session_report']=dict(date=day,request_id=r['id'],equity=totals)
    return b

def read(name):
    return json.loads(Path(name+'.json').read_text(encoding='utf8'))

def save(name,data):
    Path(name+'.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')

def verify_market(b,r):
    import baostock as bs
    from paper_scan import rows,FIELDS,NUM,technical,pd
    from datetime import timedelta
    require(bs.login().error_code=='0','calendar provider unavailable')
    try:
        day=r['session']
        cal=rows(bs.query_trade_dates(start_date=r['previous'],end_date=r['next']))
        require(list(cal[cal.is_trading_day=='1'].calendar_date)==[r['previous'],day,r['next']],'calendar mismatch')
        if b['last_processed_session']==day: return
        symbols={p['symbol'] for a in b['accounts'].values() for p in a['positions']+a['pending_orders']}
        for s in symbols:
            q=r['quotes'][s]
            code=('sh.' if s.startswith('6') else 'sz.')+s
            start=(date.fromisoformat(day)-timedelta(days=200)).isoformat()
            df=rows(bs.query_history_k_data_plus(code,FIELDS,start_date=start,end_date=day,frequency='d',adjustflag='3'))
            require(len(df)>0 and df.code.eq(code).all() and df.date.is_monotonic_increasing and
                    not df.date.duplicated().any() and df.iloc[-1].date==day,'wrong history')
            df[NUM]=df[NUM].apply(pd.to_numeric,errors='coerce')
            last=df.iloc[-1]
            require(positive(q['close']) and abs(last.close-q['close'])<.0001,'close mismatch')
            if last.tradestatus!='1' or not last.volume>0:
                q.update(executable=False,open=None)
            else:
                require(positive(q['open']) and abs(last.open-q['open'])<.0001,'open mismatch')
            if last.isST!='0': q['entry_safe']=False
            trad=df[df.tradestatus=='1']
            if len(trad)>=31:
                tech=technical(trad)
                q.update(ma5=tech['ma5'],ma10=tech['ma10'])
    finally:
        bs.logout()

if __name__=='__main__':
    r=read('paper_decision_request')
    path=Path('paper_account.json')
    raw=path.read_bytes()
    digest=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    require(r['ledger_sha']==digest,'stale ledger')
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    b=json.loads(raw)
    verify_market(b,r)
    out=process(b,r,read('paper_scan_result'),read('paper_scan_request'),now)
    if out!=b: save('paper_account',out)
    save('paper_receipt',dict(id=r['id'],session=r['session'],time=now,base=digest,changed=out!=b,
         pending={k:len(a['pending_orders']) for k,a in out['accounts'].items()}))
