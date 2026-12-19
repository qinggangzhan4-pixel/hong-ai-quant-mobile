"""打地桩. Read-only daily screen and a separate, verified one-minute test."""
from datetime import date
from decimal import Decimal
import re

MAIN = re.compile(r"(?:60[0135]|00[0123])\d{3}")
SESSION_TIMES = [f"{n//60:02d}:{n%60:02d}" for n in (*range(570,691), *range(781,901))]
RULES = dict(close_position_min_pct=80, break_by="10:00", max_rally_minutes=30,
             min_rally_range_pct=50, order_generation=False)

def _units(x, scale):
    value = Decimal(str(x)) * scale
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ValueError('invalid price or volume')
    return int(value)

def cents(x):
    return _units(x, 100)

def daily(code, name, day, opening, high, low, close, preclose, prev_high, prev_low,
          volume, prev_volume, older_volumes=(None,None), risk=False, bounds=(2,300)):
    """Unadjusted daily bars. All mandatory comparisons are strict except close location."""
    date.fromisoformat(day)
    o,h,l,c,p,ph,pl = map(cents,(opening, high, low, close, preclose, prev_high, prev_low))
    v,pv = (_units(x,1) for x in (volume,prev_volume))
    if not (0 < l <= min(o,c) <= max(o,c) <= h and 0 < pl <= ph and min(p,v,pv)>0):
        raise ValueError('invalid or nontrading bar')
    if not (o < p and l < pl and h > ph and v > pv and c > o
            and (c-l)*100 >= RULES['close_position_min_pct']*(h-l)):
        return None
    history = []
    for x in older_volumes:
        try:
            history.append(None if x is None else _units(x,1))
        except (ValueError,ArithmeticError):
            history.append(None)
    vol3 = v > max(pv,*history) if len(history)==2 and all(history) else None
    bonuses = dict(volume_beats_each_of_prev3=vol3, close_above_prev_high=c>ph,
                   gain_over_5pct=100*c>105*p)
    flags = []
    if risk or 'ST' in name.upper() or '退' in name:
        flags.append('风险警示或退市标识')
    if not MAIN.fullmatch(code):
        flags.append('非原模拟仓主板范围')
    if not cents(bounds[0])<=c<=cents(bounds[1]):
        flags.append('超出原模拟仓价格范围')
    return dict(session=day, symbol=code, name=name, open=o/100, high=h/100, low=l/100,
                close=c/100, prev_close=p/100, prev_high=ph/100, prev_low=pl/100,
                volume=v, prev_volume=pv, prior_three_volumes=history+[pv], volume_multiple=round(v/pv,4),
                close_position_pct=round(100*(c-l)/(h-l),3),
                pct_change=round(100*(c-p)/p,4), bonuses=bonuses,
                preferred=all(bonuses.values()), exclusions=flags, intraday='unverified',
                next_session='仅观察次日回落，未定义自动入场价', invalid_below=l/100)

def intraday(item, rows, *, source='iFinD', volume_check=None, closing_lots=None):
    """Daily OHLC and the complete, ordered minute clock must match the same symbol/day.

    Eastmoney reports whole lots, iFinD reports shares. Sina folds the opening auction
    into 09:31 and only publishes the closing auction at 15:00. Do not fill gaps.
    """
    def missing(why):
        return dict(intraday='unverified', reason=why, source=source)
    if item['low']>=item['open']:
        return dict(intraday='not_confirmed', reason='开盘即全天最低，开盘后没有继续下探',source='日线')
    times=SESSION_TIMES
    if source=='新浪财经':
        times=[t for t in SESSION_TIMES if t not in ('09:30','14:58','14:59')]
    if len(rows)!=len(times):
        return missing('分时记录不完整')
    bars=[]
    for t,r in zip(times,rows):
        if (len(r)!=8 or r[0].split('.')[0]!=item['symbol'] or
                r[2]!=item['session']+' '+t):
            return missing('分时日期、代码或顺序不符')
        try:
            o,h,l,c=map(cents,r[3:7])
            volume=_units(r[7],1)
        except (ValueError,TypeError,ArithmeticError):
            return missing('分时字段异常')
        if not (0<l<=min(o,c)<=max(o,c)<=h):
            return missing('分钟价格异常')
        bars.append((o,h,l,c,volume))
    highs=[b[1] for b in bars]
    lows=[b[2] for b in bars]
    if [bars[0][0],max(highs),min(lows),bars[-1][3]]!=[cents(item[k]) for k in ('open','high','low','close')]:
        return missing('分时开高低收与日线不一致')
    delta=sum(b[4] for b in bars)-item['volume']
    # 100 shares per rounded lot. Bound both the quantisation error and relative error.
    lot_ok=source=='东方财富' and abs(delta)<=min(len(bars)*50,item['volume']*0.0001)
    independent=(volume_check==item['volume'] and abs(delta)*500<=item['volume'])
    cumulative=(source=='新浪财经' and closing_lots is not None
                and abs(closing_lots*100-item['volume'])<=50 and abs(delta)*500<=item['volume'])
    if delta and not (lot_ok or independent or cumulative):
        return missing('分时总量未通过复核')
    first_down=next(i for i,l in enumerate(lows) if l<cents(item['prev_low']))
    up=next(i for i,h in enumerate(highs) if h>cents(item['prev_high']))
    bottom=lows.index(min(lows))
    stats=dict(break_low_at=times[first_down],bottom_at=times[bottom],break_high_at=times[up],
               source=source, minute_volume_delta=delta,
               volume_basis=('逐股相符' if delta==0 else '整手取整' if lot_ok else
                             '腾讯财经 15:00 累计量复核' if cumulative else '五分钟累计成交量复核'))
    # Opening below yesterday's low is insufficient unless it also falls after opening.
    sell=next((i for i,l in enumerate(lows) if l<min(cents(item['prev_low']),bars[0][0])),None)
    if sell is None or times[sell]>RULES['break_by']:
        return dict(**stats,intraday='not_confirmed',reason='开盘半小时内未继续下探且跌破昨低')
    stats['sell_at']=times[sell]
    if bottom==up:
        return dict(**stats,intraday='unverified',reason='低点和突破在同一分钟，先后不明')
    if bottom>up:
        return dict(**stats,intraday='not_confirmed',reason='先突破昨高，后见全天低点')
    span=max(highs)-min(lows)
    # Use a later minute close. Calculate the actual elapsed time, excluding the lunch gap.
    clock=[int(t[:2])*60+int(t[3:]) for t in times]
    moves=((bars[j][3]-lows[i],-j,-i) for i in range(bottom,len(bars)-1)
           for j in range(i+1,min(i+RULES['max_rally_minutes']+1,len(bars)))
           if clock[j]-clock[i]<=RULES['max_rally_minutes'] and (times[i]<'12:00')==(times[j]<'12:00'))
    gain,nj,ni=max(moves,default=(0,-bottom,-bottom))
    stats.update(rally_start=times[-ni],rally_end=times[-nj],
                 rally_pct_of_range=round(100*gain/span,3))
    if 100*gain<RULES['min_rally_range_pct']*span:
        return dict(**stats,intraday='not_confirmed',reason='30 分钟内反弹未达到全天振幅的一半')
    return dict(**stats,intraday='confirmed')

def classify(item):
    if item['exclusions']:
        return '原仓排除'
    if item['intraday']=='unverified':
        return '待核验'
    if item['intraday']!='confirmed':
        return '未通过'
    return '优选' if item['preferred'] else '基础'

def summarise(report):
    order=['优选','基础','待核验','未通过','原仓排除']
    hits=report['candidates']
    for hit in hits:
        hit['group']=classify(hit)
    hits.sort(key=lambda h:(order.index(h['group']),-sum(bool(x) for x in h['bonuses'].values()),h['symbol']))
    report.update(counts={k:sum(h['group']==k for h in hits) for k in order},
                  daily_count=len(hits),minute_confirmed=sum(h['intraday']=='confirmed' for h in hits))
    return report

def mainboard_report(full,days,pool,bounds):
    """Independent daily research before the legacy price, age, score and watchlist caps."""
    out=dict(session=days[-1],rules=RULES,market='上海及深圳主板日线',recent_sessions=days,
             checked=0, nontrading=0, missing=[], candidates=[])
    names={r.code:r for r in pool.itertuples()}
    data=full[full.date.isin(days)]
    panels={d:g.set_index('code') for d,g in data.groupby('date')}
    old,older,prev,now=[panels[d] for d in days]
    if any(not k.index.is_unique for k in panels.values()):
        raise ValueError('duplicate symbol')
    records=[p.volume.to_dict() for p in (old,older)]
    cols=['open','high','low','close','preclose','volume','tradestatus','isST']
    today=now[cols].to_dict('index')
    yesterday=prev[['high','low','volume','tradestatus']].to_dict('index')
    for code,r in names.items():
        t,y=today.get(code),yesterday.get(code)
        if r.tradeStatus=='0' or (y and y['tradestatus']=='0'):
            out['nontrading']+=1
            continue
        try:
            if not t or not y or r.tradeStatus!='1' or t['tradestatus']!='1' or y['tradestatus']!='1':
                raise ValueError('unavailable')
            hit=daily(code[3:],r.code_name,days[-1],t['open'],t['high'],t['low'],t['close'],
                      t['preclose'],y['high'],y['low'],t['volume'],y['volume'],
                      [v.get(code) or None for v in records],t['isST']!='0',bounds)
            if hit: out['candidates'].append(hit)
            out['checked']+=1
        except (ValueError,TypeError,ArithmeticError):
            out['missing'].append(code)
    out['status']='partial' if out['missing'] else 'daily_only'
    return summarise(out)
