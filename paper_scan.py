"""Read-only, dated A-share universe scan. Never edits paper ledgers or places orders."""
from __future__ import annotations
import json
import os
import socket
import zlib
import re
import sys
import signal
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
MAIN = re.compile(r"^(sh\.(600|601|603|605)|sz\.(000|001|002|003))\d{3}$")
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,isST"
NUM = ["open","high","low","close","preclose","volume","amount","turn","pctChg","peTTM","pbMRQ"]

class SessionExpired(RuntimeError): pass

def rows(rs):
    if rs.error_code in {"10001001","10002003","10002006","10002007","10002008"}:
        raise SessionExpired(f"BaoStock {rs.error_code}: reconnect required")
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock {rs.error_code}: {rs.error_msg}")
    result = []
    while rs.next():
        result.append(rs.get_row_data())
    if rs.error_code in {"10001001","10002003","10002006","10002007","10002008"}:
        raise SessionExpired(f"BaoStock {rs.error_code}: pagination interrupted")
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock {rs.error_code}: {rs.error_msg}")
    # BaoStock 0.9.4 can return False on receive failure without setting error_code.
    # After a successful empty page, rs.data is empty, even for exact multiples.
    if len(rs.data)==2000 and rs.cur_row_num==2000:
        raise SessionExpired("Unconfirmed BaoStock page boundary")
    return pd.DataFrame(result, columns=rs.fields)

def technical(df):
    """Daily-only screen, no intraday claims. Previous 3/5 windows exclude signal day."""
    c, v = df.close, df.volume
    m5, m10, m30 = c.rolling(5).mean(), c.rolling(10).mean(), c.rolling(30).mean()
    bbi = sum(c.rolling(n).mean() for n in (3,6,12,24))/4
    prev = df.iloc[-4:-1]
    prior_ma5 = m5.iloc[-4:-1]
    prior_limit = ((prev.pctChg >= 9.5) & (prev.close > prior_ma5)).any()
    ma10_pass = bool(prior_limit and c.iloc[-1] > m30.iloc[-1] > m30.iloc[-2]
        and c.iloc[-1] < m5.iloc[-1] and 1 <= c.iloc[-1]/m10.iloc[-1] <= 1.02
        and v.iloc[-1] < .7*v.iloc[-6:-1].max())
    tr = pd.concat([df.high-df.low,(df.high-df.preclose).abs(),(df.low-df.preclose).abs()],axis=1).max(axis=1)
    last = df.iloc[-1]
    return {"ma10_technical_pass":ma10_pass,
        "defensive_trend_precheck":bool(c.iloc[-1] > m30.iloc[-1] > m30.iloc[-2]
            and 1 <= c.iloc[-1]/m10.iloc[-1] <= 1.02 and c.iloc[-1] >= c.iloc[-2]),
        "close":float(last.close),"open":float(last.open),"high":float(last.high),"low":float(last.low),
        "prev_close":float(last.preclose),"pct_change":float(last.pctChg),"volume_shares":float(last.volume),
        "amount_cny":float(last.amount),"turnover_pct":float(last.turn),
        "ma5":float(m5.iloc[-1]),"ma10":float(m10.iloc[-1]),"ma30":float(m30.iloc[-1]),
        "bbi":float(bbi.iloc[-1]),"atr14":float(tr.tail(14).mean()),
        "volatility10":float(c.pct_change().tail(10).std()),
        "prior3_limit_proxy_above_ma5":bool(prior_limit),
        "prior5_max_volume":float(v.iloc[-6:-1].max())}

def recent_ipo(bs,fetch,code,day,first):
    info=fetch(lambda:bs.query_stock_basic(code=code))
    if len(info)!=1 or info.iloc[0].code!=code: return False
    ipo=info.iloc[0].ipoDate
    if not ipo or ipo!=first or ipo>day: return False
    cal=fetch(lambda:bs.query_trade_dates(start_date=ipo,end_date=day))
    expected=pd.date_range(ipo,day).strftime('%Y-%m-%d').tolist()
    return (list(cal.calendar_date)==expected and cal.is_trading_day.isin(['0','1']).all()
            and 0<int((cal.is_trading_day=='1').sum())<80)

def score_frames(frames,complete,report):
    import types,yaml
    pkg=types.ModuleType('paper_quant')
    pkg.__path__=[str(ROOT)]
    sys.modules['paper_quant']=pkg
    from paper_quant.engine import score_universe
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))
    scores,_=score_universe(pd.concat(frames,ignore_index=True),cfg)
    by_symbol={t['symbol']:t for t in complete}
    candidates=[]
    for row in scores.itertuples(index=False):
        if row.signal not in ('BUY_CANDIDATE','RELAY_CANDIDATE'): continue
        t=dict(by_symbol[row.symbol],signal=row.signal,rule_score=float(row.combined_score),
               relay_score=float(row.relay_score))
        if np.isfinite(t['rule_score']) and np.isfinite(t['relay_score']):
            candidates.append(t)
    report.update(scored_count=len(scores),trend_candidates=candidates[:40],
                  trend_candidate_count=len(candidates),score_scope='v2.5 rules only; financial, auction and risk evidence still required')

class HistoryIncomplete(RuntimeError):
    """Keep validated checkpoints and block the scan instead of dropping the batch."""

def history_seconds():
    return max(0, min(11900, int(os.environ.get("PAPER_HISTORY_SECONDS", "1500"))))

def validate_day(frame, day):
    if not set(FIELDS.split(',') + ['adjustflag']).issubset(frame.columns):
        return False
    return (len(frame) >= 2000 and not frame.code.duplicated().any()
            and not frame[['date','code','adjustflag']].isna().any().any()
            and frame.date.eq(day).all() and frame.adjustflag.eq('3').all()
            and frame.code.str.fullmatch(MAIN, na=False).all())

def cache_day(frame, path):
    tmp = path.with_suffix('.part')
    try:
        frame.to_csv(tmp, index=False, compression='gzip')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def daily_batch(bs,fetch,start,day,report,*,pool=None,bounds=(2,300)):
    if not hasattr(bs,'query_daily_history_k_AStock'):
        if getattr(bs,'__name__','')=='baostock':
            raise HistoryIncomplete('daily batch API unavailable; check the pinned BaoStock version')
        return {}
    cal=fetch(lambda:bs.query_trade_dates(start_date=start,end_date=day))
    if (list(cal.calendar_date)!=pd.date_range(start,day).strftime('%Y-%m-%d').tolist()
            or not cal.is_trading_day.isin(['0','1']).all()):
        raise HistoryIncomplete('calendar gap')
    days=cal.loc[cal.is_trading_day=='1','calendar_date'].tolist()[-100:]
    if len(days)!=100 or days[-1]!=day:
        raise HistoryIncomplete('incomplete calendar')
    cache=ROOT/'.paper-bars-v1'
    cache.mkdir(exist_ok=True)
    started=time.monotonic()
    deadline=started+history_seconds()
    report.update(cached_sessions=0, fetched_sessions=0, batch_sessions=0,
                  expected_sessions=len(days), history_start=days[0])
    parts={}
    todo=[]
    # Preflight the entire cache first. The target day must always be fetched live.
    for d in days:
        path=cache/(d+'.csv.gz')
        if d!=day and path.is_file():
            try:
                frame=pd.read_csv(path,dtype=str,keep_default_na=False)
                if validate_day(frame,d):
                    parts[d]=frame[FIELDS.split(',')]
                    continue
            except (OSError, EOFError, ValueError, pd.errors.ParserError, zlib.error):
                pass
        todo.append(d)
    report.update(cached_sessions=len(parts), batch_sessions=len(parts),
                  remaining_sessions=len(todo))
    print(f'History: {len(parts)} cached, {len(todo)} required',flush=True)
    failed={}
    for d in reversed(todo):
        if time.monotonic()>=deadline:
            break
        try:
            frame=fetch(lambda:bs.query_daily_history_k_AStock(date=d))
            frame=frame.loc[frame.code.str.match(MAIN,na=False)]
            if not validate_day(frame,d):
                raise ValueError('invalid daily batch '+d)
            cache_day(frame,cache/(d+'.csv.gz'))
            parts[d]=frame[FIELDS.split(',')]
            report['fetched_sessions']+=1
            report.update(batch_sessions=len(parts),remaining_sessions=len(days)-len(parts))
            if len(parts)%10==0 or d==day:
                print(f'{d} validated, {len(parts)}/{len(days)} sessions',flush=True)
        except SessionExpired:
            raise
        except (ValueError,RuntimeError,KeyError) as exc:
            failed[d]=str(exc)[:140]
            if d==day or len(failed)>=3:
                break
    report['history_seconds']=round(time.monotonic()-started,2)
    if len(parts)!=len(days):
        report.update(history_errors=failed,remaining_dates=[d for d in days if d not in parts])
        raise HistoryIncomplete('incomplete daily history; resume from validated cache')
    full=pd.concat([parts[d] for d in days],ignore_index=True)
    report['recent_sessions']=days[-4:]
    if pool is not None:
        # This precheck is independent of all trading and score filters. It remains
        # available, explicitly labelled, if full-market providers are unavailable.
        try:
            from pile_driver import mainboard_report
            report['pile_driver']=mainboard_report(full,days[-4:],pool,bounds)
        except Exception as exc:
            report['pile_driver']=dict(session=day,status='unavailable',candidates=[],
                                       error=type(exc).__name__)
    # Missing dates cannot be interpreted as suspension days. Keep only complete
    # dated histories here. Query IPOs and any gaps separately below.
    return {code:g.copy() for code,g in full.groupby('code')
            if len(g)==100 and g.tradestatus.isin(['0','1']).all()
            and int(g.tradestatus.eq('1').sum())>=80}

def discard_socket(bs):
    if getattr(bs,'__name__','')=='baostock':
        from baostock.common import context
        sock=getattr(context,'default_socket',None)
        if sock is not None:
            sock.close()
            context.default_socket=None

def scan(day, report):
    import baostock as bs
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError("BaoStock login failed: "+login.error_msg)
    try:
        cal = rows(bs.query_trade_dates(start_date=day,end_date=day))
        if len(cal)!=1 or cal.iloc[0]["calendar_date"]!=day:
            raise RuntimeError("Requested date not verified by calendar")
        if cal.iloc[0]["is_trading_day"]!="1":
            report.update(status="market_closed",session_verified=True)
            return
        # An index bar with the exact requested date guards against stale provider data.
        idx = rows(bs.query_history_k_data_plus("sh.000001","date,code,close",start_date=day,end_date=day,frequency="d",adjustflag="3"))
        if len(idx)!=1 or idx.iloc[0]["code"]!="sh.000001" or not np.isfinite(float(idx.iloc[0]["close"])) or idx.iloc[0]["date"]!=day or float(idx.iloc[0]["close"])<=0:
            raise RuntimeError("Current session index bar not available")
        report["session_verified"]=True
        universe=rows(bs.query_all_stock(day=day))
        if universe.code.duplicated().any():
            raise RuntimeError("Duplicate universe codes")
        pool=universe[universe.code.str.match(MAIN)].copy()
        if len(pool)<2000:
            raise RuntimeError("Unexpectedly small main-board universe")
        def reconnect():
            report["reconnects"]=report.get("reconnects",0)+1
            discard_socket(bs)
            time.sleep(1)
            if report["reconnects"]>12 or bs.login().error_code!="0":
                raise RuntimeError("BaoStock reconnection failed or budget exhausted")
        def fetch(query):
            try:
                return rows(query())
            except SessionExpired:
                reconnect()
                return rows(query())
        def industry_map(frame):
            valid=frame.drop_duplicates("code",keep=False).dropna(subset=["industry"])
            return {r.code:r.industry.strip() for r in valid.itertuples() if r.industry.strip()}
        try:
            industries=industry_map(rows(bs.query_stock_industry(date=day)))
        except Exception as e:
            report["industry_bulk_error"]=str(e)[:180]
            industries={}
            reconnect()
        report["industry_bulk_count"]=len(industries)
        report.update(mainboard_list_count=len(pool),source_universe_count=len(universe),universe_source="BaoStock dated list")
        start=(date.fromisoformat(day)-timedelta(days=200)).isoformat()
        missing=[]; excluded=[]; complete=[]; eligible=0; unknown=0
        frames=[]; young=[]
        # Never turn a cold or failed batch into thousands of single-symbol calls.
        bounds=(2,300)
        if (ROOT/'config.yaml').is_file():
            import yaml
            u=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))['universe']
            bounds=(u['min_price'],u['max_price'])
        batch=daily_batch(bs,fetch,start,day,report,pool=pool,bounds=bounds)
        report['batch_symbols']=len(batch)
        report['individual_queries']=0
        started=time.monotonic()
        # Work on cache hits first, then fill the exceptions serially.
        ordered=sorted(pool.itertuples(index=False),key=lambda r:r.code not in batch)
        for r in ordered:
            code=r.code; name=r.code_name
            if r.tradeStatus=="0" or "ST" in name.upper() or "退" in name:
                excluded.append(code); continue
            if r.tradeStatus!="1" or not name:
                unknown+=1; missing.append([code,"unknown status/name"]); continue
            if time.monotonic()-started>1500 and code not in batch:
                unknown+=1; missing.append([code,"scan time budget"]); continue
            try:
                df=batch.pop(code,None)
                if df is None:
                    report['individual_queries']+=1
                    df=fetch(lambda:bs.query_history_k_data_plus(code,FIELDS,start_date=start,end_date=day,frequency="d",adjustflag="3"))
                if df.empty or not df.code.eq(code).all() or not df.date.is_monotonic_increasing or df.iloc[-1].date!=day or df.date.duplicated().any():
                    raise ValueError("missing/duplicate/stale history")
                last=df.iloc[-1]
                if last.isST=="1" or last.tradestatus=="0":
                    excluded.append(code); continue
                if last.isST!="0" or last.tradestatus!="1":
                    raise ValueError("unverified ST/trading status")
                df[NUM]=df[NUM].apply(pd.to_numeric,errors="coerce")
                df=df[df.tradestatus=="1"].copy()
                if len(df)<80 and hasattr(bs,'query_stock_basic'):
                    if recent_ipo(bs,fetch,code,day,df.iloc[0].date):
                        excluded.append(code); young.append(code); continue
                    # A long suspension is not an IPO. Search further back for
                    # actual trading days rather than relaxing the 80-bar rule.
                    earlier=(date.fromisoformat(day)-timedelta(days=730)).isoformat()
                    long_df=fetch(lambda:bs.query_history_k_data_plus(code,FIELDS,start_date=earlier,end_date=day,frequency="d",adjustflag="3"))
                    if (long_df.empty or not long_df.code.eq(code).all()
                            or long_df.date.duplicated().any() or not long_df.date.is_monotonic_increasing
                            or long_df.iloc[-1].date!=day or long_df.iloc[-1].isST!='0'
                            or long_df.iloc[-1].tradestatus!='1'):
                        raise ValueError('unverified extended history')
                    df=long_df.loc[long_df.tradestatus=='1'].tail(100).copy()
                    df[NUM]=df[NUM].apply(pd.to_numeric,errors="coerce")
                eligible+=1
                required=["open","high","low","close","preclose","volume","amount","turn","pctChg"]
                if len(df)<80 or not np.isfinite(df[required].to_numpy(dtype=float)).all() or (df.high<df[["open","close","low"]].max(axis=1)).any() or (df.low>df[["open","close"]].min(axis=1)).any() or (df[["volume","amount","turn"]]<0).any().any() or df[required].isna().any().any() or (df[["open","high","low","close","preclose"]]<=0).any().any():
                    missing.append([code,"insufficient/invalid history"]); continue
                if not industries.get(code):
                    individual=industry_map(fetch(lambda:bs.query_stock_industry(code=code,date=day)))
                    if code in individual:
                        industries[code]=individual[code]
                if not industries.get(code):
                    missing.append([code,"missing industry"]); continue
                # Corporate action / special price regime / announcements are not verified here.
                t=technical(df)
                t.update(symbol=code.split(".")[1],name=name,industry=industries[code],
                         status="technical_research_only",risk_announcements_verified=False,
                         financial_quality_verified=False)
                if (ROOT/'config.yaml').exists():
                    f=df.tail(100).rename(columns={'turn':'turnover_rate','peTTM':'pe_ttm','pbMRQ':'pb'}).copy()
                    f['symbol']=t['symbol']; f['industry']=industries[code]; f['name']=name
                    f['is_st']=f.isST.eq('1')
                    f['is_limit_up']=False  # no verified exchange limit flag; engine checks 9.5% proxy separately
                    frames.append(f)
                complete.append(t)
            except SessionExpired:
                raise
            except Exception as exc:
                unknown+=1; missing.append([code,str(exc)[:160]])
        denom=len(pool)-len(excluded)
        # The denominator includes unknowns so missing data cannot inflate coverage.
        report.update(status="technical_scan_complete" if len(complete)==denom and denom>0 else "partial_scan",
            excluded_count=len(excluded),verified_under_80_sessions=young,
            eligible_or_unresolved_count=denom,confirmed_eligible_count=eligible,
            technical_complete_count=len(complete),coverage_pct=round(100*len(complete)/denom,4) if denom else None,
            missing_count=len(missing),missing_examples=missing[:30],unknown_count=unknown,
            missing_by_reason=pd.Series([x[1] for x in missing],dtype=str).value_counts().head(20).to_dict(),
            industry_resolved_count=len(industries),
            ma10_candidates=[x for x in complete if x["ma10_technical_pass"]],
            defensive_precheck_candidates=sorted([x for x in complete if x["defensive_trend_precheck"]],key=lambda x:x["volatility10"])[:40],
            full_trade_ready=False,
            trade_gate="Technical scan only. Verify full risk/financial fields, special price regimes, corporate actions and actual engine score before orders.")
        if frames:
            try:
                score_frames(frames,complete,report)
            except Exception as exc:
                report['score_error']=str(exc)[:300]
                report['status']='blocked'
                report['error']='Technical scoring failed'
        if report.get('recent_sessions') and report['status']=='technical_scan_complete':
            active={r.code[3:]+'.'+r.code[:2].upper() for r in universe.itertuples()
                    if r.tradeStatus=='1' and r.code.startswith(('sh.60','sh.68','sz.00','sz.30'))}
            return active,bounds
    finally:
        if isinstance(sys.exc_info()[1],(ScanTimeout,SessionExpired)):
            discard_socket(bs)
        else:
            bs.logout()

def extend_pile_screen(report, inputs):
    """Keep optional quote failures isolated from the original simulation."""
    if not inputs or report.get('status')!='technical_scan_complete':
        return
    try:
        from pile_market import online
        expected,bounds=inputs
        if hasattr(signal,'getitimer'):
            left=signal.getitimer(signal.ITIMER_REAL)[0]
            if 0<left<155:
                raise TimeoutError('insufficient time for supplementary quotes')
        young={code[3:] for code in report.get('verified_under_80_sessions',[])}
        market=online(report['recent_sessions'],expected,bounds,young)
        if market['session']!=report['session']:
            raise ValueError('wrong session')
        report['pile_driver']=market
    except Exception as exc:
        bucket=report.setdefault('pile_driver',dict(session=report['session'],status='unavailable',candidates=[]))
        bucket['full_market_error']=type(exc).__name__
        print('Supplementary quotes unavailable, scope restricted:',type(exc).__name__,flush=True)

class ScanTimeout(BaseException): pass

def main():
    req=json.loads((ROOT/"paper_scan_request.json").read_text())
    day=req["session"]
    date.fromisoformat(day)
    now=datetime.now(ZoneInfo("Asia/Shanghai"))
    report={"request_id":req["request_id"],"session":day,"source":"BaoStock","started_at":now.isoformat(),
            "status":"blocked","full_trade_ready":False,"session_verified":False}
    try:
        if day>now.date().isoformat() or (day==now.date().isoformat() and now.hour<15):
            raise RuntimeError("Requested session has not closed")
        if req.get("mode")!="technical_scan_only":
            raise ValueError("Invalid scan mode")
        if hasattr(signal,"SIGALRM"):
            def deadline(*_):
                raise ScanTimeout()
            signal.signal(signal.SIGALRM,deadline)
            signal.alarm(1800+history_seconds())
        try:
            prev_timeout=socket.getdefaulttimeout()
            socket.setdefaulttimeout(90)
            try:
                inputs=scan(day,report)
            except SessionExpired:
                report.update(session_verified=False,session_retries=1,reconnects=0)
                inputs=scan(day,report)
            extend_pile_screen(report,inputs)
        finally:
            socket.setdefaulttimeout(prev_timeout)
            if hasattr(signal,"SIGALRM"):
                signal.alarm(0)
    except ScanTimeout:
        report.update(status="blocked",error="Scan exceeded combined history and technical budgets")
    except Exception as exc:
        report.update(status="blocked",error=str(exc)[:1000])
    report["finished_at"]=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    (ROOT/"paper_scan_result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list) and k!='pile_driver'},ensure_ascii=False))

    if report["status"] not in {"technical_scan_complete","market_closed"}:
        raise SystemExit(2)

if __name__=="__main__":
    main()
