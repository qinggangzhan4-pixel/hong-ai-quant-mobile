"""Read-only, dated A-share universe scan. Never edits paper ledgers or places orders."""
from __future__ import annotations
import json
import re
import sys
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

def rows(rs):
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock {rs.error_code}: {rs.error_msg}")
    result = []
    while rs.next():
        result.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock {rs.error_code}: {rs.error_msg}")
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
        if len(idx)!=1 or idx.iloc[0]["date"]!=day or float(idx.iloc[0]["close"])<=0:
            raise RuntimeError("Current session index bar not available")
        report["session_verified"]=True
        universe=rows(bs.query_all_stock(day=day))
        if universe.code.duplicated().any():
            raise RuntimeError("Duplicate universe codes")
        pool=universe[universe.code.str.match(MAIN)].copy()
        if len(pool)<2000:
            raise RuntimeError("Unexpectedly small main-board universe")
        industries=rows(bs.query_stock_industry(date=day))
        industries=industries.drop_duplicates("code").set_index("code")["industry"].to_dict()
        report.update(mainboard_list_count=len(pool),source_universe_count=len(universe),universe_source="BaoStock dated list")
        start=(date.fromisoformat(day)-timedelta(days=200)).isoformat()
        missing=[]; excluded=[]; complete=[]; eligible=0; unknown=0
        started=time.monotonic()
        for r in pool.itertuples(index=False):
            code=r.code; name=r.code_name
            if r.tradeStatus=="0" or "ST" in name.upper() or "退" in name:
                excluded.append(code); continue
            if r.tradeStatus!="1" or not name:
                unknown+=1; missing.append([code,"unknown status/name"]); continue
            if time.monotonic()-started>1500:
                unknown+=1; missing.append([code,"scan time budget"]); continue
            try:
                df=rows(bs.query_history_k_data_plus(code,FIELDS,start_date=start,end_date=day,frequency="d",adjustflag="3"))
                if df.empty or df.iloc[-1].date!=day or df.date.duplicated().any():
                    raise ValueError("missing/duplicate/stale history")
                last=df.iloc[-1]
                if last.isST=="1" or last.tradestatus=="0":
                    excluded.append(code); continue
                if last.isST!="0" or last.tradestatus!="1":
                    raise ValueError("unverified ST/trading status")
                eligible+=1
                df[NUM]=df[NUM].apply(pd.to_numeric,errors="coerce")
                df=df[df.tradestatus=="1"].copy()
                required=["open","high","low","close","preclose","volume","amount","turn","pctChg"]
                if len(df)<80 or df[required].isna().any().any() or (df[["open","high","low","close","preclose"]]<=0).any().any():
                    missing.append([code,"insufficient/invalid history"]); continue
                if not industries.get(code):
                    missing.append([code,"missing industry"]); continue
                # Corporate action / special price regime / announcements are not verified here.
                t=technical(df)
                t.update(symbol=code.split(".")[1],name=name,industry=industries[code],
                         status="technical_research_only",risk_announcements_verified=False,
                         financial_quality_verified=False)
                complete.append(t)
            except Exception as exc:
                unknown+=1; missing.append([code,str(exc)[:160]])
        denom=len(pool)-len(excluded)
        # The denominator includes unknowns so missing data cannot inflate coverage.
        report.update(status="technical_scan_complete" if len(complete)==denom and denom>0 else "partial_scan",
            excluded_count=len(excluded),eligible_or_unresolved_count=denom,confirmed_eligible_count=eligible,
            technical_complete_count=len(complete),coverage_pct=round(100*len(complete)/denom,4) if denom else None,
            missing_count=len(missing),missing_examples=missing[:30],unknown_count=unknown,
            ma10_candidates=[x for x in complete if x["ma10_technical_pass"]],
            defensive_precheck_candidates=sorted([x for x in complete if x["defensive_trend_precheck"]],key=lambda x:x["volatility10"])[:40],
            full_trade_ready=False,
            trade_gate="Technical scan only. Verify full risk/financial fields, special price regimes, corporate actions and actual engine score before orders.")
    finally:
        bs.logout()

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
        scan(day,report)
    except Exception as exc:
        report["error"]=str(exc)[:1000]
    report["finished_at"]=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    (ROOT/"paper_scan_result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},ensure_ascii=False))

if __name__=="__main__":
    main()
