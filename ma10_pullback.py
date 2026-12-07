"""涨停回踩 MA10：独立研究信号，不自动下单。"""
from __future__ import annotations
import pandas as pd
import numpy as np

COLS = ["symbol","name","date","close","ma5","ma10","ma30","ma30_rising",
        "limit_date","ma10_deviation_pct","volume_ratio_max5","volume_confirmed",
        "limit_above_ma5","abnormal","risk_known","status"]

def mainboard(symbol):
    return str(symbol).zfill(6).startswith(("600","601","603","605","000","001","002","003"))

def scan_ma10(data: pd.DataFrame, *, market_state="unknown", complete_bar=True,
              min_amount=20_000_000, max_price=300, min_price=2):
    """Daily OHLCV, amount in CNY, pct_change in percentage points if supplied.
    Returns technical hits (even when market or confirmation gates block entry), and coverage.
    Latest bar can be an intraday snapshot; then volume is not a confirmed daily contraction.
    """
    req = {"symbol","date","close","open","volume","amount"}
    if not req.issubset(data.columns):
        raise ValueError("缺少字段: " + ", ".join(sorted(req-set(data.columns))))
    x = data.copy()
    x["symbol"] = x["symbol"].astype(str).str.zfill(6)
    x["date"] = pd.to_datetime(x["date"], errors="raise").dt.normalize()
    if x.duplicated(["symbol","date"]).any():
        raise ValueError("股票日期重复，请先清洗数据")
    for c in ["open","close","volume","amount"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    latest = x["date"].max()
    rows = []
    meta = dict(input_symbols=int(x.symbol.nunique()), mainboard_symbols=0,
                evaluated=0, skipped=0, hits=0, actionable=0, latest_date=str(latest.date()) if pd.notna(latest) else None)
    for sym,g in x.groupby("symbol",sort=False):
        if not mainboard(sym): continue
        meta["mainboard_symbols"] += 1
        g = g.sort_values("date").reset_index(drop=True)
        r = g.iloc[-1]
        if r.date != latest or len(g)<33 or g[["open","close","volume","amount"]].tail(33).isna().any().any() or (g[["close","open","volume"]].tail(33)<=0).any().any():
            meta["skipped"] += 1
            continue
        name = str(r.get("name","")).strip()
        known_name = bool(name and name.lower() not in ("nan","none","<na>"))
        st_value = str(r.get("is_st","")).lower().strip()
        known_st = st_value in ("true","false","0","1","0.0","1.0")
        if not (known_name or known_st):
            meta["skipped"] += 1
            continue
        if "ST" in name.upper() or "退" in name or st_value in ("true","1","1.0"):
            meta["skipped"] += 1
            continue
        if not (min_price <= r.close <= max_price and r.amount >= min_amount):
            meta["skipped"] += 1
            continue
        meta["evaluated"] += 1
        close = g.close
        ma5,ma10,ma30 = [close.rolling(n).mean() for n in (5,10,30)]
        ret = close.pct_change(fill_method=None)*100
        if "pct_change" in g:
            raw = pd.to_numeric(g.pct_change, errors="coerce")
            ret = raw.combine_first(ret)
        # Last 3 completed sessions before current bar, not today's rebound.
        lim = ret.iloc[-4:-1]
        lim = lim[lim >= 9.5]
        dev = (r.close/ma10.iloc[-1]-1)*100
        if not (r.close > ma30.iloc[-1] and len(lim) and r.close < ma5.iloc[-1] and abs(dev)<=2+1e-9):
            continue
        i = lim.index[-1]
        ratio = r.volume / g.volume.tail(5).max()
        rising = bool(ma30.iloc[-1] > ma30.iloc[-4])
        limit_above = bool(close.iloc[i] > ma5.iloc[i])
        # Operational definition: last 5 sessions limit-down proxy or consecutive
        # >=5% down days with negative candle bodies. Not exchange risk notices.
        red = (ret <= -5) & (g.close < g.open)
        abnormal = bool((ret.tail(5)<=-9.5).any() or (red & red.shift(1,fill_value=False)).tail(5).any())
        risk_known = False
        if "risk_flag" in g:
            rv = str(r.risk_flag).lower().strip()
            risk_known = rv in ("false","0","0.0","true","1","1.0")
            abnormal = abnormal or rv in ("true","1","1.0")
        if "risk_flag" not in g: risk_known = False
        volume_confirmed = bool(complete_bar and ratio < .70)
        if abnormal: status = "风险回避"
        elif dev < -1e-9: status = "低于MA10，等待收回/持仓收盘破线退出"
        elif market_state not in ("up","strong") or not rising: status = "市场/MA30趋势未确认"
        elif not complete_bar: status = "盘中候选，缩量待确认"
        elif not volume_confirmed or not limit_above or not risk_known: status = "形态命中，确认项不足"
        else: status = "收盘确认候选，待下一交易日及组合风控"
        rows.append(dict(symbol=sym,name=name,date=r.date,close=r.close,
            ma5=ma5.iloc[-1],ma10=ma10.iloc[-1],ma30=ma30.iloc[-1],ma30_rising=rising,
            limit_date=g.date.iloc[i],ma10_deviation_pct=dev,volume_ratio_max5=ratio,
            volume_confirmed=volume_confirmed,limit_above_ma5=limit_above,abnormal=abnormal,
            risk_known=risk_known,status=status))
    out = pd.DataFrame(rows,columns=COLS)
    if len(out):
        out = out.assign(_dist=out.ma10_deviation_pct.abs()).sort_values(["_dist","volume_ratio_max5"]).drop(columns="_dist").reset_index(drop=True)
    meta["hits"]=len(out)
    meta["actionable"]=int(out.status.str.startswith("收盘确认候选").sum()) if len(out) else 0
    return out,meta

def exit_ma10(data: pd.DataFrame, *, complete_bar=True, armed=False):
    """Single symbol daily bars, armed after post-entry reclaim of MA5.
    Hard MA10 close exit has priority. MA5 exit only after reclaim and on new cross.
    """
    if not complete_bar: return "盘中预警，待收盘"
    g=data.sort_values("date")
    if len(g)<11: return "数据不足"
    c=pd.to_numeric(g.close,errors="coerce")
    v=pd.to_numeric(g.volume,errors="coerce")
    if c.tail(11).isna().any() or v.tail(6).isna().any(): return "数据不足"
    m10=c.rolling(10).mean(); m5=c.rolling(5).mean()
    if c.iloc[-1]<m10.iloc[-1]: return "MA10收盘破线：首个可卖时点退出"
    if armed and c.iloc[-2]>=m5.iloc[-2] and c.iloc[-1]<m5.iloc[-1] and v.iloc[-1]>v.iloc[-6:-1].mean():
        return "MA5放量再破：减仓"
    return "继续观察"
