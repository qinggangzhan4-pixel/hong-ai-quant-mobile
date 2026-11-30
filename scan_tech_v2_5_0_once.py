from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import json
import sys
import types
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
pkg = types.ModuleType("ai_quant")
pkg.__path__ = [str(ROOT)]
pkg.__package__ = "ai_quant"
sys.modules["ai_quant"] = pkg

from ai_quant.config import load_config
from ai_quant.data import (
    fetch_realtime_a_snapshot,
    live_market_context,
    preselect_live_candidates,
    _fetch_one_history,
    fetch_watchlist_fundamentals_and_flow,
    score_live_industry_context,
)
from ai_quant.engine import score_universe
from ai_quant.global_context import (
    classify_market_sector,
    fetch_global_market_snapshot,
    fetch_global_news,
    score_global_market,
)

THEMES = [
    "半导体/芯片",
    "光通信/PCB",
    "AI算力/软件",
    "机器人/自动化",
]

def theme_for(name, industry):
    s = f"{industry or ''} {name or ''}"
    semi = ["半导体", "芯片", "集成电路", "封测", "晶圆", "光刻", "刻蚀", "电子化学品", "先进封装"]
    optical = ["光通信", "光模块", "光芯片", "光器件", "光纤", "光缆", "PCB", "印制电路", "电子元件", "元件", "光学光电子", "通信设备"]
    robot = ["机器人", "伺服", "减速器", "灵巧手", "传感器", "自动化设备", "工业自动化", "工业母机", "专用设备", "通用设备", "机械设备", "电机"]
    ai = ["服务器", "数据中心", "算力", "云计算", "计算机设备", "软件开发", "IT服务", "人工智能"]
    if any(k in s for k in semi):
        return THEMES[0]
    if any(k in s for k in optical):
        return THEMES[1]
    if any(k in s for k in ai):
        return THEMES[2]
    if any(k in s for k in robot):
        return THEMES[3]
    sector = classify_market_sector(name, industry)
    if sector == "科技":
        return "AI算力/软件"
    if sector == "高端制造":
        return "机器人/自动化"
    return None


def local_market_score(meta):
    if not meta:
        return 10.0
    b = float(meta.get("up_ratio", 0.5))
    if b >= 0.65:
        score = 12
    elif b >= 0.55:
        score = 10
    elif b >= 0.45:
        score = 8
    elif b >= 0.35:
        score = 5
    else:
        score = 2
    score += 4 if float(meta.get("avg_pct_change", 0)) > 0 else 1
    lu, ld = int(meta.get("limit_up", 0)), int(meta.get("limit_down", 0))
    if lu > ld * 1.2:
        score += 4
    elif ld > lu * 1.5:
        score += 1
    else:
        score += 2
    return float(min(score, 20))


def recompute_signals(scores, cfg):
    ml = pd.to_numeric(scores.get("ml_probability", np.nan), errors="coerce")
    scores["combined_score"] = pd.to_numeric(scores["rule_score"], errors="coerce").fillna(0)
    if isinstance(ml, pd.Series):
        use_ml = ml.notna()
        if use_ml.any():
            rw, mw = float(cfg["strategy"]["rule_weight"]), float(cfg["strategy"]["model_weight"])
            scores.loc[use_ml, "combined_score"] = (
                rw * scores.loc[use_ml, "rule_score"] + mw * (ml[use_ml] * 100)
            )
    buy_th = float(cfg["strategy"]["score_buy_threshold"])
    watch_th = float(cfg["strategy"]["score_watch_threshold"])
    scores["signal"] = np.where(
        scores["combined_score"] >= buy_th,
        "BUY_CANDIDATE",
        np.where(scores["combined_score"] >= watch_th, "WATCH", "AVOID"),
    )
    applicable = scores["relay_status"].astype(str) != "not_applicable"
    scores.loc[applicable & (scores["relay_score"] < 50), "signal"] = "AVOID_RELAY"
    scores.loc[applicable & (scores["relay_score"] >= 70), "signal"] = "RELAY_CANDIDATE"
    return scores


def trade_levels(row, cfg):
    def n(v):
        try:
            return np.nan if pd.isna(v) else float(v)
        except Exception:
            return np.nan

    close, ma5, ma10 = n(row.get("close")), n(row.get("ma5")), n(row.get("ma10"))
    prior_high20, stop = n(row.get("prior_high20")), n(row.get("stop_price"))
    vr, rsi, turnover = n(row.get("vol_ratio5")), n(row.get("rsi14")), n(row.get("turnover_rate"))
    gap, ret1 = n(row.get("gap")), n(row.get("ret_1"))
    support = ma5 if not pd.isna(ma5) and ma5 > 0 else ma10
    if pd.isna(support) or support <= 0:
        support = close * 0.99 if not pd.isna(close) else np.nan
    buy_low, buy_high = support * 0.992, support * 1.008
    breakout = prior_high20 * 1.002 if not pd.isna(prior_high20) and prior_high20 > 0 else np.nan
    in_pullback = not pd.isna(close) and buy_low <= close <= buy_high
    breakout_ok = not pd.isna(close) and not pd.isna(breakout) and close >= breakout and (pd.isna(vr) or vr >= 1.2)
    entry_ref = close if (in_pullback or breakout_ok) else buy_high
    if pd.isna(entry_ref) or entry_ref <= 0:
        entry_ref = close
    tp1 = entry_ref * (1 + float(cfg["strategy"]["first_take_profit_pct"])) if not pd.isna(entry_ref) else np.nan
    tp2 = entry_ref * (1 + float(cfg["strategy"]["second_take_profit_pct"])) if not pd.isna(entry_ref) else np.nan
    turnover_pct = turnover * 100 if not pd.isna(turnover) and turnover <= 1 else turnover
    overheat = (
        (not pd.isna(rsi) and rsi >= 82)
        or (not pd.isna(turnover_pct) and turnover_pct >= 20)
        or (not pd.isna(gap) and gap >= 0.06)
        or (not pd.isna(ret1) and ret1 >= 0.085)
    )
    score = n(row.get("combined_score"))
    if pd.isna(score):
        status, reason = "数据不足", "缺少综合评分"
    elif score < float(cfg["strategy"]["score_watch_threshold"]):
        status, reason = "不买", "综合分低于观察线"
    elif score < float(cfg["strategy"]["score_buy_threshold"]):
        status, reason = "观察", "综合分未达到75分"
    elif not pd.isna(stop) and not pd.isna(close) and close <= stop:
        status, reason = "破位", "价格触及系统止损线"
    elif overheat:
        status, reason = "过热勿追", "RSI/换手/高开/单日涨幅触发过热条件"
    elif in_pullback:
        status, reason = "回踩买点", "进入MA5附近回踩区"
    elif breakout_ok:
        status, reason = "突破买点", "站上20日高点且量比满足条件"
    elif not pd.isna(close) and close < buy_low:
        status, reason = "等重新站回", "回踩偏深，等待重新站回"
    else:
        status, reason = "等待触发", "等待回踩或放量突破"
    return {
        "status": status, "reason": reason,
        "pullback_low": buy_low, "pullback_high": buy_high,
        "breakout_confirm": breakout, "stop": stop,
        "take_profit_1": tp1, "take_profit_2": tp2,
    }


def clean_num(v):
    try:
        if pd.isna(v):
            return None
        return float(v)
    except Exception:
        return v


def choose_leaders(scores):
    # 保留 v2.5.0 综合分排序；每个主题优先取一只，再按分数补足，避免单一分支占满名单。
    x = scores.copy()
    x = x[pd.to_numeric(x["combined_score"], errors="coerce") >= 60].copy()
    x = x.sort_values(
        ["combined_score", "trend_score", "industry_score", "relay_score"],
        ascending=False,
    )
    chosen = []
    used = set()
    for theme in THEMES:
        part = x[x["theme"] == theme]
        if len(part):
            row = part.iloc[0]
            code = str(row["symbol"]).zfill(6)
            if code not in used:
                chosen.append(row)
                used.add(code)
    for _, row in x.iterrows():
        code = str(row["symbol"]).zfill(6)
        if code not in used:
            chosen.append(row)
            used.add(code)
        if len(chosen) >= 5:
            break
    return pd.DataFrame(chosen[:5])


def main():
    cfg = load_config(str(ROOT / "config.yaml"))
    started = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")

    snapshot = fetch_realtime_a_snapshot()
    snapshot["theme"] = snapshot.apply(lambda r: theme_for(r.get("name"), r.get("industry")), axis=1)
    market_meta = live_market_context(snapshot)
    market_meta["scan_time"] = started

    # Same main-board, ST, price and liquidity guardrails as the v2.5.0 universe.
    eligible = snapshot[
        snapshot["is_mainboard"].fillna(False).astype(bool)
        & (~snapshot["is_st"].fillna(False).astype(bool))
        & snapshot["close"].between(2.0, 300.0)
        & (pd.to_numeric(snapshot["amount"], errors="coerce").fillna(0) >= 20_000_000)
        & snapshot["theme"].isin(THEMES)
    ].copy()

    # Reuse v2.5.0 live preselection score formula, but stratify within the four technology themes.
    amt = pd.to_numeric(eligible["amount"], errors="coerce").fillna(0)
    chg = pd.to_numeric(eligible["pct_change"], errors="coerce").fillna(0)
    turn = pd.to_numeric(eligible["turnover_rate"], errors="coerce").fillna(0)
    vr = pd.to_numeric(eligible["live_volume_ratio"], errors="coerce").fillna(1)
    amount_score = amt.rank(pct=True).fillna(0)
    chg_score = np.where(
        (chg >= 0) & (chg <= 6), 1.0,
        np.where((chg > 6) & (chg < 9.5), 0.78,
        np.where((chg >= -2.5) & (chg < 0), 0.58,
        np.where(chg >= 9.5, 0.68, 0.20)))
    )
    turn_score = np.where(
        (turn >= 1) & (turn <= 12), 1.0,
        np.where((turn > 12) & (turn <= 16), 0.65,
        np.where((turn > 16) & (turn <= 20), 0.35,
        np.where(turn > 20, 0.10, 0.55)))
    )
    vr_score = np.clip((vr - 0.7) / 1.8, 0, 1)
    eligible["live_pre_score"] = amount_score * 40 + chg_score * 25 + turn_score * 20 + vr_score * 15

    # 29 regular candidates, balanced across four themes; reserve one slot for the user's 605488 focus.
    selected_parts = []
    for theme in THEMES:
        selected_parts.append(
            eligible[eligible["theme"] == theme].sort_values(
                ["live_pre_score", "amount"], ascending=False
            ).head(7)
        )
    selected = pd.concat(selected_parts, ignore_index=True).drop_duplicates("symbol")
    selected = selected.sort_values(["live_pre_score", "amount"], ascending=False).head(29)
    special = snapshot[snapshot["symbol"].astype(str).str.zfill(6) == "605488"].copy()
    special_available = False
    special_passed_liquidity = False
    if len(special):
        special = special.iloc[[0]].copy()
        special_available = True
        special_passed_liquidity = bool(
            bool(special.iloc[0].get("is_mainboard", False))
            and not bool(special.iloc[0].get("is_st", False))
            and 2.0 <= float(special.iloc[0].get("close", 0)) <= 300.0
            and float(special.iloc[0].get("amount", 0) or 0) >= 20_000_000
        )
        if "605488" not in selected["symbol"].astype(str).str.zfill(6).tolist():
            special["theme"] = "机器人/自动化（特别观察）"
            special["live_pre_score"] = np.nan
            selected = pd.concat([selected, special], ignore_index=True)
        else:
            selected.loc[selected["symbol"].astype(str).str.zfill(6) == "605488", "theme"] = "机器人/自动化（特别观察）"
    selected["special_focus"] = selected["symbol"].astype(str).str.zfill(6).eq("605488")

    now_cn = datetime.now(ZoneInfo("Asia/Shanghai"))
    end = now_cn.strftime("%Y%m%d")
    start = (now_cn - timedelta(days=150)).strftime("%Y%m%d")
    rows, failures, short_history = [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {}
        for _, r in selected.iterrows():
            code = str(r["symbol"]).zfill(6)
            jobs[pool.submit(
                _fetch_one_history, code, str(r.get("name", "")), r.to_dict(), start, end
            )] = r
        for future in as_completed(jobs):
            r = jobs[future]
            code = str(r["symbol"]).zfill(6)
            try:
                frame = future.result()
                if frame is None or frame.empty:
                    failures.append(code)
                    continue
                history_count = int((frame["date"] < pd.Timestamp(now_cn.date())).sum())
                if history_count < 60:
                    short_history.append({"symbol": code, "history_days": history_count})
                    continue
                frame["industry"] = str(r.get("industry", "") or "")
                frame["theme"] = str(r.get("theme", ""))
                frame["special_focus"] = bool(r.get("special_focus", False))
                rows.append(frame)
            except Exception as exc:
                failures.append(f"{code}:{str(exc)[:100]}")

    if not rows:
        raise RuntimeError("科技候选历史行情全部获取失败。")

    market = pd.concat(rows, ignore_index=True)
    symbols = market["symbol"].astype(str).str.zfill(6).unique().tolist()

    # Use the same v2.5.0 public financial/flow enrichment used by the app's technology watchlist.
    quality_flow = fetch_watchlist_fundamentals_and_flow(symbols, max_workers=4)
    if quality_flow is not None and not quality_flow.empty:
        quality_flow["symbol"] = quality_flow["symbol"].astype(str).str.zfill(6)
        market["symbol"] = market["symbol"].astype(str).str.zfill(6)
        market = market.merge(quality_flow, on="symbol", how="left")

    global_errors = []
    try:
        global_snapshot = fetch_global_market_snapshot()
    except Exception as exc:
        global_snapshot = pd.DataFrame()
        global_errors.append(str(exc))
    try:
        news = fetch_global_news()
        news_errors = news.attrs.get("failures", [])
    except Exception as exc:
        news = pd.DataFrame()
        news_errors = [str(exc)]

    # Run the unchanged v2.5.0 scoring engine and configured risk rules.
    model_path = ROOT / "models" / "model.joblib"
    scores, _ = score_universe(
        market, cfg, holdings=None,
        model_path=str(model_path) if model_path.exists() else None,
    )
    scores["symbol"] = scores["symbol"].astype(str).str.zfill(6)
    theme_map = selected.set_index(selected["symbol"].astype(str).str.zfill(6))["theme"].to_dict()
    scores["theme"] = scores["symbol"].map(theme_map).fillna("其他科技观察")
    scores["special_focus"] = scores["symbol"].eq("605488")

    # Use the full-A live breadth and limit-up/down context.
    local_score = local_market_score(market_meta)
    old_market = pd.to_numeric(scores["market_score"], errors="coerce").fillna(0)
    scores["market_score"] = local_score
    scores["rule_score"] = (
        pd.to_numeric(scores["rule_score"], errors="coerce").fillna(0) - old_market + local_score
    ).round(2)

    # Replace sample-only current industry context with full-A same-industry breadth.
    old_industry = pd.to_numeric(scores["industry_score"], errors="coerce").fillna(10)
    scores = score_live_industry_context(scores, snapshot)
    new_industry = pd.to_numeric(scores["industry_score"], errors="coerce").fillna(10)
    scores["rule_score"] = (
        pd.to_numeric(scores["rule_score"], errors="coerce").fillna(0) - old_industry + new_industry
    ).round(2)

    # App-equivalent global overlay: local A-share market score and global score each contribute half.
    global_score = None
    global_breakdown = {}
    if global_snapshot is not None and len(global_snapshot):
        global_score, global_breakdown = score_global_market(global_snapshot, news_adjustment=0.0)
        old_market = pd.to_numeric(scores["market_score"], errors="coerce").fillna(10.0)
        blended_market = old_market * 0.5 + float(global_score)
        scores["market_score"] = blended_market.round(2)
        scores["rule_score"] = (
            pd.to_numeric(scores["rule_score"], errors="coerce").fillna(0) - old_market + blended_market
        ).round(2)

    scores = recompute_signals(scores, cfg)
    scores = scores.sort_values(
        ["combined_score", "trend_score", "industry_score", "relay_score"],
        ascending=False,
    ).reset_index(drop=True)

    # Aggregate actual full-A technology breadth, not just the deep-scan sample.
    tech_snapshot = snapshot[snapshot["theme"].isin(THEMES)].copy()
    theme_stats = []
    for theme in THEMES:
        g = tech_snapshot[tech_snapshot["theme"] == theme]
        if len(g):
            pct = pd.to_numeric(g["pct_change"], errors="coerce")
            theme_stats.append({
                "theme": theme,
                "universe_count": int(len(g)),
                "advancers": int((pct > 0).sum()),
                "decliners": int((pct < 0).sum()),
                "advance_ratio": round(float((pct > 0).mean()), 4),
                "average_change_pct": round(float(pct.mean()), 3),
                "limit_up_count": int((pct >= 9.5).sum()),
                "total_amount_yi": round(float(pd.to_numeric(g["amount"], errors="coerce").fillna(0).sum()) / 1e8, 2),
            })

    leaders = choose_leaders(scores)
    leader_records = []
    for rank, (_, row) in enumerate(leaders.iterrows(), start=1):
        levels = trade_levels(row, cfg)
        rec = {
            "rank": rank,
            "symbol": str(row["symbol"]).zfill(6),
            "name": row.get("name", ""),
            "theme": row.get("theme", ""),
            "close_intraday": clean_num(row.get("close")),
            "pct_change_intraday": clean_num(row.get("ret_1")) * 100 if not pd.isna(row.get("ret_1")) else None,
            "combined_score": clean_num(row.get("combined_score")),
            "market_score": clean_num(row.get("market_score")),
            "industry_score": clean_num(row.get("industry_score")),
            "quality_score": clean_num(row.get("quality_score")),
            "trend_score": clean_num(row.get("trend_score")),
            "execution_score": clean_num(row.get("execution_score")),
            "relay_score": clean_num(row.get("relay_score")),
            "relay_status": row.get("relay_status", ""),
            "signal": row.get("signal", ""),
            "volume_ratio": clean_num(row.get("vol_ratio5")),
            "turnover_rate": clean_num(row.get("turnover_rate")),
            "rsi14": clean_num(row.get("rsi14")),
            "atr14_pct": clean_num(row.get("atr14_pct")),
            "roe": clean_num(row.get("roe")),
            "net_profit_yoy": clean_num(row.get("net_profit_yoy")),
            "main_net_inflow_yi": clean_num(row.get("main_net_inflow")) / 1e8 if not pd.isna(row.get("main_net_inflow")) else None,
            "flow_date": row.get("flow_date", ""),
            "financial_report_date": row.get("financial_report_date", ""),
        }
        rec.update({k: clean_num(v) for k, v in levels.items() if k not in ["status", "reason"]})
        rec["trade_status"] = levels["status"]
        rec["trade_reason"] = levels["reason"]
        leader_records.append(rec)

    all_records = []
    for _, row in scores.iterrows():
        levels = trade_levels(row, cfg)
        rec = row.to_dict()
        rec["trade_status"] = levels["status"]
        rec["trade_reason"] = levels["reason"]
        rec["pullback_low"] = clean_num(levels["pullback_low"])
        rec["pullback_high"] = clean_num(levels["pullback_high"])
        rec["breakout_confirm"] = clean_num(levels["breakout_confirm"])
        rec["take_profit_1"] = clean_num(levels["take_profit_1"])
        rec["take_profit_2"] = clean_num(levels["take_profit_2"])
        all_records.append(rec)

    pd.DataFrame(leader_records).to_csv(ROOT / "v25_tech_leaders.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_records).to_csv(ROOT / "v25_tech_deep_scores.csv", index=False, encoding="utf-8-sig")

    flow_coverage = int(pd.to_numeric(quality_flow.get("main_net_inflow"), errors="coerce").notna().sum()) if quality_flow is not None and len(quality_flow) and "main_net_inflow" in quality_flow else 0
    fundamental_coverage = int(quality_flow[["roe", "net_profit_yoy"]].notna().any(axis=1).sum()) if quality_flow is not None and len(quality_flow) and all(c in quality_flow for c in ["roe", "net_profit_yoy"]) else 0
    special_rows = [x for x in leader_records if x["symbol"] == "605488"]
    special_score_rows = scores[scores["symbol"] == "605488"]
    special_score = None
    if len(special_score_rows):
        sr = special_score_rows.iloc[0]
        sl = trade_levels(sr, cfg)
        special_score = {
            "symbol": "605488", "name": sr.get("name", ""), "theme": sr.get("theme", ""),
            "close_intraday": clean_num(sr.get("close")),
            "pct_change_intraday": clean_num(sr.get("ret_1")) * 100 if not pd.isna(sr.get("ret_1")) else None,
            "combined_score": clean_num(sr.get("combined_score")),
            "trend_score": clean_num(sr.get("trend_score")),
            "industry_score": clean_num(sr.get("industry_score")),
            "relay_score": clean_num(sr.get("relay_score")),
            "relay_status": sr.get("relay_status", ""),
            "volume_ratio": clean_num(sr.get("vol_ratio5")),
            "turnover_rate": clean_num(sr.get("turnover_rate")),
            "atr14_pct": clean_num(sr.get("atr14_pct")),
            "trade_status": sl["status"], "trade_reason": sl["reason"],
            "pullback_low": clean_num(sl["pullback_low"]),
            "pullback_high": clean_num(sl["pullback_high"]),
            "breakout_confirm": clean_num(sl["breakout_confirm"]),
            "stop": clean_num(sl["stop"]),
            "take_profit_1": clean_num(sl["take_profit_1"]),
            "take_profit_2": clean_num(sl["take_profit_2"]),
        }

    result = {
        "strategy_version": "v2.5.0",
        "scan_started_cn": started,
        "scan_finished_cn": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S"),
        "data_mode": "盘中实时快照；价格、涨幅、成交额及技术信号均为采集时点数据，不是收盘数据",
        "universe": "沪深主板；排除ST、创业板、科创板、北交所；价格2-300元；正常候选成交额至少2000万元",
        "full_a_snapshot_count": int(len(snapshot)),
        "source_total_approx": int(snapshot.attrs.get("source_total", len(snapshot))),
        "snapshot_pages": int(snapshot.attrs.get("total_pages", 1)),
        "full_a_market_context": market_meta,
        "local_market_score_out_of_20": local_score,
        "global_market_score_out_of_10": global_score,
        "global_market_breakdown": global_breakdown,
        "global_market_snapshot": global_snapshot.where(pd.notna(global_snapshot), None).to_dict("records") if global_snapshot is not None and len(global_snapshot) else [],
        "global_market_failures": global_errors + (global_snapshot.attrs.get("failures", []) if global_snapshot is not None else []),
        "news_errors": news_errors,
        "news_headlines": news.head(20).where(pd.notna(news), None).to_dict("records") if news is not None and len(news) else [],
        "tech_universe_count": int(len(eligible)),
        "theme_stats_full_a": theme_stats,
        "deep_selected": int(len(selected)),
        "deep_loaded": int(market["symbol"].nunique()),
        "deep_failed": failures,
        "short_history": short_history,
        "history_window_calendar_days": 150,
        "financial_coverage_roe_or_profit": fundamental_coverage,
        "main_flow_coverage": flow_coverage,
        "ai_model": "app-equivalent path models/model.joblib; disabled if absent",
        "605488_in_snapshot": special_available,
        "605488_passed_regular_liquidity_filter": special_passed_liquidity,
        "605488_score_detail": special_score,
        "top5_leaders": leader_records,
    }
    with open(ROOT / "v25_tech_scan_meta.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print("V25_TECH_SCAN_BEGIN")
    print(json.dumps({
        "strategy_version": result["strategy_version"],
        "scan_started_cn": result["scan_started_cn"],
        "scan_finished_cn": result["scan_finished_cn"],
        "full_a_snapshot_count": result["full_a_snapshot_count"],
        "source_total_approx": result["source_total_approx"],
        "full_a_market_context": market_meta,
        "local_market_score_out_of_20": local_score,
        "global_market_score_out_of_10": global_score,
        "global_market_breakdown": global_breakdown,
        "tech_universe_count": len(eligible),
        "theme_stats_full_a": theme_stats,
        "deep_selected": len(selected),
        "deep_loaded": int(market["symbol"].nunique()),
        "deep_failed": failures,
        "financial_coverage_roe_or_profit": fundamental_coverage,
        "main_flow_coverage": flow_coverage,
        "global_market_snapshot": result["global_market_snapshot"],
        "news_headlines": result["news_headlines"][:12],
        "605488_in_snapshot": special_available,
        "605488_passed_regular_liquidity_filter": special_passed_liquidity,
        "605488_score_detail": special_score,
        "top5_leaders": leader_records,
    }, ensure_ascii=False, indent=2, default=str))
    print("V25_TECH_SCAN_END")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
