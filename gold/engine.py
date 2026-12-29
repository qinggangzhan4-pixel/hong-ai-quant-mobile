"""Sequential paper replay. Trades are fully closed before each settlement."""
from datetime import date, datetime, timedelta, timezone
from math import floor, isclose, isfinite
from zoneinfo import ZoneInfo

from .feed import DataError
from .signals import signal

NY = ZoneInfo("America/New_York")
START, END = 6 * 60, 16 * 60 + 55
FIRST_DAY = date(2026, 12, 30)


def clock(i):
    return f"{i//60:02}:{i%60:02}"


def trading_windows(day):
    # Fixed buffers around scheduled US morning releases. Close before FOMC time.
    def utc_minute(h, m):
        t = datetime(day.year, day.month, day.day, h, m, tzinfo=NY).astimezone(timezone.utc)
        return t.hour*60 + t.minute
    return ((START, utc_minute(8, 0)), (utc_minute(10, 30), END))


def session_ok(day):
    return day.weekday() < 5 and (day.month, day.day) not in {(12, 25), (1, 1)}


def week(day):
    return day.isocalendar()[:2]


def stop_reason(a, day_open, week_open, streak):
    r = a["rules"]
    if a["paused"]:
        return "drawdown_pause"
    if a["equity"] <= week_open * (1-r["week_loss_pct"]/100):
        return "week_limit"
    if a["equity"] <= day_open * (1-r["day_loss_pct"]/100):
        return "day_limit"
    if streak >= r["loss_streak_limit"]:
        return "loss_streak"
    return None


def position(a, idea, q, minute, day_open, week_open):
    name, s, atr = idea
    rules = a["rules"]
    slip, fee = rules["slippage_usd_oz_each_side"], rules["fee_usd_oz_each_side"]
    spread = q.ask.o - q.bid.o
    if not 0 <= spread <= rules["max_spread_usd_oz"]:
        return None
    entry = round((q.ask.o if s > 0 else q.bid.o) + s*slip, 3)
    distance = round(atr * rules["stop_atr"], 3)
    if distance <= spread + slip:
        return None
    cash = a["equity"]
    budget = min(cash * rules["risk_pct"]/100,
                 cash - day_open*(1-rules["day_loss_pct"]/100),
                 cash - week_open*(1-rules["week_loss_pct"]/100),
                 cash - a["peak_equity"]*(1-rules["pause_drawdown_pct"]/100))
    worst = distance + slip + 2*fee
    step = rules["size_step_oz"]
    qty = round(step * floor(min(budget/worst, cash*rules["max_notional_equity"]/entry)/step), 6)
    if qty < step:
        return None
    return {"strategy": name, "side": "long" if s > 0 else "short", "oz": qty,
            "entry_utc": clock(minute), "entry": entry, "spread": round(spread, 3),
            "stop": round(entry - s*distance, 3),
            "target": round(entry + s*distance*rules["target_r"], 3),
            "planned_risk": round(qty * worst, 2)}


def exit_order(pos, quote, forced):
    """If a minute touches both levels, assume a stop. Respect adverse gaps."""
    long = pos["side"] == "long"
    bar = quote.bid if long else quote.ask
    stop, target = pos["stop"], pos["target"]
    if (bar.o <= stop if long else bar.o >= stop):
        return "gap_stop", bar.o
    if (bar.o >= target if long else bar.o <= target):
        return "target", target
    if forced:
        return "time", bar.o
    if (bar.l <= stop if long else bar.h >= stop):
        return "stop", stop
    if (bar.h >= target if long else bar.l <= target):
        return "target", target
    return None


def settle_position(a, pos, day, minute, order):
    reason, price = order
    s = 1 if pos["side"] == "long" else -1
    r = a["rules"]
    fill = round(price - s*r["slippage_usd_oz_each_side"], 3)
    fee = pos["oz"] * 2 * r["fee_usd_oz_each_side"]
    pnl = round(s * (fill - pos["entry"]) * pos["oz"] - fee, 2)
    a["cash"] = a["equity"] = round(a["cash"] + pnl, 2)
    a["peak_equity"] = max(a["equity"], a["peak_equity"])
    dd = round(100*(1 - a["equity"]/a["peak_equity"]), 6)
    a["max_drawdown_pct"] = max(dd, a["max_drawdown_pct"])
    if dd >= r["pause_drawdown_pct"]:
        a["paused"] = True
    a["trades"].append({**pos, "session": day.isoformat(), "exit_utc": clock(minute),
                        "exit": fill, "reason": reason, "fees": round(fee, 4),
                        "pnl": pnl, "equity": a["equity"]})
    return pnl


def validate(a):
    if (a["account"] != "伦敦金独立模拟仓" or a["symbol"] != "XAUUSD"
            or a["currency"] != "USD" or a["simulation_only"] is not True
            or a["version"] != "xau-paper-1.0" or a["first_session_utc"] != str(FIRST_DAY)
            or a["initial_cash"] != 5000 or a["positions"] != []
            or not isinstance(a["paused"], bool)):
        raise DataError("unrecognized or non-flat account")
    limits = {"risk_pct": 0.5, "day_loss_pct": 1.5, "week_loss_pct": 3.0,
              "pause_drawdown_pct": 5.0, "loss_streak_limit": 3,
              "stop_atr": 1.5, "target_r": 2.0, "max_notional_equity": 1.0,
              "size_step_oz": 0.01, "max_spread_usd_oz": 1.0,
              "slippage_usd_oz_each_side": 0.1, "fee_usd_oz_each_side": 0.04}
    if a["rules"] != limits:
        raise DataError("unexpected risk parameters")
    equity = peak = a["initial_cash"]
    drawdown, prior_day, count = 0., None, 0
    for record in a["daily_records"]:
        d = date.fromisoformat(record["session"])
        if (prior_day is not None and d <= prior_day) or d < FIRST_DAY or record["opening_equity"] != equity:
            raise DataError("unexpected session ordering or opening equity")
        if record["trades"] < 0:
            raise DataError("negative trade count")
        part = a["trades"][count:count+record["trades"]]
        for t in part:
            if t["session"] != str(d) or not isfinite(t["pnl"]):
                raise DataError("invalid trade record")
            equity = round(equity + t["pnl"], 2)
            if equity != t["equity"]:
                raise DataError("trade equity mismatch")
            peak = max(peak, equity)
            drawdown = max(drawdown, round(100*(1-equity/peak), 6))
        count += len(part)
        if (len(part) != record["trades"] or equity != record["equity"]
                or round(equity-record["opening_equity"], 2) != record["pnl"]):
            raise DataError("day does not reconcile")
        prior_day = d
    if (count != len(a["trades"]) or a["cash"] != equity or a["equity"] != equity
            or a["peak_equity"] != peak or not isclose(a["max_drawdown_pct"], drawdown)
            or (drawdown >= limits["pause_drawdown_pct"] and not a["paused"])
            or a["last_processed_session"] != (str(prior_day) if prior_day else None)):
        raise DataError("ledger does not reconcile")


def previous(day, n=3):
    result = []
    while len(result) < n:
        day -= timedelta(days=1)
        if session_ok(day):
            result.append(day)
    return result[::-1]


def require_minutes(rows, n, day):
    missing = [i for i in range(n) if i not in rows]
    if missing:
        raise DataError(f"{day} missing {len(missing)} minutes, first {clock(missing[0])} UTC")
    return [rows[i].bid for i in range(n)]


def market(day, get):
    from .signals import closed_bars
    q, source = get(day)
    prices = require_minutes(q, END + 1, day)
    history, sources = [], []
    for d in previous(day):
        raw, meta = get(d)
        hist = require_minutes(raw, 960, d)
        history.append(closed_bars(hist, 60, 960))
        sources.append(meta)
    return history, prices, q, [*sources, source]


def replay(a, day, dataset, decide=signal, macro=None):
    """Mutate only the caller's isolated working copy, never touch disk."""
    history, prices, quotes, sources = dataset
    opening = a["equity"]
    week_open = next((r["opening_equity"] for r in a["daily_records"]
                      if week(date.fromisoformat(r["session"])) == week(day)), opening)
    trade_start = len(a["trades"])
    streak = triggered = rejected = vetoes = 0
    pos = None
    for start, end in trading_windows(day):
        for i in range(start, end + 1):
            if pos is None:
                if i == end or i % 5 or stop_reason(a, opening, week_open, streak):
                    continue
                idea = decide(history, prices[:i], i)
                if not idea:
                    continue
                triggered += 1
                if macro and macro["bias"] == -idea[1]:
                    vetoes += 1
                    continue
                pos = position(a, idea, quotes[i], i, opening, week_open)
                if pos is None:
                    rejected += 1
                    continue
            order = exit_order(pos, quotes[i], i == end)
            if order:
                pnl = settle_position(a, pos, day, i, order)
                pos = None
                streak = streak + 1 if pnl < 0 else 0
        if pos is not None:
            raise DataError("unclosed position at session boundary")
    summary = {"session": str(day), "opening_equity": opening, "equity": a["equity"],
               "pnl": round(a["equity"] - opening, 2), "trades": len(a["trades"])-trade_start,
               "signals": triggered, "rejected": rejected, "macro_vetoes": vetoes,
               "macro_used": macro,
               "halt": stop_reason(a, opening, week_open, streak),
               "week_open": week_open, "source": "Exness XAUUSD", "data": sources[-1]}
    a["daily_records"].append(summary)
    a["last_processed_session"] = str(day)
    return summary
