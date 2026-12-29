"""Signals evaluated only at the end of a closed 5-minute bar, in UTC."""
from statistics import fmean
from .feed import Candle, DataError


def combine(candles):
    return Candle(candles[0].o, max(x.h for x in candles),
                  min(x.l for x in candles), candles[-1].c)


def closed_bars(prices, width, until):
    """Use only full, left-closed groups with end time <= until."""
    return [combine(prices[i:i + width]) for i in range(0, until - width + 1, width)]


def ma(xs, n):
    if len(xs) < n:
        raise DataError("insufficient indicator history")
    return fmean(xs[-n:])


def bbi(closes):
    return fmean(ma(closes, n) for n in (3, 6, 12, 24))


def atr14(bars):
    if len(bars) < 15:
        raise DataError("insufficient ATR history")
    return fmean(max(b.h, a.c) - min(b.l, a.c) for a, b in zip(bars[-15:-1], bars[-14:]))


def signal(history, today, minute):
    """Return (setup, signed side, 15-minute ATR) or None, with no fill-bar access.

    Each history row is a previous research day with 16 complete UTC hours.
    The same fixed window is used for its H1, H4 and session-close features.
    """
    if minute < 360 or minute % 5 or minute > len(today) or len(history) != 3:
        raise DataError("bad signal boundary")
    if any(len(x) != 16 for x in history):
        raise DataError("warmup requires three 16-hour research sessions")
    prior = [row.c for row in (history[0][-1], history[1][-1], history[2][-1])]
    hourly = [x for d in history for x in d] + closed_bars(today, 60, minute)
    h1 = [x.c for x in hourly]
    h4 = [x.c for x in closed_bars(hourly, 4, len(hourly))]
    m15 = closed_bars(today, 15, minute)
    closes = [x.c for x in m15]
    atr = atr14(m15)
    if atr <= 0:
        return None
    last = combine(today[minute-5:minute])
    prev = today[minute-6].c
    # An hourly trend, confirmed by 4h and prior session direction.
    for s in (1, -1):
        if not (s * (h1[-1] - ma(h1, 30)) > 0 and
                s * (ma(h1, 30) - ma(h1[:-1], 30)) > 0 and
                s * (h4[-1] - ma(h4, 3)) > 0 and
                s * (prior[-1] - ma(prior, 3)) >= 0 and
                s * (last.c - last.o) > 0):
            continue
        level = ma(h1, 10)
        if (minute % 15 == 0 and m15[-1].l <= level <= m15[-1].h
                and s * (last.c - level) > 0 and s * (last.c - prev) > 0):
            return "ma10_pullback", s, atr
        if (minute % 15 == 0 and len(closes) >= 25
                and s * (closes[-2] - bbi(closes[:-1])) <= 0
                and s * (closes[-1] - bbi(closes)) > 0):
            return "bbi_turn", s, atr
        asian = combine(today[:360])
        edge = asian.h if s == 1 else asian.l
        if (365 <= minute <= 720 and s * (prev - edge) <= 0
                and s * (last.c - edge) > 0.05 * atr):
            return "asia_breakout", s, atr
    return None
