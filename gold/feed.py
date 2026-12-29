"""UTC, two-sided XAUUSD minute candles. Standard library only."""
import hashlib
import lzma
import math
import struct
import time
from datetime import date, datetime, timezone
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "https://datafeed.dukascopy.com/datafeed/XAUUSD"
ROW = struct.Struct(">5If")


class DataError(ValueError):
    """Untrusted or missing market data."""


class Candle(NamedTuple):
    o: float
    h: float
    l: float
    c: float


class Quote(NamedTuple):
    bid: Candle
    ask: Candle


def decode(payload):
    if not payload or len(payload) > 256000:
        raise DataError("missing or oversized BI5 payload")
    try:
        stream = lzma.LZMADecompressor(memlimit=128 * 1024 * 1024)
        raw = stream.decompress(payload, max_length=1440 * ROW.size + 1)
    except lzma.LZMAError as exc:
        raise DataError("bad LZMA file") from exc
    if not stream.eof or stream.unused_data or len(raw) != 1440 * ROW.size:
        raise DataError(f"short or invalid day file: {len(raw)} bytes")
    bars = {}
    for i, (seconds, op, close, low, high, volume) in enumerate(ROW.iter_unpack(raw)):
        if seconds != 60 * i or not math.isfinite(volume) or volume < 0:
            raise DataError(f"invalid time or volume at minute {i}")
        if volume == 0:
            continue
        if not 500000 <= low <= min(op, close) <= max(op, close) <= high <= 25000000:
            raise DataError(f"invalid XAUUSD price or scale at minute {i}")
        bars[i] = Candle(op/1000, high/1000, low/1000, close/1000)
    return bars


def download(day, side):
    if side not in ("BID", "ASK"):
        raise ValueError(side)
    if day >= datetime.now(timezone.utc).date():
        raise DataError("incomplete UTC day")
    url = f"{BASE}/{day.year}/{day.month - 1:02}/{day.day:02}/{side}_candles_min_1.bi5"
    error = "no data"
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "XAU-Paper-Research/1.0"})
            with urlopen(req, timeout=14) as resp:
                raw = resp.read(256001)
            rows = decode(raw)
            return rows, hashlib.sha256(raw).hexdigest()
        except HTTPError as exc:
            error = f"HTTP {exc.code}"
            if exc.code in (403, 404, 429):
                break
        except (OSError, DataError) as exc:
            error = str(exc)
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise DataError(f"{day} {side}: {error}")


def fetch_day(day):
    bid, bh = download(day, "BID")
    ask, ah = download(day, "ASK")
    pairs = {}
    for i in sorted(bid.keys() & ask.keys()):
        b, a = bid[i], ask[i]
        if any(x > y for x, y in zip(b, a)):
            raise DataError(f"{day} crossed quote at {i}")
        pairs[i] = Quote(b, a)
    return pairs, {"session": str(day), "bid_sha256": bh, "ask_sha256": ah,
                   "paired_minutes": len(pairs)}


if __name__ == "__main__":
    import json
    from pathlib import Path
    day = date.fromisoformat(json.loads(Path("gold/request.json").read_text())["session"])
    quotes, quality = fetch_day(day)
    print(quality)
    if not quotes:
        raise DataError("empty market session")
    print("First/last UTC minute, first quote", min(quotes), max(quotes), quotes[min(quotes)])
