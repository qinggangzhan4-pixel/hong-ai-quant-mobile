"""Read-only XAUUSD bid/ask tick archive, aggregated on UTC minute boundaries."""
import csv
import hashlib
import io
import math
import re
import tempfile
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "https://ticks.ex2archive.com/ticks/XAUUSD"


class DataError(ValueError):
    """Untrusted, incomplete, or unavailable quotes."""


class Candle(NamedTuple):
    o: float
    h: float
    l: float
    c: float


class Quote(NamedTuple):
    bid: Candle
    ask: Candle


class ArchiveMissing(DataError):
    pass


def read_archive(url, limit):
    """Keep large monthly archives on disk and never unpack untrusted paths."""
    dest = tempfile.SpooledTemporaryFile(max_size=8*1024**2)
    try:
        for attempt in range(3):
            try:
                dest.seek(0)
                dest.truncate()
                request = Request(url, headers={"User-Agent": "XAU-Paper-Research/1.0"})
                with urlopen(request, timeout=25) as src:
                    while chunk := src.read(1024**2):
                        if dest.tell() + len(chunk) > limit:
                            raise DataError("oversized archive")
                        dest.write(chunk)
                dest.seek(0)
                if not zipfile.is_zipfile(dest):
                    raise DataError("invalid tick archive")
                dest.seek(0)
                return dest
            except HTTPError as exc:
                if exc.code == 404:
                    raise ArchiveMissing("daily archive not available") from exc
                if exc.code in (401, 403, 429) or attempt == 2:
                    raise DataError(f"archive HTTP {exc.code}") from exc
            except OSError as exc:
                if attempt == 2:
                    raise DataError(f"network failure: {exc}") from exc
            time.sleep(2**attempt)
    except BaseException:
        dest.close()
        raise


def add_tick(bar, value):
    if bar is None:
        return Candle(value, value, value, value)
    return Candle(bar.o, max(bar.h, value), min(bar.l, value), value)


STAMP = re.compile(r"(\d\d):(\d\d):(\d\d)(?:\.(\d{1,6}))?Z")


def parse_csv(source, day, monthly=False):
    raw = csv.reader(source, strict=True)
    header = next(raw, [])
    if header not in (["Exness", "Symbol", "Timestamp", "Bid", "Ask"],
                      ["Symbol", "Timestamp", "Bid", "Ask"]):
        raise DataError("unexpected archive schema")
    prefix = day.isoformat()
    rows, previous, count = {}, -1, 0
    digest = hashlib.sha256()
    for row in raw:
        if len(header) != len(row) or row[-4] != "XAUUSD":
            raise DataError("invalid record or instrument")
        timestamp, raw_bid, raw_ask = row[-3:]
        if timestamp[:10] != prefix:
            if monthly and timestamp[:7] == prefix[:7]:
                continue
            raise DataError("tick date does not match session")
        match = STAMP.fullmatch(timestamp[11:])
        if not match or timestamp[10] not in (" ", "T"):
            raise DataError("expected UTC timestamp")
        h, m, s = map(int, match.groups()[:3])
        micros = int((match[4] or "").ljust(6, "0"))
        minute = h * 60 + m
        tick = (minute * 60 + s)*1000000 + micros
        if h > 23 or m > 59 or s > 59 or tick < previous:
            raise DataError(f"{day}: invalid or unordered timestamp {timestamp}")
        bid, ask = float(raw_bid), float(raw_ask)
        if not 500 <= bid <= ask <= 25000 or not math.isfinite(ask):
            raise DataError("invalid or crossed XAUUSD quote")
        prev = rows.get(minute)
        rows[minute] = Quote(add_tick(prev.bid if prev else None, bid),
                             add_tick(prev.ask if prev else None, ask))
        digest.update(f"{timestamp},{raw_bid},{raw_ask}\n".encode())
        count += 1
        previous = tick
    if not rows:
        raise DataError(f"{day}: no dated ticks")
    return rows, {"session": str(day), "ticks": count, "paired_minutes": len(rows),
                  "tick_sha256": digest.hexdigest(), "archive": "monthly" if monthly else "daily"}


@contextmanager
def feed():
    monthly_cache, days = {}, {}

    def get(day):
        if day in days:
            return days[day]
        now = datetime.now(timezone.utc).date()
        if day >= now:
            raise DataError("session has not closed in UTC")
        directory = f"{BASE}/{day:%Y/%m}"
        name = f"Exness_XAUUSD_{day:%Y_%m_%d}"
        monthly = False
        try:
            handle = read_archive(f"{directory}/{day:%d}/{name}.zip", 64*1024**2)
        except ArchiveMissing:
            if (day.year, day.month) == (now.year, now.month):
                raise
            monthly = True
            name = f"Exness_XAUUSD_{day:%Y_%m}"
            if name not in monthly_cache:
                monthly_cache[name] = read_archive(f"{directory}/{name}.zip", 384*1024**2)
            handle = monthly_cache[name]
            handle.seek(0)
        try:
            with zipfile.ZipFile(handle) as z:
                if z.namelist() != [name + ".csv"]:
                    raise DataError("wrong symbol or archive name")
                info = z.infolist()[0]
                if info.file_size > (3072 if monthly else 256) * 1024**2:
                    raise DataError("oversized CSV")
                with z.open(info) as f, io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as src:
                    days[day] = parse_csv(src, day, monthly)
            return days[day]
        finally:
            if not monthly:
                handle.close()
    try:
        yield get
    finally:
        for f in monthly_cache.values():
            f.close()
