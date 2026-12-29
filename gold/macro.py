"""Timestamped FRED snapshots. Never reconstruct a release using later data."""
import csv
import io
import math
from datetime import date, datetime, time, timedelta, timezone
from urllib.request import urlopen

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10,DTWEXBGS"


def snapshot():
    with urlopen(URL, timeout=12) as resp:
        blob = resp.read(1000001)
    if len(blob) > 1000000:
        raise ValueError("FRED file too large")
    return parse(blob.decode("utf-8-sig"), datetime.now(timezone.utc))


def parse(text, now):
    values = {"DFII10": [], "DTWEXBGS": []}
    for row in csv.DictReader(io.StringIO(text)):
        day = date.fromisoformat(row["observation_date"])
        for symbol, obs in values.items():
            if row[symbol] and row[symbol] != "." and day <= now.date():
                v = float(row[symbol])
                if not math.isfinite(v) or (obs and day <= obs[-1][0]):
                    raise ValueError("invalid macro series")
                obs.append((day, v))
    out = {"observed_utc": now.isoformat(timespec="seconds")}
    signs = []
    for name, obs in values.items():
        if len(obs) < 6:
            raise ValueError("insufficient macro history")
        delta = round(obs[-1][1]-obs[-6][1], 6)
        out[name] = {"date": str(obs[-1][0]), "change_5obs": delta}
        signs.append((delta > 0) - (delta < 0))
    out["bias"] = -signs[0] if signs[0] == signs[1] else 0
    return out


def prior_snapshot(history, day):
    cutoff = datetime.combine(day, time(6), tzinfo=timezone.utc)
    for item in reversed(history):
        observed = datetime.fromisoformat(item["observed_utc"])
        if (cutoff - timedelta(days=5) <= observed < cutoff
                and item["bias"] in (-1, 0, 1)
                and all(0 <= (day-date.fromisoformat(item[s]["date"])).days <= 10
                        for s in ("DFII10", "DTWEXBGS"))):
            return item
    return None
