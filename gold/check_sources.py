"""Run a read-only data quality check on a dated archive and its history."""
import json
from datetime import date, timedelta
from pathlib import Path
from .feed import feed


if __name__ == "__main__":
    day = date.fromisoformat(json.loads(Path("gold/request.json").read_text())["session"])
    with feed() as get:
        for i in (0, 1, 2, 3, 4, 5, 6, 35):
            d = day - timedelta(days=i)
            if d.weekday() >= 5 or (d.month, d.day) in {(12, 25), (1, 1)}:
                continue
            q, meta = get(d)
            print(meta, "missing before 17:00", sorted(set(range(1020)) - q.keys())[:25], flush=True)
