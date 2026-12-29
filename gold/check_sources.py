"""Check dated public XAU feeds. Read data only. Never change the ledger."""
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.request import urlopen
from .feed import decode


def read_sample(url):
    try:
        with urlopen(url, timeout=12) as response:
            chunk = response.read(8*1024*1024)
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(chunk)) as z:
                first = z.infolist()[0]
                with z.open(first) as data:
                    print(url, first.filename, repr(data.read(110)))
            return True
        if url.endswith(".bi5"):
            rows = decode(chunk)
            print(url, "valid", len(rows), "first", rows.get(0))
            return bool(rows)
        print(url, "length", len(chunk), "prefix", repr(chunk[:125]))
    except Exception as exc:
        print(url, str(exc)[:160])
    return False


if __name__ == "__main__":
    day = date.fromisoformat(json.loads(Path("gold/request.json").read_text())["session"])
    path = f"datafeed/XAUUSD/{day.year}/{day.month-1:02}/{day.day:02}/BID_candles_min_1.bi5"
    directory = f"https://ticks.ex2archive.com/ticks/XAUUSD/{day:%Y/%m}"
    name = f"Exness_XAUUSD_{day:%Y_%m_%d}.zip"
    urls = [f"https://{host}.dukascopy.com/{path}" for host in ("www", "datafeed")]
    urls += [f"{directory}/{name}", f"{directory}/{day.day:02}/{name}"]
    urls += ["https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10,DTWEXBGS&cosd=2026-12-01"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        if not any(list(pool.map(read_sample, urls))):
            raise SystemExit("No verified daily archive")
