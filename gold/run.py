"""Consume a fixed gold/request.json and emit one atomic, idempotent result."""
import copy
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from .engine import FIRST_DAY, market, previous, replay, session_ok, validate
from .feed import DataError, feed
from .macro import prior_snapshot, snapshot

ACCOUNT = Path("paper_gold_xauusd.json")
REQUEST = Path("gold/request.json")
MACRO = Path("gold/macro.json")
RECEIPT = Path("gold/receipt.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def plan(req, a, today):
    validate(a)
    if set(req) != {"mode", "session", "request_id"} or not re.fullmatch(
            r"xau-[a-z0-9-]{5,64}", req["request_id"]):
        raise DataError("invalid request")
    target = date.fromisoformat(req["session"])
    if str(target) != req["session"] or target >= today:
        raise DataError("only completed UTC days are eligible")
    if req["mode"] == "check":
        if not session_ok(target) or target >= FIRST_DAY or a["daily_records"]:
            raise DataError("check mode is for a pre-launch control day only")
        return previous(target, 4) + [target]
    if req["mode"] != "settle" or target < FIRST_DAY:
        raise DataError("invalid settlement request")
    last = a["last_processed_session"]
    start = date.fromisoformat(last) + timedelta(days=1) if last else FIRST_DAY
    result = []
    while start <= target:
        if session_ok(start):
            result.append(start)
        start += timedelta(days=1)
    return result


def process(req, ledger, today, get, macros):
    sessions = plan(req, ledger, today)
    working = copy.deepcopy(ledger)
    results, provenance = [], {}
    for day in sessions:
        print(f"Reading session {day} UTC", flush=True)
        dataset = market(day, get)
        for meta in dataset[-1]:
            provenance[meta["session"]] = meta
        m = prior_snapshot(macros, day)
        record = replay(working, day, dataset, macro=m)
        results.append(record)
    details = {"source": "Exness XAUUSD", "input_audit": list(provenance.values())}
    if req["mode"] == "check":
        if round(sum(t["pnl"] for t in working["trades"]), 2) != round(working["equity"] - ledger["equity"], 2):
            raise DataError("historical control does not reconcile")
        return ledger, {**details, "status": "checked", "check_only": results,
                        "check_trades": working["trades"], "posted": []}
    validate(working)
    status = "settled" if results else "unchanged"
    if not results and not session_ok(date.fromisoformat(req["session"])):
        status = "closed"
    return working, {**details, "status": status, "posted": results,
                     "trades": working["trades"][len(ledger["trades"]):]}


def run():
    req = read(REQUEST)
    receipt = {**req, "simulation_only": True, "symbol": "XAUUSD"}
    now = datetime.now(timezone.utc)
    try:
        account = read(ACCOUNT)
        macros = read(MACRO)
        with feed() as get:
            result, details = process(req, account, now.date(), get, macros)
        receipt.update(details, equity=result["equity"], cash=result["cash"],
                       last_processed_session=result["last_processed_session"],
                       paused=result["paused"], max_drawdown_pct=result["max_drawdown_pct"])
        try:
            sample = snapshot()
            receipt["macro_snapshot"] = sample
            write(MACRO, [*macros, sample][-30:])
        except Exception as exc:
            receipt["macro_unavailable"] = str(exc)[:180]
        if result != account:
            write(ACCOUNT, result)
    except Exception as exc:
        receipt = {**req, "simulation_only": True, "symbol": "XAUUSD", "status": "blocked",
                   "error": f"{type(exc).__name__}: {str(exc)[:300]}", "posted": []}
    receipt["completed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write(RECEIPT, receipt)
    print("XAUUSD", receipt["status"], receipt.get("error", ""), flush=True)
    return int(receipt["status"] == "blocked")


if __name__ == "__main__":
    sys.exit(run())
