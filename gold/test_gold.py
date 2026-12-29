"""Offline tests, no external feed or account writes."""
import copy
import io
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from .engine import (FIRST_DAY, END, exit_order, market, position, replay,
                     settle_position, stop_reason, trading_windows, validate)
from .feed import Candle, DataError, Quote, parse_csv
from .macro import parse, prior_snapshot
from .run import plan, process
from .report import page
from .signals import closed_bars, signal

D = FIRST_DAY
TODAY = D + timedelta(days=1)
REQUEST = {"mode": "settle", "session": str(D), "request_id": "xau-test-run"}
CHECK = {"mode": "check", "session": "2026-12-28", "request_id": "xau-test-check"}


def account():
    root = Path(__file__).resolve().parents[1]
    a = json.loads((root / "paper_gold_xauusd.json").read_text(encoding="utf8"))
    # Only build a test copy. Tests must remain valid as the actual ledger grows.
    a.update(cash=5000., equity=5000., peak_equity=5000., max_drawdown_pct=0.,
             positions=[], trades=[], daily_records=[], last_processed_session=None, paused=False)
    return a


def bar(p, amplitude=0.25):
    return Candle(p, p + amplitude, p - amplitude, p)


def quote(p, spread=0.2, amplitude=0.25):
    return Quote(bar(p, amplitude), bar(p+spread, amplitude))


def fake(day):
    return dict.fromkeys(range(END + 1), quote(3000)), {"session": str(day)}


def buy(*_):
    return "ma10_pullback", 1, 2.


class GoldTests(unittest.TestCase):
    def test_actual_account_reconciles(self):
        root = Path(__file__).resolve().parents[1]
        validate(json.loads((root / "paper_gold_xauusd.json").read_text(encoding="utf8")))

    def test_tick_open_high_low_close_and_source(self):
        rows = "Exness,Symbol,Timestamp,Bid,Ask\n"
        for idx, price in enumerate((3000, 3003, 2999, 3001)):
            rows += f"exness,XAUUSD,{D} 02:34:00.00{idx}Z,{price},{price + .4}\n"
        candles, info = parse_csv(io.StringIO(rows), D)
        self.assertEqual(candles[154].bid, Candle(3000, 3003, 2999, 3001))
        self.assertEqual(candles[154].ask.c, 3001.4)
        self.assertEqual(info["ticks"], 4)
        for src in (rows.replace("XAUUSD", "XAGUSD"), rows.replace("3000.4", "2999"),
                    rows.replace("00.003Z", "00.000Z"), rows.replace("00.003Z", "00.003"),
                    rows.replace(str(D), str(TODAY))):
            with self.assertRaises(DataError):
                parse_csv(io.StringIO(src), D)

    def test_ordering_validation(self):
        for bad in ({"cash": 0}, {"simulation_only": False}, {"last_processed_session": str(D)},
                    {"positions": [{"qty": 2}]}, {"rules": {}}):
            with self.assertRaises(DataError):
                plan(REQUEST, {**account(), **bad}, TODAY)

    def test_invalid_session(self):
        for bad in ({"session": str(TODAY)}, {"session": "2026-12-29"}, {"mode": "real"},
                    {"mode": "check"}, {"request_id": "bad\nid"}):
            with self.assertRaises(DataError):
                plan({**REQUEST, **bad}, account(), TODAY)

    def test_market_gap_aborts(self):
        a = account()
        def bad(d):
            q, meta = fake(d)
            q.pop(674)
            return q, meta
        with self.assertRaises(DataError):
            process(REQUEST, a, TODAY, bad, [])
        self.assertEqual(a, account())

    def test_check_never_posts(self):
        a = account()
        result, receipt = process(CHECK, a, TODAY, fake, [])
        self.assertEqual(result, account())
        self.assertEqual(receipt["status"], "checked")
        self.assertEqual(receipt["posted"], [])
        self.assertEqual(len(receipt["check_only"]), 5)
        self.assertIn("未计入", page(result, receipt))

    def test_idempotent_and_catch_up(self):
        a = account()
        result, r = process(REQUEST, a, TODAY, fake, [])
        self.assertEqual(a, account())
        self.assertEqual(len(r["posted"]), 1)
        same, r = process(REQUEST, result, TODAY, lambda _: self.fail("refetched"), [])
        self.assertEqual(r["status"], "unchanged")
        self.assertEqual(result, same)
        req = dict(REQUEST, session="2027-01-04")
        self.assertEqual(plan(req, result, date(2027, 1, 5)), [TODAY, date(2027, 1, 4)])

    def test_stops_targets_and_gaps(self):
        for s in (-1, 1):
            p = position(account(), ("bbi_turn", s, 10.), quote(3600), 365, 5000, 5000)
            self.assertLessEqual(p["planned_risk"], 25)
            self.assertLessEqual(p["entry"] * p["oz"], 5000)
            self.assertAlmostEqual(abs(p["stop"]-p["entry"]), 15)
            self.assertAlmostEqual(abs(p["target"]-p["entry"]), 30)
            self.assertEqual(exit_order(p, quote(3600, amplitude=50), False)[0], "stop")
            self.assertEqual(exit_order(p, quote(3600-40*s), False)[0], "gap_stop")
            self.assertEqual(exit_order(p, quote(3600+40*s), False)[0], "target")
            self.assertEqual(exit_order(p, quote(3600), True)[0], "time")
            self.assertIsNone(exit_order(p, quote(3600), False))
        self.assertIsNone(position(account(), buy(), quote(3000, 1.5), 400, 5000, 5000))

    def test_entry_no_lookahead_and_three_losses(self):
        a = account()
        data = market(D, fake)
        for i in [360, 365, 370]:
            data[2][i] = quote(3000, amplitude=12)
        def rule(history, prices, minute):
            self.assertEqual(len(prices), minute)
            return buy()
        rec = replay(a, D, data, rule)
        self.assertEqual(rec["trades"], 3)
        self.assertEqual(rec["halt"], "loss_streak")
        self.assertLess(rec["pnl"], 0)
        validate(a)
        tampered = copy.deepcopy(a)
        tampered["trades"][0]["pnl"] += 5
        with self.assertRaises(DataError):
            validate(tampered)

    def test_round_trip_costs_and_forced_flat(self):
        a = account()
        replay(a, D, market(D, fake), buy)
        self.assertEqual([t["exit_utc"] for t in a["trades"]], ["13:00", "16:55"])
        t = a["trades"][0]
        self.assertEqual(t["pnl"], round(-.48 * t["oz"], 2))
        self.assertEqual(a["positions"], [])
        validate(a)

    def test_risk_limits_and_drawdown(self):
        a = account()
        self.assertEqual(stop_reason(a, 5100, 5000, 0), "day_limit")
        self.assertEqual(stop_reason(a, 5000, 5200, 0), "week_limit")
        p = position(a, buy(), quote(3000), 390, 5000, 5000)
        settle_position(a, p, D, 400, ("gap_stop", 2700))
        self.assertTrue(a["paused"])
        self.assertEqual(stop_reason(a, 5000, 5000, 0), "drawdown_pause")

    def test_settlement_file_write_repeat_and_failure(self):
        from . import run as runner
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {k: root / (k + ".json") for k in ["ACCOUNT", "MACRO", "REQUEST", "RECEIPT"]}
            runner.write(files["ACCOUNT"], account())
            runner.write(files["MACRO"], [])
            runner.write(files["REQUEST"], REQUEST)
            with (patch.multiple(runner, **files),
                  patch.object(runner, "feed") as data,
                  patch.object(runner, "snapshot", side_effect=OSError("offline")),
                  patch.object(runner, "datetime") as dt,
                  patch.object(runner, "replay", side_effect=lambda a,d,q,macro: replay(a,d,q,buy,macro))):
                data.return_value.__enter__.return_value = fake
                dt.now.return_value = datetime(2026, 12, 31, 3, tzinfo=timezone.utc)
                self.assertEqual(runner.run(), 0)
                raw = files["ACCOUNT"].read_bytes()
                a, r = runner.read(files["ACCOUNT"]), runner.read(files["RECEIPT"])
                self.assertEqual(r["status"], "settled")
                self.assertEqual(a["last_processed_session"], str(D))
                self.assertEqual(len(r["trades"]), 2)
                self.assertIn("均线回踩", page(a, r))
                self.assertEqual(runner.run(), 0)
                self.assertEqual(runner.read(files["RECEIPT"])["status"], "unchanged")
                self.assertEqual(files["ACCOUNT"].read_bytes(), raw)
                runner.write(files["REQUEST"], {**REQUEST, "session": "2026-12-31"})
                dt.now.return_value = datetime(2027, 1, 1, 3, tzinfo=timezone.utc)
                data.return_value.__enter__.return_value = lambda d: ({}, {})
                self.assertEqual(runner.run(), 1)
                self.assertEqual(runner.read(files["RECEIPT"])["status"], "blocked")
                self.assertEqual(files["ACCOUNT"].read_bytes(), raw)

    def test_dst(self):
        self.assertEqual(trading_windows(D), ((360, 780), (930, END)))
        self.assertEqual(trading_windows(date(2027, 7, 7)), ((360, 720), (870, END)))

    def test_macro_cutoff_and_veto(self):
        text = "observation_date,DFII10,DTWEXBGS\n" + "".join(
            f"2026-12-{day},{day/10},{day+100}\n" for day in range(20, 26))
        m = parse(text, datetime(2026, 12, 30, 5, 59, tzinfo=timezone.utc))
        self.assertEqual(prior_snapshot([m], D)["bias"], -1)
        self.assertIsNone(prior_snapshot([m], date(2026, 12, 29)))
        self.assertIsNone(prior_snapshot([m], date(2027, 1, 11)))
        r = replay(account(), D, market(D, fake), buy, m)
        self.assertGreater(r["macro_vetoes"], 0)
        self.assertEqual(r["trades"], 0)

    def test_price_setup_both_directions(self):
        for s in (1, -1):
            hist = [[bar(3000+s*(i*16+j)) for j in range(16)] for i in range(3)]
            prices = [bar(3000+s*(48+i//60)) for i in range(360)]
            prices += [Candle(3000+s*53, 3000+s*57+.5 if s>0 else 2947.5,
                              3052.5 if s>0 else 2942.5, 3000+s*57)] * 5
            self.assertEqual(signal(hist, prices, 365)[:2], ("asia_breakout", s))
            self.assertEqual(signal(hist, prices+[bar(9000)]*120, 365),
                             signal(hist, prices, 365))
            self.assertEqual(len(closed_bars(prices, 60, 365)), 6)


if __name__ == "__main__":
    unittest.main()
