from __future__ import annotations

import math
import pandas as pd


MAINBOARD_PREFIXES = ("000", "001", "002", "003", "600", "601", "603", "605")


def _num(row, key, fallback=None):
    value = row.get(key, fallback)
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "是"}:
            return True
        if normalized in {"false", "0", "no", "n", "否"}:
            return False
        return None
    return bool(value)


def _bool(row, key):
    return _as_bool(row.get(key, None))


def _mainboard(symbol):
    code = str(symbol or "").zfill(6)
    return code.startswith(MAINBOARD_PREFIXES)


def _evaluate(row, checks):
    missing = []
    failed = []
    passed = []
    for field, label, predicate in checks:
        value = row.get(field, None)
        if value is None or pd.isna(value):
            missing.append(label)
            continue
        try:
            ok = bool(predicate(value))
        except Exception:
            ok = False
        if ok:
            passed.append(label)
        else:
            failed.append(label)

    if missing:
        status = "data_missing"
    elif failed:
        status = "not_pass"
    else:
        status = "candidate"
    return {"status": status, "reasons": passed + [f"未满足：{x}" for x in failed], "missing": missing}


def auction_breakout_watch(row, config: dict | None = None) -> dict:
    """首板/连板竞价筛选与尾盘潜伏首板；只输出研究信号，不生成订单。"""
    cfg = (config or {}).get("auction_breakout", {})
    symbol = str(row.get("symbol", "")).zfill(6)
    is_st = _bool(row, "is_st")
    is_st_verified = _bool(row, "is_st_verified")

    if not _mainboard(symbol):
        base_status, base_reason = "excluded", "仅沪深主板；排除创业板、科创板、北交所"
    elif is_st is True:
        base_status, base_reason = "excluded", "ST/*ST或退市风险股票排除"
    elif is_st is None or is_st_verified is not True:
        base_status, base_reason = "data_missing", "ST状态未核实"
    else:
        base_status, base_reason = None, None

    def result(prefix, checks):
        if base_status:
            return {
                f"{prefix}_status": base_status,
                f"{prefix}_reasons": base_reason,
                f"{prefix}_missing": "ST/主板资格核验" if base_status == "data_missing" else "",
            }
        evaluated = _evaluate(row, checks)
        return {
            f"{prefix}_status": evaluated["status"],
            f"{prefix}_reasons": "；".join(evaluated["reasons"]),
            f"{prefix}_missing": "；".join(evaluated["missing"]),
        }

    open_row = dict(row)
    open_gap_pct = _num(row, "open_gap_pct")
    if open_gap_pct is None:
        gap = _num(row, "gap")
        open_gap_pct = gap * 100 if gap is not None else None
    open_row["open_gap_pct"] = open_gap_pct

    first_cfg = cfg.get("first_board", {})
    original_row = row
    row = open_row
    first = result("auction_first_board", [
        ("auction_turnover_rate_pct", "今日集合竞价换手率>0.1%", lambda v: float(v) > first_cfg.get("auction_turnover_rate_min_pct", 0.1)),
        ("open_gap_pct", "今日实际开盘涨幅>3%", lambda v: float(v) > first_cfg.get("open_gap_min_pct", 3.0)),
        ("prev2_amplitude_max_pct", "前两个交易日振幅均<18.6%", lambda v: float(v) < first_cfg.get("prev2_amplitude_max_pct", 18.6)),
        ("volume_not_shrinking", "未缩量", lambda v: _as_bool(v) is True),
        ("limit_up_count_3m", "近3个月涨停次数>0", lambda v: float(v) > 0),
        ("auction_0925_locked_limit_up", "9:25未封涨停", lambda v: _as_bool(v) is False),
        ("prev_is_limit_up", "昨日未涨停", lambda v: _as_bool(v) is False),
    ])

    relay_cfg = cfg.get("one_to_two", {})
    one_to_two = result("auction_one_to_two", [
        ("open_gap_pct", "今日实际开盘涨幅>3%", lambda v: float(v) > relay_cfg.get("open_gap_min_pct", 3.0)),
        ("prev_turnover_rate_pct", "前一交易日换手率>8%（暂按原图'成交>8%'解释）", lambda v: float(v) > relay_cfg.get("prev_day_turnover_min_pct", 8.0)),
        ("auction_volume_ratio", "集合竞价量比>10", lambda v: float(v) > relay_cfg.get("auction_volume_ratio_min", 10.0)),
        ("limit_up_count_3m", "近3个月涨停次数>1", lambda v: float(v) > relay_cfg.get("limit_up_count_3m_min", 1)),
        ("prev_is_limit_up", "前一交易日涨停", lambda v: _as_bool(v) is True),
        ("open_locked_limit_up", "今日开盘未封涨停", lambda v: _as_bool(v) is False),
    ])

    # 原图对“连B”列出的条件与“1进2”逐项相同；不擅自添加连板数门槛。
    consecutive = {
        "auction_consecutive_status": "definition_pending",
        "auction_consecutive_reasons": "原图所列条件与1进2逐项相同；缺少连续涨停板数/前序连板定义，暂不单独判定",
        "auction_consecutive_missing": "连B与1进2的区分规则",
    }

    row = original_row
    tail_cfg = cfg.get("tail_end_first_board", {})
    pct_change = _num(row, "pct_change_pct")
    if pct_change is None:
        ret1 = _num(row, "ret_1")
        pct_change = ret1 * 100 if ret1 is not None else None
    tail_row = dict(row)
    tail_row["pct_change_pct"] = pct_change
    tail_eval = _evaluate(tail_row, [
        ("live_volume_ratio", "量比>3且<10", lambda v: tail_cfg.get("volume_ratio_min", 3.0) < float(v) < tail_cfg.get("volume_ratio_max", 10.0)),
        ("pct_change_pct", "当日涨幅>3%且<8%", lambda v: tail_cfg.get("pct_change_min_pct", 3.0) < float(v) < tail_cfg.get("pct_change_max_pct", 8.0)),
        ("close", "股价>4元", lambda v: float(v) > tail_cfg.get("min_price", 4.0)),
        ("turnover_rate", "换手率>2%且<15%", lambda v: tail_cfg.get("turnover_min_pct", 2.0) < float(v) < tail_cfg.get("turnover_max_pct", 15.0)),
        ("closing_auction_amount", "尾盘竞价金额>500万元", lambda v: float(v) > tail_cfg.get("closing_auction_amount_min_cny", 5_000_000)),
        ("speed", "涨速>0", lambda v: float(v) > tail_cfg.get("speed_min", 0.0)),
    ])
    tail = {
        "auction_tail_first_status": tail_eval["status"],
        "auction_tail_first_reasons": "；".join(tail_eval["reasons"]),
        "auction_tail_first_missing": "；".join(tail_eval["missing"]),
    }
    return {**first, **one_to_two, **consecutive, **tail}
