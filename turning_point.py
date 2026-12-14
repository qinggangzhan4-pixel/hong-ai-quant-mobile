from __future__ import annotations

import pandas as pd


MAINBOARD_PREFIXES = ("000", "001", "002", "003", "600", "601", "603", "605")


def _as_bool(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "是", "通过"}:
            return True
        if normalized in {"false", "0", "no", "n", "否", "未通过"}:
            return False
        return None
    return bool(value)


def _mainboard(symbol: str) -> bool:
    code = str(symbol or "").zfill(6)
    return code.startswith(MAINBOARD_PREFIXES)


def turning_point_watch(row, config: dict | None = None) -> dict:
    """拐点战法（转折K）研究筛选；只给状态，不生成模拟订单。

    原图的五个确认字段必须由可核验的数据适配器提供。
    对“重心过前三”“放量过前三”“多空线”不自行猜测计算口径。
    """
    cfg = (config or {}).get("turning_point", {})
    if not cfg.get("enabled", True):
        return {
            "turning_point_status": "disabled",
            "turning_point_reasons": "拐点战法未启用",
            "turning_point_missing": "",
        }

    symbol = str(row.get("symbol", "")).zfill(6)
    is_st = _as_bool(row.get("is_st"))
    is_st_verified = _as_bool(row.get("is_st_verified"))

    if not _mainboard(symbol):
        return {
            "turning_point_status": "excluded",
            "turning_point_reasons": "仅沪深主板；排除创业板、科创板、北交所",
            "turning_point_missing": "",
        }
    if is_st is True:
        return {
            "turning_point_status": "excluded",
            "turning_point_reasons": "ST/*ST或退市风险股票排除",
            "turning_point_missing": "",
        }
    if is_st is None or is_st_verified is not True:
        return {
            "turning_point_status": "data_missing",
            "turning_point_reasons": "ST状态未核实",
            "turning_point_missing": "is_st/is_st_verified",
        }

    checks = [
        ("main_force_sweep_confirmed", "主力扫货板信号已确认"),
        ("pullback_support_held", "洗盘回踩关键支撑守住"),
        ("center_breaks_prev3", "重心过前三（原图计算口径待确认）"),
        ("volume_breaks_prev3", "放量过前三（原图比较口径待确认）"),
        ("above_bull_bear_line", "站上多空线（指标定义待确认）"),
    ]
    missing, failed, passed = [], [], []
    for field, label in checks:
        value = _as_bool(row.get(field))
        if value is None:
            missing.append(label)
        elif value:
            passed.append(label)
        else:
            failed.append(label)

    if missing:
        status = "data_missing"
    elif failed:
        status = "not_pass"
    else:
        status = "candidate"

    reasons = passed + [f"未满足：{item}" for item in failed]
    return {
        "turning_point_status": status,
        "turning_point_reasons": "；".join(reasons),
        "turning_point_missing": "；".join(missing),
    }
