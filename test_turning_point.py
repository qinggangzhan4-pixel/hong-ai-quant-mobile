import pandas as pd

from ai_quant.turning_point import turning_point_watch


def _base_row():
    return {
        "symbol": "600000",
        "is_st": False,
        "is_st_verified": True,
        "main_force_sweep_confirmed": True,
        "pullback_support_held": True,
        "center_breaks_prev3": True,
        "volume_breaks_prev3": True,
        "close": 10.5,
        "bbi": 10.0,
    }


def test_turning_point_candidate_when_all_source_flags_are_verified():
    result = turning_point_watch(_base_row(), {"turning_point": {"enabled": True}})
    assert result["turning_point_status"] == "candidate"


def test_turning_point_missing_fields_do_not_become_candidate():
    row = _base_row()
    row.pop("center_breaks_prev3")
    row.pop("bbi")
    result = turning_point_watch(row, {"turning_point": {"enabled": True}})
    assert result["turning_point_status"] == "data_missing"
    assert "重心过前三" in result["turning_point_missing"]
    assert "BBI" in result["turning_point_missing"]


def test_turning_point_failed_condition_is_not_pass():
    row = _base_row()
    row["pullback_support_held"] = False
    result = turning_point_watch(row, {"turning_point": {"enabled": True}})
    assert result["turning_point_status"] == "not_pass"


def test_turning_point_requires_close_above_bbi():
    row = _base_row()
    row["close"] = 9.9
    row["bbi"] = 10.0
    result = turning_point_watch(row, {"turning_point": {"enabled": True}})
    assert result["turning_point_status"] == "not_pass"
    assert "未站上BBI" in result["turning_point_reasons"]


def test_turning_point_passes_when_close_is_above_bbi():
    row = _base_row()
    row["close"] = 10.01
    row["bbi"] = 10.0
    result = turning_point_watch(row, {"turning_point": {"enabled": True}})
    assert result["turning_point_status"] == "candidate"


def test_turning_point_excludes_non_mainboard_and_st():
    row = _base_row()
    row["symbol"] = "300001"
    assert turning_point_watch(row)["turning_point_status"] == "excluded"
    row["symbol"] = "600000"
    row["is_st"] = True
    assert turning_point_watch(row)["turning_point_status"] == "excluded"


def test_turning_point_disabled_by_config():
    result = turning_point_watch(_base_row(), {"turning_point": {"enabled": False}})
    assert result["turning_point_status"] == "disabled"
