import pandas as pd

from ai_quant.auction_breakout import auction_breakout_watch


def _base_row():
    return {
        "symbol": "600000",
        "is_st": False,
        "is_st_verified": True,
        "auction_turnover_rate_pct": 0.2,
        "auction_open_pct": 4.0,
        "prev2_amplitude_max_pct": 15.0,
        "volume_not_shrinking": True,
        "limit_up_count_3m": 2,
        "auction_0925_locked_limit_up": False,
        "prev_is_limit_up": False,
        "prev_turnover_rate_pct": 9.0,
        "auction_volume_ratio": 11.0,
        "open_locked_limit_up": False,
        "live_volume_ratio": 5.0,
        "ret_1": 0.05,
        "close": 5.0,
        "turnover_rate": 5.0,
        "closing_auction_amount": 6_000_000,
        "speed": 0.1,
    }


def test_first_board_and_tail_rules_can_pass_when_all_fields_exist():
    result = auction_breakout_watch(_base_row(), {"auction_breakout": {}})
    assert result["auction_first_board_status"] == "candidate"
    assert result["auction_tail_first_status"] == "candidate"
    assert result["auction_consecutive_status"] == "definition_pending"


def test_missing_auction_fields_never_become_a_candidate():
    row = _base_row()
    for key in [
        "auction_turnover_rate_pct",
        "auction_open_pct",
        "auction_0925_locked_limit_up",
        "volume_not_shrinking",
        "auction_volume_ratio",
        "open_locked_limit_up",
        "closing_auction_amount",
    ]:
        row.pop(key)
    result = auction_breakout_watch(row, {"auction_breakout": {}})
    assert result["auction_first_board_status"] == "data_missing"
    assert result["auction_one_to_two_status"] == "data_missing"
    assert result["auction_tail_first_status"] == "data_missing"


def test_non_mainboard_and_st_are_excluded():
    row = _base_row()
    row["symbol"] = "300001"
    assert auction_breakout_watch(row)["auction_first_board_status"] == "excluded"
    row["symbol"] = "600000"
    row["is_st"] = True
    assert auction_breakout_watch(row)["auction_first_board_status"] == "excluded"


def test_one_to_two_requires_previous_day_limit_up():
    row = _base_row()
    row["prev_is_limit_up"] = True
    result = auction_breakout_watch(row, {"auction_breakout": {}})
    assert result["auction_one_to_two_status"] == "candidate"
