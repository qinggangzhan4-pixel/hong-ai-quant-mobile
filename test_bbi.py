import pandas as pd

from ai_quant.features import add_features


def test_bbi_uses_average_of_ma3_ma6_ma12_ma24():
    dates = pd.bdate_range("2026-01-01", periods=30)
    market = pd.DataFrame({
        "date": dates,
        "symbol": ["600000"] * 30,
        "open": range(1, 31),
        "high": [x + 0.5 for x in range(1, 31)],
        "low": [x - 0.5 for x in range(1, 31)],
        "close": range(1, 31),
        "volume": [1000] * 30,
    })

    result = add_features(market)
    last = result.iloc[-1]

    expected = (29.0 + 27.5 + 24.5 + 18.5) / 4
    assert last["bbi"] == expected
    assert last["close"] > last["bbi"]
