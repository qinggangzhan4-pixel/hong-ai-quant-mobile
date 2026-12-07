import unittest
import pandas as pd
from ma10_pullback import scan_ma10, exit_ma10

def fixture():
    c=[10+i*.01 for i in range(30)]+[11.319,10.85,10.60]
    return pd.DataFrame({"symbol":"000055","name":"示例股票","date":pd.date_range("2026-01-01",periods=len(c),freq="B"),"close":c,"open":c,"volume":[80]*30+[100,75,60],"amount":30_000_000,"risk_flag":False})

class TestMA10(unittest.TestCase):
    def test_match(self):
        out,m=scan_ma10(fixture(),market_state="up")
        self.assertEqual(m["hits"],1)
        self.assertEqual(m["actionable"],1)
        self.assertAlmostEqual(out.iloc[0].volume_ratio_max5,.6)
    def test_intraday(self):
        out,m=scan_ma10(fixture(),market_state="up",complete_bar=False)
        self.assertEqual(m["hits"],1)
        self.assertEqual(m["actionable"],0)
        self.assertFalse(out.iloc[0].volume_confirmed)
    def test_weak(self):
        _,m=scan_ma10(fixture(),market_state="weak")
        self.assertEqual(m["actionable"],0)
    def test_excluded(self):
        for code in ["300001","688001","920001"]:
            _,m=scan_ma10(fixture().assign(symbol=code),market_state="up")
            self.assertEqual(m["hits"],0)
        _,m=scan_ma10(fixture().assign(name="*ST示例"),market_state="up")
        self.assertEqual(m["hits"],0)
    def test_missing_risk(self):
        _,m=scan_ma10(fixture().drop(columns="risk_flag"),market_state="up")
        self.assertEqual(m["actionable"],0)
    def test_stop(self):
        g=fixture()
        g.loc[g.index[-1],"close"]=9
        self.assertTrue(exit_ma10(g).startswith("MA10收盘破线"))
        self.assertEqual(exit_ma10(g,complete_bar=False),"盘中预警，待收盘")

if __name__=="__main__":
    unittest.main()
