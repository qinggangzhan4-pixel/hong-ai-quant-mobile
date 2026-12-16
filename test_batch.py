import paper_scan as s
import pandas as pd
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
days=pd.date_range('2026-01-01',periods=100).strftime('%Y-%m-%d').tolist()
def fake(date):
    f=pd.DataFrame({k:['1']*2000 for k in s.FIELDS.split(',')})
    f['code']=['sh.'+str(600000+i) for i in range(2000)]
    f['date']=date
    f['adjustflag']='3'
    return f
bs=SimpleNamespace(query_trade_dates=lambda **k:pd.DataFrame(dict(calendar_date=days,is_trading_day='1')),query_daily_history_k_AStock=fake)
with TemporaryDirectory() as root,patch.object(s,'ROOT',Path(root)):
    for expected in [100,1,2]:
        r={}
        x=s.daily_batch(bs,lambda f:f(),days[0],days[-1],r)
        assert len(x)==2000 and list(x['sh.600000'].date)==days
        print(r)
        assert r['fetched_sessions']==expected
        if expected==1:
            (Path(root)/'.paper-bars-v1'/(days[2]+'.csv.gz')).write_bytes(b'corrupt')
