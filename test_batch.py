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

    # A cold cache plus an expired bootstrap allowance must not lead to
    # thousands of individual calls or an incorrect "complete" result.
    for d in days[:3]:
        (Path(root)/'.paper-bars-v1'/(d+'.csv.gz')).unlink()
    partial={}
    with patch.object(s, 'history_seconds', return_value=0):
        try:
            s.daily_batch(bs,lambda f:f(),days[0],days[-1],partial)
            raise AssertionError('partial calendar accepted')
        except s.HistoryIncomplete:
            assert partial['cached_sessions']==96 and partial['remaining_sessions']==4
    recovered={}
    s.daily_batch(bs,lambda f:f(),days[0],days[-1],recovered)
    assert recovered['fetched_sessions']==4 and recovered['remaining_sessions']==0

    # An unreadable signal day must not fall back to a cached quote.
    bad=fake(days[-2])
    with patch.object(bs,'query_daily_history_k_AStock',return_value=bad):
        try:
            s.daily_batch(bs,lambda f:f(),days[0],days[-1],{})
            raise AssertionError('stale signal day accepted')
        except s.HistoryIncomplete:
            pass
    assert s.validate_day(fake(days[0]),days[0])
    wrong=fake(days[0])
    wrong.loc[1,'code']=wrong.loc[0,'code']
    assert not s.validate_day(wrong,days[0])
    assert not s.validate_day(fake(days[0]).drop(columns='close'),days[0])
    assert not list((Path(root)/'.paper-bars-v1').glob('*.part'))
    print('incomplete calendar, checkpoint resume, signal freshness and cache integrity passed')
