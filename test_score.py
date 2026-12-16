from paper_scan import score_frames,recent_ipo,pd
from types import SimpleNamespace
frames=[]
for s in ('600000','000001'):
    c=[10+i*.01 for i in range(100)]
    frames.append(pd.DataFrame(dict(date=pd.bdate_range(end='2026-12-16',periods=100),symbol=s,industry='test',name='sample',open=c,close=c,high=c,low=c,volume=1000,amount=10000,turnover_rate=1,pe_ttm=10,pb=1,is_st=False,is_limit_up=False)))
report={}
score_frames(frames,[dict(symbol=x.symbol.iloc[0]) for x in frames],report)
print(report['scored_count'])
assert report['scored_count']==2
for n in [79,80,81]:
    days=pd.date_range('2026-08-01',periods=n).strftime('%Y-%m-%d')
    bs=SimpleNamespace(query_stock_basic=lambda **k:pd.DataFrame({'code':['sh.600000'],'ipoDate':[days[0]]}),
        query_trade_dates=lambda **k:pd.DataFrame({'calendar_date':days,'is_trading_day':'1'}))
    assert recent_ipo(bs,lambda f:f(),'sh.600000',days[-1],days[0])==(n<80)
    assert not recent_ipo(bs,lambda f:f(),'sh.600000',days[-1],days[1])
print('IPO boundaries passed')
