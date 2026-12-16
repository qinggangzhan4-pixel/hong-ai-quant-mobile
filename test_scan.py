import sys,json,io,tempfile,contextlib
from pathlib import Path
from types import SimpleNamespace as Obj
import pandas as pd
import paper_scan as s
from unittest.mock import patch
day="2026-12-16"
codes=["sh."+str(600000+i) for i in range(2000)]
def run(case):
    attempts=[]
    def bars(code,*a,**kw):
        if code=="sh.000001":
            attempts.append(1)
            if case=="expired" or (case=="recover" and len(attempts)==1):
                raise s.SessionExpired("expired")
            if case=="timeout": raise s.ScanTimeout()
            return pd.DataFrame({"date":[] if case=="blocked" else [day],"code":[] if case=="blocked" else [code],"close":[] if case=="blocked" else ["NaN" if case=="index_nan" else "3200"]})
        n=79 if case=="short" else 81
        c=[10+i*.01 for i in range(n)]
        d=pd.DataFrame(dict(date=pd.bdate_range(end=day,periods=n).strftime("%Y-%m-%d"),code="sh.600500" if case=="wrong_code" else code,open=c,close=c,high=1 if case=="bad_high" else c,low=c,volume=100,amount=1000,turn=1,pctChg=.1,peTTM=10,pbMRQ=1,tradestatus="1",isST="0",preclose=[9.99]+c[:-1]))
        if case=="unsorted": d.iloc[[0,1]]=d.iloc[[1,0]].values
        return d
    bs=Obj(login=lambda:Obj(error_code="0"),logout=lambda:None,query_history_k_data_plus=bars,
      query_trade_dates=lambda **k:pd.DataFrame(dict(calendar_date=[day],is_trading_day=["1"])),
      query_all_stock=lambda **k:pd.DataFrame(dict(code=codes,code_name="sample",tradeStatus=["1"]+["0"]*1999)),
      query_stock_industry=lambda **k:pd.DataFrame(dict(code=codes,industry="test")))
    with tempfile.TemporaryDirectory() as tmp,patch.object(s,"ROOT",Path(tmp)),patch.object(s,"rows",lambda x:x),patch.dict(sys.modules,baostock=bs),contextlib.redirect_stdout(io.StringIO()):
        (s.ROOT/"paper_scan_request.json").write_text(json.dumps(dict(session=day,request_id=case,mode="technical_scan_only")))
        try: s.main(); rc=0
        except SystemExit as e: rc=e.code
        r=json.loads((s.ROOT/"paper_scan_result.json").read_text(encoding="utf8"))
    print(case,rc,r['status'],r.get("coverage_pct"),r["full_trade_ready"],r.get("error",""))
    if case in ("expired","recover") and len(attempts)!=2: return False
    expected="technical_scan_complete" if case in ("ok","recover") else "blocked" if case in ("blocked","index_nan","expired","timeout") else "partial_scan"
    return r["status"]==expected and bool(rc)==(expected!="technical_scan_complete") and r["full_trade_ready"] is False
if __name__=="__main__":
    results=[run(x) for x in ("ok","short","blocked","index_nan","wrong_code","bad_high","unsorted","recover","expired","timeout")]
    for count in (0, 1999, 2000):
        rs=Obj(error_code="0",data=[None]*count,cur_row_num=count,fields=["code"],next=lambda:False)
        try:
            s.rows(rs)
            results.append(count!=2000)
        except s.SessionExpired:
            results.append(count==2000)
        print("page boundary",count,results[-1])
    print(sum(results),"/",len(results))
    sys.exit(int(not all(results)))
