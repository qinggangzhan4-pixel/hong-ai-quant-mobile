import unittest
from paper_engine import process, read
from copy import deepcopy
S='600000'
URL='https://example.invalid/test'
def request(day):
    return dict(id=str(day),session=f'2026-12-{day}',previous=f'2026-12-{day-1}',next=f'2026-12-{day+1}',
        calendar=URL,quotes={S:dict(date=f'2026-12-{day}',source=URL,open=10,close=9.8,lower=9,upper=11,
        entry_safe=True,executable=True,ma10=10,ma5=10,volume_expanded=False)})
def apply(b,r,scan=None):
    return process(b,r,scan or {},dict(request_id='test',session='2026-12-16'),r['session']+'T19:00:00+08:00')
def account(b): return b['accounts']['offensive']
class Paper(unittest.TestCase):
    def setUp(self):
        self.b=read('paper_account')
        self.b.update(last_processed_session='2026-12-16',combined_equity_history=[])
        for a in self.b['accounts'].values():
            a.update(cash=50000,positions=[],trades=[],pending_orders=[],last_processed_session='2026-12-16',
                equity_history=[dict(date='2026-12-16',equity=50000)])
        t=dict(symbol=S,ma10_technical_pass=True,defensive_trend_precheck=True,industry='test',close=10,atr14=.2)
        self.scan=dict(request_id='test',session='2026-12-16',technical_complete_count=1,
            eligible_or_unresolved_count=1,session_verified=True,missing_count=0,status='technical_scan_complete',
            ma10_candidates=[t],defensive_precheck_candidates=[t],finished_at='2026-12-16T18:00:00+08:00')
        entry=dict(symbol=S,lo=9.9,hi=10.1,all_checks_passed=True,
            sources=dict.fromkeys(('announcements','financial','limits','corporate','strategy'),URL))
        self.r=dict(request(16),scan_id='test',market='normal',risk_source=URL,full_risk_coverage=True,
            entries=dict(offensive=entry,defensive=entry))
        self.plan=apply(self.b,self.r,self.scan)
    def test_full_cycle(self):
        a=account(self.plan)
        self.assertEqual(a['pending_orders'][0]['qty'],200)
        b=apply(self.plan,request(17))
        self.assertEqual(account(b)['cash'],47993)
        self.assertEqual(account(b)['pending_orders'][0]['for'],'2026-12-18')
        self.assertEqual(b['accounts']['defensive']['pending_orders'],[])
        self.assertEqual(apply(b,request(17)),b)
        c=apply(b,request(18))
        self.assertEqual(account(c)['cash'],49985)
        self.assertEqual(len(account(c)['trades']),2)
        self.assertEqual(account(c)['positions'],[])
        self.assertEqual(len(account(self.b)['trades']),0)
    def test_blocked_sale(self):
        b=apply(self.plan,request(17))
        r=request(18); r['next']='2026-12-21';r['quotes'][S]['executable']=False
        c=apply(b,r)
        self.assertEqual(account(c)['pending_orders'][0]['for'],'2026-12-21')
        self.assertEqual(len(account(c)['positions']),1)
    def test_missing(self):
        with self.assertRaises(KeyError): apply(self.plan,dict(request(17),quotes={}))
    def test_no_fill(self):
        for price in (9,9.8,11,None):
            r=request(17);r['quotes'][S]['open']=price
            self.assertFalse(account(apply(self.plan,r))['trades'])
    def test_guard(self):
        for field in [dict(missing_count=1),dict(status='partial_scan'),dict(request_id='old')]:
            with self.assertRaises(ValueError): apply(self.b,self.r,dict(self.scan,**field))
        with self.assertRaises(ValueError): apply(self.plan,self.r,self.scan)
        with self.assertRaises(ValueError): apply(self.plan,request(18))
        with self.assertRaises(ValueError): apply(self.b,dict(self.r,full_risk_coverage=False),self.scan)
    def test_lot(self):
        self.r['entries']['offensive']['hi']=40
        with self.assertRaises(ValueError):apply(self.b,self.r,self.scan)
    def test_trend(self):
        self.r['entries'].pop('defensive')
        e=self.r['entries']['offensive']
        e['strategy']='trend'
        t=dict(self.scan['ma10_candidates'][0],signal='BUY_CANDIDATE',rule_score=75)
        self.scan.update(trend_candidates=[t],scored_count=1)
        with self.assertRaises(ValueError): apply(self.b,self.r,self.scan)
        e['sources'].update(quality=URL,flow=URL)
        self.assertEqual(account(apply(self.b,self.r,self.scan))['pending_orders'][0]['strategy'],'trend')
        t['rule_score']=74
        with self.assertRaises(ValueError): apply(self.b,self.r,self.scan)
    def test_T1(self):
        b=apply(self.plan,request(17));account(b)['positions'][0]['bought']='2026-12-18'
        with self.assertRaises(ValueError): apply(b,request(18))
if __name__=='__main__': unittest.main()
