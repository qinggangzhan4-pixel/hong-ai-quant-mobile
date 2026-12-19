"""Offline tests for 打地桩. No market or trade account access."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pile_driver as rule
import pile_market
import pile_view
import paper_scan

D='2026-12-18'

def example(**kw):
    args=dict(code='600001',name='样本',day=D,opening=9.8,high=11,low=9,close=10.6,
              preclose=10,prev_high=10.4,prev_low=9.6,volume=24100,prev_volume=20000,
              older_volumes=[10000,15000])
    return rule.daily(**dict(args,**kw))

def minutes(dip=30,rise=35):
    out=[]
    for i,t in enumerate(rule.SESSION_TIMES):
        close=9.8 if i<rise else 10.6
        h=11 if i==rise else close
        l=9 if i==dip else close
        out.append(['600001.SH','样本',D+' '+t,close,h,l,close,100])
    return out

class PileTests(unittest.TestCase):
    def test_strict_boundaries(self):
        for data in (dict(opening=10),dict(low=9.6),dict(high=10.4,close=10.4),
                     dict(prev_volume=24100),dict(close=10.59)):
            self.assertIsNone(example(**data),data)
        self.assertTrue(example()['preferred'])
        self.assertEqual(example()['close_position_pct'],80)

    def test_bonus_not_required(self):
        self.assertFalse(example(close=10.5,high=10.8)['preferred'])
        self.assertFalse(example(prev_high=10.6)['preferred'])
        self.assertFalse(example(older_volumes=[24100,1])['preferred'])
        self.assertIsNone(example(older_volumes=[None,1])['bonuses']['volume_beats_each_of_prev3'])

    def test_clock_and_sequence(self):
        self.assertEqual(rule.intraday(example(),minutes())['intraday'],'confirmed')
        self.assertEqual(rule.intraday(example(),minutes(31))['intraday'],'not_confirmed')
        self.assertEqual(rule.intraday(example(),minutes(20,15))['intraday'],'not_confirmed')
        self.assertEqual(rule.intraday(example(),minutes(22,22))['intraday'],'unverified')
        self.assertEqual(rule.intraday(example(opening=9),[])['intraday'],'not_confirmed')

    def test_gap_is_not_fast_rally(self):
        result=rule.intraday(example(),minutes(10,121))
        self.assertEqual(result['intraday'],'not_confirmed')
        self.assertLess(result['rally_pct_of_range'],50)

    def test_rally_equality_and_window(self):
        bars=minutes(25,55)
        bars[55][3]=bars[55][5]=bars[55][6]=10.0
        self.assertEqual(rule.intraday(example(),bars)['rally_pct_of_range'],50)
        self.assertEqual(rule.intraday(example(),bars)['intraday'],'confirmed')

    def test_source_consistency(self):
        self.assertEqual(rule.intraday(example(),minutes()[1:])['intraday'],'unverified')
        for pos,x in [(0,'600002.SH'),(2,'2026-12-17 09:30'),(7,99999),(4,12)]:
            rows=minutes()
            rows[0][pos]=x
            self.assertEqual(rule.intraday(example(),rows)['intraday'],'unverified')
        self.assertEqual(rule.intraday(example(),minutes(),source='新浪财经')['intraday'],'unverified')

    def test_research_only(self):
        self.assertFalse(rule.RULES['order_generation'])
        self.assertEqual(rule.classify(example()),'待核验')
        for args in [dict(name='*ST示例'),dict(code='920123'),dict(code='300123'),dict(code='688123')]:
            hit=example(**args)
            hit.update(rule.intraday(hit,minutes()))
            self.assertEqual(rule.classify(hit),'原仓排除')
        self.assertTrue(pile_market.A_CODE.fullmatch('302132.SZ'))

    def test_independent_minute_check(self):
        hit=example()
        hit['ticker']='600001.SH'
        bars=minutes()
        refs=[f"{t.replace(':','')} {bar[6]} {i+1} 0" for i,(t,bar) in enumerate(zip(rule.SESSION_TIMES,bars))]
        refs.append("1530 99.99 99999 0")
        rows=[b for b in bars if b[2][-5:] not in ('09:30','14:58','14:59')]
        rows[0][7]+=280
        rows[34][6]=10.5
        rows[34][5]=10.5
        self.assertEqual(rule.intraday(hit,rows,source='新浪财经')['intraday'],'unverified')
        check=pile_market.reconcile_sina(hit,rows,refs)
        self.assertEqual(check['intraday'],'confirmed')
        self.assertEqual(check['reference_volume_delta'],0)
        self.assertEqual(check['minute_close_changes'],1)
        self.assertEqual(check['minute_volume_delta'],-20)
        for corrupt in [refs[1:],refs+[refs[0]],refs[:240]+['1500 10.6 242 0'],
                        refs[:2]+['0932 11.6 3 0']+refs[3:]]:
            with self.assertRaises(ValueError):
                pile_market.reconcile_sina(hit,rows,corrupt)
        rows[0][7]-=29
        self.assertEqual(pile_market.reconcile_sina(hit,rows,refs)['intraday'],'unverified')

    def test_incomplete_reference_stays_pending(self):
        hit=example()
        hit['ticker']='600001.SH'
        rows=[b for b in minutes() if b[2][-5:] not in ('09:30','14:58','14:59')]
        def fetch(item,source,timeout):
            if source=='东方财富':raise OSError('offline')
            return rows
        with patch('pile_market.time.sleep'):
            out=pile_market.add_minutes(dict(missing=[],candidates=[hit]),float('inf'),fetch,lambda *_:[])
        self.assertEqual(out['status'],'partial_minutes')
        self.assertEqual(out['counts']['待核验'],1)
        self.assertNotIn('rally_pct_of_range',hit)

    def test_bad_market_data(self):
        header='symbol,trade_date,open,high,low,close,pre_close,vol\n'
        row='002642.SZ,20261218,10,11,9,10.9,10.2,100\n'
        with self.assertRaisesRegex(ValueError,'duplicate'):
            pile_market.panel((header+row+row).encode(),D)
        with self.assertRaisesRegex(ValueError,'stale'):
            pile_market.panel((header+row).encode(),'2026-12-17')
        with self.assertRaisesRegex(ValueError,'incomplete'):
            pile_market.panel((header+row).encode(),D)

    def test_original_scanner_isolation(self):
        r=dict(status='technical_scan_complete',full_trade_ready=False,session=D,recent_sessions=[],
               pile_driver={'status':'daily_only','market':'主板','candidates':[]})
        with patch.object(pile_market,'online',side_effect=OSError('offline')):
            paper_scan.extend_pile_screen(r,(set(),(2,300)))
        self.assertEqual(r['pile_driver']['status'],'daily_only')
        self.assertFalse(r['full_trade_ready'])
        self.assertEqual(r['status'],'technical_scan_complete')

    def test_stale_view(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/'paper_scan_request.json').write_text(json.dumps(dict(session=D,request_id='new')))
            (base/'paper_scan_result.json').write_text(json.dumps(dict(session=D,request_id='old',
                session_verified=True,pile_driver=dict(session=D))))
            self.assertEqual(pile_view.reports(base),({},D))

if __name__=='__main__':
    unittest.main()
