import unittest
from dataclasses import replace
import pandas as pd
import numpy as np
from unittest.mock import patch
from luk_lab import Config, stop_for, shares_for, features, backtest, fill, metrics

class TestEngine(unittest.TestCase):
    def setUp(self):
        self.c=replace(Config(),slippage_bps=0,fee_bps=0,size_up_monthly=False)
        self.days=pd.date_range('2025-01-02',periods=3,freq='B')
        self.signal=dict(symbol='T',side=1,setup='long_pullback',signal_close=100,structural_stop=98,adr=.08)
    def test_stop_distance(self):
        self.assertAlmostEqual(stop_for(100,99,.08,1,self.c),98.5)
        self.assertIsNone(stop_for(100,96,.06,1,self.c))
        self.assertIsNone(stop_for(100,101,.08,1,self.c))
        self.assertAlmostEqual(stop_for(100,102,.08,-1,self.c),102)
    def test_size(self):
        self.assertEqual(shares_for(20000,100,98,60,20000,self.c),30)
        c=replace(self.c,slippage_bps=10,fee_bps=5)
        n=shares_for(20000,100,98,60,20000,c)
        self.assertLessEqual(n*(100-fill(98,-1,c)+(100+fill(98,-1,c))*.0005),60)
        self.assertEqual(shares_for(20000,100,98,60,500,self.c),5)
    def bars(self, gap=False, same_day=False):
        prices=[(100,102,98,100),(100,104,97 if same_day else 99,103),
                (90,95,89,92) if gap else (104,106,103,105)]
        return pd.DataFrame([dict(date=d,symbol='T',open=o,high=h,low=l,close=cl,ema21=90,ema9=90)
            for d,(o,h,l,cl) in zip(self.days,prices)])
    def test_next_open_and_gap(self):
        with patch('luk_lab.signals',side_effect=[[self.signal],[]]):
            curve,t,_=backtest(self.bars(gap=True),self.c)
        self.assertEqual(t.iloc[0].entry_date,self.days[1])
        self.assertEqual(t.iloc[0].exit_date,self.days[2])
        self.assertEqual(t.iloc[0].reason,'gap_stop')
        self.assertEqual(t.iloc[0].pnl,-300)
        self.assertEqual(curve.equity.iloc[-1],19700)
        self.assertEqual(t.iloc[0].r_multiple,-5)
    def test_same_day_stop(self):
        with patch('luk_lab.signals',side_effect=[[self.signal],[]]):
            curve,t,_=backtest(self.bars(same_day=True),self.c)
        self.assertEqual(t.iloc[0].reason,'intraday_stop')
        self.assertEqual(t.iloc[0].exit_date,self.days[1])
        self.assertAlmostEqual(t.iloc[0].pnl,-60)
        self.assertAlmostEqual(curve.equity.iloc[-1],19940)
    def test_final_liquidation(self):
        with patch('luk_lab.signals',side_effect=[[self.signal],[]]):
            curve,t,_=backtest(self.bars(),self.c)
        self.assertEqual(t.iloc[0].reason,'end_of_test')
        self.assertAlmostEqual(t.iloc[0].pnl,150)
        self.assertAlmostEqual(curve.equity.iloc[-1],20150)
    def test_short_accounting_and_borrow(self):
        c=replace(self.c,allow_shorts=True,borrow_annual=.365)
        sig=dict(self.signal,side=-1,structural_stop=102,setup='short_pullback')
        bars=self.bars()
        bars.loc[1,['high','low','close']]=[101,95,96]
        bars.loc[2,['open','high','low','close']]=[96,97,94,95]
        bars.ema21=200
        with patch('luk_lab.signals',side_effect=[[sig],[]]):
            curve,t,_=backtest(bars,c)
        borrow=30*96*.365/365*(self.days[2]-self.days[1]).days
        self.assertAlmostEqual(t.iloc[0].borrow,borrow)
        self.assertAlmostEqual(t.iloc[0].pnl,150-borrow)
        self.assertAlmostEqual(curve.equity.iloc[-1],20150-borrow)
    def test_missing_held_bar_rejected(self):
        bars=self.bars()
        bars.loc[2,'symbol']='OTHER'
        with patch('luk_lab.signals',side_effect=[[self.signal],[]]):
            with self.assertRaisesRegex(ValueError,'Missing held-symbol'):
                backtest(bars,self.c)
    def test_features_no_future_data(self):
        d=pd.bdate_range('2024-01-01',periods=150)
        rows=[]
        for i in range(5):
            for j,date in enumerate(d):
                p=30+j*(.1+i*.03)
                rows.append((date,str(i),p,p*1.02,p*.98,p,2000000))
        x=pd.DataFrame(rows,columns=['date','symbol','open','high','low','close','volume'])
        # Simulate the empty-datetime mapping error reported on newer pandas
        # even when the tests run on a version that permits the empty map.
        original_map=pd.Series.map
        def reject_empty_dates(series,mapper,*args,**kwargs):
            if isinstance(mapper,pd.Series) and mapper.empty and pd.api.types.is_datetime64_any_dtype(mapper):
                raise TypeError("Cannot cast DatetimeArray to dtype float64")
            return original_map(series,mapper,*args,**kwargs)
        with patch.object(pd.Series,"map",reject_empty_dates):
            a=features(x,self.c)
        # No benchmark is intentionally supplied. Baseline features must work
        # across pandas versions, without silently inventing benchmark returns.
        self.assertTrue(a[["rs20","rs63","rs126","rs_rank"]].isna().all().all())
        self.assertTrue(a[["market_bull","market_bear"]].isna().all().all())
        self.assertTrue(a.market_regime.eq("unknown").all())
        b=features(x[x.date<=d[100]],self.c)
        pd.testing.assert_frame_equal(a[a.date<=d[100]].reset_index(drop=True),b.reset_index(drop=True))
    def test_empty_trades(self):
        with patch('luk_lab.signals',return_value=[]):
            curve,t,_=backtest(self.bars(),self.c)
        self.assertEqual(metrics(curve,t,self.c)['trades'],0)
        self.assertEqual(curve.equity.iloc[-1],self.c.initial_equity)

if __name__=='__main__': unittest.main()
