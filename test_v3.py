import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path
import tempfile
import json
import pandas as pd
import numpy as np
from luk_lab import (Config,Position,risk_decision,stop_diagnostic,update_trailing,
                     backtest,confirmation,allowed_regime,regime_reports,features)
from intraday_data import IntradayStore, session_times, BAR_COLS, fetch_candidate_bars

class V3Tests(unittest.TestCase):
    def setUp(self):
        self.c=replace(Config(),slippage_bps=0,fee_bps=0,size_up_monthly=False)
        self.dates=pd.bdate_range("2025-01-02",periods=3)
        self.day=self.dates[1]
        self.signal=dict(symbol="T",side=1,setup="long_pullback",signal_close=100,
                         structural_stop=98,adr=.10,support_level=100,market_regime="bull")
        self.sessions=session_times([{"date":str(self.day.date()),"open":"09:30","close":"10:00"}])
        self.times=pd.date_range(*self.sessions[self.day],freq="5min",inclusive="left")
    def test_risk_budget_bindings(self):
        qty,d=risk_decision(self.c,20000,20000,100,98,1,5000,300,15000,0)
        self.assertEqual(qty,0)
        self.assertEqual(d["limiting_constraints"],"aggregate_risk")
        self.assertEqual(d["shares_cap_per_trade_risk"],30)
        qty,d=risk_decision(self.c,20000,20000,100,98,1,5000,0,20,0)
        self.assertEqual(qty,0)
        self.assertEqual(d["limiting_constraints"],"free_cash")
        self.assertEqual(d["existing_mark_to_stop_risk"],0)
        self.assertEqual(stop_diagnostic(101,102,.09,1,self.c)["detail"],"open_through_structural_stop")
    def test_trailing_monotonic_and_original_r(self):
        c=replace(self.c,trailing_mode="r_multiple",trail_activate_r=2,trail_distance_r=2)
        p=Position("T",1,30,100,98,self.day,"long",60,0,100,initial_stop=98)
        update_trailing(p,103,c); self.assertEqual(p.stop,98)
        update_trailing(p,104,c); self.assertEqual(p.stop,100)
        update_trailing(p,109,c); self.assertEqual(p.stop,105)
        update_trailing(p,106,c); self.assertEqual(p.stop,105)
        self.assertEqual(p.risk,60); self.assertEqual(p.initial_stop,98)
        s=Position("T",-1,30,100,102,self.day,"short",60,0,100,initial_stop=102)
        update_trailing(s,96,c); self.assertEqual(s.stop,100)
        update_trailing(s,90,c); self.assertEqual(s.stop,94)
        update_trailing(s,92,c); self.assertEqual(s.stop,94)
    def daily(self):
        rows=[(100,103,98,100),(95,103,94,102),(104,106,103,105)]
        return pd.DataFrame([dict(date=d,symbol="T",open=o,high=h,low=l,close=cl,ema9=85,ema21=85)
                            for d,(o,h,l,cl) in zip(self.dates,rows)])
    def five(self,after_entry_stop=False):
        rows=[(95,96,94,95),(99,100.5,99,100),(100,102,99.9,101.1),
              (101.2,102,97 if after_entry_stop else 100,101.8),
              (101.8,103,101.5,102.2),(102.2,103,101.5,102)]
        return pd.DataFrame([(ts,"T",o,h,l,cl,1000,cl) for ts,(o,h,l,cl) in zip(self.times,rows)],columns=BAR_COLS)
    def test_confirmation_next_bar_and_future_invariance(self):
        g=self.five()
        opening=self.sessions[self.day][0]
        conf=confirmation(self.signal,g,self.c,opening)
        self.assertEqual(conf["confirmation_timestamp"],self.times[2])
        self.assertEqual(conf["timestamp"],self.times[3])
        self.assertAlmostEqual(conf["structural_stop"],99*(1-self.c.stop_buffer))
        altered=g.copy(); altered.loc[4,"low"]=1
        self.assertEqual(confirmation(self.signal,altered,self.c,opening),conf)
        self.assertIsNone(confirmation(self.signal,g.iloc[:3],self.c,opening))
        self.assertIsNone(confirmation(self.signal,g,replace(self.c,intraday_entry_minutes=15),opening))
    def test_short_confirmation(self):
        g=self.five().copy()
        # Mirror OHLC prices around 100, preserving valid ranges.
        g["open"],g["close"]=200-g.open,200-g.close
        h,l=g.high.copy(),g.low.copy()
        g["high"],g["low"]=200-l,200-h
        conf=confirmation(dict(self.signal,side=-1),g,self.c,self.times[0])
        self.assertEqual(conf["timestamp"],self.times[3])
        self.assertGreater(conf["structural_stop"],101)
    def test_no_pre_entry_daily_low_stop(self):
        store=IntradayStore(self.five(),self.sessions)
        diag=[]
        with patch("luk_lab.signals",side_effect=[[self.signal],[]]):
            curve,t,sk=backtest(self.daily(),self.c,intraday=store,diagnostics=diag)
        self.assertEqual(len(t),1)
        self.assertEqual(t.iloc[0].entry_timestamp,str(self.times[3]))
        self.assertEqual(t.iloc[0].reason,"end_of_test")
        self.assertEqual(t.iloc[0].entry,101.2)
        self.assertGreater(t.iloc[0].pnl,0)
        self.assertEqual(len(diag),1)
        self.assertTrue(sk.empty)
        self.assertAlmostEqual(curve.equity.iloc[-1]-self.c.initial_equity,t.pnl.sum())
    def test_stop_after_entry_same_bar(self):
        store=IntradayStore(self.five(after_entry_stop=True),self.sessions)
        with patch("luk_lab.signals",side_effect=[[self.signal],[]]):
            _,t,_=backtest(self.daily(),self.c,intraday=store)
        self.assertEqual(t.iloc[0].reason,"intraday_stop")
        self.assertEqual(t.iloc[0].entry_timestamp,t.iloc[0].exit_timestamp)
        self.assertAlmostEqual(t.iloc[0].r_multiple,-1)
    def test_incomplete_intraday_rejected_not_imputed(self):
        store=IntradayStore(self.five().iloc[:-1],self.sessions)
        self.assertEqual(store.status(self.day,"T"),"incomplete")
        with patch("luk_lab.signals",side_effect=[[self.signal],[]]):
            curve,t,sk=backtest(self.daily(),self.c,intraday=store)
        self.assertEqual(len(t),0); self.assertEqual(sk.iloc[0].reason,"missing_intraday_data")
        self.assertEqual(sk.iloc[0].detail,"incomplete")
    def test_targeted_fetch_pages_and_calendar(self):
        class Fake:
            def __init__(self,outer): self.outer=outer; self.calls=[]
            def data(self,path,params):
                self.calls.append(dict(params))
                rows=self.outer.five()
                part=rows.iloc[:3] if 'page_token' not in params else rows.iloc[3:]
                bars=[dict(t=str(r.timestamp),o=r.open,h=r.high,l=r.low,c=r.close,v=r.volume,vw=r.bar_vwap)
                      for r in part.itertuples(index=False)]
                return dict(bars={"T":bars},next_page_token="page2" if "page_token" not in params else None)
        api=Fake(self)
        raw=fetch_candidate_bars(api,{self.day:["T"]},self.sessions,"2025-01-03")
        self.assertEqual(len(api.calls),2)
        self.assertEqual(api.calls[0]["timeframe"],"5Min")
        self.assertEqual(api.calls[0]["feed"],"sip")
        self.assertEqual(api.calls[1]["page_token"],"page2")
        self.assertEqual(IntradayStore(raw,self.sessions).status(self.day,"T"),"complete")
    def test_trailing_next_session_not_retroactive(self):
        daily=self.daily()
        daily.loc[1,["open","high","low","close"]]=[100,107,99,106]
        daily.loc[2,["open","high","low","close"]]=[99,100,98,99]
        c=replace(self.c,trailing_mode="r_multiple",trail_activate_r=2,trail_distance_r=2)
        with patch("luk_lab.signals",side_effect=[[self.signal],[]]):
            e,t,_=backtest(daily,c)
        self.assertEqual(t.iloc[0].reason,"trailing_gap_stop")
        self.assertEqual(t.iloc[0].exit_date,self.dates[2])
        self.assertEqual(t.iloc[0].initial_stop,98)
        self.assertEqual(t.iloc[0].stop,102)
        self.assertEqual(t.iloc[0].risk,60)
        self.assertEqual(t.iloc[0].r_multiple,-.5)
    def test_regime_rules_and_report_previous_day(self):
        c=replace(self.c,regime_mode="directional")
        self.assertTrue(allowed_regime("bull",1,c)); self.assertTrue(allowed_regime("bear",-1,c))
        self.assertFalse(allowed_regime("bear",1,c)); self.assertFalse(allowed_regime("unknown",1,c))
        b=self.daily(); spy=b.copy(); spy.symbol="SPY"
        spy["market_regime"]=["bull","bear","neutral"]
        b=pd.concat([b,spy])
        with patch("luk_lab.signals",return_value=[]):
            e,t,_=backtest(b,c)
        self.assertEqual(e.market_regime.tolist(),["unknown","bull","bear"])
        by_day,by_trade=regime_reports(e,t,c)
        self.assertEqual(by_day.sessions.sum(),3)
        self.assertTrue(by_trade.empty)

if __name__=="__main__": unittest.main()
