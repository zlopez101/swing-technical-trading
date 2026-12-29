import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from luk_lab import (Config, Position, allowed_regime, backtest, features, portfolio_risks,
                     pullback_quality, risk_decision, signals, v4_variants, write_backtest_reports)
from research_stats import trade_contributions, block_bootstrap


class V4Tests(unittest.TestCase):
    def setUp(self):
        self.c=replace(Config(),slippage_bps=0,fee_bps=0,size_up_monthly=False)
        self.day=pd.Timestamp("2022-01-03")

    def test_risk_components_and_caps(self):
        p=Position("A",1,60,20,19,self.day,"long",60,0,25)
        self.assertEqual(portfolio_risks({"A":p},{}),(360,60,300))
        p.stop=21
        self.assertEqual(portfolio_risks({"A":p},{}),(240,0,240))
        s=Position("B",-1,50,20,21,self.day,"short",50,0,14)
        self.assertEqual(portfolio_risks({"B":s},{}),(350,50,300))
        def size(mode,mark=360,capital=60):
            return risk_decision(replace(self.c,portfolio_risk_mode=mode),20000,20000,100,98,1,
                1500,mark,18000,0,existing_entry_risk=capital,existing_giveback_risk=mark-capital)
        self.assertEqual(size("mark_to_stop")[0],0)
        self.assertEqual(size("entry_to_stop")[0],30)
        self.assertEqual(size("dual")[0],30)
        qty,d=size("dual",590)
        self.assertEqual(qty,5)
        self.assertEqual(d["limiting_constraints"],"equity_risk")
        self.assertEqual(d["existing_entry_to_stop_risk"],60)
        self.assertEqual(size("entry_to_stop",590,300)[0],0)

    def test_entry_risk_allows_second_trade(self):
        dates=pd.bdate_range(self.day,periods=4)
        rows=[]
        for day,a in zip(dates,[20,20,25,25]):
            for sym,o,cl in [("A",a,25 if day==dates[1] else a),("B",100,100)]:
                rows.append(dict(date=day,symbol=sym,open=o,close=cl,
                    high=max(o,cl)+.01,low=min(o,cl)-.01,ema21=10,ema9=10))
        data=pd.DataFrame(rows)
        a=dict(symbol="A",side=1,setup="long_pullback",signal_close=20,structural_stop=19,adr=.12)
        b=dict(symbol="B",side=1,setup="long_pullback",signal_close=100,structural_stop=98,adr=.1)
        for mode,n in [("mark_to_stop",1),("entry_to_stop",2),("dual",2)]:
            with patch("luk_lab.signals",side_effect=[[a],[b],[]]):
                e,t,sk=backtest(data,replace(self.c,portfolio_risk_mode=mode))
            self.assertEqual(len(t),n)
            self.assertAlmostEqual(t.pnl.sum(),e.equity.iloc[-1]-self.c.initial_equity)
            self.assertGreater(e.mark_to_stop_risk.max(),e.entry_to_stop_risk.max())

    def test_aligned_relative_features_and_missing_session(self):
        dates=pd.bdate_range(self.day,periods=155)
        rows=[]
        for symbol,rate in [("SPY",.001),("A",.003),("B",.002)]:
            for i,d in enumerate(dates):
                if symbol=="B" and i==145: continue
                close=50*(1+rate)**i
                width=.01 if i>=150 else .04
                rows.append(dict(date=d,symbol=symbol,open=close,close=close,
                    high=close*(1+width/2),low=close*(1-width/2),volume=1e6))
        raw=pd.DataFrame(rows)
        z=features(raw,self.c)
        a=z[(z.symbol=="A")&(z.date==dates[-1])].iloc[0]
        b=z[(z.symbol=="B")&(z.date==dates[-1])].iloc[0]
        self.assertAlmostEqual(a.rs126,(1.003/1.001)**126-1)
        self.assertAlmostEqual(a.contraction_ratio,.25)
        self.assertTrue(np.isnan(b.rs20))
        truncated=features(raw[raw.date<=dates[140]],self.c)
        pd.testing.assert_frame_equal(z[z.date<=dates[140]].reset_index(drop=True),truncated)

    def test_relative_and_contraction_filters(self):
        r=SimpleNamespace(rank=.9,adr=.10,rs20=.05,rs63=.03,rs126=-.02,rs_rank=.8,contraction_ratio=.7)
        c=replace(self.c,relative_strength_mode="aligned",contraction_mode="range_ratio",ranking_mode="composite")
        score,reject=pullback_quality(r,1,.02,c)
        self.assertIsNone(reject)
        self.assertAlmostEqual(score,.4*.9+.4*.8+.2*.6)
        self.assertEqual(pullback_quality(r,-1,.02,c)[1],"rs_not_aligned")
        r.rs126=np.nan
        self.assertEqual(pullback_quality(r,1,.02,c)[1],"rs_missing_history")
        self.assertIsNone(pullback_quality(r,1,.02,replace(c,relative_strength_mode="off"))[1])
        r.rs126=.01; r.contraction_ratio=.81
        self.assertEqual(pullback_quality(r,1,.02,c)[1],"contraction_above_threshold")

    def test_ranking_reorders_without_removing(self):
        common=dict(date=self.day,eligible=True,ema9=101,ema21=99,ema50=90,ema21_prev=98,
            adr=.10,close=102,open=101,low=100.5,high=103,avwap=np.nan,mom=.3,
            market_bull=True,market_bear=False,market_regime="bull",ret20_prev=.2,
            extension_prev=.05,prior_low=100,rs20=.1,rs63=.1,rs126=.1,contraction_ratio=.7)
        bar=pd.DataFrame([dict(common,symbol="A",rank=.99,rs_rank=.1),
                          dict(common,symbol="B",rank=.91,rs_rank=.99)])
        self.assertEqual([a["symbol"] for a in signals(bar,self.c)],["A","B"])
        self.assertEqual([a["symbol"] for a in signals(bar,replace(self.c,ranking_mode="composite"))],["B","A"])

    def test_regimes_and_matrix(self):
        c=replace(self.c,regime_mode="non_bearish")
        self.assertTrue(allowed_regime("neutral",1,c))
        self.assertTrue(allowed_regime("bull",1,c))
        for r in ("bear","unknown"): self.assertFalse(allowed_regime(r,1,c))
        self.assertFalse(allowed_regime("bull",-1,c))
        modes=dict(v4_variants(self.c))
        self.assertEqual(len(modes),13)
        self.assertEqual(modes["daily_baseline"],self.c)
        self.assertEqual(modes["combined"].relative_strength_mode,"aligned")
        self.assertTrue(all(m.risk_fraction==self.c.risk_fraction and m.exit_ema==self.c.exit_ema for m in modes.values()))

    def test_concentration_and_block_bootstrap(self):
        dates=pd.bdate_range(self.day,periods=80)
        t=pd.DataFrame(dict(symbol=["X","Y","Z"],pnl=[100,50,-100],r_multiple=[2,1,-2],
                            exit_date=[dates[1],dates[2],dates[3]]))
        out,summary=trade_contributions(t,20000)
        self.assertAlmostEqual(summary["top1_gross_profit_share"],2/3)
        self.assertAlmostEqual(summary["return_without_largest_winner"],-.0025)
        self.assertAlmostEqual(out.loc[0,"profit_factor_without_trade"],.5)
        e=pd.DataFrame(dict(date=dates,equity=20000*1.001**np.arange(1,len(dates)+1)))
        b=block_bootstrap(e,t,20000,reps=200)
        self.assertEqual(b,block_bootstrap(e,t,20000,reps=200))
        self.assertAlmostEqual(b["bootstrap_return_low"],1.001**80-1)
        self.assertAlmostEqual(b["bootstrap_return_high"],1.001**80-1)
        self.assertIsNone(block_bootstrap(e.iloc[:10],t,20000)["bootstrap_return_low"])

    def test_empty_report(self):
        dates=pd.bdate_range(self.day,periods=3)
        bars=pd.DataFrame([dict(date=d,symbol="T",open=100,high=101,low=99,close=100,ema21=90)
                           for d in dates])
        with patch("luk_lab.signals",return_value=[]):
            e,t,sk=backtest(bars,self.c)
        with tempfile.TemporaryDirectory() as d:
            m=write_backtest_reports(Path(d),self.c,e,t,sk,[],[],None,"synthetic")
            self.assertEqual(m["trades"],0)
            self.assertIsNone(m["top1_gross_profit_share"])
            self.assertTrue((Path(d)/"trade_contribution.csv").exists())

if __name__=="__main__":
    unittest.main()
