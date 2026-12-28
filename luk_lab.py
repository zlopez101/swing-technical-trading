#!/usr/bin/env python3
"""Luk-inspired research scanner and daily OHLCV portfolio simulator. No broker calls."""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import math
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Config:
    initial_equity: float = 20000
    risk_fraction: float = .003
    position_cap: float = .35
    gross_cap: float = 1.0
    portfolio_risk_cap: float = .015
    max_positions: int = 5
    min_stop: float = .015
    max_stop: float = .05
    adr_fraction: float = .5
    adr_days: int = 20
    momentum_days: int = 63
    momentum_quantile: float = .8
    min_price: float = 5
    min_dollar_volume: float = 5_000_000
    ema_tolerance: float = .015
    stop_buffer: float = .002
    slippage_bps: float = 5
    fee_bps: float = 1
    borrow_annual: float = .05
    allow_shorts: bool = False
    climax_return: float = .50
    climax_extension: float = .15
    max_holding_days: int = 60
    exit_ema: int = 21
    gap_limit: float = .03
    benchmark: str = "SPY"
    use_avwap: bool = True
    use_market_filter: bool = False
    size_up_monthly: bool = True

    def validate(self):
        if not (self.initial_equity > 0 and 0 < self.risk_fraction <= self.portfolio_risk_cap <= 1 and
                0 < self.position_cap <= self.gross_cap <= 1 and 0 < self.min_stop <= self.max_stop < 1 and
                .5 <= self.momentum_quantile < 1 and 0 < self.adr_fraction <= 1 and
                self.max_positions > 0 and self.adr_days > 1 and self.momentum_days > 1 and
                self.exit_ema in (9,21) and self.max_holding_days > 0 and
                0 <= self.slippage_bps < 1000 and 0 <= self.fee_bps < 1000 and
                self.borrow_annual >= 0 and self.gap_limit >= 0 and self.min_price >= 0 and
                self.min_dollar_volume >= 0 and self.ema_tolerance >= 0 and self.stop_buffer >= 0):
            raise ValueError("Invalid risk, indicator, or execution configuration")
        return self

def load_csv(path: str | Path) -> pd.DataFrame:
    x = pd.read_csv(path)
    x.columns = x.columns.str.lower().str.strip()
    required = ['date','symbol','open','high','low','close','volume']
    if not set(required).issubset(x.columns):
        raise ValueError(f"Required columns: {required}")
    optional = ["bar_vwap"] if "bar_vwap" in x.columns else []
    x = x[required+optional].copy()
    if optional:
        x["bar_vwap"] = pd.to_numeric(x["bar_vwap"], errors="coerce")
        x.loc[~np.isfinite(x["bar_vwap"]) | (x["bar_vwap"]<=0),"bar_vwap"] = np.nan
    x['date'] = pd.to_datetime(x.date, errors='raise').dt.normalize()
    if x.symbol.isna().any(): raise ValueError("Missing symbols")
    x['symbol'] = x.symbol.astype(str).str.strip().str.upper()
    for c in required[2:]: x[c] = pd.to_numeric(x[c], errors='raise')
    if x.duplicated(['date','symbol']).any(): raise ValueError("Duplicate symbol/date rows")
    if not np.isfinite(x[required[2:]]).all().all(): raise ValueError("Non-finite OHLCV")
    if (x[['open','high','low','close']] <= 0).any().any() or (x.volume < 0).any():
        raise ValueError("Prices must be positive and volume nonnegative")
    if ((x.high < x[['open','close','low']].max(axis=1)) |
        (x.low > x[['open','close','high']].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC ranges")
    return x.sort_values(['symbol','date']).reset_index(drop=True)

def features(x: pd.DataFrame, c: Config) -> pd.DataFrame:
    parts = []
    for _, g in x.groupby('symbol', sort=False):
        g = g.copy()
        for n in (9,21,50):
            g[f'ema{n}'] = g.close.ewm(span=n, adjust=False, min_periods=n).mean()
        g['ema21_prev'] = g.ema21.shift(3)
        g['mom'] = g.close.pct_change(c.momentum_days)
        g['ret20_prev'] = g.close.pct_change(20).shift(1)
        g['extension_prev'] = (g.close/g.ema21-1).shift(1)
        g['prior_low'] = g.low.shift(1)
        # ADR and liquidity known before signal bar (conservative).
        g['adr'] = ((g.high-g.low)/g.open).rolling(c.adr_days).mean().shift(1)
        g['adv'] = (g.close*g.volume).rolling(20).mean().shift(1)
        # Explicit, testable proxy for a discretionary anchor: most recent 20-session
        # closing breakout on >=1.5x prior 20-day mean volume.
        prior_high = g.close.rolling(20).max().shift(1)
        volume_mean = g.volume.rolling(20).mean().shift(1)
        g['anchor_event'] = (g.close > prior_high) & (g.volume >= 1.5*volume_mean)
        group = g.anchor_event.cumsum()
        typical = (g.high+g.low+g.close)/3
        # Prefer provider trade-weighted bar VWAP where available; use daily
        # typical-price proxy for CSVs without VWAP or individual missing values.
        if "bar_vwap" in g.columns:
            typical = g.bar_vwap.where(g.bar_vwap.notna(),typical)
        g['avwap'] = ((typical*g.volume).groupby(group).cumsum() /
                       g.volume.groupby(group).cumsum().replace(0,np.nan)).where(group>0)
        g['eligible'] = (g.symbol != c.benchmark) & (g.close >= c.min_price) & (g.adv >= c.min_dollar_volume) & g.mom.notna()
        parts.append(g)
    z = pd.concat(parts, ignore_index=True)
    z['rank'] = z.mom.where(z.eligible).groupby(z.date).rank(pct=True, method='average')
    # Market condition from the same close, only used for subsequent open.
    trend = z[z.symbol==c.benchmark].set_index('date')
    z['market_bull'] = z.date.map((trend.close>trend.ema50) & trend.ema50.notna())
    z['market_bear'] = z.date.map((trend.close<trend.ema50) & trend.ema50.notna())
    return z.sort_values(['date','symbol']).reset_index(drop=True)

def stop_for(entry: float, structural: float, adr: float, side: int, c: Config):
    """Reject gaps through the structural stop; widen too-tight stops to minimum."""
    distance = side*(entry-structural)/entry
    if not math.isfinite(distance) or not math.isfinite(adr) or distance <= 0:
        return None
    distance = max(distance,c.min_stop)
    if distance > min(c.max_stop,c.adr_fraction*adr)+1e-12:
        return None
    return entry*(1-side*distance)

def signals(bar: pd.DataFrame, c: Config) -> list[dict]:
    out = []
    for r in bar.itertuples(index=False):
        if not r.eligible or not (pd.notna(r.ema21_prev) and pd.notna(r.adr)):
            continue
        levels = [('ema9',r.ema9),('ema21',r.ema21)]
        if c.use_avwap: levels.append(('avwap',r.avwap))
        long_levels = [n for n,v in levels if pd.notna(v) and r.low <= v*(1+c.ema_tolerance) and r.close >= v and r.low >= v*(1-c.ema_tolerance)]
        short_levels = [n for n,v in levels if pd.notna(v) and r.high >= v*(1-c.ema_tolerance) and r.close <= v and r.high <= v*(1+c.ema_tolerance)]
        long = (r.rank >= c.momentum_quantile and r.mom>0 and r.ema9>r.ema21>r.ema50 and
                r.ema21>r.ema21_prev and r.close>r.open and bool(long_levels) and
                (not c.use_market_filter or r.market_bull == True))
        short = (c.allow_shorts and r.rank <= 1-c.momentum_quantile+1e-12 and r.mom<0 and
                 r.ema9<r.ema21<r.ema50 and r.ema21<r.ema21_prev and r.close<r.open and bool(short_levels) and
                 (not c.use_market_filter or r.market_bear == True))
        climax = (c.allow_shorts and r.ret20_prev >= c.climax_return and r.extension_prev >= c.climax_extension
                  and r.close<r.prior_low and r.close<r.open)
        if not (long or short or climax): continue
        side = 1 if long else -1
        setup = 'long_pullback' if long else ('climax_short' if climax else 'short_pullback')
        structural = r.low*(1-c.stop_buffer) if long else r.high*(1+c.stop_buffer)
        stop = stop_for(r.close,structural,r.adr,side,c)
        if stop is None: continue
        score = (r.rank if long else 1-r.rank) if not climax else 1+min(r.ret20_prev,5)
        out.append(dict(date=r.date,symbol=r.symbol,side=side,setup=setup,signal_close=r.close,structural_stop=structural,
                        reference_stop=stop,stop_pct=abs(stop/r.close-1),adr=r.adr,momentum=r.mom,
                        momentum_percentile=r.rank,levels=';'.join(long_levels if long else short_levels),
                        score=score))
    return sorted(out,key=lambda a:(-a['score'],a['symbol']))

def fill(price, side, c):
    return price*(1+side*c.slippage_bps/10000)

def shares_for(equity, entry, stop, risk_budget, gross_room, c):
    # Include modeled stop slippage + round-trip commissions in planned risk.
    side = 1 if stop<entry else -1
    exit_est = fill(stop,-side,c)
    per_share = abs(entry-exit_est)+(entry+exit_est)*c.fee_bps/10000
    return max(0,math.floor(min(risk_budget/per_share,equity*c.position_cap/entry,gross_room/entry))) if per_share>0 else 0

@dataclass
class Position:
    symbol: str
    side: int
    qty: int
    entry: float
    stop: float
    date: pd.Timestamp
    setup: str
    risk: float
    fee: float
    last: float
    borrow: float = 0.
    days: int = 0
    exit_pending: bool = False

def backtest(z: pd.DataFrame,c: Config,start=None,end=None):
    dates = sorted(z.date.unique())
    if start: dates = [d for d in dates if d>=pd.Timestamp(start)]
    if end: dates = [d for d in dates if d<=pd.Timestamp(end)]
    if len(dates)<2: raise ValueError("Need at least two dates in evaluation window")
    bydate = {d: g.set_index('symbol',drop=False) for d,g in z.groupby('date')}
    cash = c.initial_equity
    pos = {}
    trades, curve, pending, skips = [], [], [], []
    fee_rate = c.fee_bps/10000
    def equity_at(prices):
        return cash + sum(p.side*p.qty*prices.get(s,p.last) for s,p in pos.items())
    def close(s, price, day, reason):
        nonlocal cash
        p = pos.pop(s)
        actual = fill(price,-p.side,c)
        fee = p.qty*actual*fee_rate
        cash += p.side*p.qty*actual-fee
        pnl = p.side*p.qty*(actual-p.entry)-p.fee-fee-p.borrow
        trades.append(dict(symbol=s,setup=p.setup,side=p.side,entry_date=p.date,exit_date=day,
                   shares=p.qty,entry=p.entry,exit=actual,stop=p.stop,risk=p.risk,pnl=pnl,
                   r_multiple=pnl/p.risk,reason=reason,borrow=p.borrow))
    prev_day = None
    benchmark_start = None
    month_base = c.initial_equity
    for day in dates:
        day = pd.Timestamp(day)
        b = bydate[day]
        op = b.open.to_dict()
        if prev_day is not None and day.month != prev_day.month:
            month_base = max(0,curve[-1]["equity"])
        # Carry cost for a short held across calendar days; no future close prices.
        if prev_day is not None:
            for p in pos.values():
                if p.side<0:
                    cost = p.qty*p.last*c.borrow_annual*(day-prev_day).days/365
                    cash -= cost; p.borrow += cost
        prev_day = day
        missing = set(pos)-set(op)
        if missing:
            raise ValueError(f"Missing held-symbol bars on {day.date()}: {sorted(missing)}. Supply explicit delisting/exit data or repair calendar; no fabricated liquidation.")
        for s,p in list(pos.items()):
            # An opening gap can realize loss > planned risk.
            if p.side*(op[s]-p.stop)<=0:
                close(s,op[s],day,'gap_stop')
            elif p.exit_pending:
                close(s,op[s],day,'ema_or_time_exit')
        for a in pending:
            s, side = a['symbol'], a['side']
            def skip(reason):
                skips.append(dict(date=day,symbol=s,setup=a['setup'],reason=reason))
            if s in pos: skip('already_held'); continue
            if s not in op: skip('missing_next_bar'); continue
            if len(pos)>=c.max_positions: skip('position_count'); continue
            if abs(op[s]/a['signal_close']-1)>c.gap_limit: skip('entry_gap_limit'); continue
            entry = fill(op[s],side,c)
            stop = stop_for(entry,a['structural_stop'],a['adr'],side,c)
            if stop is None: skip('invalid_open_stop'); continue
            eq = equity_at(op)
            if eq<=0: skip('insolvent'); continue
            gross = sum(p.qty*op[k] for k,p in pos.items())
            existing_risk = sum(p.qty*max(0,p.side*(op[k]-p.stop)) for k,p in pos.items())
            sizing_equity = min(eq,month_base) if c.size_up_monthly else eq
            budget = max(0,min(sizing_equity*c.risk_fraction,eq*c.portfolio_risk_cap-existing_risk))
            qty = shares_for(sizing_equity,entry,stop,budget,max(0,eq*c.gross_cap-gross),c)
            # Gross cap includes entry fees; long cash is not financed using short proceeds.
            if side>0:
                free_cash = cash-sum(p.qty*p.entry for p in pos.values() if p.side<0)
                qty = min(qty,max(0,math.floor(free_cash/(entry*(1+fee_rate)))))
            if qty<1: skip('risk_or_cash_limit'); continue
            fee = qty*entry*fee_rate
            risk = qty*(abs(entry-fill(stop,-side,c))+(entry+fill(stop,-side,c))*fee_rate)
            cash -= side*qty*entry+fee
            pos[s] = Position(s,side,qty,entry,stop,day,a['setup'],risk,fee,entry)
        pending = []
        for s,p in list(pos.items()):
            r = b.loc[s]
            if (p.side==1 and r.low<=p.stop) or (p.side==-1 and r.high>=p.stop):
                # On a newly entered trade an open already through the stop can
                # occur due to modeled entry slippage; fill no better than open.
                raw = min(r.open,p.stop) if p.side==1 else max(r.open,p.stop)
                close(s,raw,day,'intraday_stop')
                continue
            p.last = float(r.close); p.days += 1
            ema = r[f'ema{c.exit_ema}']
            if (pd.notna(ema) and p.side*(p.last-ema)<0) or p.days>=c.max_holding_days:
                p.exit_pending = True
        # Final session: liquidate at closing price as a pre-specified endpoint.
        if day == pd.Timestamp(dates[-1]):
            for s in list(pos): close(s,float(b.loc[s,'close']),day,'end_of_test')
        else:
            pending = signals(b,c)
        eq = equity_at(b.close.to_dict())
        bench_eq = np.nan
        if c.benchmark in b.index:
            if benchmark_start is None: benchmark_start = float(b.loc[c.benchmark,'open'])
            bench_eq = c.initial_equity*float(b.loc[c.benchmark,'close'])/benchmark_start
        curve.append(dict(date=day,equity=eq,cash=cash,positions=len(pos),gross=sum(p.qty*p.last for p in pos.values()),benchmark_equity=bench_eq))
    trade_cols = ['symbol','setup','side','entry_date','exit_date','shares','entry','exit','stop','risk','pnl','r_multiple','reason','borrow']
    return pd.DataFrame(curve),pd.DataFrame(trades,columns=trade_cols),pd.DataFrame(skips,columns=['date','symbol','setup','reason'])

def metrics(curve,trades,c):
    e = curve.equity
    dd = e/np.maximum.accumulate(np.r_[c.initial_equity,e])[1:]-1
    rets = e.pct_change().iloc[1:]
    days = max(1,(curve.date.iloc[-1]-curve.date.iloc[0]).days)
    wins = trades.pnl>0
    losses = trades.pnl<0
    streak = maxstreak = 0
    for p in trades.pnl:
        streak = streak+1 if p<0 else 0
        maxstreak = max(streak,maxstreak)
    bench = curve.benchmark_equity.dropna()
    profit = float(trades.loc[wins,'pnl'].sum())
    loss = -float(trades.loc[losses,'pnl'].sum())
    return dict(initial_equity=c.initial_equity, final_equity=float(e.iloc[-1]),
        total_return=float(e.iloc[-1]/c.initial_equity-1),
        cagr=float((e.iloc[-1]/c.initial_equity)**(365.25/days)-1) if e.iloc[-1]>0 else None,
        max_drawdown=float(min(0,dd.min())), trades=len(trades),win_rate=float(wins.mean()) if len(trades) else None,
        avg_win=float(trades.loc[wins,'pnl'].mean()) if wins.any() else None,
        avg_loss=float(trades.loc[losses,'pnl'].mean()) if losses.any() else None,
        profit_factor=profit/loss if loss else None,
        expectancy_r=float(trades.r_multiple.mean()) if len(trades) else None,
        worst_r=float(trades.r_multiple.min()) if len(trades) else None,
        max_losing_streak=maxstreak,
        sharpe=float(rets.mean()/rets.std()*np.sqrt(252)) if len(rets)>1 and rets.std()>0 else None,
        benchmark_return=float(bench.iloc[-1]/c.initial_equity-1) if len(bench)==len(curve) else None)

def scan(z,c,date=None):
    day = pd.Timestamp(date) if date else z.date.max()
    b = z[z.date==day]
    if b.empty: raise ValueError("No bars on scan date")
    out=[]
    for a in signals(b,c):
        entry=fill(a['signal_close'],a['side'],c)
        stop=stop_for(entry,a['structural_stop'],a['adr'],a['side'],c)
        if stop is None: continue
        qty=shares_for(c.initial_equity,entry,stop,c.initial_equity*c.risk_fraction,c.initial_equity*c.gross_cap,c)
        if qty:
            out.append(dict(**a,indicative_entry=entry,indicative_stop=stop,indicative_shares=qty,
                            indicative_notional=qty*entry, max_risk_budget=c.initial_equity*c.risk_fraction))
    columns=['date','symbol','side','setup','signal_close','structural_stop','reference_stop','stop_pct','adr','momentum','momentum_percentile','levels','score','indicative_entry','indicative_stop','indicative_shares','indicative_notional','max_risk_budget']
    return pd.DataFrame(out,columns=columns)

def synthetic(path):
    """Artificial trending and choppy series for engineering smoke tests only."""
    rng=np.random.default_rng(491)
    dates=pd.bdate_range('2020-01-01',periods=850)
    rows=[]
    for i in range(30):
        name='SPY' if i==0 else f'SYN{i:02d}'
        price=25+i
        for t,d in enumerate(dates):
            block=(t//90+i)%5
            drift=[.004,-.003,.001,.008,-.007][block]
            if i==0: drift=.0004
            o=price*np.exp(rng.normal(0,.008))
            price=o*np.exp(drift+rng.normal(0,.023 if i else .009))
            h=max(o,price)*np.exp(abs(rng.normal(.018,.012)))
            l=min(o,price)*np.exp(-abs(rng.normal(.018,.012)))
            rows.append((d,name,o,h,l,price,int(rng.integers(800000,4000000))))
    pd.DataFrame(rows,columns=['date','symbol','open','high','low','close','volume']).to_csv(path,index=False)

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['backtest','scan','demo'])
    p.add_argument('--data',default='prices.csv')
    p.add_argument('--config')
    p.add_argument('--out',default='results')
    p.add_argument('--start'); p.add_argument('--end'); p.add_argument('--date')
    p.add_argument('--shorts',action='store_true')
    p.add_argument('--grid',action='store_true',help='Small sensitivity grid; exploratory, not out-of-sample')
    a=p.parse_args()
    vals=json.loads(Path(a.config).read_text()) if a.config else {}
    if a.shorts: vals['allow_shorts']=True
    c=Config(**vals).validate()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.command=='demo':
        a.data=str(out/'SYNTHETIC_prices.csv'); synthetic(a.data)
        print('SYNTHETIC DATA ONLY — these are not actual investment results.')
    x=load_csv(a.data)
    z=features(x,c)
    if c.use_market_filter and c.benchmark not in set(z.symbol): raise ValueError('Market filter requires benchmark bars')
    (out/'config_used.json').write_text(json.dumps(asdict(c),indent=2))
    if a.command=='scan':
        s=scan(z,c,a.date); s.to_csv(out/'watchlist.csv',index=False)
        print(s.to_string(index=False)); return
    curve,trades,skips=backtest(z,c,a.start,a.end)
    for name,df in [('equity',curve),('trades',trades),('skipped',skips)]:
        df.to_csv(out/f'{name}.csv',index=False)
    m=metrics(curve,trades,c)
    m['data_type']='synthetic' if a.command=='demo' or Path(a.data).name.startswith('SYNTHETIC_') else 'user_supplied_unverified'
    m['start_date']=str(curve.date.iloc[0].date()); m['end_date']=str(curve.date.iloc[-1].date())
    m['skipped_signals']=len(skips)
    (out/'metrics.json').write_text(json.dumps(m,indent=2,allow_nan=False))
    print(json.dumps(m,indent=2))
    if a.grid:
        from dataclasses import replace
        all_metrics=[]
        for risk in [.003,.005]:
            for exit_ema in [9,21]:
                for q in [.7,.8,.9]:
                    cc=replace(c,risk_fraction=risk,exit_ema=exit_ema,momentum_quantile=q).validate()
                    e,t,_=backtest(features(x,cc),cc,a.start,a.end)
                    all_metrics.append(dict(risk_fraction=risk,exit_ema=exit_ema,momentum_quantile=q,**metrics(e,t,cc)))
        pd.DataFrame(all_metrics).to_csv(out/'sensitivity.csv',index=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax=plt.subplots(2,1,figsize=(10,7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
        ax[0].plot(curve.date,curve.equity,label='Strategy')
        if curve.benchmark_equity.notna().all(): ax[0].plot(curve.date,curve.benchmark_equity,label=c.benchmark)
        ax[0].legend(); ax[0].set_ylabel('Equity ($)')
        ax[1].plot(curve.date,100*(curve.equity/np.maximum.accumulate(np.r_[c.initial_equity,curve.equity])[1:]-1),color='tab:red')
        ax[1].set_ylabel('Drawdown (%)')
        fig.suptitle('SYNTHETIC engineering demo — NOT evidence of profitability' if m['data_type']=='synthetic' else 'Research backtest — data supplied by user')
        fig.tight_layout(); fig.savefig(out/'equity.png',dpi=140); plt.close(fig)
    except ImportError:
        pass
if __name__=='__main__': run()
