#!/usr/bin/env python3
"""Luk-inspired daily and hybrid five-minute research backtester. No broker calls."""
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
    # v0.3 research options. Defaults retain the v0.2 execution model.
    trailing_mode: str = "none"  # none, breakeven, r_multiple
    trail_activate_r: float = 2.0
    trail_distance_r: float = 3.0
    regime_mode: str = "all"  # all, bull_only, bear_only, neutral_only, directional
    regime_band: float = .01
    intraday_entry_minutes: int = 120
    intraday_touch_tolerance: float = .005

    def validate(self):
        if not (self.initial_equity > 0 and 0 < self.risk_fraction <= self.portfolio_risk_cap <= 1 and
                0 < self.position_cap <= self.gross_cap <= 1 and 0 < self.min_stop <= self.max_stop < 1 and
                .5 <= self.momentum_quantile < 1 and 0 < self.adr_fraction <= 1 and
                self.max_positions > 0 and self.adr_days > 1 and self.momentum_days > 1 and
                self.exit_ema in (9,21) and self.max_holding_days > 0 and
                0 <= self.slippage_bps < 1000 and 0 <= self.fee_bps < 1000 and
                self.borrow_annual >= 0 and self.gap_limit >= 0 and self.min_price >= 0 and
                self.min_dollar_volume >= 0 and self.ema_tolerance >= 0 and self.stop_buffer >= 0 and
                self.trailing_mode in ("none","breakeven","r_multiple") and self.trail_activate_r>0 and self.trail_distance_r>0 and
                self.regime_mode in ("all","bull_only","bear_only","neutral_only","directional") and 0<=self.regime_band<1 and
                15<=self.intraday_entry_minutes<=390 and self.intraday_entry_minutes%5==0 and
                0<=self.intraday_touch_tolerance<=.1):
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
    relative=trend.close/trend.ema50-1
    labels=pd.Series(np.select([relative.isna(),relative>c.regime_band,relative< -c.regime_band],
                      ['unknown','bull','bear'],default='neutral'),index=relative.index)
    z['market_regime']=z.date.map(labels).fillna('unknown')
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

def allowed_regime(regime,side,c):
    if c.regime_mode=="all": return True
    if c.regime_mode=="directional": return regime==("bull" if side==1 else "bear")
    return regime==c.regime_mode.removesuffix("_only")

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
        regime=getattr(r,"market_regime","unknown")
        if not allowed_regime(regime,side,c): continue
        setup = 'long_pullback' if long else ('climax_short' if climax else 'short_pullback')
        structural = r.low*(1-c.stop_buffer) if long else r.high*(1+c.stop_buffer)
        stop = stop_for(r.close,structural,r.adr,side,c)
        if stop is None: continue
        score = (r.rank if long else 1-r.rank) if not climax else 1+min(r.ret20_prev,5)
        matched = long_levels if long else short_levels
        matched_values=[float(v) for n,v in levels if n in matched]
        # Prior-close fixed support/resistance, never tomorrow's daily EMA.
        support = float(r.close) if climax or not matched_values else min(matched_values,key=lambda v:abs(v-(r.low if long else r.high)))
        out.append(dict(date=r.date,symbol=r.symbol,side=side,setup=setup,signal_close=r.close,structural_stop=structural,
                        reference_stop=stop,stop_pct=abs(stop/r.close-1),adr=r.adr,momentum=r.mom,
                        momentum_percentile=r.rank,levels=';'.join(long_levels if long else short_levels),
                        score=score,support_level=support,market_regime=regime))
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
    initial_stop: float | None = None
    best_close: float | None = None
    trail_updates: int = 0
    regime: str = "unknown"
    entry_timestamp: str | None = None

def update_trailing(p,close,c):
    """Ratchet only at session close; new stop is effective next session."""
    if c.trailing_mode=="none": return
    if p.initial_stop is None: p.initial_stop=p.stop
    unit=abs(p.entry-p.initial_stop)
    if unit<=0: return
    if p.best_close is None: p.best_close=p.entry
    p.best_close=max(p.best_close,close) if p.side==1 else min(p.best_close,close)
    if p.side*(p.best_close-p.entry)<c.trail_activate_r*unit: return
    candidate=p.entry
    if c.trailing_mode=="r_multiple":
        raw=p.best_close-p.side*c.trail_distance_r*unit
        candidate=max(p.entry,raw) if p.side==1 else min(p.entry,raw)
    # A proposed stop through today's close cannot be assumed to execute today.
    if p.side*(candidate-p.stop)>1e-12 and p.side*(close-candidate)>0:
        p.stop=candidate; p.trail_updates+=1

def stop_diagnostic(entry,structural,adr,side,c):
    distance=side*(entry-structural)/entry
    cap=min(c.max_stop,c.adr_fraction*adr)
    if not math.isfinite(distance) or not math.isfinite(adr): detail="nonfinite_stop"
    elif distance<=0: detail="open_through_structural_stop"
    elif c.min_stop>cap+1e-12: detail="minimum_stop_exceeds_range_cap"
    elif distance>cap+1e-12: detail="structural_stop_exceeds_range_cap"
    else: detail="valid_stop"
    return {"structural_stop":structural,"raw_stop_pct":distance,"stop_pct_cap":cap,"detail":detail}

def risk_decision(c,equity,sizing_equity,entry,stop,side,gross,existing_risk,cash,short_proceeds):
    """Same baseline sizing arithmetic, plus exact independent share caps."""
    exit_est=fill(stop,-side,c)
    per_share=abs(entry-exit_est)+(entry+exit_est)*c.fee_bps/10000
    trade_budget=sizing_equity*c.risk_fraction
    portfolio_cap=equity*c.portfolio_risk_cap
    portfolio_room=portfolio_cap-existing_risk
    budget=max(0,min(trade_budget,portfolio_room))
    gross_room=max(0,equity*c.gross_cap-gross)
    free_cash=cash-short_proceeds
    caps={
        "per_trade_risk":max(0,math.floor(trade_budget/per_share)) if per_share>0 else 0,
        "aggregate_risk":max(0,math.floor(portfolio_room/per_share)) if per_share>0 else 0,
        "position_notional":max(0,math.floor(sizing_equity*c.position_cap/entry)),
        "gross_exposure":max(0,math.floor(gross_room/entry))
    }
    if side>0: caps["free_cash"]=max(0,math.floor(free_cash/(entry*(1+c.fee_bps/10000))))
    qty=shares_for(sizing_equity,entry,stop,budget,gross_room,c)
    if side>0: qty=min(qty,caps["free_cash"])
    binding=";".join(k for k,v in caps.items() if v==min(caps.values()))
    return qty,dict(equity=equity,sizing_equity=sizing_equity,entry=entry,stop=stop,side=side,
        gross_exposure=gross,gross_room=gross_room,existing_mark_to_stop_risk=existing_risk,
        portfolio_risk_cap_dollars=portfolio_cap,remaining_portfolio_risk=portfolio_room,
        per_trade_risk_budget=trade_budget,risk_budget=budget,free_cash=free_cash,
        risk_per_share=per_share,shares=qty,limiting_constraints=binding,
        **{f"shares_cap_{k}":v for k,v in caps.items()})

def confirmation(a,g,c,opening):
    """Return earliest confirmed entry at NEXT bar open, using completed bars only.

    Touch an earlier daily support/resistance; a subsequent completed candle must
    close through its predecessor's high/low and reclaim support/resistance.
    The structural stop uses observed lows/highs from touch through confirmation.
    No retry following the first trigger, even if that trade is later rejected.
    """
    if g is None or len(g)<3: return None
    support=a.get("support_level",a["signal_close"])
    side=a["side"]; touched=False; extreme=None
    deadline=opening+pd.Timedelta(minutes=c.intraday_entry_minutes)
    rows=list(g.itertuples(index=False))
    for i in range(len(rows)-1):
        r=rows[i]; nxt=rows[i+1]
        if nxt.timestamp>=deadline: break
        # Reset state only between sessions, not on arbitrary future information.
        touch=(r.low<=support*(1+c.intraday_touch_tolerance) and
               r.high>=support*(1-c.intraday_touch_tolerance))
        was_touched=touched
        if touch: touched=True
        if not touched: continue
        v=r.low if side==1 else r.high
        extreme=v if extreme is None else (min(extreme,v) if side==1 else max(extreme,v))
        if not was_touched or i==0: continue
        prev=rows[i-1]
        good=(r.close>prev.high and r.close>support and r.close>r.open) if side==1 else (r.close<prev.low and r.close<support and r.close<r.open)
        if good:
            return {"timestamp":nxt.timestamp,"confirmation_timestamp":r.timestamp,
                    "structural_stop":extreme*(1-side*c.stop_buffer),
                    "support_level":support}
    return None

def backtest(z:pd.DataFrame,c:Config,start=None,end=None,intraday=None,diagnostics=None):
    dates=sorted(z.date.unique())
    if start: dates=[d for d in dates if d>=pd.Timestamp(start)]
    if end: dates=[d for d in dates if d<=pd.Timestamp(end)]
    if len(dates)<2: raise ValueError("Need at least two dates in evaluation window")
    bydate={d:g.set_index("symbol",drop=False) for d,g in z.groupby("date")}
    cash=c.initial_equity; pos={}
    trades,curve,pending,skips=[],[],[],[]
    fee_rate=c.fee_bps/10000
    regimes={}
    if "market_regime" in z:
        regimes=z[z.symbol==c.benchmark].set_index("date").market_regime.to_dict()
    earlier=[d for d in regimes if d<pd.Timestamp(dates[0])]
    known_regime=regimes[max(earlier)] if earlier else "unknown"
    def equity_at(prices):
        return cash+sum(p.side*p.qty*prices.get(s,p.last) for s,p in pos.items())
    def close(s,price,day,reason,ts=None):
        nonlocal cash
        p=pos.pop(s); actual=fill(price,-p.side,c); fee=p.qty*actual*fee_rate
        cash+=p.side*p.qty*actual-fee
        pnl=p.side*p.qty*(actual-p.entry)-p.fee-fee-p.borrow
        if p.trail_updates and reason in ("gap_stop","intraday_stop","bar_gap_stop"):
            reason="trailing_"+reason
        trades.append(dict(symbol=s,setup=p.setup,side=p.side,entry_date=p.date,exit_date=day,
             shares=p.qty,entry=p.entry,exit=actual,stop=p.stop,risk=p.risk,pnl=pnl,
             r_multiple=pnl/p.risk,reason=reason,borrow=p.borrow,
             initial_stop=p.initial_stop if p.initial_stop is not None else p.stop,
             trailing_updates=p.trail_updates,entry_regime=p.regime,
             entry_timestamp=p.entry_timestamp,exit_timestamp=str(ts) if ts is not None else None))
    prev_day=None; benchmark_start=None; month_base=c.initial_equity
    for day in dates:
        day=pd.Timestamp(day); b=bydate[day]; op=b.open.to_dict()
        if prev_day is not None and day.month!=prev_day.month: month_base=max(0,curve[-1]["equity"])
        if prev_day is not None:
            for p in pos.values():
                if p.side<0:
                    cost=p.qty*p.last*c.borrow_annual*(day-prev_day).days/365
                    cash-=cost; p.borrow+=cost
        prev_day=day
        missing=set(pos)-set(op)
        if missing: raise ValueError(f"Missing held-symbol bars on {day.date()}: {sorted(missing)}. Supply explicit delisting/exit data or repair calendar; no fabricated liquidation.")
        # For complete intraday coverage, use regular-session opening prints. Otherwise
        # keep v0.2 daily open for the legacy held-position fallback.
        regular={}
        if intraday is not None:
            for s in set(pos)|{a["symbol"] for a in pending}:
                data=intraday.get(day,s)
                if data is not None and s in op:
                    regular[s]=data
                    op[s]=float(data.iloc[0].open)
        for s,p in list(pos.items()):
            if p.side*(op[s]-p.stop)<=0: close(s,op[s],day,"gap_stop")
            elif p.exit_pending: close(s,op[s],day,"ema_or_time_exit")
        held_after_open=set(pos)
        marks=op.copy()
        def skip(a,reason,detail=None,**extra):
            skips.append(dict(date=day,symbol=a["symbol"],setup=a["setup"],reason=reason,
                              detail=detail or reason,signal_regime=a.get("market_regime",known_regime),**extra))
        def enter(a,raw,structural,prices,ts=None):
            nonlocal cash
            s,side=a["symbol"],a["side"]
            if s in pos: skip(a,"already_held"); return
            if len(pos)>=c.max_positions: skip(a,"position_count"); return
            if abs(raw/a["signal_close"]-1)>c.gap_limit:
                skip(a,"entry_gap_limit",entry_price=raw,price_gap=raw/a["signal_close"]-1); return
            entry=fill(raw,side,c)
            stop=stop_for(entry,structural,a["adr"],side,c)
            if stop is None:
                diag=stop_diagnostic(entry,structural,a["adr"],side,c)
                skip(a,"invalid_open_stop",entry_price=entry,**diag); return
            eq=equity_at(prices)
            if eq<=0: skip(a,"insolvent"); return
            gross=sum(p.qty*prices.get(k,p.last) for k,p in pos.items())
            existing_risk=sum(p.qty*max(0,p.side*(prices.get(k,p.last)-p.stop)) for k,p in pos.items())
            sizing_equity=min(eq,month_base) if c.size_up_monthly else eq
            short_proceeds=sum(p.qty*p.entry for p in pos.values() if p.side<0)
            qty,diag=risk_decision(c,eq,sizing_equity,entry,stop,side,gross,existing_risk,cash,short_proceeds)
            if diagnostics is not None: diagnostics.append(dict(date=day,symbol=s,setup=a["setup"],timestamp=str(ts) if ts is not None else None,
                                        signal_regime=a.get("market_regime",known_regime),outcome="filled" if qty else "rejected",**diag))
            if qty<1:
                skip(a,"risk_or_cash_limit",detail=diag["limiting_constraints"],**diag); return
            fee=qty*entry*fee_rate; risk=qty*diag["risk_per_share"]
            cash-=side*qty*entry+fee
            pos[s]=Position(s,side,qty,entry,stop,day,a["setup"],risk,fee,entry,
                            initial_stop=stop,best_close=entry,regime=a.get("market_regime",known_regime),
                            entry_timestamp=str(ts) if ts is not None else None)
        if intraday is None:
            # Baseline daily next-open ordering and arithmetic.
            for a in pending:
                s=a["symbol"]
                if s in pos: skip(a,"already_held"); continue
                if s not in op: skip(a,"missing_next_bar"); continue
                enter(a,op[s],a["structural_stop"],marks)
        else:
            events={}
            for a in pending:
                s=a["symbol"]
                if s in held_after_open: skip(a,"already_held"); continue
                if s not in op: skip(a,"missing_next_bar"); continue
                if s not in regular:
                    skip(a,"missing_intraday_data",intraday.status(day,s)); continue
                opening=regular[s].iloc[0].timestamp
                conf=confirmation(a,regular[s],c,opening)
                if conf is None: skip(a,"no_intraday_confirmation"); continue
                events.setdefault(conf["timestamp"],[]).append((a,conf))
            # Replay all complete candidate/held streams synchronously. No exit from a
            # later low is credited before earlier entries. Fallback-held names are
            # marked at the known daily open and settled only after intraday replay.
            if regular:
                frames={s:{r.timestamp:r for r in data.itertuples(index=False)} for s,data in regular.items()}
                timeline=sorted(set().union(*(set(g) for g in frames.values())))
                for ts in timeline:
                    bars={s:g[ts] for s,g in frames.items() if ts in g}
                    marks.update({s:float(r.open) for s,r in bars.items()})
                    for s,p in list(pos.items()):
                        if s in bars and p.side*(bars[s].open-p.stop)<=0:
                            close(s,bars[s].open,day,"bar_gap_stop",ts)
                    # Same timestamp retains daily signal rank ordering.
                    for a,conf in events.get(ts,[]):
                        enter(a,bars[a["symbol"]].open,conf["structural_stop"],marks,ts)
                    for s,p in list(pos.items()):
                        if s not in bars: continue
                        r=bars[s]
                        if (p.side==1 and r.low<=p.stop) or (p.side==-1 and r.high>=p.stop):
                            raw=min(r.open,p.stop) if p.side==1 else max(r.open,p.stop)
                            close(s,raw,day,"intraday_stop",ts)
                    marks.update({s:float(r.close) for s,r in bars.items()})
        pending=[]
        fallback_held=0
        for s,p in list(pos.items()):
            r=b.loc[s]
            if intraday is None or s not in regular:
                if intraday is not None: fallback_held+=1
                if (p.side==1 and r.low<=p.stop) or (p.side==-1 and r.high>=p.stop):
                    raw=min(r.open,p.stop) if p.side==1 else max(r.open,p.stop)
                    close(s,raw,day,"intraday_stop"); continue
            p.last=float(regular[s].iloc[-1].close) if s in regular else float(r.close)
            p.days+=1
            ema=r[f"ema{c.exit_ema}"]
            if (pd.notna(ema) and p.side*(p.last-ema)<0) or p.days>=c.max_holding_days: p.exit_pending=True
            # Stop is known only after the day ends. Never apply against today's low.
            update_trailing(p,p.last,c)
        # Keep baseline daily closing benchmark/mark; for complete streams use the
        # last regular five-minute close consistently for holdings.
        cl=b.close.to_dict()
        for s,data in regular.items(): cl[s]=float(data.iloc[-1].close)
        if day==pd.Timestamp(dates[-1]):
            for s in list(pos): close(s,float(cl[s]),day,"end_of_test")
        else: pending=signals(b,c)
        eq=equity_at(cl); bench_eq=np.nan
        if c.benchmark in b.index:
            if benchmark_start is None: benchmark_start=float(b.loc[c.benchmark,"open"])
            bench_eq=c.initial_equity*float(b.loc[c.benchmark,"close"])/benchmark_start
        curve.append(dict(date=day,equity=eq,cash=cash,positions=len(pos),gross=sum(p.qty*p.last for p in pos.values()),
                          benchmark_equity=bench_eq,market_regime=known_regime,
                          mark_to_stop_risk=sum(p.qty*max(0,p.side*(p.last-p.stop)) for p in pos.values()),
                          intraday_daily_fallback_held=fallback_held))
        known_regime=regimes.get(day,"unknown")
    trade_cols=["symbol","setup","side","entry_date","exit_date","shares","entry","exit","stop","risk","pnl","r_multiple","reason","borrow",
                "initial_stop","trailing_updates","entry_regime","entry_timestamp","exit_timestamp"]
    skip_cols=["date","symbol","setup","reason","detail","signal_regime"]
    skip_df=pd.DataFrame(skips)
    if skip_df.empty: skip_df=pd.DataFrame(columns=skip_cols)
    return pd.DataFrame(curve),pd.DataFrame(trades,columns=trade_cols),skip_df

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

def regime_reports(curve,trades,c):
    """Attribution by regime known before session/entry, not a hindsight label."""
    e=curve.copy()
    e["previous_equity"]=e.equity.shift(1,fill_value=c.initial_equity)
    e["day_pnl"]=e.equity-e.previous_equity
    e["daily_return"]=e.equity/e.previous_equity-1
    e["gross_fraction"]=e.gross/e.equity.replace(0,np.nan)
    day_rows=[]
    for regime,g in e.groupby("market_regime",sort=True):
        day_rows.append(dict(regime=regime,sessions=len(g),dollar_pnl=g.day_pnl.sum(),
            compounded_session_return=(1+g.daily_return).prod()-1,
            average_gross_exposure=g.gross_fraction.mean(),positive_sessions=(g.day_pnl>0).sum()))
    trade_rows=[]
    for regime,g in trades.groupby("entry_regime",sort=True):
        wins=g.pnl>0; losses=g.pnl<0; loss=-g.loc[losses,"pnl"].sum()
        trade_rows.append(dict(regime=regime,trades=len(g),pnl=g.pnl.sum(),win_rate=wins.mean(),
            expectancy_r=g.r_multiple.mean(),profit_factor=g.loc[wins,"pnl"].sum()/loss if loss else None))
    return pd.DataFrame(day_rows,columns=["regime","sessions","dollar_pnl","compounded_session_return","average_gross_exposure","positive_sessions"]),pd.DataFrame(trade_rows,columns=["regime","trades","pnl","win_rate","expectancy_r","profit_factor"])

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
    columns=['date','symbol','side','setup','signal_close','structural_stop','reference_stop','stop_pct','adr','momentum','momentum_percentile','levels','score','support_level','market_regime','indicative_entry','indicative_stop','indicative_shares','indicative_notional','max_risk_budget']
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
    p.add_argument('--intraday',help='Matching 5-minute CSV and manifest; enables next-bar confirmed entries in backtest')
    p.add_argument('--trailing-mode',choices=['none','breakeven','r_multiple'])
    p.add_argument('--trail-activate-r',type=float)
    p.add_argument('--trail-distance-r',type=float)
    p.add_argument('--regime',choices=['all','bull_only','bear_only','neutral_only','directional'])
    p.add_argument('--compare-modes',action='store_true',help='Compare baseline, daily trailing, directional filters, and intraday modes if supplied')
    a=p.parse_args()
    vals=json.loads(Path(a.config).read_text()) if a.config else {}
    if a.shorts: vals['allow_shorts']=True
    for key,value in [('trailing_mode',a.trailing_mode),('trail_activate_r',a.trail_activate_r),
                      ('trail_distance_r',a.trail_distance_r),('regime_mode',a.regime)]:
        if value is not None: vals[key]=value
    if (a.intraday or a.compare_modes) and a.command!='backtest': p.error('Intraday and mode comparisons are backtest-only')
    c=Config(**vals).validate()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.command=='demo':
        a.data=str(out/'SYNTHETIC_prices.csv'); synthetic(a.data)
        print('SYNTHETIC DATA ONLY — these are not actual investment results.')
    x=load_csv(a.data)
    z=features(x,c)
    if (c.use_market_filter or c.regime_mode!='all' or a.compare_modes) and c.benchmark not in set(z.symbol):
        raise ValueError('Market filter and regime comparisons require benchmark bars')
    intraday=None
    if a.intraday:
        from intraday_data import load_intraday
        intraday=load_intraday(a.intraday,a.data)
    (out/'config_used.json').write_text(json.dumps(asdict(c),indent=2))
    if a.command=='scan':
        s=scan(z,c,a.date); s.to_csv(out/'watchlist.csv',index=False)
        print(s.to_string(index=False)); return
    diagnostics=[]
    curve,trades,skips=backtest(z,c,a.start,a.end,intraday=intraday,diagnostics=diagnostics)
    regime_days,regime_trades=regime_reports(curve,trades,c)
    summary=skips.groupby(['reason','detail'],dropna=False).size().reset_index(name='count').sort_values('count',ascending=False)
    risk_df=pd.DataFrame(diagnostics) if diagnostics else pd.DataFrame(columns=['date','symbol','setup','outcome','limiting_constraints'])
    for name,df in [('equity',curve),('trades',trades),('skipped',skips),('risk_diagnostics',risk_df),
                    ('skip_summary',summary),('regime_summary',regime_days),('trade_regime_summary',regime_trades)]:
        df.to_csv(out/f'{name}.csv',index=False)
    m=metrics(curve,trades,c)
    m['data_type']='synthetic' if a.command=='demo' or Path(a.data).name.startswith('SYNTHETIC_') else 'user_supplied_unverified'
    m['start_date']=str(curve.date.iloc[0].date()); m['end_date']=str(curve.date.iloc[-1].date())
    m['skipped_signals']=len(skips)
    m['entry_model']='five_minute_confirmation' if intraday is not None else 'daily_open'
    m['trailing_mode']=c.trailing_mode
    m['regime_mode']=c.regime_mode
    m['same_day_stops']=int(((trades.entry_date==trades.exit_date)&trades.reason.str.contains('stop')).sum())
    m['missing_intraday_candidates']=int((skips.reason=='missing_intraday_data').sum())
    m['no_intraday_confirmation']=int((skips.reason=='no_intraday_confirmation').sum())
    m['intraday_daily_fallback_position_sessions']=int(curve.intraday_daily_fallback_held.sum())
    m['average_gross_exposure']=float((curve.gross/curve.equity.replace(0,np.nan)).mean()) if curve.equity.ne(0).any() else None
    (out/'metrics.json').write_text(json.dumps(m,indent=2,allow_nan=False))
    print(json.dumps(m,indent=2))
    if a.grid:
        from dataclasses import replace
        all_metrics=[]
        for risk in [.003,.005]:
            for exit_ema in [9,21]:
                for q in [.7,.8,.9]:
                    cc=replace(c,risk_fraction=risk,exit_ema=exit_ema,momentum_quantile=q).validate()
                    e,t,_=backtest(features(x,cc),cc,a.start,a.end,intraday=intraday)
                    all_metrics.append(dict(risk_fraction=risk,exit_ema=exit_ema,momentum_quantile=q,**metrics(e,t,cc)))
        pd.DataFrame(all_metrics).to_csv(out/'sensitivity.csv',index=False)
    if a.compare_modes:
        from dataclasses import replace
        base=replace(c,trailing_mode="none",regime_mode="all")
        trail=replace(base,trailing_mode=c.trailing_mode if c.trailing_mode!="none" else "r_multiple")
        variants=[("daily_baseline",base,None),("daily_trailing",trail,None),
                  ("daily_directional",replace(base,regime_mode="directional"),None),
                  ("daily_trailing_directional",replace(trail,regime_mode="directional"),None)]
        if intraday is not None:
            variants.extend([("intraday_confirmation",base,intraday),
                             ("intraday_trailing",trail,intraday),
                             ("intraday_directional",replace(base,regime_mode="directional"),intraday),
                             ("intraday_trailing_directional",replace(trail,regime_mode="directional"),intraday)])
        rows=[]
        for name,cc,store in variants:
            e,t,sk=backtest(z,cc,a.start,a.end,intraday=store)
            rows.append(dict(mode=name,entry_model="5min" if store is not None else "daily",
                             trailing_mode=cc.trailing_mode,regime_mode=cc.regime_mode,
                             skipped=len(sk),missing_intraday=int((sk.reason=="missing_intraday_data").sum()),
                             no_confirmation=int((sk.reason=="no_intraday_confirmation").sum()),**metrics(e,t,cc)))
        pd.DataFrame(rows).to_csv(out/"mode_comparison.csv",index=False)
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
