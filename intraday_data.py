"""Candidate-targeted Alpaca 5-minute data and strict regular-session bar validation.

Only downloads the next-session pairs selected by the daily strategy (optionally a
broader momentum threshold for experiments). No broker orders.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, time, timedelta
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from alpaca_adapter import Alpaca, NY, UTC, atomic_json, atomic_csv, chunks, day_date, file_sha, utc_iso, now_utc, verify_dataset, historical_bounds

BAR_COLS=["timestamp","symbol","open","high","low","close","volume","bar_vwap"]

def session_times(calendar):
    result={}
    for row in calendar:
        d=day_date(row["date"])
        opening=pd.Timestamp(datetime.combine(d,time.fromisoformat(row["open"]),NY)).tz_convert("UTC")
        closing=pd.Timestamp(datetime.combine(d,time.fromisoformat(row["close"]),NY)).tz_convert("UTC")
        if closing<=opening or (closing-opening).total_seconds()%300:
            raise ValueError("Invalid regular-session calendar")
        result[pd.Timestamp(d)]=(opening,closing)
    return result

class IntradayStore:
    def __init__(self,bars,sessions):
        self.sessions=sessions
        x=bars.copy()
        if not set(BAR_COLS[:7]).issubset(x.columns):
            raise ValueError("5-minute columns: "+",".join(BAR_COLS[:7]))
        x["timestamp"]=pd.to_datetime(x.timestamp,utc=True,errors="raise")
        if x.symbol.isna().any(): raise ValueError("Missing intraday symbol")
        x["symbol"]=x.symbol.astype(str).str.strip().str.upper()
        x["date"]=x.timestamp.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
        for col in BAR_COLS[2:7]:
            x[col]=pd.to_numeric(x[col],errors="raise")
        if (not np.isfinite(x[BAR_COLS[2:7]]).all().all() or
            (x[BAR_COLS[2:6]]<=0).any().any() or (x.volume<0).any() or
            ((x.high<x[["open","close","low"]].max(axis=1)) |
             (x.low>x[["open","close","high"]].min(axis=1))).any()):
            raise ValueError("Invalid intraday OHLCV")
        if x.duplicated(["timestamp","symbol"]).any(): raise ValueError("Duplicate intraday bars")
        self.groups={}
        self.incomplete={}
        for (d,s),g in x.groupby(["date","symbol"],sort=False):
            g=g.sort_values("timestamp").reset_index(drop=True)
            if d not in sessions: raise ValueError(f"Intraday bars outside calendar: {d}")
            opening,closing=sessions[d]
            expected=pd.date_range(opening,closing,freq="5min",inclusive="left")
            actual=pd.DatetimeIndex(g.timestamp)
            if not actual.isin(expected).all(): raise ValueError(f"Off-grid session timestamp: {d} {s}")
            if len(actual)!=len(expected) or not (actual==expected).all():
                self.incomplete[(d,s)]=len(g)
            else:
                self.groups[(d,s)]=g
    def get(self,day,symbol):
        return self.groups.get((pd.Timestamp(day).normalize(),symbol))
    def status(self,day,symbol):
        key=(pd.Timestamp(day).normalize(),symbol)
        return "complete" if key in self.groups else ("incomplete" if key in self.incomplete else "missing")

def load_intraday(path,daily_path):
    meta=json.loads(Path(str(path)+".json").read_text())
    if (meta.get("provider")!="Alpaca Market Data v2" or meta.get("timeframe")!="5Min" or
        meta.get("feed")!="sip" or meta.get("adjustment")!="split" or
        meta.get("sha256")!=file_sha(path) or meta.get("daily_sha256")!=file_sha(daily_path)):
        raise RuntimeError("Intraday provenance mismatch: use the matching SIP split-adjusted daily and 5-minute files")
    return IntradayStore(pd.read_csv(path),session_times(meta["calendar"]))

def candidate_pairs(z,c,start,end):
    from luk_lab import signals
    dates=sorted(pd.Timestamp(d) for d in z.date.unique() if pd.Timestamp(start)<=d<=pd.Timestamp(end))
    pairs={}
    for prior,day in zip(dates,dates[1:]):
        candidates=signals(z[z.date==prior],c)
        if candidates: pairs[day]=[r["symbol"] for r in candidates]
    return pairs

def fetch_candidate_bars(api,pairs,sessions,asof):
    rows=[]
    for i,(d,syms) in enumerate(sorted(pairs.items()),1):
        if d not in sessions: raise RuntimeError(f"No exchange calendar session for {d.date()}")
        opening,closing=sessions[d]
        for batch in chunks(sorted(set(syms)),100):
            params={"symbols":",".join(batch),"timeframe":"5Min","start":utc_iso(opening),
                    "end":utc_iso(closing-pd.Timedelta(seconds=1)),"limit":10000,
                    "feed":"sip","adjustment":"split","asof":asof,"sort":"asc"}
            seen=set()
            while True:
                data=api.data("/v2/stocks/bars",params)
                result=data.get("bars") or {}
                for s,bars in result.items():
                    if s not in batch: raise RuntimeError(f"Unexpected ticker {s}")
                    for b in bars:
                        ts=pd.Timestamp(b["t"]).tz_convert("UTC")
                        if not opening<=ts<closing: raise RuntimeError("Out-of-session bar returned")
                        rows.append((utc_iso(ts),s,b["o"],b["h"],b["l"],b["c"],b["v"],b.get("vw")))
                page=data.get("next_page_token")
                if not page: break
                if page in seen: raise RuntimeError("Repeated intraday pagination token")
                seen.add(page); params={**params,"page_token":page}
        if i%20==0 or i==len(pairs):
            print(f"Downloaded {i}/{len(pairs)} candidate sessions; {len(rows)} bars",flush=True)
    return pd.DataFrame(rows,columns=BAR_COLS)

def main():
    from luk_lab import Config, features, load_csv
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily",required=True,help="Existing Alpaca daily CSV (and its JSON manifest)")
    p.add_argument("--config",default="config.json"); p.add_argument("--start",required=True); p.add_argument("--end",required=True)
    p.add_argument("--out",default="data/intraday.csv")
    p.add_argument("--momentum-floor",type=float,default=.7,help="Over-fetch candidates down to this quantile for sensitivity tests")
    p.add_argument("--shorts",action="store_true")
    a=p.parse_args()
    historical_bounds(a.start,a.end)
    meta=verify_dataset(a.daily)
    if meta.get("feed")!="sip" or meta.get("adjustment")!="split":
        raise RuntimeError("Targeted download requires SIP split-adjusted daily bars")
    if meta.get("missing_entire_sessions"):
        raise RuntimeError("Daily dataset has missing entire exchange sessions; repair before intraday research.")
    c=Config(**json.loads(Path(a.config).read_text())).validate()
    cc=replace(c,momentum_quantile=min(a.momentum_floor,c.momentum_quantile),
               allow_shorts=a.shorts or c.allow_shorts,use_market_filter=False,regime_mode="all",
               relative_strength_mode="off",ranking_mode="momentum",contraction_mode="off").validate()
    z=features(load_csv(a.daily),cc)
    pairs=candidate_pairs(z,cc,a.start,a.end)
    if not pairs: raise RuntimeError("No qualifying candidate sessions in period")
    api=Alpaca()
    calendar=api.calendar(a.start,a.end); sessions=session_times(calendar)
    df=fetch_candidate_bars(api,pairs,sessions,meta["requested_end"])
    store=IntradayStore(df,sessions)
    atomic_csv(df,a.out)
    requested=sum(len(v) for v in pairs.values())
    incomplete=[{"date":str(d.date()),"symbol":s,"status":store.status(d,s)}
                for d,syms in pairs.items() for s in syms if store.status(d,s)!="complete"]
    manifest={"provider":"Alpaca Market Data v2","timeframe":"5Min","feed":"sip","adjustment":"split",
              "daily_sha256":file_sha(a.daily),"sha256":file_sha(a.out),"downloaded_at":utc_iso(now_utc()),
              "calendar":calendar,"candidate_sessions":len(pairs),"requested_pairs":requested,
              "complete_pairs":requested-len(incomplete),"incomplete_pairs":incomplete,
              "momentum_floor":cc.momentum_quantile,"shorts":cc.allow_shorts}
    atomic_json(manifest,str(a.out)+".json")
    print(f"Complete {requested-len(incomplete)}/{requested} symbol-sessions. Incomplete sessions are rejected, not imputed.")

if __name__=="__main__": main()
