#!/usr/bin/env python3
"""Alpaca data ingestion, EOD scanner, paper order preview and guarded entry."""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, time as dt_time, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
import math
from pathlib import Path
import time
import pandas as pd

from alpaca_adapter import (Alpaca, NY, UTC, atomic_csv, atomic_json, chunks, day_date,
    eligible_assets, fetch_bars, file_sha, now_utc, parse_time, previous_session, save_dataset,
    symbols_file, utc_iso, validate_symbols, verify_dataset)
from luk_lab import Config, features, load_csv, signals, stop_for, shares_for

ACTIVE_STOP={"new","partially_filled"}
TERMINAL={"filled","canceled","expired","rejected","replaced","done_for_day"}
CANDIDATE_COLS=["date","symbol","side","setup","signal_close","structural_stop","reference_stop",
                "stop_pct","adr","momentum","momentum_percentile","levels","score","support_level","market_regime",
                "rs20","rs63","rs126","rs_rank","contraction_ratio"]

def num(v,name):
    x=float(v)
    if not math.isfinite(x): raise ValueError("Non-finite "+name)
    return x

def read_config(path):
    return Config(**(json.loads(Path(path).read_text()) if path else {})).validate()

def audit_snapshot(positions,orders):
    """Conservative risk calculation; reject unknown/pending orders and uncovered holdings."""
    pos={p["symbol"]:p for p in positions}
    protective={}
    blockers=[]
    for o in orders:
        s=o["symbol"]
        # Only a fully active protective sell-stop counts; not a stop-limit or held leg.
        if s in pos and o.get("side")=="sell" and o.get("type",o.get("order_type"))=="stop" and o.get("status") in ACTIVE_STOP:
            protective.setdefault(s,[]).append(o)
        else:
            blockers.append(f"{s}: working/unrecognized order {o.get('status')} ({o.get('type')})")
    gross=risk=0.
    details=[]
    for s,p in pos.items():
        qty=num(p["qty"],"quantity")
        price=num(p["current_price"],"market price")
        gross+=abs(num(p["market_value"],"market value"))
        info={"symbol":s,"qty":qty,"current_price":price,"market_value":float(p["market_value"]),"stop":None,"protected":False}
        matching=protective.get(s,[])
        if qty<=0 or qty!=int(qty) or p.get("side") not in ("long",None) or price<=0:
            blockers.append(f"{s}: only whole-share long positions supported by paper entry workflow")
        elif len(matching)!=1:
            blockers.append(f"{s}: expected one active protective stop; got {len(matching)}")
        else:
            o=matching[0]
            remaining=num(o["qty"],"stop quantity")-num(o.get("filled_qty","0"),"stop filled quantity")
            stop=num(o["stop_price"],"stop price")
            if abs(remaining-qty)>1e-8 or stop<=0 or stop>=price:
                blockers.append(f"{s}: stop coverage/price mismatch")
            else:
                info.update(stop=stop,protected=True)
                risk+=qty*(price-stop)
        details.append(info)
    return {"gross":gross,"stop_risk":risk,"positions":details,"blockers":blockers}

def market_context(api):
    clock=api.clock()
    now=parse_time(clock["timestamp"]).astimezone(NY)
    prior=previous_session(api,now)
    sessions=api.calendar(now.date(),now.date())
    if not sessions or not clock.get("is_open"):
        raise RuntimeError("Paper entry planning requires an open regular market session.")
    opening=datetime.combine(now.date(),dt_time.fromisoformat(sessions[0]["open"]),NY)
    closing=datetime.combine(now.date(),dt_time.fromisoformat(sessions[0]["close"]),NY)
    # Approximation of early-session trading; never queue entries outside session.
    if not opening+timedelta(minutes=5)<=now<=min(opening+timedelta(hours=2),closing-timedelta(minutes=15)):
        raise RuntimeError("Entry window: 5–120 minutes after regular session open.")
    return now,prior

def candidates_from_dataset(path,c,day=None,require_sip=False,min_coverage=.9):
    meta=verify_dataset(path)
    if require_sip and meta["feed"]!="sip":
        raise RuntimeError("Paper entries require SIP signal bars; do not mix IEX-volume rankings.")
    if meta["adjustment"]!="split":
        raise RuntimeError("Use split-adjusted research bars to avoid spurious split momentum.")
    x=load_csv(path)
    expected=day_date(day or meta["requested_end"])
    if expected.isoformat()!=meta["requested_end"] or expected.isoformat()!=meta["last_date"]:
        raise RuntimeError("Dataset must end on the exact signal session; refresh data.")
    if meta["end_date_symbol_coverage"]<min_coverage:
        raise RuntimeError(f"Insufficient signal-date coverage ({meta['end_date_symbol_coverage']:.1%}); review manifest.")
    if meta.get("missing_entire_sessions"):
        raise RuntimeError("Dataset is missing entire expected exchange sessions.")
    if c.benchmark not in set(x.symbol):
        raise RuntimeError(f"Include benchmark {c.benchmark} in universe.")
    if (x.date==pd.Timestamp(expected)).sum()<5:
        raise RuntimeError("At least five symbols are required for rankings.")
    z=features(x,c)
    b=z[z.date==pd.Timestamp(expected)]
    return pd.DataFrame(signals(b,c),columns=CANDIDATE_COLS),z,meta

def rounded_price(x,up):
    # Entries only >= $5, US listed shares: use $0.01 ticks (conservative).
    return float(Decimal(str(x)).quantize(Decimal("0.01"),rounding=ROUND_CEILING if up else ROUND_FLOOR))

def quote_prices(q,now,max_age,max_spread):
    if not q: raise ValueError("missing_quote")
    bid,ask=num(q["bp"],"bid"),num(q["ap"],"ask")
    age=(now.astimezone(UTC)-parse_time(q["t"]).astimezone(UTC)).total_seconds()
    if not -2<=age<=max_age: raise ValueError("stale_quote")
    if not 0<bid<=ask: raise ValueError("invalid_quote")
    if (ask-bid)/((ask+bid)/2)>max_spread: raise ValueError("wide_spread")
    return bid,ask

def cid_for(day,symbol):
    return "ll2-"+str(day).replace("-","")+"-"+hashlib.sha256(symbol.encode()).hexdigest()[:12]

def plan_orders(candidates,quotes,assets,account,positions,orders,c,now,day,
                max_orders=1,max_age=30,max_spread=.005):
    """Pure planner: no side effects. Risk checks include broker cash and existing stops."""
    audit=audit_snapshot(positions,orders)
    if audit["blockers"]:
        raise RuntimeError("Paper entry halted: "+"; ".join(audit["blockers"]))
    if account.get("status")!="ACTIVE" or account.get("trading_blocked") or account.get("account_blocked") or account.get("trade_suspended_by_user"):
        raise RuntimeError("Paper account not active or trading blocked.")
    equity=min(num(account["equity"],"equity"),c.initial_equity)
    if equity<=0: raise RuntimeError("No allocated equity")
    gross_room=max(0,equity*c.gross_cap-audit["gross"])
    # Conservative: do not use margin buying power for long positions.
    cash=max(0,min(num(account["cash"],"cash"),num(account["buying_power"],"buying power"),gross_room))
    open_risk=audit["stop_risk"]
    held={p["symbol"] for p in positions}
    plans=[]; rejected=[]
    for r in candidates.to_dict("records"):
        s=r["symbol"]
        reason=None
        if len(plans)>=max_orders or len(plans)+len(held)>=c.max_positions: reason="position_or_run_limit"
        elif s in held: reason="already_held"
        elif r["side"]!=1: reason="paper_shorts_disabled"
        elif not assets.get(s,{}).get("tradable") or assets[s].get("status")!="active": reason="not_tradable"
        if reason: rejected.append({"symbol":s,"reason":reason}); continue
        try:
            bid,ask=quote_prices(quotes.get(s),now,max_age,max_spread)
            # Marketable limit bounds entry price, not the stop fill.
            entry=rounded_price(ask*(1+.0005),True)
            if abs(entry/r["signal_close"]-1)>c.gap_limit: raise ValueError("entry_gap_limit")
            raw=stop_for(entry,float(r["structural_stop"]),float(r["adr"]),1,c)
            if raw is None: raise ValueError("invalid_open_stop")
            stop=rounded_price(raw,False)
            if stop>=bid-.01 or (entry-stop)/entry>min(c.max_stop,c.adr_fraction*float(r["adr"]))+1e-12:
                raise ValueError("stop_invalid_after_tick_rounding")
            risk_budget=max(0,min(equity*c.risk_fraction,equity*c.portfolio_risk_cap-open_risk))
            qty=shares_for(equity,entry,stop,risk_budget,min(cash,gross_room),c)
            if qty<1: raise ValueError("risk_or_cash_limit")
            risk_per=entry-stop*(1-c.slippage_bps/10000)+(entry+stop*(1-c.slippage_bps/10000))*c.fee_bps/10000
            risk=qty*risk_per
            notional=qty*entry
            # OTO with stop (not stop-limit) to reduce nonexecution risk.
            order={"symbol":s,"qty":str(qty),"side":"buy","type":"limit",
                   "time_in_force":"gtc","limit_price":f"{entry:.2f}","order_class":"oto",
                   "stop_loss":{"stop_price":f"{stop:.2f}"},"extended_hours":False,
                   "client_order_id":cid_for(day,s)}
            plans.append({"symbol":s,"setup":r["setup"],"signal_date":str(day),"qty":qty,
                          "limit_price":entry,"stop_price":stop,"notional":notional,
                          "planned_risk":risk,"capital_cap":equity,
                          "quote_age_seconds":(now.astimezone(UTC)-parse_time(quotes[s]["t"]).astimezone(UTC)).total_seconds(),
                          "order":order})
            open_risk+=risk; cash-=notional; gross_room-=notional
        except (ValueError,KeyError,TypeError) as e:
            rejected.append({"symbol":s,"reason":str(e)})
    return plans,rejected,audit

def capture_context(api,cands,c,day,quote_feed,max_orders=1):
    now,actual_day=market_context(api)
    if actual_day!=day: raise RuntimeError("Signal date changed.")
    account=api.account(); positions=api.positions(); orders=api.orders()
    existing=audit_snapshot(positions,orders)
    if existing["blockers"]: raise RuntimeError("Paper entry halted: "+"; ".join(existing["blockers"]))
    # Skip already-submitted symbol/session, including terminal orders; never resubmit same intent.
    rows=[]; known=[]
    for r in cands.to_dict("records"):
        if r["side"]!=1: continue
        s=r["symbol"]; cid=cid_for(day,s)
        if api.order_by_client(cid) is not None: known.append({"symbol":s,"reason":"session_order_already_exists"})
        else: rows.append(r)
        # bounded work; rank ordering is retained
        if len(rows)>=40: break
    short_list=pd.DataFrame(rows,columns=CANDIDATE_COLS)
    assets={s:api.asset(s) for s in short_list.symbol}
    # Query quotes last; account/risk snapshot is still not atomic, so use dedicated account.
    live_now,live_day=market_context(api)
    if live_day!=day: raise RuntimeError("Signal day changed during planning.")
    quotes=api.quotes(short_list.symbol.tolist(),quote_feed) if len(short_list) else {}
    now=now_utc()
    plans,rejected,audit=plan_orders(short_list,quotes,assets,account,positions,orders,c,now,day,max_orders=max_orders)
    return plans,known+rejected,audit

def verify_stop_leg(order,expected):
    legs=order.get("legs") or []
    good=[]
    for leg in legs:
        if (leg.get("side")=="sell" and leg.get("type",leg.get("order_type"))=="stop" and
            leg.get("status") in ACTIVE_STOP and
            num(leg.get("qty",0),"leg quantity")-num(leg.get("filled_qty",0),"leg fill")==expected["qty"] and
            abs(num(leg.get("stop_price",0),"leg price")-expected["stop_price"])<.00001):
            good.append(leg)
    return len(good)==1

def submit_one(api,plan,wait_seconds=15):
    """Exactly one POST. If uncertain, query same id; no blind retry."""
    body=plan["order"]; cid=body["client_order_id"]
    prior=api.order_by_client(cid)
    if prior is not None: return {"state":"already_exists","client_order_id":cid,"status":prior.get("status")}
    try:
        order=api.submit(body)
    except Exception as e:
        # A timeout or HTTP error can occur after server acceptance.
        # Never resend, even when lookup returns 404.
        try: order=api.order_by_client(cid)
        except Exception: order=None
        if not order:
            return {"state":"submission_uncertain","client_order_id":cid,
                    "action":"Check paper dashboard/order by client ID; do not resubmit."}
    if not order or not order.get("id"):
        return {"state":"submission_uncertain","client_order_id":cid,"action":"Inspect paper dashboard."}
    oid=order["id"]; deadline=time.monotonic()+wait_seconds
    while True:
        try: order=api.order_by_id(oid,nested=True)
        except Exception:
            return {"state":"order_status_uncertain","client_order_id":cid,"order_id":oid,
                    "action":"Inspect paper dashboard before any more orders."}
        status=order.get("status"); filled=num(order.get("filled_qty",0),"filled_qty")
        if status=="filled" and verify_stop_leg(order,plan):
            return {"state":"filled_protected","client_order_id":cid,"order_id":oid,"filled_qty":filled}
        if status in TERMINAL and status!="filled": break
        if time.monotonic()>=deadline: break
        time.sleep(1)
    # GTC entries must not languish: attempt to cancel only observed zero-fill entry.
    # Any race/partial fill is escalated instead of placing potentially overlapping exits.
    if filled==0 and status not in TERMINAL:
        try:
            api.cancel(oid)
            for _ in range(5):
                order=api.order_by_id(oid,nested=True)
                filled=num(order.get("filled_qty",0),"filled_qty"); status=order.get("status")
                if status=="filled" and verify_stop_leg(order,plan):
                    return {"state":"filled_protected","client_order_id":cid,"order_id":oid,"filled_qty":filled}
                if status in TERMINAL: break
                time.sleep(.5)
        except Exception: pass
    if filled==0 and status in {"canceled","expired","rejected","done_for_day"}:
        return {"state":"unfilled_terminal","client_order_id":cid,"order_id":oid,"status":status}
    return {"state":"manual_attention_required","client_order_id":cid,"order_id":oid,
            "status":status,"filled_qty":filled,
            "action":"Inspect partial fills, active stops and/or remaining order immediately in paper dashboard. Do not send another order."}

def journal(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps({"timestamp":utc_iso(now_utc()),**obj},default=str,allow_nan=False)+"\n")
        f.flush()
        import os; os.fsync(f.fileno())

def run():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    u=sub.add_parser("universe",help="Save active tradable US exchange-listed asset snapshot")
    u.add_argument("--out",default="data/universe.txt")
    d=sub.add_parser("download",help="Download historical complete daily bars and manifest")
    d.add_argument("--symbols-file",required=True); d.add_argument("--start"); d.add_argument("--end",default="previous")
    d.add_argument("--lookback-days",type=int,default=365,help="Calendar days when --start is omitted")
    d.add_argument("--out",default="data/prices.csv"); d.add_argument("--feed",choices=["sip","iex"],default="sip")
    d.add_argument("--universe-kind",choices=["current_snapshot","fixed_research_sample","historical_static_list"],default="fixed_research_sample")
    d.add_argument("--benchmark",default="SPY"); d.add_argument("--adjustment",choices=["split","raw"],default="split")
    for name in ["scan","paper","audit"]:
        s=sub.add_parser(name)
        s.add_argument("--data",required=name!="audit")
        s.add_argument("--config",default="config.json")
        s.add_argument("--out",default=f"out/{name}")
        if name=="scan": s.add_argument("--date")
        if name=="paper":
            s.add_argument("--quote-feed",choices=["iex","sip"],default="iex")
            s.add_argument("--submit",action="store_true"); s.add_argument("--confirm")
            s.add_argument("--max-orders",type=int,default=1,choices=range(1,6))
    a=p.parse_args()
    if a.command=="universe":
        api=Alpaca(); assets=eligible_assets(api); symbols=validate_symbols([x["symbol"] for x in assets])
        path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text("\n".join(symbols)+"\n")
        atomic_json({"asof":utc_iso(now_utc()),"kind":"current_snapshot","count":len(symbols),"assets":assets},str(path)+".json")
        print(f"Saved {len(symbols)} present-day assets; this is NOT a point-in-time historical universe."); return
    if a.command=="download":
        api=Alpaca(); syms=validate_symbols(symbols_file(a.symbols_file)+[a.benchmark])
        end=previous_session(api) if a.end=="previous" else day_date(a.end)
        if a.lookback_days<100 and not a.start: raise ValueError("Lookback must allow indicator warmup.")
        start=day_date(a.start) if a.start else end-timedelta(days=a.lookback_days)
        calendar=[day_date(x["date"]) for x in api.calendar(start,end)]
        df=fetch_bars(api,syms,start,end,a.feed,a.adjustment)
        meta=save_dataset(df,a.out,syms,start,end,a.feed,a.adjustment,a.universe_kind,calendar)
        print(json.dumps({k:v for k,v in meta.items() if k not in ("requested_symbols","missing_end_date_symbols","missing_symbols")},indent=2)); return
    c=read_config(a.config); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.command=='paper' and (c.portfolio_risk_mode!="mark_to_stop" or c.relative_strength_mode!="off" or
                              c.ranking_mode!="momentum" or c.contraction_mode!="off" or c.regime_mode=="non_bearish"):
        raise RuntimeError('v0.4 experimental settings are backtest-only; restore baseline v4 settings for paper entry')
    if a.command=='paper' and c.trailing_mode!='none':
        raise RuntimeError('v0.3 trailing stops are backtest-only; paper entry requires trailing_mode=none')
    if a.command=="scan":
        candidates,_,m=candidates_from_dataset(a.data,c,a.date)
        atomic_csv(candidates,out/"watchlist.csv")
        atomic_json({"dataset_sha256":m["sha256"],"feed":m["feed"],"universe":m["universe_kind"],
                     "signal_date":m["requested_end"],"candidates":len(candidates)},out/"scan.json")
        print(f"{len(candidates)} research candidates; no orders sent."); return
    api=Alpaca()
    if a.command=="audit":
        audit=audit_snapshot(api.positions(),api.orders())
        if a.data:
            day=previous_session(api)
            _,z,_=candidates_from_dataset(a.data,c,day)
            bar=z[z.date==pd.Timestamp(day)].set_index("symbol")
            audit["exit_review"]=[]
            # Find daily EMA exit candidates; never cancel their stops automatically.
            for pos in audit["positions"]:
                s=pos["symbol"]
                if s not in bar.index: audit["exit_review"].append({"symbol":s,"reason":"missing_signal_bar"})
                elif pos["qty"]>0 and bar.loc[s,"close"]<bar.loc[s,f"ema{c.exit_ema}"]:
                    audit["exit_review"].append({"symbol":s,"reason":f"close_below_ema{c.exit_ema}"})
        atomic_json(audit,out/"audit.json")
        print(json.dumps(audit,indent=2)); return
    if a.submit and a.confirm!="PAPER_ONLY":
        raise RuntimeError("Explicit --confirm PAPER_ONLY is required for paper order submissions.")
    if not a.submit and a.confirm: raise ValueError("--confirm requires --submit")
    now,day=market_context(api)
    cands,_,m=candidates_from_dataset(a.data,c,day,require_sip=True)
    # A stable client ID and per-run exclusive lock prevent duplicate local concurrent submissions.
    # Use same output directory on all schedulers, plus a dedicated paper account.
    lock=out/"submit.lock"
    halt=out/"HALT.json"
    if a.submit and halt.exists():
        raise RuntimeError("HALT.json exists: reconcile the prior run in Alpaca before manually removing it.")
    if a.submit:
        try: fd=lock.open("x"); fd.write(utc_iso(now_utc())); fd.close()
        except FileExistsError: raise RuntimeError("Submit lock exists; inspect journal/dashboard before clearing it.")
    try:
        plans,rejected,audit=capture_context(api,cands,c,day,a.quote_feed,a.max_orders)
        atomic_json({"mode":"paper_submit" if a.submit else "preview","signal_date":str(day),"data_sha":m["sha256"],
                     "quote_feed":a.quote_feed,"plans":plans,"rejected":rejected,"account_risk":audit},out/"plan.json")
        print(json.dumps({"mode":"paper_submit" if a.submit else "preview","plans":plans,"rejected":rejected},indent=2))
        if not a.submit: return
        # Re-read account/orders and reprice each entry; no sequential use of stale snapshot.
        for _ in range(a.max_orders):
            live_plans,_,_=capture_context(api,cands,c,day,a.quote_feed,1)
            if not live_plans: break
            plan=live_plans[0]
            journal(out/"journal.jsonl",{"event":"intent","plan":plan})
            # Persist a fail-closed halt before sending a mutation. Only clear on verified success.
            atomic_json({"state":"submission_in_progress","client_order_id":plan["order"]["client_order_id"]},halt)
            result=submit_one(api,plan)
            journal(out/"journal.jsonl",{"event":"result",**result})
            print(json.dumps(result,indent=2))
            if result["state"]!="filled_protected":
                atomic_json(result,halt)
                raise RuntimeError("Paper run stopped for reconciliation; inspect result and journal.")
            halt.unlink(missing_ok=True)
    finally:
        # A process crash may leave the lock (fail-closed). A completed process
        # releases the lock; the journal and broker IDs preserve reconciliation.
        if a.submit: lock.unlink(missing_ok=True)

if __name__=="__main__": run()
