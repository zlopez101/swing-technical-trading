"""Paper-only Alpaca REST client and validated historical data downloader.

No live brokerage URLs, no credentials in logs, no automatic POST retries.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import socket
import ssl
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo
import pandas as pd
import certifi

PAPER = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"
NY = ZoneInfo("America/New_York")
UTC = timezone.utc

class ApiError(RuntimeError):
    def __init__(self,status,path,message):
        self.status=status
        # Avoid logging arbitrary response bodies that could contain account data.
        super().__init__(f"Alpaca HTTP {status} for {path}: {message}")

def now_utc(): return datetime.now(UTC)
def utc_iso(x): return x.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00","Z")
def parse_time(x): return pd.Timestamp(x).to_pydatetime(warn=False)
def day_date(x): return date.fromisoformat(str(x))
def file_sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_csv(df,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(p)

def atomic_json(obj,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+"\n")
    tmp.replace(p)

def validate_symbols(symbols):
    s=sorted({str(x).strip().upper() for x in symbols if str(x).strip()})
    if not s or any(not re.fullmatch(r"[A-Z0-9.\-]{1,15}",x) for x in s):
        raise ValueError("Supply nonempty valid equity symbols")
    return s

def symbols_file(path):
    t=Path(path).read_text()
    return validate_symbols(x.strip() for line in t.splitlines() for x in line.split("#")[0].split(","))

def chunks(xs,n):
    for i in range(0,len(xs),n): yield xs[i:i+n]

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None

def tls_context():
    """Use verified HTTPS and supplement the default trust store on fresh Python installs.

    Respect explicitly configured CA file/directory (e.g. managed workstations).
    Never disable certificate or hostname checks.
    """
    context=ssl.create_default_context()
    if not (os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR")):
        context.load_verify_locations(cafile=certifi.where())
    return context

def network_failure_reason(error):
    # Only fixed diagnostic labels; raw proxy messages can contain sensitive URLs.
    reason=error.reason if isinstance(error,URLError) else error
    if isinstance(reason,ssl.SSLCertVerificationError):
        return "TLS certificate verification failed; inspect SSL_CERT_FILE/SSL_CERT_DIR and CA certificates"
    if isinstance(reason,ssl.SSLError):
        return "TLS handshake failed"
    if isinstance(reason,socket.gaierror):
        return "DNS resolution failed"
    if isinstance(reason,TimeoutError):
        return "connection timed out"
    if isinstance(reason,ConnectionError):
        return "connection refused, closed or reset"
    return "connection failed ("+type(reason).__name__+")"

class Alpaca:
    def __init__(self,key=None,secret=None,pace_seconds=.36,timeout=30):
        self.key=key or os.environ.get("APCA_API_KEY_ID")
        self.secret=secret or os.environ.get("APCA_API_SECRET_KEY")
        if not self.key or not self.secret:
            raise RuntimeError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY locally using your Alpaca paper keys.")
        self.pace=pace_seconds; self.timeout=timeout; self.last=0.
        self.opener=build_opener(NoRedirect(),HTTPSHandler(context=tls_context()))

    def _request(self,base,path,params=None,body=None,method="GET",not_found=False):
        if base not in (PAPER,DATA) or not path.startswith("/v2/"):
            raise ValueError("Only fixed Alpaca hosts and v2 endpoints allowed.")
        if method!="GET" and base!=PAPER:
            raise ValueError("Mutations allowed only on paper brokerage host.")
        url=base+path+("?" + urlencode(params) if params else "")
        payload=json.dumps(body).encode() if body is not None else None
        heads={"APCA-API-KEY-ID":self.key,"APCA-API-SECRET-KEY":self.secret,
               "Accept":"application/json","Content-Type":"application/json"}
        # Safe reads retry rate limits/transient errors; mutations are never retried.
        for attempt in range(5 if method=="GET" else 1):
            time.sleep(max(0,self.pace-(time.monotonic()-self.last)))
            self.last=time.monotonic()
            try:
                req=Request(url,headers=heads,data=payload,method=method)
                with self.opener.open(req,timeout=self.timeout) as r:
                    if r.geturl().split("/v2/")[0]!=base:
                        raise RuntimeError("Unexpected redirected Alpaca endpoint")
                    raw=r.read()
                    return json.loads(raw) if raw else None
            except HTTPError as e:
                if e.code==404 and not_found: return None
                if method=="GET" and (e.code==429 or 500<=e.code<600) and attempt<4:
                    delay=e.headers.get("Retry-After","")
                    time.sleep(min(60,float(delay)) if delay.isdigit() else min(30,2**attempt))
                    continue
                msg="Check paper credentials and feed entitlement" if e.code in (401,403) else "Check request/account status in Alpaca dashboard"
                raise ApiError(e.code,path,msg) from None
            except (URLError,TimeoutError,ssl.SSLError,ConnectionError,socket.gaierror) as e:
                cause=e.reason if isinstance(e,URLError) else e
                # A certificate trust failure will not resolve by retrying.
                if method=="GET" and attempt<4 and not isinstance(cause,ssl.SSLCertVerificationError):
                    time.sleep(2**attempt); continue
                hint="" if method=="GET" else "; do not retry order submission blindly."
                raise RuntimeError(f"Network failure for {path}: {network_failure_reason(e)}{hint}") from None
        raise RuntimeError("Read retries exhausted")

    def paper(self,path,params=None,body=None,method="GET",not_found=False):
        return self._request(PAPER,path,params,body,method,not_found)
    def data(self,path,params=None):
        return self._request(DATA,path,params)
    def account(self): return self.paper("/v2/account")
    def clock(self): return self.paper("/v2/clock")
    def calendar(self,start,end):
        return self.paper("/v2/calendar",{"start":str(start),"end":str(end)})
    def assets(self):
        return self.paper("/v2/assets",{"status":"active","asset_class":"us_equity"})
    def asset(self,symbol): return self.paper("/v2/assets/"+validate_symbols([symbol])[0])
    def positions(self): return self.paper("/v2/positions")
    def orders(self,status="open"):
        result=self.paper("/v2/orders",{"status":status,"limit":500,"nested":"false","direction":"desc"})
        if len(result)>=500:
            raise RuntimeError("Order pagination/limit reached; dedicated paper account required.")
        return result
    def order_by_client(self,cid):
        return self.paper("/v2/orders:by_client_order_id",{"client_order_id":cid},not_found=True)
    def order_by_id(self,oid,nested=True):
        if not re.fullmatch(r"[A-Za-z0-9\-]+",oid): raise ValueError("Invalid order ID")
        return self.paper("/v2/orders/"+oid,{"nested":str(nested).lower()})
    def submit(self,body):
        return self.paper("/v2/orders",body=body,method="POST")
    def cancel(self,oid):
        if not re.fullmatch(r"[A-Za-z0-9\-]+",oid): raise ValueError("Invalid order ID")
        return self.paper("/v2/orders/"+oid,method="DELETE")
    def quotes(self,symbols,feed="iex"):
        if feed not in ("iex","sip"): raise ValueError("Explicit real-time quote feed required")
        q={}
        for batch in chunks(validate_symbols(symbols),100):
            p=self.data("/v2/stocks/quotes/latest",{"symbols":",".join(batch),"feed":feed})
            q.update(p.get("quotes",{}))
        return q

def eligible_assets(api):
    # Present-day screening universe: not a historical security master.
    allowed={"NYSE","NASDAQ","AMEX","ARCA","BATS","NYSEARCA","NYSEAMERICAN","CBOE","IEX"}
    assets=api.assets()
    return [a for a in assets if a.get("tradable") and a.get("status")=="active" and
            a.get("class",a.get("asset_class"))=="us_equity" and a.get("exchange") in allowed and
            re.fullmatch(r"[A-Z0-9.\-]{1,15}",str(a.get("symbol","")))]

def previous_session(api,now=None):
    now=now or now_utc()
    d=now.astimezone(NY).date()
    cal=api.calendar(d-timedelta(days=14),d)
    earlier=[day_date(x["date"]) for x in cal if day_date(x["date"])<d]
    if not earlier: raise RuntimeError("Could not determine previous trading session.")
    return max(earlier)

def historical_bounds(start,end,now=None):
    """Inclusive local NY dates; require full prior day and 15m delay."""
    start,end=day_date(start),day_date(end)
    if end<start: raise ValueError("End must be >= start")
    start_dt=datetime.combine(start,datetime.min.time(),NY)
    end_dt=datetime.combine(end+timedelta(days=1),datetime.min.time(),NY)-timedelta(seconds=1)
    if end_dt.astimezone(UTC)>=(now or now_utc())-timedelta(minutes=16):
        raise ValueError("End must be a fully completed NY calendar day, at least 16 minutes old.")
    return utc_iso(start_dt),utc_iso(end_dt)

def fetch_bars(api,symbols,start,end,feed="sip",adjustment="split",batch_size=100):
    """Explicit source and complete pagination, normalized to daily OHLCV."""
    if feed not in ("sip","iex"): raise ValueError("Use explicit SIP or IEX feed")
    if adjustment not in ("raw","split"): raise ValueError("Use raw or split adjustment")
    if not 1<=batch_size<=100: raise ValueError("batch_size 1..100")
    syms=validate_symbols(symbols); start_ts,end_ts=historical_bounds(start,end)
    rows=[]
    for batch in chunks(syms,batch_size):
        query={"symbols":",".join(batch),"timeframe":"1Day","start":start_ts,"end":end_ts,
               "limit":10000,"feed":feed,"adjustment":adjustment,"sort":"asc",
               "asof":str(end)}
        seen=set()
        while True:
            result=api.data("/v2/stocks/bars",query)
            bars=result.get("bars") or {}
            if not isinstance(bars,dict): raise RuntimeError("Unexpected bars response")
            for symbol,series in bars.items():
                if symbol not in batch: raise RuntimeError("Unexpected returned ticker")
                for b in series:
                    ts=pd.Timestamp(b["t"])
                    d=ts.tz_convert(NY).date()
                    if not day_date(start)<=d<=day_date(end): raise RuntimeError("Bar outside requested dates")
                    rows.append((str(d),symbol,b["o"],b["h"],b["l"],b["c"],b["v"],b.get("vw"),b.get("n")))
            token=result.get("next_page_token")
            if not token: break
            if token in seen: raise RuntimeError("Repeated pagination token")
            seen.add(token); query={**query,"page_token":token}
    df=pd.DataFrame(rows,columns=["date","symbol","open","high","low","close","volume","bar_vwap","trade_count"])
    if df.empty: raise RuntimeError("No bars returned; check feed and symbols")
    if df.duplicated(["date","symbol"]).any(): raise RuntimeError("Duplicate bars returned")
    return df.sort_values(["symbol","date"]).reset_index(drop=True)

def save_dataset(df,path,symbols,start,end,feed,adjustment,universe_kind,calendar_dates=None):
    path=Path(path)
    from luk_lab import load_csv
    atomic_csv(df,path)
    # Validate shape, prices and duplicates with the same backtest loader.
    validated=load_csv(path)
    symbols=validate_symbols(symbols)
    observed=set(validated.symbol)
    dates=set(validated.date.dt.date)
    end=day_date(end); end_observed=set(validated.loc[validated.date.dt.date==end,"symbol"])
    m={"provider":"Alpaca Market Data v2","feed":feed,"adjustment":adjustment,
       "timeframe":"1Day","downloaded_at":utc_iso(now_utc()),"requested_start":str(start),
       "requested_end":str(end),"universe_kind":universe_kind,"requested_symbols":symbols,
       "observed_symbols":len(observed),"missing_symbols":sorted(set(symbols)-observed),
       "last_date":str(max(dates)),"end_date_symbol_coverage":len(end_observed)/len(symbols),
       "missing_end_date_symbols":sorted(set(symbols)-end_observed),"rows":len(df),
       "sha256":file_sha(path)}
    if calendar_dates is not None:
        m["expected_trading_sessions"]=len(calendar_dates)
        m["missing_entire_sessions"]=sorted(str(d) for d in set(calendar_dates)-dates)
    atomic_json(m,str(path)+".json")
    return m

def verify_dataset(path):
    meta=json.loads(Path(str(path)+".json").read_text())
    if meta.get("provider")!="Alpaca Market Data v2" or meta.get("sha256")!=file_sha(path):
        raise RuntimeError("Dataset provenance/hash mismatch.")
    return meta
