import json
import ssl
import socket
from urllib.error import URLError
import tempfile
import unittest
from datetime import datetime,timezone,date,timedelta
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd

from alpaca_adapter import Alpaca, DATA, NY, tls_context, fetch_bars, historical_bounds, save_dataset, verify_dataset
from alpaca_workflow import (audit_snapshot, candidates_from_dataset, cid_for, plan_orders,
                            quote_prices, submit_one)
from luk_lab import Config

def bar(t="2025-01-02T05:00:00Z"):
    return {"t":t,"o":100,"h":103,"l":98,"c":101,"v":1000000,"vw":100.5,"n":4000}

class FakeData:
    def __init__(self,repeat=False):
        self.calls=[]; self.repeat=repeat
    def data(self,path,params):
        self.calls.append((path,dict(params)))
        if "page_token" not in params:
            return {"bars":{"AAA":[bar()]},"next_page_token":"next"}
        return {"bars":{"BBB":[bar()]},"next_page_token":"next" if self.repeat else None}

class DataTests(unittest.TestCase):
    def test_pagination_dates_and_feeds(self):
        f=FakeData()
        x=fetch_bars(f,["AAA","BBB"],"2025-01-02","2025-01-02")
        self.assertEqual(len(x),2)
        self.assertEqual(x.date.unique().tolist(),["2025-01-02"])
        self.assertEqual(f.calls[0][1]["feed"],"sip")
        self.assertEqual(f.calls[1][1]["page_token"],"next")
        self.assertEqual(f.calls[0][1]["adjustment"],"split")
    def test_repeated_page_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError,"Repeated pagination"):
            fetch_bars(FakeData(True),["AAA","BBB"],"2025-01-02","2025-01-02")
    def test_full_day_only(self):
        with self.assertRaises(ValueError):
            historical_bounds("2025-01-02","2025-01-02",datetime(2025,1,2,21,tzinfo=timezone.utc))
    def test_manifest_tampering(self):
        x=fetch_bars(FakeData(),["AAA","BBB"],"2025-01-02","2025-01-02")
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"prices.csv"
            m=save_dataset(x,path,["AAA","BBB"],"2025-01-02","2025-01-02","sip","split","fixed_research_sample",[date(2025,1,2)])
            self.assertEqual(m["end_date_symbol_coverage"],1)
            self.assertEqual(verify_dataset(path)["feed"],"sip")
            path.write_text(path.read_text()+"\n")
            with self.assertRaisesRegex(RuntimeError,"hash"):
                verify_dataset(path)
    def test_dataset_scan_integration(self):
        from luk_lab import features,load_csv
        dates=pd.bdate_range("2024-05-01",periods=100)
        symbols=["SPY","AAA","BBB","CCC","DDD","EEE"]
        rows=[]
        for i,s in enumerate(symbols):
            for j,d in enumerate(dates):
                px=50+j*(.1+i*.02)
                rows.append((str(d.date()),s,px,px*1.02,px*.98,px,4000000 if j==99 else 1000000,px*.999,1000))
        x=pd.DataFrame(rows,columns=["date","symbol","open","high","low","close","volume","bar_vwap","trade_count"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"prices.csv"
            m=save_dataset(x,path,symbols,dates[0].date(),dates[-1].date(),"sip","split","fixed_research_sample",dates.date)
            sig,z,meta=candidates_from_dataset(path,Config(),dates[-1].date(),require_sip=True)
            self.assertEqual(meta["feed"],"sip")
            self.assertEqual(z.date.max(),dates[-1])
            anchors=z[z.anchor_event]
            self.assertTrue(len(anchors)>0)
            self.assertAlmostEqual(anchors.iloc[0].avwap,anchors.iloc[0].bar_vwap)
            with self.assertRaisesRegex(RuntimeError,"exact signal session"):
                candidates_from_dataset(path,Config(),dates[-2].date())
    def test_tls_verifies_certificates_and_hostnames(self):
        with patch.dict("os.environ",{},clear=True):
            context=tls_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode,ssl.CERT_REQUIRED)
        self.assertGreater(len(context.get_ca_certs()),0)

    def test_tls_failure_is_diagnostic_and_not_retried(self):
        a=Alpaca("dummy","dummy",pace_seconds=0)
        a.opener=Mock()
        a.opener.open.side_effect=URLError(ssl.SSLCertVerificationError("test"))
        with self.assertRaisesRegex(RuntimeError,"TLS certificate verification failed"):
            a.calendar("2022-01-01","2022-12-31")
        self.assertEqual(a.opener.open.call_count,1)

    def test_dns_read_retries_and_mutation_does_not(self):
        a=Alpaca("dummy","dummy",pace_seconds=0)
        a.opener=Mock()
        a.opener.open.side_effect=URLError(socket.gaierror("test"))
        with patch("alpaca_adapter.time.sleep"):
            with self.assertRaisesRegex(RuntimeError,"DNS resolution failed"):
                a.calendar("2022-01-01","2022-12-31")
            self.assertEqual(a.opener.open.call_count,5)
            a.opener.reset_mock()
            with self.assertRaisesRegex(RuntimeError,"do not retry order submission"):
                a.paper("/v2/orders",body={},method="POST")
            self.assertEqual(a.opener.open.call_count,1)

    def test_no_live_or_data_mutations(self):
        a=Alpaca("dummy","dummy")
        with self.assertRaises(ValueError):
            a._request("https://api.alpaca.markets","/v2/orders",method="POST")
        with self.assertRaises(ValueError):
            a._request(DATA,"/v2/orders",method="POST")

class PlanTests(unittest.TestCase):
    def setUp(self):
        self.c=Config()
        self.now=datetime(2025,1,3,14,40,tzinfo=timezone.utc)
        self.day=date(2025,1,2)
        self.cands=pd.DataFrame([{"symbol":"AAA","side":1,"score":.9,"setup":"long_pullback",
                                 "signal_close":100,"structural_stop":98,"adr":.08}])
        self.quotes={"AAA":{"bp":99.99,"ap":100.01,"t":"2025-01-03T14:39:55Z"}}
        self.account={"status":"ACTIVE","equity":"100000","cash":"100000","buying_power":"200000"}
        self.assets={"AAA":{"tradable":True,"status":"active"}}
    def plan(self,positions=None,orders=None):
        return plan_orders(self.cands,self.quotes,self.assets,self.account,positions or [],orders or [],self.c,self.now,self.day)
    def test_risk_and_order_body(self):
        plans,_,_=self.plan()
        self.assertEqual(len(plans),1)
        p=plans[0]
        self.assertLessEqual(p["planned_risk"],60)
        self.assertLessEqual(p["notional"],7000)
        self.assertEqual(p["capital_cap"],20000)
        self.assertEqual(p["order"]["order_class"],"oto")
        self.assertEqual(p["order"]["side"],"buy")
        self.assertEqual(p["order"]["client_order_id"],cid_for(self.day,"AAA"))
    def test_stale_quote_fails(self):
        self.quotes["AAA"]["t"]="2025-01-03T14:38:55Z"
        plans,rej,_=self.plan()
        self.assertEqual(plans,[])
        self.assertEqual(rej[0]["reason"],"stale_quote")
    def test_short_disabled(self):
        self.cands.loc[0,"side"]=-1
        self.assertEqual(self.plan()[1][0]["reason"],"paper_shorts_disabled")
    def test_pending_order_blocks(self):
        with self.assertRaisesRegex(RuntimeError,"working/unrecognized"):
            self.plan(orders=[{"symbol":"BBB","side":"buy","type":"limit","status":"new"}])
    def test_unprotected_holding_blocks(self):
        holding={"symbol":"BBB","qty":"10","current_price":"100","market_value":"1000","side":"long"}
        with self.assertRaisesRegex(RuntimeError,"protective stop"):
            self.plan(positions=[holding])
    def test_existing_exposure_and_risk(self):
        h={"symbol":"BBB","qty":"150","current_price":"100","market_value":"15000","side":"long"}
        o={"symbol":"BBB","side":"sell","type":"stop","status":"new","qty":"150","filled_qty":"0","stop_price":"99"}
        p,_,a=self.plan([h],[o])
        self.assertEqual(a["stop_risk"],150)
        self.assertLessEqual(p[0]["notional"],5000)
        self.assertLessEqual(p[0]["planned_risk"],60)
    def test_no_resubmission_after_timeout(self):
        api=Mock()
        api.order_by_client.side_effect=[None,None]
        api.submit.side_effect=TimeoutError()
        result=submit_one(api,self.plan()[0][0],wait_seconds=0)
        self.assertEqual(result["state"],"submission_uncertain")
        self.assertEqual(api.submit.call_count,1)
    def test_filled_and_protected(self):
        plan=self.plan()[0][0]
        api=Mock()
        api.order_by_client.return_value=None
        api.submit.return_value={"id":"abc"}
        api.order_by_id.return_value={"id":"abc","status":"filled","filled_qty":str(plan["qty"]),
            "legs":[{"side":"sell","type":"stop","status":"new","qty":str(plan["qty"]),"filled_qty":"0","stop_price":str(plan["stop_price"])}]}
        self.assertEqual(submit_one(api,plan,0)["state"],"filled_protected")
    def test_partial_fill_alert_no_cancel(self):
        plan=self.plan()[0][0]
        api=Mock()
        api.order_by_client.return_value=None
        api.submit.return_value={"id":"abc"}
        api.order_by_id.return_value={"id":"abc","status":"partially_filled","filled_qty":"1","legs":[]}
        result=submit_one(api,plan,0)
        self.assertEqual(result["state"],"manual_attention_required")
        api.cancel.assert_not_called()
if __name__=="__main__": unittest.main()
