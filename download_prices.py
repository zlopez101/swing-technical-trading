"""Optional local research-data downloader; installs yfinance separately. No API keys."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tickers',required=True,help='Comma-separated symbols or path to a newline-separated text file.')
    p.add_argument('--start',required=True)
    p.add_argument('--end',required=True,help='Exclusive end date')
    p.add_argument('--out',default='prices.csv')
    a=p.parse_args()
    try: import yfinance as yf
    except ImportError: raise SystemExit('Install optional downloader: python -m pip install yfinance')
    file=Path(a.tickers)
    raw=file.read_text() if file.is_file() else a.tickers
    tickers=list(dict.fromkeys(t.strip().upper() for t in raw.replace(',','\n').splitlines() if t.strip()))
    if not tickers: raise SystemExit('No tickers')
    frames=[]; failed=[]
    for ticker in tickers:
        try:
            df=yf.Ticker(ticker).history(start=a.start,end=a.end,auto_adjust=True,actions=False)
            if df.empty: raise ValueError('empty response')
            df=df.reset_index().rename(columns=str.lower)
            df['date']=pd.to_datetime(df['date']).dt.tz_localize(None).dt.normalize()
            df['symbol']=ticker
            frames.append(df[['date','symbol','open','high','low','close','volume']])
        except Exception as e:
            print(f'{ticker}: {e}'); failed.append(ticker)
    if failed:
        raise SystemExit(f'Aborted rather than silently omit symbols with no data: {failed}')
    pd.concat(frames,ignore_index=True).to_csv(a.out,index=False)
    print(f'Wrote {a.out}; fixed-symbol samples have survivorship bias and adjusted prices are not executable historical quotes.')

if __name__=='__main__': main()
