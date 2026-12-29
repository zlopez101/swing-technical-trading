"""Ex-post research diagnostics; never used by signals or portfolio sizing."""
from __future__ import annotations
import numpy as np
import pandas as pd


def trade_contributions(trades, initial_equity):
    """Leave-one-trade-out arithmetic, NOT a counterfactual portfolio replay."""
    t=trades.copy()
    if not t.empty:
        t=t.sort_values("pnl",ascending=False,kind="stable").reset_index(drop=True)
    profit=float(t.loc[t.pnl>0,"pnl"].sum())
    loss=float(-t.loc[t.pnl<0,"pnl"].sum())
    net=float(t.pnl.sum())
    t["gross_profit_share"]=np.where(t.pnl>0,t.pnl/profit if profit else np.nan,0.)
    t["portfolio_return_contribution"]=t.pnl/initial_equity
    t["return_without_trade"]=(net-t.pnl)/initial_equity
    remaining_profit=profit-t.pnl.clip(lower=0)
    remaining_loss=loss+t.pnl.clip(upper=0)
    t["profit_factor_without_trade"]=remaining_profit/remaining_loss.where(remaining_loss>1e-12)
    winners=t[t.pnl>0]
    top=float(winners.pnl.iloc[0]) if len(winners) else 0.
    top3=float(winners.pnl.head(3).sum())
    return t,dict(gross_profit=profit,gross_loss=loss,net_trade_pnl=net,
        largest_winner_symbol=str(winners.symbol.iloc[0]) if len(winners) else None,
        largest_winner_pnl=top if len(winners) else None,
        top1_gross_profit_share=top/profit if profit else None,
        top3_gross_profit_share=top3/profit if profit else None,
        return_without_largest_winner=(net-top)/initial_equity if len(winners) else None,
        profit_factor_without_largest_winner=(profit-top)/loss if loss>0 and len(winners) else None,
        expectancy_without_largest_winner_r=float(t.r_multiple.iloc[1:].mean()) if len(winners) and len(t)>1 else None)


def block_bootstrap(curve,trades,initial_equity,block_sessions=20,reps=2000,seed=42):
    """Circular moving-block bootstrap of session returns and exit-day R clusters.

    Not a portfolio re-simulation or a prediction interval. Preserves within-block
    daily dependence and same-session exit clustering; long trades/dependence
    spanning block boundaries are imperfectly represented.
    """
    n=len(curve)
    result=dict(bootstrap_sessions=n,bootstrap_block_sessions=block_sessions,
                bootstrap_reps=reps,bootstrap_seed=seed,bootstrap_expectancy_reps=0,
                bootstrap_return_low=None,bootstrap_return_high=None,
                bootstrap_expectancy_r_low=None,bootstrap_expectancy_r_high=None)
    if n<2*block_sessions: return result
    equity=curve.equity.to_numpy(dtype=float)
    prior=np.r_[initial_equity,equity[:-1]]
    if (prior<=0).any() or (equity<=0).any(): return result
    log_returns=np.log(equity/prior)
    exits=trades.groupby("exit_date").r_multiple.agg(["sum","count"])
    exits.index=pd.to_datetime(exits.index)
    exit_daily=exits.reindex(pd.to_datetime(curve.date)).fillna(0)
    rsum=exit_daily["sum"].to_numpy(); counts=exit_daily["count"].to_numpy()
    rng=np.random.default_rng(seed); returns=[]; expectancies=[]
    # Chunk replicates so memory remains bounded for longer evaluation windows.
    blocks=(n+block_sessions-1)//block_sessions
    for i in range(0,reps,100):
        k=min(100,reps-i)
        starts=rng.integers(0,n,size=(k,blocks,1))
        idx=((starts+np.arange(block_sessions))%n).reshape(k,-1)[:,:n]
        returns.extend(np.expm1(log_returns[idx].sum(axis=1)))
        count=counts[idx].sum(axis=1)
        total=rsum[idx].sum(axis=1)
        expectancies.extend(total[count>0]/count[count>0])
    result["bootstrap_return_low"],result["bootstrap_return_high"]=map(float,np.quantile(returns,[.025,.975]))
    result["bootstrap_expectancy_reps"]=len(expectancies)
    if expectancies:
        result["bootstrap_expectancy_r_low"],result["bootstrap_expectancy_r_high"]=map(float,np.quantile(expectancies,[.025,.975]))
    return result
