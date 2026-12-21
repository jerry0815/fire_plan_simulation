import sys; sys.path.insert(0,".")
import pandas as pd
from src.daily.data import load_returns
from src.daily.catalog import build_catalog
from src.daily.metrics import strat_returns, stats
rets,px=load_returns()
cat=build_catalog(rets,px)
rows={}
for k,W in cat.items():
    r=strat_returns(W,rets)
    a=stats(r,rets.cash,"1993-01-01"); b=stats(r,rets.cash,"2008-07-01")
    rows[k]=dict(CAGR=a["CAGR"],Sharpe=a["Sharpe"],MaxDD=a["MaxDD"],Vol=a["Vol"],Ulcer=a["Ulcer"],
                 CAGR08=b["CAGR"],Sharpe08=b["Sharpe"],MaxDD08=b["MaxDD"],y2008=a["y2008"],y2022=a["y2022"])
df=pd.DataFrame(rows).T
pd.set_option("display.width",200)
print(df.round(3).sort_values("Sharpe",ascending=False))
df.to_csv("docs/research/results/stats.csv")
