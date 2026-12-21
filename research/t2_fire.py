import sys; sys.path.insert(0,".")
import pandas as pd, numpy as np, time
from src.daily.data import load_returns
from src.daily.catalog import build_catalog
from src.daily.engine import Universe, FireParams
from src.daily.fire import run_rolling, summarize, load_cpi, monthly_starts, with_
rets,px=load_returns(); cat=build_catalog(rets,px)
u=Universe(rets,px,load_cpi())
starts=monthly_starts("1993-01-01","2006-12-01")
out=[]
t0=time.time()
for budget in [500_000,1_000_000]:
    p=FireParams(capital=30_000_000,budget=budget)
    for k,W in cat.items():
        if k in ("cash","C_3x"): continue
        ss=starts if k!="GTAA5_10m" else [s for s in starts if s.year>=1997]
        df=run_rolling(u,W,None,ss,20,p)
        out.append(dict(strategy=k,budget=budget,n=len(df),**summarize(df,p)))
print(time.time()-t0)
res=pd.DataFrame(out)
res.to_csv("docs/research/results/topic2_fire.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
cols=["strategy","budget","P(砍預算)","P(兼職)","P(實質跌破2/3)","最大回撤(最差)","實質最低(最差,倍起始)","期末實質中位(倍起始)","期末實質最差(倍起始)","累計稅中位(萬)"]
print(res[cols].round(3).sort_values(["budget","P(實質跌破2/3)","期末實質中位(倍起始)"],ascending=[True,True,False]).to_string())
