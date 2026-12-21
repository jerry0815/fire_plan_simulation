import sys; sys.path.insert(0,".")
import pandas as pd, numpy as np, itertools
from src.daily.data import load_returns
from src.daily.catalog import build_catalog
from src.daily.engine import Universe, FireParams
from src.daily.fire import run_rolling, summarize, load_cpi, monthly_starts, with_
from src.daily import policies as P
SAFE, YEARS, FIRST, LAST, TAG = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
budget=int(sys.argv[6]) if len(sys.argv)>6 else 500_000
rets,px=load_returns()
import os
rets["ndx3x"]-=float(os.environ.get("D_HAIRCUT","0"))/252
cat=build_catalog(rets,px)
u=Universe(rets,px,load_cpi())
starts=monthly_starts(FIRST,LAST)
cfgs={"D100":dict(pol_x=P.static(1)[0],pol_y=P.static(1)[1]),"Safe100":dict(pol_x=P.static(0)[0],pol_y=P.static(0)[1])}
for s in [0.1,0.2,0.3,0.4,0.5,0.75]: cfgs[f"Static{int(s*100)}"]=dict(pol_x=P.static(s)[0],pol_y=P.static(s)[1])
for f,m,cap,tp in itertools.product([20,25,30],[1.0,1.5,2.0],[0.5,0.75,1.0],[0.0,0.6,0.7]):
    cfgs[f"CPPI_F{f}_m{m}_cap{cap}_tipp{tp}"]=dict(cppi_floor=f,cppi_mult=m,cppi_cap=cap,tipp=tp)
out=[]
for M0 in [20,25,30,35,40,50,60]:
    base=FireParams(capital=M0*budget,budget=budget)
    for name,kw in cfgs.items():
        p=with_(base,**kw)
        df=run_rolling(u,cat["D_3x"],cat[SAFE],starts,YEARS,p)
        out.append(dict(M0=M0,policy=name,**summarize(df,p)))
pd.DataFrame(out).to_csv(f"docs/research/results/t1_{TAG}.csv",index=False)
print("done",TAG)
