import sys; sys.path.insert(0,".")
import pandas as pd, numpy as np
from src.daily.data import load_returns
from src.daily.catalog import build_catalog
from src.daily import strategies as S
from src.daily.metrics import strat_returns, stats
rets,px=load_returns(); cat=build_catalog(rets,px)
pd.set_option("display.width",250)
keep=["VT_bh","6040","A1_Dsig_SPX","VTATR_bond","GEM","Permanent","GoldenButterfly","AllWeather","GTAA4_10m",
      "SPXATR_bond","VTATR_bond+Gold20","A1+VTATR_bond","A1+GEM","VTATR_bond+Permanent","A1+VTATR_bond+GTAA4","TrendRP_VT_LTT_Gold","D_3x"]
R=pd.DataFrame({k:strat_returns(cat[k],rets) for k in keep}).loc["1993-01-01":]
cash=rets.cash.loc[R.index].fillna(0)
# (1) halves
def sh(r,c): e=r-c; return e.mean()/e.std()*np.sqrt(252)
h1=R.loc[:"2008-12-31"]; h2=R.loc["2009-01-01":]
half=pd.DataFrame({"Sharpe93_08":h1.apply(lambda s:sh(s,cash.loc[h1.index])),"Sharpe09_26":h2.apply(lambda s:sh(s,cash.loc[h2.index]))})
half["rank1"]=half.Sharpe93_08.rank(ascending=False); half["rank2"]=half.Sharpe09_26.rank(ascending=False)
print(half.round(3).sort_values("Sharpe09_26",ascending=False)); print("spearman",half.Sharpe93_08.corr(half.Sharpe09_26,method="spearman").round(3))
half.to_csv("docs/research/results/t2_halves.csv")
# (2) parameter perturbation
rows=[]
gate=S.gated_off(px,"itt")
for n in [150,200,250]:
    for k in [1.5,2.0,2.5,3.0]:
        sig=S.single_atr_signal(px.vt_tr,n=n,k=k)
        r=strat_returns(S.trend_with_bond_exit(sig,gate,"vt"),rets)
        a=stats(r,rets.cash,"1993-01-01"); b=stats(r,rets.cash,"2008-07-01")
        rows.append(dict(strategy="VTATR_bond",n=n,k=k,CAGR=a["CAGR"],Sharpe=a["Sharpe"],MaxDD=a["MaxDD"],Sharpe08=b["Sharpe"],MaxDD08=b["MaxDD"]))
for m in [6,8,10,12]:
    r=strat_returns(S.sma_trend_basket(px,{"spx":.25,"intl":.25,"ltt":.25,"gold":.25},months=m),rets)
    a=stats(r,rets.cash,"1993-01-01"); b=stats(r,rets.cash,"2008-07-01")
    rows.append(dict(strategy="GTAA4",n=m,k=np.nan,CAGR=a["CAGR"],Sharpe=a["Sharpe"],MaxDD=a["MaxDD"],Sharpe08=b["Sharpe"],MaxDD08=b["MaxDD"]))
for lag in [1,2,3,5]:
    d=S.d_signal(px); r=strat_returns(S.signal_switch(d,{"spx":1},{"cash":1},lag=lag),rets)
    a=stats(r,rets.cash,"1993-01-01")
    rows.append(dict(strategy="A1_lag",n=lag,k=np.nan,CAGR=a["CAGR"],Sharpe=a["Sharpe"],MaxDD=a["MaxDD"],Sharpe08=stats(r,rets.cash,"2008-07-01")["Sharpe"],MaxDD08=np.nan))
    sig=S.single_atr_signal(px.vt_tr); r=strat_returns(S.trend_with_bond_exit(sig,gate,"vt",lag=lag),rets)
    a=stats(r,rets.cash,"1993-01-01")
    rows.append(dict(strategy="VTATR_bond_lag",n=lag,k=np.nan,CAGR=a["CAGR"],Sharpe=a["Sharpe"],MaxDD=a["MaxDD"],Sharpe08=stats(r,rets.cash,"2008-07-01")["Sharpe"],MaxDD08=np.nan))
pert=pd.DataFrame(rows); print(pert.round(3).to_string()); pert.to_csv("docs/research/results/t2_perturb.csv",index=False)
# (3) stationary block bootstrap, 20y paths, 60x start, real withdrawal 1/60 (+ guardrail-free), 2000 paths
rng=np.random.default_rng(7); X=R.values; c=cash.values; T=len(X); L=252*20; P=2000; mean_block=252
infl=0.025/252
res={k:{"below23":0,"ends":[],"mdd":[],"cagr":[]} for k in keep}
for pth in range(P):
    idx=np.empty(L,int); i=0
    while i<L:
        s=rng.integers(0,T); bl=rng.geometric(1/mean_block)
        take=min(bl,L-i); idx[i:i+take]=(s+np.arange(take))%T; i+=take
    sub=X[idx]
    nav=np.cumprod(1+sub,axis=0)
    for j,k in enumerate(keep):
        # wealth with annual real withdrawal of 1/60 of start at each 252-day mark
        w=1.0; minw=1.0; peak=1.0; mdd=0.0; r=sub[:,j]
        for y in range(20):
            w-=1/60*(1+0.025)**y
            seg=np.cumprod(1+r[y*252:(y+1)*252])*w
            real=seg/((1+0.025)**(y+np.arange(1,253)/252))
            minw=min(minw,real.min()); w=seg[-1]
        res[k]["below23"]+=minw<2/3; res[k]["ends"].append(w/(1.025**20))
        dd=(nav[:,j]/np.maximum.accumulate(nav[:,j])-1).min(); res[k]["mdd"].append(dd)
        res[k]["cagr"].append(nav[-1,j]**(1/20)-1)
bs=pd.DataFrame({k:{"P(實質跌破2/3)":v["below23"]/P,"期末實質中位":np.median(v["ends"]),"期末實質P5":np.percentile(v["ends"],5),
                     "MaxDD中位":np.median(v["mdd"]),"MaxDD_P5":np.percentile(v["mdd"],5),"20y年化中位":np.median(v["cagr"]),"20y年化P5":np.percentile(v["cagr"],5)} for k,v in res.items()}).T
print(bs.round(3).sort_values("P(實質跌破2/3)").to_string()); bs.to_csv("docs/research/results/t2_bootstrap.csv")
