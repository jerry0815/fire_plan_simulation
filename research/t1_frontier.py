import pandas as pd, numpy as np, sys
pd.set_option("display.width",250); pd.set_option("display.max_rows",400)
main=sys.argv[1]; pre=sys.argv[2] if len(sys.argv)>2 else ""
d={t:pd.read_csv(f"docs/research/results/t1_{t}.csv").set_index(["M0","policy"]) for t in [main,pre+"all10",pre+"post08_10"]}
def ok(df,ddtol):
    return (df["P(兼職)"]==0)&(df["P(砍預算)"]<=0.05)&(df["P(實質跌破2/3)"]<=0.05)&(df["P(期末實質<起始)"]<=0.0 if True else True)&(df["最大回撤(最差)"]>=ddtol)
rows=[]
for M0 in sorted(d[main].index.get_level_values(0).unique()):
    for tol in [-0.25,-0.35,-0.45,-0.55,-0.70]:
        m=d[main].loc[M0]
        # for 10y sets don't require P(end<start)=0, use <=5%
        pas=ok(m,tol)
        for t in [pre+"all10",pre+"post08_10"]:
            o=d[t].loc[M0]
            pas&=(o["P(兼職)"]==0)&(o["P(砍預算)"]<=0.05)&(o["P(實質跌破2/3)"]<=0.05)&(o["最大回撤(最差)"]>=tol)
        c=m[pas]
        if len(c)==0: rows.append(dict(M0=M0,DD容忍=tol,policy="(none)")); continue
        best=c["期末實質中位(倍起始)"].idxmax(); b=m.loc[best]
        rows.append(dict(M0=M0,DD容忍=tol,policy=best,D比重=b["平均D比重"],中位=b["期末實質中位(倍起始)"],最差=b["期末實質最差(倍起始)"],
                         最低=b["實質最低(最差,倍起始)"],最大回撤=b["最大回撤(最差)"],砍=b["P(砍預算)"],
                         post08_10y中位=d[pre+"post08_10"].loc[(M0,best),"期末實質中位(倍起始)"],safe中位=m.loc["Safe100","期末實質中位(倍起始)"],D100中位=m.loc["D100","期末實質中位(倍起始)"]))
f=pd.DataFrame(rows); print(f.round(3).to_string(index=False)); f.to_csv(f"docs/research/results/frontier_{main}.csv",index=False)
