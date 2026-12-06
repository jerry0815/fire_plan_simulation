# Historical Returns Dataset

**This is a researched approximation for backtesting, not audited financial data.**

- `Global_Market_Return`: approximated from US large-cap total returns (a common
  simplification in toy FIRE backtesters, since a true MSCI ACWI series pre-1988
  doesn't exist and full global diversification data requires paid sources).
  Real global-diversified returns may differ, especially in decades where
  international equities notably over- or under-performed the US.
- `Inflation_Rate`: approximated from US CPI-U annual change. Taiwan's actual
  inflation history differs from this in most years; treat as a rough proxy.
- `Cash_Yield`: approximated from US 3-month T-bill annual yield, as a proxy for
  a cash-tent's holding yield.

Edit this file's data directly if you have a more precise dataset you trust more
(e.g. an actual MSCI ACWI total return series or Taiwan CPI series).

## `historical_returns_vt.csv` — VT-style global equity proxy

Same `Inflation_Rate` and `Cash_Yield` columns as above; only `Global_Market_Return` differs.
VT itself only exists since mid-2008, so the series is spliced (USD, total return, approximate):

- 1970–1987: MSCI World (gross) — developed markets only; ACWI did not exist yet.
- 1988–2008: MSCI ACWI (gross) — developed + emerging, close to VT's FTSE Global All Cap target.
- 2009–2024: VT total return (NAV basis).

Figures are recalled/researched approximations (spot-checked: MSCI World 1970 -1.98%, 1980 +27.72%;
ACWI 2022–2024 -17.96% / +22.81% / +18.02%). Verify against MSCI factsheets before relying on them.
Fees and the 30% US dividend withholding tax are NOT in these numbers — model them with the
`annual_return_drag` engine parameter (`run_required_capital.py` uses 0.7% for its `vt_net` case).
