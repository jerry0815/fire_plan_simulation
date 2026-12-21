"""Named strategy catalog (weights already lagged)."""
from __future__ import annotations

from . import strategies as S


def build_catalog(rets, px, extended=True) -> dict:
    idx = rets.index
    d = S.d_signal(px)
    c = S.d_signal(px, use_stop=False)
    vt_sig = S.single_atr_signal(px.vt_tr)
    spx_sig = S.single_atr_signal(px.spx_tr)
    gate_itt = S.gated_off(px, "itt")
    cat = {
        "D_3x": S.signal_switch(d, {"ndx3x": 1}, {"cash": 1}, lag=1),
        "C_3x": S.signal_switch(c, {"ndx3x": 1}, {"cash": 1}, lag=1),
        "A1_Dsig_SPX": S.signal_switch(d, {"spx": 1}, {"cash": 1}, lag=2),
        "A2_Dsig_NDX": S.signal_switch(d, {"ndx": 1}, {"cash": 1}, lag=2),
        "VTATR_bond": S.trend_with_bond_exit(vt_sig, gate_itt, "vt"),
        "VTATR_cash": S.signal_switch(vt_sig, {"vt": 1}, {"cash": 1}, lag=2),
        "GEM": S.gem(px),
        "VT_bh": S.static_mix(idx, {"vt": 1}),
        "6040": S.static_mix(idx, {"vt": 0.6, "agg": 0.4}),
        "cash": S.static_mix(idx, {"cash": 1}),
    }
    if not extended:
        return cat
    gate_gold = S.momentum_gate(px.gold_tr, 126)
    # --- static diversified ----------------------------------------------------------
    cat["Permanent"] = S.static_mix(idx, {"spx": .25, "ltt": .25, "gold": .25, "cash": .25})
    cat["GoldenButterfly"] = S.static_mix(idx, {"vt": .4, "ltt": .2, "stt": .2, "gold": .2})
    cat["AllWeather"] = S.static_mix(idx, {"vt": .30, "ltt": .40, "itt": .15, "gold": .15})
    cat["VT70_Gold15_ITT15"] = S.static_mix(idx, {"vt": .7, "gold": .15, "itt": .15})
    cat["RiskParity_VT_LTT_Gold"] = S.inverse_vol(px, rets, ["vt", "ltt", "gold"])
    # --- trend / momentum -------------------------------------------------------------
    cat["GTAA4_10m"] = S.sma_trend_basket(px, {"spx": .25, "intl": .25, "ltt": .25, "gold": .25})
    cat["GTAA5_10m"] = S.sma_trend_basket(px, {"spx": .2, "intl": .2, "itt": .2, "gold": .2, "reit": .2})
    cat["TrendRP_VT_LTT_Gold"] = S.inverse_vol(px, rets, ["vt", "ltt", "gold"], trend_months=10)
    cat["VolTgt10_VT"] = S.vol_target(rets, "vt", 0.10)
    cat["VolTgt12_SPX"] = S.vol_target(rets, "spx", 0.12)
    cat["VTATR_VolTgt12"] = S.vol_target(rets, "vt", 0.12, sig=vt_sig.shift(1).fillna(False).astype(bool))
    # VT trend, exit -> bond if bond momentum>0, else gold if gold momentum>0, else cash
    w = S._w(idx)
    w["vt"] = vt_sig.astype(float)
    w["itt"] = (~vt_sig & gate_itt).astype(float)
    w["gold"] = (~vt_sig & ~gate_itt & gate_gold).astype(float)
    w["cash"] = 1 - w[["vt", "itt", "gold"]].sum(axis=1)
    cat["VTATR_bond_gold"] = S._lag(w, 2)
    cat["SPXATR_bond"] = S.trend_with_bond_exit(spx_sig, gate_itt, "spx")
    # --- combos ---------------------------------------------------------------------
    cat["A1+VTATR_bond"] = S.blend([(.5, cat["A1_Dsig_SPX"]), (.5, cat["VTATR_bond"])])
    cat["A1+GEM"] = S.blend([(.5, cat["A1_Dsig_SPX"]), (.5, cat["GEM"])])
    cat["VTATR_bond+Gold20"] = S.blend([(.8, cat["VTATR_bond"]), (.2, S.static_mix(idx, {"gold": 1}))])
    cat["A1+VTATR_bond+GTAA4"] = S.blend([(1/3, cat["A1_Dsig_SPX"]), (1/3, cat["VTATR_bond"]), (1/3, cat["GTAA4_10m"])])
    cat["VTATR_bond+Permanent"] = S.blend([(.5, cat["VTATR_bond"]), (.5, cat["Permanent"])])
    cat["D20_ITT80"] = S.blend([(.2, cat["D_3x"]), (.8, S.trend_with_bond_exit(~vt_sig | True, gate_itt, "itt"))])
    return cat
