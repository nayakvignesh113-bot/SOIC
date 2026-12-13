"""Per-stock feature table from prices + cached Screener fundamentals."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

import indicators as ind
from data_sources import clean_label, expected_quarter, quarter_end


def _row(tbl: dict | None, *names: str) -> np.ndarray | None:
    if not tbl:
        return None
    for n in names:
        for k, v in tbl["rows"].items():
            if k.lower().startswith(n.lower()):
                return np.array([np.nan if x is None else x for x in v], dtype=float)
    return None


def _g(a: float, b: float) -> float:
    """growth % ; undefined when base <= 0."""
    if not (np.isfinite(a) and np.isfinite(b)) or b <= 0:
        return np.nan
    return (a / b - 1) * 100


def _at(a: np.ndarray | None, i: int) -> float:
    if a is None or len(a) < abs(i):
        return np.nan
    return float(a[i])


def price_features(d: pd.DataFrame, bench: pd.DataFrame) -> dict:
    c, h, v = d["Close"], d["High"], d["Volume"].fillna(0)
    n = len(c)
    f: dict = {"bars": n, "close": float(c.iloc[-1]), "open": float(d["Open"].iloc[-1]),
               "prev_close": float(c.iloc[-2]) if n > 1 else np.nan}
    for k, lag in (("1d", 1), ("1w", 5), ("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)):
        f["ret_" + k] = ind.ret(c, lag)
    f["gap_pct"] = (f["open"] / f["prev_close"] - 1) * 100 if n > 1 else np.nan
    hi = h.iloc[-252:]
    f["hi52"] = float(hi.max())
    f["lo52"] = float(d["Low"].iloc[-252:].min())
    f["off_high"] = (1 - f["close"] / f["hi52"]) * 100
    f["days_since_high"] = int(len(hi) - 1 - np.where(hi.values >= hi.max())[0][-1])
    for p in (20, 50, 150, 200):
        f[f"sma{p}"] = float(c.iloc[-p:].mean()) if n >= p else np.nan
    f["sma200_1m_ago"] = float(c.iloc[-221:-21].mean()) if n >= 221 else np.nan
    f["rsi14"] = float(ind.rsi(c).iloc[-1]) if n > 30 else np.nan
    if n > 40:
        a, p_, m_ = ind.adx(d)
        f["adx14"], f["pdi"], f["ndi"] = float(a.iloc[-1]), float(p_.iloc[-1]), float(m_.iloc[-1])
    else:
        f["adx14"] = f["pdi"] = f["ndi"] = np.nan
    f["vol"] = float(v.iloc[-1])
    f["vol20"] = float(v.iloc[-21:-1].mean()) if n > 21 else np.nan
    f["vol50"] = float(v.iloc[-51:-1].mean()) if n > 51 else np.nan
    f["vol5"] = float(v.iloc[-5:].mean())
    f["turnover_cr"] = float((c * v).iloc[-50:].mean() / 1e7)
    # consolidation ranges (excluding today)
    for k, lag in (("20", 20), ("130", 130)):
        if n > lag + 1:
            w = d.iloc[-lag - 1:-1]
            f[f"range{k}_hi"] = float(w["High"].max())
            f[f"range{k}_width"] = (float(w["High"].max()) / float(w["Low"].min()) - 1) * 100
        else:
            f[f"range{k}_hi"] = f[f"range{k}_width"] = np.nan
    # multi-year high: close above every close from 3y ago up to a week ago
    f["multi_year_high"] = bool(n >= 750 and f["close"] > float(c.iloc[-756:-5].max()))
    # weekly / monthly
    wk, mo = ind.resample(d, "W-FRI"), ind.resample(d, "ME")
    _, wup = ind.vstop(wk, 10, 2.0)
    f["vstop_w_up"] = bool(wup[-1]) if len(wup) else False
    f["vstop_w_flip"] = ind.flips_up_within(wup, 1) if len(wk) > 12 else False
    _, mup = ind.vstop(mo, 10, 2.0)
    f["vstop_m_up"] = bool(mup[-1]) if len(mup) else False
    f["vstop_m_flip"] = ind.flips_up_within(mup, 1) if len(mo) > 12 else False
    s10, s30 = wk["Close"].rolling(10).mean(), wk["Close"].rolling(30).mean()
    above = (s10 > s30).values
    f["gx_10_30_weeks_ago"] = np.nan
    if len(above) > 31 and above[-1]:
        flips = np.where(~above[:-1] & above[1:])[0]
        if len(flips):
            f["gx_10_30_weeks_ago"] = int(len(above) - 2 - flips[-1])
    f["wk_vol_record"] = bool(len(wk) > 52 and wk["Volume"].iloc[-1] >= wk["Volume"].iloc[:-1].max())
    f["mo_vol_record"] = bool(len(mo) > 12 and mo["Volume"].iloc[-1] >= mo["Volume"].iloc[:-1].max())
    # IBD-style RS raw, up/down volume, RS line high vs Nifty 500
    rets, wts = [], []
    for lag, wgt in ((63, 2), (126, 1), (189, 1), (252, 1)):
        if n > lag:
            rets.append(ind.ret(c, lag) * wgt)
            wts.append(wgt)
    f["rs_raw"] = sum(rets) / sum(wts) if wts else np.nan
    ch, vv = c.diff().iloc[-50:], v.iloc[-50:]
    dn = vv[ch < 0].sum()
    f["ud_vol"] = float(vv[ch > 0].sum() / dn) if dn > 0 else np.nan
    b = bench["Close"].reindex(c.index).ffill()
    rsl = (c / b).dropna().iloc[-252:]
    f["rs_line_high"] = bool(len(rsl) > 20 and rsl.iloc[-1] >= rsl.max() * 0.999)
    return f


def fund_features(rec: dict, close: float, today: dt.date) -> dict:
    for k in ("q", "pl", "bs", "ratios", "shp"):
        if rec.get(k):
            rec[k]["cols"] = [clean_label(c_) for c_ in rec[k]["cols"]]
    q, pl, bs, ra, shp = rec.get("q"), rec.get("pl"), rec.get("bs"), rec.get("ratios"), rec.get("shp")
    sales, opm = _row(q, "Sales", "Revenue"), _row(q, "OPM", "Financing Margin")
    np_, eps = _row(q, "Net Profit"), _row(q, "EPS")
    f: dict = {"industry": rec.get("industry", ""), "sector": rec.get("sector", ""), "url": rec.get("url", "")}
    f["q_label"] = q["cols"][-1] if q else ""
    qe = quarter_end(f["q_label"]) if f["q_label"] else None
    f["q_current"] = bool(qe and qe >= expected_quarter(today))
    for nm, a in (("sales", sales), ("np", np_), ("eps", eps)):
        f[f"{nm}_yoy"] = _g(_at(a, -1), _at(a, -5))
        f[f"{nm}_yoy_prev"] = _g(_at(a, -2), _at(a, -6))
        f[f"{nm}_qoq"] = _g(_at(a, -1), _at(a, -2))
        if a is not None and len(a) >= 8:
            f[f"{nm}_ttm"] = float(np.nansum(a[-4:]))
            f[f"{nm}_ttm_g"] = _g(f[f"{nm}_ttm"], float(np.nansum(a[-8:-4])))
        else:
            f[f"{nm}_ttm"] = f[f"{nm}_ttm_g"] = np.nan
    e = eps if eps is not None else np.array([])
    f["eps_record_q"] = bool(len(e) >= 5 and np.isfinite(e[-1]) and e[-1] > np.nanmax(e[:-1]))
    ttm = pd.Series(e).rolling(4).sum().dropna().values if len(e) >= 4 else np.array([])
    f["ttm_record"] = bool(len(ttm) >= 2 and ttm[-1] > np.max(ttm[:-1]))
    f["opm_q"], f["opm_q_ly"], f["opm_q_prev"] = _at(opm, -1), _at(opm, -5), _at(opm, -2)
    if opm is not None and np.isfinite(opm[-8:]).sum() >= 8:
        f["opm_rr_delta"] = float(np.nanmean(opm[-4:]) - np.nanmean(opm[-8:-4]))
        f["opm_structural"] = bool(min(opm[-1], opm[-2]) >= np.nanmean(opm[-8:-4]))
    else:
        f["opm_rr_delta"], f["opm_structural"] = np.nan, False
    # annual
    a_eps, a_opm = _row(pl, "EPS"), _row(pl, "OPM", "Financing Margin")
    cols = pl["cols"] if pl else []
    fy_idx = [i for i, c_ in enumerate(cols) if not c_.upper().startswith("TTM")]
    if a_eps is not None and len(fy_idx) >= 4:
        e_now, e_3 = a_eps[fy_idx[-1]], a_eps[fy_idx[-4]]
        f["eps_cagr3"] = ((e_now / e_3) ** (1 / 3) - 1) * 100 if e_now > 0 and e_3 > 0 else np.nan
    else:
        f["eps_cagr3"] = np.nan
    f["opm_fy"] = a_opm[fy_idx[-1]] if a_opm is not None and fy_idx else np.nan
    f["opm_fy_prev"] = a_opm[fy_idx[-2]] if a_opm is not None and len(fy_idx) >= 2 else np.nan
    borr, cwip, fa = _row(bs, "Borrowings"), _row(bs, "CWIP"), _row(bs, "Fixed Assets")
    f["debt"], f["debt_prev"] = _at(borr, -1), _at(borr, -2)
    f["cwip_ratio"] = _at(cwip, -1) / _at(fa, -1) * 100 if _at(fa, -1) and _at(fa, -1) > 0 else np.nan
    roce = _row(ra, "ROCE")
    top_roce = rec.get("top", {}).get("ROCE")
    f["roce"] = float(top_roce) if top_roce is not None else _at(roce, -1)
    f["roce_prev"] = _at(roce, -2)
    f["roce_up"] = bool(_at(roce, -1) > _at(roce, -2))
    # valuation from live price
    shares = f["np_ttm"] * 1e7 / f["eps_ttm"] if np.isfinite(f["eps_ttm"]) and abs(f["eps_ttm"]) > 0.1 else np.nan
    mc = rec.get("top", {}).get("Market Cap")
    f["mcap_cr"] = shares * close / 1e7 if np.isfinite(shares) and shares > 0 else (mc if mc else np.nan)
    f["pe"] = close / f["eps_ttm"] if np.isfinite(f["eps_ttm"]) and f["eps_ttm"] > 0 else np.nan
    f["peg"] = f["pe"] / f["eps_cagr3"] if np.isfinite(f["eps_cagr3"]) and f["eps_cagr3"] > 0 else np.nan
    # share count drift over 4 quarters
    if np_ is not None and eps is not None and len(eps) >= 5:
        sh = np.where(np.abs(eps) >= 0.5, np_ * 1e7 / np.where(eps == 0, np.nan, eps), np.nan)
        f["share_chg_4q"] = _g(sh[-1], sh[-5])
    else:
        f["share_chg_4q"] = np.nan
    # shareholding
    fii, dii = _row(shp, "FII"), _row(shp, "DII")
    prom, holders = _row(shp, "Promoter"), _row(shp, "No. of Shareholders")
    z = lambda a: np.nan_to_num(a) if a is not None else 0  # noqa: E731
    inst = z(fii) + z(dii) if (fii is not None or dii is not None) else None
    f["fii_d1q"] = _at(fii, -1) - _at(fii, -2)
    f["dii_d1q"] = _at(dii, -1) - _at(dii, -2)
    f["inst"] = _at(inst, -1)
    f["inst_d1q"] = _at(inst, -1) - _at(inst, -2)
    f["inst_d4q"] = _at(inst, -1) - _at(inst, -5)
    f["promoter"] = _at(prom, -1)
    f["holders_chg_4q"] = _g(_at(holders, -1), _at(holders, -5))
    # ---- fields for Ishmohit's Screener screens ----
    top = rec.get("top", {}) or {}
    eqc0, res0 = _row(bs, "Equity Capital"), _row(bs, "Reserves")
    nw0 = (_at(eqc0, -1) + _at(res0, -1)) if eqc0 is not None and res0 is not None else np.nan
    f["roe"] = float(top["ROE"]) if top.get("ROE") is not None else (
        f["np_ttm"] / nw0 * 100 if np.isfinite(nw0) and nw0 > 0 and np.isfinite(f["np_ttm"]) else np.nan)
    f["np_q"] = _at(np_, -1)
    a_opm_all = a_opm
    ttm_i = [i for i, c_ in enumerate(cols) if c_.upper().startswith("TTM")]
    f["opm_ttm"] = a_opm_all[ttm_i[0]] if a_opm_all is not None and ttm_i else f["opm_fy"]
    fy_opm = [a_opm_all[i] for i in fy_idx] if a_opm_all is not None else []
    f["opm_5y_avg"] = float(np.nanmean(fy_opm[-5:])) if len(fy_opm) >= 3 else np.nan
    if roce is not None and np.isfinite(roce[-3:]).sum() >= 3:
        f["roce_avg3"] = float(np.nanmean(roce[-3:]))
    else:
        f["roce_avg3"] = np.nan
    bcols = bs["cols"] if bs else []
    mar = [i for i, c_ in enumerate(bcols) if c_.startswith("Mar")]
    eqc, res = _row(bs, "Equity Capital"), _row(bs, "Reserves")
    if borr is not None and eqc is not None and res is not None:
        nw = eqc[-1] + res[-1]
        f["de"] = borr[-1] / nw if nw > 0 else np.nan
        f["debt_py"] = borr[mar[-2]] if len(mar) >= 2 else np.nan
    else:
        f["de"] = f["debt_py"] = np.nan
    a_np = _row(pl, "Net Profit")
    f["shares_shrunk_10y"] = False
    if a_np is not None and a_eps is not None and len(fy_idx) >= 11:
        i_now, i_10 = fy_idx[-1], fy_idx[-11]
        if a_eps[i_now] > 0 and a_eps[i_10] > 0 and a_np[i_now] > 0 and a_np[i_10] > 0:
            f["shares_shrunk_10y"] = bool(a_np[i_now] / a_eps[i_now] < a_np[i_10] / a_eps[i_10] * 0.995)
    fa_m = [fa[i] for i in mar] if fa is not None else []
    f["fa_growth"] = _g(fa_m[-1], fa_m[-2]) if len(fa_m) >= 2 else np.nan
    f["cwip_gt_nb"] = bool(cwip is not None and fa is not None and _at(cwip, -1) > _at(fa, -1))
    pay = _row(pl, "Dividend Payout")
    f["div_payout"] = pay[fy_idx[-1]] if pay is not None and fy_idx else np.nan
    def d1y(a):  # change over 4 quarters, or since the first available quarter for recent listings
        if a is None or len(a) < 2:
            return np.nan
        return float(a[-1] - (a[-5] if len(a) >= 5 else a[0]))
    f["fii_d4q"], f["dii_d4q"] = d1y(fii), d1y(dii)
    return f
