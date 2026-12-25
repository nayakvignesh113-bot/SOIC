"""Daily run (Mon–Fri): data → features → 41 SOIC-style scans + market dashboard + 7-NEW scan → reports."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data_sources as ds
import nse_prices
import outcomes
from features import fund_features, price_features
from scans import NEW_CFG, S, new_flags

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
CFG = {
    "min_price": 10.0,
    "min_turnover_cr": 0.25,     # 50-day avg traded value floor for every scan
    "screener_delay_s": 2.5,
    "screener_max_fetch": int(os.environ.get("SCREENER_MAX_FETCH", "2500")),
    "time_budget_min": int(os.environ.get("TIME_BUDGET_MIN", "300")),
    "top_n_issue": 10,
    "dist_lookback": 25, "dist_drop": -0.2, "dist_max_ok": 4,
}
T0 = time.time()


def market_dashboard(n500, n50, etf, F) -> dict:
    c = n500["Close"]
    last, d50, d200 = float(c.iloc[-1]), float(c.iloc[-50:].mean()), float(c.iloc[-200:].mean())
    px = n50["Close"]
    vol = etf["Volume"].reindex(px.index)
    chg = px.pct_change() * 100
    dist = sum(1 for i in range(max(1, len(px) - CFG["dist_lookback"]), len(px))
               if chg.iloc[i] <= CFG["dist_drop"] and vol.iloc[i] > vol.iloc[i - 1])
    if last > d50 > d200 and dist <= CFG["dist_max_ok"]:
        status = "CONFIRMED UPTREND"
    elif last > d200:
        status = "UPTREND UNDER PRESSURE"
    else:
        status = "CORRECTION"
    return {
        "status": status, "pass": status == "CONFIRMED UPTREND", "n500": last, "n500_dma50": d50,
        "n500_dma200": d200, "dist_days": dist,
        "pct_above_50": float((F.close > F.sma50).mean() * 100),
        "pct_above_200": float((F.close > F.sma200).mean() * 100),
        "new_highs_wk": int((F.days_since_high <= 4).sum()),
        "new_lows_wk": int((F.close <= F.lo52 * 1.0).sum()),
        "adv_dec_wk": f"{int((F.ret_1w > 0).sum())}/{int((F.ret_1w < 0).sum())}",
    }


def industry_table(F: pd.DataFrame) -> pd.DataFrame:
    g = F[F.industry.fillna("") != ""].groupby("industry")
    t = pd.DataFrame({
        "stocks": g.size(),
        "ret_1m": g.ret_1m.mean(), "ret_3m": g.ret_3m.mean(), "ret_6m": g.ret_6m.mean(), "ret_1y": g.ret_1y.mean(),
        "breadth_50dma": g.apply(lambda x: (x.close > x.sma50).mean() * 100),
        "median_q_profit_yoy": g.np_yoy.median(),
    })
    t = t[t.stocks >= 3]
    t["trend_score"] = (0.4 * t.ret_3m.rank(pct=True) + 0.3 * t.ret_6m.rank(pct=True)
                        + 0.3 * t.breadth_50dma.rank(pct=True)) * 100
    return t.sort_values("trend_score", ascending=False).round(1)


def attach_nse_extras(F: pd.DataFrame, prices: dict, today: dt.date) -> None:
    for col in ("deal_pct_mcap", "insider_net_cr", "next_result_days", "result_gap", "result_gap_open"):
        F[col] = np.nan
    nse = ds.NSE()
    deals = ds.nse_deals(nse, today - dt.timedelta(days=7), today)
    if not deals.empty:
        deals["v"] = deals.qty * deals.price * np.where(deals.side.str.startswith("B"), 1, -1)
        net = deals.groupby("symbol").v.sum()
        F["deal_pct_mcap"] = (net.reindex(F.index) / (F.mcap_cr * 1e7) * 100)
    ins = ds.nse_insider(nse, today - dt.timedelta(days=30), today)
    if not ins.empty:
        F["insider_net_cr"] = ins.groupby("symbol").value.sum().reindex(F.index) / 1e7
    cal_next = ds.nse_results_calendar(nse, today, today + dt.timedelta(days=14))
    if not cal_next.empty:
        nxt = cal_next.groupby("symbol").date.min()
        F["next_result_days"] = nxt.reindex(F.index).map(lambda d: (d - today).days if pd.notna(d) else np.nan)
    cal_past = ds.nse_results_calendar(nse, today - dt.timedelta(days=16), today - dt.timedelta(days=1))
    if not cal_past.empty:
        for sym, d in cal_past.groupby("symbol").date.max().items():
            p = prices.get(sym)
            if p is None or sym not in F.index:
                continue
            after = p[p.index.date > d]
            if len(after) == 0 or len(after) > 10:
                continue
            i = p.index.get_loc(after.index[0])
            if i < 1:
                continue
            F.loc[sym, "result_gap"] = (p.Open.iloc[i] / p.Close.iloc[i - 1] - 1) * 100
            F.loc[sym, "result_gap_open"] = p.Open.iloc[i]


def fmtv(x, nd=1):
    if isinstance(x, (bool, np.bool_)):
        return "✓" if x else "·"
    try:
        return "–" if not np.isfinite(x) else f"{x:.{nd}f}"
    except TypeError:
        return str(x)


def main() -> None:
    today = dt.date.today()
    REPORTS.mkdir(exist_ok=True)
    uni = ds.load_universe()
    names = dict(zip(uni.SYMBOL, uni.NAME))
    print(f"Universe {len(uni)}")

    n500, n50, etf = ds.index_series("^CRSLDX"), ds.index_series("^NSEI"), ds.index_series("NIFTYBEES.NS")
    prices = ds.download_prices(list(uni.SYMBOL))
    prices["NIFTYBEES"], idx = etf, {"NIFTY 500": n500, "NIFTY 50": n50}
    nse_prices.fill(prices, idx)
    etf, n500, n50 = prices.pop("NIFTYBEES"), idx["NIFTY 500"], idx["NIFTY 50"]
    print(f"Priced {len(prices)} in {(time.time() - T0) / 60:.1f} min")
    if len(prices) < 0.6 * len(uni):
        ds.warn(f"Price data for only {len(prices)}/{len(uni)} symbols — Yahoo throttling or symbol changes.")

    rows = {}
    for s, d in prices.items():
        try:
            rows[s] = price_features(d, n500)
        except Exception as e:  # noqa: BLE001
            print("price feature fail", s, e, file=sys.stderr)
    F = pd.DataFrame.from_dict(rows, orient="index")
    F["rs"] = (F.rs_raw.rank(pct=True) * 98 + 1).round()
    liquid = F[(F.close >= CFG["min_price"]) & (F.turnover_cr >= CFG["min_turnover_cr"])].index.tolist()

    deadline = T0 + (CFG["time_budget_min"] - 25) * 60
    recs = ds.update_fundamentals(liquid, CFG["screener_delay_s"], CFG["screener_max_fetch"], deadline)
    fund = {}
    for s in F.index:
        if s in recs:
            try:
                fund[s] = fund_features(recs[s], F.at[s, "close"], today)
            except Exception as e:  # noqa: BLE001
                print("fund feature fail", s, e, file=sys.stderr)
    F = F.join(pd.DataFrame.from_dict(fund, orient="index"))
    for col in ("industry", "url", "q_label"):
        if col not in F:
            F[col] = ""
    F["industry"] = F.industry.fillna("")
    F["name"] = [names.get(s, s) for s in F.index]
    if len(liquid) and F.loc[liquid, "eps_yoy"].notna().mean() < 0.5:
        ds.warn("Fundamentals available for under half of liquid stocks — first run still building cache, or Screener blocked.")

    bc = n500["Close"]
    for k, lag in (("1d", 1), ("1w", 5), ("3m", 63), ("6m", 126), ("1y", 252)):
        F[f"b_ret_{k}"] = (float(bc.iloc[-1]) / float(bc.iloc[-lag - 1]) - 1) * 100
    for k in ("3m", "6m", "1y"):
        F[f"alpha_{k}"] = F[f"ret_{k}"] - F[f"b_ret_{k}"]
    grp = F[F.industry != ""].groupby("industry")
    for k in ("3m", "1y"):
        avg = grp[f"ret_{k}"].transform("mean")
        cnt = grp[f"ret_{k}"].transform("count")
        F[f"ind_alpha_{k}"] = (F[f"ret_{k}"] - avg).where(cnt >= 3)
    F["ind_rs_rank"] = grp.rs.rank(ascending=False, method="min")

    attach_nse_extras(F, prices, today)
    F = F.join(new_flags(F))

    mkt = market_dashboard(n500, n50, etf, F)
    inds = industry_table(F)
    U = F[(F.close >= CFG["min_price"]) & (F.turnover_cr >= CFG["min_turnover_cr"])]

    results: dict[str, pd.DataFrame] = {}
    for sc in S:
        try:
            m = sc["fn"](U).fillna(False).astype(bool)
        except Exception as e:  # noqa: BLE001
            ds.warn(f"Scan '{sc['name']}' failed: {e}")
            m = pd.Series(False, index=U.index)
        hit = U[m]
        key = sc["sort"] if sc["sort"] in hit else "rs"
        results[sc["name"]] = hit.sort_values(key, ascending=key in ("off_high", "next_result_days"))
    newlist = U[U.NEW_score >= 4].sort_values(["NEW_score", "rs"], ascending=False)

    # change since the previous run
    prev_p = REPORTS / "latest.json"
    prev = json.loads(prev_p.read_text()) if prev_p.exists() else {"scans": {}}
    cur = {k: sorted(v.index) for k, v in results.items()}
    cur["7-NEW"] = sorted(newlist.index)
    prev_p.write_text(json.dumps({"date": today.isoformat(), "market": mkt, "scans": cur}, indent=0, default=str))
    fresh = {k: sorted(set(v) - set(prev["scans"].get(k, []))) for k, v in cur.items()}
    first_run = not prev["scans"]

    # what earlier picks did next; a fault here must not cost the day's scan
    track_md: list[str] = []
    try:
        track_md = outcomes.markdown(outcomes.update(prices, S, NEW_CFG, CFG, cur, today.isoformat()))
    except Exception as e:  # noqa: BLE001
        ds.warn(f"Track record not updated: {e}")
    idx_day, px_days = n500.index[-1].date(), pd.Series([d.index[-1].date() for d in prices.values()])
    if idx_day != px_days.mode().iloc[0]:
        ds.warn(f"Nifty 500 is at {idx_day} but stocks are at {px_days.mode().iloc[0]}: relative strength and alpha are a day out.")

    mkt["warnings"] = " | ".join(ds.WARNINGS)

    # ---------------- excel
    cols_common = ["name", "industry", "close", "rs", "ret_1w", "ret_3m", "alpha_3m", "off_high", "mcap_cr", "pe",
                   "sales_yoy", "np_yoy", "eps_yoy", "roce", "inst_d1q", "NEW_score", "url"]
    xl = REPORTS / f"{today.isoformat()}.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        summ = pd.DataFrame([{"category": sc["cat"], "scan": sc["name"], "fidelity": sc["fidelity"], "rule": sc["rule"],
                              "matches": len(results[sc["name"]]),
                              "new_this_week": len(fresh[sc["name"]]) if not first_run else np.nan} for sc in S])
        summ.to_excel(w, sheet_name="Summary", index=False)
        pd.DataFrame([mkt]).T.rename(columns={0: "value"}).to_excel(w, sheet_name="Market")
        inds.to_excel(w, sheet_name="Industries")
        nl = newlist[["name", "industry", "NEW_score", "N1", "N2", "N3", "N4", "N5", "N6", "eps_yoy", "sales_yoy",
                      "eps_ttm_g", "opm_rr_delta", "off_high", "share_chg_4q", "ud_vol", "rs", "rs_line_high",
                      "ind_rs_rank", "inst_d4q", "inst_d1q", "url"]]
        nl.to_excel(w, sheet_name="7-NEW")
        used = set()
        for sc in S:
            nm = re.sub(r"[\[\]:*?/\\]", "", sc["name"])[:31]
            while nm in used:
                nm = nm[:29] + str(len(used))
            used.add(nm)
            h = results[sc["name"]]
            extra = [sc["sort"]] if sc["sort"] in h and sc["sort"] not in cols_common else []
            h[[c for c in cols_common + extra if c in h]].to_excel(w, sheet_name=nm)
        F.to_excel(w, sheet_name="All features")

    # ---------------- markdown / issue
    repo = os.environ.get("GITHUB_REPOSITORY", "nayakvignesh113-bot/SOIC")
    owner, name = repo.split("/")
    L = [f"# Stock scans — {today.isoformat()}", "",
         f"**Browse every scan:** https://{owner}.github.io/{name}/", ""]
    if ds.WARNINGS:
        L += ["> **⚠ DATA WARNINGS**", *[f"> - {x}" for x in ds.WARNINGS], ""]
    L += ["## Market", "",
          f"**{mkt['status']}** — Nifty 500 {mkt['n500']:.0f} (50-DMA {mkt['n500_dma50']:.0f}, 200-DMA {mkt['n500_dma200']:.0f}); "
          f"distribution days (25 sessions) {mkt['dist_days']}; above 50-DMA {mkt['pct_above_50']:.0f}% · above 200-DMA "
          f"{mkt['pct_above_200']:.0f}%; 52w highs in the last 5 sessions {mkt['new_highs_wk']} vs at 52w lows {mkt['new_lows_wk']}; "
          f"5-day adv/dec {mkt['adv_dec_wk']}.", ""]
    if not mkt["pass"]:
        L += ["New buys are low-odds until the market confirms an uptrend (3 of 4 stocks follow it).", ""]
    L += ["**Leading industries:** " + ", ".join(f"{i} ({r.ret_3m:+.0f}% 3m)" for i, r in inds.head(8).iterrows()),
          "", "**Lagging:** " + ", ".join(i for i in inds.tail(5).index if i not in set(inds.head(8).index)), ""]
    L += ["## 7-NEW scan (≥4 of 6; market = N7 above)", "",
          "| Stock | Industry | Score | N1 Q-EPS/Sales YoY | N2 TTM gr/ΔOPM | N3 off-high | N4 Δshares/U-D | N5 RS | N6 ΔInst 4Q/1Q |",
          "|---|---|---|---|---|---|---|---|---|"]
    t = lambda b: "✅" if b else "·"  # noqa: E731
    for s, r in newlist.head(25).iterrows():
        star = " 🆕" if (not first_run and s in fresh["7-NEW"]) else ""
        L.append(f"| [{s}]({r.url}){star} | {r.industry} | **{int(r.NEW_score)}** | {t(r.N1)} {fmtv(r.eps_yoy,0)}/{fmtv(r.sales_yoy,0)}% | "
                 f"{t(r.N2)} {fmtv(r.eps_ttm_g,0)}%/{fmtv(r.opm_rr_delta)}pp | {t(r.N3)} {fmtv(r.off_high)}% | "
                 f"{t(r.N4)} {fmtv(r.share_chg_4q)}%/{fmtv(r.ud_vol,2)} | {t(r.N5)} {fmtv(r.rs,0)} | "
                 f"{t(r.N6)} {fmtv(r.inst_d4q)}/{fmtv(r.inst_d1q)}pp |")
    L += ["", "_N3's catalyst half (new product / management / capacity) and N6's quality half (which funds) need a manual check._", ""]
    L += track_md
    L += ["## SOIC-style scans", "", "🆕 = new since the previous scan. Full lists and all metrics: the Excel file in `reports/`.", ""]
    cat = None
    for sc in S:
        if sc["cat"] != cat:
            cat = sc["cat"]
            L += [f"### {cat}", ""]
        h = results[sc["name"]]
        top = []
        for s in h.index[:CFG["top_n_issue"]]:
            top.append(s + (" 🆕" if not first_run and s in fresh[sc["name"]] else ""))
        nnew = "" if first_run else f", {len(fresh[sc['name']])} new"
        L.append(f"- **{sc['name']}** ({len(h)}{nnew}): {', '.join(top) or '—'}")
    L += ["", "Rules for every scan: Summary sheet of the Excel file (fidelity column says which thresholds are SOIC's "
          "published ones and which are reconstructions)."]
    md = "\n".join(L)
    (REPORTS / f"{today.isoformat()}.md").write_text(md)
    (ROOT / "issue_body.md").write_text(md[:64000])
    print(md)
    print(f"Done in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
