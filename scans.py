"""The 41 StockScans (SOIC) scans re-implemented, plus the 7-NEW composite.

fidelity:
  "published" — thresholds as SOIC publishes them on stockscans.in/scans
  "partial"   — SOIC names the indicators/columns; thresholds are ours
  "ours"      — SOIC gives only a one-line description; the rule is our own reading
Change any threshold here; nothing else needs touching.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

S: list[dict] = []


def scan(cat: str, name: str, fidelity: str, rule: str, sort: str = "rs"):
    def deco(fn):
        S.append({"cat": cat, "name": name, "fidelity": fidelity, "rule": rule, "fn": fn, "sort": sort})
        return fn
    return deco


def stage2(F):  # Minervini trend template
    return ((F.close > F.sma50) & (F.sma50 > F.sma150) & (F.sma150 > F.sma200) & (F.sma200 > F.sma200_1m_ago)
            & (F.close >= 1.3 * F.lo52) & (F.off_high <= 25))


def up_trend_adx(F):
    return (F.adx14 > 25) & (F.pdi > F.ndi)


# ---------------------------------------------------------------- Technical (20)
@scan("Technical", "Long Term Breakout", "ours",
      "Close above the 26-week range high; that range ≤35% wide; volume ≥1.5× 20-day avg")
def _(F): return (F.close > F.range130_hi) & (F.range130_width <= 35) & (F.vol >= 1.5 * F.vol20)


@scan("Technical", "Highest Ever Monthly Volume", "published",
      "Month-to-date volume ≥ every previous month (up to 10y history)", "turnover_cr")
def _(F): return F.mo_vol_record


@scan("Technical", "Highest Ever Weekly Volume", "published",
      "This week's volume ≥ every previous week (up to 10y history)", "turnover_cr")
def _(F): return F.wk_vol_record


@scan("Technical", "Gap Up 4%", "published", "Latest session opened ≥4% above prior close", "gap_pct")
def _(F): return F.gap_pct >= 4


@scan("Technical", "Fresh 52-Week Highs (Recent Days)", "published",
      "New 52-week high within last 5 sessions and close within 3% of it")
def _(F): return (F.days_since_high <= 4) & (F.off_high <= 3)


@scan("Technical", "Early Volume Signs", "ours",
      "5-day avg volume ≥2× 50-day avg; 1-week return >0 and > Nifty 500")
def _(F): return (F.vol5 >= 2 * F.vol50) & (F.ret_1w > 0) & (F.ret_1w > F.b_ret_1w)


@scan("Technical", "Early Growth & Relative Strength", "published",
      "Q sales YoY >15%, Q PAT YoY >20%, ROCE >15%, Stage-2 uptrend, within 15% of 52w high, RSI >55, 3m alpha vs Nifty 500 >0")
def _(F): return ((F.sales_yoy > 15) & (F.np_yoy > 20) & (F.roce > 15) & stage2(F) & (F.off_high <= 15)
                  & (F.rsi14 > 55) & (F.alpha_3m > 0))


@scan("Technical", "4% Smart Money Entering", "published",
      "1-day gain ≥4%, price ≥₹50, volume ≥100,000", "ret_1d")
def _(F): return (F.ret_1d >= 4) & (F.close >= 50) & (F.vol >= 1e5)


@scan("Technical", "Movers & Shakers", "ours", "1-day move ≥5% on ≥1.5× 20-day avg volume", "ret_1d")
def _(F): return (F.ret_1d >= 5) & (F.vol >= 1.5 * F.vol20)


@scan("Technical", "Short Term Breakout", "ours",
      "Close above 20-day range high; that range ≤12% wide; volume ≥1.5× 20-day avg")
def _(F): return (F.close > F.range20_hi) & (F.range20_width <= 12) & (F.vol >= 1.5 * F.vol20)


@scan("Technical", "Volume Rocketing", "ours",
      "Today's volume ≥3× 50-day avg; 1-day return >0 and > Nifty 500", "ret_1d")
def _(F): return (F.vol >= 3 * F.vol50) & (F.ret_1d > 0) & (F.ret_1d > F.b_ret_1d)


@scan("Technical", "Weekly Trend Twist", "partial",
      "Weekly Volatility Stop (10, 2) flipped to uptrend this week")
def _(F): return F.vstop_w_flip


@scan("Technical", "Monthly Trend Twist", "partial",
      "Monthly Volatility Stop (10, 2) flipped to uptrend this month")
def _(F): return F.vstop_m_flip


@scan("Technical", "Early Stage 2", "partial",
      "10-week SMA crossed above 30-week SMA within last 4 weeks; 1-week return > Nifty 500")
def _(F): return (F.gx_10_30_weeks_ago <= 3) & (F.ret_1w > F.b_ret_1w)


@scan("Technical", "Bombed Out IPO", "ours", "Listed <2 years (<500 sessions) and ≥40% below 52w high", "off_high")
def _(F): return (F.bars < 500) & (F.off_high >= 40)


@scan("Technical", "Breakout Horizon", "ours", "Close above every close of the past 3 years (multi-year high)")
def _(F): return F.multi_year_high


@scan("Technical", "Cyclone", "partial",
      "Weekly VSTOP(10,2) up, RSI(14) >60, ADX(14) >25 with +DI > −DI")
def _(F): return F.vstop_w_up & (F.rsi14 > 60) & up_trend_adx(F)


@scan("Technical", "Turbo Surge", "partial",
      "Q sales & PAT YoY ≥20%, 3m return > Nifty 500, ADX >25 (+DI>−DI), RSI >55, weekly VSTOP up")
def _(F): return ((F.sales_yoy >= 20) & (F.np_yoy >= 20) & (F.alpha_3m > 0) & up_trend_adx(F)
                  & (F.rsi14 > 55) & F.vstop_w_up)


@scan("Technical", "Alpha Leaders", "ours",
      "6m return beats Nifty 500 by ≥15pp, 3m alpha >0, close > 50-DMA > 200-DMA")
def _(F): return (F.alpha_6m >= 15) & (F.alpha_3m > 0) & (F.close > F.sma50) & (F.sma50 > F.sma200)


@scan("Technical", "The Consolidators", "ours", "6-month return between −10% and +5%; 26-week range ≤30% wide")
def _(F): return (F.ret_6m >= -10) & (F.ret_6m <= 5) & (F.range130_width <= 30)


# ---------------------------------------------------------------- Fundamental (8)
@scan("Fundamental", "High Growth Early Phases", "published",
      "Last 2 quarters: sales YoY ≥15% and EPS YoY ≥20%; above 50 & 200-DMA; 3m alpha >0; RSI 50–70")
def _(F): return ((F.sales_yoy >= 15) & (F.sales_yoy_prev >= 15) & (F.eps_yoy >= 20) & (F.eps_yoy_prev >= 20)
                  & (F.close > F.sma50) & (F.close > F.sma200) & (F.alpha_3m > 0) & F.rsi14.between(50, 70))


@scan("Fundamental", "Techno Funda", "ours",
      "TTM EPS growth ≥20%, P/E ≤40, PEG (P/E ÷ 3y EPS CAGR) ≤1.5, ROCE ≥15%, above 200-DMA, RSI 50–70")
def _(F): return ((F.eps_ttm_g >= 20) & (F.pe <= 40) & (F.peg <= 1.5) & (F.roce >= 15) & (F.close > F.sma200)
                  & F.rsi14.between(50, 70))


@scan("Fundamental", "Super Growth Scan", "published",
      "Q EPS YoY >20%, sales YoY >15%, 3y EPS CAGR >15%, ROCE >15%, above 50 & 200-SMA, 12m return > Nifty 500, within 15% of 52w high")
def _(F): return ((F.eps_yoy > 20) & (F.sales_yoy > 15) & (F.eps_cagr3 > 15) & (F.roce > 15) & (F.close > F.sma50)
                  & (F.close > F.sma200) & (F.alpha_1y > 0) & (F.off_high <= 15))


@scan("Fundamental", "Heavy Capex Businesses", "published",
      "CWIP ≥15% of fixed assets, TTM revenue growth ≥15%, TTM profit growth ≥20%, ROCE ≥15%", "cwip_ratio")
def _(F): return (F.cwip_ratio >= 15) & (F.sales_ttm_g >= 15) & (F.np_ttm_g >= 20) & (F.roce >= 15)


@scan("Fundamental", "Driving Deleverage", "partial",
      "Borrowings down vs prior balance sheet, ROCE up YoY, TTM profit growth ≥10%, P/E ≤30")
def _(F): return (F.debt < F.debt_prev) & F.roce_up & (F.np_ttm_g >= 10) & (F.pe <= 30)


@scan("Fundamental", "Margin Mavericks", "partial",
      "OPM run-rate (last 4Q) > prior 4Q, borrowings down, TTM sales & profit growth >0, ROCE up")
def _(F): return ((F.opm_rr_delta > 0) & (F.debt <= F.debt_prev) & (F.sales_ttm_g > 0) & (F.np_ttm_g > 0)
                  & F.roce_up)


@scan("Fundamental", "Buoyant Growth", "partial",
      "5-day volume ≥1.5× 50-day avg, Q sales & PAT YoY >15%, within 10% of 52w high")
def _(F): return (F.vol5 >= 1.5 * F.vol50) & (F.sales_yoy > 15) & (F.np_yoy > 15) & (F.off_high <= 10)


@scan("Fundamental", "Explosive Growth", "partial",
      "Q EPS YoY ≥50% and sales YoY ≥30%, within 10% of 52w high", "eps_yoy")
def _(F): return (F.eps_yoy >= 50) & (F.sales_yoy >= 30) & (F.off_high <= 10)


# ---------------------------------------------------------------- Holdings (5)
@scan("Holdings", "Smart Money Moves", "partial",
      "FII and DII stakes both up last quarter (combined ≥0.5pp), within 15% of 52w high", "inst_d1q")
def _(F): return (F.fii_d1q > 0) & (F.dii_d1q > 0) & (F.inst_d1q >= 0.5) & (F.off_high <= 15)


@scan("Holdings", "Institutional Influx", "ours", "FII+DII stake up ≥1pp last quarter", "inst_d1q")
def _(F): return F.inst_d1q >= 1


@scan("Holdings", "Bulk Block Deals", "published",
      "Net buy in bulk/block deals (last 7 days) ≥0.5% of market cap", "deal_pct_mcap")
def _(F): return F.deal_pct_mcap >= 0.5


@scan("Holdings", "Insider Trading Buying", "ours",
      "Net open-market buying by promoters/directors/KMP, last 30 days", "insider_net_cr")
def _(F): return F.insider_net_cr > 0


@scan("Holdings", "Insider Trading Selling", "ours",
      "Net open-market selling by promoters/directors/KMP, last 30 days", "insider_net_cr")
def _(F): return F.insider_net_cr < 0


# ---------------------------------------------------------------- Relative performance (4)
@scan("Relative Performance", "Index Outperformance 3 Months", "published", "3m return − Nifty 500 3m ≥ 20pp", "alpha_3m")
def _(F): return F.alpha_3m >= 20


@scan("Relative Performance", "Index Outperformance 1 Year", "published", "1y return − Nifty 500 1y ≥ 60pp", "alpha_1y")
def _(F): return F.alpha_1y >= 60


@scan("Relative Performance", "Industry Outperformance 3 Months", "published",
      "3m return − equal-weight industry avg ≥ 20pp", "ind_alpha_3m")
def _(F): return F.ind_alpha_3m >= 20


@scan("Relative Performance", "Industry Outperformance 1 Year", "published",
      "1y return − equal-weight industry avg ≥ 60pp", "ind_alpha_1y")
def _(F): return F.ind_alpha_1y >= 60


# ---------------------------------------------------------------- Results tracker (4)
@scan("Results Tracker", "Margin Expansion", "ours",
      "Current-season quarter: OPM ≥ same quarter LY + 2pp and ≥ previous quarter; sales YoY >0", "opm_q")
def _(F): return F.q_current & (F.opm_q >= F.opm_q_ly + 2) & (F.opm_q >= F.opm_q_prev) & (F.sales_yoy > 0)


@scan("Results Tracker", "Strong Quarterly Growth", "ours",
      "Current-season quarter: PAT YoY ≥25%, sales YoY ≥15%, P/E ≤40", "np_yoy")
def _(F): return F.q_current & (F.np_yoy >= 25) & (F.sales_yoy >= 15) & (F.pe <= 40)


@scan("Results Tracker", "Result Calendar", "published", "Results board meeting within the next 14 days", "next_result_days")
def _(F): return F.next_result_days.between(0, 14)


@scan("Results Tracker", "Post Earnings Announcement Drift (PEAD)", "ours",
      "Results in last 10 sessions; first session after them gapped up ≥3%; still above that day's open", "result_gap")
def _(F): return (F.result_gap >= 3) & (F.close >= F.result_gap_open)


# ---------------------------------------------------------------- Ishmohit's own Screener.in screens
# Rules copied from his public screens; "partial" = one input is approximated (noted in the rule text).
ISH = "Ishmohit · Screener"


@scan(ISH, "SOIC – Improving OPMs", "partial",
      "Latest-quarter OPM > last FY OPM, last-year ROCE > 3y avg ROCE, ROE > 15%, MCap > ₹1,000 Cr (pledge = 0% not checked: not in data)", "roe")
def _(F): return (F.opm_q > F.opm_fy) & (F.roce_prev > F.roce_avg3) & (F.roe > 15) & (F.mcap_cr > 1000)


@scan(ISH, "Current Quarterly Growth Rates (Canslim/Trishul)", "published",
      "Q sales YoY > 15%, Q profit YoY > 20%, ROCE > 15%, MCap > ₹1,000 Cr, P/E < 30, latest-quarter OPM > last FY OPM", "np_yoy")
def _(F): return ((F.sales_yoy > 15) & (F.np_yoy > 20) & (F.roce > 15) & (F.mcap_cr > 1000) & (F.pe < 30)
                  & (F.opm_q > F.opm_fy))


@scan(ISH, "Tod Fod Growth", "published",
      "Latest-quarter PAT > ₹50 Cr (Screener reads his '> 50%' as ₹50 Cr), TTM sales growth > 20%, within 15% of 52w high, D/E < 0.7", "np_q")
def _(F): return (F.np_q > 50) & (F.sales_ttm_g > 20) & (F.off_high < 15) & (F.de < 0.7)


@scan(ISH, "Variant Perception (PEG < 2)", "partial",
      "TTM profit & sales growth > 15%, debt < last year, ROCE > last year, latest-quarter OPM > 5y avg OPM, promoter > 50%, PEG < 2 (PEG = P/E ÷ 3y EPS CAGR)", "peg")
def _(F): return ((F.np_ttm_g > 15) & (F.sales_ttm_g > 15) & (F.debt < F.debt_py) & (F.roce > F.roce_prev)
                  & (F.opm_q > F.opm_5y_avg) & (F.promoter > 50) & (F.peg < 2))


@scan(ISH, "CAPEX Screen 1", "published", "Capital work in progress > net block", "cwip_ratio")
def _(F): return F.cwip_gt_nb


@scan(ISH, "50% Growth in Gross Block", "partial",
      "Net block (proxy for gross block) > 1.5× last year, MCap > ₹1,000 Cr, ROCE > 15%", "fa_growth")
def _(F): return (F.fa_growth > 50) & (F.mcap_cr > 1000) & (F.roce > 15)


@scan(ISH, "FII+DII Lapping Up (1 year)", "published", "FII stake up > 3pp and DII stake up > 3pp over 4 quarters (since listing if newer)", "inst_d4q")
def _(F): return (F.fii_d4q > 3) & (F.dii_d4q > 3)


@scan(ISH, "Companies Giving Out Profits", "published",
      "Bonus/split-adjusted share count (net profit ÷ EPS) below 10 years ago, dividend payout > 20%", "div_payout")
def _(F): return F.shares_shrunk_10y & (F.div_payout > 20)


@scan(ISH, "Daily Price Movers", "published", "1-day return > 3%, MCap > ₹500 Cr, 1-week avg volume > 49,999, price > ₹50", "ret_1d")
def _(F): return (F.ret_1d > 3) & (F.mcap_cr > 500) & (F.vol5 > 49999) & (F.close > 50)


# ---------------------------------------------------------------- 7-NEW composite (your post)
NEW_CFG = {"n1_eps": 25, "n1_sales": 20, "n2_ttm": 20, "n3_near": 5, "n3_days": 10,
           "n4_shares": 2, "n4_ud": 1.2, "n5_rs": 80, "n6_4q": 1.0}


def new_flags(F: pd.DataFrame) -> pd.DataFrame:
    c = NEW_CFG
    out = pd.DataFrame(index=F.index)
    accel = F.eps_yoy_prev.isna() | (F.eps_yoy > F.eps_yoy_prev)
    out["N1"] = (F.eps_yoy >= c["n1_eps"]) & (F.sales_yoy >= c["n1_sales"]) & F.eps_record_q & accel
    out["N2"] = (F.eps_ttm_g >= c["n2_ttm"]) & F.ttm_record & (F.opm_rr_delta.isna() | (F.opm_rr_delta >= 0))
    out["N3"] = (F.off_high <= c["n3_near"]) | (F.days_since_high <= c["n3_days"])
    out["N4"] = (F.share_chg_4q.isna() | (F.share_chg_4q <= c["n4_shares"])) & (F.ud_vol >= c["n4_ud"])
    out["N5"] = F.rs >= c["n5_rs"]
    out["N6"] = (F.inst_d4q >= c["n6_4q"]) & (F.inst_d1q >= 0)
    out["NEW_score"] = out[["N1", "N2", "N3", "N4", "N5", "N6"]].sum(axis=1)
    return out
