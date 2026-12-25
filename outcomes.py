"""Track record: what each scan's picks did next.

One signal = a stock entering a scan (not seen in it for the last REENTRY sessions).
Entry   = the first open after the report came out, the first price you could have paid. Reports up
          to 24 Dec 2026 used prices a session old, so for those it is two sessions after the prices scanned.
Exit    = the close after 5, 21, 63 and 126 sessions, counting the entry day as the first.
Judged against every other stock the scans could have picked that day (same price and
liquidity floor), over the same days. The excess is after COST_PCT for buying and selling.

Rules are fixed here, before the results are known. Finished outcomes are stored and never
recalculated. A scan whose rule changes starts a new record.

  data/track/signals.csv    every signal with its outcomes
  data/track/state.json     sessions already logged, and when each stock was last in each scan
  reports/outcomes.json     summary the dashboard reads
Run by run.py every day. `python outcomes.py` refreshes it alone, without a scan.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import data_sources as ds

ROOT = Path(__file__).resolve().parent
TRACK = ROOT / "data" / "track"
REPORTS = ROOT / "reports"
HORIZONS = (5, 21, 63, 126)
MAIN_H = 21             # horizon shown first
REENTRY = 21            # sessions out of a scan before a return counts as a new signal
COST_PCT = 0.5          # assumed cost of buying and selling: STT, stamp duty, spread
MIN_SIGNALS = 30        # no verdict on fewer finished signals than this
MIN_BLOCKS = 8          # nor on fewer separate stretches of time, each one horizon long
FDR = 0.10              # share of false alarms accepted across all scans at one horizon
CLIP = (-100.0, 300.0)  # a bad price tick must not decide a scan's average
LOST_AFTER = 10         # sessions past the due date with no price before a signal is called lost
COLS = ["scan", "rule_id", "symbol", "session", "known", "entry", "status"] + [
    f"{k}{h}" for h in HORIZONS for k in ("ret", "avg", "med")]


# ------------------------------------------------------------------ rules
def rule_ids(scans: list[dict], new_rule: str, floor: str) -> dict[str, str]:
    """Changes when a scan's wording, code or liquidity floor changes."""
    h = lambda s: hashlib.sha1(re.sub(r"\s+", " ", s + floor).encode()).hexdigest()[:8]  # noqa: E731
    out = {s["name"]: h(s["rule"] + inspect.getsource(s["fn"])) for s in scans}
    out["7-NEW"] = h(new_rule)
    return out


# ------------------------------------------------------------------ prices
class Market:
    """Prices of the last ~2 years as date × stock tables."""

    def __init__(self, prices: dict[str, pd.DataFrame], min_price: float, min_turnover_cr: float, keep: int = 520):
        col = lambda c: pd.DataFrame({s: d[c].iloc[-keep:] for s, d in prices.items()}).sort_index()  # noqa: E731
        close = col("Close")
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        # a session is a day most stocks traded: drops stray bars and half-loaded days
        usual = close.notna().sum(axis=1).rolling(60, min_periods=1).median()
        ok = (close.notna().sum(axis=1) >= 0.5 * usual).to_numpy()
        self.close = close[ok]
        self.days = self.close.index
        self._pos = {f"{d:%Y-%m-%d}": i for i, d in enumerate(self.days)}
        for name in ("Open", "High", "Low", "Volume"):
            setattr(self, name.lower(), col(name)[ok].set_axis(self.days))
        self.last_px = self.close.ffill()
        turn = (self.close * self.volume).rolling(50, min_periods=10).mean() / 1e7
        self.pickable = self.close.notna() & (self.close >= min_price) & (turn >= min_turnover_cr)
        self._bench: dict = {}

    def pos(self, session: str) -> int | None:
        return self._pos.get(session)

    def after(self, date: str) -> int:
        """First session after a report's date. Reports come out in the evening or overnight."""
        return int(self.days.searchsorted(pd.Timestamp(date), side="right"))

    def ret(self, e: int, h: int) -> pd.Series:
        """% return of every stock from the open of day e to the close h sessions on, day e being the first.
        A stock that stopped trading in between keeps its last price; it is not dropped."""
        r = (self.last_px.iloc[e + h - 1] / self.open.iloc[e].where(lambda o: o > 0) - 1) * 100
        return r.clip(*CLIP)

    def bench(self, i: int, e: int, h: int) -> tuple[pd.Series, float, float]:
        """Returns from day e, with the mean and median over stocks the scans could pick on day i."""
        if (i, e, h) not in self._bench:
            r = self.ret(e, h)
            u = r[self.pickable.iloc[i]].dropna()
            self._bench[i, e, h] = (r, float(u.mean()), float(u.median()))
        return self._bench[i, e, h]

    def session_of(self, close: pd.Series) -> str | None:
        """The session a stored report was made from, found by its closing prices: file dates mislead,
        because a run can start before the market opens or be served old prices."""
        c = pd.to_numeric(close, errors="coerce").dropna()
        P = self.close.iloc[-60:].reindex(columns=c.index)
        hit = ((P / c - 1).abs() < 1e-3).sum(axis=1) / P.notna().sum(axis=1).clip(lower=1)
        return f"{hit.idxmax():%Y-%m-%d}" if len(hit) and hit.max() >= 0.6 else None


# ------------------------------------------------------------------ log
def load() -> tuple[pd.DataFrame, dict]:
    p, s = TRACK / "signals.csv", TRACK / "state.json"
    sig = pd.read_csv(p, dtype={"rule_id": str, "symbol": str, "session": str, "known": str, "entry": str, "status": str},
                      keep_default_na=False, na_values=[""]) if p.exists() else pd.DataFrame(columns=COLS)
    st = json.loads(s.read_text()) if s.exists() else {"sessions": [], "last_seen": {}, "started": {}, "reports_read": []}
    return sig.reindex(columns=COLS), st


def save(sig: pd.DataFrame, st: dict) -> None:
    TRACK.mkdir(parents=True, exist_ok=True)
    sig.to_csv(TRACK / "signals.csv", index=False, float_format="%.2f")
    (TRACK / "state.json").write_text(json.dumps(st, indent=0, sort_keys=True))


def log_session(sig: pd.DataFrame, st: dict, session: str, members: dict[str, list[str]],
                ids: dict[str, str], mk: Market, known: str) -> pd.DataFrame:
    """Add the stocks that entered each scan at `session`, as reported on the date `known`. The first session of a scan (or of a new
    rule) only sets the starting point: nobody knows when those stocks had entered it."""
    if session in st["sessions"] or (st["sessions"] and session < st["sessions"][-1]):
        return sig
    now, rows = mk.pos(session), []
    for scan, syms in members.items():
        key = f"{scan}|{ids[scan]}"
        seen = st["last_seen"].setdefault(key, {})
        if key in st["started"]:
            for s in syms:
                was = mk.pos(seen[s]) if s in seen else None
                if was is None or now - was > REENTRY:
                    rows.append({"scan": scan, "rule_id": ids[scan], "symbol": s, "session": session, "known": known, "status": "open"})
        else:
            st["started"][key] = session
        seen.update({s: session for s in syms})
        for s in [s for s, d in seen.items() if mk.pos(d) is None or now - mk.pos(d) > REENTRY]:
            del seen[s]
    st["sessions"].append(session)
    if not rows:
        return sig
    new = pd.DataFrame(rows).reindex(columns=COLS)
    return new if sig.empty else pd.concat([sig, new], ignore_index=True)


def catch_up(sig: pd.DataFrame, st: dict, mk: Market, scans: list[dict], ids: dict[str, str],
             skip: str = "") -> pd.DataFrame:
    """Log stored reports not logged yet, oldest first, so no day is lost if the tracker missed it."""
    rules = {s["name"]: s["rule"] for s in scans}
    for p in sorted(REPORTS.glob("20??-??-??.xlsx")):
        if p.stem in st["reports_read"] or p.stem == skip:
            continue
        try:
            x = pd.ExcelFile(p)
            session = mk.session_of(pd.read_excel(x, "All features", index_col=0)["close"])
            if session is None:
                print(f"Track record: {p.name} matches no session, not logged")
            else:
                members = {"7-NEW": [str(s) for s in pd.read_excel(x, "7-NEW", index_col=0).index]}
                for i, r in pd.read_excel(x, "Summary").iterrows():  # scan sheets follow the four fixed ones, in order
                    if rules.get(r["scan"]) == r["rule"]:   # a rule worded differently then is another rule
                        members[r["scan"]] = [str(s) for s in pd.read_excel(x, x.sheet_names[4 + i], index_col=0).index]
                sig = log_session(sig, st, session, members, ids, mk, p.stem)
            st["reports_read"].append(p.stem)
        except Exception as e:  # noqa: BLE001  one unreadable file must not stop the rest
            print(f"Track record: {p.name} not read ({e})")
    st["reports_read"] = sorted(st["reports_read"])[-90:]
    return sig


def fill(sig: pd.DataFrame, mk: Market) -> pd.DataFrame:
    """Work out every outcome that has just come due. Stored outcomes are left alone."""
    n = len(mk.days)
    sig = sig.astype({c: object for c in ("entry", "status")})
    for k in sig.index[sig["status"] == "open"]:
        s, i, e = sig.at[k, "symbol"], mk.pos(sig.at[k, "session"]), mk.after(sig.at[k, "known"])
        if i is None or e >= n:
            continue
        if s not in mk.close:
            if n - e >= HORIZONS[0] + LOST_AFTER:
                sig.at[k, "status"] = "lost"
            continue
        if pd.isna(sig.at[k, "entry"]):
            o, hi, lo = (getattr(mk, a)[s].iloc[e] for a in ("open", "high", "low"))
            if not o > 0:
                sig.at[k, "status"] = "no trade"
                continue
            if hi == lo and o > mk.last_px[s].iloc[e - 1] * 1.015:
                sig.at[k, "status"] = "locked"  # stuck at its upper circuit all day: no one could buy
                continue
            sig.at[k, "entry"] = f"{mk.days[e]:%Y-%m-%d}"
        for h in HORIZONS:
            if pd.isna(sig.at[k, f"ret{h}"]) and e + h <= n:
                r, avg, med = mk.bench(i, e, h)
                if np.isfinite(r.get(s, np.nan)):
                    sig.loc[k, [f"ret{h}", f"avg{h}", f"med{h}"]] = [round(float(r[s]), 2), round(avg, 2), round(med, 2)]
        if pd.notna(sig.at[k, f"ret{HORIZONS[-1]}"]):
            sig.at[k, "status"] = "done"
    return sig


# ------------------------------------------------------------------ verdict
def _t_p(t: float, df: int) -> float:
    """Two-sided p-value of Student's t."""
    x = np.linspace(0, abs(t), 4001) if abs(t) < 60 else None
    if x is None:
        return 0.0
    from math import exp, lgamma, pi, sqrt
    c = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    y = c * (1 + x * x / df) ** (-(df + 1) / 2)
    return float(max(0.0, 1 - 2 * ((y[1:] + y[:-1]) / 2 * np.diff(x)).sum()))


def _t_crit(df: int) -> float:
    lo, hi = 1.0, 60.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_p(mid, df) > 0.05 else (lo, mid)
    return hi


def score(d: pd.DataFrame, h: int, day_no: pd.Series) -> dict:
    """Signals close in time share the same market, so they count as one stretch, not as many tests:
    the error is taken across stretches one horizon long, with an allowance for neighbours overlapping."""
    d = d[d[f"ret{h}"].notna()]
    if d.empty:
        return {"n": 0}
    x = d[f"ret{h}"] - d[f"avg{h}"] - COST_PCT
    g = (d["session"].map(day_no) // h).astype(int)
    out = {"n": int(len(d)), "blocks": int(g.nunique()), "ret": round(float(d[f"ret{h}"].mean()), 2),
           "excess": round(float(x.mean()), 2), "hit": round(float((d[f"ret{h}"] > d[f"med{h}"]).mean() * 100), 1),
           "worst": round(float(d[f"ret{h}"].min()), 1)}
    G = out["blocks"]
    if len(d) >= MIN_SIGNALS and G >= MIN_BLOCKS:
        u = (x - x.mean()).groupby(g).sum()
        u = u.reindex(range(u.index.min(), u.index.max() + 1), fill_value=0.0).to_numpy()
        v = (u ** 2).sum()
        se = np.sqrt(max(v, v + (u[1:] * u[:-1]).sum()) * G / (G - 1)) / len(d)
        if se > 0:
            w = _t_crit(G - 1) * se
            out.update(lo=round(out["excess"] - w, 2), hi=round(out["excess"] + w, 2),
                       p=round(_t_p(float(x.mean()) / se, G - 1), 5))
    return out


def summarise(sig: pd.DataFrame, st: dict, mk: Market, scans: list[dict], ids: dict[str, str]) -> dict:
    # day numbers come from the tracker's own calendar, so stretches never shift as old prices drop off
    start = pd.Timestamp(st["sessions"][0]) if st["sessions"] else mk.days[-1]
    ds_ = pd.to_datetime(sorted(sig["session"].unique()))
    day_no = pd.Series(np.busday_count(np.datetime64(start.date()), ds_.values.astype("datetime64[D]")) if len(ds_) else [],
                       index=[f"{d:%Y-%m-%d}" for d in ds_], dtype=int)
    rows = []
    for sc in [{"name": "7-NEW", "cat": "Composite", "fidelity": "ours"}] + scans:
        d = sig[(sig["scan"] == sc["name"]) & (sig["rule_id"] == ids[sc["name"]])]
        cnt = d["status"].value_counts()
        rows.append({"scan": sc["name"], "cat": sc["cat"], "fidelity": sc["fidelity"], "signals": int(len(d)),
                     "since": st["started"].get(f"{sc['name']}|{ids[sc['name']]}"),
                     "unbuyable": int(cnt.get("locked", 0) + cnt.get("no trade", 0)), "lost": int(cnt.get("lost", 0)),
                     "h": {str(h): score(d, h, day_no) for h in HORIZONS}})
    for h in map(str, HORIZONS):  # about 50 scans are tested at once; some would look good by luck alone
        tested = sorted((r["h"][h] for r in rows if "p" in r["h"][h]), key=lambda z: z["p"])
        cut = max((i for i, z in enumerate(tested, 1) if z["p"] <= FDR * i / len(tested)), default=0)
        for i, z in enumerate(tested, 1):
            z["verdict"] = ("beats" if z["excess"] > 0 else "lags") if i <= cut else "no edge shown"
        for r in rows:
            r["h"][h].setdefault("verdict", "too early")
    return {"updated": dt.date.today().isoformat(), "through": f"{mk.days[-1]:%Y-%m-%d}",
            "since": st["sessions"][0] if st["sessions"] else None, "sessions": len(st["sessions"]),
            "horizons": list(HORIZONS), "main": MAIN_H, "cost_pct": COST_PCT, "min_signals": MIN_SIGNALS,
            "min_blocks": MIN_BLOCKS, "reentry": REENTRY, "signals": int(len(sig)), "scans": rows}


def markdown(o: dict) -> list[str]:
    L = ["## Track record", "",
         f"{o['signals']} signals logged since {o['since']} ({o['sessions']} sessions). Entry at the first open after each report; compared with "
         f"the average stock the scans could have picked, after {o['cost_pct']}% costs.", ""]
    any_ = False
    for h in o["horizons"]:
        v = [(r, r["h"][str(h)]) for r in o["scans"] if r["h"][str(h)]["verdict"] in ("beats", "lags")]
        for r, z in sorted(v, key=lambda q: -q[1]["excess"]):
            any_ = True
            L.append(f"- **{r['scan']}** {z['verdict']} the average pick over {h} sessions: {z['excess']:+.1f}% "
                     f"({z['lo']:+.1f} to {z['hi']:+.1f}), {z['n']} signals, beat the median stock {z['hit']:.0f}% of the time")
    if not any_:
        ready = any(r["h"][str(h)]["verdict"] != "too early" for r in o["scans"] for h in o["horizons"])
        L.append("No scan has shown an edge that luck could not explain." if ready else
                 f"Too early for a verdict on any scan: each needs {o['min_signals']} finished signals spread over "
                 f"{o['min_blocks']} separate stretches of time.")
    return L + [""]


# ------------------------------------------------------------------ entry points
def update(prices: dict, scans: list[dict], new_cfg: dict, cfg: dict, today: dict[str, list[str]] | None = None,
           report: str = "") -> dict:
    """`today`: this run's scan members. Without it, only stored reports and due outcomes are handled."""
    mk = Market(prices, cfg["min_price"], cfg["min_turnover_cr"])
    from scans import new_flags
    ids = rule_ids(scans, json.dumps(new_cfg) + inspect.getsource(new_flags), f"{cfg['min_price']}/{cfg['min_turnover_cr']}")
    sig, st = load()
    sig = catch_up(sig, st, mk, scans, ids, skip=report)
    if today is not None:
        session = f"{mk.days[-1]:%Y-%m-%d}"
        if session < report:
            again = ", already scanned once" if session in st["sessions"] else ""
            ds.warn(f"Prices end at {session}{again}, not {report}: the market was closed, or NSE's file for the day was not out yet.")
        sig = log_session(sig, st, session, today, ids, mk, report)
        st["reports_read"] = sorted(set(st["reports_read"]) | {report})
    sig = fill(sig, mk)
    save(sig, st)
    out = summarise(sig, st, mk, scans, ids)
    (REPORTS / "outcomes.json").write_text(json.dumps(out, indent=0))
    return out


if __name__ == "__main__":
    import nse_prices
    from run import CFG
    from scans import NEW_CFG, S
    px = ds.download_prices(list(ds.load_universe().SYMBOL), period="2y")
    print(f"Priced {len(px)}")
    nse_prices.fill(px)
    o = update(px, S, NEW_CFG, CFG)
    print("\n".join(markdown(o)))
    for r_ in o["scans"]:
        print(r_["scan"], r_["since"], r_["signals"], {h_: (z_["n"], z_.get("excess"), z_.get("hit")) for h_, z_ in r_["h"].items()})
