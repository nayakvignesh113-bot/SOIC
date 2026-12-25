import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outcomes as O  # noqa: E402

CFG = {"min_price": 10.0, "min_turnover_cr": 0.25}


def world(n=60, days=300, seed=0, vol=0.02):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2026-01-01", periods=days, tz="Asia/Kolkata")
    out = {}
    for k in range(n):
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, days)))
        o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, 0.003, days))
        out[f"S{k:03d}"] = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * 0.99,
                                         "Close": c, "Volume": 1e6}, index=ix)
    return out


def mk(px): return O.Market(px, 10.0, 0.25)
def day(m, i): return f"{m.days[i]:%Y-%m-%d}"
def fresh(): return pd.DataFrame(columns=O.COLS), {"sessions": [], "last_seen": {}, "started": {}, "reports_read": []}


def run_log(m, plan, ids={"A": "r1"}):
    sig, st = fresh()
    for i, mem in plan:
        sig = O.log_session(sig, st, day(m, i), mem, ids, m, day(m, i))
    return sig, st


def test_first_day_sets_baseline_and_staying_in_is_one_signal():
    m = mk(world())
    plan = [(100 + i, {"A": ["S001"] + (["S002"] if i >= 1 else [])}) for i in range(40)]
    sig, _ = run_log(m, plan)
    assert list(sig["symbol"]) == ["S002"] and sig["session"].iloc[0] == day(m, 101)


def test_return_counts_only_after_21_sessions_away():
    m = mk(world())
    def plan(gap): return [(100 + i, {"A": ["S002"] if i in (1, 1 + gap) else []}) for i in range(60)]
    assert len(run_log(m, plan(21))[0]) == 1
    assert len(run_log(m, plan(22))[0]) == 2


def test_same_session_twice_and_new_rule():
    m = mk(world())
    sig, st = run_log(m, [(100, {"A": []}), (101, {"A": ["S001"]}), (101, {"A": ["S001", "S002"]})])
    assert len(sig) == 1
    sig = O.log_session(sig, st, day(m, 102), {"A": ["S003"]}, {"A": "r2"}, m, day(m, 102))
    assert len(sig) == 1 and st["started"]["A|r2"] == day(m, 102)


def test_entry_is_next_open_exit_is_nth_close_by_hand():
    px = world(); m = mk(px)
    sig, _ = run_log(m, [(100, {"A": []}), (101, {"A": ["S005"]})])
    r = O.fill(sig, m).iloc[0]
    d = px["S005"]
    assert r["entry"] == day(m, 102)
    assert r["ret5"] == pytest.approx((d.Close.iloc[106] / d.Open.iloc[102] - 1) * 100, abs=0.006)
    everyone = [(x.Close.iloc[106] / x.Open.iloc[102] - 1) * 100 for x in px.values()]
    assert r["avg5"] == pytest.approx(np.mean(everyone), abs=0.006)
    assert r["med5"] == pytest.approx(np.median(everyone), abs=0.006)


def test_a_report_built_on_late_prices_cannot_buy_before_it_came_out():
    """The 24 Dec 2026 report held 23 Dec closes and came out after the 24 Dec session."""
    px = world(); m = mk(px); sig, st = fresh()
    sig = O.log_session(sig, st, day(m, 100), {"A": []}, {"A": "r"}, m, day(m, 101))
    sig = O.log_session(sig, st, day(m, 101), {"A": ["S005"]}, {"A": "r"}, m, day(m, 102))
    r = O.fill(sig, m).iloc[0]
    assert r["entry"] == day(m, 103)
    d = px["S005"]
    assert r["ret5"] == pytest.approx((d.Close.iloc[107] / d.Open.iloc[103] - 1) * 100, abs=0.006)
    # a report dated on a weekend buys on Monday
    fri = next(i for i in range(110, 120) if m.days[i].weekday() == 4)
    assert m.after(f"{m.days[fri] + pd.Timedelta(days=2):%Y-%m-%d}") == fri + 1


def test_not_due_yet_stays_empty_and_done_is_frozen():
    px = world(); m = mk({s: d.iloc[:108] for s, d in px.items()})
    sig, _ = run_log(m, [(100, {"A": []}), (101, {"A": ["S005"]})])
    sig = O.fill(sig, m)
    assert pd.notna(sig["ret5"].iloc[0]) and pd.isna(sig["ret21"].iloc[0])
    before = sig["ret5"].iloc[0]
    px["S005"] = px["S005"].assign(Close=1.0)
    assert O.fill(sig, mk(px))["ret5"].iloc[0] == before


def test_upper_circuit_no_trade_and_collapse():
    px = world(); ix = px["S000"].index
    c100 = px["S001"].Close.iloc[101]
    px["S001"].loc[ix[102], ["Open", "High", "Low", "Close"]] = c100 * 1.05
    px["S002"].loc[ix[102]] = np.nan
    px["S003"].loc[ix[104]:, ["Open", "High", "Low", "Close"]] = px["S003"].Close.iloc[103] * 0.1
    px["S003"].loc[ix[106]:] = np.nan      # collapses, then stops trading: must count as a loss
    m = mk(px)
    sig, _ = run_log(m, [(100, {"A": []}), (101, {"A": ["S001", "S002", "S003", "GONE"]})])
    r = O.fill(sig, m).set_index("symbol")
    assert r["status"].to_dict() == {"S001": "locked", "S002": "no trade", "S003": "done", "GONE": "lost"}
    assert r.at["S003", "ret21"] < -80


def _sim(seed, edge=0.0, sessions=230, per_day=2, scans=1):
    """Daily picks from a noisy market; picks drift up by `edge` % in the 5 sessions after entry."""
    rng = np.random.default_rng(seed)
    px = world(n=120, days=sessions + 40, seed=seed)
    names = list(px)
    picks = {f"X{k}": [(i, [str(s) for s in rng.choice(names, per_day, replace=False)]) for i in range(20, 20 + sessions)]
             for k in range(scans)}
    if edge:
        for i, ss in picks["X0"]:
            for s in ss:
                f = np.ones(len(px[s])); f[i + 2:] = 1 + edge / 100
                px[s][["Open", "High", "Low", "Close"]] = px[s][["Open", "High", "Low", "Close"]].mul(f, axis=0)
    m = mk(px); sig, st = fresh(); ids = {k: "r" for k in picks} | {"7-NEW": "r"}
    for j in range(sessions):
        i = picks["X0"][j][0]
        sig = O.log_session(sig, st, day(m, i), {k: v[j][1] for k, v in picks.items()}, ids, m, day(m, i))
    sig = O.fill(sig, m)
    sc = [{"name": k, "cat": "c", "fidelity": "ours"} for k in picks]
    return O.summarise(sig, st, m, sc, ids)


def test_finds_a_planted_edge():
    z = _sim(1, edge=3.0)["scans"][1]["h"]["5"]
    assert z["verdict"] == "beats" and z["excess"] > 1 and z["hit"] > 55


def test_luck_alone_rarely_gets_a_verdict(monkeypatch):
    monkeypatch.setattr(O, "COST_PCT", 0.0)
    p = [r["h"]["5"]["p"] for seed in range(6) for r in _sim(100 + seed, scans=10)["scans"][1:]]
    assert len(p) == 60 and np.mean(np.array(p) < 0.05) < 0.11


def test_too_early_until_enough_stretches():
    z = _sim(3, edge=5.0, sessions=20, per_day=6)["scans"][1]["h"]["5"]
    assert z["n"] >= 30 and z["blocks"] < 8 and z["verdict"] == "too early" and "p" not in z


def test_t_distribution():
    assert O._t_p(2.262, 9) == pytest.approx(0.05, abs=5e-4)
    assert O._t_crit(9) == pytest.approx(2.262, abs=2e-3)


def test_update_reads_stored_reports_by_price_not_file_name(tmp_path, monkeypatch):
    px = world(n=60, days=150); full = O.Market(px, 10.0, 0.25)
    monkeypatch.setattr(O, "TRACK", tmp_path / "t"); monkeypatch.setattr(O, "REPORTS", tmp_path)
    def scan_a(F): return F.close > 0
    S = [{"name": "A", "cat": "c", "fidelity": "ours", "rule": "rule a", "fn": scan_a, "sort": "rs"}]
    # third file repeats the second one's prices, as on 21 Dec 2026
    for name, i, syms in (("2026-07-02", 130, ["S001"]), ("2026-07-03", 131, ["S001", "S002"]), ("2026-07-06", 131, ["S001", "S009"])):
        with pd.ExcelWriter(tmp_path / f"{name}.xlsx") as w:
            pd.DataFrame([{"category": "c", "scan": "A", "rule": "rule a"}]).to_excel(w, sheet_name="Summary", index=False)
            for s in ("Market", "Industries"):
                pd.DataFrame({"value": [1]}).to_excel(w, sheet_name=s)
            pd.DataFrame({"x": []}).to_excel(w, sheet_name="7-NEW")
            pd.DataFrame({"x": [1] * len(syms)}, index=syms).to_excel(w, sheet_name="A")
            pd.DataFrame({"close": full.close.iloc[i]}).to_excel(w, sheet_name="All features")
    o = O.update(px, S, {"a": 1}, CFG)
    sig = pd.read_csv(tmp_path / "t" / "signals.csv")
    assert list(sig["symbol"]) == ["S002"] and sig["session"].iloc[0] == day(full, 131)
    assert o["sessions"] == 2 and json.loads((tmp_path / "outcomes.json").read_text())["signals"] == 1
    a = (tmp_path / "t" / "signals.csv").read_text()
    O.update(px, S, {"a": 1}, CFG)
    assert (tmp_path / "t" / "signals.csv").read_text() == a
    o = O.update(px, S, {"a": 1}, CFG, {"A": ["S002", "S003"], "7-NEW": []}, "2026-07-30")
    assert set(pd.read_csv(tmp_path / "t" / "signals.csv")["symbol"]) == {"S002", "S003"}
