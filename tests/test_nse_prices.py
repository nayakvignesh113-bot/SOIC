import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_sources as ds  # noqa: E402
import nse_prices as N  # noqa: E402

D = pd.bdate_range("2026-11-02", "2026-12-24")
T = pd.Timestamp


def raw(prices):
    c = np.array(prices, float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1000.0}, index=D)


def bars(d, n=6): return {t: d.loc[t] for t in D[-n:]}
FLAT = raw(100 + np.arange(len(D)) * 0.5)


def test_missing_last_session_is_added():
    h, what = N.extend(FLAT.iloc[:-1], bars(FLAT), [])
    assert what == "filled"
    pd.testing.assert_frame_equal(h, FLAT, check_freq=False)


def test_nothing_missing_and_timezone_kept():
    assert N.extend(FLAT, bars(FLAT), [])[1] == ""
    z = FLAT.iloc[:-1].tz_localize("Asia/Kolkata")
    h, _ = N.extend(z, bars(FLAT), [])
    assert str(h.index.tz) == "Asia/Kolkata" and len(h) == len(FLAT)


def _split(ex_i=-1, f=0.2):
    """Exchange prices fall to f× on the ex-date; `adj` is the correct adjusted history."""
    m = np.where(D >= D[ex_i], f, 1.0)
    x = FLAT.copy(); x[N.BAR[:4]] = x[N.BAR[:4]].mul(m, axis=0); x["Volume"] /= m
    adj = FLAT.copy(); adj[N.BAR[:4]] *= f; adj["Volume"] /= f
    return x, adj


@pytest.mark.parametrize("ex_i", [-1, -2])
def test_split_yahoo_has_not_applied(ex_i):
    x, adj = _split(ex_i)
    h, what = N.extend(x.iloc[:-2], bars(x), [(D[ex_i], 0.2)])
    assert what == "filled"
    pd.testing.assert_frame_equal(h, adj, check_freq=False)


@pytest.mark.parametrize("ex_i", [-1, -2])
def test_split_yahoo_has_already_applied(ex_i):
    x, adj = _split(ex_i)
    h, what = N.extend(adj.iloc[:-2], bars(x), [(D[ex_i], 0.2)])
    assert what == "filled"
    pd.testing.assert_frame_equal(h, adj, check_freq=False)


def test_unexplained_jump_is_left_alone():
    x, _ = _split(-1, 0.5)
    h, what = N.extend(x.iloc[:-1], bars(x), [])
    assert what == "held" and len(h) == len(D) - 1


def test_hole_inside_history_takes_the_scale_beside_it():
    adj = FLAT.copy(); adj[N.BAR[:4]] *= 0.97      # Yahoo adjusted for a dividend
    h, what = N.extend(adj.drop(D[-3]), bars(FLAT), [])
    assert what == "filled" and h.at[D[-3], "Close"] == pytest.approx(adj.at[D[-3], "Close"])


def test_purposes():
    f = N.factor
    assert f("BONUS 1:1") == 0.5 and f("BONUS 2:1") == pytest.approx(1 / 3)
    assert f("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RE 1/- PER SHARE") == pytest.approx(0.1)
    assert f("FV SPLT FRM RS 10 TO RS 2") == pytest.approx(0.2)
    assert f("BONUS 1:1/FV SPLIT FROM RS 10 TO RS 5") == pytest.approx(0.25)
    assert f("INTERIM DIVIDEND - RS 5 PER SHARE") is None and f("RIGHTS 1:4 @ PREMIUM RS 90") is None


@pytest.fixture
def nse(monkeypatch):
    names = [f"S{i}" for i in range(600)]
    files = {t.date(): pd.DataFrame([FLAT.loc[t]] * 600, index=names) for t in D}
    monkeypatch.setattr(N, "day_prices", lambda d: files.get(d))
    monkeypatch.setattr(N, "day_actions", lambda d: pd.DataFrame(columns=["symbol", "ex", "factor"]))
    monkeypatch.setattr(N, "day_indices", lambda d: pd.DataFrame([FLAT.loc[T(d)]], index=["NIFTY 500"]) if d in files else None)
    ds.WARNINGS.clear()
    return names, files


def test_evening_run_catches_up_stocks_and_index(nse):
    px = {s: FLAT.iloc[:-1] for s in nse[0]}; ix = {"NIFTY 500": FLAT.iloc[:-1]}
    r = N.fill(px, ix, dt.datetime(2026, 12, 24, 19, 0, tzinfo=N.IST), wait=(1, 0))
    assert r["filled"] == 600 and px["S3"].index[-1] == ix["NIFTY 500"].index[-1] == T("2026-12-24") and not ds.WARNINGS


def test_morning_run_drops_the_unfinished_bar(nse):
    nse[1].pop(dt.date(2026, 12, 24))
    px = {s: FLAT for s in nse[0]}; ix = {"NIFTY 500": FLAT}
    r = N.fill(px, ix, dt.datetime(2026, 12, 24, 10, 0, tzinfo=N.IST), wait=(1, 0))
    assert r["dropped"] == 600 and px["S0"].index[-1] == ix["NIFTY 500"].index[-1] == T("2026-12-23")


def test_nse_down_keeps_yahoo_and_warns(nse, monkeypatch):
    def down(d): raise N.Unread("HTTP 403")
    monkeypatch.setattr(N, "day_prices", down)
    px = {s: FLAT for s in nse[0]}
    N.fill(px, {}, dt.datetime(2026, 12, 24, 19, 0, tzinfo=N.IST), wait=(1, 0))
    assert len(px["S0"]) == len(FLAT) and "not read" in ds.WARNINGS[0]


def test_split_and_bonus_on_one_day_multiply_and_repeats_do_not(nse, monkeypatch):
    """Bosch, 23 Dec 2026: face value 10 to 2 and a 3:1 bonus, one share became twenty."""
    ex = T("2026-12-24")
    rows = pd.DataFrame({"symbol": ["S1", "S1"], "ex": [ex, ex], "factor": [0.2, 0.25]})
    monkeypatch.setattr(N, "day_actions", lambda d: rows)
    d24 = nse[1][ex.date()]; d24.loc["S1", N.BAR[:4]] *= 0.05
    px = {s: FLAT.iloc[:-1] for s in nse[0]}
    r = N.fill(px, {}, dt.datetime(2026, 12, 24, 19, 0, tzinfo=N.IST), wait=(1, 0))
    assert r["held"] == [] and px["S1"]["Close"].tolist() == pytest.approx((FLAT["Close"] * 0.05).tolist())


def test_half_applied_split_in_yahoo_is_mended():
    """SBCL, Dec 2026: Yahoo cut only the last days to a third; the exchange shows no fall."""
    y = FLAT.copy(); y.iloc[-5:] = N._scale(y.iloc[-5:], 1 / 3)
    m = N.mend(y, bars(FLAT, 12))
    assert m["Close"].pct_change().abs().max() < 0.02
    assert m["Close"].iloc[-1] == y["Close"].iloc[-1]
    real = FLAT.copy(); real.iloc[-5:] = N._scale(real.iloc[-5:], 0.5)      # a real crash stays
    assert N.mend(real, bars(real, 12)) is real
