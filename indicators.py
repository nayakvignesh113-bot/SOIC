"""Technical indicators (Wilder RSI/ADX/ATR, TradingView-style Volatility Stop)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def resample(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    """rule 'W-FRI' weekly, 'ME' monthly. Last bar may be partial (week/month to date)."""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    try:
        out = d.resample(rule).agg(agg)
    except ValueError:  # pandas < 2.2 uses 'M'
        out = d.resample("M" if rule == "ME" else rule).agg(agg)
    return out.dropna(subset=["Close"])


def wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(dn.notna())


def true_range(d: pd.DataFrame) -> pd.Series:
    pc = d["Close"].shift()
    return pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(d), n)


def adx(d: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up = d["High"].diff()
    dn = -d["Low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    tr = wilder(true_range(d), n)
    pdi = 100 * wilder(pdm, n) / tr
    ndi = 100 * wilder(ndm, n) / tr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return wilder(dx.fillna(0), n), pdi, ndi


def vstop(d: pd.DataFrame, n: int = 10, mult: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """TradingView 'Volatility Stop'. Returns (stop, uptrend bool array)."""
    c = d["Close"].values.astype(float)
    a = (atr(d, n) * mult).values
    tr = true_range(d).values
    stop = np.full(len(c), np.nan)
    up = np.zeros(len(c), dtype=bool)
    if len(c) == 0:
        return stop, up
    mx = mn = c[0]
    st = c[0]
    uptrend = True
    for i in range(len(c)):
        am = a[i] if np.isfinite(a[i]) else (tr[i] if np.isfinite(tr[i]) else 0.0)
        mx, mn = max(mx, c[i]), min(mn, c[i])
        st = max(st, mx - am) if uptrend else min(st, mn + am)
        new_up = c[i] - st >= 0
        if new_up != uptrend:
            mx = mn = c[i]
            st = mx - am if new_up else mn + am
        uptrend = new_up
        stop[i], up[i] = st, uptrend
    return stop, up


def flips_up_within(up: np.ndarray, k: int) -> bool:
    """True if trend turned from down to up within the last k bars and is up now."""
    if len(up) < 2 or not up[-1]:
        return False
    seg = up[-(k + 1):]
    return bool((~seg[:-1] & seg[1:]).any())


def ret(c: pd.Series, n: int) -> float:
    if len(c) <= n:
        return np.nan
    return (float(c.iloc[-1]) / float(c.iloc[-n - 1]) - 1) * 100
