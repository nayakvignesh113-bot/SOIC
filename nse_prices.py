"""Latest sessions from the exchange itself. Yahoo keeps the 10-year adjusted history, but its NSE
prices often arrive a session late; NSE's own end-of-day file is out by about 16:35 IST.

fill() adds the sessions Yahoo is missing. Yahoo's history is adjusted for splits and bonuses and the
exchange file is not, so a stock with such an event in the gap is put on one scale first. A stock whose
price jumps with no event to explain it is left as Yahoo has it, never guessed.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

import data_sources as ds

ARCH = "https://nsearchives.nseindia.com"
UA = {"User-Agent": "soic-stock-scans/1.0 (personal research; low volume)", "Accept": "*/*"}
SERIES = ["EQ", "BE", "BZ"]     # in order of preference: normal, then trade-for-trade
LOOKBACK = 12                   # weekdays to look back for sessions Yahoo is missing
SAME = 0.10                     # two scales this close are the same scale (dividends move it a little)
JUMP = 0.35                     # a one-session move beyond this needs a split or bonus to explain it
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
BAR = ["Open", "High", "Low", "Close", "Volume"]


class Unread(Exception):
    """The file exists or may exist, but could not be read (a block, an outage, a changed layout)."""


def _get(path: str) -> bytes | None:
    """File body, or None when NSE has no such file (holiday, or not out yet)."""
    err = ""
    for k in range(3):
        time.sleep(1 + 4 * k)
        try:
            r = requests.get(ARCH + path, headers=UA, timeout=40)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
    raise Unread(f"{path.rsplit('/', 1)[-1]}: {err}")


def _unzip(blob: bytes, want: str = r".*") -> bytes | None:
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            n = next((n for n in z.namelist() if re.match(want, n.split("/")[-1], re.I)), None)
            return z.read(n) if n else None
    except zipfile.BadZipFile as e:
        raise Unread("not a zip file") from e


def day_prices(d: dt.date) -> pd.DataFrame | None:
    """Open, high, low, close, volume of every share traded on NSE that day, by symbol."""
    b = _get(f"/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
    if b is None:
        return None
    x = pd.read_csv(io.BytesIO(_unzip(b)))
    cols = {"TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "Open", "HghPric": "High", "LwPric": "Low",
            "ClsPric": "Close", "TtlTradgVol": "Volume"}
    if not set(cols) <= set(x.columns):
        raise Unread(f"price file {d}: columns missing {sorted(set(cols) - set(x.columns))}")
    x = x[list(cols)].rename(columns=cols)
    x = x[x["series"].isin(SERIES)].assign(_o=lambda t: t["series"].map(SERIES.index)).sort_values("_o")
    x = x.drop_duplicates("symbol").set_index("symbol")[BAR].astype(float)
    return x[(x["Close"] > 0) & (x["Open"] > 0)]


def day_indices(d: dt.date) -> pd.DataFrame | None:
    b = _get(f"/content/indices/ind_close_all_{d:%d%m%Y}.csv")
    if b is None:
        return None
    x = pd.read_csv(io.BytesIO(b))
    x.columns = [c.strip() for c in x.columns]
    try:
        x = x.set_index(x["Index Name"].str.strip().str.upper())
        x = x[["Open Index Value", "High Index Value", "Low Index Value", "Closing Index Value", "Volume"]]
    except KeyError as e:
        raise Unread(f"index file {d}: column {e} missing") from e
    x.columns = BAR
    return x.apply(pd.to_numeric, errors="coerce")


def factor(purpose: str) -> float | None:
    """What a split or bonus multiplies the price by: bonus 1:1 is 0.5; face value 10 to 2 is 0.2."""
    p = str(purpose).lower()
    f = 1.0
    m = re.search(r"bonus[^0-9]*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", p)
    if m and float(m[1]) > 0 and float(m[2]) > 0:
        f *= float(m[2]) / (float(m[1]) + float(m[2]))
    m = re.search(r"spl(?:i)?t.*?r[se]\.?\s*(\d+(?:\.\d+)?).*?r[se]\.?\s*(\d+(?:\.\d+)?)", p)
    if m and 0 < float(m[2]) < float(m[1]):
        f *= float(m[2]) / float(m[1])
    return f if f != 1.0 else None


def day_actions(d: dt.date) -> pd.DataFrame:
    """Splits and bonuses listed in that day's NSE bundle: symbol, ex-date, factor."""
    empty = pd.DataFrame(columns=["symbol", "ex", "factor"])
    b = _get(f"/archives/equities/bhavcopy/pr/PR{d:%d%m%y}.zip")
    raw = _unzip(b, r"bc\d+\.csv$") if b else None
    if not raw:
        return empty
    x = pd.read_csv(io.BytesIO(raw), dtype=str, on_bad_lines="skip")
    x.columns = [re.sub(r"[^A-Z]+", "_", c.upper()).strip("_") for c in x.columns]
    col = lambda *ks: next((c for k in ks for c in x.columns if k in c), None)  # noqa: E731
    s, e, p = col("SYMBOL"), col("EX_DT", "EX_DATE"), col("PURPOSE")
    if not (s and e and p):
        raise Unread(f"corporate actions {d}: columns {list(x.columns)}")
    out = pd.DataFrame({"symbol": x[s].str.strip(), "factor": x[p].map(factor),
                        "ex": pd.to_datetime(x[e].str.strip(), errors="coerce", dayfirst=True, format="mixed")})
    return out.dropna()


def _scale(d: pd.DataFrame, k: float) -> pd.DataFrame:
    out = d.copy()
    out[BAR[:4]] = out[BAR[:4]] * k
    out["Volume"] = out["Volume"] / k
    return out


def mend(h: pd.DataFrame, bars: dict[pd.Timestamp, pd.Series]) -> pd.DataFrame:
    """Yahoo sometimes adjusts only the last few days for a split, which leaves a crash (or a leap) that never
    happened. Where its price jumps and the exchange's did not, bring the older history to the newer scale."""
    tail = h["Close"].iloc[-LOOKBACK:]
    days = pd.DatetimeIndex(tail.index).tz_localize(None).normalize()
    for i in range(1, len(days)):
        a, b = days[i - 1], days[i]
        if a in bars and b in bars:
            y, x = tail.iloc[i] / tail.iloc[i - 1], bars[b]["Close"] / bars[a]["Close"]
            if abs(y - 1) > JUMP and abs(x - 1) <= 0.2:
                cut = len(h) - len(tail) + i
                h = pd.concat([_scale(h.iloc[:cut], y / x), h.iloc[cut:]])
                tail = h["Close"].iloc[-LOOKBACK:]
    return h


def extend(h: pd.DataFrame, bars: dict[pd.Timestamp, pd.Series], acts: list[tuple[pd.Timestamp, float]]) -> tuple[pd.DataFrame, str]:
    """One stock: Yahoo history `h` plus the exchange bars it lacks. Returns the frame and what happened:
    "" nothing missing, "filled", or "held" (left as it was)."""
    tail = h["Close"].iloc[-3 * LOOKBACK:]
    have = dict(zip(pd.DatetimeIndex(tail.index).tz_localize(None).normalize(), tail.astype(float)))
    last = max(have)
    new = {t: b for t, b in bars.items() if t not in have and t > min(have)}
    if not new:
        return h, ""
    put = {t: b for t, b in new.items() if t < last}  # a hole inside Yahoo's history: copy the scale next to it
    rows = {}
    for t, b in put.items():
        nxt = min((u for u in bars if u > t and u in have), default=None)
        if nxt is None:
            continue
        k = have[nxt] / bars[nxt]["Close"]
        if all(not (t < ex <= nxt) for ex, _ in acts):
            rows[t] = _scale(b.to_frame().T, k).iloc[0]
    after = sorted(t for t in new if t > last)
    if after:
        gap = [(ex, f) for ex, f in acts if last < ex <= after[-1]]
        full = float(np.prod([f for _, f in gap])) if gap else 1.0
        if last in bars:
            k = float(h["Close"].iloc[-1]) / bars[last]["Close"]
            if abs(k / full - 1) <= SAME:
                pass                                # Yahoo has already adjusted for the event (or there was none)
            elif abs(k - 1) <= SAME:
                h = _scale(h, full)                 # Yahoo has not: bring its history to the new scale
            else:
                return h, "held"
        elif gap:
            return h, "held"                        # no common day to compare scales on
        prev = float(h["Close"].iloc[-1])
        for t in after:
            b = _scale(bars[t].to_frame().T, float(np.prod([f for ex, f in gap if ex > t]))).iloc[0]
            if abs(b["Close"] / prev - 1) > JUMP:
                return h, "held"
            rows[t], prev = b, float(b["Close"])
    if not rows:
        return h, "held" if new else ""
    add = pd.DataFrame(rows).T[BAR]
    add.index = pd.DatetimeIndex(add.index).tz_localize(h.index.tz)
    return pd.concat([h, add]).sort_index(), "filled"


def fill(prices: dict[str, pd.DataFrame], indices: dict[str, pd.DataFrame] | None = None,
         now: dt.datetime | None = None, wait: tuple[int, int] = (6, 300)) -> dict:
    """Bring `prices` (and `indices`, keyed by NSE index name) up to the exchange's latest session, in place.
    Only finished sessions are kept: a bar for today is dropped while NSE has no file for today."""
    now = now or dt.datetime.now(IST)
    today = pd.Timestamp(now.date())
    days = pd.bdate_range(end=today, periods=LOOKBACK)
    if now.date() not in {d.date() for d in days}:      # special weekend sessions
        days = days.append(pd.DatetimeIndex([today]))
    got: dict[pd.Timestamp, pd.DataFrame] = {}
    bad: list[str] = []
    for d in days:
        try:
            x = day_prices(d.date())
            if x is not None and len(x) > 500:
                got[d] = x
        except Exception as e:  # noqa: BLE001
            bad.append(str(e)[:120])
    if bad:
        ds.warn(f"NSE end-of-day prices: {len(bad)} of {len(days)} files not read (last: {bad[-1]}); Yahoo's prices used instead.")
    info = {"session": max(got) if got else None, "filled": 0, "held": [], "mended": [], "dropped": 0}
    if not got:
        return info
    unread_today = any(f"{today:%Y%m%d}" in b for b in bad)

    if today not in got and not unread_today:           # today's session is not finished, whatever Yahoo shows
        for s, h in prices.items():
            if h.index[-1].date() == today.date():
                prices[s] = h.iloc[:-1]
                info["dropped"] += 1
        for s, h in (indices or {}).items():
            if h.index[-1].date() == today.date():
                indices[s] = h.iloc[:-1]

    acts: dict[str, dict] = {}
    seen: set[tuple] = set()    # the same event is listed on several days; two events can share one ex-date
    for d in got:
        try:
            for r in day_actions(d.date()).itertuples():
                if (r.symbol, r.ex, round(r.factor, 6)) not in seen:
                    seen.add((r.symbol, r.ex, round(r.factor, 6)))
                    own = acts.setdefault(r.symbol, {})
                    own[r.ex] = own.get(r.ex, 1.0) * r.factor
        except Exception as e:  # noqa: BLE001
            print(f"NSE corporate actions not read: {str(e)[:120]}")
    by: dict[str, dict] = {}
    for d, x in got.items():
        for s, b in zip(x.index, x.to_dict("records")):
            by.setdefault(s, {})[d] = b
    for s, h in list(prices.items()):
        if s in by and len(h):
            b_ = {d: pd.Series(b) for d, b in by[s].items()}
            m = mend(h, b_)
            if m is not h:
                info["mended"].append(s)
            prices[s], what = extend(m, b_, sorted(acts.get(s, {}).items()))
            if what == "filled":
                info["filled"] += 1
            elif what == "held":
                info["held"].append(s)

    for name, h in (indices or {}).items():
        have = {t.date() for t in h.index[-3 * LOOKBACK:]}
        for d in got:
            if d.date() in have:
                continue
            x = None
            for k in range(wait[0] if d == max(got) else 1):   # the index file comes out after the price file
                try:
                    x = day_indices(d.date())
                except Exception as e:  # noqa: BLE001
                    print(f"NSE index file not read: {str(e)[:120]}")
                    break
                if x is not None:
                    break
                time.sleep(wait[1])
            if x is not None and name in x.index and np.isfinite(x.at[name, "Close"]):
                row = x.loc[[name], BAR].set_axis(pd.DatetimeIndex([d]).tz_localize(h.index.tz))
                h = pd.concat([h, row[[c for c in h.columns if c in BAR]]]).sort_index()
        indices[name] = h
    print(f"NSE end-of-day files: to {info['session']:%Y-%m-%d}; {info['filled']} stocks brought up to date, "
          f"{len(info['held'])} left on Yahoo's prices {info['held'][:15]}, {info['dropped']} unfinished bars dropped, "
          f"false jumps in Yahoo's history repaired: {info['mended']}")
    if len(info["held"]) > 0.02 * len(prices):
        ds.warn(f"{len(info['held'])} stocks could not be matched to NSE's file and may be a session behind.")
    return info
