"""Data acquisition: NSE universe, Yahoo prices, Screener fundamentals (cached), NSE deals/insider/events."""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FUND = DATA / "fund"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}
WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print("WARNING:", msg, file=sys.stderr)


# ------------------------------------------------------------------ universe
def load_universe() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    cache = DATA / "universe.csv"
    try:
        r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", headers=UA, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip().upper() for c in df.columns]
        df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
        df = df.rename(columns={"NAME OF COMPANY": "NAME", "DATE OF LISTING": "LISTED"})
        df["SYMBOL"] = df["SYMBOL"].str.strip()
        df = df[["SYMBOL", "NAME", "LISTED"]]
        if len(df) < 1000:
            raise ValueError(f"only {len(df)} rows")
        df.to_csv(cache, index=False)
        return df
    except Exception as e:  # noqa: BLE001
        if cache.exists():
            warn(f"NSE equity list download failed ({e}); using cached universe.")
            return pd.read_csv(cache)
        raise SystemExit(f"Cannot load NSE universe and no cache: {e}")


# ------------------------------------------------------------------ prices
def _flatten(d: pd.DataFrame) -> pd.DataFrame:
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d.dropna(subset=["Close"])


def download_prices(symbols: list[str], period: str = "10y", chunk: int = 80) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = [s + ".NS" for s in symbols[i:i + chunk]]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(batch, period=period, interval="1d", group_by="ticker",
                                  auto_adjust=True, threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("yfinance retry", attempt, e, file=sys.stderr)
                time.sleep(15 * (attempt + 1))
        if raw is None:
            continue
        for t in batch:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(d) >= 20:
                    out[t[:-3]] = d
            except KeyError:
                pass
        time.sleep(1)
    return out


def index_series(ticker: str, period: str = "10y") -> pd.DataFrame:
    import yfinance as yf
    return _flatten(yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False))


# ------------------------------------------------------------------ screener
def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("%", "").replace("₹", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _label(td) -> str:
    t = td.get_text(" ", strip=True).replace("\xa0", " ")
    return re.sub(r"\s*\+\s*$", "", t).strip()


def parse_table(soup: BeautifulSoup, section_id: str, inner_id: str | None = None) -> dict | None:
    sec = soup.find(id=section_id)
    if sec is None:
        return None
    if inner_id:
        sec = sec.find(id=inner_id) or sec
    tbl = sec.find("table")
    if tbl is None or tbl.find("thead") is None or tbl.find("tbody") is None:
        return None
    cols = [clean_label(th.get_text(" ", strip=True)) for th in tbl.find("thead").find_all("th")][1:]
    rows = {}
    for tr in tbl.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        rows[_label(tds[0])] = [_num(td.get_text(strip=True)) for td in tds[1:]][:len(cols)]
    return {"cols": cols, "rows": rows} if rows else None


def parse_screener(html: str, url: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")
    q = parse_table(soup, "quarters")
    if q is None or not any(k.lower().startswith("eps") for k in q["rows"]):
        return None
    top = {}
    tr = soup.find(id="top-ratios")
    if tr:
        for li in tr.find_all("li"):
            n, v = li.find(class_="name"), li.find(class_="number")
            if n and v:
                top[n.get_text(strip=True)] = _num(v.get_text(strip=True))
    industry, sector = "", ""
    peers = soup.find(id="peers")
    if peers:
        links = [a.get_text(strip=True) for a in peers.find_all("a", href=re.compile(r"^/market/"))]
        if links:
            sector, industry = links[0], links[-1]
    return {
        "fetched": dt.date.today().isoformat(), "url": url, "industry": industry, "sector": sector, "top": top,
        "q": q, "pl": parse_table(soup, "profit-loss"), "bs": parse_table(soup, "balance-sheet"),
        "ratios": parse_table(soup, "ratios"), "shp": parse_table(soup, "shareholding", "quarterly-shp"),
    }


def clean_label(label: str) -> str:
    return re.sub(r"\s*\(S\)\s*$", "", re.sub(r"\s+", " ", label or "")).strip()


def quarter_end(label: str) -> dt.date | None:
    try:
        d = dt.datetime.strptime(clean_label(label), "%b %Y").date()
    except ValueError:
        return None
    nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return nxt - dt.timedelta(days=1)


def expected_quarter(today: dt.date) -> dt.date:
    """Latest quarter end at least 15 days ago (results can be out)."""
    d = today - dt.timedelta(days=15)
    m = ((d.month - 1) // 3) * 3  # start month index of current quarter - 1
    qs = dt.date(d.year, m + 1, 1) - dt.timedelta(days=1) if m else dt.date(d.year - 1, 12, 31)
    return qs


def needs_refresh(rec: dict | None, today: dt.date) -> bool:
    if rec is None:
        return True
    age = (today - dt.date.fromisoformat(rec["fetched"])).days
    if age >= 28:
        return True
    last_q = quarter_end(rec["q"]["cols"][-1]) if rec.get("q") else None
    exp = expected_quarter(today)
    in_season = (today - exp).days <= 75
    return bool(age >= 6 and in_season and (last_q is None or last_q < exp))


def fetch_screener(symbol: str, sess: requests.Session) -> dict | None:
    for path in (f"/company/{symbol}/consolidated/", f"/company/{symbol}/"):
        url = "https://www.screener.in" + path
        r = None
        for attempt in range(4):
            try:
                r = sess.get(url, headers=UA, timeout=30)
            except requests.RequestException:
                time.sleep(5)
                continue
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            break
        if r is None or r.status_code != 200:
            continue
        rec = parse_screener(r.text, url)
        if rec is not None:
            return rec
    return None


def update_fundamentals(symbols: list[str], delay: float, max_fetch: int, deadline: float) -> dict[str, dict]:
    FUND.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    recs: dict[str, dict] = {}
    todo = []
    for s in symbols:
        p = FUND / f"{s}.json"
        rec = json.loads(p.read_text()) if p.exists() else None
        if rec:
            recs[s] = rec
        if needs_refresh(rec, today):
            todo.append(s)
    # never-fetched first, then oldest
    todo.sort(key=lambda s: recs.get(s, {}).get("fetched", "0000"))
    todo = todo[:max_fetch]
    print(f"Screener: {len(recs)} cached, refreshing {len(todo)}")
    sess, ok, fail = requests.Session(), 0, 0
    for s in todo:
        if time.time() > deadline:
            warn(f"Screener refresh stopped at time budget after {ok + fail} pages; rest next week.")
            break
        time.sleep(delay)
        try:
            rec = fetch_screener(s, sess)
        except Exception as e:  # noqa: BLE001
            print("screener error", s, e, file=sys.stderr)
            rec = None
        if rec:
            recs[s] = rec
            (FUND / f"{s}.json").write_text(json.dumps(rec, separators=(",", ":")))
            ok += 1
        else:
            fail += 1
    if ok + fail >= 20 and fail / (ok + fail) > 0.3:
        warn(f"Screener fetch/parse failed for {fail}/{ok + fail} pages — blocked, or page layout changed "
             f"(check parse_screener in data_sources.py).")
    return recs


# ------------------------------------------------------------------ NSE extras (best effort)
class NSE:
    def __init__(self) -> None:
        self.s = requests.Session()
        self.ok = False
        try:
            self.s.get("https://www.nseindia.com/", headers=UA, timeout=20)
            self.ok = True
        except requests.RequestException as e:
            warn(f"NSE website unreachable ({e}); deals / insider / result-calendar scans skipped.")

    def get_json(self, path: str, params: dict) -> list:
        """Like get() but raises instead of warning, so callers can try another source."""
        if not self.ok:
            raise RuntimeError("NSE session not established")
        r = self.s.get("https://www.nseindia.com" + path, params=params,
                       headers={**UA, "Referer": "https://www.nseindia.com/report-detail/display-bulk-and-block-deals",
                                "Accept": "application/json, text/plain, */*"}, timeout=30)
        r.raise_for_status()
        if not r.text.strip():
            raise ValueError("empty response")
        j = r.json()
        return j.get("data", j) if isinstance(j, dict) else j

    def get(self, path: str, params: dict) -> list:
        if not self.ok:
            return []
        try:
            r = self.s.get("https://www.nseindia.com" + path, params=params,
                           headers={**UA, "Referer": "https://www.nseindia.com/"}, timeout=30)
            r.raise_for_status()
            j = r.json()
            return j.get("data", j) if isinstance(j, dict) else j
        except Exception as e:  # noqa: BLE001
            warn(f"NSE API {path} failed ({e}).")
            return []


def _f(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan


def _deal_rows(js: list, kind: str) -> list[dict]:
    return [{"symbol": r.get("BD_SYMBOL"), "side": str(r.get("BD_BUY_SELL", "")).upper(),
             "qty": _f(r.get("BD_QTY_TRD")), "price": _f(r.get("BD_TP_WATP")),
             "client": r.get("BD_CLIENT_NAME"), "date": r.get("BD_DT_DATE"), "kind": kind} for r in js]


def _archive_deals(kind: str) -> list[dict]:
    """NSE archive CSV (latest trading day only; plain file, not behind the API's bot check)."""
    r = requests.get(f"https://nsearchives.nseindia.com/content/equities/{kind}.csv", headers=UA, timeout=30)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = [c.strip().lower() for c in d.columns]
    col = lambda *keys: next((c for c in d.columns if all(k in c for k in keys)), None)
    cs, cb, cq, cp, cc, cd = col("symbol"), col("buy"), col("quantity"), col("price"), col("client"), col("date")
    if not (cs and cb and cq and cp):
        raise ValueError(f"unexpected columns {list(d.columns)}")
    return [{"symbol": str(x[cs]).strip(), "side": str(x[cb]).strip().upper(), "qty": _f(x[cq]), "price": _f(x[cp]),
             "client": x[cc] if cc else "", "date": str(x[cd]).strip() if cd else "", "kind": kind} for _, x in d.iterrows()]


def nse_deals(nse: NSE, frm: dt.date, to: dt.date) -> pd.DataFrame:
    """Bulk + block deals for frm..to. Tries NSE's historical API (old and new paths); if both fail, falls back to
    the daily archive CSVs, kept in data/deals.csv so daily runs build up the 7-day window themselves."""
    p = {"from": frm.strftime("%d-%m-%Y"), "to": to.strftime("%d-%m-%Y")}
    rows: list[dict] = []
    for kind in ("bulk", "block"):
        got, errs = None, []
        for path, params in ((f"/api/historical/{kind}-deals", p),
                             ("/api/historicalOR/bulk-block-short-deals", {**p, "optionType": f"{kind}_deals"})):
            try:
                got = _deal_rows(nse.get_json(path, params), kind)
                break
            except Exception as e:  # noqa: BLE001
                errs.append(f"{path}: {e}")
        if got is None:
            try:
                got = _archive_deals(kind)
            except Exception as e:  # noqa: BLE001
                warn(f"NSE {kind} deals unavailable (API: {' / '.join(errs)}; archive: {e}).")
                got = []
        rows += got
    new = pd.DataFrame(rows, columns=["symbol", "side", "qty", "price", "client", "date", "kind"])
    # rolling cache so the archive fallback (one day at a time) still covers the window
    cache = DATA / "deals.csv"
    old = pd.read_csv(cache, dtype=str) if cache.exists() else new.iloc[0:0]
    allr = pd.concat([old, new.astype(str)], ignore_index=True).drop_duplicates()
    allr["_d"] = pd.to_datetime(allr["date"], dayfirst=True, errors="coerce", format="mixed")
    allr = allr[allr["_d"].isna() | (allr["_d"].dt.date >= frm - dt.timedelta(days=14))]
    allr.drop(columns="_d").to_csv(cache, index=False)
    out = allr[allr["_d"].notna() & (allr["_d"].dt.date >= frm) & (allr["_d"].dt.date <= to)].drop(columns="_d").copy()
    out["qty"], out["price"] = out.qty.map(_f), out.price.map(_f)
    return out


def nse_insider(nse: NSE, frm: dt.date, to: dt.date) -> pd.DataFrame:
    rows = []
    p = {"index": "equities", "from_date": frm.strftime("%d-%m-%Y"), "to_date": to.strftime("%d-%m-%Y")}
    for r in nse.get("/api/corporates-pit", p):
        cat = str(r.get("personCategory", ""))
        mode = str(r.get("acqMode", ""))
        if "market" not in mode.lower():
            continue  # only open-market purchases/sales
        if not re.search(r"promoter|director|kmp|key managerial", cat, re.I):
            continue
        side = str(r.get("tdpTransactionType", "")).lower()
        val = _f(r.get("secVal"))
        rows.append({"symbol": r.get("symbol"), "value": val if side.startswith("buy") else -val,
                     "who": r.get("acqName"), "cat": cat, "date": r.get("date")})
    return pd.DataFrame(rows)


def nse_results_calendar(nse: NSE, frm: dt.date, to: dt.date) -> pd.DataFrame:
    rows = []
    p = {"index": "equities", "from_date": frm.strftime("%d-%m-%Y"), "to_date": to.strftime("%d-%m-%Y")}
    for r in nse.get("/api/event-calendar", p):
        purpose = f"{r.get('purpose', '')} {r.get('bm_desc', '')}"
        if not re.search(r"financial result", purpose, re.I):
            continue
        try:
            d = dt.datetime.strptime(str(r.get("date")), "%d-%b-%Y").date()
        except ValueError:
            continue
        rows.append({"symbol": r.get("symbol"), "date": d})
    return pd.DataFrame(rows)
