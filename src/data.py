"""Download and cache everything. The rest of the project never touches the network.

Sources (all free):
  * constituents - community mirror of Wikipedia's S&P 500 table (sector, CIK, date added)
  * prices       - Yahoo Finance via yfinance
  * factors      - Ken French's data library (FF5 + momentum, daily)
  * fundamentals - SEC EDGAR XBRL "company facts" (book equity, share count)

SURVIVORSHIP BIAS: the universe is *today's* S&P 500, so companies that failed, were
acquired or were dropped are missing, and past winners are over-represented.
Sharadar SEP/SF1 (Nasdaq Data Link) includes delisted tickers and historical index
membership, and would fix it: replace `load_constituents` and `load_prices`.
"""
from __future__ import annotations

import io
import os
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as cfg

CONSTITUENTS_URL = ("https://raw.githubusercontent.com/datasets/"
                    "s-and-p-500-companies/main/data/constituents.csv")
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
EDGAR_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
PRICE_FIELDS = ["Close", "Adj Close", "Volume", "Stock Splits"]


@dataclass
class MarketData:
    """Wide panels: index = trading date, columns = ticker."""
    close: pd.DataFrame        # split-adjusted, NOT dividend-adjusted
    adj_close: pd.DataFrame    # split- and dividend-adjusted (total return)
    volume: pd.DataFrame       # split-adjusted shares
    market: pd.Series          # daily total return of the market proxy
    sector: pd.Series          # ticker -> GICS sector (today's label, applied to all history)
    date_added: pd.Series      # ticker -> date it joined the index
    book_equity: pd.DataFrame | None = None   # $, point-in-time
    market_cap: pd.DataFrame | None = None    # $, point-in-time
    french: pd.DataFrame | None = None        # daily factor returns, decimals

    @property
    def returns(self) -> pd.DataFrame:
        return self.adj_close.pct_change(fill_method=None)


# --------------------------------------------------------------------------- universe
def load_constituents(refresh: bool = False, cache: Path | None = None) -> pd.DataFrame:
    path = (cache or cfg.DATA_DIR) / "constituents.csv"
    if refresh or not path.exists():
        resp = requests.get(CONSTITUENTS_URL, timeout=30)
        resp.raise_for_status()
        path.write_text(resp.text)
    df = pd.read_csv(path)
    df["ticker"] = df["Symbol"].str.replace(".", "-", regex=False)   # BRK.B -> BRK-B for Yahoo
    df["date_added"] = pd.to_datetime(df["Date added"], errors="coerce")
    # Keep one share class per issuer. GOOG and GOOGL are the same bet, and counting
    # both would double its weight and leak one class's residual into the other's.
    df = df.drop_duplicates("CIK", keep="first").set_index("ticker")
    return df.rename(columns={"GICS Sector": "sector", "CIK": "cik"})[["sector", "cik", "date_added"]]


# --------------------------------------------------------------------------- prices
def load_prices(tickers: list[str], refresh: bool = False, batch_size: int = 50, start: pd.Timestamp | None = None,
                end: pd.Timestamp | None = None, cache: Path | None = None) -> dict[str, pd.DataFrame]:
    """Return {field: date x ticker panel}. Uses unadjusted-for-dividends Close plus Adj Close.

    `end` is exclusive, as in yfinance.
    """
    path = (cache or cfg.DATA_DIR) / "prices.parquet"
    if refresh or not path.exists():
        import yfinance as yf
        end = end or pd.Timestamp.today().normalize()
        start = start or end - pd.DateOffset(years=cfg.YEARS_OF_HISTORY)

        def fetch(names):
            return yf.download(names, start=start, end=end, auto_adjust=False, actions=True,
                               group_by="column", progress=False, threads=True)

        frames, todo = [], list(tickers)
        for attempt in range(3):                     # Yahoo drops tickers when it is busy
            missing = []
            for i in range(0, len(todo), batch_size):
                batch = todo[i:i + batch_size]
                raw = fetch(batch)
                got = [t for t in batch if ("Close", t) in raw.columns and raw[("Close", t)].notna().any()]
                missing += [t for t in batch if t not in got]
                if got:
                    keep = [(f, t) for f in PRICE_FIELDS for t in got if (f, t) in raw.columns]
                    frames.append(raw[keep])
                time.sleep(1)
            todo = missing
            if not todo:
                break
            time.sleep(20 * (attempt + 1))
        if not frames:
            raise RuntimeError("Yahoo Finance returned no prices. Is query1.finance.yahoo.com reachable?")
        if len(todo) > 0.05 * len(tickers):          # do not cache a badly incomplete panel
            raise RuntimeError(f"Yahoo returned no data for {len(todo)} tickers; retry later: {todo[:10]}...")
        if todo:
            warnings.warn(f"No Yahoo data for {todo}; dropped from the universe")
        panel = pd.concat(frames, axis=1).sort_index()
        panel.columns = [f"{f}|{t}" for f, t in panel.columns]
        panel.to_parquet(path)
    flat = pd.read_parquet(path)
    flat.columns = pd.MultiIndex.from_tuples([c.split("|") for c in flat.columns])
    return {f: flat[f].sort_index(axis=1) for f in PRICE_FIELDS}


# --------------------------------------------------------------------------- Ken French
def parse_french_csv(text: str) -> pd.DataFrame:
    """Daily rows start with an 8-digit date; everything else is header or footer."""
    lines = text.splitlines()
    first = next(i for i, l in enumerate(lines) if l.strip()[:8].isdigit() and len(l.split(",")[0].strip()) == 8)
    names = [c.strip() for c in lines[first - 1].split(",")][1:]
    rows = [l.split(",") for l in lines[first:] if len(l.split(",")[0].strip()) == 8 and l.strip()[:8].isdigit()]
    out = pd.DataFrame([[float(x) for x in r[1:]] for r in rows], columns=names,
                       index=pd.to_datetime([r[0].strip() for r in rows]))
    return out.where(out > -99) / 100                # -99.99 marks missing; percent -> decimal


def load_french(refresh: bool = False) -> pd.DataFrame:
    path = cfg.DATA_DIR / "french_factors.parquet"
    if refresh or not path.exists():
        parts = []
        for name in ("F-F_Research_Data_5_Factors_2x3_daily", "F-F_Momentum_Factor_daily"):
            resp = requests.get(FRENCH_URL.format(name), timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                parts.append(parse_french_csv(z.read(z.namelist()[0]).decode("latin-1")))
        pd.concat(parts, axis=1, join="inner").to_parquet(path)
    return pd.read_parquet(path)


# --------------------------------------------------------------------------- SEC EDGAR
BOOK_TAGS = [("us-gaap", "StockholdersEquity"),
             ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")]
SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding"),      # filing cover page
              ("us-gaap", "CommonStockSharesOutstanding"),
              ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")]
# Berkshire reports Class-A-equivalent shares; one A share converts to 1,500 B shares.
SHARE_MULTIPLIER = {"BRK-B": 1500.0}
# A reorganised company often gets a new SEC registrant number, and its older filings stay
# under the old one. ticker -> old CIK, for one-for-one successions. Old filings are used
# only until the new registrant's first report.
PREDECESSOR_CIK = {
    "APA": 6769, "APO": 1411494, "AVGO": 1649338, "BG": 1144519, "BLK": 1364742, "CI": 701221,
    "DIS": 1001039, "MRVL": 1058057, "STE": 1624899, "TKO": 1091907, "TPL": 97517,
    "VTRS": 1623613, "XOM": 34088,
}


def extract_facts(facts: dict, tags: list[tuple[str, str]], ticker: str) -> pd.DataFrame:
    """Rows (ticker, tag, filed, end, value) from periodic reports, all tags kept."""
    rows = []
    for taxonomy, tag in tags:
        for values in facts.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).values():
            rows += [(ticker, tag, v["filed"], v["end"], float(v["val"])) for v in values
                     if str(v.get("form", "")).startswith(("10-K", "10-Q")) and v.get("val")]
    df = pd.DataFrame(rows, columns=["ticker", "tag", "filed", "end", "value"])
    return df.astype({"filed": "datetime64[ns]", "end": "datetime64[ns]"})


def as_known(facts: pd.DataFrame, tag: str) -> pd.DataFrame:
    """One row per ticker and filing date: the newest fiscal period known on that date.

    A filing also repeats prior-period comparatives, so take the latest `end` within
    each filing date, then drop filings about an older period than one already seen
    (late amendments).
    """
    f = facts[facts["tag"] == tag].sort_values(["ticker", "filed", "end"])
    f = f.drop_duplicates(["ticker", "filed"], keep="last")
    return f[f["end"] >= f.groupby("ticker")["end"].cummax()]


def to_daily(known: pd.DataFrame, dates: pd.DatetimeIndex, tickers, column: str = "value",
             max_age_days: int = 400) -> pd.DataFrame:
    """Step function that changes on the first trading day strictly AFTER the filing date.

    Many filings arrive after the close, so using them the same day would be look-ahead.
    Values older than `max_age_days` go missing rather than stale.
    """
    out = pd.DataFrame(np.nan, index=dates, columns=tickers)
    for ticker, g in known.groupby("ticker"):
        if ticker not in out.columns:
            continue
        pos = np.searchsorted(g["filed"].values, dates.values, side="left") - 1   # filed < date
        ok = pos >= 0
        age = np.full(len(dates), np.inf)
        age[ok] = (dates.values[ok] - g["filed"].values[pos[ok]]) / np.timedelta64(1, "D")
        out[ticker] = np.where(ok & (age <= max_age_days), g[column].values[np.maximum(pos, 0)], np.nan)
    return out


def first_available(panels: list[pd.DataFrame]) -> pd.DataFrame:
    """Cell by cell, the first non-missing value in priority order."""
    out = panels[0]
    for p in panels[1:]:
        out = out.fillna(p)
    return out


def splice_predecessor(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Old registrant's facts up to the new registrant's first filing, then the new ones only."""
    return pd.concat([old[old["filed"] < new["filed"].min()], new], ignore_index=True)


def load_edgar(cik: pd.Series, refresh: bool = False, cache: Path | None = None) -> pd.DataFrame:
    """Book equity and share-count facts for every issuer. A few minutes the first time.

    The SEC asks automated clients to identify themselves. Set SEC_USER_AGENT to
    "Your Name your@email" if the generic default is refused.
    """
    path = (cache or cfg.DATA_DIR) / "edgar_facts.parquet"
    if refresh or not path.exists():
        session = requests.Session()
        session.headers["User-Agent"] = os.environ.get("SEC_USER_AGENT", "factor-alpha-research/1.0")

        def fetch(item):
            ticker, c = item
            for attempt in range(3):
                try:
                    resp = session.get(EDGAR_URL.format(int(c)), timeout=60)
                except requests.ConnectionError:          # dropped connection: wait and retry
                    resp = None
                time.sleep(0.5)                           # 4 workers x 2 per second < the SEC's limit of 10
                if resp is not None and resp.status_code not in (429, 503):
                    break
                time.sleep(5 * (attempt + 1))
            if resp is not None and resp.status_code == 403:
                raise RuntimeError("SEC EDGAR refused the request (403). Set SEC_USER_AGENT; see README.")
            ok = resp is not None and resp.ok
            return ticker, extract_facts(resp.json(), BOOK_TAGS + SHARE_TAGS, ticker) if ok else None

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(fetch, cik.items()))
            old = dict(pool.map(fetch, [(t, c) for t, c in PREDECESSOR_CIK.items() if t in cik.index]))
        frames = [splice_predecessor(f, old[t]) if old.get(t) is not None else f
                  for t, f in results if f is not None]
        failed = [t for t, f in results if f is None]
        if len(failed) > 0.05 * len(cik):
            raise RuntimeError(f"EDGAR failed for {len(failed)} issuers; retry later")
        if failed:
            warnings.warn(f"No EDGAR facts for {failed}")
        pd.concat(frames, ignore_index=True).to_parquet(path)
    return pd.read_parquet(path)


def point_in_time_market_cap(facts: pd.DataFrame, close: pd.DataFrame, splits: pd.DataFrame,
                             volume: pd.DataFrame) -> pd.DataFrame:
    """Market cap = price actually quoted that day x latest filed share count.

    Yahoo's Close is adjusted for FUTURE splits, while the SEC share count is as filed,
    so multiplying them directly is wrong before every split. Undo Yahoo's adjustment,
    and roll the share count forward through splits since it was measured.
    """
    ratio = splits.reindex_like(close).fillna(0).replace(0, 1.0)
    cum_all = ratio.cumprod()
    quoted = close * (cum_all.iloc[-1] / cum_all)     # price as printed on the day

    # Yahoo encodes some spin-offs as odd "splits" (e.g. 1.25). Those move the price
    # but not the share count, so only clear-cut ratios roll shares forward.
    real = ratio.where((ratio >= 1.5) | (ratio <= 0.67), 1.0)
    cum_real = real.cumprod()

    panels = []
    for taxonomy, tag in SHARE_TAGS:
        known = as_known(facts, tag)
        known = known[known["ticker"].isin(close.columns)].copy()
        known["value"] *= known["ticker"].map(SHARE_MULTIPLIER).astype(float).fillna(1.0)
        # Cover-page counts are as of their own date. Financial-statement counts are
        # restated for splits up to the filing date, so that is their reference date.
        ref = known["end"] if taxonomy == "dei" else known["filed"]
        row = np.searchsorted(close.index.values, ref.values, side="right") - 1
        col = close.columns.get_indexer(known["ticker"])
        known["shares_base"] = known["value"] / np.where(row >= 0, cum_real.values[np.maximum(row, 0), col], 1.0)
        panels.append(to_daily(known, close.index, close.columns, "shares_base"))
    shares = first_available(panels) * cum_real

    cap = quoted * shares
    # Drop unit errors (thousands reported as units, one class only) with a check that
    # uses only past data: daily turnover of a large cap is never 0.01% or 25%.
    turnover = (close * volume).rolling(63, min_periods=20).median() / cap
    return cap.where((turnover >= 1e-4) & (turnover <= 0.25))


# --------------------------------------------------------------------------- assemble
def assemble(info: pd.DataFrame, px: dict[str, pd.DataFrame], facts: pd.DataFrame | None,
             french: pd.DataFrame | None = None) -> MarketData:
    """Turn the downloaded tables into aligned date x ticker panels."""
    dates = px["Close"].index[px["Close"][cfg.MARKET_TICKER].notna()]
    names = [t for t in px["Close"].columns if t != cfg.MARKET_TICKER]
    panel = {f: df.reindex(index=dates, columns=names) for f, df in px.items()}
    # No volume = no trade: Yahoo repeats an old quote, e.g. for foreign companies before their
    # US listing. A stale price would create fake zero returns, so treat it as missing.
    traded = panel["Volume"] > 0
    panel["Close"], panel["Adj Close"] = panel["Close"].where(traded), panel["Adj Close"].where(traded)

    book = cap = None
    if facts is not None:
        book = first_available([to_daily(as_known(facts, tag), dates, names) for _, tag in BOOK_TAGS])
        cap = point_in_time_market_cap(facts, panel["Close"], panel["Stock Splits"], panel["Volume"])
    return MarketData(
        close=panel["Close"], adj_close=panel["Adj Close"], volume=panel["Volume"],
        market=px["Adj Close"].loc[dates, cfg.MARKET_TICKER].pct_change(fill_method=None),
        sector=info.loc[names, "sector"], date_added=info.loc[names, "date_added"],
        book_equity=book, market_cap=cap, french=french)


def load_all(refresh: bool = False) -> MarketData:
    cfg.DATA_DIR.mkdir(exist_ok=True)
    info = load_constituents(refresh)
    px = load_prices(sorted(info.index) + [cfg.MARKET_TICKER], refresh)
    names = [t for t in px["Close"].columns if t != cfg.MARKET_TICKER]
    facts = french = None
    try:
        facts = load_edgar(info.loc[names, "cik"], refresh)
    except (requests.RequestException, RuntimeError) as err:
        warnings.warn(f"EDGAR unavailable ({err}). Falling back to price-based factors only: "
                      "no value factor, and dollar volume stands in for size.")
    try:
        french = load_french(refresh)
    except requests.RequestException as err:
        warnings.warn(f"Ken French library unavailable ({err}). Skipping that comparison.")
    return assemble(info, px, facts, french)
