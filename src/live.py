"""Live scorecard: lock each day's predictions before the outcome exists, then grade them.

    python -m src.live               # daily, after the US close
    python -m src.live --reference   # once: last stretch of the backtest, for comparison

Rules that keep the record honest:
  * Predictions made at the close of day t are written once, before the next session opens.
    A missed day stays missing. It is never filled in afterwards.
  * Every file's hash goes into live/manifest.csv, and each row's hash covers the row before
    it. Changing an old prediction breaks the chain, and the next run stops.
  * The model is fitted with the backtest's own code and settings, saved, and refitted every
    63 sessions. The list of stocks is fixed on the first day, so a company that is later
    dropped or taken over still counts.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import tempfile
import time
import warnings
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import requests
from pandas.tseries import holiday as hol
from pandas.tseries.offsets import CustomBusinessDay

from . import alpha, config as cfg, data, evaluate as ev
from .data import MarketData
from .factors import build_exposures
from .pipeline import MODELS
from .risk_model import fit_risk_model

NY = "America/New_York"
LABELS = ("raw", "neutral")
REFERENCE_DAYS = 63            # backtest days shown next to the live record
STOCK_DAYS = 63                # days of single-stock history kept on the page
LIVE_TAG = re.compile(r'(<script id="live" type="application/json">).*?(</script>)', re.S)


# --------------------------------------------------------------------------- clock
class NyseHolidays(hol.AbstractHolidayCalendar):
    """Regular full-day closures. One-off closures are missing, which only makes the deadline early."""
    rules = [
        hol.Holiday("New Year", month=1, day=1, observance=hol.sunday_to_monday),   # Saturday: no closure
        hol.USMartinLutherKingJr, hol.USPresidentsDay, hol.GoodFriday, hol.USMemorialDay,
        hol.Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=hol.nearest_workday),
        hol.Holiday("Independence Day", month=7, day=4, observance=hol.nearest_workday),
        hol.USLaborDay, hol.USThanksgivingDay,
        hol.Holiday("Christmas", month=12, day=25, observance=hol.nearest_workday),
    ]


SESSION = CustomBusinessDay(calendar=NyseHolidays())


def last_complete_session(now: pd.Timestamp) -> pd.Timestamp:
    """Latest session whose close has passed. Yahoo shows a moving bar during the day."""
    ny = now.tz_convert(NY)
    today = ny.tz_localize(None).normalize()
    closed = ny.time() >= pd.Timestamp("16:15").time()
    return SESSION.rollback(today if closed else today - pd.Timedelta(days=1))


def lock_deadline(session: pd.Timestamp) -> pd.Timestamp:
    """The next session's open, 9:30 New York time."""
    return (session + SESSION + pd.Timedelta(hours=9, minutes=30)).tz_localize(NY)


# --------------------------------------------------------------------------- append-only record
def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _row_hash(prev: str, row: dict) -> str:
    return _sha("|".join([prev, row["date"], row["locked_at"], row["model"], row["model_sha"], row["sha256"]]).encode())


def _model_sha(folder: Path) -> str:
    return _sha(b"".join(p.read_bytes() for p in sorted(folder.iterdir())))


def read_manifest(root: Path) -> pd.DataFrame:
    """The list of locked predictions, after checking that nothing was changed."""
    path = root / "manifest.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "locked_at", "model", "model_sha", "sha256", "chain"])
    m = pd.read_csv(path, dtype=str)
    prev = ""
    for row in m.to_dict("records"):
        f = root / "predictions" / f"{row['date']}.parquet"
        if (not f.exists() or _sha(f.read_bytes()) != row["sha256"] or _row_hash(prev, row) != row["chain"]
                or _model_sha(root / "models" / row["model"]) != row["model_sha"]):
            raise RuntimeError(f"The locked record for {row['date']} has been changed. Stopping.")
        prev = row["chain"]
    return m


def lock(root: Path, session: pd.Timestamp, table: pd.DataFrame, model: str, now: pd.Timestamp) -> None:
    """Write one day's predictions. Refuses to overwrite and refuses to be late."""
    m, day = read_manifest(root), f"{session:%Y-%m-%d}"
    if day in set(m["date"]):
        raise RuntimeError(f"{day} is already locked")
    if len(m) and day < m["date"].iloc[-1]:
        raise RuntimeError(f"{day} is older than the latest locked day")
    if now >= lock_deadline(session):
        raise RuntimeError(f"Too late to lock {day}: its outcome has started")
    path = root / "predictions" / f"{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    row = {"date": day, "locked_at": f"{now.tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}", "model": model,
           "model_sha": _model_sha(root / "models" / model), "sha256": _sha(path.read_bytes())}
    row["chain"] = _row_hash(m["chain"].iloc[-1] if len(m) else "", row)
    _replace(root / "manifest.csv", pd.concat([m, pd.DataFrame([row])]).to_csv(index=False).encode())


def _replace(path: Path, raw: bytes) -> None:
    """Write beside the target, then swap, so a crash cannot leave half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


# --------------------------------------------------------------------------- model
def return_per_rank(residuals: pd.DataFrame, usable: pd.DataFrame, horizon: int, rows: np.ndarray) -> float:
    """Residual return that goes with one full unit of rank, over the training rows.

    The models predict a rank between -0.5 and 0.5. This turns it into a return, using only
    how spread out returns were. It says nothing about whether the model was right.
    """
    y = alpha.forward_sum(residuals, horizon).iloc[rows]
    r = alpha.rank_rows(y, usable.iloc[rows] & y.notna())
    y = y.where(r.notna())
    y, r = y.sub(y.mean(axis=1), axis=0), r.sub(r.mean(axis=1), axis=0)
    return float((y * r).sum().sum() / (r ** 2).sum().sum())


def fit_models(root: Path, name: str, feats: dict, residuals: pd.DataFrame, valid: pd.DataFrame) -> None:
    """Fit on everything known at the last row, exactly as a walk-forward fold starting there."""
    X, ok, first = alpha.model_inputs(feats, valid)
    usable = pd.DataFrame(ok, valid.index, valid.columns)
    folder = root / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"fitted_on": name, "features": list(feats), "ridge": {}, "return_per_rank": {}}
    for h in cfg.HORIZONS:
        rows = np.arange(first, len(valid) - 1 - h)                 # purged: labels end before the last row
        thin = rows[::-1][::cfg.TRAIN_DATE_STEP]
        target = alpha.forward_sum(residuals, h)
        y = alpha.rank_rows(target, usable & target.notna()).values
        m = ok[thin] & np.isfinite(y[thin])
        ridge = alpha.make_model("ridge").fit(X[thin][m], y[thin][m])
        spec["ridge"][str(h)] = {"coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_)}
        spec["return_per_rank"][str(h)] = return_per_rank(residuals, usable, h, rows)
        lgbm = alpha.make_model("lgbm").fit(X[thin][m], y[thin][m])
        (folder / f"lgbm_{h}d.txt").write_text(lgbm.booster_.model_to_string())
    (folder / "model.json").write_text(json.dumps(spec, indent=1))


def predict_last_row(root: Path, name: str, feats: dict, exp) -> pd.DataFrame:
    """Predictions for the last row: one line per stock, model and horizon."""
    folder = root / "models" / name
    spec = json.loads((folder / "model.json").read_text())
    X, ok, _ = alpha.model_inputs({k: feats[k].iloc[[-1]] for k in spec["features"]}, exp.valid.iloc[[-1]])
    names, x = exp.valid.columns[ok[0]], X[0, ok[0]]
    last = dataclasses.replace(exp, styles={k: v.iloc[[-1]] for k, v in exp.styles.items()},
                               cap=exp.cap.iloc[[-1]], valid=exp.valid.iloc[[-1]])
    out = []
    for model in MODELS:
        for h in cfg.HORIZONS:
            if model == "ridge":
                p = x @ np.array(spec["ridge"][str(h)]["coef"]) + spec["ridge"][str(h)]["intercept"]
            else:
                p = lightgbm.Booster(model_file=str(folder / f"lgbm_{h}d.txt")).predict(x)
            score = pd.DataFrame([p], index=exp.valid.index[[-1]], columns=names).reindex(columns=exp.valid.columns)
            neutral = ev.neutralize(score, last)
            out.append(pd.DataFrame({"ticker": names, "model": model, "horizon": h,
                                     "raw": p, "neutral": neutral[names].values[0],
                                     "return_per_rank": spec["return_per_rank"][str(h)]}))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- outcomes
def record_residuals(root: Path, residuals: pd.DataFrame, first: pd.Timestamp) -> pd.DataFrame:
    """Store the realised daily residuals after the first locked day.

    The last few sessions may be corrected (Yahoo can post a dividend late); older rows are
    frozen. A stock that vanishes from Yahoo keeps the values already stored.
    """
    folder = root / "residuals"                                     # one small file per month
    folder.mkdir(exist_ok=True)
    files = sorted(folder.glob("*.parquet"))
    new = residuals.loc[residuals.index > first].astype("float32")
    if files:
        old = pd.concat([pd.read_parquet(f) for f in files])
        settled = old.index[:-cfg.SETTLE_DAYS]
        new = pd.concat([old.loc[settled], new.loc[~new.index.isin(settled)].combine_first(old.drop(settled))])
    new = new.sort_index()
    for month, x in new.groupby(new.index.strftime("%Y-%m")):
        path = folder / f"{month}.parquet"
        if not path.exists() or not pd.read_parquet(path).equals(x):
            x.to_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    return new.astype(float)


def grade(score: pd.Series, unit: float, future: pd.DataFrame) -> dict:
    """Compare one day's scores with the residual returns that followed (`future`: days x tickers).

    A stock that stops trading is graded on the days it did trade, because dropping it would
    hide takeovers and failures.
    """
    actual = future.reindex(columns=score.index).sum(min_count=1)
    q = ev.quantile_labels(score.to_frame().T).iloc[0]
    top, bottom = q == cfg.N_QUANTILES, q == 1
    out = {"pred": (score[top].mean() - score[bottom].mean()) * unit, "act": np.nan, "ic": np.nan, "gaps": 0}
    if len(future):
        out["act"] = actual[top].mean() - actual[bottom].mean()
        out["ic"] = score.corr(actual, method="spearman")
        out["gaps"] = int(future.reindex(columns=score.index).isna().any().sum())
    return out


# --------------------------------------------------------------------------- page data
def _bps(x) -> list:
    """Returns as basis points with one decimal; missing as null."""
    return [None if not np.isfinite(v) else round(float(v) * 1e4, 1) for v in np.asarray(x, dtype=float)]


def _num(v, digits: int = 4):
    return None if not np.isfinite(v) else round(float(v), digits)


def build_reference(d: MarketData, predictions: dict) -> dict:
    """The end of the backtest graded the same way, so live results have a yardstick."""
    exp = build_exposures(d)
    resid = fit_risk_model(d.returns, exp).residuals
    _, ok, first = alpha.model_inputs(alpha.build_features(d, resid), exp.valid)
    usable, out = pd.DataFrame(ok, exp.valid.index, exp.valid.columns), {}
    for (model, h), raw in predictions.items():
        end = len(resid) - h                                        # last day with a full outcome
        rows = np.arange(end - REFERENCE_DAYS, end)
        unit = return_per_rank(resid, usable, h, np.arange(first, rows[0] - h))
        fwd = alpha.forward_sum(resid, h)
        for label, sig in (("raw", raw), ("neutral", ev.neutralize(raw, exp))):
            g = [grade(sig.iloc[t].dropna(), unit, resid.iloc[t + 1:t + 1 + h]) for t in rows]
            ic = ev.daily_ic(sig, fwd)
            out[f"{model}|{h}|{label}"] = {
                "dates": [f"{x:%Y-%m-%d}" for x in resid.index[rows]],
                "pred": _bps([x["pred"] for x in g]), "act": _bps([x["act"] for x in g]),
                "ic": _num(ic.mean()), "up": _num((ic > 0).mean(), 3),
                "t": _num(ev.newey_west_t(ic, h), 2), "days": len(ic)}
    return out


def build_payload(root: Path, residuals: pd.DataFrame, now: pd.Timestamp) -> dict:
    """Everything the live section of the dashboard shows."""
    m = read_manifest(root)
    locked = pd.to_datetime(m["date"])
    tables = {t: pd.read_parquet(root / "predictions" / f"{t:%Y-%m-%d}.parquet") for t in locked}
    days = pd.DatetimeIndex([locked.iloc[0]]).append(residuals.index)      # every session since the start
    tickers = sorted(set().union(*(t["ticker"] for t in tables.values())))
    at = dict(zip(locked, m["locked_at"]))
    specs, shown = {}, days[-STOCK_DAYS:]
    for model in MODELS:
        for h in cfg.HORIZONS:
            for label in LABELS:
                rows, stock = [], []
                for t in days:
                    if t not in tables:                                   # missed day: leave a gap
                        rows.append({"pred": np.nan, "act": np.nan, "ic": np.nan, "gaps": 0})
                        stock += [[None] * len(tickers)] if t in shown else []
                        continue
                    x = tables[t].query("model == @model and horizon == @h").set_index("ticker")
                    unit = x["return_per_rank"].iloc[0]
                    rows.append(grade(x[label], unit, residuals.loc[residuals.index > t].iloc[:h]))
                    stock += [_bps(x[label].reindex(tickers) * unit)] if t in shown else []
                specs[f"{model}|{h}|{label}"] = {
                    "pred": _bps([r["pred"] for r in rows]), "act": _bps([r["act"] for r in rows]),
                    "ic": [_num(r["ic"]) for r in rows], "gaps": [r["gaps"] for r in rows], "stock": stock}
    actual = {h: [_bps(residuals.loc[residuals.index > t].iloc[:h].reindex(columns=tickers).sum(min_count=1))
                  for t in shown] for h in cfg.HORIZONS}
    ref = root / "backtest_reference.json"
    return {
        "updated": f"{now.tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}", "dates": [f"{t:%Y-%m-%d}" for t in days],
        "lockedAt": [at.get(t) for t in days], "elapsed": [len(days) - 1 - i for i in range(len(days))],
        "model": m["model"].iloc[-1], "tickers": tickers, "specs": specs, "actual": actual,
        "back": json.loads(ref.read_text()) if ref.exists() else None,
    }


def inject(page: str, payload: dict | None) -> str:
    """Swap the live data inside an already built dashboard. The backtest part is untouched."""
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page, n = LIVE_TAG.subn(lambda m: m[1] + text + m[2], page)
    if n != 1:
        raise RuntimeError("dashboard.html has no live section; rebuild it with python -m src.dashboard")
    return page


# --------------------------------------------------------------------------- daily run
def clip(d: MarketData, last: pd.Timestamp) -> MarketData:
    """Drop everything after `last`."""
    panels = {f.name: getattr(d, f.name) for f in dataclasses.fields(d) if f.name not in ("sector", "date_added")}
    return dataclasses.replace(d, **{k: v.loc[:last] for k, v in panels.items() if v is not None})


def update(d: MarketData, root: Path, now: pd.Timestamp, log=print) -> dict:
    """Record new outcomes, lock the latest session if there is still time, and return the page data."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(root)                                  # stops here if history was edited
    last = last_complete_session(now)
    if last not in d.close.index:
        raise RuntimeError(f"Yahoo has no prices for {last:%Y-%m-%d} yet. Try again later.")
    d = clip(d, last)
    day = f"{last:%Y-%m-%d}"

    have = d.close.notna().sum(axis=1)
    if have.iloc[-1] < cfg.MIN_COVERAGE * have.iloc[-2]:
        raise RuntimeError(f"Only {have.iloc[-1]} of {have.iloc[-2]} stocks have a price for {day}. Try again later.")
    if len(manifest):
        before = pd.read_parquet(root / "predictions" / f"{manifest['date'].iloc[-1]}.parquet")["ticker"].nunique()
        if have.iloc[-1] < cfg.MIN_COVERAGE * before:
            raise RuntimeError(f"Only {have.iloc[-1]} stocks downloaded, against {before} last time. Try again later.")

    exp = build_exposures(d)
    resid = fit_risk_model(d.returns, exp).residuals
    feats = alpha.build_features(d, resid)

    if day in set(manifest["date"]):
        log(f"{day}: already locked, no new session")
    elif now >= lock_deadline(last):
        log(f"{day}: NOT locked. The next session had already opened, so this day stays missing")
    else:
        model = manifest["model"].iloc[-1] if len(manifest) else None
        if model is None or (d.close.index > pd.Timestamp(model)).sum() >= cfg.RETRAIN_EVERY:
            model = day
            fit_models(root, model, feats, resid, exp.valid)
            log(f"{day}: models refitted")
        table = predict_last_row(root, model, feats, exp)
        lock(root, last, table, model, now)
        log(f"{day}: locked {table['ticker'].nunique()} stocks, model of {model}")

    manifest = read_manifest(root)
    if manifest.empty:
        raise RuntimeError("Nothing is locked yet. Run again after the next close.")
    stored = record_residuals(root, resid, pd.Timestamp(manifest["date"].iloc[0]))
    log(f"outcomes recorded for {len(stored)} sessions")
    return build_payload(root, stored, now)


def download(root: Path, now: pd.Timestamp) -> MarketData:
    """Fresh prices for the fixed stock list. The backtest's own cache in data/ is not touched."""
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    fixed = root / "universe.csv"
    if not fixed.exists():
        fixed.write_bytes((cfg.DATA_DIR / "constituents.csv").read_bytes())
        (root / "start.txt").write_text(f"{data.load_prices([])['Close'].index[0]:%Y-%m-%d}")
    (cache / "constituents.csv").write_bytes(fixed.read_bytes())
    info = data.load_constituents(cache=cache)
    start = pd.Timestamp((root / "start.txt").read_text())          # same first day as the backtest
    tomorrow = now.tz_convert(NY).tz_localize(None).normalize() + pd.Timedelta(days=1)
    with tempfile.TemporaryDirectory() as tmp:
        px = data.load_prices(sorted(info.index) + [cfg.MARKET_TICKER], True, start=start, end=tomorrow,
                              cache=Path(tmp))
    facts = cache / "edgar_facts.parquet"
    if not facts.exists() or time.time() - facts.stat().st_mtime > cfg.FACTS_MAX_AGE_DAYS * 86400:
        try:
            data.load_edgar(info["cik"], True, cache=cache)
        except (requests.RequestException, RuntimeError) as err:
            if not facts.exists():
                raise
            warnings.warn(f"SEC refresh failed ({err}); using last week's filings")
    return data.assemble(info, px, pd.read_parquet(facts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", action="store_true", help="rebuild the backtest comparison from outputs/")
    root, out = cfg.LIVE_DIR, cfg.ROOT / "outputs"
    if ap.parse_args().reference:
        d = data.load_all()
        predictions = {(m, h): pd.read_parquet(out / f"predictions_{m}_{h}d.parquet").astype(float)
                       .reindex(index=d.close.index, columns=d.close.columns) for m in MODELS for h in cfg.HORIZONS}
        root.mkdir(exist_ok=True)
        (root / "backtest_reference.json").write_text(json.dumps(build_reference(d, predictions), allow_nan=False))
        return
    now = pd.Timestamp.now(tz="UTC")
    payload = update(download(root, now), root, now)
    _replace(root / "live.json", json.dumps(payload, allow_nan=False).encode())
    page = out / "dashboard.html"
    _replace(page, inject(page.read_text(encoding="utf-8"), payload).encode())
    print("dashboard:", page)


if __name__ == "__main__":
    main()
