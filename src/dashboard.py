"""Interactive signal dashboard: one self-contained HTML file, no server needed.

    python run_all.py && python -m src.dashboard

Python exports daily series; the page recomputes every figure for the chosen date range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as cfg, data, evaluate as ev, synthetic
from .alpha import build_features, forward_sum
from .data import MarketData
from .factors import build_exposures
from .pipeline import MODELS, verdict
from .risk_model import fit_risk_model

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
HISTORY_WEEKS = 52


def _nums(x, digits: int = 4) -> list:
    """JSON-safe list: rounded to significant digits, missing values as null."""
    return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in np.asarray(x, dtype=float)]


def _percentile(row: pd.Series) -> list:
    return [None if pd.isna(v) else int(round(v * 100)) for v in row.rank(pct=True)]


def quantile_daily(signal: pd.DataFrame, outcome: pd.DataFrame) -> pd.DataFrame:
    """Average forward outcome of each quantile, per day (date x quantile)."""
    lab = ev.quantile_labels(signal.where(outcome.notna()))
    return pd.DataFrame({k: outcome.where(lab == k).mean(axis=1) for k in range(1, cfg.N_QUANTILES + 1)})


def build_payload(d: MarketData, predictions: dict, summary: pd.DataFrame, simulated: bool) -> dict:
    """`predictions` maps (model, horizon) to a date x ticker panel; `summary` is the pipeline's table."""
    exp = build_exposures(d)
    resid = fit_risk_model(d.returns, exp).residuals
    features = build_features(d, resid)
    n_tests = len(cfg.HORIZONS) * len(features) + len(predictions)      # as in pipeline.run
    hurdle = max(3.0, float(norm.ppf(1 - 0.05 / 2 / n_tests)))

    live = pd.concat([p.notna().any(axis=1) for p in predictions.values()], axis=1).any(axis=1)
    dates = live.index[live]
    last = dates[-1]
    weeks = dates[::-1][::5][:HISTORY_WEEKS][::-1]           # every 5th day, ending on the latest

    specs = {}
    for (model, h), raw in predictions.items():
        for label, sig in (("raw", raw), ("neutral", ev.neutralize(raw, exp))):
            s = sig.loc[dates]
            q = quantile_daily(s, forward_sum(resid, h).loc[dates])
            pnl = ev.long_short_pnl(sig, resid, h).reindex(dates)
            specs[f"{model}|{h}|{label}"] = {
                "ic": {k: _nums(ev.daily_ic(s, forward_sum(resid, k).loc[dates]).reindex(dates), 3)
                       for k in sorted({*cfg.DECAY_HORIZONS, h})},
                "gross": _nums(pnl["gross"]), "net": _nums(pnl["net"]), "turnover": _nums(pnl["turnover"], 3),
                "quintiles": [_nums(q[k], 3) for k in q],
                "rank": [_percentile(s.loc[w]) for w in weeks],
                "verdict": verdict(summary.loc[(model, h, "neutral")], hurdle),
            }
    return {
        "simulated": simulated, "hurdle": round(hurdle, 2), "costBps": cfg.COST_PER_SIDE * 1e4,
        "dates": [f"{x:%Y-%m-%d}" for x in dates], "weeks": [f"{x:%Y-%m-%d}" for x in weeks],
        "tickers": list(d.close.columns), "sectors": [str(d.sector[t]) for t in d.close.columns],
        "features": {k: _percentile(v.loc[last].where(exp.valid.loc[last])) for k, v in features.items()},
        "exposures": {k: _nums(v.loc[last], 3) for k, v in exp.styles.items()},
        "specs": specs,
    }


def write_dashboard(d: MarketData, out_dir: Path, simulated: bool = False) -> Path:
    """Build the page from what run_all.py saved in `out_dir`."""
    summary = pd.read_csv(out_dir / "summary.csv").set_index(["model", "horizon", "signal"]).sort_index()
    predictions = {}
    for h in cfg.HORIZONS:
        for m in MODELS:
            p = pd.read_parquet(out_dir / f"predictions_{m}_{h}d.parquet").astype(float)
            predictions[m, h] = p.reindex(index=d.close.index, columns=d.close.columns)
    payload = json.dumps(build_payload(d, predictions, summary, simulated), separators=(",", ":"), allow_nan=False)
    live = cfg.LIVE_DIR / "live.json"                         # written by src/live.py; hidden when absent
    live = live.read_text() if live.exists() and not simulated else "null"
    page = TEMPLATE.read_text(encoding="utf-8").replace("__LIVE__", live.replace("</", "<\\/"))
    page = page.replace("__PAYLOAD__", payload.replace("</", "<\\/"))
    path = out_dir / "dashboard.html"
    path.write_text(page, encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build outputs/dashboard.html. Run run_all.py first.")
    ap.add_argument("--simulated", action="store_true", help="use the output of run_all.py --simulated")
    sim = ap.parse_args().simulated
    market = synthetic.make_market(reversal=0.02) if sim else data.load_all()
    print(write_dashboard(market, cfg.ROOT / ("outputs_simulated" if sim else "outputs"), sim))
