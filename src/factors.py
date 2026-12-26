"""Daily factor exposures. A row dated t uses only data available at the close of t."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg
from .data import MarketData


@dataclass
class Exposures:
    styles: dict[str, pd.DataFrame]   # standardised style exposures, date x ticker
    raw: dict[str, pd.DataFrame]      # the same before winsorising and z-scoring
    sectors: pd.DataFrame             # ticker x sector dummies
    cap: pd.DataFrame                 # market cap (or proxy) used for weights
    valid: pd.DataFrame               # True where the stock is in that day's cross-section


def winsorize_rows(x: pd.DataFrame, limits=cfg.WINSOR) -> pd.DataFrame:
    """Clip each date's cross-section at the given percentiles."""
    lo, hi = x.quantile(limits[0], axis=1), x.quantile(limits[1], axis=1)
    return x.clip(lower=lo, upper=hi, axis=0)


def zscore_rows(x: pd.DataFrame, weights: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-date z-score. With weights, centre on the weighted mean (the Barra convention).

    Centring on the cap-weighted mean gives the cap-weighted market zero style exposure,
    so the regression intercept is a clean market factor.
    """
    if weights is None:
        mean = x.mean(axis=1)
    else:
        w = weights.where(x.notna())
        mean = (x * w).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)
    return x.sub(mean, axis=0).div(x.std(axis=1), axis=0)


def rolling_beta(returns: pd.DataFrame, market: pd.Series, window: int) -> pd.DataFrame:
    """OLS beta to the market over a trailing window."""
    minp = int(window * 0.8)
    m = pd.DataFrame(np.broadcast_to(market.values[:, None], returns.shape),
                     index=returns.index, columns=returns.columns).where(returns.notna())
    r = returns.where(m.notna())
    mean = lambda x: x.rolling(window, min_periods=minp).mean()
    return (mean(r * m) - mean(r) * mean(m)) / (mean(m * m) - mean(m) ** 2)


def fill_cap_from_dollar_volume(cap: pd.DataFrame | None, dollar_volume: pd.DataFrame) -> pd.DataFrame:
    """Fill missing market caps from that day's cross-sectional fit of log cap on log $ volume.

    Without any market caps, dollar volume itself is the size proxy.
    """
    if cap is None:
        return dollar_volume
    x, y = np.log(dollar_volume), np.log(cap)
    xo = x.where(y.notna())
    dx, dy = xo.sub(xo.mean(axis=1), axis=0), y.sub(y.mean(axis=1), axis=0)
    slope = (dx * dy).sum(axis=1) / (dx ** 2).sum(axis=1).replace(0, np.nan)
    fitted = x.sub(xo.mean(axis=1), axis=0).mul(slope, axis=0).add(y.mean(axis=1), axis=0)
    return cap.fillna(np.exp(fitted))


def build_exposures(d: MarketData) -> Exposures:
    ret, px = d.returns, d.adj_close
    dollar_volume = (d.close * d.volume).rolling(63, min_periods=40).mean()
    dollar_volume = dollar_volume.where(dollar_volume > 0)
    cap = fill_cap_from_dollar_volume(d.market_cap, dollar_volume)

    raw = {
        "beta": rolling_beta(ret, d.market, cfg.BETA_WINDOW),
        "size": np.log(cap),
        "momentum": px.shift(cfg.MOM_SKIP) / px.shift(cfg.MOM_LONG) - 1,   # skips the last month
        "reversal": px / px.shift(cfg.REVERSAL_WINDOW) - 1,                # plain 1-month return
        "volatility": ret.rolling(cfg.VOL_WINDOW, min_periods=50).std(),
    }
    # Every price-based exposure must exist. A missing book value is tolerated below.
    valid = pd.concat({k: v.notna() for k, v in raw.items()}).groupby(level=1).all()
    valid = valid.reindex(index=ret.index, columns=ret.columns)
    valid = valid.mul(valid.sum(axis=1) >= cfg.MIN_STOCKS, axis=0).astype(bool)

    if d.book_equity is not None and d.market_cap is not None:
        # Uses the reported cap only, never the proxy: a proxy B/P would be noise.
        raw["value"] = d.book_equity / d.market_cap

    w = cap.where(valid)
    styles = {k: zscore_rows(winsorize_rows(v.where(valid)), w) for k, v in raw.items()}
    if "value" in styles:
        styles["value"] = styles["value"].fillna(0.0).where(valid)   # missing = neutral
    sectors = pd.get_dummies(d.sector).astype(float).reindex(ret.columns)
    return Exposures(styles, raw, sectors, cap, valid)
