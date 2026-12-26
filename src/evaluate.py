"""Is there any alpha, does it survive factor neutralisation, and does it survive costs?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .alpha import forward_sum
from .factors import Exposures
from .risk_model import design_matrix


# --------------------------------------------------------------------------- IC
def daily_ic(signal: pd.DataFrame, outcome: pd.DataFrame, rank: bool = True) -> pd.Series:
    """Cross-sectional correlation per date (Spearman if rank, else Pearson)."""
    ok = signal.notna() & outcome.notna()
    a, b = signal.where(ok), outcome.where(ok)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1)).replace(0, np.nan)
    return ic.where(ok.sum(axis=1) >= cfg.MIN_STOCKS).dropna()


def newey_west_t(x: pd.Series, lags: int) -> float:
    """t-stat of the mean, allowing autocorrelation up to `lags` (Bartlett weights).

    Forward h-day outcomes on consecutive days share h-1 days, so daily ICs are
    strongly autocorrelated and the ordinary t-stat is inflated.
    """
    v = np.asarray(x) - np.mean(x)
    n = len(v)
    lrv = v @ v / n + sum(2 * (1 - k / (lags + 1)) * (v[k:] @ v[:-k]) / n for k in range(1, lags + 1))
    return float(np.mean(x) / np.sqrt(lrv / n))


def ic_summary(signal: pd.DataFrame, outcome: pd.DataFrame, horizon: int) -> dict:
    ic, ric = daily_ic(signal, outcome, rank=False), daily_ic(signal, outcome)
    return {
        "ic_mean": ic.mean(), "rank_ic_mean": ric.mean(), "rank_ic_std": ric.std(),
        "t_naive": ric.mean() / ric.std() * np.sqrt(len(ric)),
        "t_newey_west": newey_west_t(ric, horizon),
        "icir_daily": ric.mean() / ric.std(),
        "pct_days_positive": (ric > 0).mean(), "days": len(ric),
    }


def ic_decay(signal: pd.DataFrame, residuals: pd.DataFrame) -> pd.Series:
    """Mean rank IC against cumulative forward residual returns of growing length."""
    return pd.Series({h: daily_ic(signal, forward_sum(residuals, h)).mean() for h in cfg.DECAY_HORIZONS})


# --------------------------------------------------------------------------- neutralisation
def neutralize(signal: pd.DataFrame, exp: Exposures) -> pd.DataFrame:
    """Regress the signal on that day's factor exposures and sectors; keep the residual."""
    s = signal.values
    out = np.full(s.shape, np.nan)
    for t in range(len(s)):
        mask = exp.valid.values[t] & np.isfinite(s[t])
        if mask.sum() < cfg.MIN_STOCKS:
            continue
        X, _ = design_matrix(exp, t, mask)
        coef = np.linalg.lstsq(X, s[t, mask], rcond=None)[0]   # handles the collinear dummies
        out[t, mask] = s[t, mask] - X @ coef
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def r2_on_factors(signal: pd.DataFrame, neutral: pd.DataFrame) -> float:
    """Average share of the signal's cross-sectional variance that was factor exposure."""
    return float(1 - (neutral.var(axis=1) / signal.var(axis=1)).mean())


# --------------------------------------------------------------------------- portfolios
def quantile_labels(signal: pd.DataFrame, q: int = cfg.N_QUANTILES) -> pd.DataFrame:
    """1 = lowest signal ... q = highest."""
    pct = signal.rank(axis=1, pct=True, method="first")
    return np.ceil(pct * q).clip(1, q)


def quantile_means(signal: pd.DataFrame, outcome: pd.DataFrame) -> pd.Series:
    """Mean forward outcome per quantile: average across stocks, then across days."""
    lab = quantile_labels(signal.where(outcome.notna()))
    return pd.Series({k: outcome.where(lab == k).mean(axis=1).mean() for k in range(1, cfg.N_QUANTILES + 1)})


def long_short_weights(signal: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Equal-weight Q5 minus Q1, $1 long and $1 short, held `horizon` days.

    One tranche of 1/h is opened every day and closed h days later (Jegadeesh-Titman),
    so nothing depends on a lucky rebalance day.
    """
    lab = quantile_labels(signal)
    long, short = (lab == cfg.N_QUANTILES).astype(float), (lab == 1).astype(float)
    w = (long.div(long.sum(axis=1).replace(0, np.nan), axis=0)
         - short.div(short.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0.0)
    return w.rolling(horizon, min_periods=1).mean()


def long_short_pnl(signal: pd.DataFrame, returns: pd.DataFrame, horizon: int, lag: int = 0,
                   cost: float = cfg.COST_PER_SIDE) -> pd.DataFrame:
    """Daily gross and net P&L per $1 long / $1 short. Weights set at t earn the return of t+1.

    `lag` delays execution by extra days. Turnover is dollars traded per $1 of one side,
    buys plus sells, and each traded dollar pays `cost`. Drift within the holding period
    is ignored, which slightly understates trading.
    """
    live = signal.notna().any(axis=1)
    w = long_short_weights(signal, horizon).loc[live.idxmax():]
    traded = w.diff().abs().sum(axis=1)
    traded.iloc[0] = w.iloc[0].abs().sum()
    out = pd.DataFrame({
        "gross": (w.shift(1 + lag) * returns.reindex_like(w)).sum(axis=1),
        "turnover": traded.shift(1 + lag),
    }).iloc[1 + lag:]
    out["net"] = out["gross"] - cost * out["turnover"]
    return out


def pnl_summary(pnl: pd.DataFrame) -> dict:
    ann = lambda x: x.mean() * 252
    sharpe = lambda x: x.mean() / x.std() * np.sqrt(252)
    cum = pnl["net"].cumsum()
    return {
        "gross_ann": ann(pnl["gross"]), "gross_sharpe": sharpe(pnl["gross"]),
        "turnover_daily": pnl["turnover"].mean(),
        "net_ann": ann(pnl["net"]), "net_sharpe": sharpe(pnl["net"]),
        "net_max_drawdown": (cum - cum.cummax().clip(lower=0)).min(),
        "breakeven_bps": pnl["gross"].mean() / pnl["turnover"].mean() * 1e4,
    }


def french_alpha(pnl: pd.Series, french: pd.DataFrame, lags: int = 5) -> dict:
    """Regress daily P&L on FF5 + momentum; an outside check on our own neutralisation."""
    cols = [c for c in french.columns if c != "RF"]
    j = pd.concat([pnl.rename("pnl"), french[cols]], axis=1, join="inner").dropna()
    X = np.column_stack([np.ones(len(j)), j[cols].values])
    y = j["pnl"].values
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    bread = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(bread @ S @ bread))
    return {"alpha_ann": b[0] * 252, "alpha_t": b[0] / se[0],
            "r2": 1 - e @ e / ((y - y.mean()) @ (y - y.mean())), "days": len(j)}
