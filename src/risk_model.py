"""Cross-sectional (Barra-style) factor model.

Each day t:   r[i, t+1] = market + sum_k X[i,k,t] * f[k, t+1] + sector + e[i, t+1]

fitted by weighted least squares with weights sqrt(market cap). Exposures come first and
returns second, so factor returns are out-of-sample with respect to the exposures.
Outputs are indexed by the date of the RETURN: residual[d] is known at the close of d.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .factors import Exposures


@dataclass
class RiskModel:
    factor_returns: pd.DataFrame   # date x factor
    tstats: pd.DataFrame           # date x factor
    residuals: pd.DataFrame        # date x ticker, "idiosyncratic" return
    r2: pd.Series                  # weighted R^2 of each day's regression


def design_matrix(exp: Exposures, t: int, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """[market intercept | styles | all sectors] for the stocks in `mask` on row t."""
    styles = np.column_stack([v.values[t, mask] for v in exp.styles.values()])
    sect = exp.sectors.values[mask]
    X = np.column_stack([np.ones(mask.sum()), styles, sect])
    return X, ["market", *exp.styles, *exp.sectors.columns]


def sector_restriction(X: np.ndarray, cap: np.ndarray, n_sectors: int) -> tuple[np.ndarray, np.ndarray]:
    """Matrix R with f = R g, imposing: cap-weighted sector returns sum to zero.

    An intercept plus every sector dummy is perfectly collinear. This is Barra's fix:
    the market keeps the common move and sectors are returns relative to it.
    Sectors with no stock that day are left out (their return is zero).
    """
    K = X.shape[1]
    first = K - n_sectors
    c = cap @ X[:, first:]
    live = [first + j for j in range(n_sectors) if c[j] > 0]
    last = live[-1]
    free = list(range(first)) + live[:-1]
    R = np.zeros((K, len(free)))
    R[free, np.arange(len(free))] = 1.0
    for col, j in enumerate(free):
        if j >= first:
            R[last, col] = -c[j - first] / c[last - first]
    return R, np.array(live)


def fit_risk_model(returns: pd.DataFrame, exp: Exposures) -> RiskModel:
    dates, names = returns.index, None
    r = returns.values
    n_sectors = exp.sectors.shape[1]
    F, T, R2 = {}, {}, {}
    resid = np.full(r.shape, np.nan)

    for t in range(len(dates) - 1):
        mask = exp.valid.values[t] & np.isfinite(r[t + 1])
        if mask.sum() == 0:
            continue
        X, names = design_matrix(exp, t, mask)
        y, cap = r[t + 1, mask], exp.cap.values[t, mask]
        w = np.sqrt(cap)
        w /= w.sum()

        R, _ = sector_restriction(X, cap, n_sectors)
        Z = X @ R
        A = np.linalg.inv(Z.T @ (w[:, None] * Z))
        g = A @ (Z.T @ (w * y))
        f = R @ g
        e = y - X @ f

        # Heteroskedasticity-robust (White) covariance, mapped back to all factors.
        meat = (Z * (w * e)[:, None]).T @ (Z * (w * e)[:, None])
        se = np.sqrt(np.clip(np.diag(R @ A @ meat @ A @ R.T), 0, None))
        d = dates[t + 1]
        F[d] = f
        T[d] = np.divide(f, se, out=np.full_like(f, np.nan), where=se > 0)
        ybar = w @ y
        R2[d] = 1 - (w @ e**2) / (w @ (y - ybar) ** 2)
        resid[t + 1, mask] = e

    return RiskModel(
        pd.DataFrame.from_dict(F, orient="index", columns=names),
        pd.DataFrame.from_dict(T, orient="index", columns=names),
        pd.DataFrame(resid, index=dates, columns=returns.columns),
        pd.Series(R2, name="r2"))


def summarize(rm: RiskModel) -> pd.DataFrame:
    f, t = rm.factor_returns, rm.tstats
    return pd.DataFrame({
        "ann_return": f.mean() * 252,
        "ann_vol": f.std() * np.sqrt(252),
        "sharpe": f.mean() / f.std() * np.sqrt(252),
        "mean_t": f.mean() / f.std() * np.sqrt(len(f)),
        "pct_days_abs_t_gt_2": (t.abs() > 2).mean(),
    })


def mean_pairwise_corr(x: pd.DataFrame, min_frac: float = 0.95) -> float:
    """Average off-diagonal correlation. See typical_pairwise_corr for its blind spot."""
    x = x.dropna(how="all")
    x = x.loc[:, x.notna().mean() >= min_frac]
    c = x.corr().values
    return float(c[np.triu_indices_from(c, 1)].mean())


def typical_pairwise_corr(x: pd.DataFrame, min_frac: float = 0.95) -> tuple[float, float]:
    """Mean ABSOLUTE off-diagonal correlation, and the level pure noise would give.

    The regression has an intercept, so residuals sum to about zero each day and their plain
    average correlation is close to zero by construction. Absolute values do not cancel, so
    they show common risk the model missed.
    """
    x = x.dropna(how="all")
    x = x.loc[:, x.notna().mean() >= min_frac]
    c = x.corr().values
    return float(np.abs(c[np.triu_indices_from(c, 1)]).mean()), float(np.sqrt(2 / np.pi / len(x)))


def compare_with_french(rm: RiskModel, french: pd.DataFrame) -> pd.DataFrame:
    """Daily correlation of our factor returns with the closest Fama-French factor."""
    pairs = [("market", "Mkt-RF", 1), ("size", "SMB", -1), ("value", "HML", 1), ("momentum", "Mom", 1)]
    rows = []
    for ours, theirs, sign in pairs:
        if ours in rm.factor_returns and theirs in french:
            j = pd.concat([rm.factor_returns[ours], french[theirs]], axis=1, join="inner").dropna()
            rows.append((ours, theirs, "same" if sign > 0 else "opposite", j.corr().iloc[0, 1], len(j)))
    return pd.DataFrame(rows, columns=["our_factor", "french_factor", "expected_sign", "correlation", "days"])
