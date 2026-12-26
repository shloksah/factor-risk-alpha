"""Alpha model: predict each stock's forward RESIDUAL return from a few simple signals.

Timing: features on row t use data up to the close of t; the label is the sum of
residual returns over t+1 ... t+h. Residuals, not raw returns, so the model cannot
score by rediscovering market, sector or style moves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from . import config as cfg
from .data import MarketData


# --------------------------------------------------------------------------- features
def build_features(d: MarketData, residuals: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Six explainable signals. Signs are natural, not flipped to look good."""
    e = residuals
    roll = lambda x, w, f=0.8: x.rolling(w, min_periods=int(w * f))
    vol_252 = roll(e, 252).std()
    log_v = np.log(d.volume.where(d.volume > 0))
    return {
        # 12-1 month residual momentum, scaled by residual risk (Blitz, Huij & Martens 2011)
        "res_momentum": roll(e.shift(21), 231).sum() / vol_252,
        # recent residual returns; a negative IC here means reversal
        "res_return_5d": roll(e, 5).sum() / vol_252,
        "res_return_21d": roll(e, 21).sum() / vol_252,
        # is trading activity unusual versus the last quarter?
        "volume_change": roll(log_v, 5).mean() - roll(log_v, 63).mean(),
        # is stock-specific risk rising or falling?
        "vol_change": np.log(roll(e, 21).std() / roll(e, 126).std()),
        # anchoring: 0 at the high, negative below it
        "dist_52w_high": d.adj_close / roll(d.adj_close, 252).max() - 1,
    }


def rank_rows(x: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Per-date rank mapped to [-0.5, 0.5]; missing becomes 0 (neutral). Uses one date only."""
    r = x.where(valid).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True) - 0.5
    return r.fillna(0.0).where(valid)


def forward_sum(residuals: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Sum over t+1 ... t+h, stored on row t. Missing if any of those days is missing."""
    return residuals.rolling(horizon, min_periods=horizon).sum().shift(-horizon)


# --------------------------------------------------------------------------- walk-forward
def walk_forward_folds(n_dates: int, first: int, horizon: int,
                       min_train: int = cfg.MIN_TRAIN_DAYS, step: int = cfg.RETRAIN_EVERY):
    """Yield (train_rows, test_rows) with an expanding window and a purge gap.

    A label on row t is only known at t + horizon. If the test block starts at s, the
    last training row is s - horizon - 1, so its label ends the day BEFORE s. Without
    the gap, training labels would overlap the returns we are about to predict.
    """
    start = first + min_train + horizon
    for s in range(start, n_dates, step):
        yield np.arange(first, s - horizon), np.arange(s, min(s + step, n_dates))


def make_model(kind: str):
    if kind == "ridge":
        return Ridge(alpha=cfg.RIDGE_ALPHA)
    if kind == "lgbm":
        return LGBMRegressor(**cfg.LGBM_PARAMS)
    raise ValueError(kind)


def model_inputs(features: dict[str, pd.DataFrame], valid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Ranked features (date x ticker x feature), usable cells, and the first usable row."""
    usable = valid & features["res_momentum"].notna()     # the slowest signal to warm up
    X = np.stack([rank_rows(x, usable).values for x in features.values()], axis=-1).astype(np.float32)
    ok = usable.values
    return X, ok, int(np.argmax(ok.sum(axis=1) >= cfg.MIN_STOCKS))


def walk_forward_predict(features: dict[str, pd.DataFrame], residuals: pd.DataFrame,
                         valid: pd.DataFrame, horizon: int, kind: str,
                         label: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample predictions (date x ticker) and per-fold feature importance.

    `label` can be overridden, which the placebo test uses.
    """
    names = list(features)
    X, ok, first = model_inputs(features, valid)
    target = forward_sum(residuals, horizon) if label is None else label
    y = rank_rows(target, pd.DataFrame(ok, valid.index, valid.columns) & target.notna()).values

    # The target is ranked too, which makes it robust to outliers.
    pred = np.full(y.shape, np.nan)
    importance = {}
    for train, test in walk_forward_folds(len(y), first, horizon):
        train = train[::-1][::cfg.TRAIN_DATE_STEP]         # thin overlapping labels
        m = ok[train] & np.isfinite(y[train])
        model = make_model(kind).fit(X[train][m], y[train][m])
        m = ok[test]
        block = np.full(m.shape, np.nan)
        block[m] = model.predict(X[test][m])
        pred[test] = block
        weight = (model.booster_.feature_importance("gain") if kind == "lgbm" else model.coef_)
        importance[valid.index[test[0]]] = dict(zip(names, weight / np.abs(weight).sum()))
    return (pd.DataFrame(pred, index=valid.index, columns=valid.columns),
            pd.DataFrame.from_dict(importance, orient="index"))
