"""SIMULATED market data with known answers, for testing the code only.

Nothing produced from this module says anything about real markets. Its purpose is to
check that the pipeline finds an effect that was planted and finds nothing when
there is nothing to find.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MarketData


def make_market(n_stocks: int = 200, n_days: int = 1500, reversal: float = 0.0, seed: int = 0) -> MarketData:
    """Market + sector + size-factor + idiosyncratic returns.

    `reversal` > 0 plants alpha: a stock's idiosyncratic return tomorrow leans against
    the sum of its idiosyncratic returns over the last five days.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_days)
    names = [f"S{i:03d}" for i in range(n_stocks)]
    sectors = np.arange(n_stocks) % 8
    beta = rng.normal(1.0, 0.3, n_stocks)
    log_cap0 = rng.normal(np.log(3e10), 1.0, n_stocks)
    size = (log_cap0 - log_cap0.mean()) / log_cap0.std()
    idio_vol = rng.uniform(0.008, 0.02, n_stocks)

    mkt = rng.normal(0.0004, 0.01, n_days)
    sect = rng.normal(0, 0.005, (n_days, 8))
    size_f = rng.normal(0, 0.003, n_days)
    noise = rng.normal(0, 1, (n_days, n_stocks)) * idio_vol
    idio = np.zeros_like(noise)
    for t in range(n_days):
        idio[t] = noise[t] - reversal * idio[max(0, t - 5):t].sum(axis=0)
    r = mkt[:, None] * beta + sect[:, sectors] + size_f[:, None] * size + idio
    r[0] = 0

    price = 100 * np.exp(np.cumsum(np.log1p(r), axis=0))
    shares = np.exp(log_cap0) / 100
    volume = shares * 0.005 * np.exp(rng.normal(0, 0.3, r.shape))
    frame = lambda x: pd.DataFrame(x, index=dates, columns=names)
    cap = frame(price * shares)
    book = frame(np.broadcast_to(np.exp(log_cap0) * np.exp(rng.normal(-1, 0.5, n_stocks)), r.shape))
    french = pd.DataFrame({"Mkt-RF": mkt, "SMB": -size_f, "HML": rng.normal(0, 0.005, n_days),
                           "Mom": rng.normal(0, 0.005, n_days), "RF": 0.0}, index=dates)
    return MarketData(
        close=frame(price), adj_close=frame(price), volume=frame(volume),
        market=pd.Series(mkt, index=dates), sector=pd.Series([f"Sector {s}" for s in sectors], index=names),
        date_added=pd.Series(pd.Timestamp("2000-01-01"), index=names),
        book_equity=book, market_cap=cap, french=french)
