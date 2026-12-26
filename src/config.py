"""All tunable choices in one place.

These were fixed before looking at any result. Every extra setting you try and
compare on the same out-of-sample period is another hypothesis test.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LIVE_DIR = ROOT / "live"         # locked live predictions; see src/live.py

# --- data ---
YEARS_OF_HISTORY = 10
MARKET_TICKER = "SPY"          # market proxy for beta; not affected by our survivor universe

# --- risk model ---
BETA_WINDOW = 252
VOL_WINDOW = 63
MOM_LONG, MOM_SKIP = 252, 21   # 12-1 momentum
REVERSAL_WINDOW = 21
WINSOR = (0.01, 0.99)
MIN_STOCKS = 100               # skip a day if the cross-section is smaller than this

# --- alpha model ---
HORIZONS = (5, 21)             # forward residual-return targets, in trading days
MIN_TRAIN_DAYS = 504           # two years before the first prediction
RETRAIN_EVERY = 63             # refit quarterly
TRAIN_DATE_STEP = 5            # train on every 5th date: labels overlap, so little is lost
RIDGE_ALPHA = 100.0
N_THREADS = int(os.environ.get("N_THREADS", -1))   # -1 = all cores; lower it when running jobs side by side
LGBM_PARAMS = dict(
    n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=500,
    subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0,
    random_state=0, n_jobs=N_THREADS, verbose=-1, deterministic=True, force_row_wise=True,
)

# --- evaluation ---
DECAY_HORIZONS = (1, 5, 10, 21)
N_QUANTILES = 5
COST_PER_SIDE = 0.0010         # 10 bps per dollar traded

# --- live tracking ---
SETTLE_DAYS = 5                # recent residuals may still absorb late Yahoo fixes; older ones are frozen
MIN_COVERAGE = 0.97            # refuse to lock if more than 3% of stocks lost their latest price
FACTS_MAX_AGE_DAYS = 7         # re-download SEC filings weekly
