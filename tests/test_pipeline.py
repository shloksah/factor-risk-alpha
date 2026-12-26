"""Tests on simulated data, where the right answer is known. Run: pytest -q"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import alpha, data, evaluate, factors, risk_model            # noqa: E402
from src.synthetic import make_market                                  # noqa: E402


def run_to_features(d):
    exp = factors.build_exposures(d)
    rm = risk_model.fit_risk_model(d.returns, exp)
    return exp, rm, alpha.build_features(d, rm.residuals)


@pytest.fixture(scope="module")
def no_alpha():
    d = make_market(seed=1)
    return d, *run_to_features(d)


@pytest.fixture(scope="module")
def planted():
    d = make_market(reversal=0.03, seed=2)
    return d, *run_to_features(d)


# ----------------------------------------------------------------- look-ahead
def test_nothing_known_at_t_changes_when_the_future_is_deleted(no_alpha):
    """The strongest leakage test: recompute on truncated history and compare."""
    d, exp, rm, feats = no_alpha
    cut = d.close.index[1100]
    clip = {f.name: getattr(d, f.name).loc[:cut] for f in dataclasses.fields(d)
            if f.name not in ("sector", "date_added")}
    exp2, rm2, feats2 = run_to_features(dataclasses.replace(d, **clip))
    pairs = [(exp.styles[k], exp2.styles[k]) for k in exp.styles]
    pairs += [(feats[k], feats2[k]) for k in feats] + [(rm.residuals, rm2.residuals)]
    for full, short in pairs:
        pd.testing.assert_frame_equal(full.loc[:cut], short, atol=1e-7, rtol=1e-7, check_freq=False)


@pytest.mark.parametrize("h", [5, 21])
def test_training_labels_end_before_the_test_block(h):
    folds = list(alpha.walk_forward_folds(2000, first=500, horizon=h))
    assert folds
    for train, test in folds:
        assert train.max() + h < test.min()
    tested = np.concatenate([t for _, t in folds])
    assert len(np.unique(tested)) == len(tested)          # each date predicted once


def test_forward_label_starts_tomorrow():
    e = pd.DataFrame({"A": [1.0, 2, 4, 8, 16]})
    assert alpha.forward_sum(e, 2)["A"].tolist()[:3] == [6, 12, 24]


def test_position_earns_the_next_days_return():
    idx = pd.bdate_range("2020-01-01", periods=4)
    names = [f"S{i}" for i in range(10)]
    sig = pd.DataFrame(np.tile(np.arange(10.0), (4, 1)), index=idx, columns=names)
    ret = pd.DataFrame(0.0, index=idx, columns=names)
    ret.loc[idx[1], ["S8", "S9"]] = 0.02                  # longs gain on day 1 only
    pnl = evaluate.long_short_pnl(sig, ret, horizon=1, cost=0.001)
    assert pnl["gross"].tolist() == pytest.approx([0.02, 0, 0])
    assert pnl["turnover"].tolist() == pytest.approx([2, 0, 0])   # $1 bought, $1 shorted
    assert pnl["net"].iloc[0] == pytest.approx(0.02 - 0.002)


def test_filings_are_used_only_after_the_filing_date():
    facts = pd.DataFrame({
        "ticker": "A", "tag": "Eq",
        "filed": pd.to_datetime(["2020-02-05", "2020-02-05", "2020-02-07"]),
        "end": pd.to_datetime(["2019-12-31", "2018-12-31", "2018-12-31"]),   # comparative, late amendment
        "value": [10.0, 7.0, 6.0]})
    dates = pd.bdate_range("2020-02-03", "2020-02-12")
    got = data.to_daily(data.as_known(facts, "Eq"), dates, ["A"])["A"]
    assert got.loc[:"2020-02-05"].isna().all()            # not even on the filing day
    assert (got.loc["2020-02-06":] == 10).all()


def test_market_cap_is_continuous_through_a_split():
    dates = pd.bdate_range("2020-01-01", periods=60)
    close = pd.DataFrame({"A": 100.0}, index=dates)       # Yahoo already divided by 4
    splits = pd.DataFrame({"A": 0.0}, index=dates)
    splits.iloc[40] = 4.0
    volume = pd.DataFrame({"A": 4e6}, index=dates)
    facts = pd.DataFrame({"ticker": ["A"], "tag": ["EntityCommonStockSharesOutstanding"],
                          "filed": [dates[2]], "end": [dates[1]], "value": [1e8]})   # pre-split count
    cap = data.point_in_time_market_cap(facts, close, splits, volume)["A"].dropna()
    assert len(cap) > 30
    assert np.allclose(cap, 400 * 1e8)                    # $400 quoted x 100m shares, before and after


# ----------------------------------------------------------------- risk model
def test_winsorize_clips_only_the_tails():
    x = pd.DataFrame([np.arange(101.0)])
    w = factors.winsorize_rows(x)
    assert w.iloc[0, 0] == 1 and w.iloc[0, 100] == 99
    assert (w.iloc[0, 1:100] == x.iloc[0, 1:100]).all()


def test_residuals_are_orthogonal_and_sectors_sum_to_zero(no_alpha):
    d, exp, rm, _ = no_alpha
    t = 1000
    mask = exp.valid.values[t]
    X, names = risk_model.design_matrix(exp, t, mask)
    cap = exp.cap.values[t, mask]
    e = rm.residuals.values[t + 1, mask]
    assert np.abs(X[:, :7].T @ (np.sqrt(cap) / np.sqrt(cap).sum() * e)).max() < 1e-12
    f = rm.factor_returns.loc[d.close.index[t + 1]].values
    assert abs(cap @ X[:, 7:] @ f[7:]) / cap.sum() < 1e-12


def test_known_factors_are_recovered(no_alpha):
    d, _, rm, _ = no_alpha
    out = risk_model.compare_with_french(rm, d.french).set_index("our_factor")["correlation"]
    # The fitted market is cap-weighted, so it also holds a little sector and size return.
    assert out["market"] > 0.9 and out["size"] < -0.85
    raw, res = (risk_model.mean_pairwise_corr(x.loc[rm.r2.index]) for x in (d.returns, rm.residuals))
    assert raw > 0.2 and abs(res) < 0.02


# ----------------------------------------------------------------- alpha
def _predict(bundle, kind, label=None):
    d, exp, rm, feats = bundle
    pred, _ = alpha.walk_forward_predict(feats, rm.residuals, exp.valid, 5, kind, label)
    return evaluate.ic_summary(pred, alpha.forward_sum(rm.residuals, 5), 5)


@pytest.mark.parametrize("kind", ["ridge", "lgbm"])
def test_planted_alpha_is_found(planted, kind):
    s = _predict(planted, kind)
    assert s["rank_ic_mean"] > 0.05 and s["t_newey_west"] > 5


@pytest.mark.parametrize("kind", ["ridge", "lgbm"])
def test_no_alpha_means_no_ic(no_alpha, kind):
    assert abs(_predict(no_alpha, kind)["t_newey_west"]) < 3


def test_placebo_shuffled_labels_kill_the_signal(planted):
    """Train on labels shuffled within each date; score against the true outcome."""
    _, _, rm, _ = planted
    y = alpha.forward_sum(rm.residuals, 5)
    rng = np.random.default_rng(0)
    ok = y.notna().all(axis=1)
    shuffled = y.copy()
    shuffled.loc[ok] = rng.permuted(y.loc[ok].values, axis=1)
    assert abs(_predict(planted, "lgbm", shuffled)["rank_ic_mean"]) < 0.02


def test_neutralized_signal_has_no_factor_exposure(no_alpha):
    d, exp, _, _ = no_alpha
    mixed = exp.styles["size"] + 0.5 * exp.styles["beta"] + 0.1 * d.returns.where(exp.valid) / 0.01
    n = evaluate.neutralize(mixed, exp)
    for k, x in exp.styles.items():
        assert evaluate.daily_ic(n, x, rank=False).abs().max() < 1e-8, k
    assert evaluate.r2_on_factors(mixed, n) > 0.8


def test_newey_west_shrinks_overlapping_t_stats():
    x = pd.Series(np.random.default_rng(0).normal(0.2, 1, 3000)).rolling(21).mean().dropna()
    naive = x.mean() / x.std() * np.sqrt(len(x))
    assert evaluate.newey_west_t(x, 21) < 0.4 * naive


# ----------------------------------------------------------------- parsing
def test_french_parser_skips_header_and_footer():
    text = "blurb\n\n,Mkt-RF,SMB,RF\n20200102,  0.86, -0.97, 0.006\n20200103,-99.99, 0.30,0.006\n\nCopyright 2024\n"
    f = data.parse_french_csv(text)
    assert f.shape == (2, 3) and f.iloc[0, 0] == pytest.approx(0.0086) and np.isnan(f.iloc[1, 0])
