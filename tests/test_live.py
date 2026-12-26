"""The live record must be impossible to backdate, overwrite or quietly edit."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import alpha, config as cfg, factors, live, risk_model        # noqa: E402
from src.synthetic import make_market                                  # noqa: E402

SAFE = 995                     # a stretch of the simulated calendar without US holidays
evening = lambda t: (t + pd.Timedelta(hours=20)).tz_localize(live.NY)


@pytest.fixture(scope="module")
def market():
    return make_market(n_stocks=120, n_days=1100, seed=3)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(cfg.LGBM_PARAMS, "n_estimators", 5)
    monkeypatch.setattr(cfg, "HORIZONS", (5,))


def test_todays_unfinished_bar_is_ignored():
    at, day = (lambda s: pd.Timestamp(s, tz=live.NY)), pd.Timestamp
    assert live.last_complete_session(at("2026-12-24 12:00")) == day("2026-12-23")
    assert live.last_complete_session(at("2026-12-24 16:30")) == day("2026-12-24")
    assert live.last_complete_session(at("2026-12-26 12:00")) == day("2026-12-24")


@pytest.mark.parametrize("session, opens", [
    ("2026-12-24", "2026-12-28"), ("2026-12-31", "2027-01-04"),       # Christmas and New Year on Fridays
    ("2026-12-28", "2026-12-29"), ("2027-03-25", "2027-03-29"),       # ordinary day, Good Friday
    ("2027-06-17", "2027-06-21"), ("2027-07-02", "2027-07-06"),       # Saturday and Sunday holidays move
    ("2027-12-31", "2028-01-03")])                                    # New Year on a Saturday: Friday trades
def test_deadline_is_the_next_real_open(session, opens):
    assert live.lock_deadline(pd.Timestamp(session)) == pd.Timestamp(f"{opens} 09:30", tz=live.NY)


def test_live_model_equals_a_backtest_fold(market, tmp_path, quick):
    """Same code path, same answer: fit at the first fold's start and compare predictions."""
    exp = factors.build_exposures(market)
    e = risk_model.fit_risk_model(market.returns, exp).residuals
    feats = alpha.build_features(market, e)
    back = {k: alpha.walk_forward_predict(feats, e, exp.valid, 5, k)[0] for k in ("ridge", "lgbm")}
    t = back["ridge"].notna().any(axis=1).idxmax()
    live.update(market, tmp_path, evening(t), log=lambda m: None)     # later data is present and must not matter
    got = pd.read_parquet(tmp_path / "predictions" / f"{t:%Y-%m-%d}.parquet")
    for kind, p in back.items():
        x = got[got["model"] == kind].set_index("ticker")["raw"]
        np.testing.assert_allclose(x, p.loc[t, x.index], atol=1e-6)


def test_daily_runs_only_add_to_the_record(market, tmp_path, quick):
    days = market.close.index[SAFE:SAFE + 9]
    first = tmp_path / "predictions" / f"{days[0]:%Y-%m-%d}.parquet"
    for i, t in enumerate(days):
        if i != 3:                                                     # one missed evening
            page = live.update(market, tmp_path, evening(t), log=lambda m: None)
        if i == 0:
            before = first.read_bytes()
    assert first.read_bytes() == before
    s = page["specs"]["ridge|5|neutral"]
    assert len(page["dates"]) == 9 and s["pred"][3] is None and page["lockedAt"][3] is None
    # The first day's outcome, worked out directly from the residuals of the next five days.
    e = risk_model.fit_risk_model(market.returns, factors.build_exposures(market)).residuals
    x = pd.read_parquet(first).query("model == 'ridge'").set_index("ticker")["neutral"].sort_values()
    five = e.loc[days[1]:days[5]].sum()
    n = len(x) // 5
    assert s["act"][0] == pytest.approx((five[x.index[-n:]].mean() - five[x.index[:n]].mean()) * 1e4, abs=0.06)
    assert s["act"][-1] is None and page["elapsed"][0] == 8


def test_late_or_repeated_or_edited_locks_are_refused(market, tmp_path, quick):
    t = market.close.index[SAFE]
    live.update(market, tmp_path, evening(t), log=lambda m: None)
    table = pd.read_parquet(tmp_path / "predictions" / f"{t:%Y-%m-%d}.parquet")
    model = f"{t:%Y-%m-%d}"
    with pytest.raises(RuntimeError, match="already locked"):
        live.lock(tmp_path, t, table, model, evening(t))
    after = market.close.index[SAFE + 1]
    with pytest.raises(RuntimeError, match="Too late"):
        live.lock(tmp_path, after, table, model, live.lock_deadline(after))
    table.assign(raw=0.0).to_parquet(tmp_path / "predictions" / f"{model}.parquet", index=False)
    with pytest.raises(RuntimeError, match="has been changed"):
        live.update(market, tmp_path, evening(after), log=lambda m: None)


def test_half_downloaded_day_is_refused(market, tmp_path, quick):
    t = market.close.index[SAFE]
    bad = market.close.copy()
    bad.loc[t, bad.columns[:10]] = np.nan
    import dataclasses
    with pytest.raises(RuntimeError, match="Try again later"):
        live.update(dataclasses.replace(market, close=bad), tmp_path, evening(t), log=lambda m: None)


def test_old_outcomes_freeze_and_vanished_stocks_stay(tmp_path):
    idx = pd.bdate_range("2026-01-01", periods=9)
    e = pd.DataFrame(0.01, index=idx, columns=["A", "B"])
    live.record_residuals(tmp_path, e.iloc[:8], idx[0])
    new = live.record_residuals(tmp_path, (e * 2)[["A"]], idx[0])
    assert new["A"].tolist() == pytest.approx([0.01] * 2 + [0.02] * 6)               # last 5 sessions corrected, 1 added
    assert new["B"].iloc[:7].tolist() == pytest.approx([0.01] * 7) and np.isnan(new["B"].iloc[7])


def test_grade_keeps_a_stock_that_stopped_trading():
    score = pd.Series(np.arange(10.0), index=list("ABCDEFGHIJ"))
    fut = pd.DataFrame(0.0, index=range(5), columns=score.index)
    fut["J"] = [0.10, np.nan, np.nan, np.nan, np.nan]                 # taken over after one day
    g = live.grade(score, 0.01, fut)
    assert g["act"] == pytest.approx(0.05) and g["gaps"] == 1
    assert g["pred"] == pytest.approx(0.08)


def test_inject_replaces_only_the_live_data():
    page = 'a<script id="live" type="application/json">null</script>b'
    out = live.inject(live.inject(page, {"x": "</script>"}), {"y": 1})
    assert out == page.replace("null", json.dumps({"y": 1}, separators=(",", ":")))
