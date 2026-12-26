"""The dashboard recomputes figures in the browser, so its inputs must match the report."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg, dashboard, pipeline                     # noqa: E402
from src.synthetic import make_market                                  # noqa: E402


def test_dashboard_data_matches_the_report(monkeypatch, tmp_path):
    monkeypatch.setitem(cfg.LGBM_PARAMS, "n_estimators", 5)
    d = make_market(n_stocks=120, n_days=1200)
    res = pipeline.run(d, log=lambda m: None)
    res["summary"].to_csv(tmp_path / "summary.csv")
    for (m, h), pred in res["predictions"].items():
        pred.astype("float32").to_parquet(tmp_path / f"predictions_{m}_{h}d.parquet")
    page = dashboard.write_dashboard(d, tmp_path, simulated=True).read_text()
    data = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    assert data["simulated"] is True
    assert data["hurdle"] == pytest.approx(res["t_hurdle"], abs=0.01)
    for (m, h, lab), row in res["summary"].iterrows():
        s = data["specs"][f"{m}|{h}|{lab}"]
        clean = lambda x: np.array([v for v in x if v is not None])
        assert clean(s["ic"][str(h)]).mean() == pytest.approx(row["rank_ic_mean"], abs=1e-4)
        assert clean(s["net"]).mean() * 252 == pytest.approx(row["net_ann"], abs=1e-3)
        assert [clean(q).mean() for q in s["quintiles"]] == pytest.approx(
            res["quintiles"].loc[(m, h, lab)].tolist(), abs=1e-5)
        assert len(s["rank"][-1]) == len(data["tickers"])
