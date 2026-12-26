"""The download layer, with the network replaced by small canned responses."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg, data, pipeline                          # noqa: E402
from src.synthetic import make_market                                  # noqa: E402

CSV = ("Symbol,Security,GICS Sector,GICS Sub-Industry,Headquarters Location,Date added,CIK,Founded,Exchange\n"
       "BRK.B,Berkshire,Financials,x,y,2010-02-16,1,1839,NYSE\n"
       "GOOGL,Alphabet A,Communication Services,x,y,2014-04-03,2,1998,NASDAQ\n"
       "GOOG,Alphabet C,Communication Services,x,y,2006-04-03,2,1998,NASDAQ\n")
FACTS = {"facts": {
    "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2020-01-15", "val": 1e6, "filed": "2020-02-03", "form": "10-K"}]}}},
    "us-gaap": {"StockholdersEquity": {"units": {"USD": [
        {"end": "2019-12-31", "val": 5e10, "filed": "2020-02-03", "form": "10-K"},
        {"end": "2019-12-31", "val": 9e10, "filed": "2020-02-10", "form": "8-K"}]}}}}}


class Response:
    def __init__(self, status=200, text="", content=b"", payload=None):
        self.status_code, self.text, self.content, self._payload = status, text, content, payload
        self.ok = status == 200

    def json(self):
        return self._payload

    def raise_for_status(self):
        assert self.ok


@pytest.fixture
def fake_web(monkeypatch, tmp_path):
    calls = {"prices": 0, "sec_status": 200}
    dates = pd.bdate_range("2020-01-01", periods=80)

    def download(names, **kw):
        calls["prices"] += 1
        fields = {"Close": 200.0, "Adj Close": 200.0, "Volume": 3e6, "Stock Splits": 0.0}
        return pd.concat({f: pd.DataFrame(v, index=dates, columns=names) for f, v in fields.items()}, axis=1)

    def get(url, **kw):
        if "constituents" in url:
            return Response(text=CSV)
        head = ",Mkt-RF,SMB,HML,RMW,CMA,RF" if "5_Factors" in url else ",Mom"
        row = "20200102" + ",1.00" * head.count(",")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("f.csv", f"intro\n\n{head}\n{row}\n\nCopyright\n")
        return Response(content=buf.getvalue())

    import yfinance
    monkeypatch.setattr(yfinance, "download", download)
    monkeypatch.setattr(data.requests, "get", get)
    monkeypatch.setattr(data.requests.Session, "get",
                        lambda self, url, **kw: Response(calls["sec_status"], payload=FACTS))
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    return calls


def test_load_all_end_to_end_and_cached(fake_web):
    d = data.load_all()
    assert list(d.close.columns) == ["BRK-B", "GOOGL"]               # one share class per issuer
    assert d.book_equity["GOOGL"].dropna().unique().tolist() == [5e10]  # the 8-K is ignored
    assert d.book_equity["GOOGL"].first_valid_index() == pd.Timestamp("2020-02-04")
    # 1m Class A equivalents = 1.5bn B shares; the unconverted count fails the turnover check.
    assert d.market_cap["BRK-B"].dropna().unique().tolist() == [200 * 1.5e9]
    assert d.market_cap["GOOGL"].isna().all()
    assert d.french.loc["2020-01-02", "Mom"] == pytest.approx(0.01)
    n = fake_web["prices"]
    data.load_all()
    assert fake_web["prices"] == n                                   # second run used the cache


def test_edgar_refusal_falls_back_to_price_factors(fake_web):
    fake_web["sec_status"] = 403
    with pytest.warns(UserWarning, match="price-based factors only"):
        d = data.load_all()
    assert d.book_equity is None and d.market_cap is None


def test_pipeline_runs_without_fundamentals_or_french(monkeypatch):
    monkeypatch.setitem(cfg.LGBM_PARAMS, "n_estimators", 5)
    d = make_market(n_stocks=120, n_days=1200)
    d.book_equity = d.market_cap = d.french = None
    res = pipeline.run(d, log=lambda m: None)
    assert not res["has_value"] and res["french"] is None
    assert np.isfinite(res["summary"]["t_newey_west"]).all()


def test_predecessor_filings_stop_when_the_new_registrant_starts():
    make = lambda filed, value: pd.DataFrame({"ticker": "A", "filed": pd.to_datetime(filed), "value": value})
    got = data.splice_predecessor(make(["2020-05-01"], [3.0]), make(["2019-05-01", "2020-08-01"], [1.0, 9.0]))
    assert got["value"].tolist() == [1.0, 3.0]            # the old shell's later filing is ignored


def test_stale_quotes_without_volume_are_dropped(fake_web, monkeypatch):
    import yfinance
    real = yfinance.download

    def with_gap(names, **kw):
        raw = real(names, **kw)
        if "GOOGL" in names:
            raw.loc[raw.index[:30], ("Volume", "GOOGL")] = 0.0
        return raw
    monkeypatch.setattr(yfinance, "download", with_gap)
    d = data.load_all()
    assert d.close["GOOGL"].first_valid_index() == d.close.index[30]
    assert d.returns["GOOGL"].notna().sum() == len(d.close) - 31
