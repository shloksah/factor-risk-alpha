"""Run steps 1-3 and collect every number the report needs."""
from __future__ import annotations

import time

import pandas as pd
from scipy.stats import norm

from . import alpha, config as cfg, evaluate as ev, risk_model
from .data import MarketData
from .factors import build_exposures

MODELS = ("ridge", "lgbm")


def run(d: MarketData, log=print) -> dict:
    clock = time.time()
    step = lambda msg: log(f"[{time.time() - clock:6.0f}s] {msg}")
    ret = d.returns

    step("risk model")
    exp = build_exposures(d)
    rm = risk_model.fit_risk_model(ret, exp)
    e = rm.residuals
    res = {
        "factor_returns": rm.factor_returns, "r2": rm.r2, "factor_summary": risk_model.summarize(rm),
        "corr_raw": risk_model.mean_pairwise_corr(ret.loc[rm.r2.index]),
        "corr_residual": risk_model.mean_pairwise_corr(e.loc[rm.r2.index]),
        "abs_corr_raw": risk_model.typical_pairwise_corr(ret.loc[rm.r2.index])[0],
        "abs_corr_residual": risk_model.typical_pairwise_corr(e.loc[rm.r2.index]),
        "french": None if d.french is None else risk_model.compare_with_french(rm, d.french),
        "has_value": "value" in exp.styles,
        "cap_coverage": 0.0 if d.market_cap is None else float(d.market_cap.where(exp.valid).notna().sum().sum()
                                                             / exp.valid.sum().sum()),
        "value_coverage": float(exp.raw["value"].where(exp.valid).notna().sum().sum() / exp.valid.sum().sum())
                          if "value" in exp.raw else 0.0,
        "n_stocks": exp.valid.sum(axis=1).loc[lambda s: s > 0],
        "big_moves": int((ret.abs() > 0.5).sum().sum()),
    }

    step("features")
    feats = alpha.build_features(d, e)
    member = pd.DataFrame({t: ret.index >= a if pd.notna(a) else False for t, a in d.date_added.items()},
                          index=ret.index)[ret.columns]
    summary, decay, quint, feature_ic = [], {}, {}, []
    pnl, ics, preds, importance = {}, {}, {}, {}

    for h in cfg.HORIZONS:
        fwd_res, fwd_raw = alpha.forward_sum(e, h), alpha.forward_sum(ret, h)
        for kind in MODELS:
            step(f"walk-forward {kind}, {h}-day target")
            sig, importance[kind, h] = alpha.walk_forward_predict(feats, e, exp.valid, h, kind)
            neu = ev.neutralize(sig, exp)
            preds[kind, h] = sig
            for label, s in (("raw", sig), ("neutral", neu)):
                key = (kind, h, label)
                pnl[key] = ev.long_short_pnl(s, e, h)
                ics[key] = ev.daily_ic(s, fwd_res)
                decay[key] = ev.ic_decay(s, e)
                quint[key] = ev.quantile_means(s, fwd_res)
                late = ev.long_short_pnl(s, e, h, lag=1)
                row = {"model": kind, "horizon": h, "signal": label, **ev.ic_summary(s, fwd_res, h),
                       **ev.pnl_summary(pnl[key])}
                # Robustness: trade a day later; only stocks already in the index;
                # and an unhedged book that earns raw instead of residual returns.
                row["lag1_net_sharpe"] = ev.pnl_summary(late)["net_sharpe"]
                row["member_rank_ic"] = ev.daily_ic(s.where(member), fwd_res).mean()
                row["rank_ic_vs_raw_returns"] = ev.daily_ic(s, fwd_raw).mean()
                unhedged = ev.long_short_pnl(s, ret, h)
                row["unhedged_net_sharpe"] = ev.pnl_summary(unhedged)["net_sharpe"]
                if d.french is not None:
                    fa = ev.french_alpha(unhedged["net"], d.french)
                    row |= {"ff_alpha_ann": fa["alpha_ann"], "ff_alpha_t": fa["alpha_t"], "ff_r2": fa["r2"]}
                row["factor_share"] = ev.r2_on_factors(sig, neu) if label == "raw" else 0.0
                summary.append(row)
        # Each signal on its own, over the same out-of-sample dates as the models.
        live = preds["ridge", h].notna().any(axis=1)
        for name, x in feats.items():
            s = ev.ic_summary(x.where(exp.valid).loc[live], fwd_res.loc[live], h)
            feature_ic.append({"feature": name, "horizon": h, "rank_ic_mean": s["rank_ic_mean"],
                               "t_newey_west": s["t_newey_west"]})

    summary = pd.DataFrame(summary).set_index(["model", "horizon", "signal"])
    n_tests = len(feature_ic) + len(MODELS) * len(cfg.HORIZONS)
    res |= {"summary": summary, "decay": pd.DataFrame(decay).T, "quintiles": pd.DataFrame(quint).T,
            "pnl": pnl, "ics": ics, "predictions": preds, "importance": importance,
            "feature_ic": pd.DataFrame(feature_ic), "n_tests": n_tests,
            "t_hurdle": max(3.0, float(norm.ppf(1 - 0.05 / 2 / n_tests)))}
    step("done")
    return res


def verdict(row: pd.Series, hurdle: float) -> str:
    """Decision rule fixed before seeing results. Applied to the factor-neutral signal."""
    t, net = row["t_newey_west"], row["net_sharpe"]
    if t >= hurdle:
        if net > 0 and row["lag1_net_sharpe"] > 0:
            return "Passes"
        return "Predictive, but not tradable after costs"
    if t >= 2:
        return "Suggestive only"
    return "No reliable alpha"
