"""Turn pipeline results into charts and one self-contained HTML report."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg
from .pipeline import verdict

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
NAMES = {"ridge": "Ridge", "lgbm": "LightGBM"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
})


def _date_axis(ax):
    loc = matplotlib.dates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))


def _spec_grid(res):
    """2 x 2 panels: one row per target horizon, one column per model."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharey="row", layout="constrained")
    for i, h in enumerate(cfg.HORIZONS):
        for j, m in enumerate(NAMES):
            axes[i, j].set_title(f"{NAMES[m]}, {h}-day target")
            yield fig, axes[i, j], m, h, (i, j)


def chart_factor_returns(res):
    f = res["factor_returns"]
    cols = [c for c in f.columns if c == c.lower()]          # market and styles, not sectors
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(cols) / ncol)), ncol, figsize=(9, 4), sharex=True, layout="constrained")
    for ax, c in zip(axes.flat, cols):
        ax.plot(f[c].cumsum() * 100, color=BLUE)
        ax.axhline(0, color="#c2c2c2", lw=0.8)
        ax.set_title(c.capitalize())
        _date_axis(ax)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    fig.supylabel("Cumulative return, % (own scale)", fontsize=9, color=MUTED)
    return fig


def chart_r2(res):
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    ax.plot(res["r2"].rolling(63).mean() * 100, color=BLUE)
    ax.set_ylim(0)
    ax.set_ylabel("R², % (63-day average)")
    _date_axis(ax)
    return fig


def chart_cum_ic(res):
    for fig, ax, m, h, (i, j) in _spec_grid(res):
        for lab, c, name in (("raw", ORANGE, "Raw signal"), ("neutral", BLUE, "Factor-neutral")):
            ax.plot(res["ics"][m, h, lab].cumsum(), color=c, label=name)
        ax.axhline(0, color="#c2c2c2", lw=0.8)
        _date_axis(ax)
        if j == 0:
            ax.set_ylabel("Cumulative daily rank IC")
        if (i, j) == (0, 0):
            ax.legend()
    return fig


def _pair_bars(ax, x, raw, neutral, legend):
    ax.bar(x - 0.19, raw, 0.36, color=ORANGE, label="Raw signal")
    ax.bar(x + 0.19, neutral, 0.36, color=BLUE, label="Factor-neutral")
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    if legend:
        ax.legend()


def chart_decay(res):
    for fig, ax, m, h, (i, j) in _spec_grid(res):
        x = np.arange(len(cfg.DECAY_HORIZONS))
        _pair_bars(ax, x, res["decay"].loc[(m, h, "raw")], res["decay"].loc[(m, h, "neutral")], (i, j) == (0, 0))
        ax.set_xticks(x, [f"{k}d" for k in cfg.DECAY_HORIZONS])
        if j == 0:
            ax.set_ylabel("Mean rank IC")
        if i == 1:
            ax.set_xlabel("Forward horizon scored")
    return fig


def chart_quintiles(res):
    for fig, ax, m, h, (i, j) in _spec_grid(res):
        q = res["quintiles"] * 1e4
        x = np.arange(cfg.N_QUANTILES)
        _pair_bars(ax, x, q.loc[(m, h, "raw")], q.loc[(m, h, "neutral")], (i, j) == (0, 0))
        ax.set_xticks(x, [f"Q{k + 1}" for k in x])
        if j == 0:
            ax.set_ylabel(f"Mean {h}-day residual, bps")
    return fig


def chart_long_short(res):
    for fig, ax, m, h, (i, j) in _spec_grid(res):
        p = res["pnl"][m, h, "neutral"]
        ax.plot(p["gross"].cumsum() * 100, color=ORANGE, label="Gross")
        ax.plot(p["net"].cumsum() * 100, color=BLUE, label="Net of 10 bps per side")
        ax.axhline(0, color="#c2c2c2", lw=0.8)
        _date_axis(ax)
        if j == 0:
            ax.set_ylabel("Cumulative residual P&L, %")
        if (i, j) == (0, 0):
            ax.legend()
    return fig


CHARTS = {"factor_returns": chart_factor_returns, "r2": chart_r2, "cumulative_ic": chart_cum_ic,
          "ic_decay": chart_decay, "quintiles": chart_quintiles, "long_short": chart_long_short}


# --------------------------------------------------------------------------- text
def _table(df: pd.DataFrame, formats: dict) -> str:
    out = df.copy().astype(object)
    for c in df.columns:
        out[c] = [("n/a" if pd.isna(v) else formats[c].format(v)) if c in formats else v for v in df[c]]
    return '<div class="scroll">' + out.to_html(index=False, border=0) + "</div>"


def summary_sentences(res: dict) -> list[str]:
    """Plain-English findings, computed from the numbers rather than written in advance."""
    s, fs = res["summary"], res["factor_summary"]
    neutral = s.xs("neutral", level="signal")
    styles = [c for c in fs.index if c == c.lower() and c != "market"]
    top = fs.loc[styles, "pct_days_abs_t_gt_2"].sort_values(ascending=False)
    calls = {k: verdict(r, res["t_hurdle"]) for k, r in neutral.iterrows()}
    name = lambda k: f"{NAMES[k[0]]} ({k[1]}-day)"
    out = [
        f"On an average day the factors explain {res['r2'].mean():.0%} of the cross-sectional variance of stock returns. "
        f"The average correlation between two stocks falls from {res['corr_raw']:.2f} in raw returns to "
        f"{res['corr_residual']:.3f} in residual returns. That average is pushed towards zero by construction, so the fairer "
        f"check is the typical size of a correlation, ignoring sign: {res['abs_corr_raw']:.3f} raw, {res['abs_corr_residual'][0]:.3f} "
        f"residual, and {res['abs_corr_residual'][1]:.3f} if nothing but noise were left.",
        f"The most active style factor is {top.index[0]}: its return is statistically significant on "
        f"{top.iloc[0]:.0%} of days, against about 5% expected by chance.",
    ]
    passed = [k for k, v in calls.items() if v == "Passes"]
    if passed:
        out.append("Out of sample and factor-neutral, " + " and ".join(map(name, passed)) + " clear"
                   f"{'s' if len(passed) == 1 else ''} the bar set in advance (t-stat of at least {res['t_hurdle']:.1f}, "
                   "profitable after costs, and still profitable when traded a day late). Survivorship bias could still "
                   "explain some of it, so treat it as a lead to re-test on Sharadar, not as proven alpha.")
    else:
        out.append(f"No model clears the bar set in advance (factor-neutral t-stat of at least {res['t_hurdle']:.1f}, "
                   "profitable after costs, and still profitable when traded a day late). There is no convincing, "
                   "tradable residual alpha here.")
    best = neutral["t_newey_west"].idxmax()
    b, raw = neutral.loc[best], s.loc[(*best, "raw")]
    out.append(f"The strongest factor-neutral result is {name(best)}: mean rank IC {b['rank_ic_mean']:.4f} "
               f"(t = {b['t_newey_west']:.1f}), against {raw['rank_ic_mean']:.4f} before neutralization. "
               f"Its long-short Sharpe is {b['gross_sharpe']:.2f} gross and {b['net_sharpe']:.2f} net; "
               f"it breaks even at {b['breakeven_bps']:.1f} bps per side.")
    return out


STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:940px;margin:0 auto;padding:32px 16px}
h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}
p.sub{color:#666;margin:0 0 24px}img{width:100%;height:auto}.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin:12px 0}
th,td{padding:5px 10px;text-align:right;border-bottom:1px solid #e7e7e7;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:#666;font-weight:500}
.sim{background:#fff3d6;padding:12px 16px;font-weight:600}
"""


def write_report(res: dict, out_dir: Path, simulated: bool = False) -> Path:
    (out_dir / "charts").mkdir(parents=True, exist_ok=True)
    img = {}
    for key, fn in CHARTS.items():
        fig = fn(res)
        if simulated:
            fig.suptitle("SIMULATED DATA - code test, not a result", color="#dc3c3d", fontsize=10)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=130)
        plt.close(fig)
        (out_dir / "charts" / f"{key}.png").write_bytes(buf.getvalue())
        img[key] = base64.b64encode(buf.getvalue()).decode()
    pic = lambda k, alt: f'<img alt="{alt}" src="data:image/png;base64,{img[k]}">'

    s = res["summary"].reset_index()
    s["verdict"] = [verdict(r, res["t_hurdle"]) if r["signal"] == "neutral" else "" for _, r in s.iterrows()]
    s["model"] = s["model"].map(NAMES)
    s["signal"] = s["signal"].map({"raw": "raw", "neutral": "factor-neutral"})
    keys = ["model", "horizon", "signal"]
    ic = _table(s[keys + ["ic_mean", "rank_ic_mean", "rank_ic_std", "icir_daily", "t_naive", "t_newey_west", "verdict"]]
                .rename(columns={"ic_mean": "IC", "rank_ic_mean": "rank IC", "rank_ic_std": "std", "icir_daily": "IC IR",
                                 "t_naive": "t (naive)", "t_newey_west": "t (Newey-West)"}),
                {"IC": "{:.4f}", "rank IC": "{:.4f}", "std": "{:.3f}", "IC IR": "{:.3f}", "t (naive)": "{:.1f}",
                 "t (Newey-West)": "{:.1f}"})
    ls = _table(s[keys + ["gross_ann", "gross_sharpe", "turnover_daily", "net_ann", "net_sharpe", "net_max_drawdown", "breakeven_bps"]]
                .rename(columns={"gross_ann": "gross/yr", "gross_sharpe": "gross Sharpe", "turnover_daily": "traded/day",
                                 "net_ann": "net/yr", "net_sharpe": "net Sharpe", "net_max_drawdown": "max drawdown",
                                 "breakeven_bps": "break-even bps"}),
                {"gross/yr": "{:.1%}", "gross Sharpe": "{:.2f}", "traded/day": "{:.0%}", "net/yr": "{:.1%}",
                 "net Sharpe": "{:.2f}", "max drawdown": "{:.1%}", "break-even bps": "{:.1f}"})
    rob_cols = {"member_rank_ic": "rank IC, index members only", "rank_ic_vs_raw_returns": "rank IC vs raw returns",
                "lag1_net_sharpe": "net Sharpe, 1 day late", "unhedged_net_sharpe": "net Sharpe, unhedged",
                "ff_alpha_ann": "FF5+Mom alpha/yr", "ff_alpha_t": "alpha t", "factor_share": "factor share of signal"}
    rob = s[keys + [c for c in rob_cols if c in s]].rename(columns=rob_cols)
    rob = _table(rob, {c: f for c, f in {
        "rank IC, index members only": "{:.4f}", "rank IC vs raw returns": "{:.4f}", "net Sharpe, 1 day late": "{:.2f}",
        "net Sharpe, unhedged": "{:.2f}", "FF5+Mom alpha/yr": "{:.1%}", "alpha t": "{:.1f}",
        "factor share of signal": "{:.0%}"}.items() if c in rob})
    fac = _table(res["factor_summary"].rename_axis("factor").reset_index().rename(columns={
        "ann_return": "return/yr", "ann_vol": "vol/yr", "sharpe": "Sharpe", "mean_t": "t of mean",
        "pct_days_abs_t_gt_2": "days with |t| > 2"}),
        {"return/yr": "{:.1%}", "vol/yr": "{:.1%}", "Sharpe": "{:.2f}", "t of mean": "{:.1f}", "days with |t| > 2": "{:.0%}"})
    fic = res["feature_ic"].pivot(index="feature", columns="horizon")
    fic.columns = [f"{'rank IC' if a == 'rank_ic_mean' else 't'}, {h}d" for a, h in fic.columns]
    fic = _table(fic.reset_index(), {c: "{:.4f}" if "IC" in c else "{:.1f}" for c in fic.columns})
    imp = pd.DataFrame({f"{NAMES[m]}, {h}d": v.mean() for (m, h), v in res["importance"].items()})
    imp = _table(imp.rename_axis("feature").reset_index(), {c: "{:+.2f}" if "Ridge" in c else "{:.2f}" for c in imp})
    french = "<p>Ken French data was not available for this run.</p>" if res["french"] is None else _table(
        res["french"].rename(columns=lambda c: c.replace("_", " ")), {"correlation": "{:.2f}", "days": "{:,}"})

    r2, n = res["r2"], res["n_stocks"]
    size_note = (f"Point-in-time market cap covers {res['cap_coverage']:.0%} of stock-days; the rest is estimated from dollar volume. "
                 f"Book value covers {res['value_coverage']:.0%}; stocks without it get a neutral value score."
                 if res["has_value"] else
                 "<b>SEC fundamentals were not available, so this run uses price-based factors only: no value factor, and dollar volume stands in for size.</b>")
    body = f"""
<h1>Factor risk model and residual alpha</h1>
<p class="sub">Current S&amp;P 500 members, returns {r2.index[0]:%d %b %Y} to {r2.index[-1]:%d %b %Y}, {int(n.min())} to {int(n.max())} stocks per day</p>
{'<p class="sim">SIMULATED DATA. This page only shows that the code runs. It says nothing about real markets.</p>' if simulated else ''}
<h2>What we found</h2><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in summary_sentences(res))}</ul>
<p>The universe is today's index members, so results carry <b>survivorship bias</b> and are likely flattering.</p>

<h2>What the risk model explains</h2>
<p>Average daily R² is {r2.mean():.1%} (median {r2.median():.1%}). {size_note}</p>
{pic('r2', 'Rolling average R-squared')}
<p>Each style return is for a portfolio with one unit of that exposure and none of the others. Reversal is the plain one-month return, so a falling line means losers bounce back.</p>
{pic('factor_returns', 'Cumulative factor returns')}{fac}
<p>Agreement with Fama-French. These should correlate but not match: theirs are sorted portfolios across all US stocks, ours are regression factors within large caps. Our size factor is long large caps, so it should run opposite to SMB.</p>{french}

<h2>Does the model predict residual returns?</h2>
<p>All predictions are out of sample. Daily outcomes overlap, which inflates the naive t-stat, so judge by the Newey-West one. This run makes {res['n_tests']} related tests, so the bar is t &ge; {res['t_hurdle']:.1f}, not 2.</p>
{ic}{pic('cumulative_ic', 'Cumulative rank IC')}
<p>IC decay: the same signals scored on shorter and longer cumulative horizons.</p>{pic('ic_decay', 'IC decay')}
<p>Average forward residual return by signal quintile. Real signal should rise steadily from Q1 to Q5.</p>{pic('quintiles', 'Quintile returns')}

<h2>Does it survive costs?</h2>
<p>Long Q5, short Q1, $1 each side, held for the target horizon in daily overlapping tranches. The chart uses the factor-neutral signal. P&amp;L is in residual returns, which assumes factor exposure is hedged daily at no cost. "Traded/day" is buys plus sells per $1 of one side.</p>
{pic('long_short', 'Long-short cumulative P&L')}{ls}

<h2>Robustness</h2>
<p>"Index members only" scores a stock only after it joined the index. It removes the benefit of knowing who would be added later, but cannot restore companies that left. "Unhedged" earns raw returns. The last column is how much of the signal was factor exposure.</p>
{rob}

<h2>What drives the predictions?</h2>
<p>Each signal alone (rank IC):</p>{fic}<p>Average share of model weight. Ridge shows sign; LightGBM shows share of split gain.</p>{imp}

<h2>Limitations</h2><ul>
<li><b>Survivorship bias.</b> Failed, acquired and dropped companies are missing. Sharadar (Nasdaq Data Link) has delisted stocks and historical membership.</li>
<li><b>Simplified factors.</b> Seven styles at most and today's sector labels, against dozens of factors and dated classifications in Barra or Axioma. Some "residual" return is common risk we did not model.</li>
<li><b>Small feature set.</b> Six price and volume signals, all well known and probably arbitraged in large caps.</li>
<li><b>Costs.</b> A flat 10 bps per side, with no market impact, borrow fees or cost of hedging the factors.</li>
<li><b>Execution.</b> Signals are computed and traded at the same close. The one-day-late column shows what that assumption is worth.</li>
<li><b>Data quality.</b> Free Yahoo prices; {res['big_moves']} daily moves above 50% were kept, not cleaned.</li></ul>"""
    path = out_dir / "report.html"
    path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                    f"<title>Factor risk model and residual alpha</title><style>{STYLE}</style></head><body>{body}</body></html>")
    return path
