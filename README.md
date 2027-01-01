# Factor risk model and residual alpha

[![Tests](https://github.com/shloksah/factor-risk-alpha/actions/workflows/tests.yml/badge.svg)](https://github.com/shloksah/factor-risk-alpha/actions/workflows/tests.yml)
[![Daily predictions](https://github.com/shloksah/factor-risk-alpha/actions/workflows/daily.yml/badge.svg)](https://github.com/shloksah/factor-risk-alpha/actions/workflows/daily.yml)

**[Open the live dashboard](https://shloksah.github.io/factor-risk-alpha/)**, updated after each US trading day.

A small, honest version of the equity research stack at a quant fund:

1. **Risk model.** A Barra-style cross-sectional factor model splits every S&P 500 stock's daily return into common factors and a residual.
2. **Alpha model.** Ridge and LightGBM predict the *residual* return from six simple signals, using purged walk-forward validation.
3. **Evaluation.** Information coefficients (IC), quintiles, factor neutralization and trading costs, judged against a bar set in advance.

> **Survivorship bias.** The universe is *today's* S&P 500, so companies that failed, were acquired or were dropped are missing.
> Read any positive result as an upper bound. [Sharadar](https://data.nasdaq.com/databases/SFA) (Nasdaq Data Link) includes delisted stocks
> and historical index membership, and would fix it: replace `load_constituents` and `load_prices` in `src/data.py`.

## Results (real data, run on 25 Dec 2026)

Risk-model returns cover Dec 2017 to Dec 2026. Alpha predictions are out of sample from Oct 2020 to Dec 2026.

| Question | Answer |
|---|---|
| Does the risk model work? | Yes. Average daily R² is 31%. The market factor correlates 1.00 with Fama-French, momentum 0.80, value 0.65, and size -0.50 against SMB (opposite sign by design). |
| Is there residual alpha? | **No.** The best factor-neutral signal (LightGBM, 21-day) has a rank IC of 0.0054 and a Newey-West t-stat of 1.4. The bar set in advance was 3.0. |
| Would it survive costs? | No. That signal breaks even at 4.1 bps per side against an assumed 10. Its Sharpe is 0.47 before costs and -0.69 after. |

This is a normal outcome for six well-known price and volume signals in the most heavily traded stocks in the world.
No setting was changed after seeing these numbers. Full detail is in `outputs/report.html`.

## Run it

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email"   # optional; the SEC asks automated clients to identify themselves
python run_all.py                               # about 5 minutes the first time; later runs use the cache in data/
python -m src.dashboard                         # builds outputs/dashboard.html
pytest -q                                       # tests on simulated data, no network needed
python run_all.py --simulated                   # code check on made-up prices, output stamped as simulated
```

Needs access to `query1/query2.finance.yahoo.com`, `fc.yahoo.com`, `mba.tuck.dartmouth.edu`, `data.sec.gov` and `raw.githubusercontent.com`.
CPU only. If SEC data is unavailable, the run falls back to price-based factors (no value factor, dollar volume for size) and the report says so.

## Layout

| Path | What it does |
|---|---|
| `run_all.py` | Runs everything and writes `outputs/` |
| `src/config.py` | Every parameter, fixed before seeing results |
| `src/data.py` | Downloads, caching, point-in-time fundamentals |
| `src/factors.py` | Daily exposures: beta, size, momentum, reversal, volatility, value, sectors |
| `src/risk_model.py` | Daily weighted regression, factor returns, residuals, R² |
| `src/alpha.py` | Signals, labels, purged walk-forward, ridge and LightGBM |
| `src/evaluate.py` | IC, decay, quintiles, neutralization, costs |
| `src/pipeline.py`, `src/report.py` | Collects the numbers and writes the report |
| `src/dashboard.py`, `src/dashboard_template.html` | Interactive signal dashboard |
| `src/live.py` | Locks and grades live predictions, one command a day |
| `live/` | The locked record: predictions, models, outcomes, hash chain |
| `.github/workflows/` | Daily run and tests |
| `src/synthetic.py` | Simulated market with known answers, for tests only |
| `notebooks/walkthrough.ipynb` | Step-by-step tour |
| `tests/` | Leakage, accounting and download tests |

## Dashboard

Open `outputs/dashboard.html` in any browser. Choose the model, target, signal version and date range, and every figure is recomputed for that slice:
rolling IC, profit before and after costs, quintile returns, IC decay, the latest top and bottom stocks, and a single-stock view.
The copy in this repo is the backtest snapshot; the [hosted page](https://shloksah.github.io/factor-risk-alpha/) has the current live section.
Build it with `python -m src.dashboard` after `python run_all.py --refresh`. It uses end-of-day prices. The live section updates with `python -m src.live`; the rest is a snapshot of the last backtest.
The verdict in its title always uses the full period, so picking a flattering date range cannot change it.

## Live scorecard

```bash
python -m src.live        # once a day, after the US close and before the next open
```

This one command downloads fresh prices, locks that day's predictions, grades the earlier ones and updates `outputs/dashboard.html`.
The dashboard plots predicted against actual for each locked day, with the end of the backtest beside it under its own heading.

- **Predictions cannot be backdated.** A day is locked only before the next US session opens. A missed day stays blank and is never filled in later.
- **Predictions cannot be edited quietly.** `live/manifest.csv` holds a hash of every file, chained to the row before, and each run checks the chain. Each day's commit on GitHub gives a second, public record of when it was made.
- **The model is the backtest's.** It uses the same code and settings, is saved in `live/models/`, and refits every 63 sessions. A test checks that it reproduces a backtest fold.
- **"Predicted" is a return.** The models predict a rank. It is converted using how far apart returns usually are, measured on training data only.
- **"Actual" is the residual return**, after removing market, sector and style moves. The last 5 sessions can still change if Yahoo posts a late fix; older ones are frozen.
- **The stock list is fixed on the first day**, so a company that is later taken over or dropped still counts.
- **What it can show.** At the strength seen in the backtest, the best signal would need about 29 years of live days to reach a t-stat of 3. A few good weeks prove nothing, but a broken pipeline shows up quickly.

`live/` holds predictions, model files and residual returns, about 1 MB a month plus the models. It contains no raw Yahoo prices. `live/cache/` and `live/live.json` are rebuilt and not committed.

### How it runs on GitHub

`.github/workflows/daily.yml` runs this command at 19:52 New York time on weekdays, commits `live/` and publishes the page to GitHub Pages.
It tries again every hour until 6:52, in case Yahoo is down or GitHub starts a run late. Once a day is locked, the rest stop early. If every run fails, the day stays blank.
**GitHub is the only writer of `live/`.** To run it yourself, use a fork or don't push the result.

## Method

**Risk model.** On each day *t*, for stocks *i*:

`r[i, t+1] = market + Σ exposure[i, k, t] · factor[k, t+1] + sector + residual[i, t+1]`

- Exposures are winsorized at the 1st and 99th percentiles and z-scored daily. They are centred on the cap-weighted mean, so the market portfolio has zero style exposure.
- Weights are √(market cap). An intercept plus all sector dummies is collinear, so cap-weighted sector returns are constrained to sum to zero, as Barra does.
- Market cap uses the price quoted that day times the latest *filed* share count, corrected for splits. Yahoo prices are adjusted for future splits and SEC counts are not, so multiplying them directly is wrong.

**Alpha model.** The label is the sum of residual returns over *t+1…t+h*, for *h* = 5 and 21 days. Signals: residual momentum, 5- and 21-day residual return, volume change, volatility change, and distance from the 52-week high. The model refits quarterly on an expanding window, and the last training label ends before the test block begins.

**Evaluation.** A model passes only if its **factor-neutral** signal has a Newey-West t-stat of at least 3 (higher if the number of tests demands it), makes money after 10 bps per side, and still does when traded a day late.

## Pitfalls checklist

| Pitfall | How this project handles it | What is still exposed |
|---|---|---|
| **Look-ahead bias** | Exposures and signals at *t* use data up to *t*, and returns start at *t+1*. Training labels are purged by the full horizon. A test deletes the future, recomputes everything, and checks that no past value changes. | Trades happen at the same close the signal uses; the report includes a one-day-late version. Sector labels are today's, so stocks moved in the 2018 GICS change carry their new sector throughout. Yahoo can revise history. Quotes on days with no volume are dropped as stale. |
| **Survivorship bias** | Flagged in the report and here. A robustness column scores each stock only after it joined the index, which removes the "added because it went up" effect. | Companies that left are still missing. Only a dataset with delisted stocks fixes this. |
| **Point-in-time fundamentals** | Book value and share counts become usable the trading day *after* the SEC filing date, never at fiscal period end. Late amendments to older periods are ignored. | Share counts are unavailable for Berkshire, Visa, Constellation, Erie and Tyson (several share classes), and recently for Ares, so their size is estimated from dollar volume. Older SEC filings are linked by hand for 13 companies that changed registrant; a few others (such as CRH, Ferguson and Baker Hughes) still have gaps. A few filings contain wrong share counts, which distort one stock's size until corrected. Missing value scores are set to neutral. |
| **Overfitting and multiple testing** | Parameters fixed in advance, no tuning on the test period, a linear baseline, six signals. The t-stat bar reflects the number of tests, and a shuffled-label test confirms the pipeline finds nothing when there is nothing. | The signals come from published papers, so earlier researchers' searching is baked in. Changing a setting after reading the report uses up the out-of-sample period. |
| **Overlapping labels** | Newey-West t-stats, with the naive ones shown for contrast. Training uses every 5th date. | Newey-West is approximate at 21-day overlap. |
| **Costs** | 10 bps per dollar traded on actual turnover, plus the break-even cost. | No market impact, borrow fees or cost of hedging factors. An unhedged version is reported because residual P&L cannot be earned directly. |

## How I'd explain this in a hedge fund interview

1. **Why residual returns?** "Most of a stock's move is market, sector and style. If I train on raw returns, the model learns a factor bet that the fund can already get cheaply. Predicting the residual asks whether I know something about this stock in particular."
2. **How do I know the risk model works?** "Three checks. Daily R² averages 31%. My market, momentum and value factors correlate 1.00, 0.80 and 0.65 with Fama-French. And the typical correlation between two stocks, ignoring sign, falls from 0.33 to 0.04 once factors are removed. Pure noise would give about 0.02, so some common risk is left. It sits in narrow industries: homebuilders still correlate about 0.78 with each other and Delta with United 0.76, because one Consumer Discretionary or Industrials dummy is too coarse. Finer industry factors would be my next step. I don't quote the plain average residual correlation, because the regression forces it close to zero."
3. **How do I prevent leakage?** "A 21-day label at time *t* isn't known until *t+21*, so a naive split leaks. I purge by the full horizon, and I test it: I delete the future, recompute, and check nothing in the past moves."
4. **Why neutralize when the target is already residual?** "The signal can still load on factors, so the portfolio would carry risk I'm not paid for. I regress it on the exposures each day and compare results before and after. What disappears was never stock-specific skill. My 21-day ridge signal shows it: against raw returns its rank IC was 0.021, but half the signal was factor exposure, and after neutralizing the IC was 0.001."
5. **What does the t-stat really mean?** "Daily ICs on 21-day outcomes share 20 of 21 days, so the ordinary t-stat is badly inflated. I use Newey-West and a higher bar, because I ran many tests. On my best model the naive t-stat was 3.8 and the honest one 1.4, so I reported no alpha. It also broke even at 4 bps per side when I assumed 10."
6. **What would I do next with proper data?** "Rebuild it on a survivorship-free universe, use dated sector history, add a factor covariance matrix and an optimizer with a cost term, then look for less crowded data. My banking background helps here: validation, monitoring and drift are the same discipline."
