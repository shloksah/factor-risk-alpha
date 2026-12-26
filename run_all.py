"""End to end: python run_all.py  [--refresh]  [--simulated]

--simulated runs on made-up prices as a code check. It writes to outputs_simulated/,
and every chart and page is stamped as simulated.
"""
import argparse
import os
import subprocess
import sys

from src import config as cfg, data, pipeline, report, synthetic


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh", action="store_true", help="download everything again")
    p.add_argument("--simulated", action="store_true", help="code check on made-up prices")
    p.add_argument("--no-notebook", action="store_true", help="skip executing the notebook")
    a = p.parse_args()

    out = cfg.ROOT / ("outputs_simulated" if a.simulated else "outputs")
    out.mkdir(exist_ok=True)
    d = synthetic.make_market(reversal=0.02) if a.simulated else data.load_all(a.refresh)
    res = pipeline.run(d)

    res["factor_returns"].to_csv(out / "factor_returns.csv", float_format="%.6g")
    res["r2"].to_csv(out / "r2.csv", float_format="%.6g")
    for name in ("factor_summary", "summary", "decay", "quintiles", "feature_ic"):
        res[name].to_csv(out / f"{name}.csv", float_format="%.6g")
    for (model, h), pred in res["predictions"].items():
        pred.astype("float32").to_parquet(out / f"predictions_{model}_{h}d.parquet")
    print("report:", report.write_report(res, out, a.simulated))

    if not a.no_notebook:
        target = ["--output-dir", str(out)] if a.simulated else ["--inplace"]
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", *target,
                        str(cfg.ROOT / "notebooks" / "walkthrough.ipynb")],
                       check=True, env={**os.environ, "SIMULATED": "1" if a.simulated else ""})


if __name__ == "__main__":
    main()
