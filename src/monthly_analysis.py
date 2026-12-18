#%% monthly_analysis.py
"""
Monthly in-sample / out-of-sample evaluation (1-19 Dec 2025).

For every operating day the receding-horizon model is run for these cases:

    sim_aware    17 most similar days, rebound-aware model      (OOS on realized day)
    rec_aware    17 most recent days,  rebound-aware model      (OOS on realized day)
    sim_noreb    17 most similar days, model ignores rebound    (OOS, realization WITH rebound)
    rec_noreb    17 most recent days,  model ignores rebound    (OOS, realization WITH rebound)
    oracle       one scenario = the realized day (perfect foresight within the model)

In-sample: the bids committed by sim_aware / rec_aware are replayed on every
in-sample (price, consumption) pair of that day with the same realization rules
(evaluate_fixed_bids), which gives a per-day in-sample distribution.

KPIs per case and day: net profit, delivered activation, rebound, unrecovered
rebound (sum of backlog at window ends) and undeliverable activation (energy
removed by the delivery cap).

Consumption is normalized per day as in main.py: the factor 1 / (mean of that
day's similar-day in-sample scenarios) gives those scenarios a 1-MW average.
The same factor is applied to the recent-day scenarios and to the realized
day, so all cases of one day face the same realized fleet. Each day is cached
in results_monthly/<date>.pkl, so the run can be interrupted and resumed.

Usage (interactive window, run the cells top to bottom):
    Setup    imports and settings (set N_DAYS for a quick check)
    Helpers  run_day / load_results / summary
    Run      runs every missing day; after each day the figure is redrawn in
             place in the interactive window and fig_monthly.pdf is re-saved
    Summary  per-day and month-total tables from the cache

From a terminal:
    python monthly_analysis.py            # run all missing days, then plot
    python monthly_analysis.py --plot     # only plot from the cache
    python monthly_analysis.py --days 1   # quick check on the first day only
"""
import os
import sys
import io
import pickle
import time
import importlib
import contextlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import scenario_generation, scenarios, bidding_model, funcitons1
for _m in (scenario_generation, scenarios, bidding_model, funcitons1):
    importlib.reload(_m)   # pick up code edits without restarting the kernel

from src.scenario_generation import run_pipeline
from src.scenarios import scenarios_from_pipeline
from src.bidding_model import run_fleet_model, evaluate_fixed_bids
from src.funcitons1 import plot_monthly

# -------------------------------
# Settings (as in main.py)
# -------------------------------
WINDOWS = [list(range(0, 25)), list(range(25, 50)),
           list(range(50, 80)), list(range(80, 96))]
FEE = 0
ALPHA = 0.8
THETA = 50
K_NEIGHBORS = 17
CONS_ZERO_CAP = 0.15
SEED = 1

DAYS = pd.date_range("2025-12-01", "2025-12-19", freq="D")
N_DAYS = None          # e.g. 1 for a quick check; None = all of DAYS
OUT_DIR = "results_monthly"
FIG_PDF = "fig_monthly.pdf"
QUIET = True           # mute the per-day pipeline / model printout during the run
THREADS = 4            # Gurobi threads per solve (None = all cores); speed only

if N_DAYS is not None:
    DAYS = DAYS[:N_DAYS]
os.makedirs(OUT_DIR, exist_ok=True)

#%%
# -------------------------------
# Helpers
# -------------------------------


def _kpis(r):
    return {
        "profit": float(r["profit_net_total"]),
        "profit_act": float(r["profit_act_total"]),
        "profit_reb": float(-r["profit_reb_total"]),
        "E_act": float(r["E_act_q"].sum()),
        "E_reb": float(r["E_reb_q"].sum()),
        "unrecovered": float(r["backlog_end_window"].sum()),
        "undeliverable": float(r["E_undeliv_q"].sum()),
        "runtime_min": float(r["runtime_min"]),
    }


def _is_eval(r, sc, scale, spot):
    """Replay the committed bids on every in-sample pair."""
    out = {k: [] for k in ("profit", "E_act", "E_reb", "unrecovered", "undeliverable")}
    for w in range(sc["n_in"]):
        ev = evaluate_fixed_bids(r["p_bid_q"], r["lambda_bid_q"], WINDOWS,
                                 sc["EAM_in"][:, w], sc["IMB_in"][:, w],
                                 sc["CONS_in"][:, w, :] * scale, spot)
        out["profit"].append(ev["profit_net_total"])
        out["E_act"].append(ev["E_act_total"])
        out["E_reb"].append(ev["E_reb_total"])
        out["unrecovered"].append(ev["unrecovered_total"])
        out["undeliverable"].append(ev["E_undeliv_total"])
    return {k: np.array(v) for k, v in out.items()}


def run_day(day):
    res = {"day": day}
    actual = None
    scale = None
    for sel, tag in (("similar", "sim"), ("recent", "rec")):
        po = run_pipeline(day, k_neighbors=K_NEIGHBORS, make_plots=False,
                          cons_zero_cap=CONS_ZERO_CAP, selection=sel)
        sc = scenarios_from_pipeline(po, seed=SEED, W_out=0, max_zero_fraction=CONS_ZERO_CAP)
        W = sc["n_in"]
        if scale is None:   # similar days come first: their in-sample mean -> 1 MW
            scale = 1.0 / sc["CONS_in"].sum(axis=2).mean()
            res["scale"] = scale
        CONS_in = sc["CONS_in"].sum(axis=2) * scale
        spot = sc["SPOT_actual"]
        actual = {"EAM": sc["EAM_actual"], "IMB": sc["IMB_actual"],
                  "CONS": sc["CONS_actual"] * scale, "SPOT": spot}
        res[f"{tag}_days"] = ([str(d.date()) for d in po["price_days"]],
                              [str(d.date()) for d in po["cons_days"]])
        res[f"{tag}_W"] = W
        res[f"{tag}_IS_mean_MW"] = float(CONS_in.mean())

        for aware, case in ((True, "aware"), (False, "noreb")):
            r = run_fleet_model(FEE, spot, ALPHA, WINDOWS, sc["EAM_in"], sc["IMB_in"], CONS_in,
                                range(actual["CONS"].shape[1]), W, THETA,
                                EAM_real=actual["EAM"], IMB_real=actual["IMB"],
                                consumption_real=actual["CONS"],
                                rebound_aware=aware, verbose=False, threads=THREADS)
            res[f"{tag}_{case}"] = _kpis(r)
            res[f"{tag}_{case}_bids"] = (r["p_bid_q"], r["lambda_bid_q"])
            if aware:
                res[f"{tag}_IS"] = _is_eval(r, sc, scale, spot)

    # --- Oracle: the realized day as the single scenario ---
    r = run_fleet_model(FEE, actual["SPOT"], ALPHA, WINDOWS,
                        actual["EAM"][:, None], actual["IMB"][:, None],
                        actual["CONS"].sum(axis=1)[:, None],
                        range(actual["CONS"].shape[1]), 1, THETA,
                        EAM_real=actual["EAM"], IMB_real=actual["IMB"],
                        consumption_real=actual["CONS"], verbose=False,
                        threads=THREADS)
    res["oracle"] = _kpis(r)
    res["oracle_bids"] = (r["p_bid_q"], r["lambda_bid_q"])
    res["realized_mean_MW"] = float(actual["CONS"].sum(axis=1).mean())
    return res


def load_results():
    out = []
    for d in DAYS:
        f = os.path.join(OUT_DIR, f"{d.date()}.pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                out.append(pickle.load(fh))
    return out


def _status_line(res, minutes):
    return (f"{res['day'].date()} done in {minutes:.1f} min | "
            + " | ".join(f"{c} {res[c]['profit']:.0f}"
                         for c in ("sim_aware", "rec_aware", "sim_noreb",
                                   "rec_noreb", "oracle")))


def run_month(live=True):
    """
    Run every day of DAYS that is not cached yet. After each day the figure is
    redrawn from all cached days, re-saved to FIG_PDF and (if live) updated in
    place in the interactive window.
    """
    handle = None
    if live:
        try:
            from IPython.display import display
            fig = plot_monthly(load_results(), fname=FIG_PDF, show=False) if load_results() else None
            if fig is not None:
                handle = display(fig, display_id=True)
                plt.close(fig)
        except ImportError:
            live = False

    for d in DAYS:
        f = os.path.join(OUT_DIR, f"{d.date()}.pkl")
        if os.path.exists(f):
            print(f"{d.date()} cached")
            continue
        print(f"{d.date()} running ...", flush=True)
        t0 = time.time()
        if QUIET:
            with contextlib.redirect_stdout(io.StringIO()):
                res = run_day(d)
        else:
            res = run_day(d)
        with open(f, "wb") as fh:
            pickle.dump(res, fh)
        print(_status_line(res, (time.time() - t0) / 60), flush=True)

        # Redraw the figure with all days so far and re-save the PDF.
        fig = plot_monthly(load_results(), fname=FIG_PDF, show=False)
        if live:
            if handle is None:
                handle = display(fig, display_id=True)
            else:
                handle.update(fig)
        plt.close(fig)


def summary(results):
    cases = ["sim_aware", "rec_aware", "sim_noreb", "rec_noreb", "oracle"]
    rows = []
    for r in results:
        row = {"day": str(r["day"].date())}
        for c in cases:
            row[c] = r[c]["profit"]
        row["sim_IS_P50"] = np.median(r["sim_IS"]["profit"])
        row["rec_IS_P50"] = np.median(r["rec_IS"]["profit"])
        rows.append(row)
    df = pd.DataFrame(rows).set_index("day")
    print("\nNet profit per day [EUR]:")
    print(df.round(1).to_string())
    print("\nMonth totals:")
    print(df.sum().round(1).to_string())
    for key in ("E_act", "unrecovered", "undeliverable"):
        tot = {c: sum(r[c][key] for r in results) for c in cases}
        print(f"  {key:14s}: " + ", ".join(f"{c} {v:.3f}" for c, v in tot.items()))
    return df





#%%
# -------------------------------
# Run (live figure + PDF after every day)
# -------------------------------
run_month(live=True)

#%%
# -------------------------------
# Summary and final figure
# -------------------------------
results = load_results()
summary(results)
plot_monthly(results, fname=FIG_PDF)  

#%%
# -------------------------------
# Terminal entry point
# -------------------------------
if __name__ == "__main__":
    if "--days" in sys.argv:
        DAYS = DAYS[:int(sys.argv[sys.argv.index("--days") + 1])]
    if "--plot" not in sys.argv:
        run_month(live=False)
    results = load_results()
    summary(results)
    plot_monthly(results, fname=FIG_PDF, show=False)
