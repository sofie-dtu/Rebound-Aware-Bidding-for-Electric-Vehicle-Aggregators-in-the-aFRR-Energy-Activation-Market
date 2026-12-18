# Rebound-Aware Bidding for Electric Vehicle Aggregators in the aFRR Energy Activation Market

Code accompanying the paper **"Rebound-Aware Bidding for Electric Vehicle Aggregators in the aFRR Energy Activation Market"**
by Sofie Davidsen, Torine R. Herstad, and Jalal Kazempour
(Technical University of Denmark, 2026).

The repository implements a stochastic receding-horizon bidding model for an aggregator of EV
chargers in the Nordic aFRR energy activation market (EAM). It includes the similar-day scenario
generation, a generator for synthetic charging data, the single-day case study, the 19-day monthly
evaluation, and the sensitivity analysis to the risk-aversion percentile θ.

📄 Paper: *TODO: DOI / arXiv link*

---

## Data and reproducibility

**The EV charging data used in the paper is confidential. The market and weather data is public
and is included in this repository.**

| Input | Access | Resolution | In this repository |
|---|---|---|---|
| aFRR activation prices (EAM) | 🌍 public | 1 s | `data/EAM.zip` (unzip first, see below) |
| Imbalance prices | 🌍 public | 15 min | `data/Imbalance/` |
| Day-ahead (spot) prices | 🌍 public | 15 min | `data/SpotPrice/` |
| Weather (temperature, wind) | 🌍 public | 1 h (UTC), interpolated to 15 min | `data/Weather/` |
| Per-charger EV consumption | 🔒 **confidential** | 15 min | synthetic substitute, see below |

The EV charging data was provided by an industrial partner under a non-disclosure agreement and
cannot be published. Instead, `src/make_synthetic_charging.py` generates a synthetic fleet with
the structure and resolution that the model requires, aligned to the date range of the market data
included here.

The market data is real, and only the fleet is synthetic. A run therefore reproduces the
workflow and the qualitative behaviour of the model, not the numbers in the paper:

| Carries over | Does not carry over |
|---|---|
| When bids are placed and at what price | Absolute profit in € |
| How activation and rebound interact within a flexibility window | The exact similar days selected |
| The direction of the θ sensitivity | Figures matching the paper line by line |
| Whether the rebound backlog is recovered within each window | |

### Choosing the consumption data

The loader in `src/scenario_generation.py` reads one of two sets of consumption files from
`data/Consumption/`:

| Setting | Files | Use |
|---|---|---|
| `"synthetic"` | `Consumption_agg_15min.csv`, `Consumption_perBox_15min.csv` | written by `make_synthetic_charging.py` |
| `"real"` | `Consumption_agg_15min_true.csv`, `Consumption_perBox_15min_true.csv` | confidential, not distributed |
| `"auto"` (default) | real files if present, otherwise synthetic | |

Set it with `CONSUMPTION_DATA` at the top of `main.py` and `monthly_analysis.py`, with
`scenario_generation.set_consumption_data(...)`, or with the environment variable
`EV_CONSUMPTION_DATA`. The data set in use is printed when the data is loaded.

To run the model on your own fleet, save it as the `"real"` files in the format below.

### Consumption file format

Both files are comma-separated, with timezone-naive timestamps at 15-min resolution and power in kW:

| File | Columns |
|---|---|
| `Consumption_perBox_15min*.csv` | `timestamp`, `chargeBoxId`, `power` |
| `Consumption_agg_15min*.csv` | `timestamp`, `power` (fleet total) |

The data covers October 2025 to April 2026 (`TIME_START` / `TIME_END` in `src/scenario_generation.py`).

---

## Getting started

**1. Install the dependencies** (developed with Python 3.9):

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scienceplots gurobipy
```

The model is solved with Gurobi and needs a licence; free academic licences are available at
[gurobi.com/academia](https://www.gurobi.com/academia/academic-program-and-licenses/).

**2. Unzip the activation prices.** The 1-s EAM series is about 190 MB, so it is stored zipped:

```bash
unzip data/EAM.zip -d data/      # creates data/EAM/EAM_clean_DK1.csv
```

**3. Generate the synthetic charging data** (skip if `data/Consumption/` already contains it):

```bash
python src/make_synthetic_charging.py
```

The script needs no arguments. It reads the date range from the market data in `data/` and the
daily temperature from `data/Weather/Weather_clean.csv`, so the similar-day search has real
signal to match on. Options such as `--chargers` (default 100) and `--seed` are listed by `--help`.

**4. Run the analyses** from the repository root. Both scripts are organised in `#%%` cells and
can be run cell by cell in an interactive window (VS Code, Spyder, Jupyter).

| Script | What it runs | Output |
|---|---|---|
| `main.py`, first cells | single-day case study (18 December 2025) | Figs. 5–7 |
| `main.py`, θ cell | θ ∈ {10, …, 90} on 14–18 December (45 solves, cached in `results_theta/`) | θ figure (online appendix) |
| `main.py`, later cells | further sweeps over α and the number of scenarios, not reported in the paper | – |
| `monthly_analysis.py` | 1–19 December 2025, five cases per day (cached in `results_monthly/`) | Fig. 8 |

`monthly_analysis.py` can also be run from a terminal:

```bash
python monthly_analysis.py            # run all missing days, then plot
python monthly_analysis.py --days 1   # quick check on the first day only
python monthly_analysis.py --plot     # redraw the figure from the cache
```

The θ sweep and the monthly run take a while, roughly an hour or more each on a laptop. Their
results are cached per day, so an interrupted run resumes, and the figures can be redrawn without
re-solving. Delete the cache folder to re-run.

---

## Repository layout

```
.
├── main.py                         # case study, θ sensitivity, further sweeps
├── monthly_analysis.py             # 19-day evaluation (Fig. 8)
├── clustering_utils.py             # similar-day statistics and temporal features
│
├── src/
│   ├── bidding_model.py            # receding-horizon MILP (Gurobi), realization, fixed-bid evaluation
│   ├── scenario_generation.py      # data loading and similar-day (k-NN) selection
│   ├── scenarios.py                # assembles the in-sample scenario set and the realized day
│   ├── make_synthetic_charging.py  # synthetic EV charging data
│   ├── sensitivity.py              # parameter sweeps, caching, and in-sample risk evaluation
│   ├── utils.py                    # scenario-matrix extraction from the time series
│   ├── funcitons1.py               # result figures
│   ├── IEEE_plotting_functions.py  # IEEE figure style and fixed panel geometry (new_fig / save_fig)
│   ├── visualization.py            # scenario-selection diagnostic figures
│   └── Figures.py                  # flexibility-window / decision-timing figure
│
├── data/
│   ├── EAM.zip                     # aFRR activation prices           (public)
│   ├── Imbalance/                  # imbalance prices                 (public)
│   ├── SpotPrice/                  # day-ahead prices                 (public)
│   ├── Weather/                    # temperature and wind             (public)
│   └── Consumption/                # EV charging data, synthetic
│
└── README.md
```

---

## Method overview

```
   data/ (public, included)                    src/make_synthetic_charging.py
   EAM · imbalance · spot · weather            (or your own charging data)
                    │                                        │
                    └────────────────┬───────────────────────┘
                                     ▼
   for one operating day┌──────────────────────────────┐
                        │  scenario_generation.py      │   k = 17 similar historical days,
                        │  k-NN on day-ahead drivers   ├─► selected on spot price + wind (prices)
                        │  + calendar features         │   and temperature (consumption)
                        └──────────────────────────────┘
                                     │
                                     ▼
                        ┌──────────────────────────────┐
                        │  scenarios.py                │   Ω: in-sample (price × consumption) pairs
                        │  pairing, zero-day filtering ├─►  + the operating day's realized data
                        └──────────────────────────────┘
                                     │
                                     ▼
                        ┌──────────────────────────────┐
                        │  bidding_model.py            │   for every quarter q:
                        │  receding horizon, 96 MTUs   ├─► commit (p_bid_q, λ_bid_q), settle against
                        │  one MILP per step (Gurobi)  │   the realized day, update rebound backlog
                        └──────────────────────────────┘
                                     │
                                     ▼
              funcitons1.py / sensitivity.py → figures and KPIs
```

**Time structure.** The operating day has 96 quarter-hours (market time units, MTUs), grouped
into *flexibility windows*. The model plans each window so that the curtailed energy is recovered
before the window ends. At decision step `q_k` it considers the remaining quarters of the window
but commits only the bid for `q_k`. It then settles that bid against the realized data, updates
the rebound backlog and moves to the next quarter. In the realization, energy that the charger
headroom does not allow to be recovered in time is carried forward and reported as
*unrecovered rebound*.

**Evaluation.** Bids are optimized on the in-sample scenarios only and settled against the
operating day's realized data, so the reported profits are out of sample. For an in-sample view,
the committed bids are also settled on every in-sample scenario with the same realization rules
(`evaluate_fixed_bids`). Activation is settled at 1-s resolution against the realized EAM price,
which is why the EAM arrays have 86 400 values per day. The other series are at quarter-hour
resolution (96 values per day).

---

## Consumption-data generation

`src/make_synthetic_charging.py` builds the fleet one charger at a time, from charging sessions
rather than from a smooth aggregate profile, because the model depends on that structure:

```
   charger population, arrival/dwell distributions, temperature
        │
        ▼
   individual charging sessions   (arrival time, dwell, rated power, taper)
        │
        ▼
   per-charger 15-min profiles    Consumption_perBox_15min.csv   [kW]
        │
        ▼
   fleet aggregation              Consumption_agg_15min.csv      [kW]
        │
        ▼
   scenario_generation.py → normalized baseline consumption scenarios
```

It is a *model* of a fleet, not a sample from one. It carries no information about the real fleet,
and numbers produced from it should not be reported as results.

---

## Notation: paper ↔ code

The code uses the paper's symbols, so the constraints can be read next to the formulation.
Constraint comments in `bidding_model.py` give the paper's equation labels (`eq:c1`, `eq:c2`, …).

| Paper | Code | Meaning | Unit |
|---|---|---|---|
| $p^{\mathrm{bid}}_q$ | `p_bid_q` | committed capacity bid in quarter *q* | MW |
| $\lambda^{\mathrm{bid}}_q$ | `lambda_bid_q` | committed price bid | €/MWh |
| $\lambda^{\mathrm{eam}}_{q\omega}$ | `EAM_scenarios_q` | activation price (quarterly mean of the 1-s series) | €/MWh |
| $\lambda^{\mathrm{imb}}_{q\omega}$ | `min_imbalance_scenarios` | imbalance price | €/MWh |
| $\lambda^{\mathrm{da}}_q$ | `spot_price` | day-ahead price | €/MWh |
| $P^{\mathrm{base}}_{q\omega}$ | `consumption_scenarios` | fleet baseline consumption | MW |
| $e^{\mathrm{act}}, e^{\mathrm{reb}}$ | `e_act`, `e_reb` | activation / rebound energy | MWh |
| $x_{q\omega}$ | `x` | activation trigger (binary, big-M) | – |
| $s_\omega$ | `s` | energy-balance slack | MWh |
| $B_c$ | `B` | rebound backlog per charger | MWh |
| $H_c, H^{\mathrm{agg}}$ | `H_c`, `H_agg` | rebound headroom, charger / fleet | MW |
| $\alpha$ | `alpha` | share of baseline consumption offered, α ∈ (0, 1] | – |
| $\theta$ | `theta` | imbalance-price percentile in the price-bid floor | % |
| $\sigma$ | `sigma` | slack penalty | €/MWh |
| $\Omega$ | `Omega`, `n_omega` | in-sample scenario set | – |
| $\mathcal{C}$ | `N_charge` | chargers in the fleet | – |
| $\mathcal{Q}^{\mathrm{win}}$ | `WINDOWS` | flexibility windows (lists of quarter indices) | – |

---

## Key parameters

**Case-study settings**, at the top of `main.py` (and repeated in `monthly_analysis.py`):

| Parameter | Value | Description |
|---|---|---|
| `target_day` | `"2025-12-18"` | operating day of the case study |
| `zone` | `"DK1"` | Danish bidding zone |
| `alpha` | `0.8` | share of baseline consumption offered as capacity |
| `theta` | `50` | imbalance-price percentile in the price-bid floor |
| `fee` | `0` | activation fee added to the price floor [€/MWh] |
| `WINDOWS` | 4 windows | quarters 0–24, 25–49, 50–79, 80–95 |
| `k_neighbors` | `17` | similar days selected for prices and for consumption |
| `cons_zero_cap` | `0.15` | maximum share of zero quarters for a consumption day |
| `W_out` | `0` | held-out pairs; 0 = all pairs in-sample (the evaluation uses the realized day) |
| `CONSUMPTION_DATA` | `"auto"` | consumption data set, see above |

The number of in-sample scenarios |Ω| is not set by hand: it is the number of valid
(price, consumption) pairs from the pipeline, e.g. 17 × 15 = 255 on 18 December after two
zero-heavy consumption days are dropped.

**Solver settings**, as defaults of `run_fleet_model` in `src/bidding_model.py`:

| Parameter | Default | Description |
|---|---|---|
| `sigma` | `1e5` | slack penalty [€/MWh] |
| `M` | `1e6` | big-M for the activation trigger |
| `time_limit` | `120` | Gurobi time limit per step [s] |
| `threads` | `None` | Gurobi threads (None = all cores) |
| `LOOKBACK_Q` | `12` | quarters in the 3-hour power-cap look-back (module constant) |

---

## Contact

Questions about the model, the consumption-data generation, or the data format:

Sofie Davidsen — sodav@dtu.dk
