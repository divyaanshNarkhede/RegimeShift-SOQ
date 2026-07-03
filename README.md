# RegimeShift — Macro-Aware Tactical Asset Allocation for the Indian Market

**Summer of Quant — Advanced Project** | Divyaansh Narkhede

A system that detects the market's hidden **regime** — *Bull / Bear / Crisis* — from NSE data with a **Hidden Markov Model**, and automatically rebalances a multi-asset portfolio (NSE equities + gold + government bonds) to match, using **convex optimization** with a different objective per regime. Everything is evaluated with a strict **walk-forward validation harness** (models re-fit on past data only, at every step), **transaction costs** are explicitly modeled, and the strategy is compared against static **60/40** and **equal-weight** benchmarks.

**Pipeline:** data → features → regime detection → optimization → backtest → results — all in one notebook, [`RegimeShift.ipynb`](RegimeShift.ipynb).

![Out-of-sample regimes](outputs/fig6_regimes_oos.png)

*Walk-forward (out-of-sample) regime labels on the Nifty 50. The bottom panel is the causally-filtered crisis probability `P(Crisis | data ≤ t)`: with no day ever hand-labeled, the model flags Russia's invasion of Ukraine (Feb–Mar 2022), the Indian election-result shock (Jun 2024) and the 2026 gold-unwind turbulence — each call made by a model that had never seen that day or any day after it.*

## Results (out-of-sample: Jan 2022 → Jul 2026, 1,103 trading days)

| Strategy | CAGR | Ann.Vol | Sharpe | Sortino | MaxDD | Calmar | Ann.Turnover |
|---|---|---|---|---|---|---|---|
| **RegimeShift (gross)** | **12.3%** | 12.7% | 0.98 | 1.37 | −15.8% | 0.78 | 8.2× |
| **RegimeShift (net, 10 bps)** | **11.4%** | 12.7% | 0.92 | 1.28 | −16.0% | 0.72 | 8.2× |
| 60/40 (net, 10 bps) | 7.0% | 8.8% | 0.82 | 1.16 | −11.4% | 0.62 | 0.4× |
| Equal-weight (net, 10 bps) | 13.8% | 8.7% | 1.54 | 2.20 | −12.7% | 1.09 | 0.5× |
| NIFTY buy & hold | 7.0% | 13.9% | 0.56 | 0.78 | −16.5% | 0.42 | — |

*Sharpe/Sortino at 0% risk-free rate (a constant rf shifts all rows equally). Cost sensitivity at 0/5/10 bps is in the notebook and [`outputs/cost_sensitivity.csv`](outputs/cost_sensitivity.csv).*

**Honest reading of this table** (this project is about leak-free evaluation, so the losses get reported next to the wins):

- RegimeShift clearly beats the portfolios with comparable equity DNA — **+4.4% CAGR over 60/40 and NIFTY buy & hold net of costs**, with better Sharpe, Sortino and Calmar. The allocation chart shows why: it de-risked into gold/gilts through the 2022 bear and re-risked for the 2023–24 rally.
- **The static equal-weight benchmark won on Sharpe/Calmar this period.** No mystery: gold (in INR) returned ≈ **+190%** over the OOS window, so a portfolio statically parked ⅓ in gold rode the entire super-cycle at low volatility. RegimeShift holds large gold only in Bear/Crisis; in Bull it deliberately holds equity. That is a period-specific outcome — and exactly the kind of finding a leak-free backtest is supposed to surface rather than quietly tune away.

![Equity curves](outputs/fig8_equity_curves.png)

## Key decisions (and why)

### Data
| Role | Ticker | Instrument |
|---|---|---|
| Equities | `^NSEI` | Nifty 50 index |
| Gold | `GOLDBEES.NS` | Nippon India Gold BeES ETF (INR) |
| Bonds | `LTGILTBEES.NS` | Nippon India Long Term Gilt BeES ETF (8+ yr G-secs) |
| Fear gauge | `^INDIAVIX` | India VIX — used as a *feature*, never traded |

- **Why the sample starts 2020-01-01.** The long-term gilt ETF barely traded before 2020 (stale Yahoo prices on >80% of days in 2018–19), and the alternative `SETF10GILT.NS` has 146 days of ±3–22% illiquidity bad-prints before 2021 — unusable for covariance estimation. From 2020 all three assets have reliable daily prints. Prices are still downloaded from Sep 2019 so rolling features (built from NIFTY/VIX, which are clean) warm up *before* the sample starts.
- **Vendor glitch repair.** Yahoo quotes `GOLDBEES.NS` at exactly 1/100 of its true price on 2019-12-19/20 (fake ±460% "returns"). A conservative repair rescales a price only when it sits ~a power of ten from the local median, by exactly that power of ten — genuine moves can never be touched. (The wild ±8–12% gold days in early 2026 were cross-checked against COMEX futures and are **real**, so they stay.)
- Everything sits on the NSE trading calendar; rare residual ETF gaps (~1% of days) are forward-filled (stale day = 0% return, next day carries the catch-up move). `auto_adjust=True` so ETF prices include dividends/splits.

### Features (4, all causal trailing-window statistics of NSE data)
`ret_1d` (direction), `mom_21` (1-month trend), `vol_21` (annualized 21-day realized vol — the most reliable crisis marker), `log_vix` (implied fear from the options market). Regimes are defined by the *equity market's* mood; gold/bonds are the response, not the signal. Few features on purpose: every extra one adds HMM parameters that must be estimated from a ~2-year initial training window.

### HMM (`hmmlearn.GaussianHMM`)
- **Why 3 regimes:** chosen a priori to match the economic hypothesis (Bull/Bear/Crisis), not tuned. Two states can't separate "steady decline" from "violent panic" — and the optimal *response* to those differs.
- **`covariance_type="diag"`:** with ~500 initial training observations and 4 features, diagonal emissions (32 params) are far less overfit-prone than full covariances (50).
- **5 random restarts per fit, fixed seeds** → best training log-likelihood wins; fully reproducible.
- **States are labeled automatically** from training moments only (highest mean vol → Crisis; of the rest, higher mean momentum → Bull). No day is ever labeled by hand.
- **Causal inference:** `model.predict()`/`predict_proba()` *smooth* — they use observations from **after** t. The notebook implements the **forward filter** (`P(state_t | obs 1..t)`) instead, which is what a live trader could actually compute at the close of day t.

### Walk-forward validation (mandatory, and tested)
Expanding training window (initial 504 days ≈ 2 years, so COVID is in the first training set), 63-day (quarterly) test windows, **18 folds**. Inside every fold: z-scoring stats from the training slice only → HMM fit on the training slice only → states relabeled from training moments → causal filtering for test days. Three checks **run as assertions on every execution**:
1. every fold's training window ends strictly before its test window;
2. **leak canary** — the filtered probability at day t is bit-identical whether or not any data after t exists;
3. every feature row at day t is unchanged when all data after t is deleted.

### Portfolio optimization (`cvxpy`, per regime, per fold)
| Regime | Objective |
|---|---|
| Bull | maximize μᵀw − 2·wᵀΣw (return-seeking; convex surrogate of Sharpe max) |
| Bear | maximize μᵀw − 10·wᵀΣw (defensive, 5× risk penalty) |
| Crisis | minimize wᵀΣw (pure capital preservation — expected returns are unestimable in panics) |

Long-only, fully invested, 80% single-asset cap. μ and Σ are estimated **per fold, from that fold's training days of each regime only** (≥40 days, else all training days), with 20% shrinkage of Σ toward its diagonal. The optimizer rediscovers textbook behavior on its own: Bull → equity at the cap, Bear → gold + gilts, Crisis → the min-variance corner (gold-heavy).

### Backtest & costs
- Regime confirmed at close of day *t−1* → traded at close of day *t* (one-day implementation lag).
- A regime switch is acted on only after persisting **2 consecutive days** (filtered probabilities flicker at boundaries; whipsaw + costs would bleed returns). Still causal — uses only past labels.
- Weights **drift** between rebalances; drift-reset every 21 days.
- **Cost = bps × Σ|w_target − w_drifted|** on every rebalance, including the initial buy-in; headline **10 bps** (conservative end of the 5–10 bps spec), with 0/5/10 bps shown. Benchmarks are monthly-rebalanced and pay the same costs.

## Repository layout

```
RegimeShift.ipynb    ← the full pipeline, executed top-to-bottom with all outputs
regimeshift.py       ← the same pipeline as an importable/runnable script (python regimeshift.py)
requirements.txt
data/close_prices.csv   ← cached Yahoo prices (delete to re-download fresh)
outputs/                ← all figures + results_summary.csv + cost_sensitivity.csv
```

## How to run / reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.9+
pip install -r requirements.txt
jupyter notebook RegimeShift.ipynb                    # Run All (~2–4 min)
# or, headless:
jupyter nbconvert --to notebook --execute --inplace RegimeShift.ipynb
# or the script version:
python regimeshift.py
```

Every random seed is fixed (`RNG_SEED = 42`, deterministic HMM restart seeds), so re-running reproduces every number and figure exactly from the shipped data cache. Delete `data/close_prices.csv` to pull fresh data from Yahoo Finance — results then extend to the latest close automatically, with no other change (nothing in the pipeline is fit to a specific date range).

## Limitations

Single 4.5-year OOS window dominated by a gold super-cycle; linear costs (no market impact/slippage model); Gaussian emissions (Student-t would fit fat tails better); hard regime switches (probability-weighted soft allocations would cut whipsaw further); crisis *entry* costs — with 2-day confirmation + 1-day lag, the first shock days are absorbed at Bull weights, so regime switching mitigates the persistent part of bad regimes, not the first 72 hours. Natural extensions: FRED macro features, soft allocation `w = Σ P(regime)·w_regime`, per-regime Sortino objectives.
