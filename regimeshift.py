"""
RegimeShift — HMM regime detection + regime-conditional portfolio optimization.

Pipeline: data -> features -> walk-forward HMM regime detection ->
cvxpy optimization -> backtest with transaction costs -> metrics.

Every signal at time t uses only data dated <= t:
  * features are rolling-window (never centered, never full-sample scaled)
  * per fold, the scaler and HMM are fit on the training slice only
  * regimes on test days come from causal forward filtering (P(state_t | obs_1..t)),
    not from Viterbi/smoothing over the whole test window
  * a regime detected at the close of day t is traded at the close of day t+1
"""

import numpy as np
import pandas as pd
import cvxpy as cp
import yfinance as yf
from pathlib import Path
from hmmlearn import hmm
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

RNG_SEED = 42
TRADING_DAYS = 252

# LTGILTBEES.NS (the bond sleeve) barely traded before 2020 (stale prices on
# >80% of days in 2018-19), so the investable sample starts where all three
# assets have reliable daily prints. Data is downloaded from DOWNLOAD_START so
# rolling features (computed from NIFTY/VIX only, both clean since 2018) have
# their warmup before the sample begins and no sample days are lost.
DOWNLOAD_START = "2019-09-01"
SAMPLE_START = "2020-01-01"

TICKERS = {
    "NIFTY": "^NSEI",          # NSE equities (Nifty 50 index)
    "GOLD": "GOLDBEES.NS",     # Nippon India Gold BeES ETF (INR)
    "BONDS": "LTGILTBEES.NS",  # Nippon India Long Term Gilt BeES ETF (INR)
    "VIX": "^INDIAVIX",        # India VIX (feature only, not traded)
}
ASSETS = ["NIFTY", "GOLD", "BONDS"]
FEATURES = ["ret_1d", "mom_21", "vol_21", "log_vix"]
REGIMES = ["Bull", "Bear", "Crisis"]

# ---------------------------------------------------------------- data


def fix_decimal_scale_glitches(price: pd.Series, window: int = 21) -> pd.Series:
    """Repair vendor decimal-scale errors (prices off by 10x/100x for a few days).

    A point is corrected only when its log-price sits ~a power of ten away from
    the local rolling median, and it is rescaled by exactly that power of ten,
    so genuine market moves are never touched. (GOLDBEES.NS is quoted at 1/100
    of its true price on 2019-12-19/20 in Yahoo data.)
    """
    lp = np.log(price)
    med = lp.rolling(window, center=True, min_periods=5).median()
    decades = ((med - lp) / np.log(10)).round()
    glitch = (np.abs(med - lp - decades * np.log(10)) < np.log(2)) & (decades != 0)
    fixed = price.copy()
    n = int(glitch.sum())
    if n:
        fixed[glitch] = price[glitch] * 10.0 ** decades[glitch]
        days = ", ".join(str(d.date()) for d in price.index[glitch])
        print(f"[data] fixed {n} decimal-scale glitch day(s) in "
              f"'{price.name}': {days}")
    return fixed


def load_data(start=DOWNLOAD_START, cache_dir="data") -> pd.DataFrame:
    """Download daily close prices, repair known vendor glitches, align calendars.

    Everything is put on the NIFTY (NSE) trading calendar. The ETFs' rare
    missing prints (~1% of days) are forward-filled: a stale day shows a 0%
    return and the next trade day carries the catch-up move.
    """
    cache = Path(cache_dir) / "close_prices.csv"
    if cache.exists():
        close = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"[data] loaded cached prices from {cache}")
    else:
        raw = yf.download(list(TICKERS.values()), start=start,
                          progress=False, auto_adjust=True)
        close = raw["Close"].rename(
            columns={v: k for k, v in TICKERS.items()})[list(TICKERS)]
        cache.parent.mkdir(exist_ok=True)
        close.to_csv(cache)
        print(f"[data] downloaded and cached prices to {cache}")

    for col in ASSETS:
        close[col] = fix_decimal_scale_glitches(close[col])

    close = close.dropna(subset=["NIFTY"])   # NSE trading days only
    close[["GOLD", "BONDS", "VIX"]] = close[["GOLD", "BONDS", "VIX"]].ffill()
    return close.dropna()


# ------------------------------------------------------------ features


def build_features(close: pd.DataFrame) -> pd.DataFrame:
    """Causal regime features from NSE data + India VIX.

    Everything is a trailing-window statistic: the row at date t can be
    computed at the close of day t with no future information.
    """
    f = pd.DataFrame(index=close.index)
    log_ret = np.log(close["NIFTY"]).diff()
    f["ret_1d"] = log_ret
    f["mom_21"] = log_ret.rolling(21).sum()           # 1-month momentum
    f["vol_21"] = log_ret.rolling(21).std() * np.sqrt(TRADING_DAYS)
    f["log_vix"] = np.log(close["VIX"])
    return f.dropna()


def build_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of the tradeable assets (for portfolio arithmetic)."""
    return close[ASSETS].pct_change().dropna()


def build_dataset(close: pd.DataFrame, sample_start=SAMPLE_START):
    """Features and returns cropped to the investable sample.

    Rolling features warm up on pre-sample NIFTY/VIX history (data dated
    before t is always fair game); the first sample-day return uses the last
    pre-sample close, which is likewise information from the past.
    """
    features = build_features(close).loc[sample_start:]
    returns = build_returns(close).loc[sample_start:]
    common = features.index.intersection(returns.index)
    return features.loc[common], returns.loc[common]


# ------------------------------------------------- HMM + causal filtering


def fit_hmm(X_train: np.ndarray, n_states: int = 3, n_restarts: int = 5):
    """Fit a Gaussian HMM on training data only; keep the best of several
    random restarts (EM is sensitive to initialization).

    covariance_type='diag': with ~500 training observations and 4 features,
    diagonal emissions (32 params) are far less overfit-prone than full
    covariances (50 params), and cross-feature correlation is already partly
    captured by the states themselves.
    """
    best, best_score = None, -np.inf
    for seed in range(n_restarts):
        m = hmm.GaussianHMM(n_components=n_states, covariance_type="diag",
                            n_iter=500, tol=1e-4,
                            random_state=RNG_SEED + seed)
        try:
            m.fit(X_train)
            score = m.score(X_train)
        except Exception:
            continue
        if score > best_score:
            best, best_score = m, score
    if best is None:
        raise RuntimeError("HMM failed to fit on all restarts")
    return best


def state_log_likelihoods(model, X: np.ndarray) -> np.ndarray:
    """log p(obs_t | state=k) for each t, k under the fitted Gaussian emissions."""
    T, K = X.shape[0], model.n_components
    covars = model.covars_  # hmmlearn expands these to full (K, D, D) matrices
    logB = np.empty((T, K))
    for k in range(K):
        logB[:, k] = multivariate_normal.logpdf(
            X, mean=model.means_[k], cov=covars[k], allow_singular=True)
    return logB


def forward_filter(model, X: np.ndarray) -> np.ndarray:
    """Causal filtered state probabilities P(state_t | obs_1..t).

    This is the forward pass of the forward-backward algorithm with per-step
    normalization. Unlike model.predict()/predict_proba() (which smooth using
    the ENTIRE sequence, i.e. future observations), the filtered probability
    at time t depends only on observations up to and including t.
    """
    logB = state_log_likelihoods(model, X)
    logA = np.log(model.transmat_ + 1e-300)
    log_alpha = np.log(model.startprob_ + 1e-300) + logB[0]
    filtered = np.empty_like(logB)
    filtered[0] = np.exp(log_alpha - logsumexp(log_alpha))
    for t in range(1, len(X)):
        log_alpha = logsumexp(log_alpha[:, None] + logA, axis=0) + logB[t]
        log_alpha -= logsumexp(log_alpha)  # normalize to avoid underflow
        filtered[t] = np.exp(log_alpha)
    return filtered


def label_states(model, X_train: np.ndarray, feat_names=FEATURES) -> dict:
    """Map arbitrary HMM state indices to Bull/Bear/Crisis using training data
    only: highest mean volatility -> Crisis; of the rest, higher mean
    momentum -> Bull, lower -> Bear."""
    vol_i = feat_names.index("vol_21")
    mom_i = feat_names.index("mom_21")
    states = model.predict(X_train)
    mean_vol = {k: X_train[states == k, vol_i].mean() if (states == k).any()
                else -np.inf for k in range(model.n_components)}
    crisis = max(mean_vol, key=mean_vol.get)
    rest = [k for k in range(model.n_components) if k != crisis]
    mean_mom = {k: X_train[states == k, mom_i].mean() if (states == k).any()
                else -np.inf for k in rest}
    bull = max(mean_mom, key=mean_mom.get)
    bear = [k for k in rest if k != bull][0]
    return {bull: "Bull", bear: "Bear", crisis: "Crisis"}


# ------------------------------------------------------ walk-forward


def walk_forward_splits(n_obs, min_train=504, test_size=63):
    """Expanding-window walk-forward splits: train on [0, s), test on
    [s, s+test_size), then slide s forward by test_size."""
    splits, start = [], min_train
    while start < n_obs:
        end = min(start + test_size, n_obs)
        splits.append((np.arange(0, start), np.arange(start, end)))
        start = end
    return splits


def walk_forward_regimes(features: pd.DataFrame, min_train=504, test_size=63,
                         n_states=3):
    """Out-of-sample regime probabilities via walk-forward validation.

    Per fold: scale on train only -> fit HMM on train only -> run the causal
    forward filter over train+test and keep the test rows. Returns the
    concatenated OOS regime probabilities, labels, and per-fold diagnostics.
    """
    X_all = features.values
    splits = walk_forward_splits(len(features), min_train, test_size)
    proba_rows, fold_info = [], []
    for i, (tr, te) in enumerate(splits):
        assert tr.max() < te.min(), "training data must strictly precede test data"
        mu, sd = X_all[tr].mean(axis=0), X_all[tr].std(axis=0)
        Xs = (X_all - mu) / sd                      # scaled with TRAIN stats only
        model = fit_hmm(Xs[tr], n_states=n_states)
        label_map = label_states(model, Xs[tr])
        # filter over train+test jointly: causal, and the test window starts
        # from the correct state belief instead of an arbitrary prior
        filt = forward_filter(model, Xs[: te.max() + 1])[te]
        cols = [label_map[k] for k in range(n_states)]
        df = pd.DataFrame(filt, index=features.index[te], columns=cols)
        proba_rows.append(df[REGIMES])
        fold_info.append({
            "fold": i + 1,
            "train_start": features.index[tr[0]], "train_end": features.index[tr[-1]],
            "test_start": features.index[te[0]], "test_end": features.index[te[-1]],
            "model": model, "label_map": label_map, "mu": mu, "sd": sd,
        })
    proba = pd.concat(proba_rows)
    regimes = proba.idxmax(axis=1).rename("regime")
    return proba, regimes, fold_info


# ------------------------------------------------ portfolio optimization


def optimize_weights(mu_ann, cov_ann, objective, gamma=None, w_cap=0.8):
    """Solve one regime's long-only, fully-invested allocation with cvxpy.

    objective='mean_variance': maximize mu'w - gamma * w'Cov w
    objective='min_variance' : minimize w'Cov w
    """
    n = len(mu_ann)
    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(cov_ann))
    if objective == "mean_variance":
        obj = cp.Maximize(mu_ann @ w - gamma * risk)
    elif objective == "min_variance":
        obj = cp.Minimize(risk)
    else:
        raise ValueError(objective)
    prob = cp.Problem(obj, [cp.sum(w) == 1, w >= 0, w <= w_cap])
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError(f"optimization failed: {prob.status}")
    wv = np.clip(w.value, 0, None)
    return wv / wv.sum()


REGIME_OBJECTIVES = {
    # Bull: return-seeking mean-variance (convex surrogate of Sharpe maximization)
    "Bull": dict(objective="mean_variance", gamma=2.0),
    # Bear: defensive mean-variance (heavy risk penalty)
    "Bear": dict(objective="mean_variance", gamma=10.0),
    # Crisis: pure minimum variance, expected returns ignored
    "Crisis": dict(objective="min_variance"),
}


def shrink_cov(cov: np.ndarray, delta: float = 0.2) -> np.ndarray:
    """Shrink toward the diagonal to stabilize covariances estimated from
    few regime days."""
    return (1 - delta) * cov + delta * np.diag(np.diag(cov))


def regime_target_weights(train_returns: pd.DataFrame,
                          train_regimes: pd.Series,
                          min_days: int = 40) -> pd.DataFrame:
    """Regime-conditional target weights from TRAINING data only.

    Asset moments are estimated on the training days assigned to each regime
    (falling back to all training days when a regime has too few) and fed to
    the regime's cvxpy objective.
    """
    out = {}
    for regime in REGIMES:
        sub = train_returns.loc[train_regimes[train_regimes == regime].index]
        if len(sub) < min_days:
            sub = train_returns
        mu = sub.mean().values * TRADING_DAYS
        cov = shrink_cov(sub.cov().values * TRADING_DAYS)
        out[regime] = optimize_weights(mu, cov, **REGIME_OBJECTIVES[regime])
    return pd.DataFrame(out, index=train_returns.columns).T


def walk_forward_weights(returns: pd.DataFrame, features: pd.DataFrame,
                         fold_info: list) -> dict:
    """Per fold, recompute regime-conditional target weights using only that
    fold's training window (in-sample HMM labels on train are fine: they are
    part of model estimation, not of the out-of-sample signal)."""
    weights_by_fold = {}
    for info in fold_info:
        tr_idx = features.index[features.index <= info["train_end"]]
        Xs = (features.loc[tr_idx].values - info["mu"]) / info["sd"]
        states = info["model"].predict(Xs)
        train_regimes = pd.Series(states, index=tr_idx).map(info["label_map"])
        train_rets = returns.loc[returns.index.intersection(tr_idx)]
        train_regimes = train_regimes.loc[train_rets.index]
        weights_by_fold[info["fold"]] = regime_target_weights(
            train_rets, train_regimes)
    return weights_by_fold


# ------------------------------------------------------------ backtest


def confirm_regimes(regimes: pd.Series, confirm_days: int = 2) -> pd.Series:
    """Only act on a regime change after it persists `confirm_days` consecutive
    days (uses only past labels; cuts whipsaw-driven turnover)."""
    confirmed, current, run, run_val = [], regimes.iloc[0], 0, regimes.iloc[0]
    for r in regimes:
        if r == run_val:
            run += 1
        else:
            run_val, run = r, 1
        if run >= confirm_days:
            current = run_val
        confirmed.append(current)
    return pd.Series(confirmed, index=regimes.index, name="regime_confirmed")


def run_backtest(returns: pd.DataFrame, regimes: pd.Series,
                 weights_by_fold: dict, fold_info: list,
                 cost_bps: float = 10.0, confirm_days: int = 2,
                 rebalance_every: int = 21):
    """Daily backtest over the out-of-sample period.

    The regime confirmed at the close of day t-1 selects the target weights;
    trades execute at the close of day t (one-day implementation lag -> no
    lookahead). Rebalances happen when the acted-on regime changes, at fold
    boundaries (new optimizer), or on a `rebalance_every`-day drift reset, and
    each pays cost_bps * |w_target - w_drifted|_1.
    """
    regimes_c = confirm_regimes(regimes, confirm_days)
    signal = regimes_c.shift(1).dropna()           # trade with one-day lag
    days = returns.index.intersection(signal.index)
    signal = signal.loc[days]

    fold_of_day = pd.Series(np.nan, index=days)
    for info in fold_info:
        mask = (days >= info["test_start"]) & (days <= info["test_end"])
        fold_of_day[mask] = info["fold"]
    fold_of_day = fold_of_day.ffill().bfill().astype(int)

    n = len(ASSETS)
    w_drift = None
    rows = []
    last_key, days_since_reb = None, 0
    for day in days:
        r = returns.loc[day].values
        regime = signal.loc[day]
        fold = fold_of_day.loc[day]
        target = weights_by_fold[fold].loc[regime].values
        key = (regime, fold)

        if w_drift is None:
            w_drift, turnover = target.copy(), 1.0   # initial buy-in
        elif key != last_key or days_since_reb >= rebalance_every:
            turnover = np.abs(target - w_drift).sum()
            w_drift = target.copy()
        else:
            turnover = 0.0
        if turnover > 0:
            days_since_reb = 0
        last_key = key

        gross = float(w_drift @ r)
        cost = cost_bps / 1e4 * turnover
        rows.append((day, regime, gross, gross - cost, turnover, *w_drift))
        # weights drift with realized returns until the next rebalance
        w_drift = w_drift * (1 + r) / (1 + gross)
        days_since_reb += 1

    bt = pd.DataFrame(rows, columns=["date", "regime", "ret_gross", "ret_net",
                                     "turnover", *[f"w_{a}" for a in ASSETS]]
                      ).set_index("date")
    return bt


def benchmark_returns(returns: pd.DataFrame, weights: np.ndarray,
                      cost_bps: float = 10.0, rebalance_every: int = 21):
    """Static-weight benchmark with periodic rebalancing and the same cost model."""
    w_drift = None
    rows = []
    for i, (day, r) in enumerate(returns.iterrows()):
        r = r.values
        if w_drift is None:
            w_drift, turnover = weights.copy(), 1.0
        elif i % rebalance_every == 0:
            turnover = np.abs(weights - w_drift).sum()
            w_drift = weights.copy()
        else:
            turnover = 0.0
        gross = float(w_drift @ r)
        rows.append((day, gross, gross - cost_bps / 1e4 * turnover, turnover))
        w_drift = w_drift * (1 + r) / (1 + gross)
    return pd.DataFrame(rows, columns=["date", "ret_gross", "ret_net",
                                       "turnover"]).set_index("date")


# ------------------------------------------------------------- metrics


def perf_metrics(daily_returns: pd.Series, turnover: pd.Series = None,
                 rf_annual: float = 0.0) -> dict:
    r = daily_returns.dropna()
    wealth = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    excess = r - rf_daily
    sharpe = excess.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan
    downside = r[r < rf_daily].sub(rf_daily)
    dd_dev = np.sqrt((downside ** 2).sum() / len(r)) * np.sqrt(TRADING_DAYS)
    sortino = (excess.mean() * TRADING_DAYS) / dd_dev if dd_dev > 0 else np.nan
    peak = wealth.cummax()
    max_dd = (wealth / peak - 1).min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    ann_turn = turnover.sum() / years if turnover is not None else np.nan
    return {"CAGR": cagr, "Ann.Vol": vol, "Sharpe": sharpe, "Sortino": sortino,
            "MaxDD": max_dd, "Calmar": calmar, "Ann.Turnover": ann_turn,
            "FinalWealth": wealth.iloc[-1]}


def summary_table(named_results: dict, rf_annual: float = 0.0) -> pd.DataFrame:
    rows = {name: perf_metrics(df["ret"], df.get("turnover"), rf_annual)
            for name, df in named_results.items()}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------- main


def main():
    np.random.seed(RNG_SEED)
    close = load_data()
    features, returns = build_dataset(close)
    print(f"[data] {len(features)} sample days {features.index[0].date()} -> "
          f"{features.index[-1].date()}")

    proba, regimes, fold_info = walk_forward_regimes(features)
    print(f"[wf] {len(fold_info)} folds, OOS {regimes.index[0].date()} -> "
          f"{regimes.index[-1].date()}")
    print("[wf] OOS regime day counts:\n", regimes.value_counts())

    weights_by_fold = walk_forward_weights(returns, features, fold_info)
    print("[opt] final fold target weights:\n",
          weights_by_fold[fold_info[-1]["fold"]].round(3))

    bt = run_backtest(returns, regimes, weights_by_fold, fold_info, cost_bps=10)
    oos_returns = returns.loc[bt.index]
    b6040 = benchmark_returns(oos_returns, np.array([0.6, 0.0, 0.4]))
    bew = benchmark_returns(oos_returns, np.ones(3) / 3)

    results = {
        "RegimeShift (net, 10bps)": pd.DataFrame({"ret": bt["ret_net"], "turnover": bt["turnover"]}),
        "RegimeShift (gross)": pd.DataFrame({"ret": bt["ret_gross"], "turnover": bt["turnover"]}),
        "60/40 (net)": pd.DataFrame({"ret": b6040["ret_net"], "turnover": b6040["turnover"]}),
        "EqualWeight (net)": pd.DataFrame({"ret": bew["ret_net"], "turnover": bew["turnover"]}),
        "Nifty buy&hold": pd.DataFrame({"ret": oos_returns["NIFTY"]}),
    }
    table = summary_table(results)
    pd.set_option("display.float_format", lambda x: f"{x:0.3f}")
    print("\n=== OOS performance summary ===")
    print(table)
    return close, features, returns, proba, regimes, fold_info, weights_by_fold, bt, table


if __name__ == "__main__":
    main()
