"""
stress_metrics.py — Stressed Risk Metrics
==========================================
Computes risk metrics under stress:

  - Stressed VaR (SvaR) : VaR calibrated to worst 252-day historical window
  - Stressed Expected Shortfall (ES): ES at 97.5% × √10 (FRTB IMA capital)
  - Loss distribution under scenario set (empirical)
  - Concentration risk (Herfindahl-Hirschman Index on P&L)
  - Portfolio stress testing KPIs: max drawdown, expected loss, tail scenarios

FRTB Capital (IMA-simplified)
------------------------------
    Capital = max(SES_t, m_c × ES_avg)  × multiplier
    ES = ES(97.5%, 10-day) from stressed period
    Stressed period = worst 252-day window maximising ES (see regulatory_scenarios.py)

References
----------
- Basel IV / FRTB (BCBS d457)
- EBA Guidelines on stress testing (EBA/GL/2018/04)
- BCBS IRRBB standards (BCBS d368)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
# scipy not available — use pure numpy approximations
# norm.ppf approximation via rational function (Abramowitz & Stegun)
def _norm_ppf(p: float) -> float:
    """Percent-point function of standard normal (Abramowitz & Stegun 26.2.17)."""
    import math
    if p <= 0 or p >= 1:
        raise ValueError(f"p must be in (0,1), got {p}")
    if p < 0.5:
        return -_norm_ppf(1 - p)
    t = math.sqrt(-2.0 * math.log(1 - p))
    c = (2.515517, 0.802853, 0.010328)
    d = (1.432788, 0.189269, 0.001308)
    num = c[0] + c[1] * t + c[2] * t**2
    den = 1 + d[0] * t + d[1] * t**2 + d[2] * t**3
    return t - num / den

class _NormDist:
    @staticmethod
    def ppf(p): return _norm_ppf(p)

class _StudentT:
    @staticmethod
    def ppf(p, df):
        # Wilson-Hilferty approximation for t-quantile
        import math
        z = _norm_ppf(p)
        g1 = z + (z**3 + z) / (4 * df)
        g2 = g1 + (5*z**5 + 16*z**3 + 3*z) / (96 * df**2)
        return g2

norm     = _NormDist()
student_t = _StudentT()
from dataclasses import dataclass
from typing import Callable


# ─────────────────────────────────────────────────────────────────────────────
# Value at Risk
# ─────────────────────────────────────────────────────────────────────────────

def parametric_var(
    losses: np.ndarray,
    confidence: float = 0.99,
    horizon_days: int = 1,
    distribution: str = "normal",   # "normal" or "t"
    df_t: float = 4.0,              # degrees of freedom for Student-t
) -> float:
    """
    Parametric VaR based on loss distribution (positive = loss).

    Parameters
    ----------
    losses       : np.ndarray — daily P&L losses (positive = loss)
    confidence   : float      — confidence level (e.g. 0.99)
    horizon_days : int        — holding period for scaling
    distribution : str        — "normal" or "t"
    df_t         : float      — degrees of freedom (t only)

    Returns
    -------
    float — VaR in USD (positive = potential loss)
    """
    mu    = np.mean(losses)
    sigma = np.std(losses, ddof=1)
    scale = np.sqrt(horizon_days)

    if distribution == "normal":
        z = norm.ppf(confidence)
    elif distribution == "t":
        z = student_t.ppf(confidence, df=df_t)
    else:
        raise ValueError(f"Unknown distribution: {distribution!r}")

    return float((mu + z * sigma) * scale)


def historical_var(
    losses: np.ndarray,
    confidence: float = 0.99,
    horizon_days: int = 1,
) -> float:
    """
    Historical simulation VaR (empirical quantile).

    Parameters
    ----------
    losses       : np.ndarray — daily P&L losses (positive = loss)
    confidence   : float      — confidence level
    horizon_days : int        — holding period (√T scaling)

    Returns
    -------
    float — VaR in USD
    """
    scale = np.sqrt(horizon_days)
    return float(np.quantile(losses, confidence) * scale)


def expected_shortfall(
    losses: np.ndarray,
    confidence: float = 0.975,
    horizon_days: int = 10,
) -> float:
    """
    Historical Expected Shortfall (CVaR) at given confidence level.

    ES = E[L | L > VaR(alpha)] × √(horizon/1)

    FRTB standard: ES(97.5%, 10-day) = ES(97.5%, 1-day) × √10

    Parameters
    ----------
    losses       : np.ndarray — daily losses (positive = loss)
    confidence   : float      — confidence level (0.975 for FRTB)
    horizon_days : int        — holding period

    Returns
    -------
    float — ES in USD
    """
    var_threshold = np.quantile(losses, confidence)
    tail_losses   = losses[losses >= var_threshold]
    es_1d = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_threshold
    return es_1d * np.sqrt(horizon_days)


# ─────────────────────────────────────────────────────────────────────────────
# Stressed VaR / ES (FRTB)
# ─────────────────────────────────────────────────────────────────────────────

def identify_stressed_period(
    daily_losses: np.ndarray,
    window: int = 252,
    confidence: float = 0.975,
) -> tuple[int, int, float]:
    """
    Find the worst 252-day window maximising Expected Shortfall.

    Used in FRTB Internal Models Approach (IMA) to calibrate SES.

    Parameters
    ----------
    daily_losses : np.ndarray — daily P&L losses (positive = loss)
    window       : int        — rolling window in days (252 = 1 year)
    confidence   : float      — confidence level for ES

    Returns
    -------
    (start_idx, end_idx, stressed_es) — indices of worst window and its ES
    """
    n = len(daily_losses)
    if n < window:
        raise ValueError(f"Need at least {window} observations, got {n}")

    best_es   = -np.inf
    best_start = 0

    for start in range(n - window + 1):
        window_losses = daily_losses[start : start + window]
        es = expected_shortfall(window_losses, confidence=confidence, horizon_days=1)
        if es > best_es:
            best_es    = es
            best_start = start

    end_idx = best_start + window - 1
    return best_start, end_idx, float(best_es)


def stressed_es(
    daily_losses: np.ndarray,
    window: int = 252,
    confidence: float = 0.975,
    horizon_days: int = 10,
) -> float:
    """
    Compute Stressed ES: worst-period ES × √horizon.

    FRTB simplified formula:
        SES = ES(97.5%, 1-day, stressed period) × √10

    Parameters
    ----------
    daily_losses : np.ndarray — daily losses (positive = loss)
    window       : int        — rolling window (252 trading days)
    confidence   : float      — confidence (0.975 for FRTB)
    horizon_days : int        — scaling factor

    Returns
    -------
    float — stressed ES in USD
    """
    _, _, best_es_1d = identify_stressed_period(daily_losses, window, confidence)
    return best_es_1d * np.sqrt(horizon_days)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario-Based Loss Distribution
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScenarioLossDistribution:
    """
    Empirical loss distribution from a set of stress scenarios.

    Wraps a set of (scenario_name, loss_usd) pairs and provides
    quantile metrics, expected loss, and tail statistics.
    """
    scenario_losses: dict[str, float]   # {scenario_name: loss_usd}

    def losses_array(self) -> np.ndarray:
        return np.array(list(self.scenario_losses.values()))

    def expected_loss(self) -> float:
        """Simple average of scenario losses."""
        return float(np.mean(self.losses_array()))

    def worst_loss(self) -> tuple[str, float]:
        """Name and value of worst scenario."""
        name = min(self.scenario_losses, key=self.scenario_losses.get)
        return name, self.scenario_losses[name]

    def best_loss(self) -> tuple[str, float]:
        """Name and value of best scenario."""
        name = max(self.scenario_losses, key=self.scenario_losses.get)
        return name, self.scenario_losses[name]

    def quantile(self, q: float) -> float:
        """Empirical quantile of losses (negative = gain)."""
        return float(np.quantile(self.losses_array(), q))

    def summary(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {"scenario": list(self.scenario_losses.keys()),
             "pnl_usd":  list(self.scenario_losses.values())}
        ).sort_values("pnl_usd")
        df["cumulative_pct"] = (np.arange(1, len(df) + 1) / len(df) * 100)
        return df

    def tail_scenarios(self, quantile: float = 0.25) -> pd.DataFrame:
        """Return worst scenarios below the given quantile."""
        threshold = self.quantile(quantile)
        rows = {k: v for k, v in self.scenario_losses.items() if v <= threshold}
        return pd.DataFrame({"scenario": list(rows.keys()), "pnl_usd": list(rows.values())}
                            ).sort_values("pnl_usd")

    def metrics(self) -> dict[str, float]:
        losses = self.losses_array()
        worst_name, worst_val = self.worst_loss()
        return {
            "n_scenarios":      len(losses),
            "expected_loss":    float(np.mean(losses)),
            "median_loss":      float(np.median(losses)),
            "worst_loss":       worst_val,
            "worst_scenario":   worst_name,
            "best_gain":        float(np.max(losses)),
            "std":              float(np.std(losses, ddof=1)),
            "pct_negative":     float(np.mean(losses < 0) * 100),
            "q10_loss":         self.quantile(0.10),
            "q25_loss":         self.quantile(0.25),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Concentration Risk
# ─────────────────────────────────────────────────────────────────────────────

def herfindahl_index(weights: np.ndarray) -> float:
    """
    Herfindahl-Hirschman Index (HHI) of concentration.

        HHI = Σ w_i²   (where w_i = |pnl_i| / Σ|pnl_j|)

    Returns 0 (fully diversified) to 1 (single position dominates).
    """
    abs_w = np.abs(weights)
    total = abs_w.sum()
    if total == 0:
        return 0.0
    norm_w = abs_w / total
    return float(np.sum(norm_w ** 2))


def portfolio_concentration_report(
    position_pnls: dict[str, float]
) -> dict[str, float]:
    """
    Portfolio concentration metrics based on P&L under stress.

    Parameters
    ----------
    position_pnls : dict mapping position_name → P&L under stress

    Returns
    -------
    dict with HHI, effective_n (1/HHI), top1_pct, top3_pct, top5_pct
    """
    names  = list(position_pnls.keys())
    losses = np.array(list(position_pnls.values()))
    abs_l  = np.abs(losses)
    total  = abs_l.sum()

    if total == 0:
        return {"hhi": 0.0, "effective_n": len(names), "top1_pct": 0.0,
                "top3_pct": 0.0, "top5_pct": 0.0}

    norm    = abs_l / total
    hhi     = float(np.sum(norm ** 2))
    sorted_w = np.sort(norm)[::-1]

    return {
        "hhi":         hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else float(len(names)),
        "top1_pct":    float(sorted_w[:1].sum() * 100),
        "top3_pct":    float(sorted_w[:3].sum() * 100),
        "top5_pct":    float(sorted_w[:5].sum() * 100),
    }


# ─────────────────────────────────────────────────────────────────────────────
# FRTB Capital Estimate (simplified)
# ─────────────────────────────────────────────────────────────────────────────

def frtb_capital_estimate(
    daily_losses: np.ndarray,
    current_es_1d: float | None = None,
    multiplier: float = 1.5,
    liquidity_horizon_days: int = 10,
) -> dict[str, float]:
    """
    Simplified FRTB IMA capital estimate.

    FRTB capital = max(ES_t, m_c × ES_avg_60d) × √LH
    where:
        ES_t       = today's 97.5% 1-day ES
        ES_avg_60d = 60-day average of ES
        m_c        = supervisory multiplier (1.5 – 2.0 depending on backtesting)
        LH         = liquidity horizon (10 days for most)

    Parameters
    ----------
    daily_losses            : daily loss series (1-day horizon)
    current_es_1d           : today's 1-day ES (if already computed)
    multiplier              : supervisory multiplier m_c
    liquidity_horizon_days  : scaling horizon

    Returns
    -------
    dict with es_1d, stressed_es, frtb_capital
    """
    if len(daily_losses) < 10:
        raise ValueError("Need at least 10 observations for FRTB estimate.")

    es_1d    = current_es_1d if current_es_1d else expected_shortfall(
        daily_losses, confidence=0.975, horizon_days=1
    )
    # 60-day rolling ES average
    window_size = min(60, len(daily_losses))
    rolling_es = []
    for i in range(max(1, len(daily_losses) - window_size), len(daily_losses)):
        window = daily_losses[max(0, i - 10) : i + 1]
        rolling_es.append(expected_shortfall(window, 0.975, 1))
    avg_es = float(np.mean(rolling_es)) if rolling_es else es_1d

    # Stressed ES (worst 252-day window)
    ses = stressed_es(daily_losses, window=min(252, len(daily_losses)),
                      horizon_days=liquidity_horizon_days)

    capital = max(es_1d, multiplier * avg_es) * np.sqrt(liquidity_horizon_days)

    return {
        "es_1d":           es_1d,
        "es_avg_60d":      avg_es,
        "stressed_es":     ses,
        "frtb_capital":    capital,
        "multiplier":      multiplier,
        "liquidity_horizon": liquidity_horizon_days,
    }
