"""
reverse_stress.py — Reverse Stress Testing
============================================
Implements reverse stress testing: find the minimum-severity scenario
that breaches a given loss threshold.

Regulatory context
------------------
EBA Guidelines on stress testing (EBA/GL/2018/04) and ICAAP:
  "Institutions shall carry out reverse stress tests in order to identify
   scenarios that would render their business model unviable."

Two approaches implemented:
  1. Single-factor inversion : For each risk factor, find the shock magnitude
     that alone causes the threshold loss.
  2. Multi-factor optimisation : Find the minimum-norm shock vector that
     breaches the threshold (quadratic programming / gradient approach).
  3. Scenario search : Find the closest historical / regulatory scenario
     to a target loss level.

Loss threshold options:
  - Capital threshold  : L > CET1 capital (institution becomes non-viable)
  - VaR threshold      : L > n × VaR (regulatory concern)
  - Earnings threshold : L > annual net income
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable

from ..portfolio.position import Portfolio
from ..portfolio.stress_engine import StressEngine, historical_to_shocks
from ..scenarios.historical_scenarios import HISTORICAL_SCENARIOS


# ─────────────────────────────────────────────────────────────────────────────
# Single-Factor Inversion
# ─────────────────────────────────────────────────────────────────────────────

def find_single_factor_threshold(
    portfolio: Portfolio,
    factor_name:    str,
    loss_threshold: float,
    direction:      str   = "negative",   # "negative" or "positive"
    max_shock:      float = 2000.0,
    tol:            float = 1.0,
    n_iter:         int   = 100,
) -> dict[str, float]:
    """
    Bisection search for the shock level of a single risk factor
    that causes portfolio P&L ≤ -loss_threshold.

    Parameters
    ----------
    portfolio       : Portfolio — portfolio to stress
    factor_name     : str       — shock key (e.g. "parallel_bps")
    loss_threshold  : float     — loss level to breach (positive, in USD)
    direction       : str       — "negative" (shock in negative direction) or "positive"
    max_shock       : float     — maximum shock magnitude to search
    tol             : float     — bisection tolerance (USD)
    n_iter          : int       — max iterations

    Returns
    -------
    dict with:
        factor, threshold_shock, portfolio_loss, iterations, converged
    """
    sign = -1.0 if direction == "negative" else +1.0

    def pnl_at_shock(shock_mag: float) -> float:
        shocks = {factor_name: sign * shock_mag}
        return portfolio.pnl_shock(shocks)

    # Check if max shock is sufficient
    pnl_max = pnl_at_shock(max_shock)
    if pnl_max > -loss_threshold:
        return {
            "factor":           factor_name,
            "threshold_shock":  None,
            "portfolio_loss":   pnl_max,
            "iterations":       0,
            "converged":        False,
            "message":          f"Max shock ({max_shock}) insufficient to breach threshold.",
        }

    # Bisection
    lo, hi = 0.0, max_shock
    for i in range(n_iter):
        mid = (lo + hi) / 2.0
        pnl = pnl_at_shock(mid)
        if pnl <= -loss_threshold:
            hi = mid
        else:
            lo = mid
        if (hi - lo) < tol:
            break

    final_shock = (lo + hi) / 2.0
    final_pnl   = pnl_at_shock(final_shock)

    return {
        "factor":          factor_name,
        "threshold_shock": sign * final_shock,
        "portfolio_loss":  final_pnl,
        "iterations":      i + 1,
        "converged":       (hi - lo) < tol,
    }


def single_factor_threshold_table(
    portfolio:      Portfolio,
    loss_threshold: float,
    factors:        list[tuple[str, str, float]] | None = None,
) -> pd.DataFrame:
    """
    Run single-factor reverse stress for a set of risk factors.

    Parameters
    ----------
    portfolio       : Portfolio
    loss_threshold  : float — loss threshold (USD)
    factors         : list of (factor_name, direction, max_shock)
                      Default: common risk factors

    Returns
    -------
    pd.DataFrame with factor, threshold_shock, converged
    """
    if factors is None:
        factors = [
            ("parallel_bps",      "positive",  500.0),    # rate rise
            ("parallel_bps",      "negative",  300.0),    # rate fall
            ("equity_shock_pct",  "negative",  100.0),    # equity crash
            ("oil_wti_pct",       "negative",  100.0),    # oil crash
            ("eur_usd_pct",       "negative",  50.0),     # EUR fall
            ("ig_spread_bps",     "positive",  500.0),    # IG spread
            ("hy_spread_bps",     "positive",  2000.0),   # HY spread
        ]

    rows = []
    for factor_name, direction, max_shock in factors:
        result = find_single_factor_threshold(
            portfolio, factor_name, loss_threshold, direction, max_shock
        )
        rows.append(result)

    df = pd.DataFrame(rows)
    df = df[df["converged"] == True].copy() if not df.empty else df
    return df.sort_values("threshold_shock", key=abs)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Factor Minimum-Norm Reverse Stress
# ─────────────────────────────────────────────────────────────────────────────

def multifactor_reverse_stress(
    portfolio:      Portfolio,
    loss_threshold: float,
    factor_names:   list[str],
    initial_guess:  list[float] | None = None,
    step_size:      float = 0.01,
    n_iter:         int   = 1000,
    learning_rate:  float = 0.5,
) -> dict[str, float | np.ndarray | bool]:
    """
    Find the minimum-norm shock vector that breaches the loss threshold.

    Solves:
        min  ‖x‖²
        s.t. P&L(x) ≤ -loss_threshold

    Uses projected gradient descent:
        1. Take a gradient step toward the feasible region
        2. Project back to the constraint surface

    This is a simplified solver; for production use scipy.optimize.minimize.

    Parameters
    ----------
    portfolio       : Portfolio
    loss_threshold  : float       — loss to breach (positive, USD)
    factor_names    : list[str]   — risk factors to include
    initial_guess   : list[float] — starting point (optional)
    step_size       : float       — numerical gradient step size
    n_iter          : int         — max iterations
    learning_rate   : float       — gradient descent step

    Returns
    -------
    dict with:
        solution_shocks (dict), shock_norm, portfolio_loss, converged
    """
    n = len(factor_names)
    x = np.array(initial_guess, dtype=float) if initial_guess else np.zeros(n)

    def pnl(x: np.ndarray) -> float:
        shocks = dict(zip(factor_names, x))
        return portfolio.pnl_shock(shocks)

    def gradient(x: np.ndarray) -> np.ndarray:
        """Numerical gradient of P&L w.r.t. shocks."""
        grad = np.zeros(n)
        for i in range(n):
            dx     = np.zeros(n)
            dx[i]  = step_size
            grad[i] = (pnl(x + dx) - pnl(x - dx)) / (2 * step_size)
        return grad

    converged = False
    for _ in range(n_iter):
        current_pnl = pnl(x)

        if current_pnl <= -loss_threshold:
            converged = True
            break

        # Gradient of P&L; we want to decrease P&L, so move in -grad direction
        grad = gradient(x)
        grad_norm = np.linalg.norm(grad)
        if grad_norm < 1e-10:
            break

        # Project: move along constraint surface to minimise ‖x‖ while
        # ensuring P&L decreases. Simplified: steepest descent on P&L.
        x = x - learning_rate * grad / grad_norm

    final_pnl = pnl(x)
    return {
        "solution_shocks": dict(zip(factor_names, x)),
        "shock_norm":      float(np.linalg.norm(x)),
        "portfolio_loss":  final_pnl,
        "converged":       converged,
        "breach_threshold": loss_threshold,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Historical Scenario Closest to Target Loss
# ─────────────────────────────────────────────────────────────────────────────

def find_closest_historical_scenario(
    portfolio:      Portfolio,
    target_loss:    float,
    scaling_factor: float = 1.0,
) -> pd.DataFrame:
    """
    Find historical scenarios closest to a target P&L loss.

    Optionally scales each scenario by a factor to find the exact
    scenario severity that produces the target loss.

    Parameters
    ----------
    portfolio     : Portfolio
    target_loss   : float — target loss (negative = loss, e.g. -5e6 = -$5M)
    scaling_factor: float — scale all shocks uniformly (1.0 = no scaling)

    Returns
    -------
    pd.DataFrame with scenario, actual_pnl, distance_to_target, scale_needed
    """
    rows = []
    for name, sc in HISTORICAL_SCENARIOS.items():
        base_shocks = historical_to_shocks(sc)
        # Scaled shocks
        scaled_shocks = {k: v * scaling_factor for k, v in base_shocks.items()}
        pnl = portfolio.pnl_shock(scaled_shocks)

        # Linear extrapolation: what scale gives target_loss?
        # pnl(α) ≈ α × pnl(1) (first-order linearity)
        scale_needed = (target_loss / pnl) if abs(pnl) > 1.0 else None

        rows.append({
            "scenario":         name,
            "pnl_usd":          pnl,
            "target_loss":      target_loss,
            "distance":         abs(pnl - target_loss),
            "scale_needed":     scale_needed,
            "is_binding":       scale_needed is not None and 0.0 < scale_needed <= 2.0,
        })

    return pd.DataFrame(rows).sort_values("distance")


# ─────────────────────────────────────────────────────────────────────────────
# Reverse Stress Test Report
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ReverseStressReport:
    """
    Full reverse stress test report for regulatory / ICAAP purposes.

    Parameters
    ----------
    portfolio            : Portfolio — portfolio under test
    capital_threshold    : float     — CET1 capital (USD)
    earnings_threshold   : float     — annual net income (USD)
    var_99_usd           : float     — current 99% VaR (USD)
    """
    portfolio:         Portfolio
    capital_threshold: float
    earnings_threshold: float
    var_99_usd:        float = 0.0

    # ─── Single-factor inversion ──────────────────────────────────────
    def single_factor_table(
        self, threshold: float | None = None
    ) -> pd.DataFrame:
        """
        Single-factor thresholds to breach capital (or custom) threshold.
        """
        thr = threshold or self.capital_threshold
        return single_factor_threshold_table(self.portfolio, thr)

    # ─── Historical proximity ────────────────────────────────────────
    def historical_proximity(
        self, threshold: float | None = None
    ) -> pd.DataFrame:
        """
        Historical scenarios ranked by proximity to capital threshold.
        """
        thr = -(threshold or self.capital_threshold)   # negative = loss
        return find_closest_historical_scenario(self.portfolio, thr)

    # ─── Threshold summary ───────────────────────────────────────────
    def threshold_summary(self) -> dict[str, float]:
        """Summary of loss thresholds for the report."""
        return {
            "capital_threshold_usd":    self.capital_threshold,
            "earnings_threshold_usd":   self.earnings_threshold,
            "var_99_usd":               self.var_99_usd,
            "portfolio_mv_usd":         self.portfolio.total_mv(),
            "capital_pct_mv":           self.capital_threshold / self.portfolio.total_mv() * 100,
        }

    # ─── Full report ────────────────────────────────────────────────
    def full_report(self) -> dict[str, object]:
        """
        Complete reverse stress test report.

        Returns
        -------
        dict with:
            thresholds (dict),
            single_factor_capital (DataFrame),
            single_factor_earnings (DataFrame),
            historical_proximity (DataFrame)
        """
        return {
            "thresholds":              self.threshold_summary(),
            "single_factor_capital":   self.single_factor_table(self.capital_threshold),
            "single_factor_earnings":  self.single_factor_table(self.earnings_threshold),
            "historical_proximity":    self.historical_proximity(),
        }
