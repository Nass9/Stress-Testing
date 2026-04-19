"""
regulatory_scenarios.py — Regulatory Stress Scenarios
======================================================
Implements standardised regulatory stress scenarios:

1. BCBS IRRBB (2016) — 6 supervisory interest rate shock scenarios
   for Interest Rate Risk in the Banking Book (IRRBB).
   Used to compute EVE (Economic Value of Equity) and NII sensitivities.

2. EBA Adverse Scenario — EU-wide stress test adverse macro scenario
   (calibrated on the 2023 EBA exercise).

3. FRTB Stressed Period — Identification of the worst 12-month window
   for internal model capital under FRTB (BCBS 2019).

4. Basel Commodity Shocks — Supervisory commodity stress shocks.

References
----------
- BCBS (2016), Interest Rate Risk in the Banking Book (IRRBB)
- EBA (2023), EU-wide stress test adverse macro scenario
- BCBS (2019), Minimum capital requirements for market risk (FRTB)
- CRR3 / CRD VI (2024), EU implementation of Basel IV
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal

from .historical_scenarios import RiskFactorShock


# ─────────────────────────────────────────────────────────────────────────────
# 1. BCBS IRRBB — 6 Supervisory Shocks
# ─────────────────────────────────────────────────────────────────────────────

# BCBS (2016) Table 2 — shock sizes in bps by currency and scenario
# Format: {currency: {scenario: short_shock_bps, long_shock_bps}}
IRRBB_SHOCKS_BPS = {
    "USD": {
        "parallel_up":    (200, 200),
        "parallel_down":  (-200, -200),
        "steepener":      (-70, 100),   # short down, long up
        "flattener":      (100, -70),   # short up, long down
        "short_up":       (250, 0),
        "short_down":     (-250, 0),
    },
    "EUR": {
        "parallel_up":    (200, 200),
        "parallel_down":  (-200, -200),
        "steepener":      (-50, 100),
        "flattener":      (100, -50),
        "short_up":       (250, 0),
        "short_down":     (-250, 0),
    },
    "GBP": {
        "parallel_up":    (250, 250),
        "parallel_down":  (-250, -250),
        "steepener":      (-75, 125),
        "flattener":      (125, -75),
        "short_up":       (300, 0),
        "short_down":     (-300, 0),
    },
    "JPY": {
        "parallel_up":    (100, 100),
        "parallel_down":  (-100, -100),
        "steepener":      (-25, 75),
        "flattener":      (75, -25),
        "short_up":       (100, 0),
        "short_down":     (-100, 0),
    },
}

IRRBB_SCENARIO_NAMES = [
    "parallel_up", "parallel_down",
    "steepener", "flattener",
    "short_up", "short_down",
]


@dataclass
class IRRBBShock:
    """
    BCBS IRRBB supervisory interest rate shock scenario.

    The shock is applied as a non-parallel shift to the yield curve,
    modelled via a shock vector interpolated across tenors.

    The post-shock rate is floored at -100bps (negative rate floor)
    as per BCBS (2016) paragraph 117.
    """
    scenario: Literal["parallel_up","parallel_down","steepener","flattener","short_up","short_down"]
    currency: str = "USD"
    negative_rate_floor_bps: float = -100.0  # BCBS para 117

    def shock_vector_bps(self, tenors: np.ndarray) -> np.ndarray:
        """
        Compute the shock in bps for each tenor.

        Short end (<= 2Y): short_shock
        Long end  (>= 5Y): long_shock
        Interpolated between 2Y and 5Y.

        Parameters
        ----------
        tenors : np.ndarray — tenors in years

        Returns
        -------
        np.ndarray — shock in bps
        """
        currency = self.currency if self.currency in IRRBB_SHOCKS_BPS else "USD"
        short_bps, long_bps = IRRBB_SHOCKS_BPS[currency][self.scenario]

        t = np.asarray(tenors, dtype=float)
        # Interpolate between 2Y and 5Y
        w_long = np.clip((t - 2.0) / 3.0, 0.0, 1.0)
        return short_bps * (1 - w_long) + long_bps * w_long

    def apply_to_curve(self, base_rates_bps: np.ndarray, tenors: np.ndarray) -> np.ndarray:
        """
        Apply the shock to a base rate curve, with negative rate floor.

        Parameters
        ----------
        base_rates_bps : np.ndarray — base rates in bps
        tenors         : np.ndarray — corresponding tenors in years

        Returns
        -------
        np.ndarray — shocked rates in bps (floored at negative_rate_floor_bps)
        """
        shocked = base_rates_bps + self.shock_vector_bps(tenors)
        return np.maximum(shocked, self.negative_rate_floor_bps)

    def eve_sensitivity(
        self,
        cashflows: np.ndarray,
        tenors: np.ndarray,
        base_rates: np.ndarray,
    ) -> float:
        """
        Compute EVE (Economic Value of Equity) sensitivity under this shock.

        ΔEVE = PV_stressed - PV_base
             = Σ CF_i × [P_stressed(t_i) - P_base(t_i)]

        where P(t) = exp(-r(t)/100 × t) is the discount factor.

        Parameters
        ----------
        cashflows   : np.ndarray — cash flows at each tenor
        tenors      : np.ndarray — tenor in years
        base_rates  : np.ndarray — base rates in bps

        Returns
        -------
        float — ΔEVE in same currency as cashflows
        """
        t = np.asarray(tenors, dtype=float)
        cf = np.asarray(cashflows, dtype=float)
        r_base = np.asarray(base_rates, dtype=float)
        r_shocked = self.apply_to_curve(r_base, t)

        pv_base    = np.sum(cf * np.exp(-r_base    / 10000 * t))
        pv_shocked = np.sum(cf * np.exp(-r_shocked / 10000 * t))
        return float(pv_shocked - pv_base)

    def nii_sensitivity(
        self,
        repricing_cashflows: np.ndarray,
        tenors: np.ndarray,
        base_rates: np.ndarray,
        nii_horizon: float = 1.0,
    ) -> float:
        """
        Net Interest Income (NII) sensitivity over 1-year horizon.

        NII_shock = Σ CF_i × Δr_i × min(t_i, T_NII)
        (simplified: only cash flows repricing within nii_horizon)

        Returns
        -------
        float — ΔNII in currency units (per 1 unit of CF)
        """
        t = np.asarray(tenors, dtype=float)
        cf = np.asarray(repricing_cashflows, dtype=float)
        r_base = np.asarray(base_rates, dtype=float)
        r_shocked = self.apply_to_curve(r_base, t)
        delta_r = (r_shocked - r_base) / 10000  # convert bps to decimal

        mask = t <= nii_horizon
        return float(np.sum(cf[mask] * delta_r[mask] * np.minimum(t[mask], nii_horizon)))


def get_all_irrbb_scenarios(currency: str = "USD") -> dict[str, IRRBBShock]:
    """Return all 6 IRRBB scenarios for a given currency."""
    return {name: IRRBBShock(scenario=name, currency=currency)
            for name in IRRBB_SCENARIO_NAMES}


# ─────────────────────────────────────────────────────────────────────────────
# 2. EBA Adverse Scenario (2023)
# ─────────────────────────────────────────────────────────────────────────────

def eba_adverse_2023() -> RiskFactorShock:
    """
    EBA 2023 EU-Wide Stress Test — Adverse Scenario.

    3-year cumulative macro scenario (2023-2025):
    - EU GDP: -6.0% cumulative
    - EU unemployment: +6.1pp
    - EU residential property prices: -21%
    - EU commercial real estate: -29%
    - EU equity: -55%
    - Long-term interest rates: +275bps above baseline

    Source: EBA (2023), "2023 EU-wide stress test: adverse macro-financial scenario"
    """
    return RiskFactorShock(
        name="EBA Adverse 2023",
        description="EBA adverse — EU equity -55%, LT rates +275bps, GDP -6%",
        ir_parallel_bps=+200.0,
        ir_short_bps=+50.0,
        ir_long_bps=+75.0,      # total LT: +275bps over 3 years
        fx_usd_eur=-8.0,        # EUR depreciation in adverse
        fx_em=-15.0,
        equity_global=-40.0,
        equity_us=-35.0,
        equity_europe=-55.0,    # EBA adverse EU equity cumulative
        equity_em=-45.0,
        oil_wti=-20.0,
        natural_gas=+50.0,      # gas price remains elevated
        spread_ig_bps=+300.0,
        spread_hy_bps=+800.0,
        spread_sovgov_bps=+300.0,  # peripheral EU sovereign spreads
        vol_equity_pts=+30.0,
        vol_rates_pts=+25.0,
        horizon_days=756,       # 3-year scenario (252 * 3)
        severity="severe",
        source="regulatory_EBA",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. FRTB — Stressed Period Identification
# ─────────────────────────────────────────────────────────────────────────────

def identify_stressed_period(
    pnl_series: pd.Series,
    window_days: int = 252,
) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    """
    Identify the worst 12-month (252-day) period in historical P&L.

    Under FRTB (BCBS 2019, MAR33), the stressed ES is calibrated on a
    historical period of significant financial stress relevant to the bank's
    portfolio. The stressed period is identified as the 252-day window that
    maximises the Stressed ES of the current portfolio.

    For simplicity, this implementation uses total P&L loss (sum) to identify
    the worst window. In production, the stressed period is identified using
    the ES of the REDUCED set of risk factors (non-modellable risk factors
    are excluded from stressed period identification).

    Parameters
    ----------
    pnl_series   : pd.Series  — daily P&L series (positive = gain)
    window_days  : int        — rolling window length (default: 252 = 1 year)

    Returns
    -------
    (start_date, end_date, total_loss) — worst window dates and cumulative loss
    """
    if len(pnl_series) < window_days:
        raise ValueError(f"P&L series has {len(pnl_series)} obs, need >= {window_days}")

    rolling_loss = pnl_series.rolling(window=window_days).sum()
    worst_idx = rolling_loss.idxmin()
    worst_end = worst_idx
    worst_start = pnl_series.index[pnl_series.index.get_loc(worst_idx) - window_days + 1]
    total_loss = float(rolling_loss[worst_idx])

    return worst_start, worst_end, total_loss


def compute_stressed_es(
    pnl_series: pd.Series,
    window_days: int = 252,
    confidence: float = 0.975,
) -> float:
    """
    Compute Stressed ES(97.5%) using the identified worst 12-month window.

    Under FRTB:
        ES_stressed = ES(97.5%, 10-day) computed over the stressed period
        Scaled to 10-day horizon: ES_10d = ES_1d * sqrt(10)

    Parameters
    ----------
    pnl_series  : pd.Series — daily P&L
    window_days : int       — stressed period length (default 252)
    confidence  : float     — ES confidence level (default 97.5%)

    Returns
    -------
    float — 10-day stressed ES (positive = loss)
    """
    start, end, _ = identify_stressed_period(pnl_series, window_days)
    stressed_pnl = pnl_series.loc[start:end]

    # ES = average of losses beyond VaR threshold
    threshold = np.quantile(stressed_pnl, 1 - confidence)
    tail_losses = stressed_pnl[stressed_pnl <= threshold]
    es_1d = -float(tail_losses.mean()) if len(tail_losses) > 0 else 0.0

    # Scale to 10-day horizon (square-root of time approximation)
    return es_1d * np.sqrt(10)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Basel Commodity Stress Shocks
# ─────────────────────────────────────────────────────────────────────────────

COMMODITY_STRESS_SCENARIOS = {
    "oil_price_collapse": RiskFactorShock(
        name="Oil Price Collapse",
        description="Demand destruction scenario — WTI -60%, gas -30%",
        oil_wti=-60.0, natural_gas=-30.0, metals=-20.0,
        equity_global=-15.0, fx_em=-10.0,
        spread_ig_bps=+150.0, spread_hy_bps=+400.0,
        horizon_days=63, severity="severe", source="hypothetical",
    ),
    "energy_supply_shock": RiskFactorShock(
        name="Energy Supply Shock",
        description="Supply disruption — gas +300%, oil +50%, inflation surge",
        oil_wti=+50.0, natural_gas=+300.0, gold=+15.0,
        ir_parallel_bps=+150.0, ir_short_bps=+100.0,
        equity_global=-20.0, equity_europe=-30.0,
        spread_ig_bps=+200.0,
        horizon_days=63, severity="severe", source="hypothetical",
    ),
    "commodity_supercycle": RiskFactorShock(
        name="Commodity Supercycle",
        description="Broad commodity rally — metals +80%, oil +60%, stagflation",
        oil_wti=+60.0, natural_gas=+100.0, metals=+80.0, gold=+30.0,
        ir_parallel_bps=+250.0, ir_short_bps=+150.0,
        equity_us=-10.0, equity_europe=-15.0, equity_em=+15.0,
        fx_em=+10.0,  # commodity exporters benefit
        spread_ig_bps=+100.0, spread_hy_bps=+250.0,
        horizon_days=252, severity="severe", source="hypothetical",
    ),
}
