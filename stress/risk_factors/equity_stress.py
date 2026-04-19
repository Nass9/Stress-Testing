"""
equity_stress.py — Equity Stress Testing
=========================================
Implements equity risk factor stress analytics:

  - Equity crash scenarios (historical + hypothetical)
  - Volatility spike modelling (VIX scenarios)
  - Sectoral decomposition and rotation shocks
  - P&L attribution for equity portfolios (delta-gamma)
  - Correlation stress (correlation breakdown in crisis)

Key concepts
------------
Equity exposure P&L under stress:
    ΔPV ≈ Δ × S × Δr_equity + ½ × Γ × S² × Δr_equity²

For options:
    Vega impact: ΔPV ≈ vega × Δσ_equity

Correlation stress:
    In a crisis, equity correlations increase (diversification disappears).
    The stressed covariance Σ_stress = Σ_base scaled by (1 + ρ_stress × (1-ρ_base))
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal


# ─────────────────────────────────────────────────────────────────────────────
# Equity Scenario Definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EquityScenario:
    """
    Equity stress scenario with factor shocks.

    Shocks are returns (decimal: -0.30 = -30%).
    """
    name: str
    description: str

    # Index level shocks
    sp500:      float = 0.0
    eurostoxx:  float = 0.0
    ftse100:    float = 0.0
    nikkei:     float = 0.0
    msci_em:    float = 0.0
    msci_world: float = 0.0

    # Sector shocks (relative to market)
    tech:       float = 0.0   # additional shock to technology sector
    financials: float = 0.0   # additional shock to financials
    energy:     float = 0.0   # additional shock to energy sector
    utilities:  float = 0.0   # additional shock to utilities (defensive)

    # Volatility
    vix_shock:     float = 0.0   # absolute VIX change (points)
    vol_of_vol:    float = 0.0   # vol-of-vol increase (for vol surface stress)

    # Correlation stress (0 = no change, 1 = max correlation increase)
    correlation_stress: float = 0.0

    horizon_days: int  = 10
    severity:     str  = "severe"


EQUITY_SCENARIOS: dict[str, EquityScenario] = {
    "mild_correction": EquityScenario(
        name="Mild Correction",
        description="Typical 10% correction, moderate vol spike",
        sp500=-0.10, eurostoxx=-0.10, msci_world=-0.10, msci_em=-0.12,
        vix_shock=+10.0, horizon_days=20, severity="mild",
    ),
    "bear_market": EquityScenario(
        name="Bear Market",
        description="20-25% drawdown, elevated volatility (~35 VIX)",
        sp500=-0.22, eurostoxx=-0.25, msci_world=-0.22, msci_em=-0.28,
        financials=-0.10, tech=-0.08,
        vix_shock=+20.0, correlation_stress=0.3,
        horizon_days=63, severity="moderate",
    ),
    "crash_2008": EquityScenario(
        name="Equity Crash 2008 Style",
        description="GFC-style: -50%, VIX 80, bank sector -65%",
        sp500=-0.50, eurostoxx=-0.55, ftse100=-0.45, nikkei=-0.50,
        msci_em=-0.60, msci_world=-0.50,
        financials=-0.30, tech=-0.15, energy=-0.20, utilities=+0.05,
        vix_shock=+60.0, vol_of_vol=+20.0, correlation_stress=0.8,
        horizon_days=126, severity="extreme",
    ),
    "covid_crash": EquityScenario(
        name="COVID Crash 2020 Style",
        description="Fastest 30% drop in history (23 days), VIX 82",
        sp500=-0.34, eurostoxx=-0.38, msci_world=-0.33, msci_em=-0.30,
        financials=-0.15, energy=-0.40, tech=-0.10, utilities=-0.05,
        vix_shock=+65.0, vol_of_vol=+30.0, correlation_stress=0.7,
        horizon_days=25, severity="extreme",
    ),
    "rate_shock_equity": EquityScenario(
        name="Rate Shock Equity Impact",
        description="2022 rate hike: tech/growth -35%, value outperforms",
        sp500=-0.20, eurostoxx=-0.15, msci_world=-0.18, msci_em=-0.22,
        tech=-0.35, financials=+0.05, utilities=-0.25, energy=+0.10,
        vix_shock=+15.0, correlation_stress=0.2,
        horizon_days=252, severity="severe",
    ),
    "tech_bubble_burst": EquityScenario(
        name="Tech Bubble Burst",
        description="Dotcom-style: Nasdaq -80%, tech sector devastated",
        sp500=-0.49, eurostoxx=-0.55, msci_world=-0.45, msci_em=-0.35,
        tech=-0.80, financials=-0.20, utilities=+0.10, energy=+0.05,
        vix_shock=+30.0, correlation_stress=0.4,
        horizon_days=504, severity="extreme",
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Equity Portfolio Stress Engine
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EquityPosition:
    """
    A single equity position (stock or index).

    Parameters
    ----------
    name        : str   — position identifier
    market_value: float — current market value (positive = long)
    delta       : float — delta (1.0 for stock, <1 for options)
    gamma       : float — gamma (0 for stock, > 0 for long options)
    vega        : float — vega per 1 vol point (0 for stock)
    sector      : str   — sector tag for sectoral decomposition
    index       : str   — index tag (sp500, eurostoxx, msci_em, etc.)
    """
    name:         str
    market_value: float
    delta:        float = 1.0
    gamma:        float = 0.0
    vega:         float = 0.0
    sector:       str   = "diversified"
    index:        str   = "sp500"

    def pnl_from_scenario(self, scenario: EquityScenario) -> dict:
        """
        Compute position P&L under an equity scenario.

        Delta-gamma approximation:
            ΔPV = delta × MV × r_index
                + ½ × gamma × MV × r_index²
                + vega × Δvol

        Returns dict with delta_pnl, gamma_pnl, vega_pnl, total_pnl.
        """
        r_idx = getattr(scenario, self.index, scenario.sp500)  # fallback to SP500
        r_sector = getattr(scenario, self.sector, 0.0)
        r_total = r_idx + r_sector

        delta_pnl = self.delta * self.market_value * r_total
        gamma_pnl = 0.5 * self.gamma * self.market_value * r_total ** 2
        vega_pnl  = self.vega * scenario.vix_shock

        return {
            "name":       self.name,
            "index":      self.index,
            "sector":     self.sector,
            "r_total":    r_total,
            "delta_pnl":  delta_pnl,
            "gamma_pnl":  gamma_pnl,
            "vega_pnl":   vega_pnl,
            "total_pnl":  delta_pnl + gamma_pnl + vega_pnl,
        }


class EquityPortfolioStress:
    """
    Stress testing engine for a portfolio of equity positions.

    Usage
    -----
    >>> positions = [EquityPosition("SPX", 1e6, delta=1.0, index="sp500"), ...]
    >>> engine = EquityPortfolioStress(positions)
    >>> report = engine.stress_report(EQUITY_SCENARIOS["crash_2008"])
    """

    def __init__(self, positions: list[EquityPosition]):
        self.positions = positions

    def total_market_value(self) -> float:
        return sum(p.market_value for p in self.positions)

    def stress_report(self, scenario: EquityScenario) -> pd.DataFrame:
        """Run all positions through a scenario and return P&L breakdown."""
        rows = [p.pnl_from_scenario(scenario) for p in self.positions]
        df = pd.DataFrame(rows)
        df["pct_portfolio"] = df["total_pnl"] / abs(self.total_market_value()) * 100
        return df

    def multi_scenario_report(
        self, scenarios: dict[str, EquityScenario] | None = None
    ) -> pd.DataFrame:
        """Run all scenarios and return total P&L per scenario."""
        if scenarios is None:
            scenarios = EQUITY_SCENARIOS
        rows = []
        for name, sc in scenarios.items():
            pnl_df = self.stress_report(sc)
            total  = pnl_df["total_pnl"].sum()
            rows.append({
                "Scenario":    sc.name,
                "Severity":    sc.severity,
                "Total P&L":   total,
                "P&L (% NAV)": total / abs(self.total_market_value()) * 100,
                "Delta P&L":   pnl_df["delta_pnl"].sum(),
                "Gamma P&L":   pnl_df["gamma_pnl"].sum(),
                "Vega P&L":    pnl_df["vega_pnl"].sum(),
            })
        return pd.DataFrame(rows).sort_values("Total P&L")

    def sector_attribution(self, scenario: EquityScenario) -> pd.DataFrame:
        """Break down P&L by sector."""
        df = self.stress_report(scenario)
        return (df.groupby("sector")[["delta_pnl", "gamma_pnl", "vega_pnl", "total_pnl"]]
                  .sum().reset_index()
                  .sort_values("total_pnl"))


# ─────────────────────────────────────────────────────────────────────────────
# Correlation Stress
# ─────────────────────────────────────────────────────────────────────────────

def stressed_correlation_matrix(
    base_corr: np.ndarray,
    stress_level: float = 0.5,
) -> np.ndarray:
    """
    Apply correlation stress: increase all off-diagonal correlations.

    Under crisis, correlations increase toward 1 (diversification disappears).
    Formula: ρ_stress = ρ_base + stress_level × (1 - |ρ_base|) × sign(ρ_base)

    For positive correlations: they increase toward 1.
    For negative correlations: they increase toward 0 (less hedging benefit).

    Parameters
    ----------
    base_corr    : np.ndarray  (n × n) — base correlation matrix
    stress_level : float       — stress intensity (0 = no change, 1 = maximum)

    Returns
    -------
    np.ndarray — stressed correlation matrix (symmetric, diagonal = 1)
    """
    n = base_corr.shape[0]
    corr = np.array(base_corr, dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                rho = corr[i, j]
                if rho >= 0:
                    corr[i, j] = rho + stress_level * (1 - rho)
                else:
                    corr[i, j] = rho + stress_level * (-rho)  # pushes toward 0
    np.fill_diagonal(corr, 1.0)
    return corr


def portfolio_var_stressed(
    weights: np.ndarray,
    vols: np.ndarray,
    base_corr: np.ndarray,
    stress_level: float = 0.5,
    confidence: float = 0.99,
    horizon_days: int = 10,
) -> tuple[float, float]:
    """
    Compute portfolio VaR under base and stressed correlations.

    Parameters
    ----------
    weights      : np.ndarray — portfolio weights (sum = 1)
    vols         : np.ndarray — annual asset volatilities (decimal)
    base_corr    : np.ndarray — base correlation matrix
    stress_level : float      — correlation stress intensity
    confidence   : float      — VaR confidence level
    horizon_days : int        — VaR horizon (scaling by sqrt(T/252))

    Returns
    -------
    (var_base, var_stressed) — VaR in decimal (positive = loss)
    """
    from stress.metrics.stress_metrics import _norm_ppf
    z = _norm_ppf(confidence)
    scale = np.sqrt(horizon_days / 252)

    # Base VaR
    cov_base = np.diag(vols) @ base_corr @ np.diag(vols)
    port_vol_base = np.sqrt(weights @ cov_base @ weights)
    var_base = z * port_vol_base * scale

    # Stressed VaR
    stressed_corr = stressed_correlation_matrix(base_corr, stress_level)
    cov_stress = np.diag(vols) @ stressed_corr @ np.diag(vols)
    port_vol_stress = np.sqrt(weights @ cov_stress @ weights)
    var_stress = z * port_vol_stress * scale

    return float(var_base), float(var_stress)
