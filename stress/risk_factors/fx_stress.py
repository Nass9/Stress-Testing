"""
fx_stress.py — FX Stress Testing
==================================
Implements FX risk factor stress analytics:

  - FX spot devaluation / appreciation scenarios (bilateral and multilateral)
  - Carry trade unwind (EM currency crash, funding currency appreciation)
  - Currency crisis contagion (cross-currency correlation breakdown)
  - FX option vega / gamma stress (implied vol skew shock)
  - P&L attribution for FX portfolios (spot + forward + option positions)
  - FX VaR under stressed correlations

Key concepts
------------
For a spot FX position in CCY/USD:
    ΔPV = notional_usd × Δspot_pct

For an FX forward:
    ΔPV ≈ notional × (ΔS/S) × DF(T)   (first-order)
    Exact: ΔPV = notional × [S_stressed × DF_d(T) - F_fwd × DF_d(T)]

For FX options (delta-vega approximation):
    ΔPV = Δ × notional × ΔS + vega × Δσ_fx

Carry trade unwinding:
    Funding currency (low yield) appreciates vs high-yield EM/commodity FX
    Captured as a correlated multi-currency shock vector.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal


# ─────────────────────────────────────────────────────────────────────────────
# FX Scenario Definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FXScenario:
    """
    Multi-currency FX stress scenario.

    All shocks are percentage changes of the foreign currency vs USD.
    Positive = foreign ccy appreciates vs USD (USD weakens).
    Negative = foreign ccy depreciates vs USD (USD strengthens).

    Examples:
        eur_usd = +5.0  → EUR/USD rises 5% (EUR stronger)
        eur_usd = -10.0 → EUR/USD falls 10% (EUR weaker, USD stronger)
    """
    name:        str
    description: str

    # G10 FX (% change vs USD)
    eur_usd:  float = 0.0
    gbp_usd:  float = 0.0
    usd_jpy:  float = 0.0   # negative = JPY appreciation (carry unwind)
    usd_chf:  float = 0.0   # negative = CHF appreciation (safe haven)
    aud_usd:  float = 0.0
    nzd_usd:  float = 0.0
    usd_cad:  float = 0.0   # negative = CAD appreciation

    # EM FX (% change vs USD, negative = EM ccy falls)
    usd_cny:  float = 0.0   # USD/CNY (negative = yuan appreciates)
    usd_brl:  float = 0.0   # negative = BRL depreciation (crisis)
    usd_mxn:  float = 0.0
    usd_try:  float = 0.0   # negative = TRY depreciation
    usd_zar:  float = 0.0
    usd_inr:  float = 0.0
    usd_krw:  float = 0.0

    # FX Volatility (absolute change in implied vol, percentage points)
    vol_g10_shock:  float = 0.0   # G10 vol change (pp)
    vol_em_shock:   float = 0.0   # EM vol change (pp)
    vol_skew_shock: float = 0.0   # 25-delta risk reversal shift

    # Correlation stress
    correlation_stress: float = 0.0  # 0 = no change, 1 = maximum

    horizon_days: int = 10
    severity:     str = "severe"


FX_SCENARIOS: dict[str, FXScenario] = {
    "usd_rally": FXScenario(
        name="USD Rally (Risk-off)",
        description="Flight to USD: EM -15%, JPY safe haven, EUR -8%",
        eur_usd=-8.0, gbp_usd=-7.0, usd_jpy=-5.0, aud_usd=-10.0, nzd_usd=-11.0,
        usd_brl=-20.0, usd_try=-18.0, usd_zar=-18.0, usd_mxn=-15.0,
        usd_inr=-10.0, usd_krw=-12.0,
        vol_g10_shock=+8.0, vol_em_shock=+15.0,
        correlation_stress=0.5,
        horizon_days=10, severity="severe",
    ),
    "em_currency_crisis": FXScenario(
        name="EM Currency Crisis",
        description="EM FX crash: BRL -30%, TRY -40%, carry unwind, JPY +10%",
        eur_usd=-3.0, gbp_usd=-4.0, usd_jpy=-10.0, usd_chf=-5.0,  # safe havens
        aud_usd=-12.0, nzd_usd=-13.0,
        usd_brl=-30.0, usd_try=-40.0, usd_zar=-25.0, usd_mxn=-20.0,
        usd_inr=-15.0, usd_krw=-18.0, usd_cny=-5.0,
        vol_g10_shock=+12.0, vol_em_shock=+30.0, vol_skew_shock=+5.0,
        correlation_stress=0.7,
        horizon_days=20, severity="extreme",
    ),
    "carry_unwind": FXScenario(
        name="Carry Trade Unwind",
        description="JPY +15%, CHF +10%, high-yield EM crash (typical risk-off)",
        eur_usd=-5.0, gbp_usd=-5.0, usd_jpy=-15.0, usd_chf=-10.0,
        aud_usd=-12.0, nzd_usd=-14.0,
        usd_brl=-20.0, usd_try=-25.0, usd_zar=-20.0, usd_mxn=-15.0,
        vol_g10_shock=+10.0, vol_em_shock=+20.0,
        correlation_stress=0.6,
        horizon_days=15, severity="severe",
    ),
    "eur_breakup_risk": FXScenario(
        name="EUR Breakup Risk",
        description="EUR drops 15%, peripheral contagion, USD/CHF safe haven bid",
        eur_usd=-15.0, gbp_usd=-8.0, usd_chf=-10.0,
        aud_usd=-5.0, nzd_usd=-5.0, usd_brl=-10.0, usd_try=-15.0,
        vol_g10_shock=+20.0, vol_em_shock=+15.0,
        correlation_stress=0.5,
        horizon_days=30, severity="extreme",
    ),
    "gfc_fx_2008": FXScenario(
        name="GFC 2008 FX Shock",
        description="Dollar short squeeze: EM -30%, AUD -25%, JPY +15% vs USD",
        eur_usd=-5.0, gbp_usd=-15.0, usd_jpy=-15.0,  # JPY appreciation
        aud_usd=-25.0, nzd_usd=-25.0,
        usd_brl=-35.0, usd_mxn=-30.0, usd_zar=-30.0, usd_krw=-35.0,
        usd_inr=-20.0,
        vol_g10_shock=+20.0, vol_em_shock=+40.0, vol_skew_shock=+8.0,
        correlation_stress=0.8,
        horizon_days=63, severity="extreme",
    ),
    "usd_crash": FXScenario(
        name="USD Crash (Deficit/De-dollarisation)",
        description="USD falls 15-20%, EUR/gold rally, EM outperforms",
        eur_usd=+15.0, gbp_usd=+12.0, usd_jpy=+5.0,
        aud_usd=+10.0, nzd_usd=+10.0,
        usd_brl=+15.0, usd_cny=+8.0, usd_inr=+5.0,
        vol_g10_shock=+10.0, vol_em_shock=+8.0,
        correlation_stress=0.3,
        horizon_days=63, severity="severe",
    ),
    "china_devaluation": FXScenario(
        name="China Devaluation",
        description="CNY -10%, EM contagion, AUD/NZD hit by commodity shock",
        usd_cny=-10.0, aud_usd=-12.0, nzd_usd=-10.0,
        usd_krw=-8.0, usd_inr=-6.0, usd_brl=-8.0, usd_zar=-8.0,
        eur_usd=-3.0, gbp_usd=-3.0,
        vol_g10_shock=+8.0, vol_em_shock=+18.0,
        correlation_stress=0.5,
        horizon_days=15, severity="severe",
    ),
}


# Pairs list for vectorised operations
G10_PAIRS  = ["eur_usd", "gbp_usd", "usd_jpy", "usd_chf", "aud_usd", "nzd_usd", "usd_cad"]
EM_PAIRS   = ["usd_cny", "usd_brl", "usd_mxn", "usd_try", "usd_zar", "usd_inr", "usd_krw"]
ALL_PAIRS  = G10_PAIRS + EM_PAIRS


# ─────────────────────────────────────────────────────────────────────────────
# FX Position Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FXSpotPosition:
    """
    FX spot position.

    Parameters
    ----------
    name          : str   — identifier
    pair          : str   — FX pair (e.g. "eur_usd")
    notional_usd  : float — notional in USD (positive = long foreign, negative = short)
    """
    name:         str
    pair:         str
    notional_usd: float  # in USD, positive = long foreign ccy

    def pnl_from_scenario(self, scenario: FXScenario) -> dict:
        """P&L = notional × Δspot_pct / 100"""
        shock_pct = getattr(scenario, self.pair, 0.0)
        pnl = self.notional_usd * shock_pct / 100.0
        return {
            "name":       self.name,
            "type":       "spot",
            "pair":       self.pair,
            "notional":   self.notional_usd,
            "shock_pct":  shock_pct,
            "delta_pnl":  pnl,
            "gamma_pnl":  0.0,
            "vega_pnl":   0.0,
            "total_pnl":  pnl,
        }


@dataclass
class FXForwardPosition:
    """
    FX forward / NDF position.

    Parameters
    ----------
    name          : str   — identifier
    pair          : str   — FX pair (e.g. "eur_usd")
    notional_usd  : float — notional in USD
    tenor_years   : float — time to maturity in years
    forward_rate  : float — contracted forward rate (CCY per USD)
    dom_rate      : float — domestic (USD) risk-free rate (decimal)
    for_rate      : float — foreign risk-free rate (decimal)
    """
    name:          str
    pair:          str
    notional_usd:  float
    tenor_years:   float
    forward_rate:  float = 1.0   # contractual fwd
    dom_rate:      float = 0.05  # domestic (USD) rate
    for_rate:      float = 0.02  # foreign rate

    @property
    def discount_factor(self) -> float:
        """Domestic discount factor P_d(0, T) = exp(-r_d × T)."""
        return np.exp(-self.dom_rate * self.tenor_years)

    def pnl_from_scenario(self, scenario: FXScenario) -> dict:
        """
        P&L = notional × Δspot_pct / 100 × DF(T)

        Delta-only approximation. Higher-order corrections via:
            ΔPV = notional × [S_new/S_base × DF_f(T) - F_contractual × DF_d(T)]
        """
        shock_pct = getattr(scenario, self.pair, 0.0)
        # Forward P&L ≈ spot movement × discount factor (mark-to-market change)
        delta_pnl = self.notional_usd * shock_pct / 100.0 * self.discount_factor
        return {
            "name":       self.name,
            "type":       "forward",
            "pair":       self.pair,
            "notional":   self.notional_usd,
            "tenor":      self.tenor_years,
            "shock_pct":  shock_pct,
            "delta_pnl":  delta_pnl,
            "gamma_pnl":  0.0,
            "vega_pnl":   0.0,
            "total_pnl":  delta_pnl,
        }


@dataclass
class FXOptionPosition:
    """
    FX vanilla option position (European call or put).

    Parameters
    ----------
    name          : str   — identifier
    pair          : str   — FX pair
    notional_usd  : float — notional
    delta         : float — option delta (signed: +0.5 call, -0.5 put)
    gamma_usd     : float — gamma in USD/% (P&L per 1% spot move squared)
    vega_usd      : float — vega in USD per 1 vol point
    implied_vol   : float — current implied vol (decimal, e.g. 0.10 = 10%)
    """
    name:         str
    pair:         str
    notional_usd: float
    delta:        float  # option delta (signed)
    gamma_usd:    float = 0.0   # USD per (1% move)^2
    vega_usd:     float = 0.0   # USD per 1 vol point
    implied_vol:  float = 0.10  # decimal

    def pnl_from_scenario(self, scenario: FXScenario) -> dict:
        """
        Delta-gamma-vega P&L:
            delta_pnl = delta × notional × shock_pct/100
            gamma_pnl = ½ × gamma_usd × shock_pct²
            vega_pnl  = vega_usd × Δvol_pp
        """
        shock_pct = getattr(scenario, self.pair, 0.0)
        # Vol shock depends on whether G10 or EM
        is_em = self.pair in EM_PAIRS
        vol_shock = scenario.vol_em_shock if is_em else scenario.vol_g10_shock

        delta_pnl = self.delta * self.notional_usd * shock_pct / 100.0
        gamma_pnl = 0.5 * self.gamma_usd * shock_pct ** 2
        vega_pnl  = self.vega_usd * vol_shock

        return {
            "name":       self.name,
            "type":       "option",
            "pair":       self.pair,
            "notional":   self.notional_usd,
            "shock_pct":  shock_pct,
            "vol_shock":  vol_shock,
            "delta_pnl":  delta_pnl,
            "gamma_pnl":  gamma_pnl,
            "vega_pnl":   vega_pnl,
            "total_pnl":  delta_pnl + gamma_pnl + vega_pnl,
        }


# Union type for FX positions
FXPosition = FXSpotPosition | FXForwardPosition | FXOptionPosition


# ─────────────────────────────────────────────────────────────────────────────
# FX Portfolio Stress Engine
# ─────────────────────────────────────────────────────────────────────────────

class FXPortfolioStress:
    """
    Stress testing engine for a portfolio of FX positions.

    Supports spot, forward, and option positions.
    Provides P&L attribution by currency pair, instrument type, and scenario.

    Usage
    -----
    >>> positions = [
    ...     FXSpotPosition("EUR long", "eur_usd", 5e6),
    ...     FXForwardPosition("JPY fwd", "usd_jpy", -2e6, 1.0),
    ...     FXOptionPosition("BRL put", "usd_brl", 1e6, delta=-0.30, vega_usd=5000),
    ... ]
    >>> engine = FXPortfolioStress(positions)
    >>> report = engine.stress_report(FX_SCENARIOS["usd_rally"])
    """

    def __init__(self, positions: list[FXPosition]):
        self.positions = positions

    def total_notional(self) -> float:
        return sum(abs(p.notional_usd) for p in self.positions)

    def stress_report(self, scenario: FXScenario) -> pd.DataFrame:
        """Run all positions through a scenario and return P&L breakdown."""
        rows = [p.pnl_from_scenario(scenario) for p in self.positions]
        df = pd.DataFrame(rows)
        total_not = self.total_notional()
        df["pct_notional"] = (
            df["total_pnl"] / total_not * 100 if total_not > 0 else 0.0
        )
        return df

    def multi_scenario_report(
        self, scenarios: dict[str, FXScenario] | None = None
    ) -> pd.DataFrame:
        """Run all scenarios and return total P&L per scenario."""
        if scenarios is None:
            scenarios = FX_SCENARIOS
        rows = []
        for sc_key, sc in scenarios.items():
            df = self.stress_report(sc)
            rows.append({
                "Scenario":       sc.name,
                "Severity":       sc.severity,
                "Horizon (days)": sc.horizon_days,
                "Total P&L":      df["total_pnl"].sum(),
                "P&L (% notl)":   df["total_pnl"].sum() / self.total_notional() * 100,
                "Delta P&L":      df["delta_pnl"].sum(),
                "Gamma P&L":      df["gamma_pnl"].sum(),
                "Vega P&L":       df["vega_pnl"].sum(),
            })
        return pd.DataFrame(rows).sort_values("Total P&L")

    def pair_attribution(self, scenario: FXScenario) -> pd.DataFrame:
        """Break down P&L by currency pair."""
        df = self.stress_report(scenario)
        return (df.groupby("pair")[["delta_pnl", "gamma_pnl", "vega_pnl", "total_pnl"]]
                  .sum().reset_index()
                  .sort_values("total_pnl"))

    def type_attribution(self, scenario: FXScenario) -> pd.DataFrame:
        """Break down P&L by instrument type (spot / forward / option)."""
        df = self.stress_report(scenario)
        return (df.groupby("type")[["delta_pnl", "gamma_pnl", "vega_pnl", "total_pnl"]]
                  .sum().reset_index()
                  .sort_values("total_pnl"))

    def net_exposure_by_pair(self) -> pd.DataFrame:
        """Net notional exposure by currency pair."""
        rows: dict[str, float] = {}
        for p in self.positions:
            rows[p.pair] = rows.get(p.pair, 0.0) + p.notional_usd
        return pd.DataFrame(
            [{"pair": k, "net_notional_usd": v} for k, v in rows.items()]
        ).sort_values("net_notional_usd")


# ─────────────────────────────────────────────────────────────────────────────
# FX Correlation Stress
# ─────────────────────────────────────────────────────────────────────────────

def fx_correlation_matrix(pairs: list[str]) -> np.ndarray:
    """
    Return a stylised base correlation matrix for common FX pairs.

    Based on typical observed G10/EM correlations:
      - G10 risk pairs (AUD, NZD, EUR, GBP) highly correlated
      - Safe havens (JPY, CHF) negatively correlated with risk pairs
      - EM pairs correlated with each other and with G10 risk pairs
    """
    n = len(pairs)
    corr = np.eye(n)

    # Define pair categories
    risk_on   = {"eur_usd", "gbp_usd", "aud_usd", "nzd_usd", "usd_cad"}
    safe_haven = {"usd_jpy", "usd_chf"}
    em_fx     = {"usd_cny", "usd_brl", "usd_mxn", "usd_try", "usd_zar", "usd_inr", "usd_krw"}

    for i, pi in enumerate(pairs):
        for j, pj in enumerate(pairs):
            if i == j:
                continue
            ci = ("risk_on" if pi in risk_on else
                  "safe_haven" if pi in safe_haven else "em")
            cj = ("risk_on" if pj in risk_on else
                  "safe_haven" if pj in safe_haven else "em")

            if ci == cj == "risk_on":
                corr[i, j] = 0.70
            elif ci == cj == "safe_haven":
                corr[i, j] = 0.65
            elif ci == cj == "em":
                corr[i, j] = 0.55
            elif {ci, cj} == {"risk_on", "em"}:
                corr[i, j] = 0.45
            elif "safe_haven" in {ci, cj}:
                # Safe havens negatively correlated with risk / EM
                corr[i, j] = -0.55

    return corr


def fx_var_stressed(
    notionals: np.ndarray,
    vols_pct: np.ndarray,
    pairs: list[str],
    stress_level: float = 0.5,
    confidence: float = 0.99,
    horizon_days: int = 10,
) -> tuple[float, float]:
    """
    Compute FX portfolio VaR under base and stressed correlations.

    Parameters
    ----------
    notionals    : np.ndarray — USD notional per pair (signed: positive = long foreign)
    vols_pct     : np.ndarray — annual FX vol in % (e.g. 10.0 = 10%)
    pairs        : list[str]  — FX pair names (must match notionals/vols)
    stress_level : float      — correlation stress intensity (0-1)
    confidence   : float      — VaR confidence level
    horizon_days : int        — holding period for VaR scaling

    Returns
    -------
    (var_base_usd, var_stressed_usd) — VaR in USD (positive = loss)
    """
    from stress.metrics.stress_metrics import _norm_ppf
    from .equity_stress import stressed_correlation_matrix

    z     = _norm_ppf(confidence)
    scale = np.sqrt(horizon_days / 252)
    vols  = vols_pct / 100.0  # annual vol in decimal

    base_corr = fx_correlation_matrix(pairs)

    # Portfolio vol (in USD)
    cov_base = np.diag(notionals * vols) @ base_corr @ np.diag(notionals * vols)
    # Wait — correctly: port_var = w' Σ w where w = notional, Σ = cov in return space
    # port_vol_usd² = Σ_i Σ_j notional_i × vol_i × corr_ij × notional_j × vol_j
    w    = notionals * vols  # notional × vol (USD-equivalent vol)
    port_vol_base = np.sqrt(w @ base_corr @ w)

    stressed_corr = stressed_correlation_matrix(base_corr, stress_level)
    port_vol_stress = np.sqrt(w @ stressed_corr @ w)

    var_base    = z * port_vol_base    * scale
    var_stressed = z * port_vol_stress * scale

    return float(var_base), float(var_stressed)


# ─────────────────────────────────────────────────────────────────────────────
# FX Implied Vol Surface Stress
# ─────────────────────────────────────────────────────────────────────────────

def fx_vol_surface_shock(
    tenors: np.ndarray,
    deltas: np.ndarray,
    base_vols: np.ndarray,
    atm_shock_pp: float = 5.0,
    skew_shock_pp: float = 2.0,
    term_structure_factor: float = 0.8,
) -> np.ndarray:
    """
    Apply a stress shock to the FX implied volatility surface.

    The shocked surface is:
        σ_stress(T, Δ) = σ_base(T, Δ)
                       + ATM_shock × decay(T)
                       + skew_shock × |Δ - 0.5| / 0.5   (wings more than ATM)

    Parameters
    ----------
    tenors               : np.ndarray (n_tenors,) — tenors in years
    deltas               : np.ndarray (n_deltas,) — option deltas (0.1 to 0.9)
    base_vols            : np.ndarray (n_tenors, n_deltas) — base implied vols (%)
    atm_shock_pp         : float — ATM vol shock (percentage points)
    skew_shock_pp        : float — additional wing shock (pp)
    term_structure_factor: float — decay of shock at longer tenors (0-1)

    Returns
    -------
    np.ndarray (n_tenors, n_deltas) — stressed vol surface
    """
    n_t = len(tenors)
    n_d = len(deltas)

    # Term structure decay: shock fades for longer tenors
    # Factor: shock at tenor T = atm_shock × term_structure_factor^(T-0.25)
    tenor_decay = np.array([
        term_structure_factor ** max(0, t - 0.25) for t in tenors
    ]).reshape(-1, 1)

    # Skew stress: wings shocked more than ATM
    # Symmetric around 0.5 delta
    skew_shape = np.abs(deltas - 0.5) / 0.5   # 0 at ATM, 1 at 10/90 delta
    skew_matrix = skew_shock_pp * skew_shape.reshape(1, -1)  # broadcast over tenors

    shocked = base_vols + atm_shock_pp * tenor_decay + skew_matrix
    return shocked


def fx_vol_surface_report(
    tenors: np.ndarray,
    deltas: np.ndarray,
    base_vols: np.ndarray,
    atm_shock_pp: float = 5.0,
    skew_shock_pp: float = 2.0,
) -> pd.DataFrame:
    """
    Return a DataFrame comparing base and stressed vol surface.

    Returns
    -------
    pd.DataFrame with columns [Tenor, Delta, Base Vol, Stressed Vol, Change]
    """
    stressed = fx_vol_surface_shock(tenors, deltas, base_vols,
                                    atm_shock_pp, skew_shock_pp)
    rows = []
    for i, t in enumerate(tenors):
        for j, d in enumerate(deltas):
            rows.append({
                "Tenor (Y)":    t,
                "Delta":        d,
                "Base Vol (%)": base_vols[i, j],
                "Stressed (%)": stressed[i, j],
                "Change (pp)":  stressed[i, j] - base_vols[i, j],
            })
    return pd.DataFrame(rows)
