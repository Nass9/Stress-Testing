"""
commodity_stress.py — Commodity Stress Testing
===============================================
Implements commodity risk factor stress analytics:

  - Oil (WTI / Brent), Natural Gas, Metals (gold, silver, copper), Agriculture
  - Futures term structure stress (front-month vs long-dated spread shocks)
  - Convenience yield model for commodity pricing under stress
  - Commodity portfolio P&L attribution (delta-gamma-vega)
  - Supply/demand shock scenarios (energy crisis, demand destruction)

Key concepts
------------
Commodity futures pricing (cost-of-carry model):
    F(t, T) = S(t) × exp[(r + u - y) × (T - t)]

where:
    r = risk-free rate
    u = storage cost (% of spot)
    y = convenience yield (benefit of holding physical)

Under stress (supply shock): S ↑, y ↑ → backwardation deepens
Under stress (demand crash): S ↓, y ↓ → contango steepens

P&L for commodity position:
    ΔPV ≈ delta × notional × ΔS/S
         + ½ × gamma × notional × (ΔS/S)²
         + theta × Δt   (roll risk)

Volatility surface:
    Commodity vols are typically downward-sloping term structure
    Front-month vol spikes during supply shocks.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal


# ─────────────────────────────────────────────────────────────────────────────
# Commodity Scenario Definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CommodityScenario:
    """
    Multi-commodity stress scenario.

    Shocks are percentage changes (positive = price increase).
    """
    name:        str
    description: str

    # Energy
    oil_wti:      float = 0.0  # WTI crude (%)
    oil_brent:    float = 0.0  # Brent crude (%)
    natural_gas:  float = 0.0  # Henry Hub natural gas (%)
    ttf_gas:      float = 0.0  # European TTF gas (%)
    coal:         float = 0.0  # Coal (%)
    power:        float = 0.0  # Electricity (%)

    # Metals
    gold:         float = 0.0  # Gold (%)
    silver:       float = 0.0  # Silver (%)
    copper:       float = 0.0  # Copper (%)
    aluminium:    float = 0.0  # Aluminium (%)
    iron_ore:     float = 0.0  # Iron ore (%)
    nickel:       float = 0.0  # Nickel (%)

    # Agriculture
    wheat:        float = 0.0  # Wheat (%)
    corn:         float = 0.0  # Corn (%)
    soybeans:     float = 0.0  # Soybeans (%)

    # Term structure shocks (front-month vs 12-month spread change, %)
    oil_term_spread:  float = 0.0   # positive = backwardation (front > long)
    gas_term_spread:  float = 0.0
    metals_term_spread: float = 0.0

    # Volatility (pp change in implied vol)
    oil_vol_shock:    float = 0.0
    gas_vol_shock:    float = 0.0
    metals_vol_shock: float = 0.0

    horizon_days: int = 20
    severity:     str = "severe"


COMMODITY_SCENARIOS: dict[str, CommodityScenario] = {
    "oil_demand_destruction": CommodityScenario(
        name="Oil Demand Destruction",
        description="Recession: WTI -55%, gas -40%, metals -20% (2020-style collapse)",
        oil_wti=-55.0, oil_brent=-50.0, natural_gas=-40.0, ttf_gas=-30.0,
        copper=-25.0, aluminium=-20.0, iron_ore=-25.0, silver=-20.0,
        wheat=-10.0, corn=-8.0,
        oil_term_spread=-20.0,   # contango deepens (oversupply)
        oil_vol_shock=+40.0, gas_vol_shock=+25.0, metals_vol_shock=+20.0,
        horizon_days=63, severity="extreme",
    ),
    "energy_supply_shock": CommodityScenario(
        name="Energy Supply Shock",
        description="Supply disruption: gas +200%, oil +80% (2022-style energy crisis)",
        oil_wti=+80.0, oil_brent=+75.0, natural_gas=+200.0, ttf_gas=+300.0,
        coal=+100.0, power=+150.0,
        gold=+10.0, silver=+8.0,    # inflation hedge
        copper=-10.0, aluminium=-15.0, iron_ore=-10.0,  # demand hurt by high energy
        wheat=+30.0, corn=+20.0,    # food/energy link
        oil_term_spread=+30.0,   # steep backwardation (spot premium)
        gas_term_spread=+50.0,
        oil_vol_shock=+30.0, gas_vol_shock=+60.0, metals_vol_shock=+15.0,
        horizon_days=126, severity="extreme",
    ),
    "metal_supercycle": CommodityScenario(
        name="Metal Supercycle (Green Transition)",
        description="EV/renewables demand: copper +80%, nickel +100%, lithium boom",
        copper=+80.0, nickel=+100.0, aluminium=+60.0, silver=+40.0,
        oil_wti=+20.0, natural_gas=+30.0,
        iron_ore=+30.0,
        wheat=+10.0, corn=+8.0,
        metals_term_spread=+25.0,  # backwardation on metals
        metals_vol_shock=+20.0, oil_vol_shock=+10.0,
        horizon_days=504, severity="severe",
    ),
    "stagflation": CommodityScenario(
        name="Stagflation",
        description="High inflation + low growth: oil/gold up, base metals mixed",
        oil_wti=+50.0, oil_brent=+50.0, natural_gas=+60.0,
        gold=+25.0, silver=+20.0,
        copper=-5.0, aluminium=-5.0, iron_ore=-15.0,
        wheat=+25.0, corn=+20.0, soybeans=+15.0,
        oil_vol_shock=+20.0, metals_vol_shock=+10.0, gas_vol_shock=+25.0,
        horizon_days=252, severity="severe",
    ),
    "gfc_commodity_crash": CommodityScenario(
        name="GFC Commodity Crash 2008",
        description="Demand collapse: oil -70%, copper -60%, gold +10% (safe haven)",
        oil_wti=-70.0, oil_brent=-65.0, natural_gas=-50.0,
        copper=-60.0, aluminium=-50.0, nickel=-55.0, silver=-30.0, iron_ore=-45.0,
        gold=+10.0,   # safe haven outperforms
        wheat=-30.0, corn=-25.0, soybeans=-25.0,
        oil_term_spread=-30.0,   # deep contango
        gas_term_spread=-20.0,
        oil_vol_shock=+50.0, gas_vol_shock=+40.0, metals_vol_shock=+40.0,
        horizon_days=126, severity="extreme",
    ),
    "food_crisis": CommodityScenario(
        name="Food Crisis (Ukraine-style)",
        description="Supply shock: wheat +80%, corn +50%, fertilizer disruption",
        wheat=+80.0, corn=+50.0, soybeans=+40.0,
        natural_gas=+80.0, oil_wti=+20.0,  # fertiliser input costs
        gold=+5.0,
        copper=-5.0, aluminium=-8.0,
        gas_vol_shock=+25.0, oil_vol_shock=+15.0,
        horizon_days=63, severity="severe",
    ),
    "gold_safe_haven": CommodityScenario(
        name="Gold Safe Haven Rally",
        description="Risk-off: gold +20%, silver +15%, oil -20%, industrial metals -10%",
        gold=+20.0, silver=+15.0,
        oil_wti=-20.0, oil_brent=-18.0, natural_gas=-15.0,
        copper=-10.0, aluminium=-12.0, iron_ore=-15.0,
        metals_vol_shock=+10.0, oil_vol_shock=+15.0,
        horizon_days=30, severity="moderate",
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Convenience Yield Model (for futures term structure)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CommodityFuturesCurve:
    """
    Commodity futures term structure using cost-of-carry model.

        F(T) = S × exp[(r + u - y) × T]

    where:
        S : spot price
        r : risk-free rate (decimal)
        u : storage cost (decimal, % of spot per year)
        y : convenience yield (decimal)

    Interpretation:
        y > r+u → backwardation (spot > futures)
        y < r+u → contango     (futures > spot)
    """
    commodity:    str
    spot:         float         # spot price
    risk_free:    float = 0.05  # annual risk-free rate
    storage_cost: float = 0.02  # annual storage cost (% of spot)
    conv_yield:   float = 0.04  # convenience yield (% per year)

    def futures_price(self, maturity: float | np.ndarray) -> np.ndarray:
        """
        F(T) = S × exp[(r + u - y) × T]

        Parameters
        ----------
        maturity : float or array — tenor in years

        Returns
        -------
        np.ndarray — futures prices
        """
        T = np.asarray(maturity, dtype=float)
        carry = self.risk_free + self.storage_cost - self.conv_yield
        return self.spot * np.exp(carry * T)

    def stressed_curve(
        self,
        spot_shock_pct: float,
        conv_yield_shock: float = 0.0,
        storage_shock: float = 0.0,
    ) -> "CommodityFuturesCurve":
        """
        Return a stressed futures curve.

        Parameters
        ----------
        spot_shock_pct   : float — % change in spot (e.g. +50 = +50%)
        conv_yield_shock : float — absolute change in convenience yield (decimal)
        storage_shock    : float — absolute change in storage cost (decimal)
        """
        return CommodityFuturesCurve(
            commodity=self.commodity,
            spot=self.spot * (1 + spot_shock_pct / 100.0),
            risk_free=self.risk_free,
            storage_cost=max(0.0, self.storage_cost + storage_shock),
            conv_yield=max(0.0, self.conv_yield + conv_yield_shock),
        )

    def as_dataframe(
        self, maturities: np.ndarray = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0])
    ) -> pd.DataFrame:
        """Return futures curve as DataFrame."""
        return pd.DataFrame({
            "Maturity (Y)":   maturities,
            "Futures Price":  self.futures_price(maturities),
            "Annualised Carry": (self.risk_free + self.storage_cost - self.conv_yield) * 100,
        })

    def forward_convenience_yield(self, t1: float, t2: float) -> float:
        """
        Implied forward convenience yield between t1 and t2.

        y_fwd = r + u - ln(F(t1)/F(t2)) / (t2-t1)
        """
        if t2 <= t1:
            raise ValueError("t2 must be > t1")
        f1 = self.futures_price(t1)
        f2 = self.futures_price(t2)
        return self.risk_free + self.storage_cost - np.log(f2 / f1) / (t2 - t1)


# ─────────────────────────────────────────────────────────────────────────────
# Commodity Position Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CommodityPosition:
    """
    Commodity futures / physical position.

    Parameters
    ----------
    name          : str   — identifier
    commodity     : str   — commodity tag (oil_wti, gold, copper, etc.)
    notional_usd  : float — notional in USD
    delta         : float — delta (1.0 for futures, <1 for options)
    gamma_usd     : float — gamma (USD P&L per (1% move)²)
    vega_usd      : float — vega (USD per 1 vol point)
    maturity      : float — tenor in years (for futures roll risk)
    """
    name:         str
    commodity:    str
    notional_usd: float
    delta:        float = 1.0
    gamma_usd:    float = 0.0
    vega_usd:     float = 0.0
    maturity:     float = 0.25   # front month

    def pnl_from_scenario(self, scenario: CommodityScenario) -> dict:
        """
        Delta-gamma-vega P&L:
            delta_pnl = delta × notional × shock_pct / 100
            gamma_pnl = ½ × gamma_usd × shock_pct²
            vega_pnl  = vega_usd × vol_shock
        """
        shock_pct = getattr(scenario, self.commodity, 0.0)

        # Determine vol shock based on commodity class
        if self.commodity in {"oil_wti", "oil_brent", "natural_gas", "ttf_gas", "coal"}:
            vol_shock = (scenario.oil_vol_shock if "oil" in self.commodity or "coal" in self.commodity
                         else scenario.gas_vol_shock)
        elif self.commodity in {"gold", "silver", "copper", "aluminium", "iron_ore", "nickel"}:
            vol_shock = scenario.metals_vol_shock
        else:
            vol_shock = 0.0

        delta_pnl = self.delta * self.notional_usd * shock_pct / 100.0
        gamma_pnl = 0.5 * self.gamma_usd * shock_pct ** 2
        vega_pnl  = self.vega_usd * vol_shock

        # Term structure impact for futures positions (roll risk)
        # If commodity has term spread shock: near-month differs from long-dated
        term_attr = f"{self.commodity.split('_')[0]}_term_spread"
        term_spread_pct = getattr(scenario, term_attr, 0.0)
        # Weight by maturity: front-month fully impacted, 12m not
        term_weight = max(0.0, 1.0 - self.maturity)
        term_pnl = self.notional_usd * term_spread_pct / 100.0 * term_weight

        return {
            "name":           self.name,
            "commodity":      self.commodity,
            "notional":       self.notional_usd,
            "shock_pct":      shock_pct,
            "vol_shock":      vol_shock,
            "delta_pnl":      delta_pnl,
            "gamma_pnl":      gamma_pnl,
            "vega_pnl":       vega_pnl,
            "term_spread_pnl": term_pnl,
            "total_pnl":      delta_pnl + gamma_pnl + vega_pnl + term_pnl,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Commodity Portfolio Stress Engine
# ─────────────────────────────────────────────────────────────────────────────

class CommodityPortfolioStress:
    """
    Stress testing engine for a portfolio of commodity positions.

    Usage
    -----
    >>> positions = [
    ...     CommodityPosition("WTI long", "oil_wti", 5e6),
    ...     CommodityPosition("Gold hedge", "gold", -1e6),
    ...     CommodityPosition("Copper futs", "copper", 2e6, maturity=0.5),
    ... ]
    >>> engine = CommodityPortfolioStress(positions)
    >>> report = engine.stress_report(COMMODITY_SCENARIOS["energy_supply_shock"])
    """

    def __init__(self, positions: list[CommodityPosition]):
        self.positions = positions

    def total_notional(self) -> float:
        return sum(abs(p.notional_usd) for p in self.positions)

    def stress_report(self, scenario: CommodityScenario) -> pd.DataFrame:
        """Run all positions through scenario, return P&L breakdown."""
        rows = [p.pnl_from_scenario(scenario) for p in self.positions]
        df = pd.DataFrame(rows)
        total_not = self.total_notional()
        df["pct_notional"] = df["total_pnl"] / total_not * 100 if total_not > 0 else 0.0
        return df

    def multi_scenario_report(
        self, scenarios: dict[str, CommodityScenario] | None = None
    ) -> pd.DataFrame:
        """Run all scenarios, return total P&L per scenario."""
        if scenarios is None:
            scenarios = COMMODITY_SCENARIOS
        rows = []
        for _, sc in scenarios.items():
            df = self.stress_report(sc)
            rows.append({
                "Scenario":         sc.name,
                "Severity":         sc.severity,
                "Horizon (days)":   sc.horizon_days,
                "Total P&L":        df["total_pnl"].sum(),
                "P&L (% notl)":     df["total_pnl"].sum() / self.total_notional() * 100,
                "Delta P&L":        df["delta_pnl"].sum(),
                "Gamma P&L":        df["gamma_pnl"].sum(),
                "Vega P&L":         df["vega_pnl"].sum(),
                "Term Spread P&L":  df["term_spread_pnl"].sum(),
            })
        return pd.DataFrame(rows).sort_values("Total P&L")

    def commodity_attribution(self, scenario: CommodityScenario) -> pd.DataFrame:
        """Break down P&L by commodity."""
        df = self.stress_report(scenario)
        return (df.groupby("commodity")[["delta_pnl", "gamma_pnl", "vega_pnl",
                                         "term_spread_pnl", "total_pnl"]]
                  .sum().reset_index()
                  .sort_values("total_pnl"))

    def energy_metals_attribution(self, scenario: CommodityScenario) -> pd.DataFrame:
        """Break down P&L by asset class (energy vs metals vs agriculture)."""
        energy_tags = {"oil_wti", "oil_brent", "natural_gas", "ttf_gas", "coal", "power"}
        metals_tags = {"gold", "silver", "copper", "aluminium", "iron_ore", "nickel"}
        agri_tags   = {"wheat", "corn", "soybeans"}

        df = self.stress_report(scenario)
        def classify(commodity: str) -> str:
            if commodity in energy_tags: return "energy"
            if commodity in metals_tags: return "metals"
            if commodity in agri_tags:   return "agriculture"
            return "other"

        df["asset_class"] = df["commodity"].apply(classify)
        return (df.groupby("asset_class")[["delta_pnl", "gamma_pnl", "vega_pnl", "total_pnl"]]
                  .sum().reset_index()
                  .sort_values("total_pnl"))


# ─────────────────────────────────────────────────────────────────────────────
# Commodity Correlation Matrix (for VaR)
# ─────────────────────────────────────────────────────────────────────────────

def commodity_correlation_matrix(commodities: list[str]) -> np.ndarray:
    """
    Return a stylised commodity correlation matrix.

    Based on empirical commodity correlations:
      - Energy commodities (oil/gas) highly correlated
      - Precious metals (gold/silver) highly correlated, negative to USD risk
      - Base metals (copper/aluminium) correlated, less so to precious
      - Agriculture: lower correlation to energy/metals
    """
    n = len(commodities)
    corr = np.eye(n)

    energy    = {"oil_wti", "oil_brent", "natural_gas", "ttf_gas", "coal"}
    precious  = {"gold", "silver"}
    base_m    = {"copper", "aluminium", "iron_ore", "nickel"}
    agri      = {"wheat", "corn", "soybeans"}

    def cat(c: str) -> str:
        if c in energy:   return "energy"
        if c in precious: return "precious"
        if c in base_m:   return "base_metals"
        if c in agri:     return "agriculture"
        return "other"

    for i, ci in enumerate(commodities):
        for j, cj in enumerate(commodities):
            if i == j: continue
            a, b = cat(ci), cat(cj)
            if a == b:
                corr[i, j] = {"energy": 0.80, "precious": 0.85,
                               "base_metals": 0.70, "agriculture": 0.60,
                               "other": 0.30}[a]
            elif {a, b} == {"energy", "base_metals"}:
                corr[i, j] = 0.45   # oil/copper moderate positive
            elif {a, b} == {"energy", "precious"}:
                corr[i, j] = 0.20   # weak positive (inflation)
            elif {a, b} == {"energy", "agriculture"}:
                corr[i, j] = 0.35   # energy cost in food
            elif {a, b} == {"precious", "base_metals"}:
                corr[i, j] = 0.30
            elif {a, b} == {"precious", "agriculture"}:
                corr[i, j] = 0.10
            else:
                corr[i, j] = 0.15
    return corr
