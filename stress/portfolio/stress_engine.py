"""
stress_engine.py — Main Stress Testing Engine
==============================================
Orchestrates all risk factor modules into a unified stress testing workflow:

  1. Takes a Portfolio and a scenario (historical, regulatory, or custom)
  2. Converts the scenario into a unified shock dict (risk factor shocks)
  3. Routes each position to the correct risk module
  4. Aggregates P&L, loss distribution, and risk metrics
  5. Produces a comprehensive stress report

Shock Dict Convention
---------------------
The internal shock dict is keyed as follows:
    Fixed Income:
        "parallel_bps"          → parallel rate shock (bps)
        "short_bps"             → short-end shock (bps)
        "long_bps"              → long-end shock (bps)
        "spread_bps"            → generic credit spread
        "ig_spread_bps"         → IG spread (bps)
        "hy_spread_bps"         → HY spread (bps)
        "sov_spread_bps"        → sovereign spread (bps)
        "krd_{tenor}"           → key rate DV01 shock (bps)
    Equity:
        "equity_shock_pct"      → global equity shock (%)
        "equity_sp500_pct"      → S&P 500 (%)
        "equity_eurostoxx_pct"  → Euro Stoxx (%)
        "equity_em_pct"         → EM equity (%)
        "sector_{sector}_pct"   → sector-level shock (%)
        "vol_shock_pp"          → equity vol shock (pp)
    FX:
        "{pair}_pct"            → e.g. "eur_usd_pct" (%)
        "vol_g10_pp"            → G10 FX vol (pp)
        "vol_em_pp"             → EM FX vol (pp)
    Commodity:
        "{commodity}_pct"       → e.g. "oil_wti_pct" (%)
        "oil_vol_pp"            → oil vol (pp)
        "gas_vol_pp"            → gas vol (pp)
        "metals_vol_pp"         → metals vol (pp)

The engine converts scenario dataclasses into this unified dict before
dispatching to positions.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import asdict
from typing import Any

from .position import Portfolio
from .pnl_attribution import PnLAttributor
from ..scenarios.historical_scenarios import RiskFactorShock, HISTORICAL_SCENARIOS
from ..scenarios.regulatory_scenarios import IRRBBShock, IRRBB_SHOCKS_BPS


# ─────────────────────────────────────────────────────────────────────────────
# Scenario → Shock Dict Converters
# ─────────────────────────────────────────────────────────────────────────────

def historical_to_shocks(shock: RiskFactorShock) -> dict[str, float]:
    """
    Convert a RiskFactorShock (historical scenario) to the unified shock dict.
    """
    s: dict[str, float] = {}

    # Interest rates  (field names: ir_parallel_bps, ir_short_bps, ir_long_bps)
    s["parallel_bps"]     = shock.ir_parallel_bps
    s["short_bps"]        = shock.ir_short_bps
    s["long_bps"]         = shock.ir_long_bps
    # Credit spreads (field names: spread_ig_bps, spread_hy_bps, spread_sovgov_bps)
    s["ig_spread_bps"]    = shock.spread_ig_bps
    s["hy_spread_bps"]    = shock.spread_hy_bps
    s["sov_spread_bps"]   = shock.spread_sovgov_bps
    s["spread_bps"]       = shock.spread_ig_bps   # default spread routing

    # FX (field names: fx_usd_eur, fx_usd_gbp, fx_usd_jpy, fx_em)
    s["eur_usd_pct"]      = shock.fx_usd_eur
    s["gbp_usd_pct"]      = shock.fx_usd_gbp
    s["usd_jpy_pct"]      = shock.fx_usd_jpy
    s["aud_usd_pct"]      = shock.fx_em * 0.7   # proxy: AUD tracks EM
    s["usd_brl_pct"]      = shock.fx_em
    s["usd_try_pct"]      = shock.fx_em * 1.5
    s["usd_cny_pct"]      = shock.fx_em * 0.4
    s["fx_shock_pct"]     = shock.fx_usd_eur   # fallback generic FX
    s["vol_g10_pp"]       = shock.vol_fx_pts    # FX vol pts
    s["vol_em_pp"]        = shock.vol_fx_pts + 5.0

    # Equity (field names: equity_global, equity_us, equity_europe, equity_em)
    s["equity_shock_pct"]      = shock.equity_global
    s["equity_sp500_pct"]      = shock.equity_us
    s["equity_eurostoxx_pct"]  = shock.equity_europe
    s["equity_em_pct"]         = shock.equity_em
    s["vol_shock_pp"]          = shock.vol_equity_pts
    # Sector proxies
    s["sector_financials_pct"] = shock.equity_global * 1.3
    s["sector_tech_pct"]       = shock.equity_global * 1.1
    s["sector_energy_pct"]     = shock.equity_global * 0.8 + shock.oil_wti * 0.2
    s["sector_utilities_pct"]  = shock.equity_global * 0.5

    # Commodities (field names: oil_wti, natural_gas, gold, metals)
    s["oil_wti_pct"]           = shock.oil_wti
    s["oil_brent_pct"]         = shock.oil_wti * 0.95   # Brent ~ WTI
    s["natural_gas_pct"]       = shock.natural_gas
    s["ttf_gas_pct"]           = shock.natural_gas * 1.2  # European premium
    s["gold_pct"]              = shock.gold
    s["silver_pct"]            = shock.gold * 1.5     # silver beta ~ 1.5
    s["copper_pct"]            = shock.metals
    s["aluminium_pct"]         = shock.metals * 0.8
    s["iron_ore_pct"]          = shock.metals * 0.9
    s["oil_vol_pp"]            = abs(shock.oil_wti) * 0.4   # approx
    s["gas_vol_pp"]            = abs(shock.natural_gas) * 0.3
    s["metals_vol_pp"]         = abs(shock.metals) * 0.3

    return s


def irrbb_to_shocks(shock: IRRBBShock) -> dict[str, float]:
    """
    Convert an IRRBB regulatory shock (rate-only) to unified shock dict.
    No equity/FX/commodity shocks.
    """
    currency = shock.currency if shock.currency in IRRBB_SHOCKS_BPS else "USD"
    short_bps, long_bps = IRRBB_SHOCKS_BPS[currency][shock.scenario]
    # Parallel approximation = midpoint of short and long
    parallel_bps = (short_bps + long_bps) / 2.0

    s: dict[str, float] = {}
    s["parallel_bps"]   = parallel_bps
    s["short_bps"]      = short_bps
    s["long_bps"]       = long_bps
    # Key rate DV01 shocks
    s["krd_2Y"]  = short_bps
    s["krd_10Y"] = long_bps
    # No shocks for equity / fx / commodity
    return s


def custom_shocks(**kwargs: float) -> dict[str, float]:
    """
    Build a custom shock dict from keyword arguments.

    Example
    -------
    >>> shocks = custom_shocks(parallel_bps=100, equity_shock_pct=-20, oil_wti_pct=-40)
    """
    return dict(kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Stress Engine
# ─────────────────────────────────────────────────────────────────────────────

class StressEngine:
    """
    Main stress testing orchestrator.

    Accepts a Portfolio and runs historical, regulatory, or custom scenarios.
    Produces full P&L attribution, portfolio loss distribution, and VaR metrics.

    Usage
    -----
    >>> engine = StressEngine(portfolio)
    >>> report = engine.run_historical_scenario("gfc_2008")
    >>> summary = engine.run_all_historical()
    >>> irrbb   = engine.run_irrbb_scenarios("EUR")
    """

    def __init__(self, portfolio: Portfolio):
        self.portfolio   = portfolio
        self.attributor  = PnLAttributor(portfolio)

    # ─── Historical Scenarios ──────────────────────────────────────────

    def run_historical_scenario(
        self, name: str, verbose: bool = True
    ) -> dict[str, Any]:
        """
        Run a named historical stress scenario.

        Parameters
        ----------
        name    : str  — key in HISTORICAL_SCENARIOS
        verbose : bool — include position-level detail in output

        Returns
        -------
        dict with keys:
            scenario_name, total_pnl, pct_mv,
            class_attribution (DataFrame),
            driver_attribution (Series),
            position_detail (DataFrame, if verbose)
        """
        if name not in HISTORICAL_SCENARIOS:
            raise KeyError(f"Unknown scenario: {name!r}. "
                           f"Available: {list(HISTORICAL_SCENARIOS.keys())}")
        sc     = HISTORICAL_SCENARIOS[name]
        shocks = historical_to_shocks(sc)

        total_pnl = self.portfolio.pnl_shock(shocks)
        total_mv  = self.portfolio.total_mv()

        result = {
            "scenario_name":    name,
            "scenario":         sc,
            "total_pnl":        total_pnl,
            "pct_mv":           total_pnl / total_mv * 100 if total_mv else 0.0,
            "class_attribution": self.attributor.class_attribution(shocks),
            "driver_attribution": self.attributor.driver_attribution(shocks),
        }
        if verbose:
            result["position_detail"] = self.attributor.full_attribution(shocks)

        return result

    def run_all_historical(self) -> pd.DataFrame:
        """
        Run all historical scenarios and return a summary DataFrame.

        Returns
        -------
        pd.DataFrame  with columns:
            Scenario, Total P&L, P&L (% MV),
            Rate, Spread, Equity, FX, Commodity, Vega, Residual
        """
        rows = []
        for name, sc in HISTORICAL_SCENARIOS.items():
            shocks = historical_to_shocks(sc)
            drivers = self.attributor.driver_attribution(shocks)
            total_mv = self.portfolio.total_mv()
            rows.append({
                "Scenario":        name,
                "Total P&L":       drivers["total"],
                "P&L (% MV)":      drivers["total"] / total_mv * 100 if total_mv else 0.0,
                "Rate Delta":      drivers.get("rate_delta", 0.0),
                "Convexity":       drivers.get("convexity", 0.0),
                "Credit Spread":   drivers.get("spread", 0.0),
                "Equity":          drivers.get("equity", 0.0),
                "FX":              drivers.get("fx", 0.0),
                "Commodity":       drivers.get("commodity", 0.0),
                "Vega":            drivers.get("vega", 0.0),
            })
        return pd.DataFrame(rows).sort_values("Total P&L")

    # ─── IRRBB Scenarios ────────────────────────────────────────────────

    def run_irrbb_scenarios(self, currency: str = "EUR") -> pd.DataFrame:
        """
        Run all 6 BCBS IRRBB supervisory scenarios for a given currency.

        Parameters
        ----------
        currency : str — "EUR", "USD", "GBP", or "JPY"

        Returns
        -------
        pd.DataFrame with scenario, EVE-proxy P&L, short/long shocks
        """
        irrbb_scenarios = ["parallel_up", "parallel_down",
                           "steepener", "flattener",
                           "short_up", "short_down"]

        rows = []
        for sc_name in irrbb_scenarios:
            shock = IRRBBShock(scenario=sc_name, currency=currency)
            shocks = irrbb_to_shocks(shock)
            total_pnl  = self.portfolio.pnl_shock(shocks)
            total_mv   = self.portfolio.total_mv()
            ccy        = currency if currency in IRRBB_SHOCKS_BPS else "USD"
            short_bps, long_bps = IRRBB_SHOCKS_BPS[ccy][sc_name]
            rows.append({
                "Scenario":     sc_name,
                "Currency":     currency,
                "Parallel bps": (short_bps + long_bps) / 2.0,
                "Short bps":    short_bps,
                "Long bps":     long_bps,
                "P&L (USD)":    total_pnl,
                "P&L (% MV)":   total_pnl / total_mv * 100 if total_mv else 0.0,
            })
        return pd.DataFrame(rows)

    # ─── Custom Scenarios ───────────────────────────────────────────────

    def run_custom_scenario(
        self, name: str, shocks: dict[str, float]
    ) -> dict[str, Any]:
        """
        Run a user-defined scenario.

        Parameters
        ----------
        name   : str             — label for the scenario
        shocks : dict[str,float] — shock dict (use custom_shocks helper)

        Returns
        -------
        dict with same structure as run_historical_scenario
        """
        total_pnl = self.portfolio.pnl_shock(shocks)
        total_mv  = self.portfolio.total_mv()

        return {
            "scenario_name":     name,
            "total_pnl":         total_pnl,
            "pct_mv":            total_pnl / total_mv * 100 if total_mv else 0.0,
            "class_attribution": self.attributor.class_attribution(shocks),
            "driver_attribution": self.attributor.driver_attribution(shocks),
            "position_detail":   self.attributor.full_attribution(shocks),
            "waterfall":         self.attributor.waterfall_chart_data(shocks),
        }

    # ─── Multi-Scenario Summary ─────────────────────────────────────────

    def scenario_matrix(
        self, named_shocks: dict[str, dict[str, float]]
    ) -> pd.DataFrame:
        """
        Run multiple custom scenarios and return total P&L matrix.

        Parameters
        ----------
        named_shocks : dict mapping scenario_name → shocks_dict

        Returns
        -------
        pd.DataFrame with scenarios as rows, risk drivers as columns
        """
        return self.attributor.scenario_comparison(named_shocks)

    # ─── Heatmap Data ───────────────────────────────────────────────────

    def two_factor_heatmap(
        self,
        factor1_name: str,
        factor1_values: list[float],
        factor2_name: str,
        factor2_values: list[float],
        base_shocks: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        Build a 2D heatmap of portfolio P&L as a function of two risk factors.

        Parameters
        ----------
        factor1_name   : str       — shock key (e.g. "parallel_bps")
        factor1_values : list[float] — range of values for factor 1
        factor2_name   : str       — shock key (e.g. "equity_shock_pct")
        factor2_values : list[float] — range of values for factor 2
        base_shocks    : dict      — optional baseline shocks

        Returns
        -------
        pd.DataFrame with factor1 as index, factor2 as columns, P&L as values
        """
        base = base_shocks.copy() if base_shocks else {}
        rows = []
        for v1 in factor1_values:
            row = {}
            for v2 in factor2_values:
                s = {**base, factor1_name: v1, factor2_name: v2}
                row[v2] = self.portfolio.pnl_shock(s)
            rows.append(row)
        df = pd.DataFrame(rows, index=factor1_values)
        df.index.name   = factor1_name
        df.columns.name = factor2_name
        return df
