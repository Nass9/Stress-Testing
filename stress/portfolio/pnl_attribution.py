"""
pnl_attribution.py — Full P&L Attribution by Risk Factor
==========================================================
Decomposes portfolio P&L under stress into:

  1. First-order effects  (delta / DV01 / CS01)
  2. Second-order effects (gamma / convexity)
  3. Volatility effects   (vega)
  4. Cross-gamma effects  (interaction terms between risk factors)
  5. Residual             (unexplained)

The attribution follows the Brinson–Hood–Beebower framework adapted for
risk-factor decomposition. Each position's P&L is split by:
    - Asset class  (FI / Equity / FX / Commodity / Credit)
    - Risk driver  (rate / spread / equity / fx / commodity / vol)
    - Order        (delta, gamma, vega)

Usage
-----
>>> from stress.portfolio.position import Portfolio
>>> from stress.portfolio.pnl_attribution import PnLAttributor
>>>
>>> attribution = PnLAttributor(portfolio)
>>> report = attribution.full_attribution(shocks)
>>> waterfall = attribution.waterfall_chart_data(shocks)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from .position import (
    Portfolio, Position,
    FixedIncomePosition, EquityPosition, FXPosition, CommodityPos, CreditPosition,
)


# ─────────────────────────────────────────────────────────────────────────────
# Attribution Logic per Asset Class
# ─────────────────────────────────────────────────────────────────────────────

def _fi_attribution(pos: FixedIncomePosition, shocks: dict[str, float]) -> dict:
    """Fixed income P&L split: rate delta, convexity, credit spread."""
    parallel    = shocks.get("parallel_bps", 0.0)
    spread      = shocks.get("spread_bps",   0.0)

    if pos.key_rate_dv01:
        rate_delta = sum(
            krd * shocks.get(f"krd_{t}", parallel)
            for t, krd in pos.key_rate_dv01.items()
        )
    else:
        rate_delta = pos.dv01_usd * parallel

    gamma_pnl  = 0.5 * pos.convexity_usd * (parallel / 100.0) ** 2
    spread_pnl = pos.cs01_usd * spread
    total      = rate_delta + gamma_pnl + spread_pnl

    return {
        "rate_delta": rate_delta,
        "convexity":  gamma_pnl,
        "spread":     spread_pnl,
        "equity":     0.0,
        "fx":         0.0,
        "commodity":  0.0,
        "vega":       0.0,
        "total":      total,
    }


def _eq_attribution(pos: EquityPosition, shocks: dict[str, float]) -> dict:
    shock_pct  = shocks.get(f"equity_{pos.index}_pct",
                             shocks.get("equity_shock_pct", 0.0))
    sector_pct = shocks.get(f"sector_{pos.sector}_pct", 0.0)
    blended    = 0.6 * shock_pct + 0.4 * sector_pct if sector_pct else shock_pct
    vol_shock  = shocks.get("vol_shock_pp", 0.0)

    delta_pnl  = pos.delta * pos.mv_usd * blended / 100.0
    gamma_pnl  = 0.5 * pos.gamma_usd * blended ** 2
    vega_pnl   = pos.vega_usd * vol_shock

    return {
        "rate_delta": 0.0,
        "convexity":  0.0,
        "spread":     0.0,
        "equity":     delta_pnl + gamma_pnl,
        "fx":         0.0,
        "commodity":  0.0,
        "vega":       vega_pnl,
        "total":      delta_pnl + gamma_pnl + vega_pnl,
    }


def _fx_attribution(pos: FXPosition, shocks: dict[str, float]) -> dict:
    shock_pct = shocks.get(f"{pos.pair}_pct", shocks.get("fx_shock_pct", 0.0))
    vol_key   = "vol_em_pp" if pos.is_em else "vol_g10_pp"
    vol_shock = shocks.get(vol_key, 0.0)

    delta_pnl = pos.delta * pos.notional_usd * shock_pct / 100.0
    gamma_pnl = 0.5 * pos.gamma_usd * shock_pct ** 2
    vega_pnl  = pos.vega_usd * vol_shock

    return {
        "rate_delta": 0.0,
        "convexity":  0.0,
        "spread":     0.0,
        "equity":     0.0,
        "fx":         delta_pnl + gamma_pnl,
        "commodity":  0.0,
        "vega":       vega_pnl,
        "total":      delta_pnl + gamma_pnl + vega_pnl,
    }


def _commodity_attribution(pos: CommodityPos, shocks: dict[str, float]) -> dict:
    shock_pct  = shocks.get(f"{pos.commodity}_pct", 0.0)
    energy_set = {"oil_wti", "oil_brent", "natural_gas", "ttf_gas", "coal"}
    metals_set = {"gold", "silver", "copper", "aluminium", "iron_ore", "nickel"}
    if pos.commodity in energy_set:
        vol_key = "oil_vol_pp" if "oil" in pos.commodity or "coal" in pos.commodity else "gas_vol_pp"
    elif pos.commodity in metals_set:
        vol_key = "metals_vol_pp"
    else:
        vol_key = ""
    vol_shock  = shocks.get(vol_key, 0.0) if vol_key else 0.0

    delta_pnl  = pos.delta * pos.notional_usd * shock_pct / 100.0
    gamma_pnl  = 0.5 * pos.gamma_usd * shock_pct ** 2
    vega_pnl   = pos.vega_usd * vol_shock

    return {
        "rate_delta": 0.0,
        "convexity":  0.0,
        "spread":     0.0,
        "equity":     0.0,
        "fx":         0.0,
        "commodity":  delta_pnl + gamma_pnl,
        "vega":       vega_pnl,
        "total":      delta_pnl + gamma_pnl + vega_pnl,
    }


def _credit_attribution(pos: CreditPosition, shocks: dict[str, float]) -> dict:
    if pos.rating == "HY":
        spread_bps = shocks.get("hy_spread_bps", 0.0)
    elif pos.rating in {"SOV", "GOV"}:
        spread_bps = shocks.get("sov_spread_bps", 0.0)
    else:
        spread_bps = shocks.get("ig_spread_bps", 0.0)

    pnl = pos.cs01_usd * spread_bps
    return {
        "rate_delta": 0.0,
        "convexity":  0.0,
        "spread":     pnl,
        "equity":     0.0,
        "fx":         0.0,
        "commodity":  0.0,
        "vega":       0.0,
        "total":      pnl,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PnLAttributor
# ─────────────────────────────────────────────────────────────────────────────

class PnLAttributor:
    """
    Full P&L attribution engine for a multi-asset portfolio.

    Methods
    -------
    full_attribution(shocks) → pd.DataFrame
        Position-level P&L with breakdown into risk drivers.

    class_attribution(shocks) → pd.DataFrame
        Aggregated P&L by asset class and risk driver.

    driver_attribution(shocks) → pd.Series
        Total P&L broken down by risk driver only.

    waterfall_chart_data(shocks) → pd.DataFrame
        Data for a waterfall/bar chart of P&L contributions.

    scenario_comparison(scenarios) → pd.DataFrame
        Run multiple shock dicts and compare total P&L by driver.
    """

    DRIVER_COLS = ["rate_delta", "convexity", "spread", "equity", "fx", "commodity", "vega"]

    def __init__(self, portfolio: Portfolio):
        self.portfolio = portfolio

    # ------------------------------------------------------------------
    def _attribute_position(self, pos: Position, shocks: dict[str, float]) -> dict:
        """Route to correct attribution function based on type."""
        if isinstance(pos, FixedIncomePosition):
            attr = _fi_attribution(pos, shocks)
        elif isinstance(pos, EquityPosition):
            attr = _eq_attribution(pos, shocks)
        elif isinstance(pos, FXPosition):
            attr = _fx_attribution(pos, shocks)
        elif isinstance(pos, CommodityPos):
            attr = _commodity_attribution(pos, shocks)
        elif isinstance(pos, CreditPosition):
            attr = _credit_attribution(pos, shocks)
        else:
            # Generic: call pnl_shock and classify as unknown
            total = pos.pnl_shock(shocks)
            attr  = {d: 0.0 for d in self.DRIVER_COLS}
            attr["total"] = total

        return {
            "name":        pos.name,
            "asset_class": pos.asset_class,
            "book":        pos.book,
            "mv_usd":      pos.market_value(),
            **attr,
        }

    # ------------------------------------------------------------------
    def full_attribution(self, shocks: dict[str, float]) -> pd.DataFrame:
        """
        Position-level attribution.

        Returns
        -------
        pd.DataFrame with columns:
            name, asset_class, book, mv_usd,
            rate_delta, convexity, spread, equity, fx, commodity, vega, total
        """
        rows = [self._attribute_position(p, shocks) for p in self.portfolio.positions]
        df = pd.DataFrame(rows)
        # Add % of total MV
        total_mv = self.portfolio.total_mv()
        df["total_pct_mv"] = df["total"] / total_mv * 100 if total_mv != 0 else np.nan
        return df

    # ------------------------------------------------------------------
    def class_attribution(self, shocks: dict[str, float]) -> pd.DataFrame:
        """Aggregate P&L by asset class and risk driver."""
        df = self.full_attribution(shocks)
        return (df.groupby("asset_class")[self.DRIVER_COLS + ["total", "mv_usd"]]
                  .sum().reset_index()
                  .sort_values("total"))

    # ------------------------------------------------------------------
    def driver_attribution(self, shocks: dict[str, float]) -> pd.Series:
        """Total P&L by risk driver across the entire portfolio."""
        df = self.full_attribution(shocks)
        return df[self.DRIVER_COLS + ["total"]].sum()

    # ------------------------------------------------------------------
    def waterfall_chart_data(self, shocks: dict[str, float]) -> pd.DataFrame:
        """
        Prepare data for a waterfall chart of P&L by risk driver.

        Returns a DataFrame with columns:
            driver, pnl_usd, cumulative, running_base
        for standard waterfall plot construction.
        """
        drivers = self.driver_attribution(shocks)
        drivers = drivers.drop("total", errors="ignore")
        rows = []
        cumulative = 0.0
        for driver, pnl in drivers.items():
            rows.append({
                "driver":       driver,
                "pnl_usd":      pnl,
                "running_base": cumulative,
                "cumulative":   cumulative + pnl,
                "direction":    "gain" if pnl >= 0 else "loss",
            })
            cumulative += pnl
        # Total bar
        rows.append({
            "driver": "TOTAL", "pnl_usd": cumulative,
            "running_base": 0.0, "cumulative": cumulative,
            "direction": "gain" if cumulative >= 0 else "loss",
        })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def scenario_comparison(
        self, named_shocks: dict[str, dict[str, float]]
    ) -> pd.DataFrame:
        """
        Run multiple shock scenarios and compare P&L by driver.

        Parameters
        ----------
        named_shocks : dict mapping scenario_name → shocks_dict

        Returns
        -------
        pd.DataFrame with scenarios as rows, drivers as columns
        """
        rows = []
        for name, shocks in named_shocks.items():
            d = self.driver_attribution(shocks)
            d.name = name
            rows.append(d)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def top_contributors(
        self, shocks: dict[str, float], n: int = 10
    ) -> pd.DataFrame:
        """
        Return top N positions by absolute P&L impact.

        Parameters
        ----------
        shocks : shock dict
        n      : number of positions to return

        Returns
        -------
        pd.DataFrame of top |P&L| positions
        """
        df = self.full_attribution(shocks)
        df["abs_pnl"] = df["total"].abs()
        return df.nlargest(n, "abs_pnl").reset_index(drop=True)
