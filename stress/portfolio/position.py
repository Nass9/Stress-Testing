"""
position.py — Multi-Asset Position Representation
===================================================
Unified position model for stress testing across asset classes:

  - Fixed Income (bonds, IRS, inflation-linked)
  - Equity (stocks, indices, sectors)
  - FX (spot, forward, option)
  - Commodity (futures, physical)
  - Credit (CDS, bonds spread)

All positions expose:
    - market_value()     → current MtM in USD
    - risk_sensitivities() → dict of first/second order Greeks
    - asset_class        → string tag for routing to correct stress module
    - pnl_shock()        → P&L given a dict of risk factor shocks
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal, Any


AssetClass = Literal["fixed_income", "equity", "fx", "commodity", "credit", "multi"]


# ─────────────────────────────────────────────────────────────────────────────
# Base Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BasePosition:
    """Abstract base for all positions."""
    name:        str
    asset_class: AssetClass
    book:        str  = "trading"   # "trading" or "banking"
    currency:    str  = "USD"
    counterparty: str = "market"

    def market_value(self) -> float:
        raise NotImplementedError

    def risk_sensitivities(self) -> dict[str, float]:
        raise NotImplementedError

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Fixed Income Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FixedIncomePosition(BasePosition):
    """
    Fixed income position: bond, IRS, or structured rate product.

    Risk sensitivities:
        dv01_usd    : USD P&L per 1bp parallel shift (negative for long bond)
        cs01_usd    : USD P&L per 1bp spread widening
        duration    : modified duration (years)
        convexity   : convexity (years²)
        key_rate_dv01 : dict {tenor: dv01_usd} for key rate durations

    Shock keys expected:
        "parallel_bps" : parallel rate shock in bps
        "short_bps"    : short-rate shock
        "long_bps"     : long-rate shock
        "spread_bps"   : credit spread shock
    """
    asset_class: AssetClass = "fixed_income"
    mv_usd:         float = 0.0         # current market value (USD)
    dv01_usd:       float = 0.0         # USD per 1bp (negative = rate sensitivity)
    cs01_usd:       float = 0.0         # credit spread sensitivity
    convexity_usd:  float = 0.0         # USD per (100bps)² / 2
    key_rate_dv01:  dict[str, float] = field(default_factory=dict)
    # key rate tenors: {"2Y": dv01, "5Y": dv01, "10Y": dv01, ...}

    def market_value(self) -> float:
        return self.mv_usd

    def risk_sensitivities(self) -> dict[str, float]:
        return {
            "dv01_usd":      self.dv01_usd,
            "cs01_usd":      self.cs01_usd,
            "convexity_usd": self.convexity_usd,
            **{f"krd_{k}": v for k, v in self.key_rate_dv01.items()},
        }

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        """
        P&L approximation (delta-convexity):
            ΔPV = dv01 × Δr_bps + ½ × convexity_usd × (Δr_bps/100)²
                + cs01 × Δspread_bps + key_rate contributions
        """
        parallel  = shocks.get("parallel_bps", 0.0)
        spread    = shocks.get("spread_bps",   0.0)

        # Key rate P&L: use key-rate DV01s if provided, else parallel
        if self.key_rate_dv01:
            kr_pnl = 0.0
            for tenor, krd in self.key_rate_dv01.items():
                kr_shock = shocks.get(f"krd_{tenor}", parallel)  # fallback to parallel
                kr_pnl  += krd * kr_shock
            delta_pnl = kr_pnl
        else:
            delta_pnl = self.dv01_usd * parallel

        gamma_pnl  = 0.5 * self.convexity_usd * (parallel / 100.0) ** 2
        spread_pnl = self.cs01_usd * spread

        return delta_pnl + gamma_pnl + spread_pnl


# ─────────────────────────────────────────────────────────────────────────────
# Equity Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EquityPosition(BasePosition):
    """
    Equity position: stock, index, sector ETF, or equity option.

    Shock keys expected:
        "equity_shock_pct" : global equity shock (%)
        "sector_shock_pct" : sector-specific shock (%)
        "vol_shock_pp"     : implied vol change (pp)
    """
    asset_class: AssetClass = "equity"
    mv_usd:      float = 0.0    # market value
    delta:       float = 1.0    # 1.0 for stock, <1 for option
    gamma_usd:   float = 0.0    # USD per (1% move)²
    vega_usd:    float = 0.0    # USD per 1 vol point
    index:       str   = "sp500"
    sector:      str   = "diversified"

    def market_value(self) -> float:
        return self.mv_usd

    def risk_sensitivities(self) -> dict[str, float]:
        return {
            "delta":     self.delta,
            "gamma_usd": self.gamma_usd,
            "vega_usd":  self.vega_usd,
        }

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        shock_pct = shocks.get(
            f"equity_{self.index}_pct",
            shocks.get("equity_shock_pct", 0.0)
        )
        sector_pct = shocks.get(f"sector_{self.sector}_pct", 0.0)
        # blend: 60% index, 40% sector
        blended_pct = 0.6 * shock_pct + 0.4 * sector_pct if sector_pct else shock_pct
        vol_shock  = shocks.get("vol_shock_pp", 0.0)

        delta_pnl = self.delta * self.mv_usd * blended_pct / 100.0
        gamma_pnl = 0.5 * self.gamma_usd * blended_pct ** 2
        vega_pnl  = self.vega_usd * vol_shock
        return delta_pnl + gamma_pnl + vega_pnl


# ─────────────────────────────────────────────────────────────────────────────
# FX Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FXPosition(BasePosition):
    """
    FX position: spot, forward, or option.

    Shock keys expected:
        "<pair>_pct"  : FX pair spot shock (%)
        "vol_g10_pp"  : G10 vol shock (pp)
        "vol_em_pp"   : EM vol shock (pp)
    """
    asset_class: AssetClass = "fx"
    pair:        str   = "eur_usd"
    notional_usd: float = 0.0
    delta:        float = 1.0    # 1.0 spot, DF(T) forward, <1 option
    gamma_usd:    float = 0.0
    vega_usd:     float = 0.0
    is_em:        bool  = False

    def market_value(self) -> float:
        return self.notional_usd * self.delta

    def risk_sensitivities(self) -> dict[str, float]:
        return {
            "delta":      self.delta,
            "notional":   self.notional_usd,
            "gamma_usd":  self.gamma_usd,
            "vega_usd":   self.vega_usd,
        }

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        shock_pct = shocks.get(f"{self.pair}_pct", shocks.get("fx_shock_pct", 0.0))
        vol_key   = "vol_em_pp" if self.is_em else "vol_g10_pp"
        vol_shock = shocks.get(vol_key, 0.0)

        delta_pnl = self.delta * self.notional_usd * shock_pct / 100.0
        gamma_pnl = 0.5 * self.gamma_usd * shock_pct ** 2
        vega_pnl  = self.vega_usd * vol_shock
        return delta_pnl + gamma_pnl + vega_pnl


# ─────────────────────────────────────────────────────────────────────────────
# Commodity Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CommodityPos(BasePosition):
    """
    Commodity position: futures, option, or physical.

    Shock keys expected:
        "<commodity>_pct" : spot shock for the commodity (%)
        "oil_vol_pp"      : oil vol shock
        "gas_vol_pp"      : gas vol shock
        "metals_vol_pp"   : metals vol shock
    """
    asset_class:  AssetClass = "commodity"
    commodity:    str   = "oil_wti"
    notional_usd: float = 0.0
    delta:        float = 1.0
    gamma_usd:    float = 0.0
    vega_usd:     float = 0.0
    maturity:     float = 0.25   # years

    def market_value(self) -> float:
        return self.notional_usd

    def risk_sensitivities(self) -> dict[str, float]:
        return {
            "delta":     self.delta,
            "notional":  self.notional_usd,
            "gamma_usd": self.gamma_usd,
            "vega_usd":  self.vega_usd,
        }

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        shock_pct = shocks.get(f"{self.commodity}_pct", 0.0)
        energy_set  = {"oil_wti", "oil_brent", "natural_gas", "ttf_gas", "coal"}
        metals_set  = {"gold", "silver", "copper", "aluminium", "iron_ore", "nickel"}
        if self.commodity in energy_set:
            vol_shock = shocks.get("oil_vol_pp" if "oil" in self.commodity or "coal" in self.commodity
                                   else "gas_vol_pp", 0.0)
        elif self.commodity in metals_set:
            vol_shock = shocks.get("metals_vol_pp", 0.0)
        else:
            vol_shock = 0.0

        delta_pnl = self.delta * self.notional_usd * shock_pct / 100.0
        gamma_pnl = 0.5 * self.gamma_usd * shock_pct ** 2
        vega_pnl  = self.vega_usd * vol_shock
        return delta_pnl + gamma_pnl + vega_pnl


# ─────────────────────────────────────────────────────────────────────────────
# Credit Position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CreditPosition(BasePosition):
    """
    Credit position: CDS, bond spread, credit index.

    Shock keys expected:
        "ig_spread_bps"  : IG spread widening (bps)
        "hy_spread_bps"  : HY spread widening (bps)
        "sov_spread_bps" : Sovereign spread widening (bps)
    """
    asset_class: AssetClass = "credit"
    mv_usd:      float = 0.0
    cs01_usd:    float = 0.0    # USD per 1bp spread
    rating:      str   = "IG"   # IG, HY, SOV
    tenor:       float = 5.0    # years

    def market_value(self) -> float:
        return self.mv_usd

    def risk_sensitivities(self) -> dict[str, float]:
        return {"cs01_usd": self.cs01_usd, "rating": self.rating, "tenor": self.tenor}

    def pnl_shock(self, shocks: dict[str, float]) -> float:
        if self.rating == "HY":
            spread_bps = shocks.get("hy_spread_bps", 0.0)
        elif self.rating in {"SOV", "GOV"}:
            spread_bps = shocks.get("sov_spread_bps", 0.0)
        else:   # IG default
            spread_bps = shocks.get("ig_spread_bps", 0.0)

        return self.cs01_usd * spread_bps


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio Container
# ─────────────────────────────────────────────────────────────────────────────

Position = BasePosition | FixedIncomePosition | EquityPosition | FXPosition | CommodityPos | CreditPosition


class Portfolio:
    """
    Container for a multi-asset portfolio.

    Provides:
        - Total market value
        - Risk summary (by asset class)
        - P&L given a shock dict (routes to each position's pnl_shock)
    """

    def __init__(self, positions: list[Position], name: str = "Portfolio"):
        self.positions = positions
        self.name      = name

    # ------------------------------------------------------------------
    def total_mv(self) -> float:
        return sum(p.market_value() for p in self.positions)

    def mv_by_class(self) -> pd.DataFrame:
        rows = []
        for p in self.positions:
            rows.append({
                "name":        p.name,
                "asset_class": p.asset_class,
                "book":        p.book,
                "currency":    p.currency,
                "mv_usd":      p.market_value(),
            })
        df = pd.DataFrame(rows)
        return df.groupby("asset_class")["mv_usd"].sum().reset_index()

    # ------------------------------------------------------------------
    def pnl_shock(self, shocks: dict[str, float]) -> float:
        """Total P&L for the portfolio given a shock dict."""
        return sum(p.pnl_shock(shocks) for p in self.positions)

    def pnl_detail(self, shocks: dict[str, float]) -> pd.DataFrame:
        """Itemised P&L per position."""
        rows = []
        for p in self.positions:
            pnl = p.pnl_shock(shocks)
            rows.append({
                "name":        p.name,
                "asset_class": p.asset_class,
                "book":        p.book,
                "mv_usd":      p.market_value(),
                "pnl_usd":     pnl,
                "pnl_pct_mv":  pnl / p.market_value() * 100 if p.market_value() != 0 else np.nan,
            })
        return pd.DataFrame(rows).sort_values("pnl_usd")

    # ------------------------------------------------------------------
    def risk_summary(self) -> pd.DataFrame:
        """Aggregate risk sensitivities by asset class."""
        rows = []
        for p in self.positions:
            s = p.risk_sensitivities()
            rows.append({"name": p.name, "asset_class": p.asset_class, **s})
        return pd.DataFrame(rows)

    def position_count(self) -> int:
        return len(self.positions)

    def positions_by_class(self) -> dict[str, list[Position]]:
        out: dict[str, list] = {}
        for p in self.positions:
            out.setdefault(p.asset_class, []).append(p)
        return out
