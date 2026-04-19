"""
historical_scenarios.py — Historical Stress Scenarios
======================================================
Implements calibrated historical stress scenarios based on observed market
dislocations. Each scenario encodes shocks to key risk factors:
  - IR curve (parallel shift + shape changes in bps)
  - FX (spot devaluation in %)
  - Equity (index return in %)
  - Commodity (price change in %)
  - Credit spread (in bps)
  - Implied volatility (in vol points)

Scenarios implemented
---------------------
1. GFC 2008       — Lehman Brothers collapse (Sep 2008 – Mar 2009)
2. EUR Crisis 2011 — European sovereign debt crisis (Jul–Nov 2011)
3. COVID-19 2020  — Pandemic shock (Feb–Mar 2020)
4. Rate Hike 2022 — Fastest Fed/ECB hiking cycle since 1980s (Jan–Dec 2022)
5. Energy 2022    — European energy crisis, natural gas spike (Jun–Aug 2022)
6. SVB 2023       — US regional bank stress (Mar 2023)

References
----------
- BIS (2022), Interest rate risk in the banking book
- EBA (2023), EU-wide stress test adverse scenario
- BCBS (2019), Minimum capital requirements for market risk (FRTB)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class RiskFactorShock:
    """
    Represents a multi-factor shock to market risk factors.

    All shocks are expressed as changes from a base scenario:
      - IR shifts: basis points (bps), applied to the full curve
      - FX:        percentage change (negative = depreciation of domestic vs foreign)
      - Equity:    percentage total return (negative = drawdown)
      - Commodity: percentage change (negative = price decline)
      - Credit:    spread widening in bps
      - Vol:       implied vol increase in volatility points (absolute)
    """
    name: str
    description: str

    # ── Interest Rate shocks (bps) ────────────────────────────────────────────
    ir_parallel_bps: float = 0.0          # parallel shift of entire curve
    ir_short_bps:    float = 0.0          # additional shock to short end (<2Y)
    ir_long_bps:     float = 0.0          # additional shock to long end (>10Y)
    # ir_short + ir_parallel → short rate shock
    # ir_long  + ir_parallel → long rate shock

    # ── FX shocks (% change in spot, + = appreciation of foreign currency) ───
    fx_usd_eur: float = 0.0   # EUR/USD: + means USD weakens
    fx_usd_gbp: float = 0.0
    fx_usd_jpy: float = 0.0
    fx_em:      float = 0.0   # Generic EM FX depreciation (vs USD, negative=EM weakens)

    # ── Equity shocks (% return) ─────────────────────────────────────────────
    equity_global:   float = 0.0    # global equity (e.g. MSCI World)
    equity_us:       float = 0.0    # S&P 500
    equity_europe:   float = 0.0    # EuroStoxx 50
    equity_em:       float = 0.0    # MSCI EM

    # ── Commodity shocks (% change) ──────────────────────────────────────────
    oil_wti:         float = 0.0
    natural_gas:     float = 0.0
    gold:            float = 0.0
    metals:          float = 0.0    # copper, aluminium, etc.

    # ── Credit spread shocks (bps widening, positive = wider) ────────────────
    spread_ig_bps:   float = 0.0    # Investment grade corp spreads
    spread_hy_bps:   float = 0.0    # High yield corp spreads
    spread_sovgov_bps: float = 0.0  # Sovereign (peripheral EU, EM)

    # ── Volatility shocks (vol points absolute) ───────────────────────────────
    vol_equity_pts:  float = 0.0    # VIX equivalent increase
    vol_rates_pts:   float = 0.0    # Rate vol (swaption vol) increase
    vol_fx_pts:      float = 0.0    # FX implied vol increase

    # ── Metadata ─────────────────────────────────────────────────────────────
    horizon_days:    int   = 10     # stress horizon (trading days)
    severity: str = "severe"        # mild / moderate / severe / extreme
    source:   str = ""              # regulatory / historical / hypothetical

    def ir_short_total_bps(self) -> float:
        """Total short-end IR shock = parallel + short-specific."""
        return self.ir_parallel_bps + self.ir_short_bps

    def ir_long_total_bps(self) -> float:
        """Total long-end IR shock = parallel + long-specific."""
        return self.ir_parallel_bps + self.ir_long_bps

    def curve_shock_vector(self, tenors: np.ndarray) -> np.ndarray:
        """
        Interpolated curve shock (bps) for arbitrary tenor vector.

        Linear interpolation between short (<= 2Y) and long (>= 10Y) endpoints.
        Short-end shock: ir_parallel_bps + ir_short_bps
        Long-end shock:  ir_parallel_bps + ir_long_bps

        Parameters
        ----------
        tenors : np.ndarray  — tenors in years (e.g. [0.25, 0.5, 1, 2, 5, 10, 30])

        Returns
        -------
        np.ndarray — shock in bps for each tenor
        """
        short_shock = self.ir_parallel_bps + self.ir_short_bps
        long_shock  = self.ir_parallel_bps + self.ir_long_bps
        # Linear interpolation between 2Y and 10Y
        t = np.asarray(tenors, dtype=float)
        weight_long = np.clip((t - 2.0) / 8.0, 0.0, 1.0)
        return short_shock * (1 - weight_long) + long_shock * weight_long

    def summary(self) -> dict:
        """Return a flat dict of non-zero shocks for display."""
        fields_map = {
            "IR parallel (bps)":    self.ir_parallel_bps,
            "IR short add. (bps)":  self.ir_short_bps,
            "IR long add. (bps)":   self.ir_long_bps,
            "FX EUR/USD (%)":       self.fx_usd_eur,
            "FX EM (%)":            self.fx_em,
            "Equity global (%)":    self.equity_global,
            "Equity US (%)":        self.equity_us,
            "Equity EU (%)":        self.equity_europe,
            "Equity EM (%)":        self.equity_em,
            "Oil WTI (%)":          self.oil_wti,
            "Natural Gas (%)":      self.natural_gas,
            "Gold (%)":             self.gold,
            "Spread IG (bps)":      self.spread_ig_bps,
            "Spread HY (bps)":      self.spread_hy_bps,
            "Spread Sov (bps)":     self.spread_sovgov_bps,
            "Vol Equity (pts)":     self.vol_equity_pts,
            "Vol Rates (pts)":      self.vol_rates_pts,
        }
        return {k: v for k, v in fields_map.items() if v != 0.0}


# ─────────────────────────────────────────────────────────────────────────────
# Historical scenario catalogue
# ─────────────────────────────────────────────────────────────────────────────

def gfc_2008() -> RiskFactorShock:
    """
    Global Financial Crisis (Sep 2008 – Mar 2009).

    Lehman Brothers filed for bankruptcy on 15 Sep 2008.
    Equity markets fell ~50%, credit spreads exploded, rates rallied
    (flight to quality), USD strengthened, oil collapsed.

    Calibration sources: Bloomberg historical returns, BIS Working Paper 452.
    """
    return RiskFactorShock(
        name="GFC 2008",
        description="Lehman collapse — equity -50%, IG spreads +500bps, oil -70%",
        ir_parallel_bps=-150.0,   # rates rallied (flight to quality)
        ir_short_bps=-50.0,       # Fed cut short rates aggressively
        ir_long_bps=+30.0,        # long end partially offset by risk premium
        fx_usd_eur=-10.0,         # USD strengthened vs EUR
        fx_usd_jpy=-15.0,         # JPY strengthened (unwinding carry)
        fx_em=-20.0,              # EM FX sold off
        equity_global=-50.0,
        equity_us=-56.0,          # S&P 500 peak-to-trough Oct 2007 – Mar 2009
        equity_europe=-60.0,
        equity_em=-65.0,
        oil_wti=-70.0,            # WTI from $147 to $32
        gold=+25.0,               # gold outperformed
        metals=-40.0,
        spread_ig_bps=+500.0,
        spread_hy_bps=+1800.0,
        spread_sovgov_bps=+100.0,
        vol_equity_pts=+60.0,     # VIX peaked at 80
        vol_rates_pts=+30.0,
        vol_fx_pts=+15.0,
        horizon_days=126,         # 6-month window
        severity="extreme",
        source="historical",
    )


def eur_sovereign_crisis_2011() -> RiskFactorShock:
    """
    European Sovereign Debt Crisis (Jul – Nov 2011).

    Italian/Spanish 10Y yields hit 7%, EUR/USD fell sharply,
    European banks sold off. ECB eventually intervened with
    Draghi's "whatever it takes" in July 2012.
    """
    return RiskFactorShock(
        name="EUR Sovereign Crisis 2011",
        description="European sovereign stress — peripheral spreads +400bps, EUR -10%",
        ir_parallel_bps=+50.0,   # peripheral rates rose sharply
        ir_short_bps=-30.0,      # core EU/US short rates fell
        ir_long_bps=+150.0,      # peripheral 10Y spiked (Italy, Spain)
        fx_usd_eur=-10.0,        # EUR weakened vs USD
        fx_em=-8.0,
        equity_global=-25.0,
        equity_us=-20.0,
        equity_europe=-35.0,     # European banks hit hardest
        equity_em=-20.0,
        oil_wti=-20.0,
        spread_ig_bps=+200.0,
        spread_hy_bps=+600.0,
        spread_sovgov_bps=+400.0,  # Italy/Spain 10Y vs Bund
        vol_equity_pts=+30.0,
        vol_rates_pts=+20.0,
        horizon_days=63,
        severity="severe",
        source="historical",
    )


def covid_2020() -> RiskFactorShock:
    """
    COVID-19 Market Shock (Feb 19 – Mar 23, 2020).

    Fastest 30% drawdown in S&P history (23 trading days).
    Rates fell as central banks cut to zero, then partially reversed.
    Oil collapsed on demand destruction + Saudi/Russia price war.
    VIX hit 82 (highest since GFC).
    """
    return RiskFactorShock(
        name="COVID-19 2020",
        description="Pandemic shock — equities -34%, VIX 82, oil -70%, rates to zero",
        ir_parallel_bps=-100.0,  # Fed emergency cut to 0-0.25%
        ir_short_bps=-100.0,     # short end collapsed
        ir_long_bps=-30.0,       # long end less affected (term premium spike)
        fx_usd_eur=+5.0,         # initial USD strength, then reversal
        fx_em=-15.0,             # EM currencies sold off
        equity_global=-33.0,
        equity_us=-34.0,         # S&P 500: Feb 19 – Mar 23 2020
        equity_europe=-38.0,
        equity_em=-32.0,
        oil_wti=-70.0,           # WTI briefly negative in April 2020
        natural_gas=-30.0,
        gold=+5.0,               # gold initially sold (liquidity), then rallied
        metals=-20.0,
        spread_ig_bps=+300.0,
        spread_hy_bps=+900.0,
        spread_sovgov_bps=+150.0,
        vol_equity_pts=+60.0,    # VIX from 14 to 82
        vol_rates_pts=+25.0,
        vol_fx_pts=+12.0,
        horizon_days=25,
        severity="extreme",
        source="historical",
    )


def rate_hike_2022() -> RiskFactorShock:
    """
    Inflation & Rate Hike Cycle 2022 (Jan – Dec 2022).

    Fastest Fed hiking cycle since 1981: +425bps in 12 months.
    ECB from -0.50% to +2.50%. Worst bond year since 1928.
    Global equities -20%, EM debt collapsed.
    """
    return RiskFactorShock(
        name="Rate Hike 2022",
        description="Fastest rate hike cycle — US 2Y +370bps, US 10Y +236bps, equities -20%",
        ir_parallel_bps=+200.0,  # average curve lift
        ir_short_bps=+170.0,     # short end led by policy: 2Y total +370bps
        ir_long_bps=+36.0,       # 10Y less: total +236bps
        fx_usd_eur=+15.0,        # USD strengthened sharply (DXY +15%)
        fx_usd_jpy=+25.0,        # JPY weakened dramatically (BOJ divergence)
        fx_em=-10.0,             # EM mixed, commodity exporters outperformed
        equity_global=-20.0,
        equity_us=-19.0,         # S&P 500 total return -18.1% in 2022
        equity_europe=-15.0,     # EUR weakness offset local equity losses
        equity_em=-22.0,
        oil_wti=+40.0,           # oil rallied on Russia/Ukraine supply shock
        natural_gas=+100.0,      # EU gas prices 5× in first half
        gold=-2.0,               # gold flat despite inflation (dollar strength)
        metals=-15.0,
        spread_ig_bps=+150.0,
        spread_hy_bps=+400.0,
        spread_sovgov_bps=+150.0,
        vol_equity_pts=+15.0,    # VIX elevated but not extreme (~35)
        vol_rates_pts=+40.0,     # rate vol very high (swaption vols spiked)
        horizon_days=252,
        severity="severe",
        source="historical",
    )


def energy_crisis_2022() -> RiskFactorShock:
    """
    European Energy Crisis (Jun – Aug 2022).

    Russia curtailed gas flows via Nord Stream. EU natural gas prices
    hit record 10× historical average. Energy-intensive industries at risk.
    Electricity prices in Germany hit EUR 1000/MWh (vs EUR 50 normal).
    """
    return RiskFactorShock(
        name="Energy Crisis 2022",
        description="EU gas crisis — natural gas +500%, electricity spike, EUR -8%",
        ir_parallel_bps=+50.0,   # ECB hiking through the energy shock
        ir_short_bps=+100.0,
        ir_long_bps=-20.0,       # long rates fell on recession fears
        fx_usd_eur=-8.0,         # EUR fell to parity with USD
        fx_em=-5.0,
        equity_global=-15.0,
        equity_europe=-20.0,     # European equities hit hardest
        equity_us=-10.0,
        equity_em=-8.0,
        oil_wti=+20.0,           # oil elevated but below peak
        natural_gas=+500.0,      # EU TTF: from EUR 80 to EUR 340/MWh (peak)
        gold=+3.0,
        metals=-10.0,            # industrial metals fell on recession
        spread_ig_bps=+100.0,
        spread_hy_bps=+300.0,
        spread_sovgov_bps=+80.0,
        vol_equity_pts=+10.0,
        vol_rates_pts=+20.0,
        horizon_days=63,
        severity="severe",
        source="historical",
    )


def svb_2023() -> RiskFactorShock:
    """
    Silicon Valley Bank & Regional Bank Stress (Mar 2023).

    SVB failed due to duration mismatch: held long-duration HTM bonds
    funded by uninsured deposits that fled. Triggered broader regional
    bank stress (Signature Bank, First Republic). Credit Suisse acquired.
    """
    return RiskFactorShock(
        name="SVB 2023",
        description="US regional bank stress — banking equity -30%, rates rallied -60bps",
        ir_parallel_bps=-60.0,   # rates rallied sharply (flight to quality)
        ir_short_bps=-80.0,      # short end most affected (pricing Fed cuts)
        ir_long_bps=-30.0,
        fx_usd_eur=+3.0,         # mild EUR strengthening
        equity_global=-8.0,
        equity_us=-5.0,
        equity_europe=-10.0,     # Credit Suisse impact on EU banks
        equity_em=-6.0,
        spread_ig_bps=+80.0,
        spread_hy_bps=+200.0,
        spread_sovgov_bps=+30.0,
        vol_equity_pts=+15.0,
        vol_rates_pts=+25.0,
        horizon_days=15,
        severity="moderate",
        source="historical",
    )


# ─── Catalogue ───────────────────────────────────────────────────────────────

HISTORICAL_SCENARIOS: dict[str, RiskFactorShock] = {
    "gfc_2008":             gfc_2008(),
    "eur_crisis_2011":      eur_sovereign_crisis_2011(),
    "covid_2020":           covid_2020(),
    "rate_hike_2022":       rate_hike_2022(),
    "energy_crisis_2022":   energy_crisis_2022(),
    "svb_2023":             svb_2023(),
}


def get_scenario(name: str) -> RiskFactorShock:
    """Retrieve a historical scenario by key."""
    if name not in HISTORICAL_SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {list(HISTORICAL_SCENARIOS)}")
    return HISTORICAL_SCENARIOS[name]


def list_scenarios() -> list[str]:
    return list(HISTORICAL_SCENARIOS.keys())
