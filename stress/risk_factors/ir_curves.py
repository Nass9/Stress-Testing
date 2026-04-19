"""
ir_curves.py — Interest Rate Curve Modelling and Stress
========================================================
Implements yield curve representation and stress analytics:

  - Nelson-Siegel parametric curve (3 factors: level, slope, curvature)
  - Parallel shift, steepening, flattening, twist, butterfly shocks
  - DV01 / Duration / Convexity for bond-like instruments
  - EVE (Economic Value of Equity) and NII under rate shocks

The Nelson-Siegel model (1987) represents the yield curve as:
    y(τ) = β₀ + β₁ × (1-e^{-τ/λ})/(τ/λ) + β₂ × [(1-e^{-τ/λ})/(τ/λ) - e^{-τ/λ}]

where:
  β₀ = long-run level
  β₁ = slope (short minus long rate, negative = normal curve)
  β₂ = curvature (hump factor)
  λ  = decay parameter (controls hump location, typically 1-3 years)

References
----------
- Nelson, C.R. & Siegel, A.F. (1987), "Parsimonious Modeling of Yield Curves"
- BIS (2005), "Zero-coupon yield curves: technical documentation"
- BCBS (2016), "Standards: Interest rate risk in the banking book"
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# Standard tenor grid (in years)
STANDARD_TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])


@dataclass
class NelsonSiegelCurve:
    """
    Nelson-Siegel parametric yield curve.

    Parameters
    ----------
    beta0 : float  — long-run level (long rate), typically 2–5%
    beta1 : float  — slope (short minus long, negative for normal curve)
    beta2 : float  — curvature (hump, can be positive or negative)
    lam   : float  — decay factor (controls hump location, typically 1–3)
    label : str    — curve identifier (e.g. "USD 2024-01-01")
    """
    beta0: float = 0.04    # 4% long-run level
    beta1: float = -0.02   # -2% slope → short rate = 2% (flat normal curve)
    beta2: float = 0.01    # small curvature
    lam:   float = 2.0     # hump around 2-3 years
    label: str   = "Base"

    def rate(self, tau: float | np.ndarray) -> np.ndarray:
        """
        Spot rate (continuously compounded) at tenor τ.

        y(τ) = β₀ + β₁ × f(τ/λ) + β₂ × [f(τ/λ) - e^{-τ/λ}]
        where f(x) = (1 - e^{-x}) / x

        Returns
        -------
        np.ndarray — rates (decimal, e.g. 0.04 = 4%)
        """
        tau = np.maximum(np.asarray(tau, dtype=float), 1e-6)
        x   = tau / self.lam
        fx  = (1 - np.exp(-x)) / x
        return self.beta0 + self.beta1 * fx + self.beta2 * (fx - np.exp(-x))

    def forward_rate(self, tau: float | np.ndarray) -> np.ndarray:
        """Instantaneous forward rate f(τ) derived analytically from NS."""
        tau = np.maximum(np.asarray(tau, dtype=float), 1e-6)
        x   = tau / self.lam
        ex  = np.exp(-x)
        return (self.beta0
                + self.beta1 * ex
                + self.beta2 * x * ex)

    def discount_factor(self, tau: float | np.ndarray) -> np.ndarray:
        """P(0, τ) = exp(-y(τ) × τ)"""
        tau = np.asarray(tau, dtype=float)
        return np.exp(-self.rate(tau) * tau)

    def rates_bps(self, tenors: np.ndarray = STANDARD_TENORS) -> np.ndarray:
        """Return rates in basis points for standard tenor grid."""
        return self.rate(tenors) * 10000

    def as_dataframe(self, tenors: np.ndarray = STANDARD_TENORS) -> pd.DataFrame:
        """Return curve as DataFrame with tenors and rates."""
        return pd.DataFrame({
            "Tenor (Y)": tenors,
            "Rate (%)":  self.rate(tenors) * 100,
            "Rate (bps)": self.rate(tenors) * 10000,
            "DF":         self.discount_factor(tenors),
        })

    # ── Shock constructors ────────────────────────────────────────────────────

    def shocked(self, shock_bps: float | np.ndarray, tenors: np.ndarray | None = None) -> "NelsonSiegelCurve":
        """
        Return a new curve with arbitrary tenor-specific shock applied (bps).

        For scalar shock_bps: parallel shift.
        For array shock_bps: tenors must be provided; returns re-fitted NS curve.
        """
        if np.isscalar(shock_bps):
            return NelsonSiegelCurve(
                beta0=self.beta0 + shock_bps / 10000,
                beta1=self.beta1,
                beta2=self.beta2,
                lam=self.lam,
                label=f"{self.label} +{shock_bps:.0f}bps",
            )
        # Array shock: re-fit NS on shifted rates
        assert tenors is not None, "tenors required for array shock"
        shocked_rates = self.rate(tenors) + np.asarray(shock_bps) / 10000
        return NelsonSiegelCurve.fit(tenors, shocked_rates,
                                     label=f"{self.label} (shocked)")

    @classmethod
    def fit(cls, tenors: np.ndarray, rates: np.ndarray, lam: float = 2.0,
            label: str = "Fitted") -> "NelsonSiegelCurve":
        """
        Fit Nelson-Siegel parameters to observed (tenor, rate) pairs via OLS.

        Parameters
        ----------
        tenors : np.ndarray — tenors in years
        rates  : np.ndarray — spot rates (decimal)
        lam    : float      — fixed decay parameter
        """
        tau = np.maximum(np.asarray(tenors, dtype=float), 1e-6)
        r   = np.asarray(rates, dtype=float)
        x   = tau / lam
        fx  = (1 - np.exp(-x)) / x
        ex  = np.exp(-x)
        # Design matrix: [1, f(τ/λ), f(τ/λ) - e^{-τ/λ}]
        X = np.column_stack([np.ones_like(tau), fx, fx - ex])
        # OLS: β = (X'X)^{-1} X'r
        beta, _, _, _ = np.linalg.lstsq(X, r, rcond=None)
        return cls(beta0=beta[0], beta1=beta[1], beta2=beta[2], lam=lam, label=label)

    # ── Common shaped shocks ──────────────────────────────────────────────────

    def parallel_shift(self, shock_bps: float) -> "NelsonSiegelCurve":
        """Parallel shift: all tenors move by shock_bps."""
        return NelsonSiegelCurve(
            self.beta0 + shock_bps / 10000, self.beta1, self.beta2, self.lam,
            label=f"{self.label} | parallel {shock_bps:+.0f}bps"
        )

    def steepener(self, short_down_bps: float, long_up_bps: float) -> "NelsonSiegelCurve":
        """
        Bear steepener: short rates fall, long rates rise.

        Modelled as β₁ change (slope) + β₂ change (curvature adjustment).
        """
        # Slope factor β₁: more negative = steeper curve
        d_beta1 = -short_down_bps / 10000 - long_up_bps / 10000
        d_beta0 = long_up_bps / 10000
        return NelsonSiegelCurve(
            self.beta0 + d_beta0, self.beta1 + d_beta1, self.beta2, self.lam,
            label=f"{self.label} | steepener"
        )

    def flattener(self, short_up_bps: float, long_down_bps: float) -> "NelsonSiegelCurve":
        """
        Bear flattener: short rates rise, long rates fall.
        """
        d_beta0 = -long_down_bps / 10000
        d_beta1 = short_up_bps / 10000 + long_down_bps / 10000
        return NelsonSiegelCurve(
            self.beta0 + d_beta0, self.beta1 + d_beta1, self.beta2, self.lam,
            label=f"{self.label} | flattener"
        )

    def butterfly(self, wing_bps: float, belly_bps: float) -> "NelsonSiegelCurve":
        """
        Butterfly: wings (short+long) up, belly (medium) down or vice versa.

        wing_bps > 0, belly_bps < 0: positive butterfly (wings up, belly down)
        Modelled via β₂ change.
        """
        d_beta2 = (belly_bps - wing_bps) / 10000
        return NelsonSiegelCurve(
            self.beta0, self.beta1, self.beta2 + d_beta2, self.lam,
            label=f"{self.label} | butterfly"
        )


# ─────────────────────────────────────────────────────────────────────────────
# IR Sensitivity Analytics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FixedIncomeSensitivity:
    """
    IR sensitivity analytics for a fixed-income instrument.

    Computes DV01, duration, convexity and P&L under curve shocks.
    """
    cashflows: np.ndarray    # cash flows (coupon + principal)
    tenors:    np.ndarray    # payment dates in years
    curve:     NelsonSiegelCurve

    def pv(self, c: NelsonSiegelCurve | None = None) -> float:
        """Present value using given or base curve."""
        curve = c or self.curve
        return float(np.sum(self.cashflows * curve.discount_factor(self.tenors)))

    def dv01(self, bump_bps: float = 1.0) -> float:
        """
        Dollar Value of 1 basis point (parallel shift).

        DV01 = -(PV(r+1bp) - PV(r))
        """
        pv_up = self.pv(self.curve.parallel_shift(+bump_bps))
        return -(pv_up - self.pv()) / bump_bps

    def duration(self) -> float:
        """Modified duration D = -ΔPV/PV / Δr (in years)."""
        pv_base = self.pv()
        if pv_base == 0:
            return 0.0
        return self.dv01() * 10000 / pv_base

    def convexity(self) -> float:
        """
        Convexity C = ΔPV / (PV × Δr²).

        Convexity = Σ t_i × (t_i + 1) × CF_i × DF_i / PV / (1+y)²
        Approximated numerically here.
        """
        dr = 0.0001
        pv0 = self.pv()
        pv_up   = self.pv(self.curve.parallel_shift(+100))
        pv_down = self.pv(self.curve.parallel_shift(-100))
        return (pv_up + pv_down - 2 * pv0) / (pv0 * (dr * 100) ** 2)

    def pnl_scenario(self, shocked_curve: NelsonSiegelCurve) -> float:
        """P&L = PV(stressed) - PV(base)."""
        return self.pv(shocked_curve) - self.pv()

    def pnl_delta_gamma(self, shock_bps: float) -> float:
        """
        Delta-gamma P&L approximation for a parallel shift.

        ΔPV ≈ -D × PV × Δr + ½ × C × PV × Δr²
        """
        pv0  = self.pv()
        dr   = shock_bps / 10000
        d    = self.duration()
        c    = self.convexity()
        return -d * pv0 * dr + 0.5 * c * pv0 * dr ** 2

    def key_rate_durations(
        self,
        key_tenors: np.ndarray = np.array([1, 2, 5, 10, 30]),
        bump_bps: float = 10.0,
    ) -> pd.DataFrame:
        """
        Key Rate Durations (KRD) — sensitivity to each key tenor.

        Each KRD measures the PV change per 1bp shift at that tenor,
        holding other tenors constant. Uses triangular interpolation.

        Returns
        -------
        pd.DataFrame with columns [Tenor, KRD_bps, KRD_pct_of_DV01]
        """
        base_pv = self.pv()
        rows = []
        for kt in key_tenors:
            # Triangular shock: peak at kt, zero at adjacent tenors
            all_tenors = self.tenors
            shock = np.zeros_like(all_tenors, dtype=float)
            for i, t in enumerate(all_tenors):
                # Find adjacent key tenors
                lo = key_tenors[key_tenors <= kt][-1] if any(key_tenors <= kt) else kt
                hi = key_tenors[key_tenors >= kt][0]  if any(key_tenors >= kt) else kt
                if lo == hi:
                    shock[i] = bump_bps if abs(t - kt) < 0.5 else 0.0
                elif t <= lo:
                    pass
                elif t <= kt:
                    shock[i] = bump_bps * (t - lo) / (kt - lo)
                elif t <= hi:
                    shock[i] = bump_bps * (hi - t) / (hi - kt)

            shocked = self.curve.shocked(shock, all_tenors)
            krd = -(self.pv(shocked) - base_pv) / bump_bps
            rows.append({"Tenor": kt, "KRD": krd})

        df = pd.DataFrame(rows)
        total_krd = df["KRD"].sum()
        df["KRD_pct_DV01"] = df["KRD"] / total_krd * 100 if total_krd != 0 else 0.0
        return df
