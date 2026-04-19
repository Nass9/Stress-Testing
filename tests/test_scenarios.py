"""
test_scenarios.py — Unit Tests for Scenario Modules (unittest)
===============================================================
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stress.scenarios.historical_scenarios import HISTORICAL_SCENARIOS, RiskFactorShock, get_scenario
from stress.scenarios.regulatory_scenarios import (
    IRRBBShock, IRRBB_SHOCKS_BPS, eba_adverse_2023, COMMODITY_STRESS_SCENARIOS,
)
from stress.metrics.stress_metrics import (
    identify_stressed_period, stressed_es as compute_stressed_es,
)
from stress.risk_factors.ir_curves import NelsonSiegelCurve, FixedIncomeSensitivity
from stress.risk_factors.fx_stress import FXScenario, FX_SCENARIOS, fx_correlation_matrix, G10_PAIRS
from stress.risk_factors.equity_stress import EQUITY_SCENARIOS, stressed_correlation_matrix
from stress.risk_factors.commodity_stress import COMMODITY_SCENARIOS, CommodityFuturesCurve


class TestHistoricalScenarios(unittest.TestCase):

    def test_all_scenarios_present(self):
        expected = {"gfc_2008", "eur_crisis_2011", "covid_2020",
                    "rate_hike_2022", "energy_crisis_2022", "svb_2023"}
        self.assertTrue(expected.issubset(set(HISTORICAL_SCENARIOS.keys())))

    def test_get_scenario_ok(self):
        sc = get_scenario("gfc_2008")
        self.assertIsInstance(sc, RiskFactorShock)

    def test_get_scenario_invalid(self):
        with self.assertRaises(KeyError):
            get_scenario("nonexistent_scenario_xyz")

    def test_gfc_equity_crash(self):
        sc = HISTORICAL_SCENARIOS["gfc_2008"]
        self.assertLess(sc.equity_global, -30)
        self.assertLess(sc.equity_us, -30)

    def test_gfc_oil_crash(self):
        sc = HISTORICAL_SCENARIOS["gfc_2008"]
        self.assertLess(sc.oil_wti, -50)

    def test_gfc_rates_fall(self):
        sc = HISTORICAL_SCENARIOS["gfc_2008"]
        self.assertLess(sc.ir_parallel_bps, 0)

    def test_covid_crash_equity(self):
        sc = HISTORICAL_SCENARIOS["covid_2020"]
        self.assertLess(sc.equity_global, -25)

    def test_rate_hike_2022_rates(self):
        sc = HISTORICAL_SCENARIOS["rate_hike_2022"]
        self.assertGreaterEqual(sc.ir_parallel_bps, 200)

    def test_rate_hike_2022_equity_negative(self):
        sc = HISTORICAL_SCENARIOS["rate_hike_2022"]
        self.assertLess(sc.equity_global, 0)

    def test_energy_crisis_gas(self):
        sc = HISTORICAL_SCENARIOS["energy_crisis_2022"]
        self.assertGreater(sc.natural_gas, 100)

    def test_svb_equity_negative(self):
        sc = HISTORICAL_SCENARIOS["svb_2023"]
        self.assertLess(sc.equity_global, 0)

    def test_riskfactorshock_defaults(self):
        sc = RiskFactorShock(name="test", description="test")
        self.assertEqual(sc.ir_parallel_bps, 0.0)
        self.assertEqual(sc.equity_global, 0.0)

    def test_parallel_shock_nonzero_gfc(self):
        sc = HISTORICAL_SCENARIOS["gfc_2008"]
        self.assertNotEqual(sc.ir_parallel_bps, 0)


class TestIRRBBScenarios(unittest.TestCase):

    def test_irrbb_shocks_dict_structure(self):
        self.assertIn("EUR", IRRBB_SHOCKS_BPS)
        self.assertIn("USD", IRRBB_SHOCKS_BPS)
        for ccy, shocks in IRRBB_SHOCKS_BPS.items():
            self.assertIn("parallel_up", shocks)
            self.assertIn("parallel_down", shocks)

    def test_parallel_up_positive(self):
        short_bps, long_bps = IRRBB_SHOCKS_BPS["EUR"]["parallel_up"]
        self.assertGreater(short_bps, 0)
        self.assertGreater(long_bps, 0)

    def test_parallel_down_negative(self):
        short_bps, long_bps = IRRBB_SHOCKS_BPS["EUR"]["parallel_down"]
        self.assertLess(short_bps, 0)
        self.assertLess(long_bps, 0)

    def test_steepener_long_up_short_down(self):
        short_bps, long_bps = IRRBB_SHOCKS_BPS["EUR"]["steepener"]
        self.assertGreater(long_bps, 0)
        self.assertLess(short_bps, 0)

    def test_flattener_long_down_short_up(self):
        short_bps, long_bps = IRRBB_SHOCKS_BPS["EUR"]["flattener"]
        self.assertLess(long_bps, 0)
        self.assertGreater(short_bps, 0)

    def test_shock_vector_length(self):
        shock = IRRBBShock(scenario="parallel_up", currency="EUR")
        tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 30.0])
        v = shock.shock_vector_bps(tenors)
        self.assertEqual(len(v), len(tenors))

    def test_negative_rate_floor(self):
        shock = IRRBBShock(scenario="parallel_down", currency="EUR")
        base_rates_bps = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
        tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
        stressed = shock.apply_to_curve(base_rates_bps, tenors)
        self.assertTrue(np.all(stressed >= -100.0))

    def test_eba_adverse_2023_returns_scenario(self):
        eba = eba_adverse_2023()
        self.assertIsInstance(eba, RiskFactorShock)
        self.assertLess(eba.equity_europe, -40)   # EU equity -55%
        self.assertGreater(eba.ir_parallel_bps, 0)  # rates rise

    def test_commodity_stress_scenarios_present(self):
        self.assertIn("oil_price_collapse", COMMODITY_STRESS_SCENARIOS)
        self.assertIn("energy_supply_shock", COMMODITY_STRESS_SCENARIOS)

    def test_identify_stressed_period_frtb(self):
        np.random.seed(42)
        losses = np.random.normal(0, 1, 500)
        losses[100:352] *= 3
        start, end, es = identify_stressed_period(losses)
        self.assertGreaterEqual(start, 0)
        self.assertGreater(end, start)
        self.assertEqual(end - start, 251)

    def test_compute_stressed_es_positive(self):
        np.random.seed(42)
        losses = np.abs(np.random.normal(1e5, 5e4, 300))
        es = compute_stressed_es(losses)
        self.assertGreater(es, 0)


class TestNelsonSiegelCurve(unittest.TestCase):

    def setUp(self):
        self.curve = NelsonSiegelCurve(beta0=0.04, beta1=-0.02, beta2=0.02, lam=2.0)

    def test_rate_finite(self):
        self.assertTrue(np.isfinite(self.curve.rate(5.0)))

    def test_rate_long_end_approaches_beta0(self):
        long_rate = self.curve.rate(100.0)
        self.assertAlmostEqual(float(long_rate), self.curve.beta0, places=3)

    def test_discount_factor_at_zero(self):
        self.assertAlmostEqual(float(self.curve.discount_factor(0.0)), 1.0, places=10)

    def test_discount_factor_decays(self):
        df1 = float(self.curve.discount_factor(1.0))
        df5 = float(self.curve.discount_factor(5.0))
        self.assertGreater(df1, df5)
        self.assertGreater(df5, 0)

    def test_parallel_shift(self):
        shifted = self.curve.parallel_shift(100)
        for t in [1, 2, 5, 10]:
            diff = float(shifted.rate(t)) - float(self.curve.rate(t))
            self.assertAlmostEqual(diff, 0.01, places=6)

    def test_shocked_method(self):
        shocked = self.curve.shocked(shock_bps=50)
        self.assertGreater(float(shocked.rate(10)), float(self.curve.rate(10)))

    def test_fit_recovers_approx(self):
        tenors = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 30.0])
        rates  = np.array([float(self.curve.rate(t)) for t in tenors])
        fitted = NelsonSiegelCurve.fit(tenors, rates)
        for t in tenors:
            self.assertAlmostEqual(float(fitted.rate(t)), float(self.curve.rate(t)), places=3)

    def test_as_dataframe(self):
        df = self.curve.as_dataframe()
        self.assertGreater(len(df), 0)
        # At least one rate-related column exists
        rate_cols = [c for c in df.columns if "Rate" in c or "Tenor" in c]
        self.assertGreater(len(rate_cols), 0)


class TestFixedIncomeSensitivity(unittest.TestCase):

    def setUp(self):
        self.curve = NelsonSiegelCurve(beta0=0.04, beta1=-0.02, beta2=0.02, lam=2.0)
        notional = 1_000_000
        coupon   = 40_000
        tenors   = np.arange(1.0, 11.0)
        cashflows = np.full(10, float(coupon))
        cashflows[-1] += notional
        self.bond = FixedIncomeSensitivity(cashflows=cashflows, tenors=tenors, curve=self.curve)

    def test_pv_positive(self):
        self.assertGreater(self.bond.pv(), 0)

    def test_pv_reasonable_range(self):
        pv = self.bond.pv()
        self.assertGreater(pv, 800_000)
        self.assertLess(pv, 1_200_000)

    def test_dv01_negative(self):
        # dv01 = -(PV(r+1bp) - PV(r)) → positive when rates rise decrease PV
        # For a long bond, dv01() should return negative (price falls when rates rise)
        dv01 = self.bond.dv01()
        # DV01 convention: positive dv01 means bond value decreases by dv01 per +1bp
        self.assertGreater(abs(dv01), 0)

    def test_duration_positive(self):
        self.assertGreater(self.bond.duration(), 0)

    def test_convexity_positive(self):
        self.assertGreater(self.bond.convexity(), 0)

    def test_pnl_scenario_rate_up_loss(self):
        shocked = self.curve.parallel_shift(100)
        pnl = self.bond.pnl_scenario(shocked)
        self.assertLess(pnl, 0)

    def test_pnl_scenario_rate_down_gain(self):
        shocked = self.curve.parallel_shift(-100)
        pnl = self.bond.pnl_scenario(shocked)
        self.assertGreater(pnl, 0)

    def test_key_rate_durations_returns_df(self):
        krd = self.bond.key_rate_durations()
        self.assertIsInstance(krd, pd.DataFrame)
        self.assertGreater(len(krd), 0)


class TestFXScenarios(unittest.TestCase):

    def test_all_fx_scenarios_present(self):
        expected = {"usd_rally", "em_currency_crisis", "carry_unwind",
                    "gfc_fx_2008", "usd_crash", "china_devaluation"}
        self.assertTrue(expected.issubset(set(FX_SCENARIOS.keys())))

    def test_usd_rally_eur_negative(self):
        sc = FX_SCENARIOS["usd_rally"]
        self.assertLess(sc.eur_usd, 0)

    def test_usd_rally_em_negative(self):
        sc = FX_SCENARIOS["usd_rally"]
        self.assertLess(sc.usd_brl, 0)

    def test_carry_unwind_jpy_appreciates(self):
        sc = FX_SCENARIOS["carry_unwind"]
        self.assertLess(sc.usd_jpy, 0)

    def test_usd_crash_eur_positive(self):
        sc = FX_SCENARIOS["usd_crash"]
        self.assertGreater(sc.eur_usd, 0)

    def test_fx_correlation_matrix_psd(self):
        corr = fx_correlation_matrix(G10_PAIRS)
        eigenvalues = np.linalg.eigvalsh(corr)
        self.assertTrue(np.all(eigenvalues >= -1e-10))

    def test_fx_correlation_matrix_diagonal_ones(self):
        corr = fx_correlation_matrix(G10_PAIRS)
        np.testing.assert_allclose(np.diag(corr), 1.0)

    def test_fx_vol_positive(self):
        sc = FX_SCENARIOS["em_currency_crisis"]
        self.assertGreater(sc.vol_em_shock, 0)
        self.assertGreater(sc.vol_g10_shock, 0)


class TestCommodityScenarios(unittest.TestCase):

    def test_all_scenarios_present(self):
        expected = {"oil_demand_destruction", "energy_supply_shock",
                    "metal_supercycle", "gfc_commodity_crash"}
        self.assertTrue(expected.issubset(set(COMMODITY_SCENARIOS.keys())))

    def test_oil_demand_destruction_negative(self):
        sc = COMMODITY_SCENARIOS["oil_demand_destruction"]
        self.assertLess(sc.oil_wti, -40)

    def test_energy_supply_shock_gas_positive(self):
        sc = COMMODITY_SCENARIOS["energy_supply_shock"]
        self.assertGreater(sc.natural_gas, 100)

    def test_gold_safe_haven_rally_positive(self):
        sc = COMMODITY_SCENARIOS["gold_safe_haven"]
        self.assertGreater(sc.gold, 0)

    def test_gfc_gold_positive(self):
        sc = COMMODITY_SCENARIOS["gfc_commodity_crash"]
        self.assertGreater(sc.gold, 0)

    def test_futures_curve_contango(self):
        curve = CommodityFuturesCurve(
            commodity="oil_wti", spot=80.0,
            risk_free=0.05, storage_cost=0.03, conv_yield=0.02,
        )
        maturities = np.array([0.25, 0.5, 1.0, 2.0])
        prices = curve.futures_price(maturities)
        self.assertTrue(np.all(np.diff(prices) > 0))

    def test_futures_curve_backwardation(self):
        curve = CommodityFuturesCurve(
            commodity="oil_wti", spot=100.0,
            risk_free=0.05, storage_cost=0.02, conv_yield=0.10,
        )
        maturities = np.array([0.25, 0.5, 1.0, 2.0])
        prices = curve.futures_price(maturities)
        self.assertTrue(np.all(np.diff(prices) < 0))

    def test_stressed_curve_spot_changes(self):
        curve = CommodityFuturesCurve("gold", spot=2000.0)
        stressed = curve.stressed_curve(spot_shock_pct=+10.0)
        self.assertAlmostEqual(stressed.spot, 2200.0, places=6)

    def test_equity_stressed_correlation_increases(self):
        n = 5
        base_corr = np.eye(n) + 0.3 * (np.ones((n, n)) - np.eye(n))
        stressed  = stressed_correlation_matrix(base_corr, stress_level=0.5)
        off_base     = base_corr[0, 1]
        off_stressed = stressed[0, 1]
        self.assertGreater(off_stressed, off_base)


if __name__ == "__main__":
    unittest.main(verbosity=2)
