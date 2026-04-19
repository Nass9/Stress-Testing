"""
test_stress_engine.py — Unit Tests for Portfolio Stress Engine (unittest)
=========================================================================
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stress.portfolio.position import (
    Portfolio, FixedIncomePosition, EquityPosition,
    FXPosition, CommodityPos, CreditPosition,
)
from stress.portfolio.pnl_attribution import PnLAttributor
from stress.portfolio.stress_engine import StressEngine, custom_shocks, historical_to_shocks
from stress.metrics.stress_metrics import (
    parametric_var, historical_var, expected_shortfall,
    identify_stressed_period, stressed_es,
    ScenarioLossDistribution, herfindahl_index,
    portfolio_concentration_report, frtb_capital_estimate,
)
from stress.reverse.reverse_stress import (
    find_single_factor_threshold,
    find_closest_historical_scenario,
    ReverseStressReport,
)
from stress.scenarios.historical_scenarios import HISTORICAL_SCENARIOS


def make_fi_portfolio():
    return Portfolio([
        FixedIncomePosition(
            name="10Y Bond", asset_class="fixed_income",
            mv_usd=10_000_000, dv01_usd=-9_000,
            cs01_usd=-500, convexity_usd=80_000,
        )
    ], name="FI Portfolio")


def make_equity_portfolio():
    return Portfolio([
        EquityPosition(
            name="S&P500 ETF", asset_class="equity",
            mv_usd=5_000_000, delta=1.0, gamma_usd=0.0,
            index="sp500", sector="diversified",
        ),
        EquityPosition(
            name="Tech Option", asset_class="equity",
            mv_usd=1_000_000, delta=0.6, gamma_usd=200.0,
            vega_usd=5_000, index="sp500", sector="tech",
        ),
    ], name="Equity Portfolio")


def make_mixed_portfolio():
    return Portfolio([
        FixedIncomePosition(
            name="IG Bond", asset_class="fixed_income",
            mv_usd=10_000_000, dv01_usd=-8_000, cs01_usd=-400,
        ),
        EquityPosition(
            name="Equity", asset_class="equity",
            mv_usd=5_000_000, delta=1.0, index="sp500",
        ),
        FXPosition(
            name="EUR/USD", asset_class="fx",
            pair="eur_usd", notional_usd=2_000_000, delta=1.0,
        ),
        CommodityPos(
            name="WTI", asset_class="commodity",
            commodity="oil_wti", notional_usd=1_000_000, delta=1.0,
        ),
        CreditPosition(
            name="HY CDS", asset_class="credit",
            mv_usd=500_000, cs01_usd=-300, rating="HY",
        ),
    ], name="Mixed Portfolio")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Position-Level P&L
# ─────────────────────────────────────────────────────────────────────────────

class TestPositionPnL(unittest.TestCase):

    def test_fi_rate_rise_loss(self):
        port = make_fi_portfolio()
        pnl = port.pnl_shock({"parallel_bps": 100})
        self.assertLess(pnl, 0)

    def test_fi_rate_fall_gain(self):
        port = make_fi_portfolio()
        pnl = port.pnl_shock({"parallel_bps": -100})
        self.assertGreater(pnl, 0)

    def test_fi_dv01_approximate(self):
        port = make_fi_portfolio()
        pnl  = port.pnl_shock({"parallel_bps": 1})
        dv01 = port.positions[0].dv01_usd
        self.assertAlmostEqual(pnl, dv01, delta=100)

    def test_fi_convexity_down_gain_larger(self):
        port = make_fi_portfolio()
        pnl_up   = port.pnl_shock({"parallel_bps": +300})
        pnl_down = port.pnl_shock({"parallel_bps": -300})
        self.assertGreater(pnl_down, abs(pnl_up))

    def test_equity_crash_loss(self):
        port = make_equity_portfolio()
        pnl = port.pnl_shock({"equity_shock_pct": -30, "equity_sp500_pct": -30})
        self.assertLess(pnl, 0)

    def test_equity_delta_proportional(self):
        pos_stock  = EquityPosition("stock",  "equity", mv_usd=1e6, delta=1.0, index="sp500")
        pos_option = EquityPosition("option", "equity", mv_usd=1e6, delta=0.5, index="sp500")
        shocks = {"equity_shock_pct": -10, "equity_sp500_pct": -10}
        pnl_s = pos_stock.pnl_shock(shocks)
        pnl_o = pos_option.pnl_shock(shocks)
        self.assertAlmostEqual(pnl_o, pnl_s / 2, delta=1.0)

    def test_equity_vega_pnl(self):
        pos = EquityPosition("opt", "equity", mv_usd=1e6, vega_usd=10_000, index="sp500")
        pnl = pos.pnl_shock({"vol_shock_pp": 5.0})
        self.assertAlmostEqual(pnl, 50_000, delta=1.0)

    def test_fx_spot_proportional(self):
        pos = FXPosition("EUR", "fx", pair="eur_usd", notional_usd=1e6, delta=1.0)
        pnl = pos.pnl_shock({"eur_usd_pct": 5.0})
        self.assertAlmostEqual(pnl, 50_000, delta=1.0)

    def test_fx_short_gains_on_fall(self):
        pos = FXPosition("EUR short", "fx", pair="eur_usd", notional_usd=-1e6, delta=1.0)
        pnl = pos.pnl_shock({"eur_usd_pct": -10.0})
        self.assertGreater(pnl, 0)

    def test_commodity_long_oil_gains(self):
        pos = CommodityPos("oil", "commodity", commodity="oil_wti", notional_usd=1e6, delta=1.0)
        pnl = pos.pnl_shock({"oil_wti_pct": 20.0})
        self.assertAlmostEqual(pnl, 200_000, delta=1.0)

    def test_credit_hy_spread_widens(self):
        pos = CreditPosition("HY bond", "credit", mv_usd=1e6, cs01_usd=-500, rating="HY")
        pnl = pos.pnl_shock({"hy_spread_bps": 200})
        self.assertEqual(pnl, -500 * 200)

    def test_credit_ig_spread_routing(self):
        pos = CreditPosition("IG bond", "credit", mv_usd=1e6, cs01_usd=-200, rating="IG")
        pnl = pos.pnl_shock({"ig_spread_bps": 50, "hy_spread_bps": 300})
        self.assertEqual(pnl, -200 * 50)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Portfolio Aggregation
# ─────────────────────────────────────────────────────────────────────────────

class TestPortfolio(unittest.TestCase):

    def test_total_mv(self):
        port = make_mixed_portfolio()
        self.assertAlmostEqual(port.total_mv(), 18_500_000, delta=1)

    def test_position_count(self):
        port = make_mixed_portfolio()
        self.assertEqual(port.position_count(), 5)

    def test_mv_by_class_has_columns(self):
        port = make_mixed_portfolio()
        df = port.mv_by_class()
        self.assertIn("asset_class", df.columns)
        self.assertIn("mv_usd", df.columns)

    def test_pnl_detail_correct_rows(self):
        port = make_mixed_portfolio()
        df   = port.pnl_detail({"parallel_bps": 100, "equity_shock_pct": -20})
        self.assertEqual(len(df), port.position_count())

    def test_portfolio_pnl_sum(self):
        port   = make_mixed_portfolio()
        shocks = {"parallel_bps": 100}
        total  = port.pnl_shock(shocks)
        detail = port.pnl_detail(shocks)
        self.assertAlmostEqual(total, detail["pnl_usd"].sum(), delta=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. P&L Attribution
# ─────────────────────────────────────────────────────────────────────────────

class TestPnLAttributor(unittest.TestCase):

    def setUp(self):
        self.port = make_mixed_portfolio()
        self.attr = PnLAttributor(self.port)
        self.shocks = {"parallel_bps": 100, "equity_shock_pct": -15, "eur_usd_pct": -5}

    def test_full_attribution_has_driver_columns(self):
        df = self.attr.full_attribution(self.shocks)
        for col in ["rate_delta", "spread", "equity", "fx", "commodity", "vega", "total"]:
            self.assertIn(col, df.columns)

    def test_driver_total_matches_portfolio(self):
        drivers = self.attr.driver_attribution(self.shocks)
        total   = self.port.pnl_shock(self.shocks)
        self.assertAlmostEqual(drivers["total"], total, delta=1.0)

    def test_waterfall_total_row(self):
        wf = self.attr.waterfall_chart_data(self.shocks)
        total_row  = wf[wf["driver"] == "TOTAL"].iloc[0]
        driver_sum = wf[wf["driver"] != "TOTAL"]["pnl_usd"].sum()
        self.assertAlmostEqual(total_row["pnl_usd"], driver_sum, delta=1.0)

    def test_top_contributors_max_n(self):
        top = self.attr.top_contributors(self.shocks, n=3)
        self.assertLessEqual(len(top), 3)

    def test_class_attribution_has_asset_class(self):
        df = self.attr.class_attribution(self.shocks)
        self.assertIn("asset_class", df.columns)
        self.assertGreater(len(df), 0)

    def test_scenario_comparison_index(self):
        scenarios = {
            "rate_up":   {"parallel_bps": 100},
            "rate_down": {"parallel_bps": -100},
        }
        df = self.attr.scenario_comparison(scenarios)
        self.assertIn("rate_up", df.index)
        self.assertIn("rate_down", df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Stress Engine
# ─────────────────────────────────────────────────────────────────────────────

class TestStressEngine(unittest.TestCase):

    def setUp(self):
        self.mixed  = make_mixed_portfolio()
        self.fi     = make_fi_portfolio()
        self.engine_m = StressEngine(self.mixed)
        self.engine_fi = StressEngine(self.fi)

    def test_run_historical_gfc_loss(self):
        result = self.engine_m.run_historical_scenario("gfc_2008")
        self.assertIn("total_pnl", result)
        self.assertLess(result["total_pnl"], 0)

    def test_run_historical_returns_df(self):
        result = self.engine_m.run_historical_scenario("gfc_2008")
        self.assertIsInstance(result["class_attribution"], pd.DataFrame)

    def test_run_all_historical_shape(self):
        df = self.engine_m.run_all_historical()
        self.assertEqual(len(df), len(HISTORICAL_SCENARIOS))
        self.assertIn("Scenario", df.columns)

    def test_run_irrbb_six_scenarios(self):
        df = self.engine_fi.run_irrbb_scenarios("EUR")
        self.assertEqual(len(df), 6)

    def test_irrbb_parallel_up_loss_for_long_bond(self):
        df = self.engine_fi.run_irrbb_scenarios("EUR")
        up_row = df[df["Scenario"] == "parallel_up"].iloc[0]
        self.assertLess(up_row["P&L (USD)"], 0)

    def test_run_custom_scenario(self):
        shocks = custom_shocks(parallel_bps=200, equity_shock_pct=-25)
        result = self.engine_m.run_custom_scenario("severe", shocks)
        self.assertLess(result["total_pnl"], 0)

    def test_two_factor_heatmap_shape(self):
        rates   = [-100, 0, 100, 200]
        spreads = [0, 50, 100, 200]
        df = self.engine_fi.two_factor_heatmap(
            "parallel_bps", rates, "spread_bps", spreads
        )
        self.assertEqual(df.shape, (4, 4))

    def test_heatmap_monotone_on_rates(self):
        rates = [-200, -100, 0, 100, 200]
        df    = self.engine_fi.two_factor_heatmap("parallel_bps", rates, "spread_bps", [0])
        pnls  = df[0].values
        self.assertTrue(np.all(np.diff(pnls) < 0))

    def test_historical_to_shocks_keys(self):
        sc     = HISTORICAL_SCENARIOS["gfc_2008"]
        shocks = historical_to_shocks(sc)
        for k in ["parallel_bps", "equity_shock_pct", "oil_wti_pct", "eur_usd_pct"]:
            self.assertIn(k, shocks)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Stress Metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestStressMetrics(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.losses = np.random.normal(0, 10_000, 500)

    def test_parametric_var_positive(self):
        var = parametric_var(self.losses, confidence=0.99)
        self.assertTrue(np.isfinite(var))

    def test_historical_var_finite(self):
        var = historical_var(self.losses, confidence=0.99)
        self.assertTrue(np.isfinite(var))

    def test_es_greater_than_var(self):
        pos_losses = np.abs(self.losses)
        var = historical_var(pos_losses, confidence=0.975)
        es  = expected_shortfall(pos_losses, confidence=0.975, horizon_days=1)
        self.assertGreaterEqual(es, var)

    def test_stressed_es_greater_than_es(self):
        np.random.seed(0)
        normal_p  = np.random.normal(0, 1, 300)
        stressed_p = np.random.normal(2, 3, 252)
        series = np.concatenate([normal_p, stressed_p])
        overall_es = expected_shortfall(series, 0.975, 1)
        ses = stressed_es(series, window=252, horizon_days=1)
        self.assertGreaterEqual(ses, overall_es)

    def test_scenario_loss_distribution_worst(self):
        sld = ScenarioLossDistribution({
            "gfc": -5e6, "covid": -3e6, "normal": 1e5, "rate_up": -2e6
        })
        name, val = sld.worst_loss()
        self.assertEqual(name, "gfc")
        self.assertEqual(val, -5e6)

    def test_scenario_loss_distribution_metrics(self):
        sld = ScenarioLossDistribution({"s1": -1e6, "s2": -2e6, "s3": 0.5e6})
        m = sld.metrics()
        self.assertEqual(m["n_scenarios"], 3)
        self.assertEqual(m["worst_scenario"], "s2")

    def test_hhi_single_position(self):
        weights = np.array([100.0, 0.0, 0.0])
        self.assertAlmostEqual(herfindahl_index(weights), 1.0, places=10)

    def test_hhi_equal_weight(self):
        n = 5
        weights = np.ones(n)
        hhi = herfindahl_index(weights)
        self.assertAlmostEqual(hhi, 1.0 / n, places=10)

    def test_frtb_capital_positive(self):
        np.random.seed(42)
        losses = np.abs(np.random.normal(1e5, 5e4, 300))
        result = frtb_capital_estimate(losses)
        self.assertGreater(result["frtb_capital"], 0)
        self.assertGreaterEqual(result["stressed_es"], result["es_1d"])


# ─────────────────────────────────────────────────────────────────────────────
# 6. Reverse Stress Testing
# ─────────────────────────────────────────────────────────────────────────────

class TestReverseStress(unittest.TestCase):

    def setUp(self):
        self.fi = make_fi_portfolio()

    def test_single_factor_threshold_found(self):
        result = find_single_factor_threshold(
            self.fi, "parallel_bps", 500_000, "positive", max_shock=500.0
        )
        self.assertTrue(result["converged"])
        self.assertGreater(result["threshold_shock"], 0)

    def test_single_factor_pnl_at_threshold(self):
        result = find_single_factor_threshold(
            self.fi, "parallel_bps", 500_000, "positive", max_shock=500.0
        )
        self.assertLessEqual(result["portfolio_loss"], -500_000 + 100)

    def test_find_closest_historical_returns_df(self):
        df = find_closest_historical_scenario(self.fi, -500_000)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("scenario", df.columns)
        self.assertIn("pnl_usd", df.columns)

    def test_find_closest_ranked_by_distance(self):
        df = find_closest_historical_scenario(self.fi, -500_000)
        distances = df["distance"].values
        self.assertTrue(np.all(np.diff(distances) >= 0))

    def test_reverse_stress_report_thresholds(self):
        report = ReverseStressReport(
            portfolio=self.fi,
            capital_threshold=5_000_000,
            earnings_threshold=1_000_000,
        )
        t = report.threshold_summary()
        self.assertEqual(t["capital_threshold_usd"], 5_000_000)
        self.assertAlmostEqual(t["portfolio_mv_usd"], 10_000_000, delta=1)

    def test_reverse_stress_full_report_keys(self):
        report = ReverseStressReport(
            portfolio=self.fi,
            capital_threshold=5_000_000,
            earnings_threshold=1_000_000,
        )
        result = report.full_report()
        for key in ["thresholds", "single_factor_capital", "historical_proximity"]:
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
