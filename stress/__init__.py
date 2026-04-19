"""
stress-testing-toolkit
======================
Quantitative stress testing library for market risk.

Modules
-------
stress.risk_factors     : IR curves, equity, FX, commodity stress modules
stress.scenarios        : Historical and regulatory scenario definitions
stress.portfolio        : Multi-asset portfolio, P&L attribution, stress engine
stress.metrics          : Stressed VaR, ES, FRTB capital, loss distribution
stress.reverse          : Reverse stress testing (single/multi-factor)

Quick Start
-----------
    from stress.portfolio import Portfolio, FixedIncomePosition, StressEngine
    from stress.portfolio.stress_engine import custom_shocks

    port = Portfolio([
        FixedIncomePosition("10Y Bond", mv_usd=1e6, dv01_usd=-900),
    ])
    engine = StressEngine(port)
    result = engine.run_historical_scenario("gfc_2008")
    print(result["total_pnl"])
"""

from . import risk_factors, scenarios, portfolio, metrics, reverse

__version__ = "1.0.0"
__all__ = ["risk_factors", "scenarios", "portfolio", "metrics", "reverse"]
