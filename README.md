# stress-testing-toolkit

A comprehensive quantitative stress testing library for market risk, covering regulatory scenarios (BCBS IRRBB, EBA, FRTB), historical stress events, and reverse stress testing across IR, Equity, FX and Commodity risk factors.

---

## Repository Structure

```
stress-testing-toolkit/
├── stress/
│   ├── risk_factors/
│   │   ├── ir_curves.py          Nelson-Siegel curve, DV01, duration, KRDs
│   │   ├── equity_stress.py      Equity scenarios, delta-gamma-vega attribution
│   │   ├── fx_stress.py          FX spot/forward/option stress, vol surface shock
│   │   └── commodity_stress.py   Commodity futures term structure, supply/demand shocks
│   ├── scenarios/
│   │   ├── historical_scenarios.py   6 calibrated historical scenarios
│   │   └── regulatory_scenarios.py   IRRBB, EBA adverse, FRTB stressed period
│   ├── portfolio/
│   │   ├── position.py           Multi-asset position classes (FI/Equity/FX/Cmdty/Credit)
│   │   ├── pnl_attribution.py    Delta-gamma-vega P&L attribution by risk driver
│   │   └── stress_engine.py      Main orchestrator; scenario → shock dict → P&L
│   ├── metrics/
│   │   └── stress_metrics.py     VaR, ES, stressed ES, FRTB capital, HHI concentration
│   └── reverse/
│       └── reverse_stress.py     Single-factor inversion, multi-factor optimisation
├── notebooks/
│   ├── 01_risk_factors.ipynb         IR curves, equity, FX, commodity stress
│   ├── 02_historical_scenarios.ipynb 6 historical scenarios on multi-asset portfolio
│   ├── 03_regulatory_stress.ipynb    IRRBB, EBA adverse, FRTB
│   └── 04_reverse_stress.ipynb       Reverse stress: threshold search, heatmaps
├── tests/
│   ├── test_scenarios.py   104 unit tests (scenarios, curves, FX, commodities)
│   └── test_stress_engine.py
└── setup.py
```

---

## Key Features

### Risk Factor Modules
- **IR Curves**: Nelson-Siegel parametric model with parallel shift, steepener, flattener, butterfly shocks; DV01, modified duration, convexity, key rate durations
- **Equity**: 6 calibrated scenarios (crash_2008, covid_crash, bear_market…); delta-gamma-vega P&L; stressed correlation matrix; portfolio VaR under stress
- **FX**: 7 scenarios (USD rally, EM crisis, carry unwind, EUR breakup…); G10/EM pair coverage; FX vol surface shock (ATM + skew); stressed correlation VaR
- **Commodity**: 7 scenarios (oil demand destruction, energy supply shock, metal supercycle…); cost-of-carry term structure model; backwardation/contango dynamics

### Scenarios
- **Historical**: GFC 2008, EUR Sovereign Crisis 2011, COVID 2020, Rate Hike 2022, Energy Crisis 2022, SVB 2023
- **Regulatory**: 6 BCBS IRRBB supervisory shocks (EUR/USD/GBP/JPY); EBA 2023 adverse scenario; FRTB stressed period identification

### Portfolio Engine
- Unified shock dict routing all risk factors to correct positions
- P&L attribution: rate delta, convexity, credit spread, equity, FX, commodity, vega
- Waterfall chart data; top contributors; scenario comparison matrix
- 2D heatmap (any two risk factors)

### Metrics
- Parametric VaR (normal/Student-t), Historical VaR, ES(97.5%)
- FRTB IMA capital estimate: ES(97.5%, 10-day), 60-day rolling average, stressed period
- Scenario loss distribution: expected loss, tail quantiles, worst scenario
- Herfindahl-Hirschman Index (HHI) for concentration risk

### Reverse Stress Testing
- Single-factor threshold inversion (bisection): find minimum shock to breach CET1
- Multi-factor minimum-norm optimisation (gradient descent)
- Historical scenario proximity ranking with scale factor
- Full report: capital / earnings / VaR thresholds

---

## Quick Start

```python
from stress.portfolio.position import Portfolio, FixedIncomePosition, EquityPosition
from stress.portfolio.stress_engine import StressEngine

portfolio = Portfolio([
    FixedIncomePosition("10Y Bond", asset_class="fixed_income",
                        mv_usd=10_000_000, dv01_usd=-9_000),
    EquityPosition("Equity",        asset_class="equity",
                   mv_usd=5_000_000, delta=1.0, index="sp500"),
])

engine = StressEngine(portfolio)

# Historical scenario
result = engine.run_historical_scenario("gfc_2008")
print(f"GFC P&L: ${result['total_pnl']:,.0f}")

# All historical scenarios
df = engine.run_all_historical()
print(df[["Scenario", "Total P&L"]].to_string(index=False))

# IRRBB regulatory scenarios
irrbb = engine.run_irrbb_scenarios("EUR")
print(irrbb)
```

---

## Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
# → 104 tests in 0.04s: OK
```

---

## Dependencies

- `numpy` ≥ 1.21
- `pandas` ≥ 1.3

No external optimisation libraries required (scipy-free implementation).

---

## References

- BCBS (2016), *Interest Rate Risk in the Banking Book* (d368)
- BCBS (2019), *Minimum capital requirements for market risk* — FRTB (d457)
- EBA (2023), *EU-wide Stress Test Adverse Macro-Financial Scenario*
- Hull (2022), *Options, Futures, and Other Derivatives*, Chapter 9 (commodity futures)
- Nelson & Siegel (1987), *Parsimonious modeling of yield curves*
