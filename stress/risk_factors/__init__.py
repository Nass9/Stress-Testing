"""
stress.risk_factors — Risk Factor Stress Modules
"""

from .ir_curves import NelsonSiegelCurve, FixedIncomeSensitivity
from .equity_stress import (
    EquityScenario, EquityPortfolioStress,
    stressed_correlation_matrix, portfolio_var_stressed, EQUITY_SCENARIOS,
)
from .fx_stress import (
    FXScenario, FXSpotPosition, FXForwardPosition, FXOptionPosition,
    FXPortfolioStress, fx_correlation_matrix, fx_var_stressed,
    fx_vol_surface_shock, FX_SCENARIOS, G10_PAIRS, EM_PAIRS, ALL_PAIRS,
)
from .commodity_stress import (
    CommodityScenario, CommodityFuturesCurve, CommodityPortfolioStress,
    commodity_correlation_matrix, COMMODITY_SCENARIOS,
)

__all__ = [
    "NelsonSiegelCurve", "FixedIncomeSensitivity",
    "EquityScenario", "EquityPortfolioStress",
    "stressed_correlation_matrix", "portfolio_var_stressed", "EQUITY_SCENARIOS",
    "FXScenario", "FXSpotPosition", "FXForwardPosition", "FXOptionPosition",
    "FXPortfolioStress", "fx_correlation_matrix", "fx_var_stressed",
    "fx_vol_surface_shock", "FX_SCENARIOS", "G10_PAIRS", "EM_PAIRS", "ALL_PAIRS",
    "CommodityScenario", "CommodityFuturesCurve", "CommodityPortfolioStress",
    "commodity_correlation_matrix", "COMMODITY_SCENARIOS",
]
