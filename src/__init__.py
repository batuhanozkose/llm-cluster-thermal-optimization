"""Physics-based thermal modeling, lifecycle optimization, and Green AI analysis
for heat spreaders in high-density LLM GPU clusters."""

from .materials import (
    MATERIAL_CATALOG,
    MaterialSpec,
    get_material,
    graphene_ceramic_properties,
)
from .thermal_model import (
    ThermalSystemConfig,
    analytical_spreader_resistance,
    evaluate_analytical_stack,
    solve_2d_full_stack,
    solve_2d_spreader_only,
)
from .cost_green_ai import (
    ClusterEconomicsConfig,
    evaluate_lifecycle,
    optimize_thickness,
)
from .sensitivity import run_monte_carlo_analysis, run_oat_tornado_analysis

__all__ = [
    "MATERIAL_CATALOG",
    "MaterialSpec",
    "get_material",
    "graphene_ceramic_properties",
    "ThermalSystemConfig",
    "analytical_spreader_resistance",
    "evaluate_analytical_stack",
    "solve_2d_full_stack",
    "solve_2d_spreader_only",
    "ClusterEconomicsConfig",
    "evaluate_lifecycle",
    "optimize_thickness",
    "run_monte_carlo_analysis",
    "run_oat_tornado_analysis",
]
