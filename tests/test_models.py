"""Comprehensive unit and physics verification tests for the thermal modeling,
lifecycle optimization, Green AI, and Monte Carlo sensitivity suite.

Verifies:
  - Material positivity, Umklapp temperature scaling, percolation jump
  - Exact analytical spreading limits (uniform source, semi-infinite, thin-plate 1/x)
  - 2D FVM energy conservation (< 1e-10), analytical cross-verification (< 0.2%),
    coupled full-stack consistency, and spatial grid convergence
  - Lifecycle optimization bounds, mechanical constraint penalties, and Green AI bounds
  - Monte Carlo seed determinism and physically consistent sensitivity directions
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from src.materials import (
    MATERIAL_CATALOG,
    get_material,
    graphene_ceramic_properties,
    silicon_conductivity,
)
from src.thermal_model import (
    ThermalSystemConfig,
    _orthotropic_disk_spreading_resistance,
    analytical_spreader_resistance,
    evaluate_analytical_stack,
    solve_2d_full_stack,
    solve_2d_spreader_only,
    thin_plate_asymptotic_resistance,
)
from src.cost_green_ai import (
    ClusterEconomicsConfig,
    evaluate_lifecycle,
    optimize_thickness,
)
from src.sensitivity import run_monte_carlo_analysis, run_oat_tornado_analysis


# ---------------------------------------------------------------------------
# 1. Material & Percolation Model Tests
# ---------------------------------------------------------------------------


def test_all_materials_positive_conductivity_and_properties():
    temps = np.linspace(300.0, 380.0, 9)
    for key, mat in MATERIAL_CATALOG.items():
        k_par, k_perp = mat.thermal_conductivity(temps, thickness_m=2.5e-3)
        assert np.all(k_par > 0.0), f"{key} k_par non-positive"
        assert np.all(k_perp > 0.0), f"{key} k_perp non-positive"
        assert mat.density_kg_m3 > 0.0
        assert mat.specific_heat_j_kg_k > 0.0
        assert mat.volumetric_cost_usd_cm3 > 0.0


def test_umklapp_phonon_temperature_degradation():
    """Phonon-dominated diamond and graphene-ceramic must decrease k(T) with T."""
    for key in ("cvd_diamond", "graphene_ceramic", "copper"):
        mat = get_material(key)
        k300_par, _ = mat.thermal_conductivity(300.0, thickness_m=2.5e-3)
        k380_par, _ = mat.thermal_conductivity(380.0, thickness_m=2.5e-3)
        assert k380_par < k300_par, f"{key} should exhibit dk/dT < 0 over 300-380 K"
    assert silicon_conductivity(380.0) < silicon_conductivity(300.0)


def test_graphene_ceramic_percolation_jump_and_bounds():
    p_low = graphene_ceramic_properties(0.10, 300.0)
    p_crit = graphene_ceramic_properties(0.20, 300.0)
    p_design = graphene_ceramic_properties(0.30, 300.0)
    p_high = graphene_ceramic_properties(0.45, 300.0)

    # Strong in-plane conductivity jump across percolation threshold phi_c = 0.20
    assert p_design["k_parallel"] > 3.0 * p_low["k_parallel"]
    assert p_design["k_parallel"] > p_crit["k_parallel"]
    assert p_design["anisotropy_ratio"] > 4.0

    # Dielectric insulation preserved at design point (~10^9 Ohm*cm), lost at excessive phi
    assert p_design["electrical_resistivity_ohm_cm"] > 1e8
    assert p_high["electrical_resistivity_ohm_cm"] < 1e3

    # Mechanical integrity remains high at design point and degrades at excessive loading
    assert p_design["mechanical_integrity"] > 0.85
    assert p_high["mechanical_integrity"] < 0.60


def test_vapor_chamber_thickness_activation_and_reliability():
    vc = get_material("vapor_chamber")
    k_thin, _ = vc.thermal_conductivity(330.0, thickness_m=0.5e-3)
    k_thick, _ = vc.thermal_conductivity(330.0, thickness_m=2.5e-3)
    assert k_thick > 3.0 * k_thin
    # Failure rate increases for thinner envelopes and higher heat flux
    assert vc.annual_failure_rate(0.8e-3, 200.0) > vc.annual_failure_rate(2.5e-3, 200.0)
    assert vc.annual_failure_rate(2.5e-3, 240.0) > vc.annual_failure_rate(2.5e-3, 140.0)


# ---------------------------------------------------------------------------
# 2. Analytical Spreading Resistance Limit Tests
# ---------------------------------------------------------------------------


def test_analytical_uniform_source_zero_spreading():
    """When source radius equals plate radius (a -> b), spreading resistance vanishes."""
    rs_max, rs_avg = _orthotropic_disk_spreading_resistance(
        source_radius_m=0.025,
        plate_radius_m=0.025,
        thickness_m=0.002,
        k_parallel=1000.0,
        k_perp=200.0,
        h_sink=30000.0,
    )
    assert rs_max == pytest.approx(0.0, abs=1e-12)
    assert rs_avg == pytest.approx(0.0, abs=1e-12)


def test_analytical_semi_infinite_exact_limit():
    """For small a/b and thick plate (tau -> inf), exact limits are:
    R_s_max -> 1 / (pi * k_eff * a) and R_s_avg -> 8 / (3 * pi^2 * k_eff * a).
    """
    a = 1.0e-3
    b = 40.0e-3  # eps = 0.025
    t = 0.20  # tau = 5.0 -> tanh(delta_n * tau) = 1.0
    k_par = 900.0
    k_perp = 400.0
    k_eff = np.sqrt(k_par * k_perp)  # 600 W/(m*K)

    rs_max, rs_avg = _orthotropic_disk_spreading_resistance(
        source_radius_m=a,
        plate_radius_m=b,
        thickness_m=t,
        k_parallel=k_par,
        k_perp=k_perp,
        h_sink=1e5,
    )
    exact_max = 1.0 / (np.pi * k_eff * a)
    exact_avg = 8.0 / (3.0 * np.pi**2 * k_eff * a)

    # Finite b/a = 40 introduces an O(a/b) ~ 2-3% finite-cylinder shift; verify < 5%
    assert abs(rs_max - exact_max) / exact_max < 0.05
    assert abs(rs_avg - exact_avg) / exact_avg < 0.05


def test_thin_plate_inverse_x_asymptotic_recovery():
    """In the thin-plate low-Biot regime (h*b^2 / (k_par*x) << delta_1^2),
    exact orthotropic spreading resistance recovers C_geom / (k_par * x).
    """
    gr = get_material("graphene_ceramic")
    # True low-Biot natural/forced air convection regime (fin parameter m^2*b^2 << 14.7)
    cfg_low_bi = ThermalSystemConfig(cold_plate_h_w_m2_k=100.0, tim2_resistance_m2_k_w=0.0)
    x_thin = 0.25e-3
    an = analytical_spreader_resistance(gr, x_thin, cfg_low_bi)
    asym = thin_plate_asymptotic_resistance(
        gr, x_thin, cfg_low_bi, temperature_k=an["t_spreader_mean_c"] + 273.15
    )
    rel_diff = abs(an["r_spread_max_k_w"] - float(asym["r_spread_asym_k_w"])) / an[
        "r_spread_max_k_w"
    ]
    assert rel_diff < 0.05


def test_anisotropic_physical_thermal_optimum_exists():
    """Anisotropic graphene-ceramic exhibits a true interior thermal minimum T_max(x)
    due to competition between lateral spreading (~1/x) and through-plane conduction (~x).
    """
    cfg = ThermalSystemConfig()
    gr = get_material("graphene_ceramic")
    t_thin = evaluate_analytical_stack(gr, 0.3e-3, cfg)["t_max_c"]
    t_mid = evaluate_analytical_stack(gr, 3.0e-3, cfg)["t_max_c"]
    t_thick = evaluate_analytical_stack(gr, 10.0e-3, cfg)["t_max_c"]
    assert t_mid < t_thin - 10.0
    assert t_mid < t_thick - 5.0


# ---------------------------------------------------------------------------
# 3. 2D Axisymmetric FVM PDE Solver Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mat_key", ["copper", "graphene_ceramic"])
def test_fvm_bare_spreader_matches_exact_analytical_constant_k(mat_key):
    """Verify 2D FVM bare-spreader solver reproduces exact Fourier-Bessel series to < 0.2%."""
    cfg = ThermalSystemConfig()
    mat = get_material(mat_key)
    x = 2.5e-3

    an = analytical_spreader_resistance(mat, x, cfg)
    fvm = solve_2d_spreader_only(
        mat,
        x,
        cfg,
        nr_zones=(24, 24, 28),
        nz=28,
        use_constant_k_at_t=an["t_spreader_mean_c"] + 273.15,
    )
    rel_err = abs(an["dt_bare_max_k"] - fvm["dt_bare_max_k"]) / an["dt_bare_max_k"]
    assert rel_err < 0.002, f"{mat_key}: rel_err={rel_err:.4%}"
    assert fvm["energy_balance_rel_err"] < 1e-10


@pytest.mark.parametrize("mat_key", list(MATERIAL_CATALOG.keys()))
def test_fvm_full_stack_energy_conservation_and_analytical_agreement(mat_key):
    """Verify exact energy balance (< 1e-10) and agreement with analytical stack (< 2 C)."""
    cfg = ThermalSystemConfig()
    mat = get_material(mat_key)
    x = 2.5e-3

    fvm = solve_2d_full_stack(mat, x, cfg)
    an = evaluate_analytical_stack(mat, x, cfg)

    assert fvm["energy_balance_rel_err"] < 1e-10
    assert abs(fvm["q_in_w"] - cfg.total_power_w) / cfg.total_power_w < 1e-6
    assert fvm["t_max_c"] > cfg.coolant_inlet_c
    assert fvm["dt_hotspot_k"] > 0.0
    assert abs(fvm["t_max_c"] - an["t_max_c"]) < 2.0


def test_fvm_spatial_grid_convergence():
    """Verify monotone spatial convergence across coarse -> medium -> fine meshes."""
    cfg = ThermalSystemConfig()
    gr = get_material("graphene_ceramic")
    x = 2.5e-3

    res_c = solve_2d_full_stack(gr, x, cfg, nr_zones=(12, 12, 14), nz_zones=(12, 2, 6))
    res_m = solve_2d_full_stack(gr, x, cfg, nr_zones=(24, 24, 28), nz_zones=(24, 4, 12))
    res_f = solve_2d_full_stack(gr, x, cfg, nr_zones=(48, 48, 56), nz_zones=(48, 8, 24))

    diff_cm = abs(res_m["t_max_c"] - res_c["t_max_c"])
    diff_mf = abs(res_f["t_max_c"] - res_m["t_max_c"])

    # Refinement reduces discretization error strictly and converges well below 0.25 C
    assert diff_mf < diff_cm
    assert diff_mf < 0.25
    assert res_f["energy_balance_rel_err"] < 1e-10


# ---------------------------------------------------------------------------
# 4. Lifecycle Cost, Mechanical Constraint & Green AI Tests
# ---------------------------------------------------------------------------


def test_lifecycle_metrics_positivity_and_physical_bounds():
    cfg = ThermalSystemConfig()
    econ = ClusterEconomicsConfig()
    for key, mat in MATERIAL_CATALOG.items():
        m = evaluate_lifecycle(mat, 2.5e-3, cfg, econ)
        assert m["capex_usd"] > 0.0
        assert m["cooling_opex_usd"] > 0.0
        assert m["total_cost_usd"] >= m["capex_usd"] + m["cooling_opex_usd"]
        assert 1.04 < m["pue"] < 1.60
        assert 0.1 < m["wue_l_per_kwh_it"] < 3.0
        assert m["cluster_co2_cool_tonnes"] > 0.0
        assert m["cluster_water_million_l"] > 0.0


def test_constrained_optimization_and_boundary_penalty():
    """Copper hits x_max = 3.0 mm and incurs a positive boundary cost penalty;
    Graphene-Ceramic sits comfortably inside x_max and wins total lifecycle cost.
    """
    cfg = ThermalSystemConfig()
    econ = ClusterEconomicsConfig(x_max_m=3.0e-3)

    opt_cu = optimize_thickness(get_material("copper"), cfg, econ)
    opt_gr = optimize_thickness(get_material("graphene_ceramic"), cfg, econ)
    opt_al = optimize_thickness(get_material("aluminum"), cfg, econ)
    opt_vc = optimize_thickness(get_material("vapor_chamber"), cfg, econ)
    opt_di = optimize_thickness(get_material("cvd_diamond"), cfg, econ)

    assert opt_cu["is_constrained"] is True
    assert opt_cu["x_opt_constrained_mm"] == pytest.approx(3.0, abs=1e-2)
    assert opt_cu["constraint_cost_penalty_usd"] > 0.0

    assert opt_gr["is_constrained"] is False
    assert econ.x_min_m * 1e3 <= opt_gr["x_opt_constrained_mm"] <= 3.0
    assert opt_gr["constraint_cost_penalty_usd"] == pytest.approx(0.0, abs=1e-9)

    # Graphene-ceramic outperforms all alternatives on constrained 4-yr lifecycle cost
    gr_cost = opt_gr["constrained"]["total_cost_usd"]
    assert gr_cost < opt_cu["constrained"]["total_cost_usd"]
    assert gr_cost < opt_al["constrained"]["total_cost_usd"]
    assert gr_cost < opt_vc["constrained"]["total_cost_usd"]
    assert gr_cost < opt_di["constrained"]["total_cost_usd"]


def test_economic_directional_consistency():
    """Higher electricity price increases x_opt; higher material cost decreases x_opt."""
    cfg = ThermalSystemConfig()
    gr = get_material("graphene_ceramic")

    e_low = ClusterEconomicsConfig(electricity_price_usd_kwh=0.06)
    e_high = ClusterEconomicsConfig(electricity_price_usd_kwh=0.18)
    assert (
        optimize_thickness(gr, cfg, e_high)["x_opt_unconstrained_mm"]
        > optimize_thickness(gr, cfg, e_low)["x_opt_unconstrained_mm"]
    )

    e_base = ClusterEconomicsConfig()
    x_cheap = optimize_thickness(gr, cfg, e_base, volumetric_cost_override=5.0)[
        "x_opt_unconstrained_mm"
    ]
    x_exp = optimize_thickness(gr, cfg, e_base, volumetric_cost_override=20.0)[
        "x_opt_unconstrained_mm"
    ]
    assert x_cheap > x_exp


# ---------------------------------------------------------------------------
# 5. Monte Carlo & Sensitivity Reproducibility Tests
# ---------------------------------------------------------------------------


def test_monte_carlo_reproducibility_and_sensitivity_signs():
    cfg = ThermalSystemConfig()
    econ = ClusterEconomicsConfig()
    mc1 = run_monte_carlo_analysis(n_samples=1500, seed=123, thermal_cfg=cfg, econ_cfg=econ)
    mc2 = run_monte_carlo_analysis(n_samples=1500, seed=123, thermal_cfg=cfg, econ_cfg=econ)

    assert mc1["summary"]["x_opt_unc_mean_mm"] == pytest.approx(
        mc2["summary"]["x_opt_unc_mean_mm"], rel=1e-12
    )
    assert mc1["summary"]["savings_vs_cu_mean_usd"] == pytest.approx(
        mc2["summary"]["savings_vs_cu_mean_usd"], rel=1e-12
    )
    assert 0.0 <= mc1["summary"]["prob_hit_xmax_constraint"] <= 1.0
    assert 0.0 <= mc1["summary"]["prob_positive_cost_savings_vs_cu"] <= 1.0

    # Verify physically expected monotonic Spearman directions
    sp_x = mc1["summary"]["spearman_x_opt"]
    sp_t = mc1["summary"]["spearman_tmax"]
    assert sp_x["Electricity Price ($/kWh)"] > 0.0
    assert sp_x["Gr-Ceramic Cost ($/cm³)"] < 0.0
    assert sp_x["Hotspot Flux (W/cm²)"] > 0.0
    assert sp_t["Hotspot Flux (W/cm²)"] > 0.0
    assert sp_t["Coolant / Ambient Temp (°C)"] > 0.0

    # OAT Tornado sanity check
    oat = run_oat_tornado_analysis(cfg, econ)
    assert len(oat["rows"]) == 5
    assert all(r["x_opt_swing_mm"] >= 0.0 for r in oat["rows"])
