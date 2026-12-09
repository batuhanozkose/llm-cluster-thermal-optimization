"""Lifecycle CAPEX/OPEX cost, PUE/WUE thermodynamics, and Green AI sustainability model.

Couples the physics-based GPU thermal resistance DeltaT_pkg(x) directly to:
  - Required coolant supply temperature T_in,req(x) <= T_limit - DeltaT_pkg(x)
  - Carnot-scaled chiller COP and climate-averaged water-side economizer fraction
  - Facility PUE, evaporative cooling tower WUE (from latent heat of vaporization),
    and Scope 2 operational CO2e emissions
  - Thermal throttling capacity penalty if T_max exceeds T_limit at T_in,min
  - Reliability/maintenance replacement penalty (significant for vapor chambers)
  - Mechanical clearance constraint x <= x_max and boundary-solution cost penalty
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.optimize import minimize_scalar

from .materials import MaterialSpec
from .thermal_model import ThermalSystemConfig, evaluate_analytical_stack


@dataclass(frozen=True)
class ClusterEconomicsConfig:
    """Datacenter economic, thermodynamic, and environmental parameters."""

    n_gpus: int = 1024  # 1,024-GPU LLM training cluster (128x 8-GPU nodes)
    lifetime_years: float = 4.0  # Typical hyperscale AI accelerator service life
    utilization_factor: float = 0.85  # 85% sustained training/inference utilization
    electricity_price_usd_kwh: float = 0.10  # Industrial datacenter tariff [$/kWh]
    grid_carbon_intensity_kg_kwh: float = 0.40  # US/global datacenter avg [kgCO2e/kWh]

    # Mechanical envelope constraint [m]
    x_min_m: float = 0.2e-3
    x_max_m: float = 3.0e-3  # 3.0 mm chassis / cold-plate stack clearance
    x_upper_search_m: float = 10.0e-3

    # Facility cooling plant thermodynamic parameters
    t_inlet_min_c: float = 12.0  # Chilled-water lower bound (dew-point safe)
    t_inlet_max_c: float = 45.0  # ASHRAE W45 warm-water upper bound
    t_condenser_c: float = 40.0  # Effective annual average chiller condensing temp
    dt_evap_approach_k: float = 5.0  # Evaporator heat exchanger approach
    chiller_eta_second_law: float = 0.48  # High-efficiency VFD centrifugal chiller
    t_economizer_midpoint_c: float = 26.0  # 50% annual free-cooling transition temp
    economizer_climate_spread_c: float = 5.5
    electrical_overhead_frac: float = 0.04  # UPS + PDU losses (PUE floor = 1.04)
    cdu_pump_power_frac: float = 0.025  # Direct-to-chip liquid pumping fraction

    # Evaporative water consumption (latent heat h_fg = 2.26 MJ/kg -> 1.59 L/kWh_th
    # x 1.25 cycles-of-concentration blowdown/drift = 1.98 L/kWh_th)
    latent_water_l_per_kwh_th: float = 1.98

    # Thermal throttling penalty when T_max > T_limit even at minimum T_inlet
    throttle_slope_per_k: float = 0.025  # 2.5% effective clock/throughput loss per K
    gpu_amortized_hourly_value_usd: float = 0.85  # Conservative amortized GPU value [$/hr]

    @property
    def operating_hours(self) -> float:
        return self.lifetime_years * 8760.0 * self.utilization_factor


def cooling_plant_metrics(
    dt_pkg_k: float,
    gpu_power_w: float,
    t_limit_c: float,
    econ: ClusterEconomicsConfig,
) -> Dict[str, float]:
    """Compute thermodynamic cooling power, PUE, WUE, and throttling loss from DeltaT_pkg."""
    # Required coolant inlet temperature to hold T_max <= T_limit
    t_in_ideal = t_limit_c - dt_pkg_k
    t_in_req = float(np.clip(t_in_ideal, econ.t_inlet_min_c, econ.t_inlet_max_c))

    # Residual peak junction temperature if T_in hits lower floor T_inlet_min
    t_max_adaptive_c = t_in_req + dt_pkg_k
    t_excess_k = max(0.0, t_max_adaptive_c - t_limit_c)

    # Carnot-scaled vapor-compression chiller COP
    t_evap_k = t_in_req + 273.15
    dt_lift_k = max(4.0, (econ.t_condenser_c - t_in_req) + econ.dt_evap_approach_k)
    cop_chiller = econ.chiller_eta_second_law * (t_evap_k / dt_lift_k)

    # Climate-averaged fraction of hours requiring active mechanical chiller
    z_ec = np.clip(
        (t_in_req - econ.t_economizer_midpoint_c) / econ.economizer_climate_spread_c,
        -40.0,
        40.0,
    )
    f_chiller = float(1.0 / (1.0 + np.exp(z_ec)))

    # Cooling tower / dry-cooler fan rejection overhead decreases with warmer water
    f_fan = 0.028 * (1.0 + 14.0 / max(7.0, t_in_req - 9.0))
    cooling_power_ratio = f_chiller / cop_chiller + econ.cdu_pump_power_frac + f_fan

    p_cool_w = gpu_power_w * cooling_power_ratio
    pue = 1.0 + econ.electrical_overhead_frac + cooling_power_ratio

    # Evaporative water fraction decreases sharply as supply water shifts to W32/W40/W45
    z_evap = np.clip((t_in_req - 32.0) / 5.0, -40.0, 40.0)
    f_evap = float(0.15 + 0.70 / (1.0 + np.exp(z_evap)))
    q_reject_kw = (gpu_power_w + p_cool_w) / 1000.0
    water_l_per_hr = f_evap * q_reject_kw * econ.latent_water_l_per_kwh_th
    wue_l_per_kwh_it = water_l_per_hr / (gpu_power_w / 1000.0)

    # Thermal throttling fraction (0 when T_max <= T_limit)
    throttle_frac = min(0.50, econ.throttle_slope_per_k * t_excess_k)

    return {
        "t_in_req_c": t_in_req,
        "t_max_adaptive_c": float(t_max_adaptive_c),
        "t_excess_k": float(t_excess_k),
        "cop_chiller": float(cop_chiller),
        "f_chiller": f_chiller,
        "cooling_power_ratio": float(cooling_power_ratio),
        "p_cool_w": float(p_cool_w),
        "pue": float(pue),
        "f_evap": f_evap,
        "water_l_per_hr": float(water_l_per_hr),
        "wue_l_per_kwh_it": float(wue_l_per_kwh_it),
        "throttle_frac": float(throttle_frac),
    }


def evaluate_lifecycle(
    material: MaterialSpec,
    thickness_m: float,
    thermal_cfg: ThermalSystemConfig = ThermalSystemConfig(),
    econ_cfg: ClusterEconomicsConfig = ClusterEconomicsConfig(),
    volumetric_cost_override: float | None = None,
) -> Dict[str, float]:
    """Compute complete per-GPU and 1,024-GPU cluster lifecycle cost, energy,
    carbon footprint, and water consumption for a given spreader thickness `x`.
    """
    therm = evaluate_analytical_stack(material, thickness_m, thermal_cfg)
    plant = cooling_plant_metrics(
        dt_pkg_k=therm["dt_pkg_max_k"],
        gpu_power_w=thermal_cfg.total_power_w,
        t_limit_c=thermal_cfg.t_limit_c,
        econ=econ_cfg,
    )

    # CAPEX: spreader material volume + fixed fabrication/metallization
    volume_cm3 = (thermal_cfg.spreader_area_m2 * 1e4) * (thickness_m * 1e2)
    c_vol = (
        material.volumetric_cost_usd_cm3
        if volumetric_cost_override is None
        else volumetric_cost_override
    )
    capex_usd = material.fixed_fab_cost_usd + c_vol * volume_cm3

    # Operational cooling energy & cost over lifecycle [per GPU]
    hours = econ_cfg.operating_hours
    e_it_kwh = (thermal_cfg.total_power_w / 1000.0) * hours
    e_cool_kwh = (plant["p_cool_w"] / 1000.0) * hours
    e_total_facility_kwh = e_it_kwh * plant["pue"]

    cooling_opex_usd = e_cool_kwh * econ_cfg.electricity_price_usd_kwh

    # Reliability / maintenance penalty (expected replacement + downtime events)
    hotspot_flux_w_cm2 = thermal_cfg.hotspot_flux_w_m2 * 1e-4
    lam_fail = material.annual_failure_rate(thickness_m, hotspot_flux_w_cm2)
    reliability_opex_usd = (
        lam_fail * econ_cfg.lifetime_years * material.failure_replacement_cost_usd
    )

    # Throttling compute-capacity penalty
    throttling_penalty_usd = (
        plant["throttle_frac"] * hours * econ_cfg.gpu_amortized_hourly_value_usd
    )

    # Total thermal-management lifecycle cost per GPU (objective function C(x))
    total_cost_usd = (
        capex_usd + cooling_opex_usd + reliability_opex_usd + throttling_penalty_usd
    )

    # Green AI metrics (per GPU and cluster-wide)
    co2_cool_kg = e_cool_kwh * econ_cfg.grid_carbon_intensity_kg_kwh
    co2_total_kg = e_total_facility_kwh * econ_cfg.grid_carbon_intensity_kg_kwh
    water_total_l = plant["water_l_per_hr"] * hours

    n = econ_cfg.n_gpus
    out = dict(therm)
    out.update(plant)
    out.update(
        {
            "thickness_mm": float(thickness_m * 1e3),
            "volume_cm3": float(volume_cm3),
            "capex_usd": float(capex_usd),
            "cooling_opex_usd": float(cooling_opex_usd),
            "reliability_opex_usd": float(reliability_opex_usd),
            "throttling_penalty_usd": float(throttling_penalty_usd),
            "total_cost_usd": float(total_cost_usd),
            "e_it_kwh": float(e_it_kwh),
            "e_cool_kwh": float(e_cool_kwh),
            "e_total_facility_kwh": float(e_total_facility_kwh),
            "co2_cool_kg": float(co2_cool_kg),
            "co2_total_kg": float(co2_total_kg),
            "water_total_l": float(water_total_l),
            # Cluster-level aggregates (e.g., 1,024 GPUs over 4 years)
            "cluster_total_cost_usd": float(total_cost_usd * n),
            "cluster_e_cool_mwh": float(e_cool_kwh * n / 1000.0),
            "cluster_co2_cool_tonnes": float(co2_cool_kg * n / 1000.0),
            "cluster_co2_total_tonnes": float(co2_total_kg * n / 1000.0),
            "cluster_water_million_l": float(water_total_l * n / 1e6),
        }
    )
    return out


def optimize_thickness(
    material: MaterialSpec,
    thermal_cfg: ThermalSystemConfig = ThermalSystemConfig(),
    econ_cfg: ClusterEconomicsConfig = ClusterEconomicsConfig(),
    volumetric_cost_override: float | None = None,
) -> Dict[str, object]:
    """Find both unconstrained optimum x_opt in [x_min, x_upper_search] and
    mechanically constrained optimum x_constrained in [x_min, x_max], reporting
    boundary activation and exact cost penalty when x_opt > x_max.
    """
    def obj(x_mm: float) -> float:
        return evaluate_lifecycle(
            material,
            x_mm * 1e-3,
            thermal_cfg,
            econ_cfg,
            volumetric_cost_override=volumetric_cost_override,
        )["total_cost_usd"]

    x_lo_mm = econ_cfg.x_min_m * 1e3
    x_hi_mm = econ_cfg.x_upper_search_m * 1e3
    x_max_mm = econ_cfg.x_max_m * 1e3

    # Coarse grid search to avoid any local-minimum trap (e.g., vapor chamber knee)
    grid = np.linspace(x_lo_mm, x_hi_mm, 80)
    vals = np.array([obj(float(x)) for x in grid])
    idx_best = int(np.argmin(vals))
    b_lo = float(grid[max(0, idx_best - 2)])
    b_hi = float(grid[min(len(grid) - 1, idx_best + 2)])
    res_unc = minimize_scalar(obj, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-4})
    x_opt_unc_mm = float(res_unc.x)
    unc_metrics = evaluate_lifecycle(
        material,
        x_opt_unc_mm * 1e-3,
        thermal_cfg,
        econ_cfg,
        volumetric_cost_override=volumetric_cost_override,
    )

    # Constrained optimization over [x_min, x_max]
    if x_opt_unc_mm <= x_max_mm:
        is_constrained = False
        x_opt_con_mm = x_opt_unc_mm
        con_metrics = unc_metrics
    else:
        grid_c = np.linspace(x_lo_mm, x_max_mm, 40)
        vals_c = np.array([obj(float(x)) for x in grid_c])
        idx_c = int(np.argmin(vals_c))
        c_lo = float(grid_c[max(0, idx_c - 2)])
        c_hi = float(grid_c[min(len(grid_c) - 1, idx_c + 2)])
        res_con = minimize_scalar(
            obj, bounds=(c_lo, c_hi), method="bounded", options={"xatol": 1e-4}
        )
        x_opt_con_mm = float(res_con.x)
        con_metrics = evaluate_lifecycle(
            material,
            x_opt_con_mm * 1e-3,
            thermal_cfg,
            econ_cfg,
            volumetric_cost_override=volumetric_cost_override,
        )
        is_constrained = True

    cost_penalty_usd = float(con_metrics["total_cost_usd"] - unc_metrics["total_cost_usd"])
    return {
        "material_key": material.key,
        "material_name": material.name,
        "x_opt_unconstrained_mm": x_opt_unc_mm,
        "x_opt_constrained_mm": x_opt_con_mm,
        "x_max_mm": x_max_mm,
        "is_constrained": is_constrained,
        "constraint_cost_penalty_usd": max(0.0, cost_penalty_usd),
        "unconstrained": unc_metrics,
        "constrained": con_metrics,
    }
