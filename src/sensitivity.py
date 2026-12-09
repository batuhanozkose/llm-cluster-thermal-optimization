"""Monte Carlo uncertainty propagation (10,000 samples) and global/local
sensitivity analysis for LLM GPU heat spreader optimization.

Evaluates parameter uncertainty across:
  1. Electricity price p_e [USD/kWh]
  2. Graphene-ceramic volumetric manufacturing cost c_vol [USD/cm^3]
  3. Localized Tensor Core hotspot heat flux q''_h [W/cm^2]
  4. Ambient / facility coolant reference temperature T_in [C]
  5. Graphene-ceramic in-plane thermal conductivity k_par(300K) [W/(m*K)]

Uses exact vectorized orthotropic Fourier-Bessel evaluation across a dense
thickness grid so all 10,000 samples execute deterministically in ~2-3 seconds.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict
import numpy as np
from scipy.special import j1
from scipy.stats import spearmanr

from .cost_green_ai import ClusterEconomicsConfig, optimize_thickness
from .materials import get_material, silicon_conductivity
from .thermal_model import ThermalSystemConfig, _DELTA_N, _J0_SQ_DELTA_N


def _vectorized_dt_pkg(
    x_grid_m: np.ndarray,
    k_par: np.ndarray,
    k_perp: np.ndarray,
    q_hot_w_m2: np.ndarray,
    t_in_c: np.ndarray,
    cfg: ThermalSystemConfig,
) -> np.ndarray:
    """Vectorized computation of DeltaT_pkg(sample, x) for N samples and M thicknesses.

    Shapes:
      x_grid_m : (M,)
      k_par, k_perp, q_hot_w_m2, t_in_c : (N,)
    Returns:
      dt_pkg : (N, M) [K]
    """
    a1 = cfg.die_radius_m
    a2 = cfg.hotspot_radius_m
    b = cfg.spreader_radius_m
    h_eff = cfg.effective_sink_h_w_m2_k
    q_tot = cfg.total_power_w
    a_h = cfg.hotspot_area_m2

    # Per-sample power split matching exact linear superposition
    q_bg = (q_tot - q_hot_w_m2 * a_h) / (cfg.die_area_m2 - a_h)  # (N,)
    q1 = q_bg * np.pi * a1**2
    q2 = (q_hot_w_m2 - q_bg) * np.pi * a2**2

    # 1D + sink resistances
    r_sink = 1.0 / (h_eff * cfg.spreader_area_m2)  # scalar
    r_1d = x_grid_m[None, :] / (k_perp[:, None] * cfg.spreader_area_m2)  # (N, M)

    # Orthotropic spreading series using 80 modes (converged to <1e-4 relative error)
    n_modes = 80
    lam = _DELTA_N[:n_modes]
    j0_sq = _J0_SQ_DELTA_N[:n_modes]
    w1 = j1(lam * (a1 / b)) / (lam**2 * j0_sq)  # (K,)
    w2 = j1(lam * (a2 / b)) / (lam**2 * j0_sq)  # (K,)

    k_eff = np.sqrt(k_par * k_perp)  # (N,)
    aniso_sqrt = np.sqrt(k_par / k_perp)  # (N,)
    tau_eff = (x_grid_m[None, :] / b) * aniso_sqrt[:, None]  # (N, M)
    bi_eff = h_eff * b / k_eff  # (N,)

    # Compute spreading resistance in memory-efficient chunks of samples
    n_samples = len(k_par)
    m_thick = len(x_grid_m)
    rs1_max = np.empty((n_samples, m_thick), dtype=float)
    rs2_max = np.empty((n_samples, m_thick), dtype=float)

    chunk = 1000
    for start in range(0, n_samples, chunk):
        end = min(n_samples, start + chunk)
        tau_c = tau_eff[start:end, :, None]  # (C, M, 1)
        inv_bi_c = lam[None, None, :] / bi_eff[start:end, None, None]  # (C, 1, K)
        th = np.tanh(tau_c * lam[None, None, :])  # (C, M, K)
        phi_n = (th + inv_bi_c) / (1.0 + inv_bi_c * th)
        keff_c = k_eff[start:end, None]
        rs1_max[start:end, :] = (2.0 / (np.pi * keff_c * a1)) * np.tensordot(
            phi_n, w1, axes=([-1], [0])
        )
        rs2_max[start:end, :] = (2.0 / (np.pi * keff_c * a2)) * np.tensordot(
            phi_n, w2, axes=([-1], [0])
        )

    dt_spread = q1[:, None] * rs1_max + q2[:, None] * rs2_max

    # Silicon die + TIM1 hotspot drop (vectorized per sample)
    t_si_est_k = (t_in_c + 273.15) + 40.0
    k_si = np.asarray(silicon_conductivity(t_si_est_k), dtype=float)  # (N,)
    h_tim1 = 1.0 / cfg.tim1_resistance_m2_k_w
    tau_die = cfg.die_thickness_m / a1
    bi_die = h_tim1 * a1 / k_si  # (N,)
    th_die = np.tanh(lam * tau_die)  # (K,)
    inv_bi_die = lam[None, :] / bi_die[:, None]  # (N, K)
    phi_die = (th_die[None, :] + inv_bi_die) / (1.0 + inv_bi_die * th_die[None, :])
    w_die = j1(lam * (a2 / a1)) / (lam**2 * j0_sq)
    rs_die_max = (2.0 / (np.pi * k_si * a2)) * (phi_die @ w_die)

    dt_die_1d_avg = (q_tot / cfg.die_area_m2) * (
        cfg.die_thickness_m / k_si + cfg.tim1_resistance_m2_k_w
    )
    dt_die_tim1 = dt_die_1d_avg + q2 * rs_die_max  # (N,)

    return q_tot * (r_sink + r_1d) + 0.94 * dt_spread + dt_die_tim1[:, None]


def _vectorized_total_cost(
    x_grid_m: np.ndarray,
    dt_pkg: np.ndarray,
    c_vol: np.ndarray,
    c_fixed: float,
    p_elec: np.ndarray,
    t_cond_shift: np.ndarray,
    rel_opex: float,
    cfg: ThermalSystemConfig,
    econ: ClusterEconomicsConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized lifecycle total cost C(sample, x) and required T_in(sample, x)."""
    t_in_req = np.clip(cfg.t_limit_c - dt_pkg, econ.t_inlet_min_c, econ.t_inlet_max_c)
    t_excess = np.maximum(0.0, t_in_req + dt_pkg - cfg.t_limit_c)

    t_cond = econ.t_condenser_c + t_cond_shift[:, None]
    t_econ_mid = econ.t_economizer_midpoint_c + 0.75 * t_cond_shift[:, None]

    dt_lift = np.maximum(4.0, (t_cond - t_in_req) + econ.dt_evap_approach_k)
    cop = econ.chiller_eta_second_law * (t_in_req + 273.15) / dt_lift

    z_ec = np.clip((t_in_req - t_econ_mid) / econ.economizer_climate_spread_c, -40.0, 40.0)
    f_chiller = 1.0 / (1.0 + np.exp(z_ec))
    f_fan = 0.028 * (1.0 + 14.0 / np.maximum(7.0, t_in_req - 9.0))

    p_cool_w = cfg.total_power_w * (f_chiller / cop + econ.cdu_pump_power_frac + f_fan)
    hours = econ.operating_hours
    cooling_opex = (p_cool_w / 1000.0) * hours * p_elec[:, None]

    vol_cm3 = (cfg.spreader_area_m2 * 1e4) * (x_grid_m * 1e2)  # (M,)
    capex = c_fixed + c_vol[:, None] * vol_cm3[None, :]

    throttle_frac = np.minimum(0.50, econ.throttle_slope_per_k * t_excess)
    throttle_pen = throttle_frac * hours * econ.gpu_amortized_hourly_value_usd

    total_cost = capex + cooling_opex + rel_opex + throttle_pen
    return total_cost, t_in_req


def run_monte_carlo_analysis(
    n_samples: int = 10000,
    seed: int = 42,
    thermal_cfg: ThermalSystemConfig = ThermalSystemConfig(),
    econ_cfg: ClusterEconomicsConfig = ClusterEconomicsConfig(),
) -> Dict[str, object]:
    """Run deterministic 10,000-sample Monte Carlo uncertainty & sensitivity study.

    Compares Graphene-Ceramic against Pure Copper baseline across realistic
    joint variations in electricity tariff, composite manufacturing cost,
    hotspot heat flux, facility coolant/climate temperature, and composite k_par.
    """
    rng = np.random.default_rng(seed)
    gr = get_material("graphene_ceramic")
    cu = get_material("copper")

    # 1. Sample uncertain input distributions
    # Electricity tariff [$/kWh]: log-normal centered near $0.10/kWh (range $0.045-$0.24)
    p_elec = np.clip(rng.lognormal(mean=np.log(0.10), sigma=0.32, size=n_samples), 0.045, 0.25)
    # Graphene-ceramic volumetric cost [$/cm^3]: triangular (5.0, 9.5, 19.0)
    c_vol_gr = rng.triangular(left=5.0, mode=9.5, right=19.0, size=n_samples)
    # Hotspot heat flux [W/cm^2]: Normal(200, 25) clipped to [130, 280]
    q_hot_w_cm2 = np.clip(rng.normal(200.0, 25.0, size=n_samples), 130.0, 280.0)
    q_hot_w_m2 = q_hot_w_cm2 * 1e4
    # Facility coolant inlet / ambient temperature variation [C]: Normal(32, 4.5) clipped [20, 42]
    t_in_c = np.clip(rng.normal(32.0, 4.5, size=n_samples), 20.0, 42.0)
    t_cond_shift = t_in_c - 32.0  # warmer inlet correlates with warmer ambient rejection
    # Graphene-ceramic k_par(300K) [W/(m*K)]: Normal(1260, 140) clipped [850, 1650]
    k_par_300 = np.clip(rng.normal(1260.0, 140.0, size=n_samples), 850.0, 1650.0)
    # Coupled cross-plane k_perp(300K) around 240 W/(m*K)
    k_perp_300 = np.clip(
        240.0 * (k_par_300 / 1260.0) ** 0.30 + rng.normal(0, 15, n_samples), 175.0, 300.0
    )

    # Temperature-adjusted conductivities at representative spreader operating temp (~335 K)
    t_op_k = t_in_c + 273.15 + 24.0
    k_par_gr = k_par_300 * (300.0 / t_op_k) ** 0.85
    k_perp_gr = k_perp_300 * (300.0 / t_op_k) ** (0.85 * 0.65)

    k_cu = 401.0 - 0.068 * (t_op_k - 300.0)

    # Dense thickness search grid: 0.2 to 8.0 mm (157 points, 0.05 mm resolution)
    # with parabolic 3-point vertex refinement for smooth continuous x_opt
    x_grid_mm = np.linspace(0.2, 8.0, 157)
    x_grid_m = x_grid_mm * 1e-3
    dx_mm = float(x_grid_mm[1] - x_grid_mm[0])
    con_mask = x_grid_mm <= (econ_cfg.x_max_m * 1e3 + 1e-9)

    def _parabolic_argmin(grid_mm: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.argmin(values, axis=1)
        n_rows, n_cols = values.shape
        x_star = grid_mm[idx].astype(float)
        interior = (idx > 0) & (idx < n_cols - 1)
        rows_i = np.where(interior)[0]
        idx_i = idx[rows_i]
        y_m = values[rows_i, idx_i - 1]
        y_0 = values[rows_i, idx_i]
        y_p = values[rows_i, idx_i + 1]
        denom = y_m - 2.0 * y_0 + y_p
        delta = np.where(denom > 1e-12, 0.5 * (y_m - y_p) / denom, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        x_star[rows_i] = grid_mm[idx_i] + delta * dx_mm
        return idx, x_star

    # Evaluate Graphene-Ceramic across grid
    dt_gr = _vectorized_dt_pkg(x_grid_m, k_par_gr, k_perp_gr, q_hot_w_m2, t_in_c, thermal_cfg)
    rel_gr = (
        gr.annual_failure_rate_base * econ_cfg.lifetime_years * gr.failure_replacement_cost_usd
    )
    cost_gr, _ = _vectorized_total_cost(
        x_grid_m, dt_gr, c_vol_gr, gr.fixed_fab_cost_usd, p_elec, t_cond_shift, rel_gr,
        thermal_cfg, econ_cfg
    )

    # Unconstrained & constrained optima for Graphene-Ceramic
    idx_unc, x_opt_unc_mm = _parabolic_argmin(x_grid_mm, cost_gr)
    cost_gr_unc = cost_gr[np.arange(n_samples), idx_unc]

    cost_gr_con_grid = cost_gr[:, con_mask]
    x_con_mm_grid = x_grid_mm[con_mask]
    idx_con, x_opt_con_mm = _parabolic_argmin(x_con_mm_grid, cost_gr_con_grid)
    cost_gr_con = cost_gr_con_grid[np.arange(n_samples), idx_con]

    # Peak hotspot temperature at fixed-inlet T_in draw using constrained optimum thickness
    dt_gr_at_opt = dt_gr[np.arange(n_samples), idx_con]
    t_max_gr_c = t_in_c + dt_gr_at_opt

    # Evaluate Pure Copper baseline across full grid (for unconstrained constraint check)
    # and constrained optimum (x <= x_max)
    dt_cu_all = _vectorized_dt_pkg(x_grid_m, k_cu, k_cu, q_hot_w_m2, t_in_c, thermal_cfg)
    c_vol_cu = np.full(n_samples, cu.volumetric_cost_usd_cm3)
    cost_cu_all, _ = _vectorized_total_cost(
        x_grid_m, dt_cu_all, c_vol_cu, cu.fixed_fab_cost_usd, p_elec, t_cond_shift, 0.0,
        thermal_cfg, econ_cfg
    )
    x_opt_cu_unc_mm = x_grid_mm[np.argmin(cost_cu_all, axis=1)]
    cost_cu_grid = cost_cu_all[:, con_mask]
    idx_cu = np.argmin(cost_cu_grid, axis=1)
    cost_cu_opt = cost_cu_grid[np.arange(n_samples), idx_cu]
    t_max_cu_c = t_in_c + dt_cu_all[:, con_mask][np.arange(n_samples), idx_cu]

    # Savings vs Copper baseline (per GPU over 4 years)
    savings_usd = cost_cu_opt - cost_gr_con
    delta_tmax_c = t_max_cu_c - t_max_gr_c  # positive = Gr-Ceramic runs cooler than Cu
    prob_constrained_3mm = float(np.mean(x_opt_unc_mm > (econ_cfg.x_max_m * 1e3)))
    prob_constrained_2mm = float(np.mean(x_opt_unc_mm > 2.0))
    prob_cu_constrained_3mm = float(np.mean(x_opt_cu_unc_mm > (econ_cfg.x_max_m * 1e3)))
    prob_cost_saving = float(np.mean(savings_usd > 0.0))

    # Spearman rank correlation sensitivity indices
    inputs = {
        "Electricity Price ($/kWh)": p_elec,
        "Gr-Ceramic Cost ($/cm³)": c_vol_gr,
        "Hotspot Flux (W/cm²)": q_hot_w_cm2,
        "Coolant / Ambient Temp (°C)": t_in_c,
        "Gr-Ceramic k_∥ (W/m·K)": k_par_300,
    }
    spearman_x_opt = {}
    spearman_tmax = {}
    spearman_savings = {}
    for label, arr in inputs.items():
        spearman_x_opt[label] = float(spearmanr(arr, x_opt_unc_mm).statistic)
        spearman_tmax[label] = float(spearmanr(arr, t_max_gr_c).statistic)
        spearman_savings[label] = float(spearmanr(arr, savings_usd).statistic)

    summary = {
        "n_samples": n_samples,
        "seed": seed,
        "x_max_mm": float(econ_cfg.x_max_m * 1e3),
        "x_opt_unc_mean_mm": float(np.mean(x_opt_unc_mm)),
        "x_opt_unc_std_mm": float(np.std(x_opt_unc_mm)),
        "x_opt_unc_median_mm": float(np.median(x_opt_unc_mm)),
        "x_opt_unc_p05_mm": float(np.percentile(x_opt_unc_mm, 5)),
        "x_opt_unc_p95_mm": float(np.percentile(x_opt_unc_mm, 95)),
        "prob_hit_xmax_constraint": prob_constrained_3mm,
        "prob_hit_2mm_ihs_constraint": prob_constrained_2mm,
        "prob_cu_hit_xmax_constraint": prob_cu_constrained_3mm,
        "prob_positive_cost_savings_vs_cu": prob_cost_saving,
        "savings_vs_cu_mean_usd": float(np.mean(savings_usd)),
        "savings_vs_cu_std_usd": float(np.std(savings_usd)),
        "savings_vs_cu_p05_usd": float(np.percentile(savings_usd, 5)),
        "savings_vs_cu_p95_usd": float(np.percentile(savings_usd, 95)),
        "tmax_gr_mean_c": float(np.mean(t_max_gr_c)),
        "tmax_gr_std_c": float(np.std(t_max_gr_c)),
        "tmax_cu_mean_c": float(np.mean(t_max_cu_c)),
        "delta_tmax_mean_c": float(np.mean(delta_tmax_c)),
        "spearman_x_opt": spearman_x_opt,
        "spearman_tmax": spearman_tmax,
        "spearman_savings": spearman_savings,
    }

    return {
        "summary": summary,
        "samples": {
            "p_elec": p_elec,
            "c_vol_gr": c_vol_gr,
            "q_hot_w_cm2": q_hot_w_cm2,
            "t_in_c": t_in_c,
            "k_par_300": k_par_300,
            "x_opt_unc_mm": x_opt_unc_mm,
            "x_opt_con_mm": x_opt_con_mm,
            "savings_usd": savings_usd,
            "t_max_gr_c": t_max_gr_c,
            "t_max_cu_c": t_max_cu_c,
            "cost_gr_unc": cost_gr_unc,
            "cost_gr_con": cost_gr_con,
            "cost_cu_opt": cost_cu_opt,
        },
    }


def run_oat_tornado_analysis(
    thermal_cfg: ThermalSystemConfig = ThermalSystemConfig(),
    econ_cfg: ClusterEconomicsConfig = ClusterEconomicsConfig(),
) -> Dict[str, object]:
    """One-at-a-Time (OAT) deterministic Tornado sensitivity swings around nominal
    for unconstrained x_opt [mm] and fixed-inlet peak junction temperature T_max [C].
    """
    gr = get_material("graphene_ceramic")
    base_res = optimize_thickness(gr, thermal_cfg, econ_cfg)
    base_x = float(base_res["x_opt_unconstrained_mm"])
    base_t = float(base_res["constrained"]["t_max_c"])

    # (label, low_kwargs, high_kwargs) representing ~5th and ~95th percentile swings
    perturbations = [
        (
            "Electricity Price\n($0.06 – $0.18 /kWh)",
            {"econ": replace(econ_cfg, electricity_price_usd_kwh=0.06)},
            {"econ": replace(econ_cfg, electricity_price_usd_kwh=0.18)},
        ),
        (
            "Gr-Ceramic Cost\n($5.5 – $17 /cm³)",
            {"c_vol": 5.5},
            {"c_vol": 17.0},
        ),
        (
            "Hotspot Heat Flux\n(160 – 240 W/cm²)",
            {"therm": replace(thermal_cfg, hotspot_flux_w_m2=1.6e6)},
            {"therm": replace(thermal_cfg, hotspot_flux_w_m2=2.4e6)},
        ),
        (
            "Coolant / Ambient Temp\n(25 – 39 °C)",
            {
                "therm": replace(thermal_cfg, coolant_inlet_c=25.0),
                "econ": replace(
                    econ_cfg,
                    t_condenser_c=33.0,
                    t_economizer_midpoint_c=21.0,
                ),
            },
            {
                "therm": replace(thermal_cfg, coolant_inlet_c=39.0),
                "econ": replace(
                    econ_cfg,
                    t_condenser_c=47.0,
                    t_economizer_midpoint_c=31.0,
                ),
            },
        ),
        (
            "Gr-Ceramic k_∥\n(1000 – 1500 W/m·K)",
            {"mat": replace(gr, k_par_300_override=1000.0)},
            {"mat": replace(gr, k_par_300_override=1500.0)},
        ),
    ]

    rows = []
    for label, lo_kw, hi_kw in perturbations:
        r_lo = optimize_thickness(
            lo_kw.get("mat", gr),
            lo_kw.get("therm", thermal_cfg),
            lo_kw.get("econ", econ_cfg),
            volumetric_cost_override=lo_kw.get("c_vol"),
        )
        r_hi = optimize_thickness(
            hi_kw.get("mat", gr),
            hi_kw.get("therm", thermal_cfg),
            hi_kw.get("econ", econ_cfg),
            volumetric_cost_override=hi_kw.get("c_vol"),
        )
        rows.append(
            {
                "parameter": label,
                "x_opt_low_mm": float(r_lo["x_opt_unconstrained_mm"]),
                "x_opt_high_mm": float(r_hi["x_opt_unconstrained_mm"]),
                "x_opt_swing_mm": abs(
                    float(r_hi["x_opt_unconstrained_mm"]) - float(r_lo["x_opt_unconstrained_mm"])
                ),
                "tmax_low_c": float(r_lo["constrained"]["t_max_c"]),
                "tmax_high_c": float(r_hi["constrained"]["t_max_c"]),
                "tmax_swing_c": abs(
                    float(r_hi["constrained"]["t_max_c"]) - float(r_lo["constrained"]["t_max_c"])
                ),
            }
        )

    return {
        "base_x_opt_mm": base_x,
        "base_t_max_c": base_t,
        "rows": rows,
    }
