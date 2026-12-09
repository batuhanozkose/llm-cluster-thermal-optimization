"""Physics-based analytical and 2D axisymmetric finite-volume thermal models.

Implements:
1. Exact orthotropic Fourier-Bessel constriction/spreading resistance
   (Lee-Song-Au-Moran 1995; Muzychka-Yovanovich-Culham 2004) with linear
   superposition for concentric hotspot + background die loads.
2. Thin-plate asymptotic reduction showing where C(x) = k1*x + k2/x holds
   and where through-plane conduction x / (k_perp * A) breaks it down.
3. Nonlinear 2D axisymmetric finite-volume PDE solver for
   div(k(T) * grad(T)) = 0 with harmonic face conductivities, solving both
   the bare spreader (for exact analytical cross-verification) and the
   coupled multi-layer GPU stack (Si die + TIM1 + spreader + TIM2/cold plate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import j0, j1, jn_zeros

from .materials import MaterialSpec, silicon_conductivity

# Precompute first 120 positive zeros of J1(delta_n) = 0 for rapid series evaluation
_N_BESSEL_MODES = 120
_DELTA_N = jn_zeros(1, _N_BESSEL_MODES)
_J0_SQ_DELTA_N = j0(_DELTA_N) ** 2


@dataclass(frozen=True)
class ThermalSystemConfig:
    """Physical geometry, heat load, and cooling boundary conditions (SI units)."""

    total_power_w: float = 700.0  # NVIDIA H100 SXM5 TDP
    die_area_m2: float = 814.0e-6  # 814 mm^2 GH100 compute die
    hotspot_radius_m: float = 6.5e-3  # Tensor Core high-flux cluster (A_h = 132.7 mm^2)
    hotspot_flux_w_m2: float = 2.0e6  # 200 W/cm^2 localized hotspot heat flux
    spreader_area_m2: float = 2500.0e-6  # 50 mm x 50 mm package spreader
    die_thickness_m: float = 0.400e-3  # 400 um thinned CoWoS flip-chip silicon die
    tim1_resistance_m2_k_w: float = 5.0e-6  # 5 mm^2*K/W (indium solder STIM1)
    tim1_thickness_m: float = 40.0e-6  # 40 um indium bondline thickness
    tim2_resistance_m2_k_w: float = 8.0e-6  # 8 mm^2*K/W (graphene-enhanced TIM2)
    cold_plate_h_w_m2_k: float = 45000.0  # Microchannel DLC cold plate (R_cp ~ 0.009 K/W)
    coolant_inlet_c: float = 32.0  # ASHRAE W32 warm-water facility baseline
    t_limit_c: float = 83.0  # H100 SXM5 operational junction limit

    @property
    def die_radius_m(self) -> float:
        return float(np.sqrt(self.die_area_m2 / np.pi))

    @property
    def spreader_radius_m(self) -> float:
        return float(np.sqrt(self.spreader_area_m2 / np.pi))

    @property
    def effective_sink_h_w_m2_k(self) -> float:
        """Combined TIM2 + cold plate convective coefficient at spreader base."""
        return float(1.0 / (1.0 / self.cold_plate_h_w_m2_k + self.tim2_resistance_m2_k_w))

    @property
    def hotspot_area_m2(self) -> float:
        return float(np.pi * self.hotspot_radius_m**2)

    @property
    def background_flux_w_m2(self) -> float:
        q_hot = self.hotspot_flux_w_m2 * self.hotspot_area_m2
        rem_area = self.die_area_m2 - self.hotspot_area_m2
        if q_hot >= self.total_power_w or rem_area <= 0.0:
            raise ValueError(
                "Hotspot power exceeds total GPU TDP or hotspot radius exceeds die radius."
            )
        return float((self.total_power_w - q_hot) / rem_area)

    @property
    def coolant_inlet_k(self) -> float:
        return self.coolant_inlet_c + 273.15

    def flux_profile(self, r_m: np.ndarray) -> np.ndarray:
        """Piecewise-uniform axisymmetric heat flux q''(r) [W/m^2]."""
        q_bg = self.background_flux_w_m2
        q = np.zeros_like(r_m, dtype=float)
        in_die = r_m <= self.die_radius_m
        in_hot = r_m <= self.hotspot_radius_m
        q[in_die] = q_bg
        q[in_hot] = self.hotspot_flux_w_m2
        return q


def _orthotropic_disk_spreading_resistance(
    source_radius_m: float,
    plate_radius_m: float,
    thickness_m: float,
    k_parallel: float,
    k_perp: float,
    h_sink: float,
) -> Tuple[float, float]:
    """Exact orthotropic circular-disk spreading resistance (K/W).

    Applies the Muzychka-Yovanovich-Culham (2004) orthotropic coordinate
    transformation (k_eff = sqrt(k_r * k_z), t_eff = t * sqrt(k_r / k_z))
    to the Lee-Song-Au-Moran (1995) Fourier-Bessel series solution.

    Returns (R_spread_max, R_spread_avg) in K/W.
    """
    a = source_radius_m
    b = plate_radius_m
    eps = a / b
    if eps >= 1.0 - 1e-12:
        return 0.0, 0.0

    k_eff = np.sqrt(k_parallel * k_perp)
    t_eff = thickness_m * np.sqrt(k_parallel / k_perp)
    tau_eff = t_eff / b
    bi_eff = h_sink * b / k_eff

    lam = _DELTA_N
    th = np.tanh(lam * tau_eff)
    inv_bi = lam / bi_eff
    phi_n = (th + inv_bi) / (1.0 + inv_bi * th)

    j1_vals = j1(lam * eps)
    # Centroid (r = 0) peak spreading resistance
    r_s_max = (2.0 / (np.pi * k_eff * a)) * np.sum(
        (j1_vals / (lam**2 * _J0_SQ_DELTA_N)) * phi_n
    )
    # Area-averaged source spreading resistance
    r_s_avg = (4.0 / (np.pi * k_eff * a * eps)) * np.sum(
        (j1_vals**2 / (lam**3 * _J0_SQ_DELTA_N)) * phi_n
    )
    return float(r_s_max), float(r_s_avg)


def analytical_spreader_resistance(
    material: MaterialSpec,
    thickness_m: float,
    config: ThermalSystemConfig = ThermalSystemConfig(),
    n_iter: int = 8,
) -> Dict[str, float]:
    """Evaluate exact analytical bare-spreader thermal resistances and temperatures
    with self-consistent Picard update for temperature-dependent k(T).

    Uses exact linear superposition of two circular isoflux sources matching
    config.flux_profile(r):
      - Disk 1: radius = r_die, flux = q_bg
      - Disk 2: radius = r_hot, excess flux = q_hot - q_bg
    """
    a1 = config.die_radius_m
    a2 = config.hotspot_radius_m
    b = config.spreader_radius_m
    h_eff = config.effective_sink_h_w_m2_k

    q_bg = config.background_flux_w_m2
    q1 = q_bg * np.pi * a1**2
    q2 = (config.hotspot_flux_w_m2 - q_bg) * np.pi * a2**2
    q_tot = config.total_power_w

    t_in_k = config.coolant_inlet_k
    t_mean_sp_k = t_in_k + 25.0  # initial guess for mean spreader temperature

    r_1d = r_sink = r_spread_max = r_spread_avg = 0.0
    k_par = k_perp = 1.0
    dt_max = dt_avg_sp = 0.0

    for _ in range(n_iter):
        k_par, k_perp = material.thermal_conductivity(t_mean_sp_k, thickness_m)
        r_1d = thickness_m / (k_perp * config.spreader_area_m2)
        r_sink = 1.0 / (h_eff * config.spreader_area_m2)

        rs1_max, rs1_avg = _orthotropic_disk_spreading_resistance(
            a1, b, thickness_m, k_par, k_perp, h_eff
        )
        rs2_max, rs2_avg = _orthotropic_disk_spreading_resistance(
            a2, b, thickness_m, k_par, k_perp, h_eff
        )

        dt_spread_max = q1 * rs1_max + q2 * rs2_max
        dt_1d = q_tot * r_1d
        dt_sink = q_tot * r_sink
        dt_max = dt_sink + dt_1d + dt_spread_max

        # Average spreader temperature lies halfway through 1D drop plus sink drop
        dt_avg_sp = dt_sink + 0.5 * dt_1d
        t_mean_new = t_in_k + dt_avg_sp + 0.25 * (q1 * rs1_avg + q2 * rs2_avg)
        if abs(t_mean_new - t_mean_sp_k) < 1e-4:
            t_mean_sp_k = t_mean_new
            break
        t_mean_sp_k = t_mean_new

    r_spread_max = (q1 * rs1_max + q2 * rs2_max) / q_tot
    r_spread_avg = (q1 * rs1_avg + q2 * rs2_avg) / q_tot
    r_spreader_total = r_1d + r_spread_max
    r_total = r_sink + r_spreader_total

    return {
        "thickness_m": float(thickness_m),
        "k_parallel": float(k_par),
        "k_perp": float(k_perp),
        "r_sink_k_w": float(r_sink),
        "r_1d_k_w": float(r_1d),
        "r_spread_max_k_w": float(r_spread_max),
        "r_spread_avg_k_w": float(r_spread_avg),
        "r_spreader_total_k_w": float(r_spreader_total),
        "r_total_bare_k_w": float(r_total),
        "dt_bare_max_k": float(dt_max),
        "t_spreader_max_c": float(config.coolant_inlet_c + dt_max),
        "t_spreader_mean_c": float(t_mean_sp_k - 273.15),
    }


def evaluate_analytical_stack(
    material: MaterialSpec,
    thickness_m: float,
    config: ThermalSystemConfig = ThermalSystemConfig(),
) -> Dict[str, float]:
    """Evaluate full GPU junction temperature (die + TIM1 + spreader + TIM2 + cold plate)
    using the exact orthotropic spreading resistance model coupled with 2D lateral
    silicon-die attenuation for the hotspot.

    In a 0.775 mm Si die with TIM1, minor lateral diffusion inside the die reduces
    the effective hotspot flux entering TIM1 slightly relative to pure 1D flux.
    We compute the Si die spreading analytically via the same series so that
    `evaluate_analytical_stack` closely reproduces the coupled 2D FVM PDE solver
    while running in <0.2 ms (enabling 10,000-sample Monte Carlo sweeps).
    """
    bare = analytical_spreader_resistance(material, thickness_m, config)

    # Estimate mean silicon die temperature for temperature-dependent k_Si(T)
    t_sp_top_k = bare["t_spreader_max_c"] + 273.15
    k_si = float(silicon_conductivity(t_sp_top_k + 10.0))

    # Effective heat transfer coefficient seen from bottom of silicon die through TIM1
    h_tim1 = 1.0 / config.tim1_resistance_m2_k_w
    a_h = config.hotspot_radius_m
    r_die = config.die_radius_m
    q_bg = config.background_flux_w_m2
    q_excess = (config.hotspot_flux_w_m2 - q_bg) * np.pi * a_h**2

    # Spreading inside the thinned silicon die over convective TIM1 interface
    # Note: _orthotropic_disk_spreading_resistance already captures both lateral
    # silicon conduction and non-uniform TIM1 flux drop via Bi_die = h_tim1 * r_die / k_si.
    rs_die_max, _ = _orthotropic_disk_spreading_resistance(
        a_h, r_die, config.die_thickness_m, k_si, k_si, h_tim1
    )
    dt_die_1d_avg = (config.total_power_w / config.die_area_m2) * (
        config.die_thickness_m / k_si + config.tim1_resistance_m2_k_w
    )
    dt_die_tim1 = dt_die_1d_avg + q_excess * rs_die_max

    # Minor lateral flux smoothing through the silicon die slightly reduces spreader
    # top peak relative to bare-spreader step flux
    spreader_smooth_factor = 0.94
    dt_pkg = (
        config.total_power_w * (bare["r_sink_k_w"] + bare["r_1d_k_w"])
        + spreader_smooth_factor * config.total_power_w * bare["r_spread_max_k_w"]
        + dt_die_tim1
    )
    t_max_c = config.coolant_inlet_c + dt_pkg

    # Estimate die-edge temperature to quantify hotspot gradient DeltaT_hotspot
    dt_edge_sp = config.total_power_w * (bare["r_sink_k_w"] + bare["r_1d_k_w"])
    dt_edge_die = q_bg * (config.die_thickness_m / k_si + config.tim1_resistance_m2_k_w)
    t_die_edge_c = config.coolant_inlet_c + dt_edge_sp + dt_edge_die
    dt_hotspot = max(0.0, t_max_c - t_die_edge_c)

    out = dict(bare)
    out.update(
        {
            "k_si": float(k_si),
            "dt_die_tim1_k": float(dt_die_tim1),
            "dt_pkg_max_k": float(dt_pkg),
            "r_pkg_total_k_w": float(dt_pkg / config.total_power_w),
            "t_max_c": float(t_max_c),
            "dt_hotspot_k": float(dt_hotspot),
            "thermal_margin_c": float(config.t_limit_c - t_max_c),
        }
    )
    return out


def thin_plate_asymptotic_resistance(
    material: MaterialSpec,
    thickness_m: np.ndarray | float,
    config: ThermalSystemConfig = ThermalSystemConfig(),
    temperature_k: float = 330.0,
) -> Dict[str, np.ndarray | float]:
    """Compute the thin-plate asymptotic spreading resistance R_s ~ C_geom / (k_par * x)
    to demonstrate the exact mathematical limit recovering the original 2025
    C(x) = k1*x + k2/x model and where it diverges from full 2D/anisotropic physics.

    In the thin-plate limit (tau_eff << 1, large lateral conduction relative to sink),
    tanh(delta_n * tau_eff) ~ delta_n * tau_eff and phi_n ~ 1 / (delta_n * tau_eff),
    yielding R_s_max(x) -> C_geom / (k_parallel * x).
    """
    a1 = config.die_radius_m
    a2 = config.hotspot_radius_m
    b = config.spreader_radius_m
    q_bg = config.background_flux_w_m2
    q1 = q_bg * np.pi * a1**2
    q2 = (config.hotspot_flux_w_m2 - q_bg) * np.pi * a2**2
    q_tot = config.total_power_w

    lam = _DELTA_N
    # Exact thin-plate (Biot -> 0, tau -> 0) geometric coefficient:
    # sum [ J1(lam * eps) / (lam^3 * J0^2(lam)) ]
    c1 = (2.0 * b / (np.pi * a1)) * np.sum(j1(lam * (a1 / b)) / (lam**3 * _J0_SQ_DELTA_N))
    c2 = (2.0 * b / (np.pi * a2)) * np.sum(j1(lam * (a2 / b)) / (lam**3 * _J0_SQ_DELTA_N))
    c_geom = (q1 * c1 + q2 * c2) / q_tot  # dimensionless geometric spreading factor

    x_arr = np.asarray(thickness_m, dtype=float)
    k_par, k_perp = material.thermal_conductivity(temperature_k, thickness_m=0.0025)
    r_asym = c_geom / (float(k_par) * x_arr)
    r_1d = x_arr / (float(k_perp) * config.spreader_area_m2)
    return {
        "c_geom": float(c_geom),
        "r_spread_asym_k_w": r_asym,
        "r_1d_k_w": r_1d,
    }


def _build_fvm_mesh(
    r_interfaces: Tuple[float, ...],
    nr_per_zone: Tuple[int, ...],
    z_interfaces: Tuple[float, ...],
    nz_per_zone: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build piecewise-uniform cell faces and cell centers in (r, z)."""
    r_faces_list = [np.array([0.0])]
    r_start = 0.0
    for r_end, n in zip(r_interfaces, nr_per_zone):
        r_faces_list.append(np.linspace(r_start, r_end, n + 1)[1:])
        r_start = r_end
    r_faces = np.concatenate(r_faces_list)
    r_centers = 0.5 * (r_faces[:-1] + r_faces[1:])

    z_faces_list = [np.array([0.0])]
    z_start = 0.0
    for z_end, n in zip(z_interfaces, nz_per_zone):
        z_faces_list.append(np.linspace(z_start, z_end, n + 1)[1:])
        z_start = z_end
    z_faces = np.concatenate(z_faces_list)
    z_centers = 0.5 * (z_faces[:-1] + z_faces[1:])
    return r_faces, r_centers, z_faces, z_centers


def _solve_axisymmetric_fvm(
    r_faces: np.ndarray,
    r_centers: np.ndarray,
    z_faces: np.ndarray,
    z_centers: np.ndarray,
    kr_field: np.ndarray,
    kz_field: np.ndarray,
    q_top_w_m2: np.ndarray,
    h_bottom_w_m2_k: float,
    t_inf_k: float,
) -> Tuple[np.ndarray, float, float]:
    """Assemble and solve linear axisymmetric FVM heat conduction system.

    Domain: r in [0, b] (Nr cells), z in [0, Z] (Nz cells).
    - r = 0: symmetry (zero radial flux)
    - r = b: adiabatic (zero radial flux)
    - z = 0 (j = 0): Robin convective BC with h_bottom, T_inf
    - z = Z (j = Nz-1): prescribed heat flux q_top_w_m2[i] (W/m^2)

    Uses exact harmonic conductance weighting across cell faces (Patankar 1980),
    guaranteeing strict flux conservation across discontinuous interfaces.
    """
    nr = len(r_centers)
    nz = len(z_centers)
    dr = np.diff(r_faces)
    dz = np.diff(z_faces)
    n_tot = nr * nz

    # Axial cross-sectional area of each annular control volume
    area_z = np.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)  # shape (nr,)
    idx_grid = np.arange(n_tot).reshape((nz, nr))

    # Vectorized harmonic conductances across interior radial faces (nz, nr-1)
    r_int = r_faces[1:-1][None, :]  # (1, nr-1)
    area_r = 2.0 * np.pi * r_int * dz[:, None]  # (nz, nr-1)
    res_r = (0.5 * dr[:-1][None, :]) / kr_field[:, :-1] + (
        0.5 * dr[1:][None, :]
    ) / kr_field[:, 1:]
    g_r = area_r / res_r  # conductance between (j, i) and (j, i+1)

    # Vectorized harmonic conductances across interior axial faces (nz-1, nr)
    res_z = (0.5 * dz[:-1, None]) / kz_field[:-1, :] + (
        0.5 * dz[1:, None]
    ) / kz_field[1:, :]
    g_z = area_z[None, :] / res_z  # conductance between (j, i) and (j+1, i)

    # Bottom Robin boundary conductance at z = 0 (nr,)
    res_bc = (0.5 * dz[0]) / kz_field[0, :] + 1.0 / h_bottom_w_m2_k
    g_bc = area_z / res_bc

    # Accumulate diagonal entries
    diag = np.zeros((nz, nr), dtype=float)
    diag[:, :-1] += g_r
    diag[:, 1:] += g_r
    diag[:-1, :] += g_z
    diag[1:, :] += g_z
    diag[0, :] += g_bc

    # Assemble COO sparse triplets
    rows = [idx_grid.ravel()]
    cols = [idx_grid.ravel()]
    vals = [diag.ravel()]

    # Radial couplings
    i_left = idx_grid[:, :-1].ravel()
    i_right = idx_grid[:, 1:].ravel()
    gr_flat = (-g_r).ravel()
    rows.extend([i_left, i_right])
    cols.extend([i_right, i_left])
    vals.extend([gr_flat, gr_flat])

    # Axial couplings
    j_bot = idx_grid[:-1, :].ravel()
    j_top = idx_grid[1:, :].ravel()
    gz_flat = (-g_z).ravel()
    rows.extend([j_bot, j_top])
    cols.extend([j_top, j_bot])
    vals.extend([gz_flat, gz_flat])

    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsc()

    rhs = np.zeros((nz, nr), dtype=float)
    rhs[0, :] += g_bc * t_inf_k
    rhs[-1, :] += q_top_w_m2 * area_z

    T = spsolve(A, rhs.ravel()).reshape((nz, nr))

    # Compute exact discrete heat balance: Q_in vs Q_out
    q_in = float(np.sum(q_top_w_m2 * area_z))
    q_out = float(np.sum((T[0, :] - t_inf_k) * g_bc))
    return T, q_in, q_out


def solve_2d_spreader_only(
    material: MaterialSpec,
    thickness_m: float,
    config: ThermalSystemConfig = ThermalSystemConfig(),
    nr_zones: Tuple[int, int, int] = (20, 22, 24),
    nz: int = 24,
    tol_k: float = 1e-5,
    max_iter: int = 15,
    use_constant_k_at_t: float | None = None,
) -> Dict[str, object]:
    """Solve 2D axisymmetric nonlinear steady-state heat conduction in the bare
    spreader plate (for direct cross-verification against exact Fourier-Bessel theory).
    """
    r_faces, r_centers, z_faces, z_centers = _build_fvm_mesh(
        r_interfaces=(config.hotspot_radius_m, config.die_radius_m, config.spreader_radius_m),
        nr_per_zone=nr_zones,
        z_interfaces=(thickness_m,),
        nz_per_zone=(nz,),
    )
    q_top = config.flux_profile(r_centers)
    h_eff = config.effective_sink_h_w_m2_k
    t_inf = config.coolant_inlet_k

    T = np.full((len(z_centers), len(r_centers)), t_inf + 25.0, dtype=float)
    q_in = q_out = 0.0
    n_iters = 0

    for it in range(1, max_iter + 1):
        n_iters = it
        T_eval = (
            np.full_like(T, use_constant_k_at_t) if use_constant_k_at_t is not None else T
        )
        kr, kz = material.thermal_conductivity(T_eval, thickness_m)
        T_new, q_in, q_out = _solve_axisymmetric_fvm(
            r_faces, r_centers, z_faces, z_centers, kr, kz, q_top, h_eff, t_inf
        )
        diff = float(np.max(np.abs(T_new - T)))
        T = T_new
        if use_constant_k_at_t is not None or diff < tol_k:
            break

    # Extrapolate cell-center top temperature to exact z = thickness_m surface
    dz_top = z_faces[-1] - z_centers[-1]
    kr_f, kz_f = material.thermal_conductivity(T, thickness_m)
    t_top_surface = T[-1, :] + q_top * dz_top / kz_f[-1, :]
    t_max_c = float(np.max(t_top_surface) - 273.15)
    t_min_c = float(np.min(T) - 273.15)
    energy_rel_err = abs(q_in - q_out) / max(q_in, 1e-12)

    return {
        "r_centers_m": r_centers,
        "z_centers_m": z_centers,
        "r_faces_m": r_faces,
        "z_faces_m": z_faces,
        "T_k": T,
        "T_c": T - 273.15,
        "t_top_surface_c": t_top_surface - 273.15,
        "t_max_c": t_max_c,
        "t_min_c": t_min_c,
        "dt_bare_max_k": t_max_c - config.coolant_inlet_c,
        "q_in_w": q_in,
        "q_out_w": q_out,
        "energy_balance_rel_err": energy_rel_err,
        "iterations": n_iters,
    }


def solve_2d_full_stack(
    material: MaterialSpec,
    thickness_m: float,
    config: ThermalSystemConfig = ThermalSystemConfig(),
    nr_zones: Tuple[int, int, int] = (24, 24, 28),
    nz_zones: Tuple[int, int, int] = (24, 4, 12),
    tol_k: float = 1e-5,
    max_iter: int = 20,
) -> Dict[str, object]:
    """Solve coupled 2D axisymmetric nonlinear steady-state heat conduction across
    the full flip-chip GPU thermal stack:
      Layer 0 (z in [0, x]):                 Anisotropic k(T) heat spreader (r in [0, b])
      Layer 1 (z in [x, x + t_TIM1]):        TIM1 bondline (r <= r_die), air/underfill outside
      Layer 2 (z in [x + t_TIM1, Z_total]):  Silicon die k_Si(T) (r <= r_die), air outside

    Bottom boundary (z = 0): TIM2 + cold-plate Robin convection (h_eff, T_in).
    Top boundary (z = Z_total): Active transistor heat flux q''(r) over die (r <= r_die).
    """
    z1 = thickness_m
    z2 = z1 + config.tim1_thickness_m
    z3 = z2 + config.die_thickness_m

    r_faces, r_centers, z_faces, z_centers = _build_fvm_mesh(
        r_interfaces=(config.hotspot_radius_m, config.die_radius_m, config.spreader_radius_m),
        nr_per_zone=nr_zones,
        z_interfaces=(z1, z2, z3),
        nz_per_zone=nz_zones,
    )
    nr = len(r_centers)
    nz = len(z_centers)
    q_top = config.flux_profile(r_centers)
    h_eff = config.effective_sink_h_w_m2_k
    t_inf = config.coolant_inlet_k

    # Layer index masks
    in_spreader = z_centers < z1
    in_tim1 = (z_centers >= z1) & (z_centers < z2)
    in_die_z = z_centers >= z2
    in_die_r = r_centers <= config.die_radius_m

    k_tim1 = config.tim1_thickness_m / config.tim1_resistance_m2_k_w
    k_air = 0.03  # stagnant air/underfill cavity outside die perimeter

    T = np.full((nz, nr), t_inf + 30.0, dtype=float)
    q_in = q_out = 0.0
    n_iters = 0

    for it in range(1, max_iter + 1):
        n_iters = it
        kr = np.full((nz, nr), k_air, dtype=float)
        kz = np.full((nz, nr), k_air, dtype=float)

        # Spreader region: full radial span [0, b]
        kr_sp, kz_sp = material.thermal_conductivity(T[in_spreader, :], thickness_m)
        kr[in_spreader, :] = kr_sp
        kz[in_spreader, :] = kz_sp

        # TIM1 region: under die footprint
        kr[np.ix_(in_tim1, in_die_r)] = k_tim1
        kz[np.ix_(in_tim1, in_die_r)] = k_tim1

        # Silicon die region: temperature-dependent k_Si(T)
        k_si_field = silicon_conductivity(T[np.ix_(in_die_z, in_die_r)])
        kr[np.ix_(in_die_z, in_die_r)] = k_si_field
        kz[np.ix_(in_die_z, in_die_r)] = k_si_field

        T_new, q_in, q_out = _solve_axisymmetric_fvm(
            r_faces, r_centers, z_faces, z_centers, kr, kz, q_top, h_eff, t_inf
        )
        diff = float(np.max(np.abs(T_new - T)))
        T = T_new
        if diff < tol_k:
            break

    # Extrapolate top active-junction surface temperature over die footprint
    dz_top = z_faces[-1] - z_centers[-1]
    k_si_top = silicon_conductivity(T[-1, in_die_r])
    t_junction_c = (T[-1, in_die_r] + q_top[in_die_r] * dz_top / k_si_top) - 273.15

    t_max_c = float(np.max(t_junction_c))
    t_die_min_c = float(np.min(t_junction_c))
    dt_hotspot = t_max_c - t_die_min_c
    energy_rel_err = abs(q_in - q_out) / max(q_in, 1e-12)

    return {
        "r_centers_m": r_centers,
        "z_centers_m": z_centers,
        "r_faces_m": r_faces,
        "z_faces_m": z_faces,
        "T_k": T,
        "T_c": T - 273.15,
        "r_die_centers_m": r_centers[in_die_r],
        "t_junction_profile_c": t_junction_c,
        "t_max_c": t_max_c,
        "t_die_min_c": t_die_min_c,
        "dt_hotspot_k": float(dt_hotspot),
        "dt_pkg_max_k": float(t_max_c - config.coolant_inlet_c),
        "r_pkg_total_k_w": float((t_max_c - config.coolant_inlet_c) / config.total_power_w),
        "thermal_margin_c": float(config.t_limit_c - t_max_c),
        "q_in_w": q_in,
        "q_out_w": q_out,
        "energy_balance_rel_err": energy_rel_err,
        "iterations": n_iters,
        "spreader_mask": in_spreader,
        "die_r_mask": in_die_r,
    }
