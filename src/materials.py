"""Thermophysical material models for GPU heat spreader candidates.

Implements temperature-dependent thermal conductivity k(T), anisotropic
transport, percolation-threshold scaling for aligned graphene/h-BN ceramic
composites, and thickness-dependent effective properties for copper-water
vapor chambers. All thermal properties use SI units: W/(m*K), kg/m^3,
J/(kg*K), K, and m.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


T_REF_K = 300.0


def _softplus(x: np.ndarray | float, width: float) -> np.ndarray | float:
    """Smooth approximation to max(0, x) with transition scale `width`."""
    z = np.asarray(x, dtype=float) / width
    res = width * np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -60.0, 30.0))))
    return float(res) if np.ndim(x) == 0 else res


def _sigmoid(x: np.ndarray | float, width: float) -> np.ndarray | float:
    z = np.clip(np.asarray(x, dtype=float) / width, -60.0, 60.0)
    res = 1.0 / (1.0 + np.exp(-z))
    return float(res) if np.ndim(x) == 0 else res


def graphene_ceramic_properties(
    phi: np.ndarray | float,
    temperature_k: np.ndarray | float = T_REF_K,
    phi_c: float = 0.20,
    umklapp_exp: float = 0.85,
) -> Dict[str, np.ndarray | float]:
    """Compute anisotropic thermal conductivity, electrical resistivity, and
    mechanical integrity index of an aligned graphene / h-BN ceramic composite.

    Grounded in experimental thermal percolation findings (Kargar et al.,
    ACS Appl. Mater. Interfaces 2018: phi_c >= 0.20), hybrid graphene/h-BN
    tuning (Lewis et al., Mater. Res. Express 2019), and electrically
    insulating laminated h-BN/graphene films (k_par ~ 693-1200 W/(m*K),
    rho_e ~ 10^9 Ohm*cm).

    Parameters
    ----------
    phi : float or ndarray
        Graphene filler volume fraction in [0.0, 0.50].
    temperature_k : float or ndarray
        Local absolute temperature [K], valid over [280, 420] K.
    phi_c : float
        Thermal percolation threshold volume fraction (default 0.20).
    umklapp_exp : float
        Phonon-phonon Umklapp scattering temperature exponent (default 0.85).

    Returns
    -------
    dict with keys:
        k_parallel : in-plane thermal conductivity [W/(m*K)]
        k_perp : through-plane thermal conductivity [W/(m*K)]
        anisotropy_ratio : k_parallel / k_perp [-]
        electrical_resistivity_ohm_cm : bulk electrical resistivity [Ohm*cm]
        mechanical_integrity : normalized flexural strength index in (0, 1]
    """
    scalar_in = np.ndim(phi) == 0 and np.ndim(temperature_k) == 0
    phi_arr = np.clip(np.asarray(phi, dtype=float), 0.0, 0.55)
    T_arr = np.clip(np.asarray(temperature_k, dtype=float), 250.0, 500.0)

    # Sintered high-k AlN/h-BN ceramic matrix baseline (phi = 0):
    # AlN/h-BN textured ceramic exhibits k_m_par ~ 220 W/(m*K), k_m_perp ~ 160 W/(m*K)
    # (Element Six 2022 notes AlN ceramic at 200-300 W/(m*K); h-BN aids dielectric isolation).
    k_m_par = 210.0
    k_m_perp = 165.0

    # Pre-percolation Effective Medium Approximation (Kapitza-limited platelets)
    k_ema_par = k_m_par * (1.0 + 2.4 * phi_arr) / (1.0 - 0.55 * phi_arr)
    k_ema_perp = k_m_perp * (1.0 + 0.65 * phi_arr) / (1.0 - 0.25 * phi_arr)

    # Percolation-network enhancement above phi_c = 0.20 (Kargar et al., ACS AMI 2018)
    w = 0.018
    delta_phi = _softplus(phi_arr - phi_c, w)
    gate = _sigmoid(phi_arr - phi_c, w)

    # In-plane continuous graphene thermal highways (calibrated to ~1250 W/(m*K) at phi=0.30)
    k_perc_par = 2450.0 * (delta_phi / 0.25) ** 1.15 * gate

    # Through-plane rises modestly near percolation then degrades above phi > 0.30
    # due to cross-plane van der Waals Kapitza barriers and lamellar voids
    # (consistent with hot-pressed AlN-graphene anisotropy observations).
    k_perc_perp = 45.0 * (1.0 - np.exp(-delta_phi / 0.05)) * gate
    void_penalty = 1.0 - 0.55 * _softplus(phi_arr - 0.30, 0.025) / 0.20
    k_perp_300 = (k_ema_perp + k_perc_perp) * np.clip(void_penalty, 0.42, 1.0)
    k_par_300 = k_ema_par + k_perc_par

    # Phonon-phonon Umklapp scattering temperature dependence
    temp_factor = (T_REF_K / T_arr) ** umklapp_exp
    k_par = k_par_300 * temp_factor
    k_perp = k_perp_300 * (T_REF_K / T_arr) ** (0.65 * umklapp_exp)

    # Electrical resistivity [Ohm*cm]: h-BN encapsulation preserves insulation
    # (~10^9-10^13 Ohm*cm) up to phi ~ 0.34, then drops sharply upon electrical
    # shorting of graphene sheets.
    log10_rho = 13.0 - 11.0 * phi_arr - 7.5 * _sigmoid(phi_arr - 0.355, 0.016)
    rho_e = 10.0 ** log10_rho

    # Normalized mechanical flexural integrity (platelets toughen slightly near
    # phi ~ 0.15-0.25, then delaminate/embrittle above phi > 0.35).
    mech = 1.0 + 0.06 * np.exp(-((phi_arr - 0.20) / 0.09) ** 2) - 0.65 * _sigmoid(
        phi_arr - 0.37, 0.035
    )
    mech = np.clip(mech, 0.20, 1.06)

    aniso = k_par / k_perp
    if scalar_in:
        return {
            "k_parallel": float(k_par),
            "k_perp": float(k_perp),
            "anisotropy_ratio": float(aniso),
            "electrical_resistivity_ohm_cm": float(rho_e),
            "mechanical_integrity": float(mech),
        }
    return {
        "k_parallel": k_par,
        "k_perp": k_perp,
        "anisotropy_ratio": aniso,
        "electrical_resistivity_ohm_cm": rho_e,
        "mechanical_integrity": mech,
    }


@dataclass(frozen=True)
class MaterialSpec:
    """Physical, thermal, economic, and reliability parameters for a heat spreader."""

    key: str
    name: str
    short_label: str
    is_anisotropic: bool
    is_dielectric: bool
    density_kg_m3: float
    specific_heat_j_kg_k: float
    volumetric_cost_usd_cm3: float
    fixed_fab_cost_usd: float
    annual_failure_rate_base: float
    failure_replacement_cost_usd: float
    graphene_phi: float = 0.0
    k_par_300_override: float | None = None
    k_perp_300_override: float | None = None
    color: str = "#0072B2"

    def thermal_conductivity(
        self,
        temperature_k: np.ndarray | float = T_REF_K,
        thickness_m: float = 0.0025,
    ) -> Tuple[np.ndarray | float, np.ndarray | float]:
        """Return (k_parallel, k_perp) in W/(m*K) at `temperature_k` and `thickness_m`."""
        T = np.clip(np.asarray(temperature_k, dtype=float), 250.0, 500.0)
        scalar = np.ndim(temperature_k) == 0

        if self.key == "copper":
            # OFHC Copper (Ho, Powell & Liley 1972): 401 W/(m*K) at 300 K
            k_base = 401.0 if self.k_par_300_override is None else self.k_par_300_override
            k = k_base - 0.068 * (T - T_REF_K)
            k_par, k_perp = k, k
        elif self.key == "aluminum":
            # Pure Aluminum (Ho, Powell & Liley 1972): 237 W/(m*K) at 300 K
            k_base = 237.0 if self.k_par_300_override is None else self.k_par_300_override
            k = k_base + 0.015 * (T - T_REF_K)
            k_par, k_perp = k, k
        elif self.key == "cvd_diamond":
            # Polycrystalline CVD thermal-grade diamond (Element Six 2022)
            k_base = 1800.0 if self.k_par_300_override is None else self.k_par_300_override
            k = k_base * (T_REF_K / T) ** 1.25
            k_par, k_perp = k, k
        elif self.key == "vapor_chamber":
            # Copper-water vapor chamber effective continuum model
            # Below ~1.35 mm, vapor-core viscous pressure drop collapses two-phase spreading
            x_mm = thickness_m * 1e3
            vc_activation = _sigmoid(x_mm - 1.35, 0.25)
            t_factor = 0.90 + 0.10 * np.exp(-((T - 335.0) / 45.0) ** 2)
            k_max = 2600.0 if self.k_par_300_override is None else self.k_par_300_override
            k_par = (400.0 + (k_max - 400.0) * vc_activation) * t_factor
            k_perp_base = 240.0 if self.k_perp_300_override is None else self.k_perp_300_override
            # Thin wall/wick conduction dominates cross-plane resistance
            k_perp = (k_perp_base * (0.75 + 0.25 * vc_activation)) * t_factor
        elif self.key == "graphene_ceramic":
            props = graphene_ceramic_properties(self.graphene_phi, T)
            k_par = np.asarray(props["k_parallel"], dtype=float)
            k_perp = np.asarray(props["k_perp"], dtype=float)
            if self.k_par_300_override is not None:
                ref_props = graphene_ceramic_properties(self.graphene_phi, T_REF_K)
                k_par = k_par * (self.k_par_300_override / float(ref_props["k_parallel"]))
            if self.k_perp_300_override is not None:
                ref_props = graphene_ceramic_properties(self.graphene_phi, T_REF_K)
                k_perp = k_perp * (self.k_perp_300_override / float(ref_props["k_perp"]))
        else:
            raise ValueError(f"Unknown material key: {self.key}")

        k_par = np.maximum(k_par, 1.0)
        k_perp = np.maximum(k_perp, 1.0)
        if scalar:
            return float(k_par), float(k_perp)
        return k_par, k_perp

    def annual_failure_rate(self, thickness_m: float, hotspot_flux_w_cm2: float) -> float:
        """Expected annual failure/degradation rate [1/yr] for reliability OPEX."""
        if self.annual_failure_rate_base <= 0.0:
            return 0.0
        x_mm = thickness_m * 1e3
        # For vapor chambers, thin envelopes (<1.5 mm) accelerate NCG sensitivity
        # and high local flux (>160 W/cm^2) elevates capillary dryout risk.
        thin_mult = 1.0 + 3.5 * _sigmoid(1.35 - x_mm, 0.22)
        flux_mult = 1.0 + 1.8 * _sigmoid(hotspot_flux_w_cm2 - 190.0, 25.0)
        return float(self.annual_failure_rate_base * thin_mult * flux_mult)


# Okabe-Ito colorblind-safe palette
MATERIAL_CATALOG: Dict[str, MaterialSpec] = {
    "copper": MaterialSpec(
        key="copper",
        name="Pure Copper (OFHC Cu)",
        short_label="Copper (Cu)",
        is_anisotropic=False,
        is_dielectric=False,
        density_kg_m3=8960.0,
        specific_heat_j_kg_k=385.0,
        volumetric_cost_usd_cm3=0.45,
        fixed_fab_cost_usd=8.0,
        annual_failure_rate_base=0.0,
        failure_replacement_cost_usd=0.0,
        color="#D55E00",
    ),
    "aluminum": MaterialSpec(
        key="aluminum",
        name="Aluminum (Pure Al)",
        short_label="Aluminum (Al)",
        is_anisotropic=False,
        is_dielectric=False,
        density_kg_m3=2700.0,
        specific_heat_j_kg_k=897.0,
        volumetric_cost_usd_cm3=0.18,
        fixed_fab_cost_usd=5.0,
        annual_failure_rate_base=0.0,
        failure_replacement_cost_usd=0.0,
        color="#56B4E9",
    ),
    "cvd_diamond": MaterialSpec(
        key="cvd_diamond",
        name="CVD Synthetic Diamond",
        short_label="CVD Diamond",
        is_anisotropic=False,
        is_dielectric=True,
        density_kg_m3=3515.0,
        specific_heat_j_kg_k=510.0,
        volumetric_cost_usd_cm3=110.0,
        fixed_fab_cost_usd=120.0,
        annual_failure_rate_base=0.0,
        failure_replacement_cost_usd=0.0,
        color="#CC79A7",
    ),
    "vapor_chamber": MaterialSpec(
        key="vapor_chamber",
        name="Copper-Water Vapor Chamber",
        short_label="Vapor Chamber",
        is_anisotropic=True,
        is_dielectric=False,
        density_kg_m3=4200.0,
        specific_heat_j_kg_k=650.0,
        volumetric_cost_usd_cm3=3.20,
        fixed_fab_cost_usd=35.0,
        annual_failure_rate_base=0.032,
        failure_replacement_cost_usd=480.0,
        color="#E69F00",
    ),
    "graphene_ceramic": MaterialSpec(
        key="graphene_ceramic",
        name="Graphene-Ceramic (AlN/h-BN)",
        short_label="Graphene-Ceramic",
        is_anisotropic=True,
        is_dielectric=True,
        density_kg_m3=2850.0,
        specific_heat_j_kg_k=760.0,
        volumetric_cost_usd_cm3=9.5,
        fixed_fab_cost_usd=22.0,
        annual_failure_rate_base=0.002,
        failure_replacement_cost_usd=350.0,
        graphene_phi=0.30,
        color="#009E73",
    ),
}


def get_material(key: str) -> MaterialSpec:
    """Retrieve a MaterialSpec by key."""
    if key not in MATERIAL_CATALOG:
        raise KeyError(f"Unknown material '{key}'. Options: {list(MATERIAL_CATALOG)}")
    return MATERIAL_CATALOG[key]


def silicon_conductivity(temperature_k: np.ndarray | float = T_REF_K) -> np.ndarray | float:
    """Temperature-dependent thermal conductivity of monocrystalline silicon [W/(m*K)]."""
    T = np.clip(np.asarray(temperature_k, dtype=float), 250.0, 500.0)
    k_si = 148.0 * (T_REF_K / T) ** 1.30
    return float(k_si) if np.ndim(temperature_k) == 0 else k_si
