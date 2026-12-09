#!/usr/bin/env python3
"""Master reproducible simulation and figure-generation runner.

Executes the complete physics-based thermal, lifecycle cost, Monte Carlo
sensitivity, and Green AI cluster analysis pipeline with fixed random seeds,
writes all structured summary tables to `results/`, and generates all six
publication-quality figures (300 DPI PNG + vector PDF) in `figures/`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.materials import MATERIAL_CATALOG, get_material, graphene_ceramic_properties
from src.thermal_model import (
    ThermalSystemConfig,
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

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

MATERIAL_ORDER = ["aluminum", "copper", "graphene_ceramic", "vapor_chamber", "cvd_diamond"]


def configure_matplotlib() -> None:
    """Apply clean, publication-grade typography and layout defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.30,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: 2D Axisymmetric Temperature Field (Cu vs. Graphene-Ceramic)
# ---------------------------------------------------------------------------


def generate_fig1_thermal_profile_2d(
    tcfg: ThermalSystemConfig,
    x_eval_m: float = 2.5e-3,
) -> dict:
    cu = get_material("copper")
    gr = get_material("graphene_ceramic")

    sol_cu = solve_2d_full_stack(cu, x_eval_m, tcfg, nr_zones=(32, 32, 36), nz_zones=(30, 5, 14))
    sol_gr = solve_2d_full_stack(gr, x_eval_m, tcfg, nr_zones=(32, 32, 36), nz_zones=(30, 5, 14))

    fig = plt.figure(figsize=(11.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.05], hspace=0.40, wspace=0.26)
    ax_cu = fig.add_subplot(gs[0, 0])
    ax_gr = fig.add_subplot(gs[0, 1])
    ax_rad = fig.add_subplot(gs[1, :])

    vmin = tcfg.coolant_inlet_c
    vmax = max(sol_cu["t_max_c"], sol_gr["t_max_c"])

    def plot_cross_section(ax: plt.Axes, sol: dict, title: str):
        r_mm = sol["r_faces_m"] * 1e3
        z_mm = sol["z_faces_m"] * 1e3
        T_c = sol["T_c"].copy()
        # Mask stagnant air region outside die above spreader for visual clarity
        z_c_mm = sol["z_centers_m"] * 1e3
        r_c_mm = sol["r_centers_m"] * 1e3
        air_mask = (z_c_mm[:, None] >= x_eval_m * 1e3) & (r_c_mm[None, :] > tcfg.die_radius_m * 1e3)
        T_masked = np.ma.masked_where(air_mask, T_c)

        # Mirror r to [-b, +b] for full axisymmetric cross-section view
        r_full_faces = np.concatenate([-r_mm[:0:-1], r_mm])
        T_full = np.concatenate([T_masked[:, ::-1], T_masked], axis=1)
        r_full_centers = np.concatenate([-r_c_mm[::-1], r_c_mm])

        mesh = ax.pcolormesh(
            r_full_faces,
            z_mm,
            T_full,
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
            shading="flat",
        )
        # Overlay smooth contour lines inside solid domain
        RR, ZZ = np.meshgrid(r_full_centers, z_c_mm)
        levels = np.arange(40, 95, 5)
        cs = ax.contour(RR, ZZ, T_full, levels=levels, colors="white", linewidths=0.65, alpha=0.75)
        ax.clabel(cs, fmt="%d°C", fontsize=7, inline=True)

        # Draw structural outlines (spreader + die + hotspot marker)
        b_mm = tcfg.spreader_radius_m * 1e3
        rd_mm = tcfg.die_radius_m * 1e3
        rh_mm = tcfg.hotspot_radius_m * 1e3
        x_mm = x_eval_m * 1e3
        z_top_mm = (x_eval_m + tcfg.tim1_thickness_m + tcfg.die_thickness_m) * 1e3

        ax.plot([-b_mm, b_mm], [x_mm, x_mm], color="#DDDDDD", lw=0.9, ls="--")
        ax.plot([-rd_mm, -rd_mm, rd_mm, rd_mm], [x_mm, z_top_mm, z_top_mm, x_mm], color="black", lw=1.0)
        # Highlight Tensor Core hotspot zone at top of die
        ax.plot([-rh_mm, rh_mm], [z_top_mm, z_top_mm], color="#00FFFF", lw=3.0, solid_capstyle="butt")

        ax.set_title(title, pad=8)
        ax.set_xlabel("Radial coordinate $r$ [mm]")
        ax.set_ylabel("Axial height $z$ [mm]")
        ax.set_xlim(-b_mm, b_mm)
        ax.set_ylim(0.0, z_top_mm + 0.35)
        ax.set_facecolor("#F2F4F7")
        ax.grid(False)

        # Layer labels
        ax.text(
            b_mm * 0.96, x_mm * 0.48, "Spreader\n(2.5 mm)",
            ha="right", va="center", fontsize=7.5, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.45, ec="none"),
        )
        ax.text(
            0.0, z_top_mm + 0.10, f"Hotspot (200 W/cm²): $T_{{\\max}}$ = {sol['t_max_c']:.1f} °C",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111",
        )
        return mesh

    mesh_cu = plot_cross_section(
        ax_cu,
        sol_cu,
        f"(a) Pure Copper ($k=401$, $\\Delta T_{{\\mathrm{{hot}}}}={sol_cu['dt_hotspot_k']:.1f}$ K)",
    )
    plot_cross_section(
        ax_gr,
        sol_gr,
        f"(b) Graphene–Ceramic ($k_\\parallel=1284, k_\\perp=240$, $\\Delta T_{{\\mathrm{{hot}}}}={sol_gr['dt_hotspot_k']:.1f}$ K)",
    )

    cbar = fig.colorbar(mesh_cu, ax=[ax_cu, ax_gr], fraction=0.024, pad=0.02)
    cbar.set_label("Temperature [°C]")

    # Bottom panel: radial active-junction temperature profile across die
    r_die_mm = sol_cu["r_die_centers_m"] * 1e3
    ax_rad.plot(
        r_die_mm, sol_cu["t_junction_profile_c"],
        color=cu.color, lw=2.3, label=f"Pure Copper (Cu): $T_{{\\max}}$ = {sol_cu['t_max_c']:.2f} °C",
    )
    ax_rad.plot(
        r_die_mm, sol_gr["t_junction_profile_c"],
        color=gr.color, lw=2.3, label=f"Graphene–Ceramic ($\\phi=0.30$): $T_{{\\max}}$ = {sol_gr['t_max_c']:.2f} °C",
    )
    ax_rad.axhline(
        tcfg.t_limit_c, color="#CC0000", ls="--", lw=1.4,
        label=f"H100 Operational Junction Limit ($T_{{\\mathrm{{limit}}}}$ = {tcfg.t_limit_c:.0f} °C)",
    )
    ax_rad.axvspan(0.0, tcfg.hotspot_radius_m * 1e3, color="#FFE5B4", alpha=0.35, label="Tensor Core Hotspot Zone ($r \\leq 6.5$ mm, 200 W/cm²)")

    # Annotate peak temperature reduction in wide-open area below curves on left
    dt_red = sol_cu["t_max_c"] - sol_gr["t_max_c"]
    ax_rad.annotate(
        f"$\\Delta T_{{\\max}} = -{dt_red:.1f}$ °C\n(Recovers safe margin\nbelow $83$ °C limit)",
        xy=(1.8, sol_gr["t_max_c"] - 0.5),
        xytext=(1.1, 56.0),
        fontsize=8.3,
        fontweight="bold",
        color="#005A40",
        arrowprops=dict(arrowstyle="->", color="#005A40", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.32", fc="#E8F8F2", ec="#009E73", lw=0.9),
    )

    ax_rad.set_title("(c) Radial Active-Junction Temperature Profile Along Silicon Die ($x = 2.5$ mm, $T_{\\mathrm{in}} = 32$ °C W32 DLC)")
    ax_rad.set_xlabel("Radial distance from die center $r$ [mm]")
    ax_rad.set_ylabel("Junction Temperature $T_j(r)$ [°C]")
    ax_rad.set_xlim(0.0, tcfg.die_radius_m * 1e3)
    ax_rad.set_ylim(45.0, max(sol_cu["t_max_c"] + 7.0, 99.0))
    ax_rad.legend(loc="upper right", ncol=2, fontsize=8.0)

    save_figure(fig, "fig1_thermal_profile_2d")
    return {
        "x_eval_mm": x_eval_m * 1e3,
        "copper_fvm_tmax_c": sol_cu["t_max_c"],
        "copper_fvm_dt_hotspot_k": sol_cu["dt_hotspot_k"],
        "graphene_fvm_tmax_c": sol_gr["t_max_c"],
        "graphene_fvm_dt_hotspot_k": sol_gr["dt_hotspot_k"],
        "peak_reduction_c": dt_red,
        "copper_energy_err": sol_cu["energy_balance_rel_err"],
        "graphene_energy_err": sol_gr["energy_balance_rel_err"],
    }


# ---------------------------------------------------------------------------
# Figure 2: T_max(x) & Spreading vs. Through-Plane Resistance Trade-off
# ---------------------------------------------------------------------------


def generate_fig2_tmax_vs_thickness(
    tcfg: ThermalSystemConfig,
    ecfg: ClusterEconomicsConfig,
) -> pd.DataFrame:
    x_mm = np.linspace(0.2, 10.0, 99)
    x_m = x_mm * 1e-3

    # FVM verification sample points
    x_fvm_mm = np.array([0.5, 1.5, 2.5, 4.0, 6.0, 9.0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"wspace": 0.30})

    sweep_records = []
    linestyles = {
        "aluminum": "-",
        "copper": "-",
        "graphene_ceramic": "-",
        "vapor_chamber": "--",
        "cvd_diamond": "-.",
    }

    for key in MATERIAL_ORDER:
        mat = MATERIAL_CATALOG[key]
        t_arr = []
        for xv in x_m:
            res = evaluate_analytical_stack(mat, float(xv), tcfg)
            lc = evaluate_lifecycle(mat, float(xv), tcfg, ecfg)
            t_arr.append(res["t_max_c"])
            sweep_records.append(
                {
                    "material": key,
                    "thickness_mm": xv * 1e3,
                    "t_max_c": res["t_max_c"],
                    "dt_hotspot_k": res["dt_hotspot_k"],
                    "r_spread_max_k_w": res["r_spread_max_k_w"],
                    "r_1d_k_w": res["r_1d_k_w"],
                    "total_cost_usd": lc["total_cost_usd"],
                    "capex_usd": lc["capex_usd"],
                    "cooling_opex_usd": lc["cooling_opex_usd"],
                    "pue": lc["pue"],
                    "wue_l_per_kwh_it": lc["wue_l_per_kwh_it"],
                }
            )
        t_arr = np.array(t_arr)
        ax1.plot(x_mm, t_arr, color=mat.color, ls=linestyles[key], lw=2.2, label=mat.short_label)

        # Mark physical thermal minimum
        i_min = int(np.argmin(t_arr))
        if 0 < i_min < len(x_mm) - 1:
            ax1.scatter([x_mm[i_min]], [t_arr[i_min]], color=mat.color, s=36, zorder=5, edgecolor="white", lw=0.7)

    # Overlay 2D FVM verification markers for Copper & Graphene-Ceramic
    for key, marker in [("copper", "o"), ("graphene_ceramic", "s")]:
        mat = MATERIAL_CATALOG[key]
        t_fvm = [solve_2d_full_stack(mat, float(xm * 1e-3), tcfg)["t_max_c"] for xm in x_fvm_mm]
        ax1.scatter(
            x_fvm_mm, t_fvm, marker=marker, s=34, facecolors="none", edgecolors=mat.color, lw=1.5, zorder=6,
            label=f"{mat.short_label} (2D FVM PDE)",
        )

    ax1.axhline(tcfg.t_limit_c, color="#CC0000", ls=":", lw=1.6, label=f"$T_{{\\mathrm{{limit}}}}$ = {tcfg.t_limit_c:.0f} °C")
    ax1.axvspan(ecfg.x_max_m * 1e3, 10.0, color="#E0E0E0", alpha=0.35, label=f"Forbidden ($x > x_{{\\max}} = {ecfg.x_max_m*1e3:.0f}$ mm)")
    ax1.axvline(ecfg.x_max_m * 1e3, color="#555555", ls="--", lw=1.1)

    ax1.set_title("(a) Peak Hotspot $T_{\\max}(x)$ at W32 ($T_{\\mathrm{in}}=32$ °C)")
    ax1.set_xlabel("Heat Spreader Thickness $x$ [mm]")
    ax1.set_ylabel("Peak Junction Temperature $T_{\\max}$ [°C]")
    ax1.set_xlim(0.2, 10.0)
    ax1.set_ylim(60.0, 124.0)
    ax1.legend(loc="upper right", fontsize=7.3, ncol=2)

    # Panel (b): Spreading vs. 1D Through-Plane Resistance for Graphene-Ceramic + 1/x breakdown
    gr = get_material("graphene_ceramic")
    r_spread = []
    r_1d = []
    r_tot_sp = []
    for xv in x_m:
        an = analytical_spreader_resistance(gr, float(xv), tcfg)
        r_spread.append(an["r_spread_max_k_w"] * 1e3)  # mK/W
        r_1d.append(an["r_1d_k_w"] * 1e3)
        r_tot_sp.append(an["r_spreader_total_k_w"] * 1e3)
    r_spread = np.array(r_spread)
    r_1d = np.array(r_1d)
    r_tot_sp = np.array(r_tot_sp)

    asym = thin_plate_asymptotic_resistance(gr, x_m, tcfg, temperature_k=330.0)
    r_asym_mk = np.asarray(asym["r_spread_asym_k_w"]) * 1e3

    ax2.plot(x_mm, r_tot_sp, color="#009E73", lw=2.5, label="Total Spreader $R_{\\mathrm{sp}}(x) = R_s + R_{\\mathrm{1D}}$")
    ax2.plot(x_mm, r_spread, color="#0072B2", lw=2.0, ls="--", label="Lateral Spreading $R_s(x)$ (Orthotropic)")
    ax2.plot(x_mm, r_1d, color="#D55E00", lw=2.0, ls="-.", label="Through-Plane $R_{\\mathrm{1D}}(x) = x/(k_\\perp A)$")
    ax2.plot(
        x_mm[x_mm >= 0.35], np.clip(r_asym_mk[x_mm >= 0.35], 0, 80),
        color="#666666", lw=1.5, ls=":", label="Thin-Plate Asymptote $C_{\\mathrm{geom}}/(k_\\parallel x)$ ($\\propto k_2/x$)",
    )

    i_opt_r = int(np.argmin(r_tot_sp))
    ax2.scatter([x_mm[i_opt_r]], [r_tot_sp[i_opt_r]], color="#009E73", s=62, zorder=6, edgecolor="black", lw=0.8)
    ax2.annotate(
        f"Physical Thermal Minimum\n$x_{{\\mathrm{{th,opt}}}}$ = {x_mm[i_opt_r]:.2f} mm\n$R_{{\\mathrm{{sp,min}}}}$ = {r_tot_sp[i_opt_r]:.1f} mK/W",
        xy=(x_mm[i_opt_r], r_tot_sp[i_opt_r] - 0.5),
        xytext=(4.6, 17.0),
        fontsize=8.1,
        fontweight="bold",
        color="#005A40",
        arrowprops=dict(arrowstyle="->", color="#005A40", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F2", ec="#009E73", lw=0.8),
    )

    ax2.set_title("(b) Graphene–Ceramic Resistance & $k_2/x$ Breakdown")
    ax2.set_xlabel("Heat Spreader Thickness $x$ [mm]")
    ax2.set_ylabel("Spreader Thermal Resistance [mK/W]")
    ax2.set_xlim(0.2, 10.0)
    ax2.set_ylim(0.0, 68.0)
    ax2.legend(loc="upper right", fontsize=7.8)

    save_figure(fig, "fig2_tmax_vs_thickness")
    df_sweep = pd.DataFrame(sweep_records)
    df_sweep.to_csv(RESULTS_DIR / "thickness_sweep.csv", index=False)
    return df_sweep


# ---------------------------------------------------------------------------
# Figure 3: Lifecycle Cost Optimization C(x) & Component Breakdown
# ---------------------------------------------------------------------------


def generate_fig3_lifecycle_cost_opt(
    df_sweep: pd.DataFrame,
    opt_results: dict,
    ecfg: ClusterEconomicsConfig,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.28})

    x_max_mm = ecfg.x_max_m * 1e3

    for key in MATERIAL_ORDER:
        mat = MATERIAL_CATALOG[key]
        sub = df_sweep[df_sweep["material"] == key]
        ls = "--" if key == "vapor_chamber" else ("-." if key == "cvd_diamond" else "-")
        ax1.plot(sub["thickness_mm"], sub["total_cost_usd"], color=mat.color, lw=2.2, ls=ls, label=mat.short_label)

        opt = opt_results[key]
        # Plot unconstrained minimum as circle; if constrained, also plot boundary point as triangle
        ax1.scatter(
            [opt["x_opt_unconstrained_mm"]],
            [opt["unconstrained"]["total_cost_usd"]],
            color=mat.color, s=52, zorder=6, edgecolor="black", lw=0.8,
        )
        if opt["is_constrained"]:
            ax1.scatter(
                [opt["x_opt_constrained_mm"]],
                [opt["constrained"]["total_cost_usd"]],
                color=mat.color, marker="^", s=75, zorder=7, edgecolor="black", lw=0.9,
            )

    ax1.axvspan(x_max_mm, 10.0, color="#E0E0E0", alpha=0.35, label=f"Constrained ($x > {x_max_mm:.0f}$ mm)")
    ax1.axvline(x_max_mm, color="#444444", ls="--", lw=1.3)

    # Callout for Graphene-Ceramic global optimum
    opt_gr = opt_results["graphene_ceramic"]
    ax1.annotate(
        f"Graphene–Ceramic Optimum\n$x_{{\\mathrm{{opt}}}}$ = {opt_gr['x_opt_constrained_mm']:.2f} mm\n"
        f"$C_{{\\min}}$ = USD {opt_gr['constrained']['total_cost_usd']:.0f}/GPU",
        xy=(opt_gr["x_opt_constrained_mm"], opt_gr["constrained"]["total_cost_usd"]),
        xytext=(0.55, 105.0),
        fontsize=8.0,
        fontweight="bold",
        color="#005A40",
        arrowprops=dict(arrowstyle="->", color="#005A40", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F2", ec="#009E73", lw=0.8),
    )

    # Callout for Copper boundary solution penalty
    opt_cu = opt_results["copper"]
    ax1.annotate(
        f"Cu hits $x_{{\\max}}$ = 3.0 mm\n(unconstrained: {opt_cu['x_opt_unconstrained_mm']:.1f} mm)\n"
        f"Penalty: +USD {opt_cu['constraint_cost_penalty_usd']:.0f}/GPU",
        xy=(opt_cu["x_opt_constrained_mm"], opt_cu["constrained"]["total_cost_usd"]),
        xytext=(4.3, 470.0),
        fontsize=7.9,
        fontweight="bold",
        color="#8C3B00",
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF3EB", ec="#D55E00", lw=0.8),
    )

    ax1.set_title("(a) 4-Year Lifecycle Thermal Cost $C(x)$ per GPU")
    ax1.set_xlabel("Heat Spreader Thickness $x$ [mm]")
    ax1.set_ylabel("Total 4-Year Lifecycle Cost $C(x)$ [USD / GPU]")
    ax1.set_xlim(0.2, 8.5)
    ax1.set_ylim(50.0, 950.0)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel (b): Stacked cost decomposition at constrained optimum (x <= 3.0 mm)
    labels = [
        MATERIAL_CATALOG[k].short_label.replace(" ", "\n").replace("Graphene-Ceramic", "Graphene-\nCeramic")
        for k in MATERIAL_ORDER
    ]
    capex = np.array([opt_results[k]["constrained"]["capex_usd"] for k in MATERIAL_ORDER])
    cool = np.array([opt_results[k]["constrained"]["cooling_opex_usd"] for k in MATERIAL_ORDER])
    rel = np.array([opt_results[k]["constrained"]["reliability_opex_usd"] for k in MATERIAL_ORDER])
    thr = np.array([opt_results[k]["constrained"]["throttling_penalty_usd"] for k in MATERIAL_ORDER])
    totals = capex + cool + rel + thr

    xpos = np.arange(len(MATERIAL_ORDER))
    w = 0.58
    ax2.bar(xpos, capex, w, label="Spreader CAPEX", color="#0072B2")
    ax2.bar(xpos, cool, w, bottom=capex, label="Cooling Electricity OPEX", color="#009E73")
    ax2.bar(xpos, rel, w, bottom=capex + cool, label="Reliability / Maintenance", color="#E69F00")
    ax2.bar(xpos, thr, w, bottom=capex + cool + rel, label="Thermal Throttling Penalty", color="#D55E00")

    for i, tot in enumerate(totals):
        x_star = opt_results[MATERIAL_ORDER[i]]["x_opt_constrained_mm"]
        ax2.text(
            xpos[i], tot + 25.0, f"${tot:.0f}\n({x_star:.2f} mm)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222",
        )

    ax2.set_title("(b) Cost Breakdown at Constrained Optimum ($x \\leq 3.0$ mm)")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("4-Year Lifecycle Cost [USD / GPU]")
    ax2.set_ylim(0.0, max(totals) * 1.18)
    ax2.legend(loc="upper right", fontsize=7.8)

    save_figure(fig, "fig3_lifecycle_cost_opt")


# ---------------------------------------------------------------------------
# Figure 4: Graphene-Ceramic Percolation, Anisotropy & Temperature Dependence
# ---------------------------------------------------------------------------


def generate_fig4_percolation_anisotropy() -> dict:
    phi = np.linspace(0.0, 0.45, 200)
    p300 = graphene_ceramic_properties(phi, 300.0)
    p360 = graphene_ceramic_properties(phi, 360.0)
    p_design = graphene_ceramic_properties(0.30, 300.0)
    p_design_360 = graphene_ceramic_properties(0.30, 360.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"wspace": 0.34})

    # Panel (a): k_parallel and k_perp vs phi at 300 K and 360 K
    ax1.axvspan(0.25, 0.34, color="#009E73", alpha=0.13, label="Target Design Window ($0.25 \\leq \\phi \\leq 0.34$)")
    ax1.axvline(0.20, color="#444444", ls="--", lw=1.3, label="Thermal Percolation Threshold ($\\phi_c = 0.20$)")

    ax1.plot(phi, p300["k_parallel"], color="#0072B2", lw=2.4, label="$k_\\parallel(\\phi)$ at 300 K (In-Plane)")
    ax1.plot(phi, p360["k_parallel"], color="#56B4E9", lw=1.9, ls="--", label="$k_\\parallel(\\phi)$ at 360 K (Umklapp)")
    ax1.plot(phi, p300["k_perp"], color="#D55E00", lw=2.3, label="$k_\\perp(\\phi)$ at 300 K (Through-Plane)")
    ax1.plot(phi, p360["k_perp"], color="#E69F00", lw=1.8, ls="--", label="$k_\\perp(\\phi)$ at 360 K")

    # Mark nominal design point phi = 0.30
    ax1.scatter([0.30], [p_design["k_parallel"]], color="#0072B2", s=58, zorder=6, edgecolor="black", lw=0.8)
    ax1.scatter([0.30], [p_design["k_perp"]], color="#D55E00", s=58, zorder=6, edgecolor="black", lw=0.8)
    ax1.annotate(
        f"Design ($\\phi = 0.30$)\n$k_\\parallel = {p_design['k_parallel']:.0f}$ W/(m·K)\n$k_\\perp = {p_design['k_perp']:.0f}$ W/(m·K)\n$k_\\parallel / k_\\perp = {p_design['anisotropy_ratio']:.1f}$",
        xy=(0.298, p_design["k_parallel"]),
        xytext=(0.018, 1080.0),
        fontsize=7.9,
        fontweight="bold",
        color="#003E6B",
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec="#0072B2", lw=0.8),
    )

    ax1.set_title("(a) Anisotropic Conductivity vs. Filler Fraction $\\phi$")
    ax1.set_xlabel("Graphene Filler Volume Fraction $\\phi$ [-]")
    ax1.set_ylabel("Thermal Conductivity $k$ [W/(m·K)]")
    ax1.set_xlim(0.0, 0.45)
    ax1.set_ylim(0.0, 3200.0)
    ax1.legend(loc="upper left", fontsize=7.4)

    # Panel (b): Electrical resistivity (log) & mechanical integrity vs phi
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    ax2.axvspan(0.25, 0.34, color="#009E73", alpha=0.13)
    ax2.axvline(0.20, color="#444444", ls="--", lw=1.2)
    ax2.axvline(0.355, color="#CC0000", ls=":", lw=1.4)

    l1 = ax2.semilogy(
        phi, p300["electrical_resistivity_ohm_cm"],
        color="#6A3D9A", lw=2.4, label="Electrical Resistivity $\\rho_e(\\phi)$ [$\\Omega\\cdot$cm]",
    )
    ax2.axhline(1e6, color="#CC0000", ls="--", lw=1.0, alpha=0.8)
    ax2.text(0.015, 2.2e6, "Dielectric Safety Floor ($10^6\\ \\Omega\\cdot$cm)", fontsize=7.6, color="#AA0000", fontweight="bold")

    l2 = ax2_r.plot(
        phi, p300["mechanical_integrity"] * 100.0,
        color="#009E73", lw=2.3, ls="-.", label="Flexural Integrity Index $M(\\phi)$ [%]",
    )

    ax2.scatter([0.30], [p_design["electrical_resistivity_ohm_cm"]], color="#6A3D9A", s=55, zorder=6, edgecolor="black", lw=0.8)
    ax2.text(
        0.362, 1e10, "Electrical\nShorting &\nDelamination\nRisk Zone",
        fontsize=7.6, color="#AA0000", fontweight="bold", ha="left", va="center",
    )

    ax2.set_title("(b) Dielectric Isolation & Mechanical Integrity Bounds")
    ax2.set_xlabel("Graphene Filler Volume Fraction $\\phi$ [-]")
    ax2.set_ylabel("Electrical Resistivity $\\rho_e$ [$\\Omega\\cdot$cm]", color="#6A3D9A")
    ax2_r.set_ylabel("Relative Mechanical Integrity [%]", color="#007052")
    ax2.set_xlim(0.0, 0.45)
    ax2.set_ylim(1e-1, 1e14)
    ax2_r.set_ylim(25.0, 115.0)
    ax2_r.grid(False)

    lines = l1 + l2
    labels_b = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels_b, loc="lower left", fontsize=7.8)

    save_figure(fig, "fig4_percolation_anisotropy")
    return {
        "phi_design": 0.30,
        "k_par_300": p_design["k_parallel"],
        "k_perp_300": p_design["k_perp"],
        "k_par_360": p_design_360["k_parallel"],
        "k_perp_360": p_design_360["k_perp"],
        "umklapp_drop_pct_300_to_360": (1.0 - p_design_360["k_parallel"] / p_design["k_parallel"]) * 100.0,
        "rho_e_design_ohm_cm": p_design["electrical_resistivity_ohm_cm"],
        "mech_design": p_design["mechanical_integrity"],
    }


# ---------------------------------------------------------------------------
# Figure 5: Monte Carlo Uncertainty & Global Sensitivity Analysis
# ---------------------------------------------------------------------------


def generate_fig5_monte_carlo_sensitivity(mc: dict, oat: dict) -> None:
    s = mc["summary"]
    smp = mc["samples"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), gridspec_kw={"wspace": 0.42})
    ax1, ax2, ax3 = axes

    # Panel (a): Smooth continuous distribution of unconstrained x_opt for Graphene-Ceramic
    x_unc = smp["x_opt_unc_mm"]
    bins_x = np.linspace(0.3, 3.5, 33)
    ax1.hist(x_unc, bins=bins_x, density=True, color="#009E73", alpha=0.68, edgecolor="white", lw=0.5)
    ax1.axvline(s["x_opt_unc_mean_mm"], color="#004D38", lw=2.0, label=f"Mean = {s['x_opt_unc_mean_mm']:.2f} mm")
    ax1.axvline(2.0, color="#E69F00", ls="--", lw=1.6, label=f"Compact IHS $x_{{\\max}}=2.0$ mm\n($P_{{\\mathrm{{hit}}}}={s['prob_hit_2mm_ihs_constraint']*100:.1f}\\%$)")
    ax1.axvline(3.0, color="#CC0000", ls=":", lw=1.8, label=f"SXM $x_{{\\max}}=3.0$ mm\n($P_{{\\mathrm{{hit}}}}={s['prob_hit_xmax_constraint']*100:.2f}\\%$)")

    ax1.set_title("(a) Optimal Thickness $x_{\\mathrm{opt}}$ ($N = 10{,}000$)")
    ax1.set_xlabel("Unconstrained $x_{\\mathrm{opt}}$ [mm]")
    ax1.set_ylabel("Probability Density [mm$^{-1}$]")
    ax1.set_xlim(0.3, 3.45)
    ax1.set_ylim(0.0, 1.32)
    ax1.legend(loc="upper right", fontsize=7.3)

    # Panel (b): 4-year Cost Savings vs Copper Baseline
    sav = smp["savings_usd"]
    p02, p98 = np.percentile(sav, [1.5, 98.5])
    sav_clip = sav[(sav >= p02) & (sav <= p98)]
    ax2.hist(sav_clip, bins=36, density=True, color="#0072B2", alpha=0.68, edgecolor="white", lw=0.5)
    ax2.axvline(0.0, color="#CC0000", ls="--", lw=1.5, label="Break-Even (USD 0)")
    ax2.axvline(s["savings_vs_cu_mean_usd"], color="#003E6B", lw=2.0, label=f"Mean = +USD {s['savings_vs_cu_mean_usd']:.0f}/GPU")

    ax2.text(
        0.96, 0.62,
        f"$P(\\mathrm{{Savings}} > 0) = {s['prob_positive_cost_savings_vs_cu']*100:.1f}\\%$\n"
        f"5th–95th pct (USD):\n[{s['savings_vs_cu_p05_usd']:+.0f}, {s['savings_vs_cu_p95_usd']:+.0f}]",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec="#0072B2", lw=0.8),
    )

    ax2.set_title("(b) 4-Yr Savings vs. Copper Baseline")
    ax2.set_xlabel("Cost Savings vs. Cu [USD / GPU]")
    ax2.set_ylabel("Probability Density [USD$^{-1}$]")
    ax2.legend(loc="upper right", fontsize=7.5)

    # Panel (c): Spearman Rank Correlation Sensitivity for x_opt and T_max
    params = list(s["spearman_x_opt"].keys())
    params_sorted = sorted(params, key=lambda k: abs(s["spearman_x_opt"][k]))
    label_map = {
        "Electricity Price ($/kWh)": "Electricity Price",
        "Gr-Ceramic Cost ($/cm³)": "Gr–Ceramic Cost",
        "Hotspot Flux (W/cm²)": "Hotspot Flux",
        "Coolant / Ambient Temp (°C)": "Coolant / Ambient\nTemperature",
        "Gr-Ceramic k_∥ (W/m·K)": "Gr–Ceramic $k_\\parallel$",
    }
    short_names = [label_map.get(p, p) for p in params_sorted]
    rho_x = [s["spearman_x_opt"][p] for p in params_sorted]
    rho_t = [s["spearman_tmax"][p] for p in params_sorted]

    y = np.arange(len(params_sorted))
    h = 0.36
    ax3.barh(y + h / 2, rho_x, height=h, color="#009E73", label="Sensitivity of $x_{\\mathrm{opt}}$ ($\\rho_s$)")
    ax3.barh(y - h / 2, rho_t, height=h, color="#D55E00", alpha=0.85, label="Sensitivity of $T_{\\max}$ ($\\rho_s$)")
    ax3.axvline(0.0, color="#333333", lw=1.0)

    for yi, rx, rt in zip(y, rho_x, rho_t):
        ax3.text(rx + (0.03 if rx >= 0 else -0.03), yi + h / 2, f"{rx:+.2f}", va="center",
                 ha="left" if rx >= 0 else "right", fontsize=7.2, color="#005A40", fontweight="bold")
        ax3.text(rt + (0.03 if rt >= 0 else -0.03), yi - h / 2, f"{rt:+.2f}", va="center",
                 ha="left" if rt >= 0 else "right", fontsize=7.2, color="#8C3B00", fontweight="bold")

    ax3.set_title("(c) Global Sensitivity (Spearman $\\rho_s$)")
    ax3.set_yticks(y)
    ax3.set_yticklabels(short_names, fontsize=8.0)
    ax3.set_xlabel("Spearman Rank Correlation $\\rho_s$")
    ax3.set_xlim(-0.52, 1.02)
    ax3.legend(loc="lower right", fontsize=7.4)

    save_figure(fig, "fig5_monte_carlo_sensitivity")


# ---------------------------------------------------------------------------
# Figure 6: 1,024-GPU Cluster Green AI Pareto & Sustainability Impact
# ---------------------------------------------------------------------------


def generate_fig6_green_ai_pareto(
    opt_results: dict,
    tcfg: ThermalSystemConfig,
    ecfg: ClusterEconomicsConfig,
) -> pd.DataFrame:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.28})

    # Panel (a): Pareto Frontier — Cluster 4-Yr Lifecycle Cost vs. Cooling CO2e (encoded with T_max)
    x_traj_mm = np.linspace(0.4, 3.0, 27)
    pareto_pts = []
    for key in ["copper", "graphene_ceramic", "vapor_chamber", "cvd_diamond"]:
        mat = MATERIAL_CATALOG[key]
        costs_k = []
        co2_t = []
        tmax_c = []
        for xm in x_traj_mm:
            lc = evaluate_lifecycle(mat, float(xm * 1e-3), tcfg, ecfg)
            costs_k.append(lc["cluster_total_cost_usd"] / 1e3)
            co2_t.append(lc["cluster_co2_cool_tonnes"])
            tmax_c.append(lc["t_max_c"])
            pareto_pts.append((lc["cluster_total_cost_usd"] / 1e3, lc["cluster_co2_cool_tonnes"]))

        ax1.plot(co2_t, costs_k, color=mat.color, lw=1.6, alpha=0.55)
        # Highlight constrained optimum point with large marker
        c_opt = opt_results[key]["constrained"]
        ax1.scatter(
            [c_opt["cluster_co2_cool_tonnes"]],
            [c_opt["cluster_total_cost_usd"] / 1e3],
            color=mat.color, s=110, zorder=6, edgecolor="black", lw=1.0,
            label=f"{mat.short_label} ($T_{{\\max}}$={c_opt['t_max_c']:.1f}°C)",
        )

    # Extract and plot exact non-dominated 2D Pareto frontier (min CO2, min Cost)
    pts = np.array(pareto_pts)
    order = np.argsort(pts[:, 1])  # sort by CO2 ascending
    pts_sorted = pts[order]
    front = []
    best_cost = np.inf
    for cost_v, co2_v in pts_sorted:
        if cost_v < best_cost:
            front.append((co2_v, cost_v))
            best_cost = cost_v
    front = np.array(front)
    ax1.plot(front[:, 0], front[:, 1], color="#111111", ls="--", lw=1.8, zorder=5, label="Pareto Frontier ($x \\leq 3.0$ mm)")

    # Annotate key points cleanly without overlap
    cu_c = opt_results["copper"]["constrained"]
    gr_c = opt_results["graphene_ceramic"]["constrained"]
    vc_c = opt_results["vapor_chamber"]["constrained"]
    di_c = opt_results["cvd_diamond"]["constrained"]

    ax1.annotate(
        "Graphene–Ceramic\n(Min Cost + Low CO$_2$)",
        xy=(gr_c["cluster_co2_cool_tonnes"], gr_c["cluster_total_cost_usd"] / 1e3),
        xytext=(gr_c["cluster_co2_cool_tonnes"] + 150, gr_c["cluster_total_cost_usd"] / 1e3 - 65),
        fontsize=7.8, fontweight="bold", color="#005A40",
        arrowprops=dict(arrowstyle="->", color="#005A40", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F2", ec="#009E73", lw=0.8),
    )
    ax1.annotate(
        "Copper Baseline",
        xy=(cu_c["cluster_co2_cool_tonnes"], cu_c["cluster_total_cost_usd"] / 1e3),
        xytext=(cu_c["cluster_co2_cool_tonnes"] - 360, cu_c["cluster_total_cost_usd"] / 1e3 + 85),
        fontsize=7.8, fontweight="bold", color="#8C3B00",
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1),
    )

    ax1.set_title("(a) Cost vs. Cooling Carbon Pareto (1,024 GPUs, 4 Yr)")
    ax1.set_xlabel("4-Year Cooling Emissions [metric tons CO$_2$e]")
    ax1.set_ylabel("4-Year Cluster Thermal Lifecycle Cost [kUSD]")
    ax1.set_xlim(450.0, 1850.0)
    ax1.set_ylim(150.0, 720.0)
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel (b): 1,024-GPU Cluster Normalized / Absolute Sustainability Comparison
    cluster_rows = []
    for key in MATERIAL_ORDER:
        c = opt_results[key]["constrained"]
        cluster_rows.append(
            {
                "material": key,
                "label": MATERIAL_CATALOG[key].short_label,
                "x_opt_mm": opt_results[key]["x_opt_constrained_mm"],
                "cluster_cost_kusd": c["cluster_total_cost_usd"] / 1e3,
                "cluster_e_cool_mwh": c["cluster_e_cool_mwh"],
                "cluster_co2_cool_tonnes": c["cluster_co2_cool_tonnes"],
                "cluster_water_ml": c["cluster_water_million_l"],
                "pue": c["pue"],
                "wue_l_per_kwh_it": c["wue_l_per_kwh_it"],
                "t_max_c": c["t_max_c"],
            }
        )
    df_cl = pd.DataFrame(cluster_rows)
    df_cl.to_csv(RESULTS_DIR / "cluster_green_ai_1024gpu.csv", index=False)

    # Plot 2 distinct sustainability axes cleanly (Energy/CO2e share identical linear ratio
    # at fixed grid CI = 0.40 kg/kWh, so annotate both MWh and tCO2e on the combined bar
    # alongside the distinct Evaporative Water bar!) -> ZERO overlapping labels!
    cu_row = df_cl[df_cl["material"] == "copper"].iloc[0]
    plot_keys = ["aluminum", "copper", "cvd_diamond", "graphene_ceramic", "vapor_chamber"]
    df_p = df_cl.set_index("material").loc[plot_keys].reset_index()

    xpos = np.arange(len(df_p))
    w = 0.34
    offset = 0.20
    e_rel = df_p["cluster_e_cool_mwh"] / cu_row["cluster_e_cool_mwh"] * 100.0
    w_rel = df_p["cluster_water_ml"] / cu_row["cluster_water_ml"] * 100.0

    ax2.bar(xpos - offset, e_rel, w, label="Cooling Energy & CO$_2$e [GWh / t]", color="#0072B2")
    ax2.bar(xpos + offset, w_rel, w, label="Evaporative Water [ML]", color="#009E73")

    ax2.axhline(100.0, color="#D55E00", ls="--", lw=1.2, label="Copper Baseline (100%)")

    for i, row in df_p.iterrows():
        e_gwh = row["cluster_e_cool_mwh"] / 1000.0
        ax2.text(
            xpos[i] - 0.04, e_rel.iloc[i] + 3.5,
            f"{e_gwh:.2f} GWh\n{row['cluster_co2_cool_tonnes']:.0f} t",
            ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#004C78",
        )
        ax2.text(
            xpos[i] + 0.05, w_rel.iloc[i] + 3.5,
            f"{row['cluster_water_ml']:.1f}\nML",
            ha="left", va="bottom", fontsize=6.4, fontweight="bold", color="#005A40",
        )

    ax2.set_title("(b) 1,024-GPU Cluster Footprint Relative to Copper (4 Yr)")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(
        [lbl.replace(" ", "\n").replace("Graphene-Ceramic", "Graphene-\nCeramic") for lbl in df_p["label"]],
        fontsize=8.0,
    )
    ax2.set_ylabel("Footprint Relative to Copper Baseline [%]")
    ax2.set_ylim(0.0, 260.0)
    ax2.legend(loc="upper right", fontsize=7.6)

    save_figure(fig, "fig6_green_ai_pareto")
    return df_cl


# ---------------------------------------------------------------------------
# Verification & Extended Scenario Tables
# ---------------------------------------------------------------------------


def run_grid_convergence_study(tcfg: ThermalSystemConfig) -> pd.DataFrame:
    """3-level mesh refinement study for 2D FVM full-stack solver (x = 2.5 mm)."""
    meshes = [
        ("Coarse", (12, 12, 14), (12, 2, 6)),
        ("Medium", (24, 24, 28), (24, 4, 12)),
        ("Fine", (48, 48, 56), (48, 8, 24)),
    ]
    rows = []
    for mat_key in ["copper", "graphene_ceramic"]:
        mat = get_material(mat_key)
        for level_name, nr_z, nz_z in meshes:
            sol = solve_2d_full_stack(mat, 2.5e-3, tcfg, nr_zones=nr_z, nz_zones=nz_z)
            rows.append(
                {
                    "material": mat_key,
                    "mesh_level": level_name,
                    "nr": sum(nr_z),
                    "nz": sum(nz_z),
                    "n_cells": sum(nr_z) * sum(nz_z),
                    "t_max_c": sol["t_max_c"],
                    "dt_hotspot_k": sol["dt_hotspot_k"],
                    "energy_balance_rel_err": sol["energy_balance_rel_err"],
                    "iterations": sol["iterations"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "grid_convergence.csv", index=False)
    return df


def run_regional_carbon_and_b200_scenarios(
    tcfg: ThermalSystemConfig,
    ecfg: ClusterEconomicsConfig,
) -> dict:
    """Evaluate regional grid carbon sensitivity and next-gen 1000 W B200-class scenario."""
    gr = get_material("graphene_ceramic")
    cu = get_material("copper")

    regions = [
        ("Nordic / Hydro-Nuclear", 0.08, 0.07),
        ("European Union Average", 0.25, 0.14),
        ("United States Average (Baseline)", 0.40, 0.10),
        ("Coal-Intensive Grid", 0.70, 0.09),
    ]
    reg_rows = []
    for name, ci, pe in regions:
        e_reg = replace(ecfg, grid_carbon_intensity_kg_kwh=ci, electricity_price_usd_kwh=pe)
        o_cu = optimize_thickness(cu, tcfg, e_reg)["constrained"]
        o_gr = optimize_thickness(gr, tcfg, e_reg)["constrained"]
        reg_rows.append(
            {
                "region": name,
                "grid_ci_kg_kwh": ci,
                "elec_price_usd_kwh": pe,
                "cu_cost_kusd": o_cu["cluster_total_cost_usd"] / 1e3,
                "gr_cost_kusd": o_gr["cluster_total_cost_usd"] / 1e3,
                "savings_kusd": (o_cu["cluster_total_cost_usd"] - o_gr["cluster_total_cost_usd"]) / 1e3,
                "co2_saved_tonnes": o_cu["cluster_co2_cool_tonnes"] - o_gr["cluster_co2_cool_tonnes"],
                "water_saved_ml": o_cu["cluster_water_million_l"] - o_gr["cluster_water_million_l"],
            }
        )
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(RESULTS_DIR / "regional_carbon_sensitivity.csv", index=False)

    # Next-gen 1000 W Blackwell-class dual-die MCM scenario (per-die equivalent hotspot 240 W/cm^2)
    b200_cfg = ThermalSystemConfig(
        total_power_w=1000.0,
        die_area_m2=1200.0e-6,
        hotspot_radius_m=7.2e-3,
        hotspot_flux_w_m2=2.3e6,  # 230 W/cm^2 peak Tensor Core cluster
        spreader_area_m2=3200.0e-6,  # 56.6 x 56.6 mm SXM6 envelope
    )
    b200_cu = optimize_thickness(cu, b200_cfg, ecfg)
    b200_gr = optimize_thickness(gr, b200_cfg, ecfg)

    # x_max = 4.0 mm relaxation check for H100 baseline
    ecfg_4mm = replace(ecfg, x_max_m=4.0e-3)
    cu_4mm = optimize_thickness(cu, tcfg, ecfg_4mm)

    return {
        "regional_carbon": reg_rows,
        "b200_1000w_scenario": {
            "copper_x_con_mm": b200_cu["x_opt_constrained_mm"],
            "copper_total_cost_usd": b200_cu["constrained"]["total_cost_usd"],
            "copper_tmax_c": b200_cu["constrained"]["t_max_c"],
            "graphene_x_con_mm": b200_gr["x_opt_constrained_mm"],
            "graphene_total_cost_usd": b200_gr["constrained"]["total_cost_usd"],
            "graphene_tmax_c": b200_gr["constrained"]["t_max_c"],
            "savings_per_gpu_usd": b200_cu["constrained"]["total_cost_usd"]
            - b200_gr["constrained"]["total_cost_usd"],
        },
        "copper_xmax_4mm_check": {
            "x_con_mm": cu_4mm["x_opt_constrained_mm"],
            "total_cost_usd": cu_4mm["constrained"]["total_cost_usd"],
            "cost_penalty_usd": cu_4mm["constraint_cost_penalty_usd"],
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    tcfg = ThermalSystemConfig()
    ecfg = ClusterEconomicsConfig()

    print("1/7 Running material optimization across all 5 candidates...")
    opt_results = {k: optimize_thickness(MATERIAL_CATALOG[k], tcfg, ecfg) for k in MATERIAL_ORDER}

    # Save material comparison CSV
    mat_rows = []
    for k in MATERIAL_ORDER:
        m = MATERIAL_CATALOG[k]
        o = opt_results[k]
        c = o["constrained"]
        k_par_300, k_perp_300 = m.thermal_conductivity(300.0, o["x_opt_constrained_mm"] * 1e-3)
        fvm_at_opt = solve_2d_full_stack(m, o["x_opt_constrained_mm"] * 1e-3, tcfg)
        mat_rows.append(
            {
                "material_key": k,
                "material_name": m.name,
                "k_parallel_300k_w_mk": k_par_300,
                "k_perp_300k_w_mk": k_perp_300,
                "x_opt_unconstrained_mm": o["x_opt_unconstrained_mm"],
                "x_opt_constrained_mm": o["x_opt_constrained_mm"],
                "is_constrained": o["is_constrained"],
                "constraint_cost_penalty_usd": o["constraint_cost_penalty_usd"],
                "t_max_analytical_c": c["t_max_c"],
                "t_max_2d_fvm_c": fvm_at_opt["t_max_c"],
                "dt_hotspot_2d_fvm_k": fvm_at_opt["dt_hotspot_k"],
                "t_in_req_c": c["t_in_req_c"],
                "pue": c["pue"],
                "wue_l_per_kwh_it": c["wue_l_per_kwh_it"],
                "capex_usd": c["capex_usd"],
                "cooling_opex_usd": c["cooling_opex_usd"],
                "reliability_opex_usd": c["reliability_opex_usd"],
                "throttling_penalty_usd": c["throttling_penalty_usd"],
                "total_cost_usd": c["total_cost_usd"],
            }
        )
    df_mat = pd.DataFrame(mat_rows)
    df_mat.to_csv(RESULTS_DIR / "material_comparison.csv", index=False)

    print("2/7 Generating Figure 1 (2D axisymmetric temperature fields)...")
    fig1_stats = generate_fig1_thermal_profile_2d(tcfg, x_eval_m=2.5e-3)

    print("3/7 Generating Figure 2 (T_max vs thickness & resistance decomposition)...")
    df_sweep = generate_fig2_tmax_vs_thickness(tcfg, ecfg)

    print("4/7 Generating Figure 3 (lifecycle cost optimization)...")
    generate_fig3_lifecycle_cost_opt(df_sweep, opt_results, ecfg)

    print("5/7 Generating Figure 4 (percolation & anisotropy)...")
    fig4_stats = generate_fig4_percolation_anisotropy()

    print("6/7 Running 10,000-sample Monte Carlo & OAT sensitivity + Figure 5...")
    mc = run_monte_carlo_analysis(n_samples=10000, seed=42, thermal_cfg=tcfg, econ_cfg=ecfg)
    oat = run_oat_tornado_analysis(thermal_cfg=tcfg, econ_cfg=ecfg)
    generate_fig5_monte_carlo_sensitivity(mc, oat)
    with open(RESULTS_DIR / "monte_carlo_summary.json", "w", encoding="utf-8") as f:
        json.dump({"monte_carlo": mc["summary"], "oat_tornado": oat}, f, indent=2)

    print("7/7 Generating Figure 6 (1,024-GPU Green AI Pareto) & verification tables...")
    df_cluster = generate_fig6_green_ai_pareto(opt_results, tcfg, ecfg)
    df_grid = run_grid_convergence_study(tcfg)
    extended = run_regional_carbon_and_b200_scenarios(tcfg, ecfg)

    # Exact constant-k bare-spreader verification record
    bare_verif = {}
    for k in ["copper", "graphene_ceramic"]:
        m = get_material(k)
        an = analytical_spreader_resistance(m, 2.5e-3, tcfg)
        fvm_c = solve_2d_spreader_only(
            m, 2.5e-3, tcfg, nr_zones=(24, 24, 28), nz=28,
            use_constant_k_at_t=an["t_spreader_mean_c"] + 273.15,
        )
        bare_verif[k] = {
            "analytical_dt_k": an["dt_bare_max_k"],
            "fvm_const_k_dt_k": fvm_c["dt_bare_max_k"],
            "rel_diff_pct": abs(an["dt_bare_max_k"] - fvm_c["dt_bare_max_k"])
            / an["dt_bare_max_k"]
            * 100.0,
            "energy_balance_rel_err": fvm_c["energy_balance_rel_err"],
        }

    # Headline savings of Graphene-Ceramic vs Copper on 1,024-GPU cluster (4 years)
    cu_opt = opt_results["copper"]["constrained"]
    gr_opt = opt_results["graphene_ceramic"]["constrained"]
    headline_savings = {
        "cost_savings_per_gpu_usd": cu_opt["total_cost_usd"] - gr_opt["total_cost_usd"],
        "cost_savings_pct": (1.0 - gr_opt["total_cost_usd"] / cu_opt["total_cost_usd"]) * 100.0,
        "cluster_cost_savings_usd": cu_opt["cluster_total_cost_usd"] - gr_opt["cluster_total_cost_usd"],
        "cluster_cooling_energy_saved_mwh": cu_opt["cluster_e_cool_mwh"] - gr_opt["cluster_e_cool_mwh"],
        "cooling_energy_saved_pct": (1.0 - gr_opt["cluster_e_cool_mwh"] / cu_opt["cluster_e_cool_mwh"]) * 100.0,
        "cluster_co2_saved_tonnes": cu_opt["cluster_co2_cool_tonnes"] - gr_opt["cluster_co2_cool_tonnes"],
        "cluster_water_saved_million_l": cu_opt["cluster_water_million_l"] - gr_opt["cluster_water_million_l"],
        "water_saved_pct": (1.0 - gr_opt["cluster_water_million_l"] / cu_opt["cluster_water_million_l"]) * 100.0,
        "tmax_reduction_at_opt_c": cu_opt["t_max_c"] - gr_opt["t_max_c"],
    }

    master_summary = {
        "config": {
            "gpu_tdp_w": tcfg.total_power_w,
            "die_area_mm2": tcfg.die_area_m2 * 1e6,
            "hotspot_flux_w_cm2": tcfg.hotspot_flux_w_m2 * 1e-4,
            "spreader_area_mm2": tcfg.spreader_area_m2 * 1e6,
            "coolant_inlet_w32_c": tcfg.coolant_inlet_c,
            "t_limit_c": tcfg.t_limit_c,
            "n_gpus": ecfg.n_gpus,
            "lifetime_years": ecfg.lifetime_years,
            "utilization": ecfg.utilization_factor,
            "x_max_mm": ecfg.x_max_m * 1e3,
            "electricity_price_usd_kwh": ecfg.electricity_price_usd_kwh,
            "grid_carbon_intensity_kg_kwh": ecfg.grid_carbon_intensity_kg_kwh,
        },
        "headline_savings_gr_vs_cu": headline_savings,
        "fig1_2d_fvm_comparison": fig1_stats,
        "fig4_percolation_design": fig4_stats,
        "bare_spreader_verification": bare_verif,
        "material_comparison": mat_rows,
        "cluster_green_ai_1024gpu": df_cluster.to_dict(orient="records"),
        "grid_convergence": df_grid.to_dict(orient="records"),
        "monte_carlo_summary": mc["summary"],
        "extended_scenarios": extended,
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print("\n=== SIMULATION COMPLETE ===")
    print(f"Graphene-Ceramic vs Copper (1,024 GPUs, 4 yr):")
    print(f"  Cost savings:           ${headline_savings['cluster_cost_savings_usd']:,.0f} ({headline_savings['cost_savings_pct']:.1f}%)")
    print(f"  Cooling energy saved:   {headline_savings['cluster_cooling_energy_saved_mwh']:,.1f} MWh ({headline_savings['cooling_energy_saved_pct']:.1f}%)")
    print(f"  Cooling CO2e avoided:   {headline_savings['cluster_co2_saved_tonnes']:,.1f} metric tons")
    print(f"  Evaporative water saved:{headline_savings['cluster_water_saved_million_l']:,.2f} million L ({headline_savings['water_saved_pct']:.1f}%)")
    print(f"  Peak T_max drop (W32):  -{headline_savings['tmax_reduction_at_opt_c']:.2f} C (at opt) / -{fig1_stats['peak_reduction_c']:.2f} C (2D FVM @ 2.5 mm)")
    print(f"Saved tables in {RESULTS_DIR} and figures in {FIGURES_DIR}.")


if __name__ == "__main__":
    main()
