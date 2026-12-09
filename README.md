# Physics-Based Thermal and Lifecycle Optimization of Heat Spreaders for High-Density LLM GPU Clusters

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/Tests-20%20passed-brightgreen.svg)](tests/test_models.py)

A reproducible, verification-tested physics simulation, lifecycle cost optimization, and Green AI sustainability suite evaluating five heat spreader candidates (**Pure Aluminum**, **Pure OFHC Copper**, **Aligned Graphene–AlN/h-BN Ceramic Composite**, **Copper–Water Vapor Chamber**, and **Poly-CVD Synthetic Diamond**) for high-density direct-to-chip liquid-cooled (DLC) LLM GPU clusters (NVIDIA H100/H200 and Blackwell B200/GB200 class).

> **Origin & Scientific Scope:** This repository upgrades an earlier December 2025 undergraduate engineering report (*"Heat Applications in LLM Clusters"*, preserved in `reference/`) from a single-variable Calculus I model ($C(x) = k_1 x + k_2/x$) into an open-source research preprint (`paper/main.pdf`) backed by anisotropic percolation physics, exact orthotropic spreading theory, a nonlinear 2D axisymmetric finite-volume PDE solver, ASHRAE cooling-plant thermodynamics, and a 10,000-sample Monte Carlo uncertainty analysis. All numerical results are derived from physics-based modeling and numerical simulation rather than laboratory prototype measurements.

---

## Key Simulated Findings (1,024-GPU H100-Class Cluster, 4-Year Lifecycle)

Under ASHRAE W32 ($T_{\text{in}} = 32\,^\circ\text{C}$) microchannel DLC cooling, $700\ \text{W}$ TDP, $200\ \text{W/cm}^2$ localized Tensor Core hotspot load, $x_{\max} = 3.0\ \text{mm}$ mechanical clearance, $\$0.10/\text{kWh}$ electricity tariff, and $0.40\ \text{kgCO}_2\text{e/kWh}$ grid carbon intensity:

| Heat Spreader Material | $x_{\text{opt}}$ (Unc. / Con.) [mm] | $T_{\max}^{\text{W32}}$ (2D FVM) [°C] | Req. $T_{\text{in}}$ [°C] | PUE [-] | WUE [L/kWh] | 4-Yr Cost [USD/GPU] | 1,024-GPU Cooling CO₂e [t] | 1,024-GPU Water [ML] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure Aluminum (Al)** | 2.51 / 2.51 | 104.63 | 12.0 | 1.373 | 2.21 | $1,426.6 | 2,840.0 | 47.17 |
| **Pure Copper (OFHC Cu)** | 5.68 / **3.00\*** | 91.04 | 24.8 | 1.196 | 1.64 | $337.4 | 1,335.5 | 35.02 |
| **Graphene–Ceramic ($\phi=0.30$)** | **1.98 / 1.98** | **83.23** | **32.9** | **1.128** | **1.01** | **$258.5** | **747.6** | **21.50** |
| **Vapor Chamber (Cu–Water)** | 2.57 / 2.57 | 74.34 | 41.2 | 1.107 | 0.52 | $324.1 | 570.1 | 11.11 |
| **CVD Synthetic Diamond** | 0.58 / 0.58 | 85.34 | 30.9 | 1.139 | 1.17 | $485.6 | 845.3 | 25.00 |

*\*Copper hits the 3.0 mm mechanical clearance constraint, incurring a +$39.4/GPU (+$40.3k cluster) boundary-solution cost penalty.*

- **Thermal Hotspot Relief:** At equal $2.5\ \text{mm}$ thickness in coupled nonlinear 2D FVM PDE simulations, aligned graphene–ceramic ($\phi = 0.30$, $k_\parallel = 1284\ \text{W/(m}\cdot\text{K)}$, $k_\perp = 240\ \text{W/(m}\cdot\text{K)}$) reduces peak junction temperature by **$-9.46\,^\circ\text{C}$** relative to copper ($82.53\,^\circ\text{C}$ vs. $91.99\,^\circ\text{C}$), restoring compliance with the $83\,^\circ\text{C}$ H100 operational ceiling under W32 warm-water DLC.
- **Cluster-Scale Green AI Impact (Graphene–Ceramic vs. Copper, 1,024 GPUs, 4 Years):**
  - **Net Lifecycle Cost Savings:** **$\$80{,}826$** ($-23.4\%$; expanding $>4\times$ to **$\$354{,}505$** under 1,000 W Blackwell-class loads)
  - **Cooling Electricity Saved:** **$1{,}469.9\ \text{MWh}$** ($-44.0\%$)
  - **Scope 2 Cooling $\text{CO}_2\text{e}$ Avoided:** **$588.0\ \text{metric tons}$** ($115.6\ \text{t}$ on Nordic hydro grids to $1{,}023.8\ \text{t}$ on coal-intensive grids)
  - **Evaporative Water Conserved:** **$13.53\ \text{million liters}$** ($-38.6\%$)
- **Uncertainty Robustness (10,000-Sample Monte Carlo, seed = 42):** Positive net cost savings vs. copper in **$75.7\%$** of uncertain tariff, manufacturing-cost, flux, climate, and conductivity regimes; optimal thickness $x_{\text{opt}} = 1.77 \pm 0.53\ \text{mm}$ ($P(x_{\text{opt}} > 3.0\ \text{mm}) = 0.07\%$ vs. $99.71\%$ for copper).

---

## Repository Structure

```text
llm-cluster-thermal-optimization/
├── README.md                    # Overview, setup, reproduction commands, key results
├── LICENSE                      # MIT License
├── CITATION.cff                 # GitHub & Zenodo DOI citation metadata
├── requirements.txt             # Pinned scientific Python dependencies
├── pyproject.toml               # Pytest configuration
├── reference/                   # Original Dec 2025 undergraduate report PDF
├── docs/
│   └── literature_notes.md      # Phase 0 verified literature & datasheet benchmarks
├── src/
│   ├── __init__.py
│   ├── materials.py             # 5 materials, percolation threshold, anisotropy & Umklapp k(T)
│   ├── thermal_model.py         # Exact orthotropic spreading model + nonlinear 2D FVM PDE solver
│   ├── cost_green_ai.py         # CAPEX/OPEX, chiller COP/economizer, PUE/WUE/CO2e, x_max constraint
│   └── sensitivity.py           # 10,000-sample Monte Carlo & Spearman/OAT sensitivity analysis
├── scripts/
│   └── run_all.py               # Single deterministic entry point generating results/ & figures/
├── tests/
│   └── test_models.py           # 20 unit & physics verification tests (limits, conservation, grid conv.)
├── results/                     # Generated JSON & CSV summary tables
├── figures/                     # 6 publication-quality figures (300 DPI PNG + vector PDF)
└── paper/
    ├── main.tex                 # Two-column IEEEtran arXiv/Zenodo technical preprint
    ├── references.bib           # 27 verified peer-reviewed & technical references
    └── main.pdf                 # Compiled 10-page PDF preprint
```

---

## Setup & Reproduction

```bash
# 1. Create virtual environment and install pinned dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run full verification & unit test suite (20 tests: analytical limits,
#    energy balance < 1e-10, 3-level grid convergence, optimization bounds, MC determinism)
pytest -v tests/test_models.py

# 3. Reproduce all numerical tables (results/) and figures (figures/) from scratch
python scripts/run_all.py

# 4. (Optional) Recompile LaTeX preprint into paper/main.pdf
cd paper && tectonic main.tex
```

---

## Citation

If you use this codebase, simulation outputs, or preprint, please cite using `CITATION.cff` or:

```bibtex
@misc{ozkose2026thermal,
  author       = {{\"O}zk{\"o}se, Batuhan},
  title        = {Physics-Based Thermal and Lifecycle Optimization of Graphene--Ceramic Heat Spreaders for High-Density LLM GPU Clusters},
  year         = {2026},
  publisher    = {GitHub / Zenodo},
  url          = {https://github.com/batuhanozkose/llm-cluster-thermal-optimization}
}
```

**Author:** Batuhan Özköse — Department of Electrical and Electronics Engineering, Hasan Kalyoncu University, Gaziantep, Türkiye (ORCID: [0009-0007-5194-2697](https://orcid.org/0009-0007-5194-2697))
