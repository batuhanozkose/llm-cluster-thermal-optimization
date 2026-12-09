# Phase 0 Literature & Experimental Benchmark Notes

**Project:** Thermal Management and Heat Spreader Optimization in LLM GPU Clusters
**Purpose:** Ground all physical, material, thermal, economic, and environmental parameters in `src/` and `paper/` using verified peer-reviewed literature, engineering standards, and manufacturer datasheets (2023–2026).

---

## 1. Modern LLM GPU Thermal Specifications (2023–2026)

| Platform | Year | Process / Packaging | Compute Die Area | TDP | Avg. Die Heat Flux | Local Hotspot Flux | Operational $T_{j,\max}$ | Cooling Architecture |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 SXM4** | 2020 | TSMC 7 nm (1 die) | $826\ \text{mm}^2$ | $400\ \text{W}$ | $48.4\ \text{W/cm}^2$ | $\sim 80\text{–}100\ \text{W/cm}^2$ | $83\,^\circ\text{C}$ | Air or DLC |
| **NVIDIA H100 SXM5** | 2022–23 | TSMC 4N (1 die, 80B tr.) | $814\ \text{mm}^2$ | $700\ \text{W}$ | $86.0\ \text{W/cm}^2$ | $150\text{–}220\ \text{W/cm}^2$ | $83\,^\circ\text{C}$ (abs. $95\,^\circ\text{C}$) | DLC preferred/req. |
| **NVIDIA H200 SXM5** | 2024 | TSMC 4N (GH100 + HBM3e) | $814\ \text{mm}^2$ | $700\ \text{W}$ | $86.0\ \text{W/cm}^2$ | $150\text{–}220\ \text{W/cm}^2$ | $83\,^\circ\text{C}$ | DLC |
| **NVIDIA B200 / GB200** | 2024–25 | TSMC 4NP (dual-die MCM) | $\sim 1600\ \text{mm}^2$ | $1000\text{–}1200\ \text{W}$ | $62.5\text{–}75\ \text{W/cm}^2$ | $140\text{–}160+\ \text{W/cm}^2$ | $83\,^\circ\text{C}$ | Mandatory DLC (120–130 kW/rack) |
| **AMD Instinct MI300X** | 2023 | 5 nm / 6 nm chiplets (OAM) | Multi-chiplet | $750\ \text{W}$ | $\sim 70\text{–}90\ \text{W/cm}^2$ | $>120\ \text{W/cm}^2$ | $90\,^\circ\text{C}$ | Air / DLC |

**Key Thermal Packaging Details:**
- **H100 SXM5 Reference Case (Primary Simulation Baseline):** Die area $A_{\text{die}} = 814\ \text{mm}^2$ (equivalent circular radius $r_{\text{die}} = \sqrt{814/\pi} = 16.10\ \text{mm}$; square side $28.53\ \text{mm}$). Total power $Q_{\text{TDP}} = 700\ \text{W}$.
  - Tensor Core clusters ($\sim 40\%$ of TDP, $\sim 280\ \text{W}$) and dense SM regions create localized hotspots exceeding $150\text{–}200\ \text{W/cm}^2$, producing $10\text{–}25\,^\circ\text{C}$ lateral temperature gradients across the die surface.
  - Modeled hotspot geometry: Concentric two-zone axisymmetric heat flux profile on the $r_{\text{die}} = 16.1\ \text{mm}$ die — a high-flux Tensor Core central hotspot zone ($r_h = 6.5\ \text{mm}$, area $132.7\ \text{mm}^2$, $q''_h = 200\ \text{W/cm}^2$, carrying $265.5\ \text{W}$) surrounded by a background die flux zone ($r \in [6.5, 16.1]\ \text{mm}$, area $681.3\ \text{mm}^2$, $q''_{\text{bg}} = 63.8\ \text{W/cm}^2$, carrying $434.5\ \text{W}$; total $Q = 700.0\ \text{W}$).
  - Heat spreader / lid footprint: $A_{\text{sp}} = 50\ \text{mm} \times 50\ \text{mm} = 2500\ \text{mm}^2$ (equivalent circular radius $b = \sqrt{2500/\pi} = 28.21\ \text{mm}$), typical of SXM5/SXM6 package IHS / heat spreader envelopes.
  - Mechanical clearance envelope: $x \in [0.2\ \text{mm}, 10.0\ \text{mm}]$, with practical chassis/cold-plate stack clearance constraint $x_{\max} = 3.0\ \text{mm}$ (and sensitivity evaluated at $x_{\max} = 4.0\ \text{mm}$).
- **Direct-to-Chip Liquid Cooling (DLC) Cold Plate & TIM Resistance:**
  - High-performance microchannel copper cold plates for $700\text{–}1000\ \text{W}$ GPUs achieve convective heat transfer coefficients $h_{\text{cp}} \approx 35{,}000\text{–}60{,}000\ \text{W/(m}^2\cdot\text{K)}$ (baseline $h_{\text{cp}} = 45{,}000\ \text{W/(m}^2\cdot\text{K)}$ over $A_{\text{sp}} = 25\ \text{cm}^2 \Rightarrow R_{\text{cp}} = 0.0089\ \text{K/W}$; combined with TIM2, $h_{\text{eff}} = 33{,}088\ \text{W/(m}^2\cdot\text{K)}$ and $R_{\text{sink}} = 0.0121\ \text{K/W}$, yielding total package-to-coolant resistance $R_{\text{pkg}} \approx 0.05\text{–}0.08\ \text{K/W}$ at the localized $200\ \text{W/cm}^2$ hotspot).
  - Flip-chip CoWoS silicon die thickness: back-ground to $t_{\text{die}} = 400\,\mu\text{m}$ ($0.40\ \text{mm}$), $k_{\text{Si}}(T) = 148\,(300/T)^{1.3}\ \text{W/(m}\cdot\text{K)}$.
  - Thermal interface materials (TIM):
    - TIM1 (die-to-spreader, indium solder STIM1 standard on H100/B200): $R''_{\text{TIM1}} = 5.0 \times 10^{-6}\ \text{m}^2\cdot\text{K/W}$ ($5\ \text{mm}^2\cdot\text{K/W}$, $40\,\mu\text{m}$ bondline).
    - TIM2 (spreader-to-cold-plate, graphene-enhanced thermal grease / phase-change TIM per Shahil & Balandin 2012): $R''_{\text{TIM2}} = 8.0 \times 10^{-6}\ \text{m}^2\cdot\text{K/W}$ ($8\ \text{mm}^2\cdot\text{K/W}$).
- **Thermal Throttling Threshold:** Operational junction target $T_{\text{limit}} = 83.0\,^\circ\text{C}$ (H100 SXM5 specification; soft throttling initiates around $75\text{–}80\,^\circ\text{C}$, hard throttling at $83\,^\circ\text{C}$).
- **Sources:** NVIDIA H100 Tensor Core GPU Architecture Whitepaper (V1.04, 2022); NVIDIA Blackwell Architecture Technical Brief (2024); AMD Instinct MI300X Datasheet (2023); Esmaeilzadeh et al., *ISCA* (2011) [dark silicon]; Pop, *Nano Research* 3, 147–169 (2010).

---

## 2. Heat Spreader Materials, Anisotropy & Graphene–Ceramic Percolation

### 2.1 Reference Material Properties ($T_0 = 300\ \text{K}$)

| Material | $k_{\parallel}(300\ \text{K})$ [W/(m·K)] | $k_{\perp}(300\ \text{K})$ [W/(m·K)] | $k(T)$ Model ($300\text{–}380\ \text{K}$) | Density $\rho$ [kg/m³] | Specific Heat $c_p$ [J/(kg·K)] | Est. Spreader Unit Cost (Volumetric + Fab) | Key Engineering Trade-offs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pure Copper (OFHC Cu)** | $401$ | $401$ | $401 - 0.068(T - 300)$ | $8960$ | $385$ | $\$0.45/\text{cm}^3 + \$8$ fixed CNC/Ni-plate | Industry baseline; isotropic, low cost, limited lateral spreading under $>150\ \text{W/cm}^2$ hotspots. |
| **Aluminum (Al 1100 / 6061)** | $237$ (pure Al; Al 6061: $167$) | $237$ | $237 + 0.015(T - 300)$ (nearly flat $300\text{–}380\ \text{K}$) | $2700$ | $897$ | $\$0.18/\text{cm}^3 + \$5$ fixed | Lowest CAPEX & mass; high hotspot $\Delta T$, forces colder coolant or throttling. |
| **CVD Synthetic Diamond (Thermal Grade)** | $1800$ | $1800$ | $1800\,(300/T)^{1.25}$ | $3515$ | $510$ | $\$110/\text{cm}^3 + \$120$ fixed (CVD + metallization) | Best isotropic thermal performance; Umklapp scattering reduces $k$ by $\sim 24\%$ at $380\ \text{K}$; cost-prohibitive at mm thickness. |
| **Copper–Water Vapor Chamber (Eff.)** | Thickness-dep., up to $2800$ ($x \ge 2.5\ \text{mm}$) | $240$ (walls + wick) | Mild optimum near $330\text{–}350\ \text{K}$; degrades below $x < 1.2\ \text{mm}$ | $4200$ (eff.) | $650$ (eff.) | $\$3.20/\text{cm}^3 + \$35$ fixed + reliability/replacement OPEX | High lateral spreading above $x \approx 1.5\ \text{mm}$; wick dryout risk at $>150\text{–}200\ \text{W/cm}^2$ and NCG degradation over 4-yr service life. |
| **Aligned Graphene–AlN/h-BN Ceramic Composite** ($\phi = 0.30$) | $1284$ | $240$ | $k_0 (300/T)^{0.85}$ (Umklapp phonon scattering) | $2850$ | $760$ | $\$9.5/\text{cm}^3 + \$22$ fixed (SPS / aligned hot-press) | High $k_{\parallel}$ with electrical insulation ($\rho_e \approx 2.9 \times 10^9\ \Omega\cdot\text{cm}$); AlN/h-BN matrix maintains $k_{\perp} \approx 240\ \text{W/(m}\cdot\text{K)}$ while anisotropy ($k_{\parallel}/k_{\perp} \approx 5.4$) yields a clear physical thickness optimum. |

### 2.2 Experimental Grounding for Graphene–Ceramic (Graphene / h-BN) Composites
- **Single-layer graphene:** $k \approx 4840\text{–}5300\ \text{W/(m}\cdot\text{K)}$ at $300\ \text{K}$ (Balandin et al., *Nano Lett.* 2008; Balandin, *Nat. Mater.* 2011).
- **Few-layer graphene / basal-plane graphite:** $k_{\parallel} \approx 1500\text{–}2000\ \text{W/(m}\cdot\text{K)}$, $k_{\perp} \approx 5\text{–}10\ \text{W/(m}\cdot\text{K)}$ (Nika & Balandin, *J. Phys.: Condens. Matter* 2012).
- **Suspended few-layer h-BN:** $k_{\parallel} \approx 360\ \text{W/(m}\cdot\text{K)}$ at $300\ \text{K}$ (Jo et al., *Nano Lett.* 2013); electrically insulating wide-bandgap ceramic ($\sim 6\ \text{eV}$).
- **Thermal Percolation Threshold ($\phi_c$):** Kargar et al. (*ACS Appl. Mater. Interfaces* 10, 37555–37565, 2018) experimentally demonstrated a distinct thermal percolation threshold at $\phi_c \approx 20\text{–}25\ \text{vol}\%$ in graphene and h-BN composites (markedly above the electrical percolation threshold of random dispersions). Lewis et al. (*Mater. Res. Express* 6, 085325, 2019) demonstrated synergistic hybrid graphene/h-BN composites enabling independent tuning of thermal enhancement and electrical insulation.
- **Aligned / Laminated Graphene–h-BN Architectures:** Recent experimental studies of laminated h-BN/graphene heterostructure films achieved $k_{\parallel} = 693\ \text{W/(m}\cdot\text{K)}$ while maintaining electrical resistivity of $7.09 \times 10^9\ \Omega\cdot\text{cm}$ (ACS Appl. Nano Mater., 2026), while spark-plasma-sintered / hot-pressed graphene–ceramic composites (AlN–graphene, h-BN–graphene) consistently exhibit strong structural anisotropy ($k_{\parallel}/k_{\perp} \sim 5\text{–}15$).
- **Percolation-Anisotropy Parametric Model for `src/materials.py`:**
  - Base sintered AlN/h-BN ceramic matrix ($\phi = 0$): $k_{m,\parallel} = 210\ \text{W/(m}\cdot\text{K)}$, $k_{m,\perp} = 165\ \text{W/(m}\cdot\text{K)}$.
  - Below percolation ($\phi < \phi_c = 0.20$): Effective medium approximation (Kapitza-limited platelets).
  - Above thermal percolation ($\phi \ge \phi_c = 0.20$): Smooth percolation power-law transition (softplus/sigmoid bridging over $w = 0.018$), yielding $k_{\parallel}(\phi=0.30) = 1284\ \text{W/(m}\cdot\text{K)}$ and $k_{\perp}(\phi=0.30) = 240\ \text{W/(m}\cdot\text{K)}$ at $300\ \text{K}$ (with through-plane enhancement degrading beyond $\phi > 0.30$ due to lamellar void formation and cross-plane Kapitza interfaces, while electrical resistivity drops sharply above $\phi \approx 0.355$).
- **Elemental Metal & Diamond $k(T)$ Benchmarks:** Ho, Powell & Liley (*J. Phys. Chem. Ref. Data* 1, 279–421, 1972) for Cu and Al; Element Six CVD Diamond Handbook (2022) for CVD polycrystalline diamond.
- **Vapor Chamber Benchmarks:** Weibel & Garimella (*Adv. Heat Transfer* 45, 209–301, 2013) and Bulut, Kandlikar & Sozbir (*Heat Transfer Eng.* 40(19), 1551–1573, 2019) for effective conductivity, dryout critical heat flux ($\sim 100\text{–}200\ \text{W/cm}^2$), and NCG / wick reliability limits.

---

## 3. Analytical & Numerical Thermal Modeling Benchmarks

- **Isotropic & Orthotropic Spreading Resistance:**
  - Kennedy (*J. Appl. Phys.* 31, 1490–1497, 1960): Isothermal sink limit.
  - Lee, Song, Au & Moran (*Proc. 4th ASME/JSME Thermal Eng. Joint Conf.*, Vol. 4, pp. 199–206, 1995): Exact Fourier–Bessel series & closed-form approximations for finite circular plate with convective sink boundary condition ($\text{Bi} = hb/k$).
  - Muzychka, Yovanovich & Culham (*J. Thermophys. Heat Transfer* 18(1), 45–51, 2004): Exact coordinate transformation mapping orthotropic plates ($k_r = k_{\parallel}$, $k_z = k_{\perp}$) to equivalent isotropic domains with $k_{\text{eff}} = \sqrt{k_{\parallel} k_{\perp}}$ and scaled thickness $t_{\text{eff}} = t\sqrt{k_{\parallel}/k_{\perp}}$.
  - Gholami & Bahrami (*J. Thermophys. Heat Transfer* 28(4), 679–686, 2014): Anisotropic plates with eccentric hotspots.
- **Asymptotic Connection to Original Calculus I Model ($C(x) = k_1 x + k_2/x$):**
  - In the thin-spreader limit ($\tau_{\text{eff}} \ll 1$, $\delta_1^2 k_{\parallel} t / (h b^2) \gg 1$), spreading resistance scales inversely with thickness: $R_s(x) \sim C_{\text{geom}} / (k_{\parallel} x)$, recovering the $k_2/x$ cooling cost term.
  - At larger $x$, $R_s(x)$ approaches the semi-infinite asymptote while 1D through-plane resistance $R_{\text{1D}}(x) = x / (k_{\perp} A_{\text{sp}})$ increases linearly with $x$, generating an intrinsic physical minimum in $T_{\max}(x)$ — especially pronounced in anisotropic materials where $k_{\parallel}/k_{\perp} \gg 1$.

---

## 4. Datacenter PUE, WUE, Carbon Intensity & Green AI Benchmarks

- **ASHRAE TC 9.9 Liquid Cooling Classes (5th Ed., 2021):** W17 ($17\,^\circ\text{C}$), W27 ($27\,^\circ\text{C}$), W32 ($32\,^\circ\text{C}$), W40 ($40\,^\circ\text{C}$), W45 ($45\,^\circ\text{C}$), W+ ($>45\,^\circ\text{C}$). Higher allowable coolant supply temperatures expand water-side economizer / dry-cooler operating hours and dramatically increase chiller COP (typically $+3\text{–}4\%$ chiller efficiency per $+1\,^\circ\text{C}$ supply temperature).
- **Power Usage Effectiveness (PUE):**
  - Industry average across all datacenters: $1.58$ (Patterson et al., *IEEE Computer* 55(7), 18–28, 2022).
  - Modern hyperscale air-cooled: $1.25\text{–}1.35$; Direct-to-chip liquid-cooled AI factory: $1.08\text{–}1.20$ depending on supply water class and chiller utilization (ASHRAE AI Data Center Framework, 2025–2026; Masanet et al., *Science* 367, 984–986, 2020).
- **Water Usage Effectiveness (WUE):**
  - Evaporative cooling tower physical baseline: latent heat of water $h_{fg} \approx 2.26\ \text{MJ/kg} \Rightarrow 1.59\ \text{L/kWh}$ pure evaporation; with cycles-of-concentration blowdown ($\sim 1.25\times$), $\sim 2.0\ \text{L/kWh}$ per unit of heat rejected evaporatively.
  - Typical on-site facility WUE ranges from $\sim 1.0\text{–}1.8\ \text{L/kWh}_{\text{IT}}$ for chiller + evaporative tower systems down to $< 0.25\ \text{L/kWh}_{\text{IT}}$ for warm-water dry/hybrid economized DLC facilities (Li, Yang, Islam & Ren, *Commun. ACM* 68(7), 54–61, 2025; OCP DCF Water-Heat-Energy Overview, 2026).
- **Carbon Intensity & Green AI:**
  - Global/US datacenter average grid carbon intensity: $0.429\ \text{kgCO}_2\text{e/kWh}$ (Patterson et al., 2022); baseline adopted here: $0.40\ \text{kgCO}_2\text{e/kWh}$ (with regional comparison: hydro/nuclear $0.08$, EU $0.25$, US avg $0.40$, coal-heavy $0.70\ \text{kgCO}_2\text{e/kWh}$).
  - Foundational Green AI literature: Schwartz, Dodge, Smith & Etzioni (*Commun. ACM* 63(12), 54–63, 2020); Luccioni, Viguier & Ligozat (*JMLR* 24(253), 1–15, 2023); Patterson et al. (*IEEE Computer* 55(7), 18–28, 2022); Li et al. (*Commun. ACM* 68(7), 54–61, 2025).
- **Cluster Scale & Economic Baseline:**
  - Reference cluster: $N_{\text{GPU}} = 1{,}024$ H100-class GPUs ($700\ \text{W}$ TDP each, $716.8\ \text{kW}$ GPU IT load), 4-year operational lifecycle, $85\%$ average utilization ($7{,}446\ \text{h/yr}$), industrial electricity tariff $p_e = \$0.10/\text{kWh}$ (Monte Carlo range $\$0.05\text{–}\$0.20/\text{kWh}$).
