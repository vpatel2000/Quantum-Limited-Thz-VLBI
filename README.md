# Classical-to-Quantum-Limited Terahertz VLBI Toolkit for Ray-Traced Shadows, Visibilities and Detection Requirements of Ultra-Compact Objects

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE.txt)
[![Astrophysics](https://img.shields.io/badge/Astrophysics-General%20Relativity-orange.svg)](https://arxiv.org/)
[![Interferometry](https://img.shields.io/badge/VLBI-EHT%20230%20GHz-9cf.svg)](https://eventhorizontelescope.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/vpatel2000/singularity-shadows/pulls)

---

## 📖 Overview

This repository provides an open-source, high-performance general relativistic ray-tracing, radiative transfer, and interferometric simulation pipeline for testing the black hole paradigm at event-horizon scales.

Using numerical integration of null geodesics and **optically thin Bondi-Michel spherical accretion flows**, the codebase simulates:
1. **Pixel-wise 2D intensity shadow maps** and **1D radial intensity cross-sections** for the **Schwarzschild black hole (BH)** and the **Joshi-Malafarina-Narayan (JMN-1) naked singularity (NS)**.
2. **Complex interferometric visibility profiles** ($`\mathcal{V}(u, v)`$, normalized visibility amplitudes $`\mathcal{A}(L)=|\mathcal{V}(L)|/\mathcal{V}(0)`$, and relative phases) corresponding to 230 GHz Terahertz VLBI observations with the **Event Horizon Telescope (EHT)** across baselines up to $`10\ \text{G}\lambda`$.
3. **Observational error modeling and sensitivity benchmarks** derived from empirical EHT 2017 Sagittarius A\* (Sgr A\*) calibrated data via Gaussian Process regression, determining the instrumental precision required to distinguish black holes from naked singularities.
4. **$`(b_0, b_1)`$ taper curves** matching equivalent source size between models ($`\theta_{\text{eq}} \approx 60\ \mu\text{as}`$) to ensure rigorous, fair astrophysical comparisons.
5. Exploration of the **$`M_0 < 2/3`$ "full-moon" shadow regime** in the JMN-1 spacetime where no photon sphere is formed.
6. A comprehensive **image processing and statistical comparison module** computing error-based (MSE, RMSE, PSNR), perceptual (SSIM), and information-theoretic metrics alongside hierarchical clustermaps.

The codebase is organized into **Main Manuscript Figures** (`Figure_*.ipynb` and `Figure_3_S4.py`), **Supplementary Paper Figures** (`Figure_S*.ipynb` and `Figure_3_S4.py`), and **Archived / Exploratory Notebooks** (`Figure_X*.ipynb`, not currently used in the paper).

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Astrophysical & Theoretical Background](#-astrophysical--theoretical-background)
  - [Spacetime Metrics](#spacetime-metrics)
  - [Accretion & Emission Models](#accretion--emission-models)
  - [Interferometric Visibilities](#interferometric-visibilities)
  - [Size Matching & Sensitivity Framework](#size-matching--sensitivity-framework)
- [Key Features](#-key-features)
- [Repository Structure](#-repository-structure)
  - [Data Sources](#data-sources)
- [Installation & Setup](#-installation--setup)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
- [Quickstart & Workflow](#-quickstart--workflow)
  - [1. Centralized Configuration](#1-centralized-configuration)
  - [2. Ray-Tracing Shadow Arrays](#2-ray-tracing-shadow-arrays)
  - [3. Generating Main Manuscript Figures](#3-generating-main-manuscript-figures)
  - [4. Generating Supplementary Paper Figures](#4-generating-supplementary-paper-figures)
  - [5. Running the 18-Case Sensitivity & Window Analysis](#5-running-the-18-case-sensitivity--window-analysis)
  - [6. Image Processing & Statistical Metrics](#6-image-processing--statistical-metrics)
- [Figure & Notebook Directory Tour](#-figure--notebook-directory-tour)
  - [Main Manuscript Figures](#1-main-manuscript-figures)
  - [Supplementary Material Figures](#2-supplementary-material-figures)
  - [Archived & Exploratory Notebooks](#3-archived--exploratory-notebooks-not-currently-used-in-paper)
- [Extending to Custom Spacetimes](#-extending-to-custom-spacetimes)
- [Contributing](#-contributing)
- [Citation & BibTeX](#-citation--bibtex)
- [License](#-license)

---

## 🌌 Astrophysical & Theoretical Background

### Spacetime Metrics

- **Schwarzschild Black Hole:**  
  Described by the static, vacuum line element:

```math
ds^2 = -\left(1 - \frac{2M}{r}\right)dt^2 + \left(1 - \frac{2M}{r}\right)^{-1}dr^2 + r^2(d\theta^2 + \sin^2\theta d\phi^2)
```

  The event horizon sits at $`r_H = 2M`$, the unstable photon sphere at $`r_{\text{ph}} = 3M`$, and the critical impact parameter (defining the shadow radius) is $`b_c = 3\sqrt{3}M \approx 5.196M`$.

- **JMN-1 Naked Singularity:**  
  An analytic equilibrium solution modeling gravitational collapse of inhomogeneous dust clouds (Joshi, Malafarina, & Narayan, 2011). The spacetime consists of an interior dust cloud ($`r \le R_b`$) matched to an exterior Schwarzschild spacetime at boundary $`R_b = \frac{2M}{M_0}`$, parameterized by the matching parameter $`M_0`$:
  - **$`M_0 > 2/3`$ (e.g., fiducial $`M_0 = 0.7`$):** An exterior photon sphere exists at $`r_{\text{ph}} = 3M`$, yielding a shadow with central flux depression similar to a black hole.
  - **$`M_0 < 2/3`$ (e.g., $`M_0 \in [0.15, 0.4, 0.6, 0.65]`$):** No photon sphere is formed. Photons traverse the interior without trapped orbits, creating a bright central peak or "full-moon" shadow profile.

### Accretion & Emission Models

Emission originates from infalling plasma under Bondi-Michel spherical accretion. The monochromatic emissivity $`j_\nu`$ obeys power-law fall-offs:
- **`em.1` (`jx`):** $`j_\nu \propto r^{-4}`$
- **`em.2` (`j3`):** $`j_\nu \propto r^{-3}`$
- **`em.3` (`j2`):** $`j_\nu \propto r^{-2}`$

An innermost accretion boundary $`R_{\text{in}}`$ (or $`r_{\text{cut}}`$) is imposed such that $`j_\nu = 0`$ for $`r < R_{\text{in}}`$, testing $`R_{\text{in}} \in \lbrace 2.0, 3.0, 3.6, 3.8, 5.0, 6.0\rbrace \ GM/c^2`$.

### Interferometric Visibilities

The complex visibility $`\mathcal{V}(u, v)`$ observed by an interferometer is the 2D spatial Fourier transform of the source sky brightness $`I(\alpha, \beta)`$:

```math
\mathcal{V}(u, v) = \iint I(\alpha, \beta) \exp\left[-2\pi i (u\alpha + v\beta)\right] d\alpha\, d\beta
```

Under circular symmetry, this reduces to the 1D Hankel transform of zeroth order:

```math
\mathcal{V}(L) = 2\pi \int_0^\infty I(\rho) J_0(2\pi L \rho) \rho\, d\rho
```

where $`L = \sqrt{u^2 + v^2}`$ is the baseline length in units of the observing wavelength (quoted in $`\text{G}\lambda`$), $`\rho`$ is the angular radius on the sky, and $`J_0`$ is the zeroth-order Bessel function of the first kind.

### Size Matching & Sensitivity Framework

To address the core observational question: **how small must the measurement error of a Terahertz interferometer be to distinguish a Schwarzschild black hole from a JMN-1 naked singularity in the visibilities of Sgr A\*, and on which baselines?**

The pipeline evaluates 18 astrophysical model cases ($`3\ \text{emissivity models } \text{EM} \in \lbrace 1, 2, 3\rbrace  \times 6\ \text{inner accretion edges } R_{\text{in}} \in \lbrace 2.0, 3.0, 3.6, 3.8, 5.0, 6.0\rbrace \ M`$) using the following rigorous definitions and detection criteria (see [`generated_paper_figures/cases/summary_table.txt`](generated_paper_figures/cases/summary_table.txt)):

#### 1. Set-up & Allowed Tapers
- Both spacetimes are ray-traced for the identical Bondi-Michel accretion flow; each case fixes the emissivity model ($`\text{EM}`$) and the Schwarzschild inner accretion edge $`R_{\text{in}}`$ (the JMN-1 image does not use $`R_{\text{in}}`$).
- The raw intensity images are multiplied by a smooth outer cut-off (taper) from impact parameter $`b_0`$ to $`b_1`$.
- Every pair $`(b_0, b_1)`$ that makes the Schwarzschild image match the target equivalent Gaussian source size $`\theta_{\text{eq}} = 60\ \mu\text{as}`$ (consistent with EHT Sgr A\* observations) is retained. These form the family of **"allowed tapers"**.
- All subsequent sensitivity and detection results hold conservatively for **all** allowed tapers.

#### 2. Visibility Amplitudes & Spacetime Difference

At baseline $`L`$ (in $`\text{G}\lambda`$), the visibility amplitude is normalized to the zero-baseline total flux $`\mathcal{V}(0) \equiv V_0`$:

```math
\mathcal{A}(L) = \frac{|\mathcal{V}(L)|}{\mathcal{V}(0)}
```

expressing $`\mathcal{A}(L)`$ as a fraction of the total flux.

The signed visibility difference between the two spacetimes is:

```math
\mathcal{D}(L) = \mathcal{A}_{\text{JMN1}}(L) - \mathcal{A}_{\text{Sch}}(L)
```

representing the model contrast as a fraction of the total flux.

#### 3. Guaranteed Difference $`\mathcal{D}_{\text{lo}}(L)`$

To ensure distinguishability holds across every allowed taper, the **guaranteed difference** $`\mathcal{D}_{\text{lo}}(L)`$ is defined as the smallest magnitude $`|\mathcal{D}(L)|`$ over all allowed tapers, and is set strictly to zero wherever tapers disagree on the sign of $`\mathcal{D}(L)`$:

```math
\mathcal{D}_{\text{lo}}(L) = \begin{cases}
\min_{(b_0, b_1)} |\mathcal{D}(L)|, & \text{if all allowed tapers agree on the sign of } \mathcal{D}(L) \\
0, & \text{if tapers disagree on the sign of } \mathcal{D}(L)
\end{cases}
```

*Physical rationale:* Because allowed tapers form a continuous 1D family and $`\mathcal{D}(L)`$ varies smoothly along it, whenever $`\mathcal{D}(L)`$ changes sign across tapers, there exists an intermediate allowed taper where $`\mathcal{D}(L) = 0`$. Hence, no distinction is guaranteed at that baseline.

- **Peak guaranteed difference ($`\mathcal{D}_{\text{lo,max}}`$):** The largest guaranteed difference across all baselines, $`\mathcal{D}_{\text{lo,max}} \equiv \max_L \mathcal{D}_{\text{lo}}(L)`$, occurring at the optimal baseline $`L_{\text{best}}`$.

#### 4. Instrument Precision & Detection Rule

Instrumental measurement error for a single visibility ($`1\sigma`$) is expressed as a fraction of total flux $`V_0`$:

```math
\epsilon = \frac{\sigma}{V_0} \quad \Longleftrightarrow \quad \sigma = \epsilon \cdot V_0
```

For Sgr A\* ($`V_0 \approx 2.2\ \text{Jy}`$), a fractional precision of $`\epsilon = 10^{-4}`$ corresponds to an observational sensitivity of $`\sigma \approx 0.22\ \text{mJy}`$.

A difference between the two spacetimes is detected at baseline $`L`$ at signal-to-noise ratio $`\Psi \ge \Psi_{\text{th}} = 3`$ ($`3\sigma`$ threshold) if:

```math
\epsilon \le \epsilon_{\text{req}}(L) \equiv \frac{\mathcal{D}_{\text{lo}}(L)}{\Psi_{\text{th}}}
```

*(Note: because $`\mathcal{D}_{\text{lo}}(L)`$ is already normalized as a fraction of total flux, no additional $`V_0`$ enters the denominator.)*

Only instrument noise is included in the requirement $`\epsilon_{\text{req}}(L)`$. Two further noise levels are used for context:

- **Today's errors, $`\epsilon_{\text{obs}}(L) = \sigma_{\text{obs}}(L)/V_0`$:** the statistical (thermal-noise) uncertainties of the EHT 2017 April 7 Sgr A\* data, interpolated over baseline by Gaussian Process regression (median and 95% band; see `supervised_learning_error_function/`).
- **Refractive-scattering floor, $`\epsilon_{\text{floor}} = 4\times10^{-3}`$:** the "Const" refractive noise budget of 0.4% of the total flux from EHT Sgr A\* Paper III (Sec. 6.1), added in quadrature to the instrument noise, $`\epsilon_{\text{tot}}^2 = \epsilon^2 + \epsilon_{\text{floor}}^2`$. A single epoch reaches $`\Psi_{\text{th}}`$ only if $`\mathcal{D}_{\text{lo,max}} > \Psi_{\text{th}}\ \epsilon_{\text{floor}} = 1.2\times10^{-2}`$; otherwise $`N_{\text{ep}} \ge (\Psi_{\text{th}}\epsilon_{\text{floor}}/\mathcal{D}_{\text{lo,max}})^2`$ independent epochs must be averaged. Intrinsic variability of Sgr A\* is not included.

#### 5. Baseline Detection Windows & Sensitivity Benchmarks

- **Detection Window and its width $`\mathcal{W}(\epsilon)`$:** The detection window is the set of baselines $`\lbrace L \le 10\ \text{G}\lambda : \epsilon_{\text{req}}(L) \ge \epsilon\rbrace `$, and $`\mathcal{W}(\epsilon)`$ is its total width. A smaller error $`\epsilon`$ (better instrument) opens a wider baseline window. Windows often feature disjoint segments separated by visibility nulls where $`\mathcal{D}_{\text{lo}}(L)`$ drops.
- **Widest Reachable Window ($`\mathcal{W}_{\text{best}}`$):** For an idealized instrument with precision limit $`\epsilon_{\text{min}} = 10^{-6}`$, the widest reachable window is $`\mathcal{W}_{\text{best}} \equiv \mathcal{W}(\epsilon_{\text{min}})`$.
- **First Detection Error ($`\epsilon_1`$):** Instrument error needed for a first detection, achieved exclusively on the single best baseline $`L_{\text{best}}`$: $`\epsilon_1 = \mathcal{D}_{\text{lo,max}} / \Psi_{\text{th}} = \max_L \epsilon_{\text{req}}(L)`$.
- **50% Window Error ($`\epsilon_{50}`$):** Largest error whose window covers at least 50% of the widest reachable window ($`\mathcal{W}(\epsilon) \ge 0.5\  \mathcal{W}_{\text{best}}`$), with baseline span $`L(\epsilon_{50})`$.
- **90% Window Error ($`\epsilon_{90}`$):** Largest error whose window covers at least 90% of the widest reachable window ($`\mathcal{W}(\epsilon) \ge 0.9\  \mathcal{W}_{\text{best}}`$), with baseline span $`L(\epsilon_{90})`$.

#### 6. Common Baseline Ranges (All 18 Cases)

A baseline is **common** if it lies inside the detection window of **every single case** out of all 18 cases (intersection of windows). In these common bands, the two spacetimes can be told apart irrespective of the emissivity model and inner accretion cut-off.

The required instrument precision $`\epsilon_{\text{needed}}`$ across all 18 cases is governed by the most demanding case (emissivity model `em.3`, $`j_\nu \propto r^{-2}`$, with inner cutoff $`R_{\text{in}} = 2M`$):

- **Common window at $`\epsilon_{50}`$:** $`1.43\text{--}2.34`$, $`2.55\text{--}3.12`$, and $`5.94\text{--}6.23\ \text{G}\lambda`$ (total width $`1.80\ \text{G}\lambda`$), requiring precision $`\epsilon \le 1.64 \times 10^{-5}`$ ($`\sigma \le 0.036\ \text{mJy}`$ at $`V_0 = 2.2\ \text{Jy}`$).
- **Common window at $`\epsilon_{90}`$:** $`0.64\text{--}2.34`$, $`2.49\text{--}3.57`$, $`4.75\text{--}5.23`$, $`5.93\text{--}6.67`$, and $`9.38\text{--}9.49\ \text{G}\lambda`$ (total width $`4.16\ \text{G}\lambda`$), requiring precision $`\epsilon \le 4.29 \times 10^{-6}`$ ($`\sigma \le 0.00943\ \text{mJy}`$ at $`V_0 = 2.2\ \text{Jy}`$).
- **Universal Optimal Baseline ($`L^*`$):** At $`L^* = 2.64\ \text{G}\lambda`$, an instrument with precision $`\epsilon \le 3.22 \times 10^{-5}`$ ($`\sigma \le 0.0708\ \text{mJy}`$) achieves detection for all 18 cases simultaneously, about 28 times below the Gaussian-process estimate of the 2017 EHT statistical uncertainty there ($`\sigma_{\text{obs}} \simeq 2.0\ \text{mJy}`$):

```math
\epsilon^* = \max_L \min_{\text{cases}} \epsilon_{\text{req}}(L)
```

---

## ⚡ Key Features

- 🔭 **General Relativistic Ray-Tracing:** High-precision integration of null geodesics across Schwarzschild BH and JMN-1 NS metrics.
- 💻 **Parallel Multiprocessing Engine:** Fast rendering of pixel-wise $`N \times N`$ shadow arrays on multi-core CPUs via Python's `multiprocessing`.
- 📡 **Interferometric VLBI Synthesizer:** Computes 1D/2D visibility amplitudes, relative phases, and $`(u, v)`$ Fourier coverage up to $`10\ \text{G}\lambda`$.
- 🔬 **Instrumental Sensitivity & Baseline Windows:** Computes required instrument precision ($`\epsilon_{\text{req}}`$) and baseline detection windows across 18 parameter cases.
- 📊 **Empirical Observational Error Modeling:** Gaussian Process error modeling based on calibrated EHT 2017 Sgr A\* data (`supervised_learning_error_function/`).
- ⚙️ **Centralized Parameter Management:** Fully unified parameter system in `parameters.txt` and `parameters.py` controlling astrophysics, geometry, resolution, and visualization settings.
- 🖼️ **Rigorous Quantitative Image Metrics:** Statistical and perceptual comparison (SSIM, MSE, PSNR, hierarchical clustering, difference heatmaps).
- 📜 **Clean Paper Code Organization:** Strict separation into **Main Manuscript** figures, **Supplementary Information** figures, and **Archived** exploratory figures.

---

## 📂 Repository Structure

```text
├── README.md                           # Project documentation (this file)
├── LICENSE.txt                         # Creative Commons Attribution 4.0 License
├── requirements.txt                    # Python package dependencies
│
├── parameters.txt                      # Central configuration file for physical/grid parameters
├── parameters.py                       # Parameter parser and astrophysical unit conversion module
│
├── shadow_image_generator.py           # Multi-threaded 2D shadow ray-tracing script
├── analysis_engine.py                  # Core analysis engine for intensity profiles & comparisons
├── intensity_routines.py               # Intensity domain plotting utilities (pizza plots, diff slices)
├── visibility_routines.py               # Visibility domain & Hankel transform routines
├── b0_b1.py                            # (b0, b1) taper curve generator & source size matching
├── visibility_b0_b1_sensitivity.py     # Sensitivity bands, error thresholds & visibility analysis
├── jmn_full_moon_routines.py           # Specific routines for M0 < 2/3 (full-moon shadow regime)
│
├── physics_module/                     # General relativity & radiative transfer classes
│   ├── __init__.py
│   ├── shadow.py                       # Schwarzschild black hole ray-tracing (em.2 & em.3)
│   ├── shadow_jx.py                    # Schwarzschild black hole with em.1 (r^-4 emissivity)
│   ├── shadow_jmn1.py                  # JMN-1 naked singularity ray-tracing (em.2 & em.3)
│   ├── shadow_jmn1_jx.py               # JMN-1 naked singularity with em.1 (r^-4 emissivity)
│   └── shadow_plotter.py               # Ray-tracing visualization helper class
│
├── supervised_learning_error_function/ # GP error modeling from calibrated EHT 2017 Sgr A* data
│   ├── generate_sigma_obs_gp.py        # Gaussian Process training script producing sigma_obs_gp.npz
│   ├── preprocessed_vis_097_vishwas.csv# Preprocessed EHT 2017 visibility measurements
│   ├── sigma_obs_gp.npz                # Trained GP observational standard deviation vs baseline
│   ├── check_plot_gp.png               # GP fit validation plot
│   └── README_EHT_error_function.md    # Methodological documentation for GP error modeling
│
├── =========================================================================
├── MAIN MANUSCRIPT FIGURES (Letters Main Paper)
├── =========================================================================
├── Figure_1.ipynb                      # [Main Fig. 1] Multi-resolution ray-tracing comparison
├── Figure_2.ipynb                      # [Main Fig. 2] 2D intensity difference maps (Part I: Rin = 2, 3)
├── Figure_3_S4.py                      # [Main Fig. 3 & Supp Fig. S4] Sensitivity & window pipeline
│
├── =========================================================================
├── SUPPLEMENTARY PAPER FIGURES (Letters Supplementary Information)
├── =========================================================================
├── Figure_S1.ipynb                     # [Supp Fig. S1] 2D intensity difference maps (Part II: Rin = 3.6, 5, 6)
├── Figure_S2.ipynb                     # [Supp Fig. S2] 1D radial difference profiles (Part I: Rin = 2, 3, 3.6)
├── Figure_S3.ipynb                     # [Supp Fig. S3] 1D radial difference profiles (Part II: Rin = 3.8, 5, 6)
│                                       # [Supp Fig. S4] generated by Figure_3_S4.py (windows_all_cases.pdf)
├── Figure_S5_image_metrics.ipynb       # [Supp Fig. S5] Quantitative image metrics (SSIM, heatmaps, clustermaps)
│
├── =========================================================================
├── ARCHIVED / EXPLORATORY FIGURES (Not Currently Used in Paper)
├── =========================================================================
├── Figure_X1_validation.ipynb          # Accretion geometry & Schwarzschild shadow morphology validation
├── Figure_X2_visibility_EHT2017_overlay.ipynb # 2D visibility Fourier overlay with EHT 2017 UV tracks
├── Figure_X3_use_Figure_3_S4.ipynb     # Exploratory MCMC / (b0, b1) taper search (superseded by Figure_3_S4.py)
├── Figure_X4_not_required_currently.ipynb # Ray-tracing architectural layout schematic note (Inkscape)
├── Figure_X5_archived.ipynb            # Relative visibility amplitude differences over 0 <= q <= 10 Glambda
├── Figure_X6_phase_differences_archived.ipynb # Relative interferometric phase differences
├── Figure_X7_jmn_fullMoon_shadow.ipynb # JMN-1 "full-moon" shadow regime (M0 < 2/3) simulations
├── Figure_X8_jmn_fullMoon_visibility.ipynb # Full-moon regime visibility amplitude profiles
│
├── img_pross_analysis.ipynb            # Standalone image metrics & hierarchical clustering notebook
│
├── ER6_SGRA_2017_096_hi_casa_netcal-LMTcal_StokesI.csv  # Calibrated Sgr A* Stokes I visibility table (from the EHT release below)
├── EHTC_FirstSgrAResults_May2022/      # Public EHTC Sgr A* data release (CSV, TXT, UVFITS); see "Data Sources"
│
├── emission+geometry/                  # Precomputed ray-traced NumPy arrays (.npy)
│   ├── schbh/                          # Schwarzschild data (j2, j3, jx)
│   ├── jmn1/                           # JMN-1 data (j2, j3, jx)
│   └── diff_jmn1_schbh/                # Difference maps and line profiles
│
├── generated_paper_figures/            # Publication-ready vector figures (PDF/PNG) & case outputs
│   ├── cases/                          # Individual results for all 18 cases (emX_rinY)
│   │   ├── summary_table.txt           # Plaintext summary table of sensitivity and common windows
│   │   └── summary_table.tex           # LaTeX summary table for the manuscript
│   ├── sensitivity_all_cases.pdf       # Main Manuscript Figure 3
│   ├── windows_all_cases.pdf           # Supplementary Paper Figure S4
│   ├── diff_partI.pdf                  # Main Manuscript Figure 2
│   ├── diff_PartII.pdf                 # Supplementary Paper Figure S1
│   ├── lineplots_diff_label1.pdf       # Supplementary Paper Figure S2
│   ├── lineplots_diff_label2.pdf       # Supplementary Paper Figure S3
│   └── ...
└── img_processing_results/             # Output plots, heatmaps, and clustermaps from image metrics
```

### Data Sources

The folder `EHTC_FirstSgrAResults_May2022/` and the file `ER6_SGRA_2017_096_hi_casa_netcal-LMTcal_StokesI.csv` contain the **publicly released EHT 2017 Sgr A\* calibrated data** (EHT data product 2022-D02-01), included here unchanged for convenience. They are not part of this work's own output. The original release is available from the CyVerse Data Commons, [doi:10.25739/m140-ct59](https://doi.org/10.25739/m140-ct59), and the EHT data portal (https://eventhorizontelescope.org/for-astronomers/data). If you use these data, please cite the EHT Collaboration's release paper, *First Sagittarius A\* Event Horizon Telescope Results. II* (EHT Collaboration 2022, ApJL, 930, L13).

The file `supervised_learning_error_function/preprocessed_vis_097_vishwas.csv` is derived from the April 7 (DOY 097) data of this release by the preprocessing described in `supervised_learning_error_function/README_EHT_error_function.md`.

---

## 🛠 Installation & Setup

### Prerequisites

- **Operating System:** Linux / macOS / Windows (WSL recommended on Windows).
- **Python:** Python 3.9 or higher.
- **Hardware:** Multi-core CPU (recommended: 8–16 cores / 16–32 threads) for ray-tracing grids.

### Environment Setup

1. **Clone the repository:**
   ```sh
   git clone https://github.com/vpatel2000/singularity-shadows.git
   cd singularity-shadows
   ```

2. **Create and activate a virtual environment:**
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```sh
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🚀 Quickstart & Workflow

### 1. Centralized Configuration

All physical and computational parameters are defined in `parameters.txt` and accessible programmatically through `parameters.py`:

```python
# In any script or Jupyter Notebook:
from parameters import rlims, R, m0, M0, em_models

# Direct access to parsed parameters:
print(f"Innermost accretion radii: {R}")
print(f"Fiducial JMN-1 parameter: {m0}")
```

Key configurable fields include:
- `m0 = 0.7`: Fiducial matching parameter for JMN-1 singularity ($`M_0 > 2/3`$).
- `M0 = [0.15, 0.4, 0.6, 0.65]`: Parameters for the $`M_0 < 2/3`$ full-moon shadow regime.
- `R = [2, 3, 3.6, 3.8, 5, 6]`: Innermost cutoff radii in gravitational units ($`GM/c^2`$).
- `em_models = [2, 3, 'x']`: Emission models ($`em.3`$, $`em.2`$, $`em.1`$).
- `gamma = 4.14e6`: Sgr A\* black hole mass in solar units ($`M_\odot`$).
- `obs_dist_sgrA = 8127`: Sgr A\* distance in parsecs.
- `nSlots = 18`: Number of worker processes for parallel ray tracing.

### 2. Ray-Tracing Shadow Arrays

To precompute ray-traced intensity arrays on a 2D spatial grid:

```sh
python shadow_image_generator.py
```

This script:
- Computes impact parameters across the grid of size `nxy` $`\times`$ `nxy`.
- Performs numerical radiative transfer integration for the configured spacetime and emission law.
- Saves NumPy arrays (`.npy`) into `emission+geometry/schbh/` or `emission+geometry/jmn1/`.

### 3. Generating Main Manuscript Figures

Start the Jupyter environment or run the respective figure scripts:

```sh
jupyter lab
```

- **Figure 1:** Open `Figure_1.ipynb` to view the multi-resolution ray-tracing comparison and grid convergence.
- **Figure 2:** Execute `Figure_2.ipynb` to generate the 2D relative intensity difference maps and radial profiles for compact accretion cutoffs ($`R_{\text{in}} \in \lbrace 2.0, 3.0\rbrace `$). Output saved to `generated_paper_figures/diff_partI.pdf`.
- **Figure 3:** Run the sensitivity analysis pipeline:
  ```sh
  python Figure_3_S4.py
  ```
  This computes the $`(b_0, b_1)`$ taper curves, visibility envelopes, observational error comparisons, and required instrument precision across all 18 cases, outputting `generated_paper_figures/sensitivity_all_cases.pdf` (Figure 3) and `generated_paper_figures/windows_all_cases.pdf` (Figure S4).

### 4. Generating Supplementary Paper Figures

- **Figure S1:** Execute `Figure_S1.ipynb` to generate the extended 2D difference maps for larger accretion cutoffs ($`R_{\text{in}} \in \lbrace 3.6, 5.0, 6.0\rbrace `$). Output saved to `generated_paper_figures/diff_PartII.pdf`.
- **Figure S2:** Execute `Figure_S2.ipynb` to generate the 9-panel 1D radial difference cross-sections $`\Delta I(b)`$ across $`M_0`$ variations for $`R_{\text{in}} \in \lbrace 2.0, 3.0, 3.6\rbrace `$. Output saved to `generated_paper_figures/lineplots_diff_label1.pdf`.
- **Figure S3:** Execute `Figure_S3.ipynb` to generate the 9-panel 1D radial difference cross-sections $`\Delta I(b)`$ across $`M_0`$ variations for $`R_{\text{in}} \in \lbrace 3.8, 5.0, 6.0\rbrace `$. Output saved to `generated_paper_figures/lineplots_diff_label2.pdf`.
- **Figure S4:** Generated automatically when running `python Figure_3_S4.py` (strip chart showing baseline detection windows across all 18 cases saved to `generated_paper_figures/windows_all_cases.pdf`).
- **Figure S5:** Execute `Figure_S5_image_metrics.ipynb` to compute SSIM maps, metric line profiles, and emission model heatmaps/clustermaps. Outputs saved into `img_processing_results/`.

### 5. Running the 18-Case Sensitivity & Window Analysis

`Figure_3_S4.py` drives the complete astrophysical parameter sweep across all 18 cases ($`3\ \text{emissivity models} \times 6\ \text{accretion cutoffs}`$):

```sh
python Figure_3_S4.py
```

- Each case is stored in `generated_paper_figures/cases/em<EM>_rin<R>/` containing:
  - `report.txt`: Numerical summary of instrument requirements $`\epsilon_1, \epsilon_{50}, \epsilon_{90}`$ and optimal baselines.
  - `b0_b1_solutions.txt`: Computed taper curve pairs.
  - `data.npz`: Saved visibility difference arrays and GP observational noise bands.
- Global outputs:
  - `generated_paper_figures/cases/summary_table.txt` & `.tex`: Full summary table across all cases with identified common baseline windows.
  - `generated_paper_figures/sensitivity_all_cases.pdf` (Figure 3 of the main paper).
  - `generated_paper_figures/windows_all_cases.pdf` (Figure S4 of the supplementary paper).

### 6. Image Processing & Statistical Metrics

Run `Figure_S5_image_metrics.ipynb` or `img_pross_analysis.ipynb` to compute:
- Structural Similarity Index (SSIM) maps.
- Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and Peak Signal-to-Noise Ratio (PSNR).
- Perceptual distances and difference metrics.
- Correlation heatmaps and hierarchical clustermaps across emission laws and accretion cutoffs.

---

## 📊 Figure & Notebook Directory Tour

### 1. Main Manuscript Figures

Figures included in the main Letters manuscript:

| Script / Notebook | Paper Figure | Focus & Description | Output Artifact |
| :--- | :--- | :--- | :--- |
| **`Figure_1.ipynb`** | **Figure 1** | Multi-resolution shadow ray-tracing comparison and numerical grid convergence ($`1000 \times 1000`$ vs higher resolutions) | Schematic layout |
| **`Figure_2.ipynb`** | **Figure 2** | 2D relative intensity difference maps $`\Delta I / I_{\text{Sch}}`$ (pizza-slice plots) and 1D radial cross-sections between JMN-1 NS ($`M_0 = 0.7`$) and Schwarzschild BH for compact cutoffs $`R_{\text{in}} \in \lbrace 2.0, 3.0\rbrace \ GM/c^2`$ across emission models `em.1`, `em.2`, `em.3` | `generated_paper_figures/diff_partI.pdf` |
| **`Figure_3_S4.py`** | **Figure 3** | Comprehensive 4-panel sensitivity analysis figure: (a) normalized amplitudes $`\mathcal{A}(L)=\vert \mathcal{V}(L)\vert /\mathcal{V}(0)`$ with bands over the $`(b_0, b_1)`$ taper family, (b) difference $`\vert \mathcal{D}(L)\vert `$ against the detection thresholds $`\Psi_{\text{th}}\epsilon`$ for today's GP EHT errors $`\epsilon_{\text{obs}}(L)`$ (with 95% band), $`\epsilon_{50}`$, $`\epsilon_{90}`$, and the refractive floor $`\epsilon_{\text{floor}}`$, with detection windows shaded, (c) window width $`\mathcal{W}(\epsilon)`$ with $`\epsilon_1`$, $`\epsilon_{50}`$, $`\epsilon_{90}`$, $`\epsilon_{\min}`$, (d) box plots of the required error across all 18 cases | `generated_paper_figures/sensitivity_all_cases.pdf`<br>`generated_paper_figures/sensitivity_all_cases.png` |

---

### 2. Supplementary Material Figures

Figures included in the Supplementary Information accompanying the main Letters manuscript:

| Script / Notebook | Supplementary Figure | Focus & Description | Output Artifact |
| :--- | :--- | :--- | :--- |
| **`Figure_S1.ipynb`** | **Figure S1** | Extended 2D relative intensity difference maps and radial profiles between JMN-1 NS and Schwarzschild BH for extended accretion cutoffs $`R_{\text{in}} \in \lbrace 3.6, 5.0, 6.0\rbrace \ GM/c^2`$ across emission models `em.1`, `em.2`, `em.3` | `generated_paper_figures/diff_PartII.pdf` |
| **`Figure_S2.ipynb`** | **Figure S2** | Systematic 9-panel 1D radial intensity difference cross-sections $`\Delta I(b) = I_{\text{JMN1}}(b) - I_{\text{Sch}}(b)`$ across $`M_0`$ variations and emission models for compact accretion boundaries $`R_{\text{in}} \in \lbrace 2.0, 3.0, 3.6\rbrace \ GM/c^2`$ | `generated_paper_figures/lineplots_diff_label1.pdf` |
| **`Figure_S3.ipynb`** | **Figure S3** | Systematic 9-panel 1D radial intensity difference cross-sections $`\Delta I(b)`$ across $`M_0`$ variations and emission models for extended accretion boundaries $`R_{\text{in}} \in \lbrace 3.8, 5.0, 6.0\rbrace \ GM/c^2`$ | `generated_paper_figures/lineplots_diff_label2.pdf` |
| **`Figure_3_S4.py`** | **Figure S4** | Baseline detection window strip chart across all 18 astrophysical cases: shows the detection windows at $`\epsilon_{50}`$ and $`\epsilon_{90}`$ with common baseline detection regimes highlighted | `generated_paper_figures/windows_all_cases.pdf`<br>`generated_paper_figures/windows_all_cases.png` |
| **`Figure_S5_image_metrics.ipynb`** | **Figure S5** | Quantitative image quality metrics: 2D Structural Similarity Index (SSIM) maps, MSE/PSNR line profiles, emission model heatmaps, and hierarchical clustermaps | `img_processing_results/heatmaps_comparison.pdf`<br>`img_processing_results/clustermaps_comparison_em*.pdf` |

---

### 3. Archived & Exploratory Notebooks (Not Currently Used in Paper)

Exploratory, validation, and historical notebooks retained for reproducibility and extended study:

| Notebook | Focus & Description | Status / Former Role | Output Artifact |
| :--- | :--- | :--- | :--- |
| **`Figure_X1_validation.ipynb`** | Accretion geometry and Schwarzschild BH shadow morphology validation across $`R_{\text{in}}`$ and emission laws | Validation notebook (draft Fig. 2) | `generated_paper_figures/emission_geometry_schbh.pdf` |
| **`Figure_X2_visibility_EHT2017_overlay.ipynb`** | 2D visibility amplitude map in $`(u, v)`$ Fourier space overlaid with EHT 2017 UV baseline tracks | Observational overlay (draft Fig. 7) | `generated_paper_figures/visibility_EHT2017_overlay.pdf` |
| **`Figure_X3_use_Figure_3_S4.ipynb`** | MCMC $`(b_0, b_1)`$ taper search, visibility amplitude variation, and EHT 2017 data overlay | Prototype notebook; superseded by `Figure_3_S4.py` | `generated_paper_figures/jmn-sch_vis_EHT2017.pdf` |
| **`Figure_X4_not_required_currently.ipynb`** | Observational geometry and architectural ray-tracing schematic note | Separate Inkscape layout (draft Fig. 9) | Vector schematic |
| **`Figure_X5_archived.ipynb`** | Relative visibility amplitude difference curves $`\Delta \vert V\vert (q) / \vert V_{\text{Sch}}\vert (q)`$ over $`0 \le q \le 10\ \text{G}\lambda`$ | Archived visibility study (draft Fig. 10) | `generated_paper_figures/relative_va_lineplots_full.pdf` |
| **`Figure_X6_phase_differences_archived.ipynb`** | Relative interferometric phase differences between JMN-1 NS and Schwarzschild BH | Archived phase study (draft Fig. 11) | `generated_paper_figures/relative_phase_lineplots_full.pdf` |
| **`Figure_X7_jmn_fullMoon_shadow.ipynb`** | Ray-traced shadow simulations for the $`M_0 < 2/3`$ JMN-1 "full-moon" shadow regime ($`M_0 \in \lbrace 0.15, 0.4, 0.6, 0.65\rbrace `$) | Full-moon shadow exploration (draft Fig. 12) | `generated_paper_figures/jmn1_full_moon.pdf` |
| **`Figure_X8_jmn_fullMoon_visibility.ipynb`** | Visibility amplitude profiles and signatures for the $`M_0 < 2/3`$ full-moon shadow regime | Full-moon visibility study (draft Fig. 13) | `generated_paper_figures/jmn1_full_va.pdf` |

---

## 🔬 Extending to Custom Spacetimes

To implement and simulate a new static, spherically symmetric spacetime metric:

1. **Define the metric and ray-tracing class:**  
   Create `physics_module/shadow_[metric_name].py` by inheriting from or adapting `physics_module/shadow_jmn1.py`. Implement:
   - Metric coefficients $`g_{tt}(r)`$ and $`g_{rr}(r)`$.
   - Effective potential $`V_{\text{eff}}(r)`$ and turning point conditions $`dr/d\lambda = 0`$.
   - Radiative transfer integration along null geodesics.

2. **Add configuration entries:**  
   Define parameters in `parameters.txt` (e.g., metric parameters, integration tolerances).

3. **Set up array generation:**  
   Instantiate your class in `shadow_image_generator.py` and specify output directories in `emission+geometry/[metric_name]/`.

4. **Analyze visibilities and image metrics:**  
   Use `visibility_routines.py` for Hankel transforms, `b0_b1.py` and `Figure_3_S4.py` for sensitivity analysis, and `Figure_S5_image_metrics.ipynb` for quantitative comparisons against the Schwarzschild baseline.

---

## 🤝 Contributing

Contributions, bug reports, and suggestions are warmly welcomed! To contribute:

1. **Fork the repository** on GitHub.
2. **Create a descriptive feature branch:**
   ```sh
   git checkout -b feature/new-spacetime-model
   ```
3. **Commit your changes with clear messages:**
   ```sh
   git commit -m "Add Kerr-Newman shadow simulation module"
   ```
4. **Push your branch to GitHub:**
   ```sh
   git push origin feature/new-spacetime-model
   ```
5. **Open a Pull Request (PR)** against the `main` branch with an explanation of your modifications.

---

## 📌 Citation & BibTeX

If you use this code, please cite both the paper and the software:

**Paper** (arXiv preprint; journal details to be added after publication):

```bibtex
@misc{Patel2026_paper,
  author        = {Patel, Vishwas and Joshi, P. S. and Valiyakath, Swalih A. and Shukla, Munn V. and Pandya, Mehul R.},
  title         = {Quantum Noise-Limited Terahertz Interferometry for Distinguishing Ultra-Compact Supermassive Galactic Objects},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc},
  note          = {arXiv number to be added}
}
```

**Software** (this repository, archived on Zenodo):

```bibtex
@software{Patel2026_code,
  author    = {Patel, Vishwas and Joshi, P. S. and Valiyakath, Swalih A. and Shukla, Munn V. and Pandya, Mehul R.},
  title     = {Classical-to-Quantum-Limited Terahertz VLBI Toolkit for Ray-Traced Shadows, Visibilities and Detection Requirements of Ultra-Compact Objects},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.24509272},
  url       = {https://doi.org/10.5281/zenodo.24509272}
}
```

> **Zenodo Archive:**  
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24509272.svg)](https://doi.org/10.5281/zenodo.24509272)

---

## 📜 License

This project is licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.  
See the [LICENSE.txt](LICENSE.txt) file for full details.