# Interferometric Terahertz Signatures and Associated Singularity Shadow Simulations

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
2. **Complex interferometric visibility profiles** ($V(u, v)$, visibility amplitudes, and relative phases) corresponding to 230 GHz Terahertz VLBI observations with the **Event Horizon Telescope (EHT)** across baselines up to $10\ \text{G}\lambda$.
3. Direct comparison against public **EHT 2017 Sagittarius A\* (Sgr A\*) calibrated visibility data** (EHTC May 2022 data release).
4. Exploration of the **$M_0 < 2/3$ "full-moon" shadow regime** in the JMN-1 spacetime where no photon sphere is formed.
5. A comprehensive **image processing and statistical comparison module** computing error-based (MSE, RMSE, PSNR), perceptual (SSIM), and information-theoretic metrics alongside hierarchical clustermaps.

The framework is modular, scalable via Python multiprocessing, and readily extensible to arbitrary static, spherically symmetric spacetimes and accretion geometries.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Astrophysical & Theoretical Background](#-astrophysical--theoretical-background)
  - [Spacetime Metrics](#spacetime-metrics)
  - [Accretion & Emission Models](#accretion--emission-models)
  - [Interferometric Visibilities](#interferometric-visibilities)
- [Key Features](#-key-features)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
- [Quickstart & Workflow](#-quickstart--workflow)
  - [1. Centralized Configuration](#1-centralized-configuration)
  - [2. Ray-Tracing Shadow Arrays](#2-ray-tracing-shadow-arrays)
  - [3. Running Notebook Figures](#3-running-notebook-figures)
  - [4. Observational EHT Comparison](#4-observational-eht-comparison)
  - [5. Image Processing Analysis](#5-image-processing-analysis)
- [Notebook & Figure Directory Tour](#-notebook--figure-directory-tour)
- [Extending to Custom Spacetimes](#-extending-to-custom-spacetimes)
- [Contributing](#-contributing)
- [Citation & BibTeX](#-citation--bibtex)
- [License](#-license)

---

## 🌌 Astrophysical & Theoretical Background

### Spacetime Metrics

- **Schwarzschild Black Hole:**  
  Described by the static, vacuum line element:
  $$ds^2 = -\left(1 - \frac{2M}{r}\right)dt^2 + \left(1 - \frac{2M}{r}\right)^{-1}dr^2 + r^2(d\theta^2 + \sin^2\theta d\phi^2)$$
  The event horizon sits at $r_H = 2M$, the unstable photon sphere at $r_{\text{ph}} = 3M$, and the critical impact parameter (defining the shadow radius) is $b_c = 3\sqrt{3}M \approx 5.196M$.

- **JMN-1 Naked Singularity:**  
  An analytic equilibrium solution modeling gravitational collapse of inhomogeneous dust clouds (Joshi, Malafarina, & Narayan, 2011). The spacetime consists of an interior dust cloud ($r \le R_b$) matched to an exterior Schwarzschild spacetime at boundary $R_b = \frac{2M}{M_0}$, parameterized by the matching parameter $M_0$:
  - **$M_0 > 2/3$ (e.g., fiducial $M_0 = 0.7$):** An exterior photon sphere exists at $r_{\text{ph}} = 3M$, yielding a shadow with central flux depression similar to a black hole.
  - **$M_0 < 2/3$ (e.g., $M_0 \in [0.15, 0.4, 0.6, 0.65]$):** No photon sphere is formed. Photons traverse the interior without trapped orbits, creating a bright central peak or "full-moon" shadow profile.

### Accretion & Emission Models

Emission originates from infalling plasma under Bondi-Michel spherical accretion. The monochromatic emissivity $j_\nu$ obeys power-law fall-offs:
- **$em.1$ (`jx`):** $j_\nu \propto r^{-4}$
- **$em.2$ (`j3`):** $j_\nu \propto r^{-3}$
- **$em.3$ (`j2`):** $j_\nu \propto r^{-2}$

An innermost accretion boundary $R_{\text{in}}$ (or $r_{\text{cut}}$) is imposed such that $j_\nu = 0$ for $r < R_{\text{in}}$, testing $R_{\text{in}} \in \{2.0, 3.0, 3.6, 3.8, 5.0, 6.0\}\ GM/c^2$.

### Interferometric Visibilities

The complex visibility $V(u, v)$ observed by an interferometer is the 2D spatial Fourier transform of the source sky brightness $I(x, y)$:
$$V(u, v) = \iint I(x, y) \exp\left[-2\pi i (ux + vy)\right] dx\, dy$$

Under circular symmetry, this reduces to the 1D Hankel transform of zero-th order:
$$\mathcal{V}(q) = 2\pi \int_0^\infty I(b) J_0(2\pi q b) b\, db$$
where $q = \sqrt{u^2 + v^2}$ represents the baseline spatial frequency (measured in $\text{G}\lambda$) and $J_0$ is the zero-th Bessel function of the first kind.

---

## ⚡ Key Features

- 🔭 **General Relativistic Ray-Tracing:** High-precision integration of null geodesics across Schwarzschild BH and JMN-1 NS metrics.
- 💻 **Parallel Multiprocessing Engine:** Fast rendering of pixel-wise $N \times N$ shadow arrays on multi-core CPUs via Python's `multiprocessing`.
- 📡 **Interferometric VLBI Synthesizer:** Computes 1D/2D visibility amplitudes, relative phases, and $(u, v)$ Fourier coverage up to $10\ \text{G}\lambda$.
- 📊 **Real Observational Data Overlay:** Calibrated comparison with EHT 2017 observations of Sgr A\* (`ER6_SGRA_2017_096_hi_casa_netcal-LMTcal_StokesI.csv` and uvfits/csv datasets).
- ⚙️ **Centralized Parameter Management:** Fully unified parameter system in `parameters.txt` and `parameters.py` controlling astrophysics, geometry, resolution, and visualization settings.
- 🖼️ **Rigorous Quantitative Image Metrics:** Statistical and perceptual comparison (SSIM, MSE, PSNR, hierarchical clustering, difference heatmaps).
- 📜 **100% Reproducible Research:** 14 Jupyter Notebooks generating publication-ready figures and supplementary analyses.

---

##  Repository Structure

```text
├── README.md                           # Project documentation (this file)
├── LICENSE.txt                         # Creative Commons Attribution 4.0 License
├── requirements.txt                    # Python package dependencies
│
├── parameters.txt                      # Central configuration file for physical/grid parameters
├── parameters.py                       # Parameter parser and astrophysical unit conversion module

├── shadow_image_generator.py           # Multi-threaded 2D shadow ray-tracing script
├── analysis_engine.py                  # Core analysis engine for intensity profiles & comparisons
├── intensity_routines.py                # Intensity domain plotting utilities
├── visibility_routines.py               # Visibility domain & Hankel transform plotting routines
├── jmn_full_moon_routines.py            # Specific routines for M0 < 2/3 (full-moon shadow regime)
│
├── physics_module/                     # General relativity & radiative transfer classes
│   ├── __init__.py
│   ├── shadow.py                       # Schwarzschild black hole ray-tracing (em.2 & em.3)
│   ├── shadow_jx.py                    # Schwarzschild black hole with em.1 (r^-4 emissivity)
│   ├── shadow_jmn1.py                  # JMN-1 naked singularity ray-tracing (em.2 & em.3)
│   ├── shadow_jmn1_jx.py               # JMN-1 naked singularity with em.1 (r^-4 emissivity)
│   └── shadow_plotter.py               # Ray-tracing visualization helper class
│
├── Figure_1.ipynb                      # Multi-resolution shadow rendering comparison
├── Figure_2.ipynb                      # Schwarzschild BH shadow & accretion geometry
├── Figure_3.ipynb                      # JMN-1 vs Schwarzschild 2D intensity difference (Part I)
├── Figure_4.ipynb                      # JMN-1 vs Schwarzschild 2D intensity difference (Part II)
├── Figure_5.ipynb                      # 1D radial intensity difference cross-sections
├── Figure_6_(mostly_appendix_plot).ipynb # Extended radial intensity cross-sections (Appendix)
├── Figure_7.ipynb                      # 2D Visibility overlay with EHT 2017 UV baseline tracks
├── Figure_8.ipynb                      # Visibility amplitude profiles overlaid with EHT 2017 data
├── Figure_9.ipynb                      # Architectural & observational layout schematic
├── Figure_10.ipynb                     # Relative visibility amplitude difference curves
├── Figure_11.ipynb                     # Relative interferometric phase differences
├── Figure_12.ipynb                     # JMN-1 full-moon shadow regime (M0 < 2/3) simulations
├── Figure_13.ipynb                     # Full-moon regime visibility amplitude signatures
├── Figure_14.ipynb                     # Quantitative image processing (SSIM, MSE, clustermaps)
│
├── img_pross_analysis.ipynb            # Computer vision metrics & hierarchical clustering
│
├── ER6_SGRA_2017_096_hi_casa_netcal-LMTcal_StokesI.csv  # Calibrated Sgr A* Stokes I visibility table
├── EHTC_FirstSgrAResults_May2022/      # Public EHTC Sgr A* data releases (CSV, TXT, UVFITS)
│
├── emission+geometry/                  # Generated numpy arrays (.npy) & intermediate figures
│   ├── schbh/                          # Schwarzschild data (j2, j3, jx)
│   ├── jmn1/                           # JMN-1 data (j2, j3, jx)
│   └── diff_jmn1_schbh/                # Difference maps and line profiles
│
├── generated_paper_figures/            # Final publication-ready vector figures (PDF/PNG)
└── img_processing_results/             # Output plots, heatmaps, and clustermaps from image metrics
```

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
- `m0 = 0.7`: Fiducial matching parameter for JMN-1 singularity ($M_0 > 2/3$).
- `M0 = [0.15, 0.4, 0.6, 0.65]`: Parameters for the $M_0 < 2/3$ full-moon shadow regime.
- `R = [2, 3, 3.6, 3.8, 5, 6]`: Innermost cutoff radii in gravitational units ($GM/c^2$).
- `em_models = [2, 3, 'x']`: Emission models ($em.3$, $em.2$, $em.1$).
- `gamma = 4.14e6`: Sgr A\* black hole mass in solar units ($M_\odot$).
- `obs_dist_sgrA = 8127`: Sgr A\* distance in parsecs.
- `nSlots = 18`: Number of worker processes for parallel ray tracing.

### 2. Ray-Tracing Shadow Arrays

To compute ray-traced intensity arrays on a 2D spatial grid:

```sh
python shadow_image_generator.py
```

This script:
- Computes impact parameters across the grid of size `nxy` $\times$ `nxy`.
- Performs numerical radiative transfer integration for the configured spacetime and emission law.
- Saves NumPy arrays (`.npy`) into `emission+geometry/schbh/` or `emission+geometry/jmn1/`.

### 3. Running Notebook Figures

Start the Jupyter server:
```sh
jupyter lab
# or: jupyter notebook
```
Navigate to any notebook (`Figure_1.ipynb` through `Figure_14.ipynb`) and execute all cells. Plots will be exported directly to `generated_paper_figures/` as publication-ready PDFs.

### 4. Observational EHT Comparison

Open `eht_data_analysis.ipynb` to:
- Load the calibrated EHT 2017 Sgr A\* data from `ER6_SGRA_2017_096_hi_casa_netcal-LMTcal_StokesI.csv`.
- Filter baselines, compute spatial frequencies $q = \sqrt{u^2 + v^2}$, and plot visibility amplitudes.
- Directly overlay the theoretical Schwarzschild BH and JMN-1 NS visibility curves.

### 5. Image Processing Analysis

Run `img_pross_analysis.ipynb` or `Figure_14.ipynb` to compute:
- Structural Similarity Index (SSIM) maps.
- Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and Peak Signal-to-Noise Ratio (PSNR).
- Perceptual distances using PyTorch and `piq`.
- Clustermaps and correlation heatmaps across emission laws and accretion cutoffs.

---

## 📊 Notebook & Figure Directory Tour

The table below maps each notebook to its scientific content and output figure:

| Notebook | Focus & Description | Output Artifact |
| :--- | :--- | :--- |
| **`Figure_1.ipynb`** | Multi-resolution ray-tracing comparison and grid convergence | Schematic layout |
| **`Figure_2.ipynb`** | Schwarzschild BH shadow morphology across accretion cutoffs $R_{\text{in}}$ and emission laws | `generated_paper_figures/emission_geometry_schbh.pdf` |
| **`Figure_3.ipynb`** | 2D intensity difference maps between JMN-1 NS ($M_0 = 0.7$) and Schwarzschild BH (Part I) | `generated_paper_figures/diff_partI.pdf` |
| **`Figure_4.ipynb`** | 2D intensity difference maps between JMN-1 NS and Schwarzschild BH (Part II) | `generated_paper_figures/diff_PartII.pdf` |
| **`Figure_5.ipynb`** | 1D radial intensity difference cross-sections $\Delta I(b) = I_{\text{JMN1}}(b) - I_{\text{Sch}}(b)$ | `generated_paper_figures/lineplots_diff_label1.pdf` |
| **`Figure_6_*.ipynb`** | Extended 1D radial intensity difference profiles (Appendix plots) | `generated_paper_figures/lineplots_diff_label2.pdf` |
| **`Figure_7.ipynb`** | 2D visibility amplitude map in $(u, v)$ Fourier space overlaid with EHT 2017 baseline tracks | `generated_paper_figures/visibility_EHT2017_overlay.pdf` |
| **`Figure_8.ipynb`** | Theoretical visibility amplitude profiles vs. baseline length overlaid with EHT 2017 Sgr A\* observations | `final_figures/jmn-sch_vis_EHT2017.pdf` |
| **`Figure_9.ipynb`** | Observational geometry and architectural ray-tracing schematic | Vector diagram |
| **`Figure_10.ipynb`** | Relative visibility amplitude differences $\Delta |V|(q) / |V_{\text{Sch}}|(q)$ over $0 \le q \le 10\ \text{G}\lambda$ | `generated_paper_figures/relative_va_lineplots_full.pdf` |
| **`Figure_11.ipynb`** | Relative interferometric phase differences between JMN-1 NS and Schwarzschild BH | `generated_paper_figures/relative_phase_lineplots_full.pdf` |
| **`Figure_12.ipynb`** | Ray-traced shadow simulations for the $M_0 < 2/3$ JMN-1 "full-moon" shadow regime ($M_0 = 0.15, 0.4, 0.6, 0.65$) | `generated_paper_figures/jmn1_full_moon.pdf` |
| **`Figure_13.ipynb`** | Visibility amplitude profiles for the $M_0 < 2/3$ full-moon shadow regime | `generated_paper_figures/jmn1_full_va.pdf` |
| **`Figure_14.ipynb`** | Quantitative image metrics (SSIM, MSE, PSNR, hierarchical clustermaps) | `img_processing_results/heatmaps_comparison.pdf` |
| **`eht_data_analysis.ipynb`** | Complete EHTC 2017 Sgr A\* data processing pipeline and model fitting | Visibility comparisons |
| **`img_pross_analysis.ipynb`** | Standalone statistical and information-theoretic metric pipeline | Clustermaps & heatmaps |

---

## 🔬 Extending to Custom Spacetimes

To implement and simulate a new static, spherically symmetric spacetime metric:

1. **Define the metric and ray-tracing class:**  
   Create `physics_module/shadow_[metric_name].py` by inheriting from or adapting `physics_module/shadow_jmn1.py`. Implement:
   - Metric coefficients $g_{tt}(r)$ and $g_{rr}(r)$.
   - Effective potential $V_{\text{eff}}(r)$ and turning point conditions $dr/d\lambda = 0$.
   - Radiative transfer integration along null geodesics.

2. **Add configuration entries:**  
   Define parameters in `parameters.txt` (e.g., metric parameters, integration tolerances).

3. **Set up array generation:**  
   Instantiate your class in `shadow_image_generator.py` and specify output directories in `emission+geometry/[metric_name]/`.

4. **Analyze visibilities and image metrics:**  
   Use `visibility_routines.py` for Hankel transforms and `Figure_14.ipynb` for quantitative comparisons against the Schwarzschild baseline.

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

If you use this codebase, simulation routines, or data in your research, please cite the associated research paper:

```bibtex
@article{Patel2025_SingularityShadows,
  author        = {Patel, Vishwas and others},
  title         = {Interferometric Terahertz Signatures and Associated Singularity Shadow Simulations},
  journal       = {To be updated},
  year          = {2025},
  eprint        = {arXiv:XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.HE},
  doi           = {10.5281/zenodo.XXXXXXX}
}
```

> **Zenodo Archive:**  
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15511563.svg)](https://doi.org/10.5281/zenodo.15511563) *(Update with final release DOI)*

---

## 📜 License

This project is licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.  
See the [LICENSE.txt](LICENSE.txt) file for full details.
