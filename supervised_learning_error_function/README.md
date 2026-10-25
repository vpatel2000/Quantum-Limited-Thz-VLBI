# σ(L) from EHT data — GP on bin minima

Method: Vishwas's 24 Oct spec (GP on per-L-bin minimum of the preprocessed σ, no station pairs, no XGBoost, no SNR cut). 
Revised by Vishwas (25 Oct): 0.2 Gλ bins and a leave-one-out check of the error band (see *Changes from the first version*).

## Summary

The 2017 April 7 EHT uvfits files for Sgr A\* were preprocessed with the scan reconstruction, scattering-kernel deconvolution, coherent scan averaging at 10 s, amplitude debiasing, yielding 720 scan-averaged (L, σ) measurements across 25 station pairs. Those measurements were binned in baseline length (0.2 Gλ bins), the smallest σ in each occupied bin was kept as the best EHT error achieved at that L, and a Gaussian Process was fit through those bin minima in log σ space. The GP is evaluated on the 1001-point delivery grid (0 to 10 Gλ in wavelengths), converted to Jy via V(0) = 2.2 Jy, and saved alongside its 95% posterior band plus a boolean flag marking which L values are backed by real EHT data vs GP-extrapolated.

## Main file

**`sigma_obs_gp.npz`** — this is the file to load.

```python
import numpy as np
d        = np.load("sigma_obs_gp.npz", allow_pickle=True)
L        = d["L"]          # 1001 baselines, 0 to 10e9 lambda, 10 Mlambda steps
sigma    = d["sigma"]      # GP median, Jy
sigma_lo = d["sigma_lo"]   # 95% band lower, Jy
sigma_hi = d["sigma_hi"]   # 95% band upper, Jy
measured = d["measured"]   # bool, True where the L-bin contains real EHT data
note     = str(d["note"])  # method description
```

All three sigma arrays satisfy `np.all(np.isfinite(sigma) & (sigma > 0))`.

**σ refers to one scan-averaged visibility error** — the output of `obs.avg_coherent(inttime=10, scan_avg=True)` followed by `obs.add_amp(debias=True)`.

## Units

- `L` in **wavelengths λ**. 1 Gλ = 1e9 λ.
- `sigma`, `sigma_lo`, `sigma_hi` in **Jy** (absolute). Converted from the preprocessor's normalized output by multiplying by V(0) = 2.2 Jy (median zero-baseline amplitude on DOY-097 Sgr A*).

## Preprocessing

The 720 scan-averaged measurements that go into the GP fit come from running the raw DOY-097 (2017 April 7) EHT uvfits files through your `visibility_preprocessor` from `Figure_8.ipynb` **verbatim** — same function, same parameters, same order. Four physical corrections, applied in sequence:

**1. `obs.add_scans()`** — scan reconstruction.
The uvfits headers encode scan boundaries (the discrete pointing blocks when the EHT stared at Sgr A* without slewing to a calibrator), but these aren't automatically applied to the data on load. This call reconnects every raw visibility sample to the scan it belongs to, which the later averaging step needs.

**2. Scattering kernel deconvolution** — ISM correction.
Light from Sgr A* passes through turbulent ionized gas in the Galactic Center on its way to Earth, which smears the image. For an interferometer, this smearing shows up as a baseline-dependent damping of the visibility amplitudes — the Sgr A* scattering kernel K(u, v) from `ehtim.scattering.sgra_kernel_uv`. Dividing visibilities, `vsigma`, and `sigma` by K(u, v) removes this damping, leaving the intrinsic source structure the theoretical shadow models (JMN-1, Schwarzschild) actually predict.

```python
Kuv = sgra_kernel_uv(obs.rf, obs.data["u"], obs.data["v"])
obs.data["vis"]    /= Kuv
obs.data["vsigma"] /= Kuv
obs.data["sigma"]  /= Kuv
```

**3. Coherent scan averaging** — `obs.avg_coherent(inttime=10, scan_avg=True)`.
Within each scan, raw complex visibilities are averaged in 10-second chunks, then the full scan is averaged into a single point. This beats down thermal noise by √N while preserving phase information, since atmospheric phase is stable on 10-second timescales at 230 GHz. The step converts millions of noisy raw samples into a few hundred clean per-scan complex visibilities. The σ we deliver corresponds to **one of these scan-averaged points**, not a 10-second sub-sample.

**4. Amplitude debiasing** — `obs.add_amp(debias=True)`.
Visibility amplitude |V| = √(Re² + Im²) is always positive, so even pure zero-mean noise produces a positive measured amplitude — this systematically overestimates the true amplitude at low SNR. Debiasing applies the standard correction |V|_true² ≈ |V|_meas² − σ² to recover an unbiased amplitude estimate. Essential at long baselines where the signal is comparable to σ.

**Input:** `uvfits_norm/ER6_SGRA_2017_097_{hi,lo}_casa_netcal-LMTcal-norm_StokesI.uvfits` (both high and low frequency bands, CASA pipeline, light-curve-normalized so V(0) ≈ 1).

**Output:** 720 scan-averaged visibility rows across 25 station pairs, L ∈ [0.0001, 8.66] Gλ. Saved to `preprocessed_vis_097_vishwas.csv` with columns `t1, t2, u_Glam, v_Glam, L_Glam, Iamp, Isigma, pair, snr`. These are what the GP method below operates on.

## Method

1. **Load** the 720 scan-averaged measurements from `preprocessed_vis_097_vishwas.csv` (produced by the pipeline described above). **No SNR cut applied.**
2. **Bin** the L axis into 0.2 Gλ-wide bins (50 bins over 0–10 Gλ).
3. **Per-bin minimum**: in each bin that contains at least one measurement, record the smallest observed σ. This is "the best error any 2017 EHT baseline reached in this L range." 35 of 50 bins have at least one data point. The intra-site points (L < 0.002 Gλ) are kept, so the curve is defined continuously down to L = 0.
4. **Fit a Gaussian Process** to those 35 bin minima in log₁₀σ space. The GP kernel is `ConstantKernel × Matern(ν = 3/2) + WhiteKernel`, with amplitude, length scale and noise level all fit by maximum marginal likelihood. The 95% band is then checked by leave-one-out (step 4b).
4b. **Leave-one-out check of the band.** Each interior bin minimum (one whose two neighbouring bins also have data; 24 of the 35) is removed in turn, the GP is refitted without it, and we check whether the removed point falls inside the new 95% band. The rule: at least 95% must fall inside. If not, the script raises the white-noise level step by step (×1.5) and repeats the test, then refits with the smallest level that passes. The script prints every test as it goes. For this data the GP's own fit already passes (23 of 24 inside), so nothing is raised.
5. **Evaluate** the GP on the 1001-point L grid `np.linspace(0, 10e9, 1001)`. The posterior mean is `sigma`, and ±1.96σ posterior std gives `sigma_lo` / `sigma_hi` (95% band).
6. **Convert** from normalized to Jy by multiplying by V(0) = 2.2 Jy.
7. **Flag** each output grid point with `measured = True` if its 0.2 Gλ bin contains at least one measurement, else `False`.

## Fitted GP kernel

```
1.15**2 * Matern(length_scale=0.565, nu=1.5) + WhiteKernel(noise_level=0.00227)
```

Readable form:
- amplitude σ² ≈ 1.32 (variance in normalized log σ)
- length scale ℓ ≈ 0.57 Gλ (characteristic baseline scale over which σ varies)
- white-noise level ≈ 0.0023 (small: neighbouring bin minima follow a smooth trend closely)

Log-marginal likelihood at the fitted parameters: -29.582.

**Leave-one-out result.** 23 of 24 interior bin minima (95.8%) fall inside the 95% band of a fit made without them; the rms of the standardized misses is 0.87 (ideal 1, so the band is if anything slightly wide). The band is about ×1.3 around the median inside the measured ranges, narrowest at the bin centres (×1.2) and wider between them.

**Why the bins next to gaps are left out of this test.** The test excludes every bin that borders an empty bin (11 of the 35: at 0.1, 0.5, 1.5, 2.5, 6.5, 6.9, 7.1, 7.7, 7.9, 8.3 and 8.7 Gλ), decided by position alone, not by whether the point passes. Removing such a bin leaves the GP to extrapolate across the gap. If all 35 are used, 5 fall outside at the fitted noise level: 4 gap-edge bins (0.1, 0.5, 2.5, 8.3 Gλ) and 1 interior bin (2.7 Gλ). Three of them (0.1, 0.5, 2.5 Gλ) fail at every noise level from 0.01 to 0.38; they are jumps of 4–40× across a gap that no noise level can predict. Raising the noise until they fit would widen the band to about ×4.5 everywhere and pull the curve at L = 0 to 1.0 mJy, three times above the measured 0.36 mJy. The test is therefore done on interior points only, where it measures the scatter between neighbouring bins, which is what the white-noise term describes. The gaps themselves are marked by `measured = False`.

## Coverage

The EHT measured baselines in two disconnected regimes on 2017 April 7:

- **L ≈ 0.0001 to 0.002 Gλ**: intra-site pairs (AA–AP in Chile, JC–SM in Hawaii)
- **L ≈ 0.56 to 8.66 Gλ**: 23 inter-site pairs, with gaps

Ranges flagged `measured = True` (Gλ, whole 0.2 Gλ bins): 0.00–0.19, 0.40–1.59, 2.41–6.60, 6.81–7.19, 7.61–7.99, 8.21–8.79. Everywhere else (notably 0.2–0.4, 1.6–2.4 and > 8.8 Gλ) the GP still returns values, with a wider band, but nothing was measured there.

**Sensitivity to bin width.** Near the edge of the 1.6–2.46 Gλ gap the curve depends on the bin width: at 2.64 Gλ the median is 2.02 mJy with 0.2 Gλ bins but 1.00 mJy with 0.25 Gλ bins (and up to ~7× different at 2.5 Gλ). Elsewhere in the measured ranges the two bin widths agree closely (median ratio 0.98). Values next to a gap should be quoted with this uncertainty.

The `measured` boolean array is the honest "has real EHT data behind this point?" flag.

## Check plot

**`check_plot_gp.png`** — one panel showing:

- Grey dots: all 720 scan-averaged σ measurements
- Red dots: the 35 per-bin minima that were fed to the GP
- Blue line: GP median prediction
- Blue band: GP 95% posterior interval
- Red shaded zones: baseline ranges with no EHT data (where `measured = False`)

The GP median rides through the red dots; the band widens visibly in the no-data zones and stays narrow within the covered range, pinching at each bin minimum.

## Changes from the first version

- **Bin width 0.1 → 0.2 Gλ.** With 0.1 Gλ bins, single-point bins produced false bumps in the curve; 0.2 Gλ bins average over the station mix better.
- **Intra-site points kept**, so the curve is continuous down to L = 0.
- **Leave-one-out check of the band.** Replaces a hand-set lower limit (0.05) on the noise level that was tried briefly; that limit was a judgement call, and the leave-one-out test showed it made the band too wide (100% coverage, ×2.1) and moved the median by up to ~30%. The GP first chooses its own noise level; the script raises it only if the leave-one-out rule fails.
- **Check plot.** The no-data shading had an extra `/1e9` and was drawn in the wrong place; fixed.

## How the file was generated

**`generate_sigma_obs_gp.py`** — standalone script that produces both `sigma_obs_gp.npz` and `check_plot_gp.png` from `preprocessed_vis_097_vishwas.csv`. Depends only on `numpy`, `pandas`, `matplotlib`, `scikit-learn`. Running it in this folder regenerates everything.

The script prints each step as it runs:

```
[1] Loaded 720 scan-averaged measurements from preprocessed_vis_097_vishwas.csv
[2] Binning: 35 of 50 bins hold data; their minimum sigma is fitted (bin width = 0.2 Gλ)
[3a] Fitting the GP (amplitude, length scale and white noise by marginal likelihood) ...
     fitted kernel: 1.15**2 * Matern(length_scale=0.565, nu=1.5) + WhiteKernel(noise_level=0.00227)
[3b] Leave-one-out test of the 95% band
     testing 24 interior bins; leaving out 11 bins next to a no-data gap (0.1, 0.5, 1.5, 2.5, 6.5, 6.9, 7.1, 7.7, 7.9, 8.3, 8.7 Gλ)
     rule: at least 95% of held-out bin minima must fall inside the band
     test 1: white-noise level 0.002266 ... 23/24 inside (95.8%), rms z = 0.87 (ideal 1)
     -> PASSED with white-noise level 0.002266
[3c] No change needed: using the GP's own white-noise level 0.002266
     final kernel: 1.15**2 * Matern(length_scale=0.565, nu=1.5) + WhiteKernel(noise_level=0.00227)
     log-marginal likelihood: -29.582
[4] Evaluating the GP on the 1001-point grid (0-10 Gλ) ...
[5] Saved: sigma_obs_gp.npz
[6] Saved: check_plot_gp.png
```

If a test fails, the script prints `-> failed: raising the white-noise level x1.5 and testing again`, and then in step [3c] the level it refits with.

Core snippet:

```python
# bin-min
for i in range(len(bin_centers)):
    m = (L_meas >= bin_edges[i]) & (L_meas < bin_edges[i + 1])
    if m.any():
        bin_min_sigma[i] = sigma_meas[m].min()

# GP fit in log sigma
kernel = (ConstantKernel(1.0, (1e-3, 1e3))
          * Matern(length_scale=1.0, length_scale_bounds=(0.1, 20.0), nu=1.5)
          + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-6, 1.0)))
# then: leave-one-out on interior bins; raise the noise x1.5 until >= 95% fall inside
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                              n_restarts_optimizer=5, random_state=42)
gp.fit(Lb_fit.reshape(-1, 1), np.log10(sig_fit))

mu_log, sd_log = gp.predict(L_Glam.reshape(-1, 1), return_std=True)
sigma, sigma_lo, sigma_hi = 10**mu_log, 10**(mu_log-1.96*sd_log), 10**(mu_log+1.96*sd_log)
```

## Source data

**`preprocessed_vis_097_vishwas.csv`** — the 720 scan-averaged visibility rows produced by `visibility_preprocessor` on `uvfits_norm/ER6_SGRA_2017_097_{hi,lo}_casa_netcal-LMTcal-norm_StokesI.uvfits`. Columns: `t1, t2, u_Glam, v_Glam, L_Glam, Iamp, Isigma, pair, snr`. Needed by the script to regenerate.

## For the paper

> *The baseline-resolved noise floor σ(L) is derived from the 2017 April 7 EHT observations of Sgr A\* (high and low frequency bands, light-curve-normalized). Visibilities are preprocessed as follows: scan boundaries are restored, the interstellar scattering kernel is deconvolved, visibilities are coherently averaged within each scan with a 10 s integration time, and amplitudes are debiased. The resulting 720 scan-averaged visibility uncertainties are then binned in baseline length (0.2 Gλ bins), and the minimum σ in each occupied bin is retained as the best achieved by the 2017 array at that baseline. These bin minima are smoothed with a Gaussian process in log σ (Matérn 3/2 kernel plus white noise), yielding a continuous σ(L) prediction with a 95% posterior band that widens automatically in baseline ranges where no EHT measurement exists. The band was checked by leave-one-out: 23 of 24 interior bin minima lie within the 95% band of a fit made without them.*