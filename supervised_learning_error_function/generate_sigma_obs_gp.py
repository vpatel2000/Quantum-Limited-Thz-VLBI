# generate_sigma_obs_gp.py
# ========================
#
# Standalone script: GP-on-bin-minima σ(L) estimator.
#
# Reads:  preprocessed_vis_097_vishwas.csv  (same folder)
# Writes: sigma_obs_gp.npz, check_plot_gp.png
#
# Depends on: numpy, pandas, matplotlib, scikit-learn.
# Run from this folder to reproduce.
#
# Method: all 720 scan-averaged measurements (intra-site baselines included) are
# binned in baseline length (BIN_GLAM wide); the smallest sigma in each occupied
# bin is the best error the 2017 array reached there; a Gaussian process fitted to
# these bin minima in log10(sigma) gives one continuous curve over 0-10 Gλ with a
# 95% band. All GP settings are fitted by marginal likelihood; the band is then
# checked by leave-one-out on interior bins (step 3b), and the noise level is raised
# until at least 95% of held-out bin minima fall inside the band.
#
# Note on units of σ: sigma refers to one SCAN-AVERAGED visibility error
# (output of obs.avg_coherent(inttime=10, scan_avg=True) + obs.add_amp(debias=True)
# from the visibility_preprocessor used verbatim from Figure_8.ipynb).

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, WhiteKernel,
)

CSV       = "supervised_learning_error_function/preprocessed_vis_097_vishwas.csv"
OUT_NPZ   = "supervised_learning_error_function/sigma_obs_gp.npz"
OUT_PNG   = "supervised_learning_error_function/check_plot_gp.png"

V0_JY     = 2.2       ## median zero-baseline amplitude, DOY-097 Sgr A*
BIN_GLAM  = 0.2       ## bin width in Gλ. With 0.1 Gλ many bins inside the ALMA
                      ## coverage hold no ALMA scan, so their minimum jumps 10-70x
                      ## (false bumps, e.g. at 4.4 and 5.8 Gλ). 0.2 Gλ avoids that.
COVERAGE  = 0.95      ## leave-one-out rule (step 3b): the 95% band must contain at least this
                      ## fraction of held-out interior bin minima.
NOISE_STEP = 1.5      ## if the rule fails, the white-noise level is raised by this factor
                      ## and the test repeated.
NOISE_MAX = 1.0       ## upper limit of the white-noise level (same as its fit bound)


## |------------------------------------------------------------------|
## 1) Load scan-averaged measurements, convert sigma to Jy
## |------------------------------------------------------------------|

df = pd.read_csv(CSV)
L_meas     = df["L_Glam"].values
sigma_meas = df["Isigma"].values * V0_JY
print(f"[1] Loaded {len(df)} scan-averaged measurements from {CSV}")


## |------------------------------------------------------------------|
## 2) Bin, take per-bin minimum
## |------------------------------------------------------------------|

bin_edges   = np.arange(0.0, 10.0 + BIN_GLAM, BIN_GLAM)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_min_sigma = np.full_like(bin_centers, np.nan)
for i in range(len(bin_centers)):
    m = (L_meas >= bin_edges[i]) & (L_meas < bin_edges[i + 1])
    if m.any():
        bin_min_sigma[i] = sigma_meas[m].min()

has_data = ~np.isnan(bin_min_sigma)
Lb_fit   = bin_centers[has_data]
sig_fit  = bin_min_sigma[has_data]
print(f"\n[2] Binning: {has_data.sum()} of {len(bin_centers)} bins hold data; "
      f"their minimum sigma is fitted "
      f"(bin width = {BIN_GLAM} Gλ)")


## |------------------------------------------------------------------|
## 3) GP fit in log10(sigma) space
## |------------------------------------------------------------------|

X_train = Lb_fit.reshape(-1, 1)
y_train = np.log10(sig_fit)

def make_gp(noise, fixed=False):
    """GP in log10(sigma): amplitude x Matern 3/2 + white noise. fixed=True holds the
    white-noise level at `noise`; otherwise it is fitted (start value `noise`)."""
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=1.0, length_scale_bounds=(0.1, 20.0), nu=1.5)
              + WhiteKernel(noise_level=noise,
                            noise_level_bounds="fixed" if fixed else (1e-6, 1.0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=5, random_state=42)


## 3a) all settings (amplitude, length scale, white noise) by maximum marginal likelihood
print("\n[3a] Fitting the GP (amplitude, length scale and white noise by marginal likelihood) ...")
gp = make_gp(0.01).fit(X_train, y_train)
noise_fit = gp.kernel_.k2.noise_level
noise = noise_fit
print(f"     fitted kernel: {gp.kernel_}")


## 3b) leave-one-out test of the band.
## Each interior bin minimum (both neighbouring bins measured) is removed in turn, the
## GP is refitted without it (white noise held at the tested level), and we ask whether
## the removed point lies inside the new 95% band. Bins next to a no-data gap are left
## out of this test: removing one of them turns the prediction into an extrapolation
## across the gap, which tests the gap and not the noise level.
## If fewer than COVERAGE of the points fall inside, the noise level is raised by
## NOISE_STEP and the test repeated; the smallest noise level that passes is used.
def loo_test(noise):
    """fraction of held-out interior bin minima inside the 95% band, and rms z (ideal 1)"""
    z = []
    for k in interior:
        keep = np.arange(len(y_train)) != k
        g = make_gp(noise, fixed=True).fit(X_train[keep], y_train[keep])
        mu, sd = g.predict(X_train[k:k + 1], return_std=True)
        z.append((y_train[k] - mu[0]) / sd[0])
    z = np.abs(np.array(z))
    return np.mean(z <= 1.96), np.sqrt(np.mean(z ** 2))

idx_fit  = np.flatnonzero(has_data)
interior = [k for k, i in enumerate(idx_fit)
            if 0 < i < len(has_data) - 1 and has_data[i - 1] and has_data[i + 1]]
edge     = [k for k in range(len(y_train)) if k not in interior]

print("\n[3b] Leave-one-out test of the 95% band")
print(f"     testing {len(interior)} interior bins; leaving out {len(edge)} bins next to a "
      f"no-data gap ({', '.join(f'{Lb_fit[k]:.1f}' for k in edge)} Gλ)")
print(f"     rule: at least {COVERAGE:.0%} of held-out bin minima must fall inside the band")
step = 0
while True:
    step += 1
    print(f"     test {step}: white-noise level {noise:.4g} ... ", end="", flush=True)
    cover, rms_z = loo_test(noise)
    n_in = int(round(cover * len(interior)))
    print(f"{n_in}/{len(interior)} inside ({cover * 100:.1f}%), rms z = {rms_z:.2f} (ideal 1)")
    if cover >= COVERAGE:
        print(f"     -> PASSED with white-noise level {noise:.4g}")
        break
    if noise * NOISE_STEP > NOISE_MAX:
        print(f"     -> FAILED: the noise would exceed its limit {NOISE_MAX}; keeping "
              f"{noise:.4g}. The band may be too narrow.")
        break
    print(f"     -> failed: raising the white-noise level x{NOISE_STEP} and testing again")
    noise *= NOISE_STEP


## 3c) final fit
if noise != noise_fit:
    print(f"\n[3c] Refitting the GP with the white-noise level held at {noise:.4g} "
          f"(marginal-likelihood value was {noise_fit:.4g}) ...")
    gp = make_gp(noise, fixed=True).fit(X_train, y_train)
else:
    print(f"\n[3c] No change needed: using the GP's own white-noise level {noise:.4g}")
print(f"     final kernel: {gp.kernel_}")
print(f"     log-marginal likelihood: {gp.log_marginal_likelihood_value_:.3f}")


## |------------------------------------------------------------------|
## 4) Evaluate on the 1001-point delivery grid, build measured flag
## |------------------------------------------------------------------|

L_lambda = np.linspace(0.0, 10e9, 1001)
L_Glam   = L_lambda / 1e9

print(f"\n[4] Evaluating the GP on the {L_lambda.size}-point grid (0-10 Gλ) ...")
mu_log, sd_log = gp.predict(L_Glam.reshape(-1, 1), return_std=True)
sigma    = 10 ** mu_log
sigma_lo = 10 ** (mu_log - 1.96 * sd_log)
sigma_hi = 10 ** (mu_log + 1.96 * sd_log)

## measured: True where the grid point's L-bin contains at least one real measurement.
measured = np.zeros_like(L_lambda, dtype=bool)
for i in range(len(bin_centers)):
    if has_data[i]:
        in_bin = (L_Glam >= bin_edges[i]) & (L_Glam < bin_edges[i + 1])
        measured[in_bin] = True

for name, arr in [("sigma", sigma), ("sigma_lo", sigma_lo), ("sigma_hi", sigma_hi)]:
    assert np.all(np.isfinite(arr) & (arr > 0)), f"{name} invalid"


## |------------------------------------------------------------------|
## 5) Save
## |------------------------------------------------------------------|

note = (f"GP smoothing of per-L-bin minimum of scan-averaged visibility errors "
        f"from 2017 Apr 7 (DOY-097) EHT Sgr A*; "
        f"preprocessing: visibility_preprocessor from Figure_8.ipynb "
        f"(add_scans, scattering-kernel deconvolution, coherent scan averaging "
        f"inttime=10s + scan_avg=True, amplitude debiasing); "
        f"bin width = {BIN_GLAM} Gλ; all 720 points incl. intra-site; GP kernel fitted = {gp.kernel_} "
        f"(white noise {noise:.4g}: marginal-likelihood value {noise_fit:.4g}, raised if needed so that "
        f"leave-one-out puts >= {COVERAGE:.0%} of held-out bins inside the band; result {cover*100:.0f}% of "
        f"{len(interior)} interior bin minima inside the 95% band); "
        f"sigma = GP median (10^mu), sigma_lo/hi = 95% band; "
        f"L in wavelengths; sigma in Jy via V(0) = {V0_JY} Jy; "
        f"measured flag True where the containing L-bin has real EHT data; "
        f"sigma refers to one SCAN-AVERAGED visibility.")

np.savez(OUT_NPZ,
         L=L_lambda, sigma=sigma, sigma_lo=sigma_lo, sigma_hi=sigma_hi,
         measured=measured, note=note)
print(f"\n[5] Saved: {OUT_NPZ}")


## |------------------------------------------------------------------|
## 6) Check plot
## |------------------------------------------------------------------|

fig, ax = plt.subplots(figsize=(14, 7))

ax.scatter(L_meas, sigma_meas, s=10, color="0.6", alpha=0.35,
           label="all 720 scan-avg measurements", edgecolor="none", zorder=1)
ax.scatter(Lb_fit, sig_fit, s=50, color="tab:red",
           edgecolor="black", linewidth=0.5,
           label=f"per-bin minimum (bin={BIN_GLAM} Gλ, n={len(Lb_fit)})",
           zorder=4)
ax.fill_between(L_Glam, sigma_lo, sigma_hi, alpha=0.25, color="tab:blue",
                label="GP 95% band", zorder=2)
ax.plot(L_Glam, sigma, color="tab:blue", lw=2.2, label="GP fit", zorder=3)

in_gap, gap_start = False, None
for i, (lam, nd) in enumerate(zip(L_Glam, ~measured)):
    if nd and not in_gap:
        gap_start, in_gap = lam, True
    elif not nd and in_gap:
        ax.axvspan(gap_start, L_Glam[i-1], color="red", alpha=0.07, zorder=0)
        in_gap = False
if in_gap:
    ax.axvspan(gap_start, L_Glam[-1], color="red", alpha=0.07, zorder=0)
ax.plot([], [], color="red", alpha=0.3, lw=10, label="no-data L range")

ax.set_yscale("log"); ax.set_xlim(0, 10); ax.set_ylim(1e-4, 3e-1)
ax.set_xticks(np.arange(0, 11, 1))
ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
ax.set_xlabel("Baseline L (Gλ)", fontsize=14)
ax.set_ylabel("σ (Jy, per scan-averaged visibility)", fontsize=14)
ax.set_title("GP-on-bin-minima σ(L) — check plot", fontsize=14)
ax.legend(fontsize=11, loc="lower right")

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
print(f"[6] Saved: {OUT_PNG}")