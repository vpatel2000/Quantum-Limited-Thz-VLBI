# run_cases.py
# ============
#
# Complete analysis for one (EM, R_in) case, or for all 18, from ray tracing
# to the sensitivity numbers for the paper:
#
#   1. ray-trace the untapered Schwarzschild (cut-off R_in) and JMN-1 profiles
#   2. (b0, b1) taper curve for the target size, and its starred pair  (b0_b1.py);
#      a matching stored solutions file in the case folder is reused
#      (today's errors: GP median and 95% band from SIGMA_FILE, used for the "today"
#      curve and band in figure panel (b) and the [today] lines of each report)
#   3. visibilities of both models for every taper pair, bands over tapers
#   4. numerical checks: convergence, taper invariance of V_JMN1 - V_Sch
#   5. instrument requirement (no source floor): eps_req(L) = D_lo(L) / Psi_th,
#      window width W(eps), and eps_1, eps_50, eps_90 with their baseline ranges
#   6. source-noise context: Psi_max = D_lo,max / eps_floor, the largest signal-to-noise
#      any instrument (even sigma = 0) reaches in ONE epoch, and the epochs needed
#   7. write a per-case report (text) + data (npz), and rebuild the summary table
#
# Definitions (eps = instrument error as a fraction of the total flux, sigma / V0)
# --------------------------------------------------------------------------
#   eps_req(L)  = D_lo(L) / Psi_th       largest eps that still gives Psi >= Psi_th at L
#   window(eps) = {L : eps_req(L) >= eps},   W(eps) = its total width
#   eps_1       = max eps_req(L)         first window opens (best baseline L_best)
#   W_best      = W(EPS_MIN)             widest window any instrument reaches (EPS_MIN = 1e-6)
#   eps_f       = largest eps with W(eps) >= f W_best     (f = 0.5, 0.9), computed exactly
#
# Outputs (in OUT_DIR)
# --------------------
#   em<EM>_rin<R>/b0_b1_solutions.txt   taper pairs for this case (b0_b1.py format)
#   em<EM>_rin<R>/report.txt            all numbers for this case, readable
#   em<EM>_rin<R>/data.npz              arrays for later figures (D_lo, eps_req, W(eps), sigma_obs
#                                       and its 95% band sigma_obs_lo / _hi, ...)
#   em<EM>_rin<R>/*.pdf/.png            figures (if MAKE_FIGURES): b0_b1_curve, visibility
#                                       ((a) amplitudes, (b) |D| + thresholds), eps_tradeoff
#   summary_table.txt / .tex            one row per finished case (18 when all are done);
#                                       the .txt ends with the COMMON BASELINE RANGES: the
#                                       baselines inside the eps_50 / eps_90 window of EVERY case
#   ../sensitivity_all_cases.pdf/.png   (RUN_ALL only) 2x2 paper figure: (a)-(c) for REP_CASE,
#                                       (d) required eps for every case (box plot)
#   ../windows_all_cases.pdf/.png       (RUN_ALL only) baseline windows of every case (Supplemental),
#                                       with the common ranges highlighted across all rows
#
# Usage
# -----
#   one case :  set EM, R_IN, RUN_ALL = False, run
#   all cases:  RUN_ALL = True; finished cases are skipped if SKIP_DONE = True,
#               so an interrupted run can simply be restarted

import os
import json
import time
import numpy as np

from visibility_routines import intensity_calculator
from b0_b1 import (size_curves, representative_pair, save_size_curves, load_size_curves,
                   plot_size_curves)
import visibility_b0_b1_sensitivity as fig

# ---- settings ---------------------------------------------------------------
EM = 2                                      # emissivity model, code value ('x', 2 or 3)
R_IN = 2.0                                  # Schwarzschild inner emission cut-off (M)
RUN_ALL = True                              # True: all EMS x R_INS cases
EMS = ("x", 3, 2)                           # emissivity models (code values)
R_INS = (2.0, 3.0, 3.6, 3.8, 5.0, 6.0)      # inner cut-offs (M)
EM_LABEL = {"x": "1", 2: "3", 3: "2"}       # names used in the paper / figures

TARGET = 60.0                               # source size theta_eq (μas)
N_B0, DMIN, GAP = 40, 0.1, 0.2              # (b0, b1) curve: points, min taper width, min b0 - b_ph (M)

N_K = 1001                                  # baseline points 0 ... 10 Gλ -> step 10 Mλ
K = np.linspace(0.0, fig.K_MAX, N_K)        # baselines (λ); must start at 0 (gives V(0))
V0 = 2.2                                    # Sgr A* total flux (Jy): median zero-baseline amplitude,
                                            # DOY 097 (only for sigma = eps V0)
PSI_TH = 3.0                                # detection threshold per visibility
EPS_MIN = 1e-6                              # smallest achievable instrument error (sigma / V0)
EPS_FRACTIONS = (0.5, 0.9)                  # eps_50, eps_90
EPS_FLOOR_REF = 4e-3                        # refractive-scattering noise floor eps_floor (fraction of V0), for the
                                            # source-noise context numbers and the floor line in panel (b):
                                            # 'Const' budget, 0.4% of the total flux, Sec. 6.1 of "First Sagittarius A*
                                            # Event Horizon Telescope Results III" (EHT Collaboration 2022)

SIGMA_FILE = "generated_paper_figures/sigma_obs_gp.npz"    # today's errors (GP fit to EHT 2017 data):
                                            # L (λ), sigma = median, sigma_lo / sigma_hi = 95% band (Jy)
USE_DUMMY_SIGMA = False                     # True: illustrative dummy (NOT EHT data, no band)
OUT_DIR = "generated_paper_figures/cases"
MAKE_FIGURES = True                         # per-case figures (b0-b1 curve, 3-row, trade-off)
REUSE_SOLUTIONS = True                      # reuse a stored b0_b1_solutions.txt in the case folder
SKIP_DONE = True                            # RUN_ALL: skip cases with an existing report

# cross-case figures (made only when RUN_ALL = True, from the saved per-case results)
REP_CASE = (2, 2.0)                         # (EM code, R_in) shown in panels (a)-(c) of the paper figure
PAPER_FIGURE = "generated_paper_figures/sensitivity_all_cases.pdf"    # 2x2 main-text figure
WINDOWS_FIGURE = "generated_paper_figures/windows_all_cases.pdf"      # strip chart (Supplemental)
EM_COLORS = {"1": "#1F4E79", "2": "#C55A11", "3": "#5B8C5A"}          # one colour per EM label
COMMON_COLORS = {"eps_50": "#9C8DC1", "eps_90": "#DCD5EA"}            # highlight of the common ranges


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def case_dir(em, r_in):
    """Folder of one case, e.g. generated_paper_figures/cases/em2_rin3.6"""
    return os.path.join(OUT_DIR, f"em{em}_rin{r_in:g}")


def gl(segs):
    """Baseline segments [(lo, hi), ...] in λ -> '1.12-2.80, 3.20-5.78' (Gλ)."""
    return ", ".join(f"{a/1e9:.2f}-{b/1e9:.2f}" for a, b in segs) or "none"


def span(segs):
    """Overall min-max of the segments (Gλ), e.g. '1.12-5.78'; '-' if empty."""
    return f"{segs[0][0]/1e9:.2f}-{segs[-1][1]/1e9:.2f}" if segs else "-"


def window_mask(segs):
    """Baseline segments [(lo, hi), ...] (λ) -> True/False on the grid K (ends included)."""
    m = np.zeros(K.size, bool)
    tol = 0.5 * (K[1] - K[0])                                   # segment ends are grid points
    for lo, hi in segs:
        m |= (K >= lo - tol) & (K <= hi + tol)
    return m


def common_baselines(case_list):
    """
    Baselines that matter in EVERY model case (the intersection of the windows).

    Why it is needed
    ----------------
    Each case has its own windows; a baseline range that lies inside the window of
    all cases is where the spacetimes can be told apart whatever the emissivity
    model and inner cut-off are. These are the ranges to recommend.

    For f = 50 and 90:
      common_f   = baselines inside the eps_f window of every case
      eps_needed = min over cases of eps_f: an instrument this good opens the eps_f
                   window of every case, so it covers the whole common range
    Overall best common baseline (any L, not only inside the windows):
      eps_all(L) = min over cases of eps_req(L): the error that detects the
                   difference at L in every case
      L_star     = baseline where eps_all is largest; eps_star = eps_all(L_star)
                   is the largest error that still works there for every case

    Parameters
    ----------
    case_list : list of (label, res, eps_req)
        label "em.2, 3.6", res = results.json dict, eps_req = array on K

    Returns
    -------
    dict with "eps_50", "eps_90": {mask, count, segs, width, eps_needed, from_case};
    "L_star", "eps_star", "n_cases"
    """
    dk = K[1] - K[0]
    out = {"n_cases": len(case_list)}
    for key in ("eps_50", "eps_90"):
        masks = np.array([window_mask(res["windows"][key]) for _, res, _ in case_list])
        common = masks.all(axis=0)                              # inside the window of every case
        vals = [(res["eps"][key], lab) for lab, res, _ in case_list if np.isfinite(res["eps"][key])]
        eps_needed, from_case = min(vals) if vals else (np.nan, "-")
        out[key] = dict(mask=common, count=masks.sum(axis=0), segs=fig.segments(K, common),
                        width=common.sum() * dk, eps_needed=eps_needed, from_case=from_case)
    eps_all = np.min(np.vstack([e for _, _, e in case_list]), axis=0)
    j = int(np.argmax(eps_all))
    out["L_star"], out["eps_star"] = float(K[j]), float(eps_all[j])
    return out


def common_summary_lines(cm):
    """Text block for summary_table.txt: the common baseline ranges and their numbers."""
    n = cm["n_cases"]
    lines = [
        "#",
        f"# COMMON BASELINE RANGES (all {n} finished case{'s' if n != 1 else ''})",
        "# ===========================================",
        "# A baseline is 'common' if it lies inside the window of EVERY case (intersection",
        "# of the windows). There the two spacetimes can be told apart whatever the",
        "# emissivity model and inner cut-off. eps_needed = smallest eps_f over the cases:",
        "# an instrument this good opens the window of every case, so it covers the whole",
        "# common range.",
        "#",
    ]
    for key, name in (("eps_50", "eps_50"), ("eps_90", "eps_90")):
        c = cm[key]
        lines += [
            f"#   common window at {name}  : {gl(c['segs'])} Gλ   (total {c['width']/1e9:.2f} Gλ)",
            f"#   eps_needed for it        : {c['eps_needed']:.2e}  (sigma {c['eps_needed']*V0*1e3:.3g} mJy at "
            f"V0 = {V0:g} Jy; set by case {c['from_case']})",
        ]
    lines += [
        "#",
        f"#   best baseline for all cases at once: L* = {cm['L_star']/1e9:.2f} Gλ; there eps <= "
        f"{cm['eps_star']:.2e}",
        f"#   (sigma {cm['eps_star']*V0*1e3:.3g} mJy) detects the difference in every case",
        f"#   (eps_star = max over L of the smallest eps_req(L) over the cases).",
        "#",
    ]
    if n < len(EMS) * len(R_INS):
        lines.insert(2, f"# NOTE: only {n} of {len(EMS) * len(R_INS)} cases are finished; "
                        "the ranges can only shrink when more are added.")
    return lines


def load_sigma_obs():
    """
    Today's per-visibility error on K (Jy), and its 95% band.

    Returns (sigma_obs, sigma_band): sigma_obs = the GP median on K; sigma_band =
    (sigma_lo, sigma_hi) on K if the file has them (sigma_obs_gp.npz does), else None
    (e.g. the dummy file). Writes the dummy file first if USE_DUMMY_SIGMA.
    """
    if USE_DUMMY_SIGMA:
        os.makedirs(os.path.dirname(SIGMA_FILE), exist_ok=True)
        L = np.linspace(0.0, 10e9, 1001)                        # same grid as the XGBoost array
        rng = np.random.default_rng(0)
        ripple = np.convolve(rng.normal(0, 1, L.size), np.ones(75) / 75, mode="same")  # ~0.75 Gλ ripple
        sigma = (4e-3 + 3e-3 * (L / 1e9) ** 1.3) * (1 + 0.05 * ripple / ripple.std())
        np.savez(SIGMA_FILE, L=L, sigma=sigma, note="DUMMY sigma_obs - not EHT data")
    s = np.load(SIGMA_FILE)
    sigma_obs = fig.sigma_on_grid(s["L"], s["sigma"], K)
    sigma_band = None
    if "sigma_lo" in s.files and "sigma_hi" in s.files:
        sigma_band = (fig.sigma_on_grid(s["L"], s["sigma_lo"], K),
                      fig.sigma_on_grid(s["L"], s["sigma_hi"], K))
    print(f"today's errors: {SIGMA_FILE} ({'median + 95% band' if sigma_band else 'single curve, no band'})")
    return sigma_obs, sigma_band


# ----------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------
def trace(em, r_in, jmn1_cache):
    """
    Step 1: untapered profiles on the common b grid.
    JMN-1 does not depend on R_in (its cut-off is fixed inside intensity_calculator),
    so it is traced once per EM and reused (jmn1_cache).
    """
    b_sch, I_sch = intensity_calculator(em, r_cut=r_in, singularity="sch")
    if em not in jmn1_cache:
        jmn1_cache[em] = intensity_calculator(em, singularity="jmn1")
    b_jmn1, I_jmn1 = jmn1_cache[em]
    assert np.allclose(b_sch, b_jmn1), "both models must share the same b grid"
    fig.check_profiles(b_sch, I_sch, I_jmn1)                   # uniform, b_ph between points, finite
    return b_sch, I_sch, I_jmn1


def stored_solutions(path, em, r_in):
    """
    Load a stored (b0, b1) file if it belongs to this case, else return None.

    Accepted when the file exists, contains the TARGET size and its starred pair,
    and its meta line matches this case:
      * em must match;
      * r_in must match if the file records it. Files from run_b0_b1_curve.py do
        not record r_in: they are accepted with a warning, because they were made
        for one R_in only - put such a file only into the folder of that R_in.
    """
    if not (REUSE_SOLUTIONS and os.path.exists(path)):
        return None
    curves, reps, meta = load_size_curves(path)
    if TARGET not in curves or TARGET not in reps:
        print(f"stored {path} has no {TARGET:g} μas solution -> recomputing")
        return None
    if "em" in meta and str(meta["em"]) != str(em):
        print(f"stored {path} is for em={meta['em']}, not em={em} -> recomputing")
        return None
    if "r_in" in meta:
        if abs(float(meta["r_in"]) - r_in) > 1e-9:
            print(f"stored {path} is for r_in={meta['r_in']}, not {r_in:g} -> recomputing")
            return None
    else:
        print(f"warning: {path} does not record r_in; assuming it was made for R_in = {r_in:g} M")
    print(f"reusing stored (b0, b1) solutions: {path}")
    return curves, reps


def taper_curve(em, r_in, b_sch, I_sch, out):
    """
    Step 2: (b0, b1) pairs that reproduce theta_eq = TARGET for THIS Schwarzschild
    profile (it changes with EM and R_in), the starred pair, and the saved file.

    If the case folder already holds a matching b0_b1_solutions.txt (and
    REUSE_SOLUTIONS = True), it is read instead of recomputed (see stored_solutions).
    To reuse a file you made earlier with run_b0_b1_curve.py, copy it to
    cases/em<EM>_rin<R>/b0_b1_solutions.txt for the EM and R_in it was made with.
    """
    b_max = 0.98 * b_sch.max()
    path = os.path.join(out, "b0_b1_solutions.txt")
    stored = stored_solutions(path, em, r_in)
    if stored is not None:
        curves, reps = stored
        b0s, b1s = curves[TARGET]
    else:
        curves = size_curves(b_sch, I_sch, targets=(TARGET,), n_b0=N_B0, dmin=DMIN, gap=GAP, b_max=b_max)
        b0s, b1s = curves[TARGET]
        if len(b0s) == 0:
            raise RuntimeError(f"no (b0, b1) pair reproduces {TARGET} μas for em={em}, R_in={r_in}")
        reps = {TARGET: representative_pair(b0s, b1s, b_sch, I_sch)}  # (b0, b1, index)
        save_size_curves(path, curves, reps, b_sch, I_sch,
                         meta=dict(em=em, r_in=r_in, dmin=DMIN, gap=GAP, b_max=round(b_max, 3), n_b0=N_B0))
    if MAKE_FIGURES:
        plot_size_curves(curves, b_max, dmin=DMIN, fiducial=TARGET, reps=reps,
                         path=os.path.join(out, "b0_b1_curve.pdf"))
    return np.asarray(b0s), np.asarray(b1s), int(reps[TARGET][2]), path


def analyse(b_sch, I_sch, I_jmn1, b0s, b1s, rep_i, sigma_obs, sigma_band=None):
    """Steps 3-6: sweep, checks, eps trade-off, source-noise context. Returns a dict."""
    sweep = fig.sweep_pairs(b0s, b1s, b_sch, I_sch, I_jmn1, K)
    conv = fig.convergence_report(sweep)                       # also prints
    bands = fig.taper_bands(sweep, rep_i)
    spread, floor = fig.invariance_spread(sweep, b_sch, I_sch, I_jmn1)

    # instrument requirement, no source floor
    tr = fig.eps_tradeoff(K, bands["D_lo"], PSI_TH, 0.0, EPS_MIN, EPS_FRACTIONS)
    m = K <= fig.K_MAX
    j = int(np.argmax(np.where(m, bands["D_lo"], -1)))
    D_max, L_best = float(bands["D_lo"][j]), float(K[j])

    # today's error at the best baseline (normalized), and the required improvement
    eps_obs = float(sigma_obs[j] / V0) if np.isfinite(sigma_obs[j]) else np.nan
    eps_obs_band = ([float(sb[j] / V0) for sb in sigma_band] if sigma_band is not None
                    else [np.nan, np.nan])                     # 95% band at L_best
    # source-noise context (quadrature model): best Psi any instrument reaches, epochs needed
    psi_max = D_max / EPS_FLOOR_REF if EPS_FLOOR_REF > 0 else np.inf
    n_epochs = (PSI_TH * EPS_FLOOR_REF / D_max) ** 2 if D_max > 0 else np.inf

    eps = {"eps_1": tr["eps_1"]}
    eps.update({f"eps_{int(100*f)}": e for f, e in tr["eps_f"].items()})
    if not tr["windows"]:                                      # no window even at eps_min:
        for f in EPS_FRACTIONS:                                # keep the table columns, mark as none
            eps[f"eps_{int(100*f)}"] = np.nan
        tr["windows"] = {k_: [] for k_ in ["eps_1", "eps_min"] + [f"eps_{int(100*f)}" for f in EPS_FRACTIONS]}
        tr["dk"] = K[1] - K[0]
    res = dict(
        D_lo_max=D_max, L_best=L_best, D_any_max=float(np.max(bands["absD"][1][m])),
        eps=eps, eps_min=EPS_MIN, windows=tr["windows"],
        W={k_: sum(b - a + tr["dk"] for a, b in w) for k_, w in tr["windows"].items()},
        W_best=tr["W_best"], W_inf=tr["W_inf"],
        eps_obs_best=eps_obs, eps_obs_best_band=eps_obs_band, F_1=eps_obs / tr["eps_1"] if tr["eps_1"] > 0 else np.inf,
        psi_max_floor=psi_max, n_epochs=n_epochs,
        conv={k_: [float(x) for x in v] for k_, v in conv.items()},
        spread=spread, spread_floor=floor, n_pairs=len(b0s),
        rep=(float(b0s[rep_i]), float(b1s[rep_i])),
    )
    arrays = dict(k=K, D_lo=bands["D_lo"], absD_lo=bands["absD"][0], absD_hi=bands["absD"][1],
                  absD_rep=bands["absD"][2], A_sch=np.array(bands["A_sch"]), A_jmn1=np.array(bands["A_jmn1"]),
                  eps_req=tr["eps_req"], eps_grid=tr["eps"], W_grid=tr["W"], sigma_obs=sigma_obs)
    if sigma_band is not None:                                 # saved for the cross-case figure
        arrays.update(sigma_obs_lo=sigma_band[0], sigma_obs_hi=sigma_band[1])
    return res, arrays, sweep, bands, tr


def write_report(path, em, r_in, res, sol_path, seconds):
    """Step 7a: everything for this case, readable, with units."""
    e, w, W = res["eps"], res["windows"], res["W"]
    lines = [
        f"# case report  EM {EM_LABEL[em]} (code em={em}),  R_in = {r_in:g} M,  theta_eq = {TARGET:g} μas",
        f"# written {time.strftime('%Y-%m-%d %H:%M')}  ({seconds:.0f} s)",
        f"# Psi_th = {PSI_TH:g}, eps_min = {EPS_MIN:g}, k_max = {fig.K_MAX/1e9:g} Gλ, "
        f"V0 = {V0:g} Jy (sigma = eps V0)",
        f"# taper pairs: {res['n_pairs']} from {sol_path}; starred pair b0 = {res['rep'][0]:.4f} M, "
        f"b1 = {res['rep'][1]:.4f} M",
        "",
        "[numerical checks]",
    ]
    for name, (r, p, rel) in res["conv"].items():
        lines.append(f"  {name:13s} convergence ratio {r:.2f} (p = {p:.1f}), max relative error {rel:.1e}")
    lines += [
        f"  V_JMN1 - V_Sch spread over tapers {res['spread']:.1e}  (numerical floor {res['spread_floor']:.1e})",
        "",
        "[difference]",
        f"  largest guaranteed |D| (D_lo,max)  {res['D_lo_max']:.3e}  at L_best = {res['L_best']/1e9:.2f} Gλ",
        f"  largest |D| for any taper           {res['D_any_max']:.3e}",
        "",
        "[instrument requirement, no source floor]   eps = sigma / V0",
        f"  {'':16s} {'eps':>10s} {'sigma (mJy)':>12s} {'W (Gλ)':>8s}  {'range (Gλ)':>12s}  segments (Gλ)",
    ]
    for key, name in (("eps_1", "eps_1 (first)"), ("eps_50", "eps_50"), ("eps_90", "eps_90"),
                      ("eps_min", "eps_min (best)")):
        val = res["eps_min"] if key == "eps_min" else e[key]
        lines.append(f"  {name:16s} {val:10.3e} {val*V0*1e3:12.4g} {W[key]/1e9:8.2f}  "
                     f"{span(w[key]):>12s}  {gl(w[key])}")
    lines += [
        f"  widest window possible (eps -> 0): {res['W_inf']/1e9:.2f} Gλ",
        "",
        "[today]",
        f"  eps_obs at L_best = {res['eps_obs_best']:.3e}  (sigma {res['eps_obs_best']*V0*1e3:.3g} mJy"
        f"{', DUMMY' if USE_DUMMY_SIGMA else ''})  -> improvement needed for first window: "
        f"{res['F_1']:.3g}x",
        (f"  95% band of sigma_obs at L_best: {res['eps_obs_best_band'][0]*V0*1e3:.3g}-"
         f"{res['eps_obs_best_band'][1]*V0*1e3:.3g} mJy  -> improvement "
         f"{res['eps_obs_best_band'][0]/res['eps']['eps_1']:.3g}-{res['eps_obs_best_band'][1]/res['eps']['eps_1']:.3g}x"
         if np.isfinite(res['eps_obs_best_band'][0]) and res['eps']['eps_1'] > 0
         else "  95% band of sigma_obs: not available"),
        "",
        f"[source noise context, eps_floor = {EPS_FLOOR_REF:g} in quadrature]",
        f"  best Psi any instrument reaches in one epoch: D_lo,max / eps_floor = {res['psi_max_floor']:.3g}",
        f"  independent epochs to reach Psi_th: N >= (Psi_th eps_floor / D_lo,max)^2 = {res['n_epochs']:.3g}",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def summary_guide():
    """
    Plain-language explanation printed at the top of summary_table.txt, so a new
    reader can understand every column without the code. Uses the current settings.
    """
    # column names and their descriptions; printed as two aligned columns
    columns = [
        ("EM",                 ["emissivity model (1, 2, 3)"]),
        ("R_in",               ["inner edge of the Schwarzschild emission (M);",
                                "the JMN-1 image does not use it"]),
        ("D_lo,max",           ["largest guaranteed difference, max over L of D_lo(L)",
                                "(fraction of total flux)"]),
        ("L_best",             ["baseline where D_lo,max occurs (Gλ)"]),
        ("eps_1",              ["error needed for a FIRST detection, on the best",
                                "baseline only: eps_1 = D_lo,max / Psi_th"]),
        ("eps_50",             ["largest eps whose window covers 50% of W_best"]),
        ("L(eps_50)",          ["smallest to largest baseline in that window (Gλ)"]),
        ("eps_90",             ["largest eps whose window covers 90% of W_best",
                                "(smaller than eps_50)"]),
        ("L(eps_90)",          ["smallest to largest baseline in that window (Gλ)"]),
        ("segments at eps_50", ["the separate pieces of the eps_50 window (Gλ). Gaps",
                                "between pieces are baselines where D_lo is too small,",
                                "mostly near the visibility nulls; the min-max range",
                                "L(eps_50) hides them."]),
    ]
    w = max(len(name) for name, _ in columns) + 3                 # width of the name column
    col_lines = []
    for name, desc in columns:
        col_lines.append(f"#   {name:<{w}s}{desc[0]}")
        col_lines += [f"#   {'':<{w}s}{d}" for d in desc[1:]]   # continuation lines, same indent
    col_block = "\n".join(col_lines)

    lines = f"""#
# HOW TO READ THIS TABLE
# ======================
# Question: how small must the measurement error of a Terahertz interferometer be to
# tell a Schwarzschild black hole from a JMN-1 naked singularity in the visibilities
# of Sgr A*, and on which baselines? One row = one model case.
#
# Set-up
#   * Each case fixes the emissivity model (EM) and the inner edge of the Schwarzschild
#     emission (R_in). Both spacetimes are ray-traced for the same accretion flow.
#   * The images are multiplied by a smooth cut-off (taper) from b0 to b1. Every pair
#     (b0, b1) that makes the Schwarzschild image {TARGET:g} μas in size (equivalent
#     Gaussian size theta_eq) is kept; these are the "allowed tapers". Results below
#     hold for ALL of them.
#   * Visibility V(L) at baseline L (in Gλ); amplitude A(L) = |V(L)| / V(0), i.e. a
#     fraction of the total flux.
#
# Detection rule
#   * Difference of the two spacetimes:  D(L) = A_JMN1(L) - A_Sch(L).
#   * Guaranteed difference D_lo(L): the smallest |D(L)| over all allowed tapers;
#     set to 0 where the tapers disagree on the sign of D (then some taper gives D = 0).
#   * eps = sigma / V0: error of ONE visibility (1 sigma) as a fraction of the total
#     flux V0. In Jy: sigma = eps * V0 (Sgr A*: V0 = {V0:g} Jy).
#   * Detected at L (signal-to-noise Psi >= Psi_th = {PSI_TH:g}) if
#         eps <= eps_req(L) = D_lo(L) / Psi_th
#   * Window at eps: all baselines L <= {fig.K_MAX/1e9:g} Gλ that satisfy this. A smaller
#     eps opens a wider window. W(eps) = total width of the window.
#   * The best instrument assumed possible has eps_min = {EPS_MIN:g}; its window is the
#     widest reachable, W_best = W(eps_min).
#   * Only instrument noise is included here. Source noise (interstellar scattering,
#     variability) is discussed in each case's report.txt, section [source noise context].
#
# Columns
{col_block}
#
# Reading a row: an instrument with eps = eps_1 just detects the difference at L_best;
# eps_50 and eps_90 show how much better it must be to cover half or 90% of the
# baselines where detection is possible at all.
#
"""
    return lines


def write_summary():
    """
    Step 7b: rebuild the summary table from every finished case (one row each).
    Columns: EM, R_in, D_lo,max, L_best, eps_1, eps_50 + range, eps_90 + range,
    segments at eps_50 (shows the gaps hidden by the min-max range).
    """
    rows = []
    for em in EMS:
        for r_in in R_INS:
            f = os.path.join(case_dir(em, r_in), "results.json")
            if os.path.exists(f):
                rows.append((em, r_in, json.load(open(f))))
    head = (f"# summary  theta_eq = {TARGET:g} μas, Psi_th = {PSI_TH:g}, eps = sigma/V0, "
            f"eps_f: fraction f of the widest window W(eps_min = {EPS_MIN:g}), k_max = {fig.K_MAX/1e9:g} Gλ\n"
            f"# {len(rows)} of {len(EMS)*len(R_INS)} cases done; written {time.strftime('%Y-%m-%d %H:%M')}\n")
    cols = (f"{'EM':>3s} {'R_in':>5s} {'D_lo,max':>9s} {'L_best':>6s} {'eps_1':>9s} "
            f"{'eps_50':>9s} {'L(eps_50)':>11s} {'eps_90':>9s} {'L(eps_90)':>11s}   segments at eps_50")
    out = [head + summary_guide() + cols, "#" + "-" * (len(cols) + 10)]
    tex = [r"\begin{table}[t]", r"\caption{Instrument error $\epsilon=\sigma/V_0$ needed to distinguish "
           rf"Schwarzschild from JMN-1 at $\Psi_{{\rm th}}={PSI_TH:g}$ ($\theta_{{\rm eq}}={TARGET:g}\,\mu$as). "
           r"$\epsilon_1$: first window (at $L_{\rm best}$); $\epsilon_{50}$, $\epsilon_{90}$: 50\% and 90\% "
           rf"of the widest window reachable at $\epsilon=10^{{{int(np.log10(EPS_MIN))}}}$; ranges in G$\lambda$.}}",
           r"\begin{ruledtabular}", r"\begin{tabular}{ccccccccc}",
           r"EM & $R_{\rm in}/M$ & $D_{\rm lo,max}$ & $L_{\rm best}$ & $\epsilon_1$ & $\epsilon_{50}$ & "
           r"$L(\epsilon_{50})$ & $\epsilon_{90}$ & $L(\epsilon_{90})$ \\ \hline"]
    dash = lambda txt: txt.replace("-", "--")                   # LaTeX en dash in ranges
    tx = lambda v: (f"{v:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}") if v > 0 else "--"
    for em, r_in, r in rows:
        e, w = r["eps"], r["windows"]
        out.append(f"{EM_LABEL[em]:>3s} {r_in:5g} {r['D_lo_max']:9.2e} {r['L_best']/1e9:6.2f} "
                   f"{e['eps_1']:9.2e} {e['eps_50']:9.2e} {span(w['eps_50']):>11s} "
                   f"{e['eps_90']:9.2e} {span(w['eps_90']):>11s}   {gl(w['eps_50'])}")
        tex.append(f"{EM_LABEL[em]} & {r_in:g} & ${tx(r['D_lo_max'])}$ & {r['L_best']/1e9:.2f} & "
                   f"${tx(e['eps_1'])}$ & ${tx(e['eps_50'])}$ & {dash(span(w['eps_50']))} & "
                   f"${tx(e['eps_90'])}$ & {dash(span(w['eps_90']))} \\\\")
    tex += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    # common baseline ranges over all finished cases (needs each case's eps_req array)
    case_list = []
    for em, r_in, r in rows:
        dfile = os.path.join(case_dir(em, r_in), "data.npz")
        if os.path.exists(dfile):
            case_list.append((f"em.{EM_LABEL[em]}, R_in = {r_in:g}", r, np.load(dfile)["eps_req"]))
    if case_list:
        out += common_summary_lines(common_baselines(case_list))
    with open(os.path.join(OUT_DIR, "summary_table.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    with open(os.path.join(OUT_DIR, "summary_table.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print("\n".join(out))


def run_case(em, r_in, jmn1_cache, sigma_obs, sigma_band=None):
    """One case: steps 1-7a. Returns the results dict."""
    t0 = time.time()
    out = case_dir(em, r_in)
    os.makedirs(out, exist_ok=True)
    print(f"\n######## EM {EM_LABEL[em]} (em={em}), R_in = {r_in:g} M ########")

    b_sch, I_sch, I_jmn1 = trace(em, r_in, jmn1_cache)                     # step 1
    b0s, b1s, rep_i, sol_path = taper_curve(em, r_in, b_sch, I_sch, out)  # step 2
    res, arrays, sweep, bands, tr = analyse(b_sch, I_sch, I_jmn1, b0s, b1s, rep_i, sigma_obs, sigma_band)

    # step 7a: data + report (json for the summary table, npz for later figures)
    np.savez(os.path.join(out, "data.npz"), **arrays)
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    write_report(os.path.join(out, "report.txt"), em, r_in, res, sol_path, time.time() - t0)
    print(open(os.path.join(out, "report.txt")).read())

    if MAKE_FIGURES:                                                     # optional per-case figures
        title = rf"em.{EM_LABEL[em]}, $R_{{\rm in}}={r_in:g}M$, $\theta_{{\rm eq}}={TARGET:g}\,\mu$as"
        # (a) amplitudes, (b) |D| against the thresholds: today, eps_50, eps_90, source limit
        fig.make_figure([dict(title=title, k=K, bands=bands, sigma_obs=sigma_obs, V0=V0, psi_th=PSI_TH,
                              eps_50=res["eps"]["eps_50"], eps_90=res["eps"]["eps_90"],
                              eps_floor=EPS_FLOOR_REF, sigma_band=sigma_band)],
                        path=os.path.join(out, "visibility.pdf"), k_plot_max=fig.K_MAX / 1e9)
        fig.plot_tradeoff([dict(title=title, k=K, tr=tr)], path=os.path.join(out, "eps_tradeoff.pdf"),
                          k_plot_max=fig.K_MAX / 1e9)
    return res


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# cross-case figures (RUN_ALL only)
# ----------------------------------------------------------------------------
def load_case(em, r_in):
    """
    Saved results of one case, or None if it has not been run.
    Returns dict: res (results.json), z (data.npz arrays), bands (as taper_bands makes it).
    """
    d = case_dir(em, r_in)
    if not os.path.exists(os.path.join(d, "results.json")):
        return None
    res = json.load(open(os.path.join(d, "results.json")))
    z = dict(np.load(os.path.join(d, "data.npz")))
    bands = dict(D_lo=z["D_lo"], absD=(z["absD_lo"], z["absD_hi"], z["absD_rep"]),
                 A_sch=tuple(z["A_sch"]), A_jmn1=tuple(z["A_jmn1"]))
    return dict(res=res, z=z, bands=bands)


def eps_at_fraction(eps_req, f):
    """
    Largest eps whose window holds at least a fraction f of the reachable baselines
    (eps_req >= EPS_MIN): the same exact rule as eps_tradeoff (sorted values,
    position ceil(f N)). f -> 0 gives eps_1 (the largest value).
    """
    reach = np.sort(eps_req[eps_req >= EPS_MIN])[::-1]          # descending
    n = max(int(np.ceil(f * reach.size - 1e-9)), 1)
    return float(reach[n - 1])


def box_stats(eps_req):
    """
    Box-plot numbers for one case, all from the same exact rule, so the box agrees
    with the table: upper whisker eps_1 (first window), box top eps_25, median line
    eps_50, box bottom eps_75, lower whisker eps_90.
    """
    reach = eps_req[eps_req >= EPS_MIN]
    return dict(whishi=float(reach.max()), q3=eps_at_fraction(eps_req, 0.25),
                med=eps_at_fraction(eps_req, 0.50), q1=eps_at_fraction(eps_req, 0.75),
                whislo=eps_at_fraction(eps_req, 0.90), fliers=[])


def make_paper_figure(cases):
    """
    2x2 figure for the main text.
      (a) |V|/V(0) of both spacetimes for REP_CASE
      (b) |D| against today's threshold, Psi_th eps_50, Psi_th eps_90 and the source
          limit, for REP_CASE (windows shaded)
      (c) window width W(eps) for REP_CASE, with eps_1, eps_50, eps_90, eps_min
      (d) required eps for EVERY finished case: one box per case (see box_stats),
          grouped by R_in, one colour per EM
    cases: {(em, r_in): load_case(...)} for the finished cases
    """
    from matplotlib.patches import Patch
    plt = fig.set_style()
    c = cases[REP_CASE]
    res, z, bands = c["res"], c["z"], c["bands"]
    x = z["k"] / 1e9
    e1, e50, e90 = res["eps"]["eps_1"], res["eps"]["eps_50"], res["eps"]["eps_90"]

    f_, ax = plt.subplots(2, 2, figsize=(7.0, 5.9), gridspec_kw={"hspace": 0.55, "wspace": 0.32})
    # no figure title: the case shown in (a)-(c) and the source size are given in the caption

    # (a) amplitudes; legend inside, lower left (always empty: amplitudes ~1 at short L)
    a = ax[0, 0]
    fig.draw_amplitudes(a, x, bands)
    a.legend(frameon=False, fontsize=6, loc="lower left")
    a.set_xlim(0, fig.K_MAX / 1e9); a.set_xlabel(r"Baseline $L$ (G$\lambda$)")
    fig._panel_label(a, "(a)")

    # (b) |D| and thresholds (legend below the axis, inside draw_difference)
    a = ax[1, 0]
    band = (z["sigma_obs_lo"], z["sigma_obs_hi"]) if "sigma_obs_lo" in z else None   # GP 95% band
    fig.draw_difference(a, x, bands, z["sigma_obs"], V0, PSI_TH, e50, e90, EPS_FLOOR_REF, band)
    a.set_xlim(0, fig.K_MAX / 1e9); a.set_xlabel(r"Baseline $L$ (G$\lambda$)")
    fig._panel_label(a, "(b)")

    # (c) W(eps); legend outside, above right (the marker lines span the full height)
    a = ax[0, 1]
    a.plot(z["eps_grid"], z["W_grid"] / 1e9, color=fig.COL_INK, lw=1.3)
    for e, ls, lab in ((e1, ":", r"$\epsilon_1$"), (e50, "--", r"$\epsilon_{50}$"),
                       (e90, (0, (6, 2, 1, 2)), r"$\epsilon_{90}$"), (EPS_MIN, "-", r"$\epsilon_{\min}$")):
        a.axvline(e, color="#4F6D8F", ls=ls, lw=0.9, label=lab)
    a.axvspan(EPS_MIN / 3, EPS_MIN, color="0.88", lw=0)
    a.set_xscale("log"); a.set_xlim(EPS_MIN / 3, z["eps_grid"][-1]); a.set_ylim(0, None)
    a.set_xlabel(r"instrument error $\epsilon=\sigma/V_0$"); a.set_ylabel(r"window width $\mathcal{W}$ (G$\lambda$)")
    a.legend(frameon=False, fontsize=6, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0),
             borderaxespad=0.2)
    fig._panel_label(a, "(c)")

    # (d) one box per case: x = R_in (categorical), EMs side by side
    a = ax[1, 1]
    labels = [EM_LABEL[em] for em in EMS]
    stats, pos, cols = [], [], []
    for (em, r_in), cc in cases.items():
        i = EMS.index(em)
        stats.append(box_stats(cc["z"]["eps_req"]))
        pos.append(R_INS.index(r_in) + (i - (len(EMS) - 1) / 2) * 0.26)
        cols.append(EM_COLORS[EM_LABEL[em]])
    bp = a.bxp(stats, positions=pos, widths=0.2, showfliers=False, patch_artist=True,
               medianprops=dict(color="k", lw=1.0))
    for n, col in enumerate(cols):
        bp["boxes"][n].set_facecolor(col); bp["boxes"][n].set_alpha(0.6); bp["boxes"][n].set_edgecolor(col)
        for w in bp["whiskers"][2 * n:2 * n + 2] + bp["caps"][2 * n:2 * n + 2]:
            w.set_color(col)
    lows = [st["whislo"] for st in stats] + [EPS_MIN]
    a.axhspan(min(lows) / 10, EPS_MIN, color="0.88", lw=0)               # beyond the instrument limit
    a.set_yscale("log")
    a.set_ylim(min(lows) / 2, 3 * max(st["whishi"] for st in stats))    # no box or whisker cut off
    a.set_xlim(-0.6, len(R_INS) - 0.4)
    a.set_xticks(range(len(R_INS))); a.set_xticklabels([f"{r:g}" for r in R_INS])
    a.tick_params(axis="x", which="minor", bottom=False, top=False)
    a.set_xlabel(r"$R_{\rm in}$ ($M$)"); a.set_ylabel(r"required $\epsilon$")
    a.legend(handles=[Patch(color=EM_COLORS[l], alpha=0.6, label=f"em.{l}") for l in labels],
             frameon=False, fontsize=6, ncol=len(labels), loc="lower right",
             bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    a.text(0.0, -0.30, r"box: $\epsilon_{25}$-$\epsilon_{75}$, line: $\epsilon_{50}$, "
           r"whiskers: $\epsilon_{90}$ (bottom) to $\epsilon_1$ (top)",
           transform=a.transAxes, fontsize=6, va="top")
    fig._panel_label(a, "(d)")

    f_.savefig(PAPER_FIGURE, bbox_inches="tight")
    f_.savefig(PAPER_FIGURE.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(f_)
    print("saved", PAPER_FIGURE)


def make_window_strips(cases):
    """
    Supplemental figure: one row per case, the baseline windows at eps_50 (dark) and
    eps_90 (light) along L, grouped by EM (lines between groups). Shows where the
    detectable baselines lie and the gaps near the visibility nulls.
    Highlighted: the COMMON ranges (inside the window of every case; common_baselines)
    as vertical bands across all rows and as a separate bottom row, and the best
    common baseline L* as a marker at the top.
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    plt = fig.set_style()
    keys = [(em, r) for em in EMS for r in R_INS if (em, r) in cases]
    n = len(keys)
    f_, a = plt.subplots(figsize=(7.0, 0.22 * (n + 1) + 1.0))
    dk = (K[1] - K[0]) / 1e9

    # common ranges (intersection over all cases): vertical bands behind every row,
    # eps_90 (lighter) first, eps_50 (darker) on top
    cm = common_baselines([(f"em.{EM_LABEL[em]}, R_in = {r:g}", cases[(em, r)]["res"],
                            cases[(em, r)]["z"]["eps_req"]) for em, r in keys])
    for key in ("eps_90", "eps_50"):
        for lo, hi in cm[key]["segs"]:
            a.axvspan(lo / 1e9, hi / 1e9 + dk, color=COMMON_COLORS[key], lw=0, zorder=0)
    # bottom row: the common ranges themselves, below a separating line
    for key, alpha in (("eps_90", 0.35), ("eps_50", 0.95)):
        a.broken_barh([(lo / 1e9, (hi - lo) / 1e9 + dk) for lo, hi in cm[key]["segs"]],
                      (-1.38, 0.76), color="0.2", alpha=alpha, lw=0)
    a.axhline(-0.5, color="0.2", lw=1.0)
    # best common baseline L*: marker at the top of the panel
    a.plot([cm["L_star"] / 1e9], [n - 0.4], marker="v", ms=6, color="0.1", clip_on=False, zorder=5)

    for j, (em, r_in) in enumerate(keys):
        y = n - 1 - j                                                  # first case on top
        col = EM_COLORS[EM_LABEL[em]]
        w = cases[(em, r_in)]["res"]["windows"]
        for key, alpha in (("eps_90", 0.3), ("eps_50", 0.9)):
            a.broken_barh([(lo / 1e9, (hi - lo) / 1e9 + dk) for lo, hi in w[key]],
                          (y - 0.38, 0.76), color=col, alpha=alpha, lw=0)
    for j in range(1, n):                                              # lines between EM groups
        if keys[j][0] != keys[j - 1][0]:
            a.axhline(n - j - 0.5, color="0.5", lw=0.6)
    a.set_yticks(range(-1, n))
    # "common to / all n" on two lines: it is the longest tick label, so a single line
    # would push the y-axis label far from the axis
    a.set_yticklabels([f"common to\nall {n}"] + [f"em.{EM_LABEL[em]}, {r:g}" for em, r in keys][::-1],
                      fontsize=6, linespacing=0.9)
    a.get_yticklabels()[0].set_fontweight("bold")
    a.tick_params(axis="y", which="minor", left=False, right=False)
    a.set_ylim(-1.6, n - 0.4); a.set_xlim(0, fig.K_MAX / 1e9)
    a.set_xlabel(r"Baseline $L$ (G$\lambda$)")
    a.set_ylabel(r"Emission model, $R_{\rm in}$ ($M$)", labelpad=2)   # small gap to the tick labels
    fig._guides(a)
    a.legend(handles=[Patch(color="0.3", alpha=0.9, label=r"window at $\epsilon_{50}$"),
                      Patch(color="0.3", alpha=0.3, label=r"window at $\epsilon_{90}$"),
                      Patch(color=COMMON_COLORS["eps_50"], label=r"common to all, $\epsilon_{50}$"),
                      Patch(color=COMMON_COLORS["eps_90"], label=r"common to all, $\epsilon_{90}$"),
                      Line2D([], [], marker="v", ls="none", color="0.1", ms=5,
                             label=rf"best common $L^*={cm['L_star']/1e9:.2f}$ G$\lambda$")],
             frameon=False, fontsize=6, ncol=5, loc="lower right", bbox_to_anchor=(1.0, 1.02),
             borderaxespad=0.2)
    f_.savefig(WINDOWS_FIGURE, bbox_inches="tight")
    f_.savefig(WINDOWS_FIGURE.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(f_)
    print("saved", WINDOWS_FIGURE)


def make_cross_case_figures():
    """Load every finished case and draw both cross-case figures."""
    cases = {}
    for em in EMS:
        for r_in in R_INS:
            c = load_case(em, r_in)
            if c is not None:
                cases[(em, r_in)] = c
    missing = len(EMS) * len(R_INS) - len(cases)
    if missing:
        print(f"note: {missing} case(s) not finished; the cross-case figures show {len(cases)}")
    if not cases:
        return
    if REP_CASE in cases:
        make_paper_figure(cases)
    else:
        print(f"REP_CASE {REP_CASE} not finished: paper figure skipped")
    make_window_strips(cases)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    sigma_obs, sigma_band = load_sigma_obs()
    jmn1_cache = {}
    cases = [(em, r) for em in EMS for r in R_INS] if RUN_ALL else [(EM, R_IN)]
    for em, r_in in cases:
        done = os.path.exists(os.path.join(case_dir(em, r_in), "results.json"))
        if RUN_ALL and SKIP_DONE and done:
            print(f"skip EM {EM_LABEL[em]}, R_in = {r_in:g} (already done)")
            continue
        run_case(em, r_in, jmn1_cache, sigma_obs, sigma_band)
    write_summary()
    if RUN_ALL:                                    # cross-case figures need all (or most) cases
        make_cross_case_figures()