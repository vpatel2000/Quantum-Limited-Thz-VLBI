# b0_b1.py
# =========
#
# Find the outer-taper parameters (b0, b1) that give the Schwarzschild image the
# source size measured by the EHT, and plot the allowed pairs.
#
# Background
# ----------
# The ray-traced Schwarzschild (Sch) and JMN-1 images under Bondi accretion differ
# only inside the critical impact parameter b_ph = sqrt(27) M. Outside b_ph the
# intensity falls off slowly, so the image is cut off in the image plane with a
# raised-cosine taper
#
#     T(b) = 1                                         for b <= b0
#          = 0.5 * [1 + cos(pi (b - b0) / (b1 - b0))]   for b0 < b < b1
#          = 0                                         for b >= b1
#
# with b_ph < b0 < b1. The outer extent of the emission is not known from the
# model, so (b0, b1) is fixed by observation. The data used is the compact size
# of Sgr A* as an equivalent circular Gaussian, measured on the shortest EHT
# inter-site baseline (SMT-LMT, ~0.6-1.5 Gλ). Three target sizes are used:
#   55 μas  [TODO: add the source of this value]
#   60 μas  used in the EHT data processing (Sgr A* Paper III, Sec. 2.2)
#   87 μas  the upper limit from Sgr A* Paper II (Eq. 8 and the size table, 39-87 μas)
# For a model image the Gaussian relation behind Eq. 8 holds as an equality,
# evaluated at u = 1 Gλ.
#
# One measured size cannot fix two parameters. For every b0 there is (at most)
# one b1 giving the target size, so the allowed pairs lie on a curve in the
# (b0, b1) plane, one curve per target size. This file traces those curves by
# root-finding (brentq) along a grid of b0 and plots them.
#
# Because T = 1 for b < b0 and b0 > b_ph, the difference V_NS - V_Sch does not
# depend on which pair on the curve is chosen. Single-model quantities (nulls,
# normalised amplitudes) do, and the curve gives the range over which to vary them.
#
# Contents
# --------
# b_ph               critical impact parameter sqrt(27), in M
# b1_for_size       for a fixed b0, solve theta_eq([b0, b1]) = target for b1
# b0_max_for_size   largest b0 that can still reach the target size
# size_curves       trace the (b0, b1) curve for each target size
# representative_pair   pick one pair per curve (the starred / bold-line pair)
# save_size_curves      write all solutions + representative pairs to a text file
# load_size_curves      read that file back into (curves, reps)
# plot_size_curves      single-column publication figure, representative pair starred
#
# Conventions and requirements
# ----------------------------
# * In the code the taper edges are called b0, b1 and the photon-sphere impact
#   parameter b_ph; in the paper (and on the figure axes) they are xi_0, xi_1, xi_ph.
# * Impact parameters b0, b1, b_raw, dmin, gap, b_max are in units of M.
# * Sizes (target, theta_eq) are in μas.
# * b_raw, I_raw: UNTAPERED Schwarzschild profile from intensity_calculator
#   (ray-traced once, with the inner emission cut-off r_cut = R_in). The taper is
#   applied by theta_eq.
# * The ray-traced grid must extend beyond the largest b1 needed; with a small
#   grid (e.g. 10 M) the larger target sizes have no solution.
#
# Dependencies (from visibility_routines)
# ---------------------------------------
# theta_eq(b_lims, b_raw, I_raw, u=1e9, blur_fwhm_uas=0.0)
#     equivalent-Gaussian FWHM (μas) of the image tapered with b_lims = [b0, b1].
#
# Typical use
# -----------
#     b_raw, I_raw = intensity_calculator(2, r_cut=2.0, singularity='sch')
#     b_max  = 0.98 * b_raw.max()
#     curves = size_curves(b_raw, I_raw, targets=(55.0, 60.0, 87.0), n_b0=40, b_max=b_max)
#     reps   = {t: representative_pair(b0s, b1s, b_raw, I_raw)
#               for t, (b0s, b1s) in curves.items() if len(b0s)}
#     save_size_curves("generated_paper_figures/b0_b1_solutions.txt", curves, reps,
#                      b_raw, I_raw, meta=dict(em=2, r_in=2.0, dmin=0.1, gap=0.2, b_max=b_max))
#     plot_size_curves(curves, b_max, dmin=0.1, fiducial=60.0, reps=reps)
#
#     # later, e.g. in the visibility script:
#     curves, reps, meta = load_size_curves("generated_paper_figures/b0_b1_solutions.txt")


import numpy as np
from scipy.optimize import brentq
from visibility_routines import *

import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
})

b_ph = np.sqrt(27.0)          # critical impact parameter (shadow edge), M


def b1_for_size(b0, target, b_raw, I_raw, dmin=0.1, b_max=None, **kw):
    """
    Outer taper edge b1 that gives the tapered Sch image the target size, for a fixed b0.

    Solves theta_eq([b0, b1]) = target for b1 with brentq on the interval
    [b0 + dmin, b_max]. theta_eq increases with b1 (a wider taper keeps more of
    the extended emission), so there is at most one root.

    Parameters
    ----------
    b0 : float
        Inner taper edge (M). Should satisfy b0 > b_ph.
    target : float
        Target equivalent-Gaussian FWHM (μas).
    b_raw : ndarray
        Impact parameters of the ray-traced profile (M).
    I_raw : ndarray
        Untapered Schwarzschild intensity on b_raw.
    dmin : float, optional
        Minimum taper width b1 - b0 (M). Default 0.1.
    b_max : float, optional
        Largest allowed b1 (M). Default 0.98 * b_raw.max(), so the taper ends
        inside the grid.
    **kw
        Passed on to theta_eq (e.g. u, blur_fwhm_uas).

    Returns
    -------
    float or None
        b1 in M (to within 1e-3 M), or None when no solution exists for this b0:
        * b0 + dmin >= b_max (no room for a taper);
        * f(lo) > 0: even the tightest taper (b1 = b0 + dmin) gives an image
          larger than the target, so this b0 is too large;
        * f(hi) < 0: even the widest taper (b1 = b_max) gives an image smaller
          than the target, so the ray-traced grid is too small.
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    lo, hi = b0 + dmin, b_max
    if lo >= hi:
        return None
    f = lambda b1: theta_eq([b0, b1], b_raw, I_raw, **kw) - target
    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0 or f_hi < 0:          # too big already / grid too small
        return None
    return brentq(f, lo, hi, xtol=1e-3)


def b0_max_for_size(target, b_raw, I_raw, dmin=0.1, gap=0.2, b_max=None, **kw):
    """
    Largest inner edge b0 for which the target size can still be reached.

    For larger b0, even the tightest taper (b1 = b0 + dmin) keeps too much
    emission and the image is larger than the target. b0_max is therefore the
    root of theta_eq([b0, b0 + dmin]) = target, searched on
    [b_ph + gap, b_max - dmin]. It is the end point of the (b0, b1) curve.

    Parameters
    ----------
    target : float
        Target equivalent-Gaussian FWHM (μas).
    b_raw, I_raw : ndarray
        Impact parameters (M) and untapered Schwarzschild intensity.
    dmin : float, optional
        Minimum taper width b1 - b0 (M). Default 0.1.
    gap : float, optional
        Smallest allowed distance of b0 from b_ph (M). Default 0.2.
    b_max : float, optional
        Largest allowed b1 (M). Default 0.98 * b_raw.max().
    **kw
        Passed on to theta_eq.

    Returns
    -------
    float or None
        * b0_max in M, if the root lies inside the search interval;
        * b_max - dmin, if the image is still smaller than the target at the
          grid edge (the curve is limited by the grid, not by the size);
        * None, if even b0 = b_ph + gap with the tightest taper gives an image
          larger than the target (the target size cannot be reached; this is
          the case for 39 μas, which is below the ring-size floor).
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    g = lambda b0: theta_eq([b0, b0 + dmin], b_raw, I_raw, **kw) - target
    lo, hi = b_ph + gap, b_max - dmin
    if g(lo) > 0:
        return None                     # even the tightest taper is too big
    if g(hi) < 0:
        return hi                       # limited by the grid, not by the size
    return brentq(g, lo, hi, xtol=1e-3)


def size_curves(b_raw, I_raw, targets=(60.0,), n_b0=40, dmin=0.1, gap=0.2, b_max=None, **kw):
    """
    Trace the curve of (b0, b1) pairs that reproduce each target size.

    For each target:
      1. find b0_max with b0_max_for_size;
      2. lay a uniform grid of n_b0 values of b0 from b_ph + gap to b0_max, so
         every grid point lies on the curve (no wasted evaluations);
      3. solve for b1 at each b0 with b1_for_size and drop any failures;
      4. close the curve with the exact end point (b0_max, b0_max + dmin),
         unless b0_max was set by the grid edge.

    Parameters
    ----------
    b_raw, I_raw : ndarray
        Impact parameters (M) and untapered Schwarzschild intensity.
    targets : sequence of float, optional
        Target sizes in μas. Default (60.0,).
    n_b0 : int, optional
        Number of b0 grid points per curve. Default 40. Each point costs one
        brentq solve (about 10 calls to theta_eq).
    dmin : float, optional
        Minimum taper width b1 - b0 (M). Default 0.1.
    gap : float, optional
        Smallest allowed b0 - b_ph (M). Default 0.2.
    b_max : float, optional
        Largest allowed b1 (M). Default 0.98 * b_raw.max().
    **kw
        Passed on to theta_eq.

    Returns
    -------
    dict
        {target: (b0_array, b1_array)}, with b0 increasing along the curve.
        Both arrays are empty when the target has no solution; a message is
        printed saying whether the size is too small to reach or the grid is
        too small.
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    out = {}
    for t in targets:
        b0m = b0_max_for_size(t, b_raw, I_raw, dmin, gap, b_max, **kw)

        if b0m is None:
            print(f"{t:g} μas: smaller than the tightest allowed taper gives; no solutions")
            out[t] = (np.array([]), np.array([]))
            continue

        b0_grid = np.linspace(b_ph + gap, b0m - 1e-3, n_b0)
        pts = [(b0, b1_for_size(b0, t, b_raw, I_raw, dmin, b_max, **kw)) for b0 in b0_grid]
        pts = [(b0, b1) for b0, b1 in pts if b1 is not None]
        if pts and b0m < b_max - dmin:      # close the curve at b0_max exactly
            pts.append((b0m, b0m + dmin))

        out[t] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        if not pts:
            print(f"{t:g} μas: no (b0, b1) on this grid "
                  f"(check theta_eq at b1 = b_max; extend the grid if it is below {t:g})")
    return out


def representative_pair(b0s, b1s, b_raw, I_raw, k_max=10e9, n_k=201, method="median"):
    """
    Choose the representative (starred) pair on one size curve.

    method="median" (default)
        The pair whose Schwarzschild amplitude curve log10(|V(k)|/V(0)),
        0 <= k <= k_max, is closest (least squares) to the pointwise median over
        all pairs on the curve. It is defined by the visibilities, not by the b0
        grid, so it does not change with n_b0, and it is the natural centre of
        the shaded uncertainty band.
    method="arc"
        The point halfway along the curve in arc length in the (b0, b1) plane.
        Purely geometric; use only if the visibilities are not wanted here.

    Parameters
    ----------
    b0s, b1s : ndarray
        One curve from size_curves (M).
    b_raw, I_raw : ndarray
        Impact parameters (M) and untapered Schwarzschild intensity.
    k_max : float
        Longest baseline used in the comparison (λ). Default 10 Gλ, the same
        baseline range as the visibility analysis (run_cases.py, K_MAX).
    n_k : int
        Number of baselines in [0, k_max].
    method : {"median", "arc"}

    Returns
    -------
    (float, float, int)
        (b0, b1, index of the pair in b0s/b1s)
    """
    b0s, b1s = np.asarray(b0s, float), np.asarray(b1s, float)
    if len(b0s) == 0:
        raise ValueError("empty curve")
    if method == "arc":
        # --- point halfway along the curve, measured by its length in the (b0, b1) plane
        #     np.diff        : step between neighbouring points (n points -> n-1 steps)
        #     np.hypot       : length of each step, sqrt(db0^2 + db1^2)
        #     np.cumsum      : running total = distance along the curve to each point
        #     concatenate 0  : distance 0 at the first point, so s has one value per point
        #     s[-1]          : total length of the curve
        #     argmin |s - s[-1]/2| : point closest to the halfway mark = the star
        #     (Independent of how the points are spaced, unlike taking the middle index.)
        steps = np.hypot(np.diff(b0s), np.diff(b1s))
        s = np.concatenate([[0.0], np.cumsum(steps)])
        i = int(np.argmin(np.abs(s - 0.5 * s[-1])))

    elif method == "median":
        # --- impact parameters M -> radians (hankel0 needs angles in rad) ---------
        #     b [M] * theta_g [μas/M] = μas;   * UAS = rad
        UAS = np.pi / 180 / 3600 / 1e6
        b_rad = np.asarray(b_raw, float) * uas_conFactor * UAS

        # --- baselines on which the curves are compared: 0 .. k_max
        k = np.linspace(0.0, k_max, n_k)

        # --- one amplitude curve per (b0, b1) pair ----------------------------------
        #     |V(u)|/V(0): amplitude normalised by its own total flux (row 1 of the figure)
        #     log10      : the amplitude spans decades (1 at u=0, ~1e-3 near nulls), so
        #                  every decade counts equally in the comparison
        #     + 1e-6     : keeps log10 finite at a null, where |V| -> 0
        L = []
        for b0, b1 in zip(b0s, b1s):
            V = hankel0(b_rad, I_raw * T(b_raw, b0, b1), k, 0.0)    # signed V(u), no blur
            L.append(np.log10( (np.abs(V) / V[0]) + 1e-6))             # one curve, length n_k

        # L is 2-D: shape (n_pairs, n_k)  -> row = one pair, column = one baseline
        L = np.array(L)

        # --- pick the pair closest to the middle of the band ------------------------
        #     np.median(L, axis=0): median DOWN each column, i.e. across pairs at each
        #                           baseline -> one centre curve of length n_k.
        #                           (Without axis=0 it would be ONE number for the whole
        #                            matrix, i.e. a flat line - wrong.)
        #     (L - median)**2     : squared distance of every curve from the centre curve,
        #                           still shape (n_pairs, n_k)
        #     np.sum(..., axis=1) : add up over baselines -> one distance per pair,
        #                           shape (n_pairs,). (Without axis=1 it would be one
        #                           number and argmin would always return 0.)
        #     np.argmin           : index of the pair with the smallest distance = the star
        centre = np.median(L, axis=0)
        dist = np.sum((L - centre) ** 2, axis=1)
        i = int(np.argmin(dist))
    else:
        raise ValueError("method must be 'median' or 'arc'")
    return float(b0s[i]), float(b1s[i]), i


def save_size_curves(path, curves, reps, b_raw=None, I_raw=None, meta=None, **kw):
    """
    Write every (b0, b1) solution and the representative pair to one text file.

    Format (whitespace-separated, '#' lines are comments):

        # header: date, settings (meta), column description
        # REP  target_uas  b0  b1        <- one line per target, the starred pair
        target_uas  idx  b0  b1  width  theta_eq_uas  is_rep
        60.0        0    5.396  ...      ...           0
        ...

    * idx       : position along the curve (b0 increasing); the last point is
                  the end point (b0_max, b0_max + dmin).
    * width     : b1 - b0 (M).
    * theta_eq  : size recomputed for the pair (check; should equal target),
                  NaN if b_raw/I_raw are not given.
    * is_rep    : 1 for the representative (starred) pair, else 0.

    The numeric table loads with np.loadtxt(path) (comments skipped); use
    load_size_curves to get the curves, representative pairs and settings back.

    Parameters
    ----------
    path : str
    curves : dict      {target: (b0s, b1s)} from size_curves
    reps : dict        {target: (b0, b1, idx)} from representative_pair
    b_raw, I_raw : ndarray, optional
        If given, theta_eq is recomputed for every pair as a check.
    meta : dict, optional
        Settings to record in the header (e.g. em, dmin, gap, b_max, n_b0, grid).
    **kw
        Passed to theta_eq for the check (e.g. u, blur_fwhm_uas).
    """
    import datetime
    meta = dict(meta or {})
    lines = ["# (b0, b1) taper pairs reproducing the target equivalent-Gaussian sizes",
             f"# written: {datetime.datetime.now().isoformat(timespec='seconds')}",
             "# units: b0, b1, width in M; sizes in micro-arcsec",
             "# meta: " + "  ".join(f"{k}={v}" for k, v in meta.items())]
    for t in sorted(reps):
        b0, b1, i = reps[t]
        lines.append(f"# REP  {t:g}  {b0:.6f}  {b1:.6f}  idx={i}")
    lines.append("# columns: target_uas  idx  b0  b1  width  theta_eq_uas  is_rep")
    for t in sorted(curves):
        b0s, b1s = curves[t]
        i_rep = reps[t][2] if t in reps else -1
        for i, (b0, b1) in enumerate(zip(b0s, b1s)):
            th = (theta_eq([b0, b1], b_raw, I_raw, **kw)
                  if b_raw is not None and I_raw is not None else np.nan)
            lines.append(f"{t:10.3f} {i:4d} {b0:12.6f} {b1:12.6f} {b1 - b0:10.6f} "
                         f"{th:12.4f} {int(i == i_rep):2d}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def load_size_curves(path):
    """
    Read a file written by save_size_curves.

    Returns
    -------
    curves : dict   {target: (b0s, b1s)}
    reps   : dict   {target: (b0, b1, idx)}
    meta   : dict   settings from the header (values as strings)
    """
    meta, reps = {}, {}
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("# meta:"):
                for tok in ln[len("# meta:"):].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1); meta[k] = v
            elif ln.startswith("# REP"):
                p = ln.split()
                reps[float(p[2])] = (float(p[3]), float(p[4]), int(p[5].split("=")[1]))
    data = np.loadtxt(path, ndmin=2)
    curves = {}
    for t in np.unique(data[:, 0]):
        rows = data[data[:, 0] == t]
        rows = rows[np.argsort(rows[:, 1])]
        curves[float(t)] = (rows[:, 2], rows[:, 3])
    return curves, reps, meta


def plot_size_curves(curves, b_max, dmin=0.1, fiducial=60.0, reps=None,
                     path="generated_paper_figures/b0_b1_curves.pdf"):
    """
    Publication figure (single journal column, 3.4 x 3.0 in) of the (b0, b1)
    pairs that reproduce each EHT source size.
 
    What is drawn
    -------------
    * One curve per target size, all in the same colour; the fiducial size is
      solid and thickest, the others dashed / dotted / dash-dotted.
    * A dot at the end of each curve: (b0_max, b0_max + dmin).
    * A star at the representative pair of each curve (if reps is given); the
      same pair is drawn as the bold line in the visibility figure.
    * Axes and labels use the paper notation xi_0, xi_1, xi_ph (= b0, b1, b_ph).
    * Grey regions that are not allowed:
        - below the line b1 = b0 + dmin (taper narrower than dmin);
        - b0 < b_ph (taper would cut into the region where the models differ);
        - b1 > b_max (outside the ray-traced grid), only if visible.
 
    Parameters
    ----------
    curves : dict
        Output of size_curves, {target: (b0_array, b1_array)}. Empty curves
        are skipped.
    b_max : float
        Largest allowed b1 (M); use the same value as in size_curves.
    dmin : float, optional
        Minimum taper width used in size_curves (M). Default 0.1.
    fiducial : float, optional
        Target size (μas) drawn with the thickest solid line. Default 60.0.
    reps : dict, optional
        {target: (b0, b1, idx)} from representative_pair; marked with stars and
        printed.
    path : str, optional
        Output PDF path; a 300 dpi PNG with the same name is saved alongside.
        The directory must exist.
 
    Returns
    -------
    str
        The PDF path.
    """
 
    # =========================================================================
    # 1. Figure: one journal column wide (3.4 in)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
 
    # =========================================================================
    # 2. Axis ranges, chosen from the data
    #    x_hi: a little beyond the largest b0 on any curve (but not past b_max)
    #    y_hi: a little beyond the largest b1 on any curve (at most 8% above b_max,
    #          so the "outside grid" strip is visible when curves reach the edge)
    #    xs  : x values for drawing the excluded regions across the whole axis
    # =========================================================================
    have = [c for c in curves.values() if len(c[0])]          # non-empty curves only
    x_hi = min(b_max, 1.25 * max(c[0].max() for c in have)) if have else b_max
    y_hi = min(1.08 * b_max, 1.12 * max(c[1].max() for c in have)) if have else b_max
    xs = np.linspace(b_ph - 0.5, x_hi, 200)
 
    # =========================================================================
    # 3. Excluded regions (light grey, drawn first so everything sits on top)
    # =========================================================================
    # (a) b1 < b0 + dmin: taper narrower than the minimum width.
    #     Grey below the line b1 = b0 + dmin, with the line itself dashed.
    ax.fill_between(xs, b_ph - 1, xs + dmin, color="0.9", lw=0, zorder=0)
    ax.plot(xs, xs + dmin, color="0.55", lw=0.7, ls="--", zorder=1)
    ax.text(x_hi - 0.3, b_ph + 0.45 * (x_hi - b_ph),
            rf"not allowed: $\xi_1 < \xi_0 + {dmin:g}\,M$",
            fontsize=6.5, color="0.35", ha="right", va="top")
 
    # (b) b0 < b_ph: the taper would start inside the photon ring, where the two
    #     spacetimes differ -> vertical grey strip left of b_ph.
    ax.axvspan(b_ph - 1, b_ph, color="0.9", lw=0, zorder=0)
 
    # (c) b1 > b_max: beyond the ray-traced grid -> horizontal strip at the top,
    #     drawn only if the y-axis actually extends past b_max.
    if y_hi > b_max:
        ax.axhspan(b_max, y_hi, color="0.9", lw=0, zorder=0)
        ax.text(b_ph + 0.2, 0.5 * (b_max + y_hi), r"$\xi_1 > \xi_{\max}$ (outside grid)",
                fontsize=6.5, color="0.35", va="center")
 
    # =========================================================================
    # 4. One curve per target size
    #    - same colour for all sizes; line style tells them apart
    #    - fiducial size (60 μas): solid and thickest; others: dashed, dotted, dash-dot
    #    - dot  : end point (b0_max, b0_max + dmin) of each curve
    #    - star : representative pair (bold line in the visibility figure)
    # =========================================================================
    styles = {fiducial: "-"}                 # fiducial always solid
    rest = iter(["--", ":", "-."])           # styles handed out to the other sizes, in order
    for t in sorted(curves):
        if t not in styles:                  # call next() only for non-fiducial sizes, so
            styles[t] = next(rest, "-.")     # no style is used up without being drawn
        b0, b1 = curves[t]
        if not len(b0):                      # no solution for this size: skip it
            continue
        lw = 1.8 if t == fiducial else 1.0
        ax.plot(b0, b1, color="#1F4E79", lw=lw, ls=styles[t], zorder=3,
                label=rf"$\theta_{{\rm eq}} = {t:g}\,\mu$as")
        ax.plot(b0[-1], b1[-1], "o", ms=3, color="#1F4E79", zorder=4)     # end point
 
        if reps and t in reps:               # star + printout for later use
            r0, r1 = reps[t][:2]
            ax.plot(r0, r1, "*", ms=8, color="#C55A11", mec="white", mew=0.4, zorder=5)
            print(f"{t:g} μas: representative pair b0 = {r0:.4f} M, b1 = {r1:.4f} M "
                  f"(width {r1 - r0:.4f} M)")
    if reps:                                 # one legend entry for all stars
        ax.plot([], [], "*", ms=8, color="#C55A11", ls="none", label="representative pair")
 
    # =========================================================================
    # 5. Label for the photon-ring strip (b). Skipped on a wide axis, where the
    #    strip is too thin for the text to fit.
    # =========================================================================
    if x_hi - b_ph < 15:
        ax.text(b_ph - 0.01, 0.5 * (b_ph + y_hi), r"inside shadow, $\xi_0 < \xi_{\rm ph}$",
                rotation=90, fontsize=6, color="0.35", ha="right", va="center")
 
    # =========================================================================
    # 6. Axes, legend (paper notation: xi_0 = b0, xi_1 = b1, xi_ph = b_ph)
    # =========================================================================
    ax.set_xlim(b_ph - 0.6, x_hi)             # start just left of b_ph so the strip shows
    ax.set_ylim(b_ph - 0.5, y_hi)
    ax.set_xlabel(r"$\xi_0\ (M)$")
    ax.set_ylabel(r"$\xi_1\ (M)$")
    ax.legend(loc="upper right", frameon=False)
 
    # =========================================================================
    # 7. Save: vector PDF for the paper + 300 dpi PNG for quick viewing
    # =========================================================================
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path