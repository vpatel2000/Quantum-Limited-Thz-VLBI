r"""
b0_b1_curve.py
==============

Find the outer-taper parameters (b0, b1) that give the Schwarzschild image the
source size measured by the EHT, and plot the allowed pairs.

Background
----------
The ray-traced Schwarzschild (Sch) and JMN-1 images under Bondi accretion differ
only inside the critical impact parameter b_c = sqrt(27) M. Outside b_c the
intensity falls off slowly, so the image is cut off in the image plane with a
raised-cosine taper

    T(b) = 1                                         for b <= b0
         = 0.5 * [1 + cos(pi (b - b0) / (b1 - b0))]   for b0 < b < b1
         = 0                                         for b >= b1

with b_c < b0 < b1. The outer extent of the emission is not known from the
model, so (b0, b1) is fixed by observation. The data used is the EHT
equivalent circular-Gaussian size theta_eq (EHT 2019 Paper II, Eq. 8), measured
from the visibility amplitude at u = 1 Gλ. The values are 39-87 μas (Paper II,
Table 7), with 60 μas as the fiducial value (Paper III).

One measured size cannot fix two parameters. For every b0 there is (at most)
one b1 giving the target size, so the allowed pairs lie on a curve in the
(b0, b1) plane, one curve per target size. This file traces those curves by
root-finding (brentq) along a grid of b0 and plots them.

Because T = 1 for b < b0 and b0 > b_c, the difference V_NS - V_Sch does not
depend on which pair on the curve is chosen. Single-model quantities (nulls,
normalised amplitudes) do, and the curve gives the range over which to vary them.

Contents
--------
B_C               critical impact parameter sqrt(27), in M
b1_for_size       for a fixed b0, solve theta_eq([b0, b1]) = target for b1
b0_max_for_size   largest b0 that can still reach the target size
size_curves       trace the (b0, b1) curve for each target size
plot_size_curves  single-column publication figure of the curves

Conventions and requirements
----------------------------
* Impact parameters b0, b1, b_raw, dmin, gap, b_max are in units of M.
* Sizes (target, theta_eq) are in μas.
* b_raw, I_raw: UNTAPERED Schwarzschild profile from intensity_calculator
  (ray-traced once, no radial emission cut). The taper is applied by theta_eq.
* The ray-traced grid must extend beyond the largest b1 needed; with a small
  grid (e.g. 10 M) the larger target sizes have no solution.

Dependencies (from visibility_routines)
---------------------------------------
theta_eq(b_lims, b_raw, I_raw, u=1e9, blur_fwhm_uas=0.0)
    equivalent-Gaussian FWHM (μas) of the image tapered with b_lims = [b0, b1].

Typical use
-----------
    b_raw, I_raw = intensity_calculator(2, singularity='sch')
    b_max  = 0.98 * b_raw.max()
    curves = size_curves(b_raw, I_raw, targets=(39.0, 60.0, 87.0), n_b0=40, b_max=b_max)
    plot_size_curves(curves, b_max, dmin=0.1, fiducial=60.0)
"""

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

B_C = np.sqrt(27.0)          # critical impact parameter (shadow edge), M


def b1_for_size(b0, target, b_raw, I_raw, dmin=0.1, b_max=None, **kw):
    """
    Outer taper edge b1 that gives the tapered Sch image the target size, for a fixed b0.

    Solves theta_eq([b0, b1]) = target for b1 with brentq on the interval
    [b0 + dmin, b_max]. theta_eq increases with b1 (a wider taper keeps more of
    the extended emission), so there is at most one root.

    Parameters
    ----------
    b0 : float
        Inner taper edge (M). Should satisfy b0 > b_c.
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
    [b_c + gap, b_max - dmin]. It is the end point of the (b0, b1) curve.

    Parameters
    ----------
    target : float
        Target equivalent-Gaussian FWHM (μas).
    b_raw, I_raw : ndarray
        Impact parameters (M) and untapered Schwarzschild intensity.
    dmin : float, optional
        Minimum taper width b1 - b0 (M). Default 0.1.
    gap : float, optional
        Smallest allowed distance of b0 from b_c (M). Default 0.2.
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
        * None, if even b0 = b_c + gap with the tightest taper gives an image
          larger than the target (the target size cannot be reached; this is
          the case for 39 μas, which is below the ring-size floor).
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    g = lambda b0: theta_eq([b0, b0 + dmin], b_raw, I_raw, **kw) - target
    lo, hi = B_C + gap, b_max - dmin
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
      2. lay a uniform grid of n_b0 values of b0 from b_c + gap to b0_max, so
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
        Smallest allowed b0 - b_c (M). Default 0.2.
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
            out[t] = (np.array([]), np.array([])); continue
        b0_grid = np.linspace(B_C + gap, b0m - 1e-3, n_b0)
        pts = [(b0, b1_for_size(b0, t, b_raw, I_raw, dmin, b_max, **kw)) for b0 in b0_grid]
        pts = [(b0, b1) for b0, b1 in pts if b1 is not None]
        if pts and b0m < b_max - dmin:      # close the curve at b0_max exactly
            pts.append((b0m, b0m + dmin))
        out[t] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        if not pts:
            print(f"{t:g} μas: no (b0, b1) on this grid "
                  f"(check theta_eq at b1 = b_max; extend the grid if it is below {t:g})")
    return out


def plot_size_curves(curves, b_max, dmin=0.1, fiducial=60.0, path="generated_paper_figures/b0_b1_curves.pdf"):
    """
    Publication figure (single journal column, 3.4 x 3.0 in) of the (b0, b1)
    pairs that reproduce each EHT source size.

    What is drawn
    -------------
    * One curve per target size, all in the same colour; the fiducial size is
      solid and thickest, the others dashed / dotted / dash-dotted.
    * A dot at the end of each curve: (b0_max, b0_max + dmin).
    * Grey regions that are not allowed:
        - below the line b1 = b0 + dmin (taper narrower than dmin);
        - b0 < b_c (taper would cut into the region where the models differ);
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
    path : str, optional
        Output PDF path; a 300 dpi PNG with the same name is saved alongside.
        The directory must exist.

    Returns
    -------
    str
        The PDF path.
    """

    fig, ax = plt.subplots(figsize=(3.4, 3.0))          # single journal column

    have = [c for c in curves.values() if len(c[0])]
    x_hi = min(b_max, 1.25 * max(c[0].max() for c in have)) if have else b_max
    y_hi = min(1.08 * b_max, 1.12 * max(c[1].max() for c in have)) if have else b_max
    xs = np.linspace(B_C - 0.5, x_hi, 200)

    # not allowed: b1 < b0 + dmin (below the shifted diagonal), and b0 inside the shadow
    ax.fill_between(xs, B_C - 1, xs + dmin, color="0.9", lw=0, zorder=0)
    ax.plot(xs, xs + dmin, color="0.55", lw=0.7, ls="--", zorder=1)
    ax.text(x_hi - 0.3, B_C + 0.45 * (x_hi - B_C), rf"not allowed: $b_1 < b_0 + {dmin:g}\,M$", fontsize=6.5,
            color="0.35", ha="right", va="top")
    ax.axvspan(B_C - 1, B_C, color="0.9", lw=0, zorder=0)
    if y_hi > b_max:
        ax.axhspan(b_max, y_hi, color="0.9", lw=0, zorder=0)
        ax.text(B_C + 0.2, 0.5 * (b_max + y_hi), r"$b_1 > b_{\max}$ (outside grid)", fontsize=6.5,
                color="0.35", va="center")

    # one curve per target size, fiducial thickest
    styles = {fiducial: "-"}
    rest = iter(["--", ":", "-."])
    for t in sorted(curves):
        styles.setdefault(t, next(rest, "-."))
        b0, b1 = curves[t]
        if not len(b0):
            continue
        lw = 1.8 if t == fiducial else 1.0
        ax.plot(b0, b1, color="#1F4E79", lw=lw, ls=styles[t], zorder=3,
                label=rf"$\theta_{{\rm eq}} = {t:g}\,\mu$as")
        ax.plot(b0[-1], b1[-1], "o", ms=3, color="#1F4E79", zorder=4)          # b0,max

    if x_hi - B_C < 15:     # the shadow strip is too thin to label on a wide axis
        ax.text(B_C - 0.08, 0.5 * (B_C + y_hi), r"inside shadow, $b_0 < b_c$", rotation=90,
                fontsize=6.5, color="0.35", ha="right", va="center")
    ax.set_xlim(B_C - 0.6, x_hi)
    ax.set_ylim(B_C - 0.5, y_hi)
    ax.set_xlabel(r"$b_0\ (M)$")
    ax.set_ylabel(r"$b_1\ (M)$")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path