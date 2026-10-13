r"""
visibility_b0_b1_sensitivity.py
==============

Effect of the outer image taper on the visibilities of a Schwarzschild black
hole (Sch) and the JMN-1 naked singularity (NS) under spherical Bondi accretion.

The two ray-traced images differ only inside the critical impact parameter
b_c = sqrt(27) M. Outside b_c the image is cut off with a raised-cosine taper
T(b; b0, b1) applied in the image plane, with b_c < b0 < b1. The pair (b0, b1)
is not known a priori; the EHT source size gives only one constraint, so the
allowed pairs form a curve in the (b0, b1) plane for each target size.

What this module does
---------------------
1. size_curves         : traces the (b0, b1) pairs whose Sch image has a given
                         equivalent-Gaussian size theta_eq (EHT Paper II, Eq. 8).
2. sweep_pairs         : for every pair on a curve, computes the signed
                         visibilities V_Sch(u) and V_NS(u) with the same taper, and from
                         them the normalized amplitudes, D(u), the nulls and
                         the difference V_NS - V_Sch.
3. representative_index: picks one "median" pair per curve to highlight.
4. report              : prints the spread of nulls, peak of D and the
                         invariance of V_NS - V_Sch along the curve.
5. plot_size_curves    : publication figure of the (b0, b1) curves.
6. plot_bands          : publication figure with min-max bands over each curve
                         and the representative pair as a bold line.

Two normalizations (do not mix them)
------------------------------------
* Shape / observable comparison: each model divided by its OWN total flux,
      A_X(u) = |V_X(u)| / V_X(0),    D(u) = A_NS(u) - A_Sch(u).
  D(u) depends on the taper; its band is the uncertainty from not knowing the
  outer profile.
* Invariance: Delta V(u) = V_NS(u) - V_Sch(u) divided by ONE fixed constant
  F_ref (the same for every pair). Because the taper is 1 inside b_c and the
  images are identical outside b_c,
      Delta V(u) = 2 pi \int_0^{b_c} [I_NS - I_Sch] J0(2 pi u b) b db,
  which does not depend on (b0, b1). It must also equal the transform of the
  UNTAPERED difference I_NS - I_Sch ("no taper" reference curve).
  Dividing each pair by its own V_Sch(0) would break this, because V_Sch(0)
  changes with the taper.

Requirements on the inputs
--------------------------
* b_raw in units of M, uniform from b = 0, with an ODD number of points
  (Simpson + the coarse-grid error estimate use b[::2]).
* I_sch and I_ns: UNTAPERED profiles on the same b_raw grid, ray-traced once
  with no radial emission cut. The taper is applied only here.
* The grid must extend past every b1 used.

Dependencies from visibility_routines
-------------------------------------
T(b, b0, b1)               raised-cosine taper, b in M
hankel0(b, I, k, res)      2 pi \int I J0(2 pi k b) b db (Simpson), b in rad, k in λ;
                           res = Gaussian blur FWHM in μas (0 = none)
theta_eq(b_lims, b, I)     equivalent-Gaussian FWHM (μas) of the tapered image
uas_conFactor              μas per M (theta_g)
"""

import numpy as np
from scipy.optimize import brentq

from visibility_routines import T, hankel0, theta_eq, uas_conFactor

UAS = np.pi / 180 / 3600 / 1e6       # 1 μas in radians
B_C = np.sqrt(27.0)                  # critical impact parameter (shadow edge), M

# EHT 2017 M87* reference values used in the figures
EHT_NULL_BANDS = ((3.0, 3.65), (6.0, 6.7))   # Gλ, observed amplitude minima
EHT_U_MAX = 8.7                               # Gλ, longest baseline
REFRACTIVE_FLOOR = 0.010 / 2.3                # ~10 mJy / 2.3 Jy, fraction of total flux


# ----------------------------------------------------------------------------
# 1. (b0, b1) pairs for a given source size
# ----------------------------------------------------------------------------
def b1_for_size(b0, target, b_raw, I_raw, dmin=0.1, b_max=None, **kw):
    """
    Outer taper edge b1 that gives the Sch image the target size, for fixed b0.

    Parameters
    ----------
    b0 : float
        Inner taper edge (M).
    target : float
        Target equivalent-Gaussian FWHM (μas).
    b_raw, I_raw : ndarray
        Impact parameters (M) and UNTAPERED Sch intensity.
    dmin : float
        Minimum taper width b1 - b0 (M).
    b_max : float, optional
        Largest b1 allowed; default 0.98 * b_raw.max().
    **kw
        Passed to theta_eq (e.g. u, blur_fwhm_uas).

    Returns
    -------
    float or None
        b1 in M, or None if no b1 in [b0 + dmin, b_max] works: either the
        image is already larger than target with the tightest taper
        (f(lo) > 0), or still smaller with the widest one (f(hi) < 0,
        meaning the grid is too small).
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    lo, hi = b0 + dmin, b_max
    if lo >= hi:
        return None
    f = lambda b1: theta_eq([b0, b1], b_raw, I_raw, **kw) - target
    if f(lo) > 0 or f(hi) < 0:
        return None
    return brentq(f, lo, hi, xtol=1e-3)


def b0_max_for_size(target, b_raw, I_raw, dmin=0.1, gap=0.2, b_max=None, **kw):
    """
    Largest b0 that can still reach the target size, i.e. the root of
    theta_eq([b0, b0 + dmin]) = target (the tightest allowed taper).

    Returns
    -------
    float or None
        b0_max in M; b_max - dmin if the grid edge is reached first;
        None if even b0 = b_c + gap with the tightest taper is too large.
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    g = lambda b0: theta_eq([b0, b0 + dmin], b_raw, I_raw, **kw) - target
    lo, hi = B_C + gap, b_max - dmin
    if g(lo) > 0:
        return None
    if g(hi) < 0:
        return hi
    return brentq(g, lo, hi, xtol=1e-3)


def size_curves(b_raw, I_raw, targets=(60.0,), n_b0=40, dmin=0.1, gap=0.2,
                b_max=None, **kw):
    """
    Trace the (b0, b1) curve for each target size.

    b0 runs on a uniform grid from b_c + gap to b0_max (found first), and b1 is
    solved for each b0. The curve is closed at (b0_max, b0_max + dmin).

    Returns
    -------
    dict
        {target: (b0_array, b1_array)}; empty arrays if no solution exists.
    """
    b_max = b_max if b_max is not None else 0.98 * b_raw.max()
    out = {}
    for t in targets:
        b0m = b0_max_for_size(t, b_raw, I_raw, dmin, gap, b_max, **kw)
        if b0m is None:
            print(f"{t:g} μas: smaller than the tightest allowed taper gives; no solutions")
            out[t] = (np.array([]), np.array([]))
            continue
        b0_grid = np.linspace(B_C + gap, b0m - 1e-3, n_b0)
        pts = [(b0, b1_for_size(b0, t, b_raw, I_raw, dmin, b_max, **kw)) for b0 in b0_grid]
        pts = [(b0, b1) for b0, b1 in pts if b1 is not None]
        if pts and b0m < b_max - dmin:
            pts.append((b0m, b0m + dmin))
        out[t] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        if not pts:
            print(f"{t:g} μas: no (b0, b1) on this grid "
                  f"(theta_eq at b1 = b_max is below {t:g}; extend the grid)")
    return out


# ----------------------------------------------------------------------------
# 2. Visibilities along a curve
# ----------------------------------------------------------------------------
def find_nulls(k, V, n=2):
    """
    First n zero crossings of a SIGNED visibility, by linear interpolation.

    Sign changes are used rather than minima of |V|: they do not depend on
    the k sampling and are well defined even when |V| only dips.

    Returns
    -------
    ndarray, shape (n,)
        Null baselines in λ, NaN where fewer than n crossings exist.
    """
    s = np.where(np.sign(V[:-1]) * np.sign(V[1:]) < 0)[0]
    z = k[s] - V[s] * (k[s + 1] - k[s]) / (V[s + 1] - V[s])
    out = np.full(n, np.nan)
    out[:min(n, len(z))] = z[:n]
    return out


def sweep_pairs(b0s, b1s, b_raw, I_sch, I_ns, k, u_max=EHT_U_MAX * 1e9):
    """
    Signed visibilities of both models for every (b0, b1) pair on a curve.

    Both models get the same taper T(b; b0, b1), applied in the image plane;
    no normalization is applied before the transform. Intrinsic images (no blur).

    Parameters
    ----------
    b0s, b1s : array_like
        Taper pairs (M), e.g. from size_curves.
    b_raw : ndarray
        Uniform grid from b = 0 (M), odd number of points.
    I_sch, I_ns : ndarray
        Untapered intensities on b_raw.
    k : ndarray
        Baselines (λ), starting at 0.
    u_max : float
        Longest baseline (λ) used when locating the peak of |D|.

    Returns
    -------
    dict with arrays of shape (n_pairs, len(k)) unless noted:
        Vs, Vn       signed V_Sch, V_NS (raw units)
        dV           V_NS - V_Sch
        err          error estimate on dV, |dV_h - dV_2h| / 15 (Simpson, h^4)
        A_sch, A_ns  |V| / own V(0)
        D            A_ns - A_sch
        null_sch, null_ns  (n_pairs, 2) first two nulls (λ)
        u_peak, D_peak     (n_pairs,) baseline and value of max |D| for u <= u_max
        size         (n_pairs,) theta_eq of the Sch image (μas), as a check
        dV_ref       (len(k),) transform of the untapered I_ns - I_sch
        k, b0, b1    inputs
    """
    b_raw = np.asarray(b_raw, float)
    b_rad = b_raw * uas_conFactor * UAS
    in_eht = k <= u_max
    keys = ("Vs", "Vn", "dV", "err", "A_sch", "A_ns", "D",
            "null_sch", "null_ns", "u_peak", "D_peak", "size")
    out = {q: [] for q in keys}

    for b0, b1 in zip(b0s, b1s):
        Tb = T(b_raw, b0, b1)
        Cs, Cn = I_sch * Tb, I_ns * Tb
        Vs = hankel0(b_rad, Cs, k, 0.0)
        Vn = hankel0(b_rad, Cn, k, 0.0)
        # same integral on a grid twice as coarse -> error estimate on dV
        Vs2 = hankel0(b_rad[::2], Cs[::2], k, 0.0)
        Vn2 = hankel0(b_rad[::2], Cn[::2], k, 0.0)
        err = np.abs((Vn - Vs) - (Vn2 - Vs2)) / 15.0

        A_s = np.abs(Vs) / Vs[0]
        A_n = np.abs(Vn) / Vn[0]
        D = A_n - A_s
        j = np.argmax(np.abs(D) * in_eht)

        vals = (Vs, Vn, Vn - Vs, err, A_s, A_n, D,
                find_nulls(k, Vs), find_nulls(k, Vn), k[j], D[j],
                theta_eq([b0, b1], b_raw, I_sch))
        for q, v in zip(keys, vals):
            out[q].append(v)

    out = {q: np.array(v) for q, v in out.items()}
    out["dV_ref"] = hankel0(b_rad, I_ns - I_sch, k, 0.0)
    out.update(k=np.asarray(k), b0=np.asarray(b0s), b1=np.asarray(b1s))
    return out


# ----------------------------------------------------------------------------
# 3. Representative pair and summary numbers
# ----------------------------------------------------------------------------
def representative_index(c, u_max=EHT_U_MAX * 1e9):
    """
    Index of the "median" pair: the one whose log10(|V_Sch|/V_Sch(0)) is
    closest (least squares, u <= u_max) to the pointwise median over the curve.

    Uses the data rather than the b0 grid, so it does not change with n_b0.
    """
    m = c["k"] <= u_max
    L = np.log10(c["A_sch"][:, m] + 1e-6)
    return int(np.argmin(np.sum((L - np.median(L, axis=0)) ** 2, axis=1)))


def report(c, label=""):
    """
    Print the spread of the observables along one curve and the invariance check.

    Invariance: max |dV_i - dV_ref| / max |dV_ref| over all pairs, compared with
    the numerical error floor max(err) / max |dV_ref|. A spread far above the
    floor means the profiles differ outside b_c (check the ray tracing).

    Returns
    -------
    dict with 'i_rep', 'b0_rep', 'b1_rep', 'spread', 'floor'.
    """
    i = representative_index(c)
    ref = np.max(np.abs(c["dV_ref"]))
    spread = np.max(np.abs(c["dV"] - c["dV_ref"])) / ref
    floor = np.max(c["err"]) / ref

    print(f"--- {label} ({len(c['b0'])} pairs) ---")
    print(f"theta_eq along curve : {c['size'].min():.2f} - {c['size'].max():.2f} μas")
    print(f"representative pair  : b0 = {c['b0'][i]:.3f} M, b1 = {c['b1'][i]:.3f} M")
    print(f"ΔV spread vs no taper: {spread:.1e}   (numerical floor {floor:.1e})")
    for name, v in (("1st null Sch", c["null_sch"][:, 0]), ("1st null NS", c["null_ns"][:, 0]),
                    ("2nd null Sch", c["null_sch"][:, 1]), ("2nd null NS", c["null_ns"][:, 1]),
                    ("u_peak |D|", c["u_peak"])):
        print(f"{name:21s}: {np.nanmin(v)/1e9:.3f} - {np.nanmax(v)/1e9:.3f} Gλ "
              f"(representative {v[i]/1e9:.3f})")
    print(f"{'D at peak':21s}: {c['D_peak'].min():+.4f} - {c['D_peak'].max():+.4f} "
          f"(representative {c['D_peak'][i]:+.4f})")
    return dict(i_rep=i, b0_rep=c["b0"][i], b1_rep=c["b1"][i], spread=spread, floor=floor)


# ----------------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------------
def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
    })
    return plt


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")


def plot_size_curves(curves, b_max, dmin=0.1, fiducial=60.0, reps=None,
                     path="b0_b1_curves.pdf"):
    """
    (b0, b1) pairs that reproduce each target size (single journal column).

    Parameters
    ----------
    curves : dict
        Output of size_curves.
    b_max : float
        Largest b1 allowed (M), used to shade the region outside the grid.
    dmin : float
        Minimum taper width; the region b1 < b0 + dmin is shaded.
    fiducial : float
        Target drawn with the thickest line.
    reps : dict, optional
        {target: (b0, b1)} representative pairs, marked with a star.
    """
    plt = _style()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    have = [c for c in curves.values() if len(c[0])]
    x_hi = min(b_max, 1.25 * max(c[0].max() for c in have)) if have else b_max
    y_hi = min(1.08 * b_max, 1.12 * max(c[1].max() for c in have)) if have else b_max
    xs = np.linspace(B_C - 0.5, x_hi, 200)

    ax.fill_between(xs, B_C - 1, xs + dmin, color="0.9", lw=0, zorder=0)
    ax.plot(xs, xs + dmin, color="0.55", lw=0.7, ls="--", zorder=1)
    ax.text(x_hi - 0.3, B_C + 0.45 * (x_hi - B_C),
            rf"not allowed: $b_1 < b_0 + {dmin:g}\,M$", fontsize=6.5,
            color="0.35", ha="right", va="top")
    ax.axvspan(B_C - 1, B_C, color="0.9", lw=0, zorder=0)
    if x_hi - B_C < 15:     # strip is too thin to label on a wide axis
        ax.text(B_C - 0.08, 0.5 * (B_C + y_hi), r"inside shadow, $b_0 < b_c$", rotation=90,
                fontsize=6.5, color="0.35", ha="right", va="center")
    if y_hi > b_max:
        ax.axhspan(b_max, y_hi, color="0.9", lw=0, zorder=0)
        ax.text(B_C + 0.2, 0.5 * (b_max + y_hi), r"$b_1 > b_{\max}$ (outside grid)",
                fontsize=6.5, color="0.35", va="center")

    styles = {fiducial: "-"}
    rest = iter(["--", ":", "-."])
    for t in sorted(curves):
        styles.setdefault(t, next(rest, "-."))
        b0, b1 = curves[t]
        if not len(b0):
            continue
        ax.plot(b0, b1, color="#1F4E79", lw=1.8 if t == fiducial else 1.0, ls=styles[t],
                zorder=3, label=rf"$\theta_{{\rm eq}} = {t:g}\,\mu$as")
        ax.plot(b0[-1], b1[-1], "o", ms=3, color="#1F4E79", zorder=4)        # b0_max
        if reps and t in reps:
            ax.plot(*reps[t], "*", ms=8, color="#C55A11", mec="white", mew=0.4, zorder=5)
    if reps:
        ax.plot([], [], "*", ms=8, color="#C55A11", ls="none", label="representative pair")

    ax.set_xlim(B_C - 0.6, x_hi)
    ax.set_ylim(B_C - 0.5, y_hi)
    ax.set_xlabel(r"$b_0\ (M)$")
    ax.set_ylabel(r"$b_1\ (M)$")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.3)
    _save(fig, path)
    plt.close(fig)
    return path


def plot_bands(cs, path="visibility_bands.pdf", floor_frac=REFRACTIVE_FLOOR):
    """
    Min-max bands over all (b0, b1) pairs on each size curve, with the
    representative pair as a bold line. One column per target size.

    Rows
    ----
    (a) |V|/V(0) for Sch and NS, each normalised by its own total flux.
    (b) D(u) = A_NS - A_Sch; grey strip = +/- refractive floor.
    (c) |V_NS - V_Sch| / F_ref with F_ref = V_Sch(0) of the representative pair
        (one constant per column). The band should collapse onto the
        dashed no-taper curve.

    Parameters
    ----------
    cs : dict
        {target_uas: c} with c from sweep_pairs.

    Returns
    -------
    dict {target: (b0_rep, b1_rep)} for marking on the (b0, b1) figure.
    """
    plt = _style()
    SCH, NS, INK, DV = "#1F4E79", "#C55A11", "0.15", "#2E7D32"
    targets = sorted(cs)
    fig, ax = plt.subplots(3, len(targets), sharex=True, sharey="row", squeeze=False,
                           figsize=(3.4 * len(targets), 6.0),
                           gridspec_kw={"height_ratios": [1.3, 1, 1],
                                        "hspace": 0.06, "wspace": 0.06})
    reps = {}
    for j, t in enumerate(targets):
        c = cs[t]
        x = c["k"] / 1e9
        i = representative_index(c)
        reps[t] = (float(c["b0"][i]), float(c["b1"][i]))
        F_ref = c["Vs"][i, 0]
        a1, a2, a3 = ax[:, j]
        for a in (a1, a2, a3):
            for lo, hi in EHT_NULL_BANDS:
                a.axvspan(lo, hi, color="0.5", alpha=0.10, lw=0)
            a.axvline(EHT_U_MAX, color="0.5", ls=":", lw=0.7)

        # (a) amplitudes
        for key, col, ls, lab in (("A_sch", SCH, "-", "Schwarzschild"),
                                  ("A_ns", NS, "--", "JMN-1")):
            a1.fill_between(x, c[key].min(0), c[key].max(0), color=col, alpha=0.22, lw=0)
            a1.plot(x, c[key][i], color=col, ls=ls, lw=1.6, label=lab)
        a1.set_yscale("log")
        a1.set_ylim(1e-3, 1.3)
        a1.set_title(rf"$\theta_{{\rm eq}} = {t:g}\,\mu$as", fontsize=9)
        a1.text(0.97, 0.95, rf"bold: $b_0={c['b0'][i]:.2f}$, $b_1={c['b1'][i]:.2f}\,M$",
                transform=a1.transAxes, ha="right", va="top", fontsize=6.5)

        # (b) D(u)
        a2.fill_between(x, c["D"].min(0), c["D"].max(0), color=INK, alpha=0.18, lw=0)
        a2.plot(x, c["D"][i], color=INK, lw=1.6)
        a2.axhline(0, color="0.4", lw=0.5)
        a2.axhspan(-floor_frac, floor_frac, color="0.85", lw=0, zorder=0)

        # (c) invariance
        dV = np.abs(c["dV"]) / F_ref
        a3.fill_between(x, dV.min(0), dV.max(0), color=DV, alpha=0.25, lw=0)
        a3.plot(x, dV[i], color=DV, lw=1.6, label="tapered pairs")
        a3.plot(x, np.abs(c["dV_ref"]) / F_ref, "k--", lw=0.8, label="no taper")
        top = 3.0 * np.max(dV)
        a3.set_yscale("log")
        a3.set_ylim(min(floor_frac, 1e-2 * top) / 3.0, top)   # ΔV zeros would go to -inf
        err = c["err"].max(0) / F_ref
        if np.max(err) > a3.get_ylim()[0]:          # draw only if it would be visible
            a3.plot(x, err, color="0.55", lw=0.7, label="numerical error")
        a3.axhline(floor_frac, color="0.5", ls="--", lw=0.7, label="refractive floor")
        spread = np.max(np.abs(c["dV"] - c["dV_ref"])) / np.max(np.abs(c["dV_ref"]))
        m, e = f"{spread:.1e}".split("e")
        a3.text(0.03, 0.06, rf"spread $= {m}\times10^{{{int(e)}}}$",
                transform=a3.transAxes, fontsize=6.5, va="bottom")
        a3.set_xlabel(r"Baseline (G$\lambda$)")
        a3.set_xlim(0, x.max())

    ax[0, 0].set_ylabel(r"$|V|/V(0)$")
    ax[1, 0].set_ylabel(r"$D(u)$")
    ax[2, 0].set_ylabel(r"$|V_{\rm NS}-V_{\rm Sch}|/F_{\rm ref}$")
    ax[0, 0].legend(frameon=False, loc="lower left")
    ax[2, -1].legend(frameon=False, loc="lower right", ncol=1)
    _save(fig, path)
    plt.close(fig)
    return reps
