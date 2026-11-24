# visibility_b0_b1_sensitivity.py
# ===============================
#
# Functions for the three-row visibility figure that compares a Schwarzschild
# black hole (Sch) with the JMN-1 naked singularity for Sgr A*, and asks on
# which baselines the two can be told apart.
#
# The figure
# ----------
# Row 1  (a) Normalized visibility amplitudes |V(L)|/V(0) of both spacetimes.
# Row 2  (b) Their difference |D(L)| against the detection thresholds Psi_th x noise:
#        today's errors (GP median with its 95% band), the eps_50 / eps_90 instruments, and the source-noise
#        limit Psi_th eps_floor; the eps_50 / eps_90 windows are shaded.
#
# Every row shows a band (spread over all taper pairs (b0, b1) that reproduce the
# observed source size) and a bold line (the representative, starred pair).
#
# Key definitions
# ---------------
# A_X(L)       = |V_X(L)| / V_X(0)           amplitude of model X, own total flux
# D(L)         = A_JMN1(L) - A_Sch(L)        difference, fraction of total flux
# D_lo(L)      = min over pairs |D(L)|       guaranteed difference (0 where D changes
#                                            sign between pairs)
# noise        sigma_tot^2 = sigma^2 + (eps_floor V0)^2
#                                            instrument noise + source noise (quadrature);
#                                            eps_floor = 0 -> instrument noise only
# Psi(L)       = |D(L)| V0 / sigma_tot       signal-to-noise of the difference
# sigma_req(L) = V0 sqrt((D_lo/Psi_th)^2 - eps_floor^2)
#                                            largest instrument error with Psi >= Psi_th
#                                            (0 where |D| <= Psi_th eps_floor: impossible)
# F(L)         = sigma_obs(L) / sigma_req(L) required improvement over today's errors
#
# Functions (one line each)
# -------------------------
# sigma_on_grid          puts a sigma(L) array onto the baseline grid of the figure
# check_profiles         checks the ray-traced b grid and intensities before integrating
# _log_integral          exact integral of (A + B ln x)(w0 + w1 x) from x = 0 (helper)
# _simpson_log           Simpson's rule with the photon-ring panel integrated exactly
# vis_contrast           Hankel transform + Richardson step + error floor
# sweep_pairs            visibilities of both models for every (b0, b1) pair
# convergence_report     prints the convergence ratio and error floor (numerical check)
# taper_bands            min / max / representative of A_Sch, A_JMN1, |D| over the pairs
# invariance_spread      checks V_JMN1 - V_Sch is the same for every pair (number for text)
# segments               turns a True/False mask over k into a list of (k_lo, k_hi) ranges
# required_sigma         sigma_req from |D|, with source noise in quadrature
# sigma_bands            sigma_req for the guaranteed, best-taper and starred |D|
# improvement            F = sigma_obs / sigma_req, F_min, windows for f-times better errors
# eps_required           required instrument error as a fraction of V0
# eps_tradeoff           window width W(eps) and characteristic eps values
# print_tradeoff         prints the eps trade-off
# plot_tradeoff          eps_req(L) and W(eps) figure
# print_summary          prints the numbers for the text
# set_style              publication matplotlib settings
# draw_amplitudes        draws row 1 on a given axis
# draw_difference        draws row 2 (|D| + thresholds + windows, today's 95% band) on a given axis
# make_figure            builds the 2-row figure (one column per panel)
#
# The photon-ring edge b_ph and the integration (why section 1 looks the way it does)
# -----------------------------------------------------------------------------------
# * The visibility is a Hankel transform, V(k) = 2 pi \int I(b) J0(2 pi k b) b db,
#   done with Simpson's rule plus one Richardson step (vis_contrast).
# * Both images have a sharp feature at the photon-ring edge b_ph = sqrt(27) M:
#   the intensity JUMPS there (about 0.10 -> 0.64 for em = 2), and on each side it
#   grows like -ln|b - b_ph| (rays close to b_ph orbit the photon sphere many
#   times; the number of orbits ~ -ln|b - b_ph|). At b = b_ph itself it is infinite.
# * Simpson assumes a smooth integrand inside each panel of two steps. A jump or
#   a logarithm inside a panel makes its error ~h instead of ~h^4, so on a
#   0.002 M grid plain Simpson is off by ~1e-3 and the Richardson step does not help.
# * Fix (_simpson_log): keep Simpson everywhere, except in the one panel
#   that contains b_ph. There the integrand is replaced by A + B ln|b - b_ph|
#   (A, B fitted separately on each side from the two nearest REAL points) and
#   integrated exactly. The real ray-traced profile is used everywhere else;
#   the log form is used only where Simpson cannot follow the profile.
#   Error ~1e-5 relative (tests); the check that matters for the paper is the
#   taper-invariance floor printed by print_summary.
#
# Units and inputs
# ----------------
# * Impact parameters b in M; baselines k in wavelengths (λ); plots in Gλ.
# * Fluxes and errors in Jy (printed in mJy).
# * b_sch, I_sch, I_jmn1: UNTAPERED ray-traced profiles on one uniform b grid
#   starting at 0. Recommended: visibility_routines.grid_with_midpoint(b_ph, 30),
#   which puts b_ph exactly halfway between two grid points (no inf in the data,
#   best log fits). b_ph must NOT be a grid point (check_profiles enforces this).
# * sigma_obs: current per-visibility error in Jy, as a numpy array (the GP median
#   from sigma_obs_gp.npz). If it is sampled on its own baselines, sigma_on_grid
#   interpolates it onto k. sigma_band = (sigma_lo, sigma_hi), the GP's 95% band,
#   is optional and drawn around the today curve in row 2.
# * K_MAX: largest baseline used when selecting baselines (windows, sigma_QL,
#   convergence check). Default 10 Gλ, the end of the figure's baseline grid.
#
# Dependencies (visibility_routines)
# ----------------------------------
# T(b, b0, b1)            raised-cosine taper (b in M)
# hankel0(b, I, k, res)   2 pi \int I J0(2 pi k b) b db by Simpson, b in radians,
#                         res = blur (0 = none)
# uas_conFactor           theta_g, μas per M
# b_ph                    photon-ring edge sqrt(27) M

import numpy as np
from scipy.special import j0
from visibility_routines import T, hankel0, uas_conFactor, b_ph

# ---- constants ----------------------------------------------------------------
UAS = np.pi / 180 / 3600 / 1e6            # 1 μas in radians
K_MAX = 10e9                              # largest baseline used in selections (λ)
K_CHUNK = 500                             # baselines per Hankel-transform call (memory bound)
EHT_LONGEST_BASELINE = 8.7e9              # longest EHT baseline (λ), Sgr A* Paper III (plot guide)
OBSERVED_MINIMA = (3.0e9, 6.5e9)          # approximate visibility minima (λ), Sgr A* Paper II

# ---- colours ------------------------------------------------------------------
COL_SCH, COL_JMN1, COL_INK = "#1F4E79", "#C55A11", "0.15"
COL_NOW, COL_QL = "#A9BCD0", "#E3EAF1"    # shading: row 3 windows / row 2 detectable-in-principle
WINDOW_SHADES = ("#EEF2F7", "#D6E0EB", "#B9CADB", "#93AAC3")   # row 3: lightest (largest f) -> darkest (today)
COL_OBS = "#2E7D7A"                       # today's errors (curve + 95% band), row 2: teal, so it
                                          # stands out against the blue window shading


# ----------------------------------------------------------------------------
# 0. Input errors
# ----------------------------------------------------------------------------
def sigma_on_grid(L_sigma, sigma, k):
    """
    Interpolate a sigma(L) array onto the figure's baseline grid k.

    The XGBoost errors are given at their own baselines L_sigma; the figure uses
    the grid k. This puts sigma on k.

    * Interpolation is linear in log(sigma): sigma stays positive and its steep
      growth with baseline is followed smoothly.
    * Outside [min(L_sigma), max(L_sigma)] sigma is set to NaN (no extrapolation),
      so Psi is not drawn there and those baselines cannot count as a window.

    Parameters
    ----------
    L_sigma : ndarray      baselines at which sigma is given (λ, same units as k)
    sigma : ndarray        per-visibility error (Jy), all > 0
    k : ndarray            target baselines (λ)

    Returns
    -------
    ndarray                sigma on k (Jy), NaN outside the given baselines
    """
    L_sigma, sigma = np.asarray(L_sigma, float), np.asarray(sigma, float)
    order = np.argsort(L_sigma)                           # np.interp needs increasing x
    L_sigma, sigma = L_sigma[order], sigma[order]
    out = np.exp(np.interp(k, L_sigma, np.log(sigma)))    # interpolate log(sigma)
    out[(k < L_sigma[0]) | (k > L_sigma[-1])] = np.nan    # no extrapolation
    return out


# ----------------------------------------------------------------------------
# 1. Visibilities over the taper family
# ----------------------------------------------------------------------------
#
# Call chain:  sweep_pairs -> vis_contrast -> _simpson_log -> hankel0 + _log_integral
#              (check_profiles runs once at the start of sweep_pairs)
#
def check_profiles(b_M, *profiles):
    """
    Check the ray-traced b grid and intensities BEFORE any integration.

    Why it is needed
    ----------------
    Everything after this relies on three things; if one is broken the result is
    silently wrong (numpy raises no error):
      1. The grid is uniform: Simpson and Richardson use steps h, 2h, 4h
         (grids b, b[::2], b[::4]), which only means something if h is constant.
      2. b_ph lies strictly BETWEEN two grid points (as grid_with_midpoint makes
         it). _simpson_log assumes this: then b_ph is never a grid point on any of
         the three grids and always lies inside exactly one Simpson panel.
      3. Every intensity is finite. A ray exactly at b_ph would give inf, but
         with (2) no such ray is traced, so any inf / NaN is a failed ray.

    Raises
    ------
    ValueError    if any of the three fails, saying which
    """
    b_M = np.asarray(b_M, float)
    h = b_M[1] - b_M[0]                                         # step size
    if not np.allclose(np.diff(b_M), h):
        raise ValueError("b grid must be uniform")
    if np.min(np.abs(b_M - b_ph)) < 1e-6 * h:                   # a grid point (almost) at b_ph
        raise ValueError("b_ph must lie between grid points (use grid_with_midpoint)")
    for I in profiles:
        bad = np.flatnonzero(~np.isfinite(I))                   # indices of inf / NaN
        if bad.size:
            raise ValueError(f"non-finite intensity at b = {b_M[bad]} M")


def _log_integral(A, B, w0, w1, X):
    """
    Exact integral   int_0^X (A + B ln x) (w0 + w1 x) dx.

    Why it is needed
    ----------------
    Near b_ph, with x = |b - b_ph| the distance from the edge,
      * the intensity is  A + B ln x      (fitted in _simpson_log), and
      * the rest of the integrand, w(b) = 2 pi b J0(2 pi k b), is smooth and over
        the short distance X (< 2 steps) is a straight line:  w0 + w1 x.
    Their product integrates by hand, so where Simpson fails no numerical rule
    is needed. ln x -> -inf at x = 0 is harmless: x ln x -> 0, so the integral
    from 0 is finite.

    Term by term:
        int_0^X (A + B ln x) dx    = A X + B (X ln X - X)
        int_0^X (A + B ln x) x dx  = A X^2/2 + B (X^2/2 ln X - X^2/4)

    Parameters
    ----------
    A, B : float                 log model of the intensity on one side of b_ph
    w0, w1 : ndarray (over k)    w at b_ph, and its slope in x
    X : float                    distance from b_ph to the panel edge (radians), > 0

    Returns
    -------
    ndarray over k               the integral
    """
    lX = np.log(X)
    return (w0 * (A * X + B * (X * lX - X))
            + w1 * (A * X**2 / 2 + B * (X**2 / 2 * lX - X**2 / 4)))


def _simpson_log(b_rad, C, k, b_s):
    """
    2 pi int C(b) J0(2 pi k b) b db on ONE uniform grid, with the photon-ring
    edge b_s (strictly between two grid points) integrated exactly.

    Why it is needed
    ----------------
    Simpson's rule fits a parabola through each panel of three points
    (b_2q, b_2q+1, b_2q+2). That is excellent where C is smooth, but the one
    panel containing b_s holds a jump and two logarithms, which no parabola can
    follow. That single panel limits the whole integral to ~1e-3 and makes the
    Richardson step useless. Here only that panel is redone exactly; all other
    panels keep plain Simpson on the real data.

    Steps
    -----
    1. Plain Simpson (hankel0) on the whole grid: right everywhere except in the
       panel containing b_s.
    2. On each side of b_s, fit C = A + B ln|b - b_s| through the two nearest grid
       points (distances x1 < x2):
           B = [C(x2) - C(x1)] / ln(x2 / x1),   A = C(x1) - B ln x1
       Left and right get their own A, B; the difference in A is the jump.
    3. In the panel [a, c] containing b_s: subtract Simpson's estimate and add the
       exact integrals of the two log models, [a, b_s] with the left one and
       [b_s, c] with the right one (_log_integral). The smooth factor
       w(b) = 2 pi b J0(2 pi k b) is a straight line from b_s to each edge.

    vis_contrast calls this on b, b[::2] and b[::4]. These coarser grids are
    subsets of b, so b_s is strictly between points on them too, and the same
    correction applies before the Richardson step.

    Parameters
    ----------
    b_rad : ndarray    uniform grid (radians), odd number of points
    C : ndarray        intensity on b_rad (finite)
    k : ndarray        baselines (λ)
    b_s : float        photon-ring edge (radians), not a grid point

    Returns
    -------
    ndarray over k     the visibility
    """
    b = np.asarray(b_rad, float)
    C = np.asarray(C, float)
    hs = b[1] - b[0]                                    # step of THIS grid (h, 2h or 4h)

    # ---- step 1: plain Simpson everywhere ----------------------------------------
    V = hankel0(b, C, k, 0.0)

    # w(b) = the integrand without C; for one b it is an array over k
    w = lambda x: 2 * np.pi * x * j0(2 * np.pi * k * x)

    # ---- step 2: log model A + B ln|b - b_s| on each side --------------------------
    def fit(i1, i2):                                    # i1 nearest point, i2 next-nearest
        x1, x2 = abs(b[i1] - b_s), abs(b[i2] - b_s)     # their distances from b_s
        B = (C[i2] - C[i1]) / np.log(x2 / x1)           # from C(x2) - C(x1) = B ln(x2/x1)
        return C[i1] - B * np.log(x1), B                # A, B

    j = int((b_s - b[0]) // hs)                         # b[j] < b_s < b[j+1]
    AL, BL = fit(j, j - 1)                              # left:  b[j],   b[j-1]
    AR, BR = fit(j + 1, j + 2)                          # right: b[j+1], b[j+2]

    # ---- step 3: redo the panel [a, c] that contains b_s ------------------------------
    i = 2 * (j // 2)                                    # first point of that panel (even index)
    a, c = b[i], b[i + 2]                               # panel edges, a < b_s < c
    f = [C[i + n] * w(b[i + n]) for n in range(3)]      # integrand at the panel's 3 points
    V = V - hs / 3 * (f[0] + 4 * f[1] + f[2])           # remove Simpson's (wrong) estimate

    w_s = w(b_s)                                        # w at the edge (x = 0)
    V = V + _log_integral(AL, BL, w_s, (w(a) - w_s) / (b_s - a), b_s - a)   # [a, b_s]
    V = V + _log_integral(AR, BR, w_s, (w(c) - w_s) / (c - b_s), c - b_s)   # [b_s, c]
    return V


def vis_contrast(b_rad, C, k, res=0.0, b_sing=None):
    """
    Signed visibility of C(b) with one Richardson step and a numerical error floor.

    Why it is needed
    ----------------
    One Simpson evaluation gives a number but no idea how accurate it is.
    Integrating on three grids (steps h, 2h, 4h) gives both a better value and
    an error estimate from how much the answer changes with the step:
        V_h, V_2h, V_4h = integrals on b, b[::2], b[::4]
        R_h  = V_h  + (V_h  - V_2h) / 15        Richardson: cancels Simpson's h^4 error
        R_2h = V_2h + (V_2h - V_4h) / 15
        V    = R_h
    With b_sing = b_ph (radians) each of the three integrals uses _simpson_log,
    so the photon-ring panel is exact on every grid. Without it (b_sing=None),
    plain hankel0 is used, for a smooth integrand (e.g. a blurred image).

    Error floor
    -----------
        b_sing None : |R_h - R_2h| / 63                     (smooth: Simpson error ~ h^4)
        b_sing given: max(3 |V_h - V_2h|, |V_2h - V_4h|)    (the log panel converges
                      irregularly, so /63 would be too optimistic; in tests on
                      several profiles and grids this was never below the true error,
                      typically ~10x above it: a safe upper bound)

    Convergence check
    -----------------
    If the error is c h^p, then ratio = (V_2h - V_4h) / (V_h - V_2h) = 2^p.
      ~16      smooth integrand, Richardson fully effective (p = 4)
      ~3-5     with the photon-ring panel (expected here; accuracy still ~1e-5)
      ~2       something non-smooth that is NOT handled (p = 1): investigate

    Parameters
    ----------
    b_rad : ndarray   uniform grid (radians) starting at b = 0
    C : ndarray       (tapered) intensity on b_rad (finite)
    k : ndarray       baselines (λ)
    res : float       blur FWHM (μas) for hankel0; 0 = intrinsic image
                      (must be 0 when b_sing is given)
    b_sing : float    photon-ring edge (radians), or None for a smooth integrand

    Returns
    -------
    V : ndarray       Richardson-corrected signed visibility on k
    V_err : ndarray   numerical error floor on V
    ratio : ndarray   convergence ratio on k (noisy once V is converged to round-off)
    """
    b_rad, C = np.asarray(b_rad, float), np.asarray(C, float)
    # b[::2] and b[::4] must both end on the last point with an even number of
    # steps -> keep 8n + 1 points. Any dropped outer points lie beyond the taper
    # edge b1, where C = 0, so nothing is lost.
    n = 8 * ((len(b_rad) - 1) // 8) + 1
    b_rad, C = b_rad[:n], C[:n]

    if b_sing is not None and res:
        raise ValueError("blur (res > 0) is not supported together with b_sing")

    def three_grids(kk):
        """Simpson on steps h, 2h, 4h for the baselines kk."""
        if b_sing is None:                                     # smooth integrand: plain Simpson
            return (hankel0(b_rad, C, kk, res), hankel0(b_rad[::2], C[::2], kk, res),
                    hankel0(b_rad[::4], C[::4], kk, res))
        return (_simpson_log(b_rad, C, kk, b_sing),             # photon-ring edge treated exactly
                _simpson_log(b_rad[::2], C[::2], kk, b_sing),
                _simpson_log(b_rad[::4], C[::4], kk, b_sing))

    # Baselines are independent, so they are done in chunks of K_CHUNK: the
    # integrand array (b points x baselines) then stays small however fine k is.
    k = np.atleast_1d(np.asarray(k, float))
    parts = [three_grids(k[i:i + K_CHUNK]) for i in range(0, k.size, K_CHUNK)]
    V_h, V_2h, V_4h = (np.concatenate([p_[j] for p_ in parts]) for j in range(3))

    # one Richardson step on each pair of grids
    R_h = V_h + (V_h - V_2h) / 15.0
    R_2h = V_2h + (V_2h - V_4h) / 15.0
    if b_sing is None:
        V_err = np.abs(R_h - R_2h) / 63.0
    else:
        V_err = np.maximum(3.0 * np.abs(V_h - V_2h), np.abs(V_2h - V_4h))

    # convergence ratio; 0/0 can occur where V_h = V_2h exactly -> inf/nan, no warning
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (V_2h - V_4h) / (V_h - V_2h)
    return R_h, V_err, ratio


def sweep_pairs(b0s, b1s, b_sch, I_sch, I_jmn1, k):
    """
    Visibilities of both models for every taper pair on one size curve.

    Why it is needed
    ----------------
    The observed size fixes a whole curve of allowed tapers (b0, b1), not one.
    Every result in the paper must hold for all of them, so both images are
    transformed for every pair; taper_bands then reduces this to bands.

    For each pair (b0, b1):
      1. build the taper T(b; b0, b1) (1 inside b0, cosine roll-off, 0 beyond b1);
      2. multiply BOTH images by the same taper, in the image plane;
      3. Hankel-transform each with vis_contrast (no blur, no normalization),
         with the photon-ring edge b_ph treated exactly (b_sing).
    Then normalize each visibility by its own V(0) to get the amplitudes, and form
    the difference D and the raw difference dV.

    Parameters
    ----------
    b0s, b1s : array_like        taper pairs (M), from the (b0, b1) solutions file
    b_sch : ndarray              impact parameters (M), uniform grid from 0
    I_sch, I_jmn1 : ndarray      untapered intensities on b_sch
    k : ndarray                  baselines (λ), starting at 0 (k[0] = 0 gives V(0))

    Returns
    -------
    dict of arrays, shape (n_pairs, len(k)) unless noted
        k, b0, b1                inputs (1-D)
        Vs, Vn                   signed visibilities of Sch and JMN-1 (Richardson-corrected)
        Vs_err, Vn_err           their numerical error floors
        dV_err                   error floor on dV (sum of the two, conservative)
        ratio_sch, ratio_jmn1    convergence ratios from vis_contrast
        A_sch, A_jmn1            |V| / own V(0)   (row 1)
        D                        A_jmn1 - A_sch   (row 2)
        dV                       Vn - Vs, raw; should be the same for every pair
    """
    b_sch = np.asarray(b_sch, float)
    check_profiles(b_sch, I_sch, I_jmn1)              # stop early on a bad grid or failed ray
    b_rad = b_sch * uas_conFactor * UAS               # M -> μas -> radians
    b_s = b_ph * uas_conFactor * UAS                  # photon-ring edge in radians

    Vs, Vn, Es, En, Rs, Rn = [], [], [], [], [], []
    for b0, b1 in zip(b0s, b1s):
        taper = T(b_sch, b0, b1)                      # same taper for both models
        v, e, r = vis_contrast(b_rad, I_sch * taper, k, b_sing=b_s)
        Vs.append(v); Es.append(e); Rs.append(r)
        v, e, r = vis_contrast(b_rad, I_jmn1 * taper, k, b_sing=b_s)
        Vn.append(v); En.append(e); Rn.append(r)
    # lists of 1-D arrays -> 2-D arrays: row = pair, column = baseline
    Vs, Vn, Es, En, Rs, Rn = map(np.array, (Vs, Vn, Es, En, Rs, Rn))

    A_sch = np.abs(Vs) / Vs[:, :1]                    # divide each row by its V(0) (column 0)
    A_jmn1 = np.abs(Vn) / Vn[:, :1]
    return dict(k=np.asarray(k), b0=np.asarray(b0s), b1=np.asarray(b1s),
                Vs=Vs, Vn=Vn, Vs_err=Es, Vn_err=En, dV_err=Es + En,
                ratio_sch=Rs, ratio_jmn1=Rn,
                A_sch=A_sch, A_jmn1=A_jmn1, D=A_jmn1 - A_sch, dV=Vn - Vs)


def convergence_report(sweep, k_max=K_MAX, amp_min=1e-3):
    """
    Print the final numerical check for one sweep: the convergence ratio of
    vis_contrast and the relative error floor, for both models.

    Why it is needed
    ----------------
    vis_contrast returns an error and a ratio at every pair and baseline;
    this condenses them into two numbers per model that you can read once
    per run and quote ("numerical error below X").

    Which entries are used: baselines 0 < k <= k_max where |V|/V(0) > amp_min,
    for every taper pair (near a null |V| -> 0, so an error relative to |V| is
    meaningless there). The ratio is summarised by the median of |ratio| over
    those entries; its sign can flip from baseline to baseline, only its size
    matters. The implied order is p = log2(ratio).

    Reading it
    ----------
    ratio ~3-5 (p ~ 1.5-2.3)  expected: the photon-ring panel slows convergence a
                              little; the error floor is then the conservative one.
    max relative error        the number that matters: it should be well below the
                              differences you quote (e.g. <= 1e-3 for D ~ 1e-2).
    ratio ~2 with a large error  something non-smooth that is not handled; halve
                              the grid step to confirm convergence.

    Returns
    -------
    dict {model: (median |ratio|, implied order p, max relative error)}
    """
    k = sweep["k"]
    out = {}
    for name, V, E, R in (("Schwarzschild", sweep["Vs"], sweep["Vs_err"], sweep["ratio_sch"]),
                          ("JMN-1", sweep["Vn"], sweep["Vn_err"], sweep["ratio_jmn1"])):
        n_nan = int(np.sum(~np.isfinite(V)))
        if n_nan:                                             # NaN intensity -> NaN visibility
            print(f"{name:13s}: {n_nan} of {V.size} visibilities are NaN/inf -> check the "
                  f"intensity for non-finite values")
        A = np.abs(V) / np.abs(V[:, :1])                      # normalized amplitude
        use = (k > 0) & (k <= k_max) & (A > amp_min)          # True/False, pairs x baselines
        if not use.any():                                     # nothing to check
            print(f"{name:13s}: no usable baselines (all NaN, or |V|/V(0) <= {amp_min:g})")
            out[name] = (np.nan, np.nan, np.nan)
            continue
        r = np.nanmedian(np.abs(R[use]))                      # typical |ratio|
        p = np.log2(r) if np.isfinite(r) and r > 0 else np.nan
        rel = np.nanmax(E[use] / np.abs(V[use]))              # worst relative error
        out[name] = (r, p, rel)
        print(f"{name:13s}: |convergence ratio| (median) {r:8.2f}  -> order p = {p:4.1f}"
              f"   max relative error {rel:.1e}")
    return out


def taper_bands(sweep, rep_i):
    """
    Reduce the taper pairs to what is plotted: band edges and the bold line.

    Why it is needed
    ----------------
    sweep_pairs gives one curve per allowed taper; the figure shows their spread
    (a band) and one representative curve, and the detection criteria use the
    WORST allowed taper (D_lo), so conclusions hold for every taper.

    sweep holds one curve per taper pair (rows) at every baseline (columns). At
    each baseline this takes, over the pairs (down each column):
      lo  = minimum   -> lower edge of the shaded band
      hi  = maximum   -> upper edge of the shaded band
      rep = the starred pair's value -> bold line
    for A_sch, A_jmn1 (row 1) and |D| (row 2).

    It also returns D_lo, the GUARANTEED difference: the smallest |D| over the
    pairs, but only where D has the same sign for every pair. Where the sign
    differs between pairs, D passes through zero for some allowed taper between
    them (the allowed tapers form a continuous curve and D changes smoothly along
    it), so no difference is guaranteed there and D_lo = 0. D_lo is used for the
    windows and the required sensitivity, so they hold for every allowed taper.

    Example (3 pairs, 4 baselines):
                 L1      L2      L3      L4
        pair 1 +0.040  +0.030  +0.004  -0.020
        pair 2 +0.035  +0.032  -0.002  -0.022
        pair 3 +0.038  +0.028  +0.001  -0.025
        D_lo    0.035   0.028   0       0.020    (L3: signs differ -> 0)

    Parameters
    ----------
    sweep : dict    output of sweep_pairs
    rep_i : int     row index of the representative (starred) pair

    Returns
    -------
    dict
        "A_sch", "A_jmn1", "absD"   (lo, hi, rep) tuples of 1-D arrays over k
        "D_lo"                      1-D array over k
    """
    # band edges and bold line for the two amplitudes; .min(0)/.max(0) = over pairs
    out = {q: (sweep[q].min(0), sweep[q].max(0), sweep[q][rep_i]) for q in ("A_sch", "A_jmn1")}

    # same for |D|
    absD = np.abs(sweep["D"])
    out["absD"] = (absD.min(0), absD.max(0), absD[rep_i])

    # guaranteed difference: keep min |D| only where all pairs agree on the sign of D
    sign = np.sign(sweep["D"])                                  # +1 / -1 / 0 per entry
    same_sign = (sign.min(0) == sign.max(0)) & (sign[0] != 0)   # True where all agree (and D != 0)
    out["D_lo"] = np.where(same_sign, absD.min(0), 0.0)
    return out


def invariance_spread(sweep, b_sch, I_sch, I_jmn1):
    """
    Check that V_JMN1 - V_Sch does not depend on the taper (a number for the text).

    Why it is needed
    ----------------
    The paper's argument is that the taper only hides what lies outside the
    shadow, where the two images are identical, so the DIFFERENCE of the
    visibilities is untouched by it. This verifies that numerically and gives
    the number quoted in the text.

    Reference: the difference of the UNTAPERED images, transformed directly. Since
    the two images agree outside b_ph and the taper is 1 inside b0 (> b_ph), every
    tapered pair should give exactly this reference.

      spread = max |dV(pair) - dV(reference)| / max |dV(reference)|
      floor  = largest numerical error (pairs and reference), same scale

    spread <= floor  ->  taper-independent to numerical precision.

    Returns
    -------
    spread : float
    floor : float
    """
    b_rad = np.asarray(b_sch, float) * uas_conFactor * UAS
    dI = I_jmn1 - I_sch                            # difference image (zero beyond b_ph)
    dV_ref, dV_ref_err, _ = vis_contrast(b_rad, dI, sweep["k"], b_sing=b_ph * uas_conFactor * UAS)
    scale = np.max(np.abs(dV_ref))                              # common scale for both numbers
    spread = float(np.max(np.abs(sweep["dV"] - dV_ref)) / scale)
    floor = float(max(np.max(sweep["dV_err"]), np.max(dV_ref_err)) / scale)
    return spread, floor


# ----------------------------------------------------------------------------
# 2. Required sensitivity
# ----------------------------------------------------------------------------
#
# Noise model. Two independent noises add in quadrature on every visibility:
#     instrument noise   sigma                      (receivers, bandwidth, time, ...)
#     source noise       eps_floor * V0               (refractive scattering, variability)
#     sigma_tot^2 = sigma^2 + (eps_floor V0)^2
# Detection at baseline L:
#     Psi(L) = |D(L)| V0 / sigma_tot >= Psi_th
# Two consequences:
#     * a perfect instrument (sigma = 0) reaches at most Psi = |D| / eps_floor, so
#       detection is possible at all only where |D| > Psi_th eps_floor (source limit);
#     * eps_floor = 0 removes the source noise: instrument noise only.
#
def segments(k, mask):
    """
    Turn a True/False array over baselines into a list of contiguous ranges.

    Example: k = [1, 2, 3, 4, 5, 6], mask = [F, T, T, F, T, T]
             -> [(2, 3), (5, 6)]

    How: pad the mask with 0 at both ends; np.diff is +1 where a run of True
    starts and -1 just after it ends. Start and end indices alternate, so
    edges[::2] are the starts and edges[1::2] the (exclusive) ends.

    Returns
    -------
    list of (k_lo, k_hi), in the units of k (k_hi is the last True point)
    """
    m = np.concatenate([[0], np.asarray(mask, int), [0]])
    edges = np.flatnonzero(np.diff(m))                     # indices where the mask switches
    return [(k[a], k[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def required_sigma(D, V0, psi_th=3.0, eps_floor=0.0):
    """
    Largest INSTRUMENT error per visibility (Jy) that still gives Psi >= psi_th.

    Why it is needed
    ----------------
    This is the central number of the figure: how small the instrument error
    must be to tell the two spacetimes apart at each baseline.

    Derivation (noise model above):
        |D| V0 / sqrt(sigma^2 + (eps_floor V0)^2) >= psi_th
        sigma^2 <= (|D| V0 / psi_th)^2 - (eps_floor V0)^2
        sigma_req = V0 * sqrt( (|D| / psi_th)^2 - eps_floor^2 )
      * eps_floor = 0         ->  sigma_req = |D| V0 / psi_th   (instrument noise only)
      * |D| <= psi_th eps_floor  ->  sigma_req = 0: no instrument is good enough,
        because even sigma = 0 leaves Psi = |D| / eps_floor < psi_th.

    Parameters
    ----------
    D : ndarray        difference (fraction of total flux), e.g. D_lo
    V0 : float         zero-baseline flux (Jy)
    psi_th : float     detection threshold per visibility
    eps_floor : float    source noise as a fraction of V0 (0 = none)

    Returns
    -------
    ndarray            sigma_req (Jy), 0 where detection is impossible
    """
    D = np.abs(np.asarray(D, float))
    arg = (D / psi_th) ** 2 - eps_floor ** 2                  # > 0 only above the source limit
    return np.where(arg > 0, V0 * np.sqrt(np.clip(arg, 0.0, None)), 0.0)


def sigma_bands(bands, V0, psi_th=3.0, eps_floor=0.0):
    """
    sigma_req for the three versions of |D| from taper_bands (row 3 band + line).

      lo   from D_lo, the guaranteed difference -> the requirement that holds for
           EVERY allowed taper (the number quoted)
      hi   from the largest |D| (most favourable taper) -> upper band edge
      rep  from the starred pair                         -> bold line

    Returns
    -------
    (lo, hi, rep) : tuple of ndarrays over k (Jy)
    """
    return tuple(required_sigma(d, V0, psi_th, eps_floor)
                 for d in (bands["D_lo"], bands["absD"][1], bands["absD"][2]))


def improvement(k, sigma_obs, sigma_req, f_levels=(1, 10, 100, 1000), k_max=K_MAX):
    """
    How many times the instrument error must drop: F(L) = sigma_obs(L) / sigma_req(L).

    Why it is needed
    ----------------
    sigma_req alone says what is needed; F compares it with today's errors and
    ranks the baselines. Its minimum is the headline number ("the errors must
    drop F_min times, at best on baseline L_best").

      F <= 1      already detectable with today's errors
      F = inf     sigma_req = 0: impossible at any instrument error (source limit)
      F = NaN     sigma_obs unknown at that baseline

    Windows: an instrument f times better than today (sigma = sigma_obs / f)
    reaches Psi >= Psi_th exactly where F(L) <= f. These are listed for each f
    in f_levels (f = 1 = today).

    Parameters
    ----------
    k : ndarray            baselines (λ)
    sigma_obs : ndarray    current per-visibility error on k (Jy), NaN = unknown
    sigma_req : ndarray    required error on k (Jy), e.g. sigma_bands(...)[0]
    f_levels : tuple       improvement factors for which windows are listed
    k_max : float          largest baseline considered (λ)

    Returns
    -------
    dict
        F                 ndarray over k
        F_min, k_best     smallest F (k <= k_max) and its baseline (λ); inf / NaN if none
        windows           {f: list of (k_lo, k_hi) in λ}
        f_levels          the levels used
    """
    k = np.asarray(k)
    so, sr = np.asarray(sigma_obs, float), np.asarray(sigma_req, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(sr > 0, so / sr, np.inf)                    # inf where impossible
    F = np.where(np.isfinite(so), F, np.nan)                     # NaN where sigma_obs unknown
    use = (k <= k_max) & np.isfinite(F)
    if use.any():
        j = int(np.argmin(np.where(use, F, np.inf)))
        F_min, k_best = float(F[j]), float(k[j])
    else:
        F_min, k_best = np.inf, np.nan
    Fw = np.nan_to_num(F, nan=np.inf)                            # unknown -> not a window
    windows = {f: segments(k, (k <= k_max) & (Fw <= f)) for f in f_levels}
    return dict(F=F, F_min=F_min, k_best=k_best, windows=windows, f_levels=tuple(f_levels))


def eps_required(D, psi_th=3.0, eps_floor=0.0):
    """
    Required INSTRUMENT error as a fraction of the total flux, eps = sigma / V0.

    Same condition as required_sigma, in the units of D:
        Psi = |D| / sqrt(eps^2 + eps_floor^2) >= psi_th
        eps_req = sqrt( (|D| / psi_th)^2 - eps_floor^2 )      (0 where impossible)
    With eps_floor = 0:  eps_req = |D| / psi_th.
    """
    return required_sigma(D, 1.0, psi_th, eps_floor)               # sigma_req with V0 = 1


def eps_tradeoff(k, D_lo, psi_th=3.0, eps_floor=0.0, eps_min=1e-6, fractions=(0.5, 0.9),
                 k_max=K_MAX, n=300):
    """
    How the detection window grows as the instrument error eps is lowered.

    Why it is needed
    ----------------
    There is no single eps_req: a smaller eps opens more baselines. This gives
    the whole trade-off so a requirement can be chosen by a stated rule.

    Window for a given eps:  {L : eps_req(L) >= eps}  (eps_req from eps_required)
    Its total width W(eps) (λ) grows as eps drops and saturates once eps is below
    the whole eps_req(L) curve (only baselines with D_lo = 0 stay closed).

    Characteristic values
    ---------------------
    eps_1        = max eps_req(L)    first window opens (single best baseline):
                                     the absolute minimum requirement
    W_best       = W(eps_min)        widest window any instrument can reach
                                     (eps_min = 1e-6: assumed instrument limit)
    eps_f        largest eps with W(eps) >= f * W_best, for f in fractions:
                 the error needed to get a fraction f of the best possible window
                 (computed exactly from the sorted eps_req values, not from the eps grid)
    W_inf        = W(0)              all baselines where detection is possible at all

    Parameters
    ----------
    k : ndarray          baselines (λ), uniform
    D_lo : ndarray       guaranteed difference over k (taper_bands)
    psi_th, eps_floor      as in required_sigma (eps_floor = 0: instrument noise only)
    eps_min : float      smallest achievable instrument error
    fractions : tuple    window fractions f for eps_f
    k_max : float        largest baseline considered (λ)
    n : int              number of eps values

    Returns
    -------
    dict  eps, W (arrays); eps_1, eps_min, W_best, W_inf; eps_f {f: eps};
          windows {name: list of (k_lo, k_hi)} at eps_1, each eps_f and eps_min;
          eps_req (array over k)
    """
    k, D_lo = np.asarray(k), np.asarray(D_lo)
    use = k <= k_max
    dk = k[1] - k[0]
    e_req = np.where(use, eps_required(D_lo, psi_th, eps_floor), 0.0)   # eps_req(L)
    width = lambda e: np.sum(e_req >= e) * dk if e > 0 else np.sum(e_req > 0) * dk
    eps_1 = float(e_req.max())
    out = dict(eps_req=e_req, eps_1=eps_1, eps_min=eps_min, W_inf=width(0.0), dk=dk)
    if eps_1 <= eps_min:                                       # no window at any achievable eps
        out.update(eps=np.array([]), W=np.array([]), W_best=0.0, eps_f={}, windows={})
        return out
    eps = np.logspace(np.log10(eps_min), np.log10(eps_1) + 0.3, n)
    W = np.array([width(e) for e in eps])
    W_best = width(eps_min)
    # eps_f, exactly. A baseline L is in the window at eps if eps <= eps_req(L), so
    # W(eps) only changes when eps crosses one of the eps_req(L) values. Sort the
    # reachable values (eps_req >= eps_min, N of them) from largest to smallest:
    # the window at the n-th value contains exactly the first n baselines. The
    # largest eps whose window holds at least a fraction f of W_best (= N points)
    # is therefore the value at position n_f = ceil(f N). No eps grid is involved;
    # the eps grid above is only for drawing the W(eps) curve.
    reach = np.sort(e_req[e_req >= eps_min])[::-1]             # descending
    eps_f = {}
    for f in fractions:
        n_f = max(int(np.ceil(f * reach.size - 1e-9)), 1)      # number of baselines needed
        eps_f[f] = float(reach[n_f - 1])
    win = lambda e: segments(k, e_req >= e)
    windows = {"eps_1": win(eps_1), "eps_min": win(eps_min)}
    windows.update({f"eps_{int(100*f)}": win(e) for f, e in eps_f.items()})
    out.update(eps=eps, W=W, W_best=W_best, eps_f=eps_f, windows=windows)
    return out


def print_tradeoff(label, tr, V0):
    """Print the eps trade-off for the text (eps and sigma = eps V0)."""
    fmt = lambda w: ", ".join(f"{a/1e9:.2f}-{b/1e9:.2f}" for a, b in w) or "none"
    print(f"--- eps trade-off ({label}) ---   eps = sigma / V0, sigma for V0 = {V0:g} Jy")
    if not tr["windows"]:
        print(f"no window for eps >= {tr['eps_min']:g} (largest eps_req = {tr['eps_1']:.2e})")
        return
    rows = [("first window (eps_1)", tr["eps_1"], "eps_1")]
    rows += [(f"{int(100*f)}% of best window", e, f"eps_{int(100*f)}") for f, e in tr["eps_f"].items()]
    rows += [("best (eps_min)", tr["eps_min"], "eps_min")]
    for name, e, key in rows:
        W = sum(b - a + tr["dk"] for a, b in tr["windows"][key])  # width (λ), counted as in W(eps)
        print(f"{name:22s}: eps = {e:.2e}  (sigma = {e*V0*1e3:.3g} mJy)  "
              f"W = {W/1e9:.2f} Gλ: {fmt(tr['windows'][key])} Gλ")
    print(f"{'widest possible (eps=0)':22s}: {tr['W_inf']/1e9:.2f} Gλ in total "
          f"(best reachable: {tr['W_best']/1e9:.2f} Gλ)")


def plot_tradeoff(panels, path="eps_tradeoff.pdf", k_plot_max=10.0):
    """
    Two-row figure, one column per source size.

    Top     eps_req(L): for any instrument error eps (horizontal line), the window
            is where the curve lies above the line. Lines at eps_1, eps_f, eps_min.
    Bottom  W(eps): total window width against eps; eps < eps_min hatched
            (beyond the assumed instrument limit).

    panels : list of dict with keys title, k, tr (from eps_tradeoff)
    """
    plt = set_style()
    n = len(panels)
    fig, ax = plt.subplots(2, n, squeeze=False, figsize=(3.4 * n, 5.0),
                           gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    for j, p in enumerate(panels):
        tr, x = p["tr"], p["k"] / 1e9
        marks = [(tr["eps_1"], ":", r"$\epsilon_1$")]
        styles = ["--", (0, (6, 2, 1, 2)), (0, (2, 1))]          # one line style per fraction
        marks += [(e, styles[i % 3], rf"$\epsilon_{{{int(100*f)}}}$")
                  for i, (f, e) in enumerate(tr["eps_f"].items())]
        marks += [(tr["eps_min"], "-", r"$\epsilon_{\min}$")]           # solid: differs from eps_90

        a = ax[0, j]
        a.plot(x, np.where(tr["eps_req"] > 0, tr["eps_req"], np.nan), color=COL_INK, lw=1.3)
        for e, ls, lab in marks:
            a.axhline(e, color=COL_JMN1, ls=ls, lw=0.8, label=lab)
        a.set_yscale("log")
        # bottom: below the lowest point of the eps_req curve and of every marked level
        a.set_ylim(_log_bottom(tr["eps_req"], [e for e, _, _ in marks]), 3 * tr["eps_1"])
        a.set_xlim(0, k_plot_max)
        a.set_xlabel(r"Baseline $L$ (G$\lambda$)")
        a.set_ylabel(r"$\epsilon_{\rm req}=\sigma_{\rm req}/V_0$")
        a.set_title(p["title"], fontsize=9, pad=16)
        _panel_label(a, "(a)")
        a.legend(frameon=False, fontsize=6, ncol=len(marks), loc="lower right",   # outside, top right
                 bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)

        b = ax[1, j]
        if tr["W"].size:
            b.plot(tr["eps"], tr["W"] / 1e9, color=COL_INK, lw=1.3)
            for e, ls, lab in marks:
                b.axvline(e, color=COL_JMN1, ls=ls, lw=0.8)
            b.axvspan(tr["eps"][0] / 3, tr["eps_min"], color="0.85", hatch="///", lw=0)
            b.set_xlim(tr["eps_min"] / 3, tr["eps"][-1])
        b.set_xscale("log")
        b.set_ylim(0, None)                                           # linear axis from 0: nothing cut off
        b.set_xlabel(r"instrument error $\epsilon=\sigma/V_0$")
        b.set_ylabel(r"window width $\mathcal{W}$ (G$\lambda$)")
        _panel_label(b, "(b)")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def print_summary(label, k, bands, sig_req, imp, V0, psi_th, eps_floor,
                  spread=None, floor=None, k_max=K_MAX):
    """
    Print the numbers quoted in the paper for one source size (ranges in Gλ).

    Lines
    -----
    checks           taper invariance of V_JMN1 - V_Sch; largest guaranteed |D|
    source limit     (eps_floor > 0) smallest |D| any instrument can detect, Psi_th eps_floor,
                     and where D_lo exceeds it
    sigma_req        largest required error and its baseline (an ideal-instrument target)
    F_min            smallest improvement over today's errors, and its baseline
    windows          baselines reached by an instrument f times better than today
    """
    fmt = lambda w: ", ".join(f"{a/1e9:.2f}-{b/1e9:.2f}" for a, b in w) or "none"
    k = np.asarray(k)
    m = k <= k_max
    print(f"=== {label} ===   (V0 = {V0:g} Jy, Psi_th = {psi_th:g}, eps_floor = {eps_floor:g})")
    if spread is not None:
        txt = f" (numerical floor {floor:.1e})" if floor is not None else ""
        print(f"V_JMN1 - V_Sch spread over tapers (relative) : {spread:.1e}{txt}")
    j = int(np.argmax(np.where(m, bands["D_lo"], -1)))
    print(f"largest guaranteed |D| (D_lo)                : {bands['D_lo'][j]:.2e} "
          f"at {k[j]/1e9:.2f} Gλ   (largest |D|, any taper: {np.max(bands['absD'][1][m]):.2e})")

    if eps_floor > 0:
        lim = psi_th * eps_floor
        print(f"source limit Psi_th * eps_floor                : {lim:.2e}  -> detectable in principle on: "
              f"{fmt(segments(k, m & (bands['D_lo'] > lim)))} Gλ")
    else:
        print("source limit                                 : none (eps_floor = 0, instrument noise only)")

    lo = sig_req[0]
    if np.any(lo[m] > 0):
        i = int(np.argmax(np.where(m, lo, -1)))
        print(f"largest sigma_req (guaranteed)               : {lo[i]*1e3:.3g} mJy at {k[i]/1e9:.2f} Gλ")
    else:
        print("largest sigma_req (guaranteed)               : 0 - no instrument can distinguish them")

    if np.isfinite(imp["F_min"]):
        b = int(np.argmin(np.abs(k - imp["k_best"])))
        print(f"F_min = sigma_obs / sigma_req                : {imp['F_min']:.3g} at "
              f"{imp['k_best']/1e9:.2f} Gλ (sigma_obs {imp['F'][b] * lo[b]*1e3:.3g} mJy, "
              f"sigma_req {lo[b]*1e3:.3g} mJy)")
    else:
        print("F_min                                        : inf - not reachable by improving sigma")
    for f in imp["f_levels"]:
        tag = "today (f = 1)" if f == 1 else f"sigma_obs / {f:g}"
        print(f"  Psi >= {psi_th:g} with {tag:16s}        : {fmt(imp['windows'][f])} Gλ")


# ----------------------------------------------------------------------------
# 3. Plotting
# ----------------------------------------------------------------------------
def set_style():
    """Serif fonts, inward ticks on all sides: journal style. Returns pyplot."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
    })
    return plt


def _guides(ax):
    """Vertical guide lines: observed visibility minima (dotted), longest EHT baseline (dash-dot)."""
    for kk in OBSERVED_MINIMA:
        ax.axvline(kk / 1e9, color="0.6", ls=":", lw=0.8)
    ax.axvline(EHT_LONGEST_BASELINE / 1e9, color="0.6", ls="-.", lw=0.7)


def _shade(ax, ranges, color, alpha=1.0):
    """Shade each (k_lo, k_hi) range (λ) as a vertical band behind everything else."""
    for a, b in ranges:
        ax.axvspan(a / 1e9, b / 1e9, color=color, alpha=alpha, lw=0, zorder=0)


def _panel_label(ax, text):
    """Panel label, e.g. '(a)', OUTSIDE the axes at the top left: it never covers data."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)


def _log_bottom(*curves, margin=2.0):
    """
    Lower y-limit for a log axis so that NO plotted line is cut off: the smallest
    positive, finite value of all given curves, divided by margin (some space below).
    Exact zeros (e.g. a band edge where tapers disagree on the sign of D) cannot be
    shown on a log axis and are ignored; NaN (no data) is ignored too.
    """
    vals = np.concatenate([np.ravel(np.asarray(c, float)) for c in curves])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return vals.min() / margin if vals.size else None


def draw_amplitudes(ax, x, bands):
    """Row 1: |V|/V(0) of Sch (solid) and JMN-1 (dashed); band over tapers, bold = starred pair."""
    for key, col, ls, lab in (("A_sch", COL_SCH, "-", "Schwarzschild"),
                              ("A_jmn1", COL_JMN1, "--", "JMN-1")):
        lo, hi, rep = bands[key]
        ax.fill_between(x, lo, hi, color=col, alpha=0.25, lw=0)     # spread over tapers
        ax.plot(x, rep, color=col, ls=ls, lw=1.4, label=lab)        # starred pair
    ax.set_yscale("log")
    # bottom: below the deepest point of either bold line (nulls are not cut off)
    ax.set_ylim(_log_bottom(bands["A_sch"][2], bands["A_jmn1"][2]), 1.5)
    ax.set_ylabel(r"$|\mathcal{V}|/\mathcal{V}(0)$")
    _guides(ax)


def draw_difference(ax, x, bands, sigma_obs, V0, psi_th, eps_50, eps_90, eps_floor, sigma_band=None):
    """
    Row 2: |D(L)| and the detection thresholds, all in units of the total flux.

    A difference is detected at baseline L where |D| lies ABOVE a threshold line
    Psi_th * (noise):
      Psi_th eps_obs(L)   today's threshold, eps_obs = sigma_obs / V0 (curve); with
                          sigma_band = (sigma_lo, sigma_hi) its 95% band is shaded around it
      Psi_th eps_50       instrument that opens 50% of the widest window (dashed)
      Psi_th eps_90       instrument that opens 90% of the widest window (dotted)
      Psi_th eps_floor      source-noise limit: no instrument detects |D| below it
    Shading: the windows (D_lo >= Psi_th eps) at eps_90 (light) and eps_50 (dark).
    The band is the spread of |D| over tapers; the bold line is the starred pair.
    """
    lo, hi, rep = bands["absD"]
    k = x * 1e9                                                     # Gλ -> λ for segments / _shade
    for e, col in ((eps_90, WINDOW_SHADES[1]), (eps_50, WINDOW_SHADES[3])):
        if np.isfinite(e) and e > 0:
            _shade(ax, segments(k, bands["D_lo"] >= psi_th * e), col)
    ax.fill_between(x, np.maximum(lo, 1e-12), hi, color=COL_INK, alpha=0.2, lw=0)
    ax.plot(x, rep, color=COL_INK, lw=1.3, label=r"$|\mathcal{D}|$")
    obs_lo = obs_hi = None
    if sigma_band is not None:                                      # GP 95% band of today's errors
        obs_lo, obs_hi = (psi_th * np.asarray(s_, float) / V0 for s_ in sigma_band)
        ax.fill_between(x, obs_lo, obs_hi, color=COL_OBS, alpha=0.35, lw=0,
                        label=r"95% band of $\Psi_{\rm th}\epsilon_{\rm obs}$")
    ax.plot(x, psi_th * np.asarray(sigma_obs) / V0, color=COL_OBS, lw=1.0,
            label=r"$\Psi_{\rm th}\epsilon_{\rm obs}$ (today)")
    if np.isfinite(eps_50):
        ax.axhline(psi_th * eps_50, color="#4F6D8F", ls="--", lw=0.9, label=r"$\Psi_{\rm th}\epsilon_{50}$")
    if np.isfinite(eps_90):
        ax.axhline(psi_th * eps_90, color="#4F6D8F", ls=":", lw=0.9, label=r"$\Psi_{\rm th}\epsilon_{90}$")
    if eps_floor > 0:
        ax.axhline(psi_th * eps_floor, color=COL_JMN1, lw=1.0,
                   label=r"refractive floor $\Psi_{\rm th}\epsilon_{\rm floor}$")

    # y range: top 3x above the highest line; bottom below the lowest point of every
    # line (bold |D|, today's curve, threshold levels) and of the band's lower edge, so
    # nothing is cut off. The band's UPPER edge is not used for the top: in the no-data
    # gaps it rises far above the data (e.g. ~170 mJy near 2 Gλ) and would squeeze
    # the |D| curves; there the band simply runs off the top of the panel.
    obs = psi_th * np.asarray(sigma_obs) / V0
    levels = [psi_th * v for v in (eps_50, eps_90, eps_floor) if np.isfinite(v) and v > 0]
    top = 3 * np.nanmax(np.concatenate([np.ravel(hi), np.ravel(obs), levels]))
    lows = [rep, obs, levels] + ([obs_lo] if obs_lo is not None else [])
    ax.set_yscale("log")
    ax.set_ylim(_log_bottom(*lows), top)
    ax.set_ylabel(r"$|\mathcal{D}|$")
    # legend OUTSIDE, below the x-axis label: it can never cover a plotted feature
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    _guides(ax)


def make_figure(panels, path="bh_ns_visibility.pdf", k_plot_max=10.0):
    """
    Build the figure: 2 rows, one column per panel dict.

      (a) |V|/V(0) of both spacetimes (band over tapers, bold = starred pair)
      (b) |D| with the detection thresholds and windows (draw_difference)

    Parameters
    ----------
    panels : list of dict
        One dict per column with keys: title, k, bands, sigma_obs, V0, psi_th,
        eps_50, eps_90, eps_floor (eps_50 / eps_90 from eps_tradeoff; eps_floor only
        for the source-limit line, 0 = no line); optional sigma_band = (sigma_lo,
        sigma_hi), the 95% band of sigma_obs (omitted or None = no band).
    path : str
        Output PDF; a 300 dpi PNG is saved alongside.
    k_plot_max : float
        Largest baseline shown on the x-axis (Gλ).
    """
    plt = set_style()
    n = len(panels)
    fig, ax = plt.subplots(2, n, squeeze=False, figsize=(3.4 * n, 5.6),
                           gridspec_kw={"hspace": 0.42, "wspace": 0.3})
    for j, p in enumerate(panels):
        x = p["k"] / 1e9                                              # λ -> Gλ for plotting
        draw_amplitudes(ax[0, j], x, p["bands"])
        draw_difference(ax[1, j], x, p["bands"], p["sigma_obs"], p["V0"], p["psi_th"],
                        p["eps_50"], p["eps_90"], p["eps_floor"], p.get("sigma_band"))
        ax[0, j].set_title(p["title"], fontsize=9, pad=12)            # above the '(a)' label
        for r, lab in ((0, "(a)"), (1, "(b)")):
            ax[r, j].set_xlim(0, k_plot_max)
            ax[r, j].set_xlabel(r"Baseline $L$ (G$\lambda$)")
            _panel_label(ax[r, j], lab)                               # outside, top left
        # (a) legend INSIDE the plot (saves space), lower left: that corner is always
        # empty, because both amplitudes stay near 1 at short baselines (up to the
        # first null at ~2.5-3 Gλ)
        ax[0, j].legend(frameon=False, fontsize=6, loc="lower left")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path