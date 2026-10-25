import astropy.units as u
from matplotlib.ticker import MultipleLocator, ScalarFormatter, AutoMinorLocator
from matplotlib.colors import LogNorm
from scipy.fft import rfft, rfftfreq
# from skimage.filters import window
import seaborn as sns
import multiprocessing
import os

# import importlib
# from einsteinpy.rays import shadow 
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

# # importlib.reload(Shadow)
from physics_module.shadow import Shadow  
from physics_module.shadow_jx import Shadow_jx 
from pathlib import Path
from physics_module.shadow_plotter import ShadowPlotter  # re-import to update the class definition
from physics_module.shadow_jmn1 import Shadow_JMN1 
from physics_module.shadow_jmn1_jx import Shadow_JMN1_jx

# from plotting.shadow import ShadowPlotter
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
import multiprocessing as mp
from astropy.constants import G, c , M_sun
import matplotlib.style as style
from cycler import cycler
from scipy.special import j0
from scipy.integrate import simpson
from scipy.ndimage import shift
from scipy.signal import argrelextrema
from parameters import *

## =============================x=====================================================x=====================
style.use('default')
plt.rcParams['axes.prop_cycle'] = cycler(
    color=[
        # "#121953",
        "black",
        "#D55E00",
        "#560DAA",
        "#0D6915",
        "#B13479",
        # "green",
        "#146A9B",
        # "#F0E442",
        "#072A6B"
    ],
    linestyle=[
            "-",                     # 1. Solid (Black - great for a reference line)
            "--",                    # 2. Dashed
            (0, (2, 1.5)),           # 3. Densely dotted 
            "-.",                    # 4. Dash-dot
            (0, (5, 1)),             # 5. Densely dashed
            (0, (3, 1, 1, 1)),       # 6. Densely dash-dotted
            (0, (3, 1.5, 1, 1.5, 1, 1.5)) # 7. Dash-dot-dot (Custom for the 7th line)
        ],
    linewidth=[2.5, 2.0, 2.5, 2.0, 2.0, 1.5, 2.0], 
    alpha=[1.0, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0]
)

## ==============================================================================
## Shared Parameters (actively sourced from parameters.txt via parameters.py)
## ==============================================================================
# gamma, obs_dist, nxy, eht_res, m0, R, obs_dist_gu_sgrA, obs_dist_gu_m87, uas_conFactor, nSlots
# are loaded from parameters.txt via `from parameters import *`
obs_dist = obs_dist_sgrA # type: ignore
b_ph = np.sqrt(27.0)                       # photon-ring edge b_ph (M): images differ only inside it
## =============================x=====================================================x=====================


def visibility_transformer(inp_array, l = 50):
    """
    Compute 2D interferometric visibility (complex Fourier transform) from an image array.

    Centers the intensity distribution using its intensity-weighted centroid,
    scales the spatial dimensions to angular units (radians), and computes the 2D FFT
    to obtain visibility amplitude, visibility phase, spatial frequency extents, and image extents.

    Parameters
    ----------
    inp_array : numpy.ndarray
        2D intensity distribution array of the shadow/emission image.
    l : float, optional
        Half-width of the image extent in gravitational units (GM/c^2). Default is 50.

    Returns
    -------
    fft_mag : numpy.ndarray
        2D array of visibility amplitudes (FFT magnitude), centered at zero frequency.
    fft_phase : numpy.ndarray
        2D array of visibility phases in radians (range [-pi, pi]).
    extent_fft : list of float
        Fourier-plane extent [fx_min, fx_max, fy_min, fy_max] in Gigalambda (Gλ).
    extent_img : list of float
        Image-plane angular extent [-L/2, L/2, -L/2, L/2] in radians.
    delta_u : float
        Spatial frequency sampling resolution along the u-axis in Gigalambda (Gλ).
    """
    ## Input array is 10k by 10k size
    ## 'l' parameter represents half image extent in GM/c2, which is converted to radian and stored as L

    I = inp_array
    
    y,x = np.indices(I.shape)

    x0 = np.sum(x*I)/np.sum(I)
    y0 = np.sum(y*I)/np.sum(I)

    dx = I.shape[1]/2 - x0
    dy = I.shape[0]/2 - y0

    # --------------------------------------------------
    # Image-plane extent (physical space)
    # --------------------------------------------------
    L = 2*l * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180)  # image spans -6 to +6 
    extent_img = [-L/2, L/2, -L/2, L/2]

    I_shift = shift(I,(0.999*dy,0.999*dx), mode = 'nearest', order = 3)

    ## Calculating FFT phase and magnitude
    fft = np.fft.fft2(np.fft.ifftshift(I_shift))
    fft_sch_shifted = np.fft.fftshift(fft)
    fft_mag = np.abs(fft_sch_shifted)
    fft_phase = np.angle(fft_sch_shifted)
    fft_phase_mod = np.mod(fft_phase, 2*np.pi) * 180/np.pi

    # --------------------------------------------------
    # Fourier-plane extent (spatial frequency)
    # --------------------------------------------------
    ny, nx = I_shift.shape
    dx = L / nx
    dy = L / ny

    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    extent_fft = [fx[0]/1e9, fx[-1]/1e9, fy[0]/1e9, fy[-1]/1e9]

    delta_u = (fx[1] - fx[0])/1e9

    return fft_mag, fft_phase, extent_fft, extent_img, delta_u

def T(b,b0,b1):
    """
    Smooth cosine tapering window function for emission truncation.

    Smoothly truncates the intensity profile beyond impact parameter b0 up to b1
    using a raised cosine transition to suppress edge truncation ringing in Fourier transforms:
    - T(b) = 1 for b < b0
    - T(b) = 0.5 * (1 + cos(pi * (b - b0) / (b1 - b0))) for b0 <= b < b1
    - T(b) = 0 for b >= b1

    Parameters
    ----------
    b : float or numpy.ndarray
        Impact parameter(s) in gravitational units (GM/c^2).
    b0 : float
        Inner boundary of the tapering transition zone (GM/c^2), where T(b) = 1.
    b1 : float
        Outer cutoff boundary of the tapering transition zone (GM/c^2), where T(b) becomes 0.

    Returns
    -------
    t : float or numpy.ndarray
        Taper window weight factor(s) in the range [0.0, 1.0].
    """
    t = np.zeros_like(b, dtype=float)
    t[b < b0] = 1
    mask  = (b >= b0) & (b < b1)
    t[mask] = 0.5 * ( 1 + np.cos(np.pi * ( (b[mask]-b0)/(b1-b0)  ) ) )
    return t

def hankel0(b, I, k_vals, res):
    """
    Compute zeroth-order Hankel transform with Gaussian beam blurring.

    For an axisymmetric brightness distribution I(b), the 2D Fourier transform reduces
    to a 1D zeroth-order Hankel transform:
        V(k) = 2*pi * integral(I(b) * J_0(2*pi * k * b) * b, db) * exp(-(2*pi*k*sigma)^2 / 2)
    where J_0 is the zeroth-order Bessel function of the first kind, and the Gaussian
    blur factor accounts for convolution with an instrumental beam of specified FWHM.

    Parameters
    ----------
    b : numpy.ndarray
        Radial impact parameter (angular distance from center) in radians.
    I : numpy.ndarray
        Radial intensity profile or intensity contrast corresponding to b.
    k_vals : numpy.ndarray or list of float
        Interferometric spatial frequencies (baseline lengths / wavelength) in cycles/radian (λ^-1).
    res : float
        Instrumental angular resolution (FWHM) in microarcseconds (μas).

    Returns
    -------
    V : numpy.ndarray
        Visibility profile evaluated at each spatial frequency in k_vals.
    """
    V = []
    fwhm_rad = res * 1e-6 * (np.pi /180) * (1/3600) 
    sigma = fwhm_rad / (2*np.sqrt(2*np.log(2)))
    for k in k_vals:
        integrand = I * j0(2*np.pi * k * b) * b

        blur_factor = np.exp(-(2*np.pi*k*sigma)**2 / 2)
        V.append(2*np.pi * simpson(integrand, b) * blur_factor)
    return np.array(V)

def theta_eq(b_lims, b_raw, I_raw, u=1.0e9, blur_fwhm_uas=0.0):
    """
    Equivalent circular-Gaussian FWHM (μas) of the tapered, circularly symmetric
    image, measured as in EHT Paper II (Eq. 8):

        theta = 2 sqrt(ln 2) / (pi u) * sqrt( ln( V(0) / |V(u)| ) )

    The taper is applied here, once: I = I_raw * T(b_raw; b0, b1).

    Parameters
    ----------
    b_lims : tuple of float
        (b0, b1) in gravitational units (GM/c^2): taper start and end.
    b_raw : numpy.ndarray
        Impact parameters in gravitational units (GM/c^2), increasing, starting
        at/near 0 and extending past b1. Converted to radians internally with
        uas_conFactor (μas per M).
    I_raw : numpy.ndarray
        UNtapered intensity at b_raw (any normalisation; I >= 0).
    u : float, optional
        Baseline in wavelengths (λ) at which the size is measured.
        Default 1e9 (1 Gλ, a typical SMT–LMT baseline, as in Paper II).
    blur_fwhm_uas : float, optional
        Gaussian blur FWHM in μas. 0 (default) gives the intrinsic size; use the
        interstellar scattering-kernel FWHM to compare with Paper II's on-sky
        sizes. Do NOT use the EHT restoring beam.

    Returns
    -------
    float
        Equivalent Gaussian FWHM in μas.

    Raises
    ------
    ValueError
        If V(0) <= 0 (negative intensity or decreasing b), or if
        V(0)/|V(u)| <= 1 (source unresolved at u).
    """
    UAS = np.pi / 180 / 3600 / 1e6
    b = np.asarray(b_raw, float) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180)
    I = np.asarray(I_raw, float) * T(b_raw, b_lims[0], b_lims[1])

    V = hankel0(b, I, [0.0, u], blur_fwhm_uas)

    if V[0] <= 0:
        raise ValueError(f"V(0) = {V[0]:.3e} <= 0: check that I >= 0 and b is increasing")
    
    ratio = V[0] / abs(V[1])

    if ratio <= 1.0:
        raise ValueError(f"V[0]/|V[{u/1e9:.1e} Gλ]| = {ratio:.3f} <= 1: source unresolved at u = {u/1e9:.1e} Gλ")
    
    theta = 2 * np.sqrt(np.log(2)) / (np.pi * u) * np.sqrt(np.log(ratio))

    return theta / UAS          # μas

def grid_with_midpoint(b_mid, b_end, h_target=0.002):
    """
    Uniform impact-parameter grid (M) from 0 with b_mid exactly halfway
    between two grid points.

    Why: the images jump and have a logarithmic spike at the photon-ring edge
    b_ph, where I(b_ph) itself is infinite. Placing b_ph halfway between grid
    points means
      * the ray tracer never samples b = b_ph, so the profile has no inf;
      * the nearest points sit at b_ph - h/2 and b_ph + h/2, symmetric and as
        close as possible, which gives the best log fits A + B ln|b - b_ph|
        on each side for the exact panel correction in vis_contrast.
    vis_contrast handles b_ph inside any Simpson panel (on the h, 2h and 4h
    grids), so no further condition on where b_ph falls is needed.
    Simpson + Richardson needs an even number of steps on b, b[::2] and b[::4],
    so the total number of steps is a multiple of 8 (8n + 1 points).

    Parameters
    ----------
    b_mid : float     value that must lie halfway between two grid points (M), e.g. b_ph
    b_end : float     the grid reaches at least this value (M)
    h_target : float  wanted step size (M); the actual step differs from it slightly

    Returns
    -------
    ndarray           b = 0, h, 2h, ... with b_mid = (m + 1/2) h for an integer m;
                      8n + 1 points in total
    """
    m = max(int(round(b_mid / h_target - 0.5)), 0)   # b_mid lies between point m and m+1
    h = b_mid / (m + 0.5)                             # exact step: b_mid = (m + 1/2) h
    n_steps = int(np.ceil(b_end / h))                 # steps needed to reach b_end
    n_steps += (-n_steps) % 8                         # round up to a multiple of 8
    return np.arange(n_steps + 1) * h                 # 0, h, 2h, ..., n_steps*h


def minima_locator(A):
    """
    Locate local minima in a 1D profile (e.g., visibility amplitude nulls).

    Parameters
    ----------
    A : array_like
        1D array of values (e.g., normalized visibility amplitudes).

    Returns
    -------
    minima_indices : numpy.ndarray
        Array of local minima index positions scaled by 1e-3 (index / 1000).
    minima_values : numpy.ndarray
        Values of array A at the detected local minima.
    """
    arr = np.array(A)
    minima_indices = argrelextrema(arr, np.less)[0]
    minima_values = arr[minima_indices]
    return np.array(minima_indices/1e3), np.array(minima_values)

def phase_hankel(V_fft):
    """
    Compute visibility phase angle from complex visibility values.

    Parameters
    ----------
    V_fft : array_like or complex
        Complex visibility values from a Hankel transform or FFT.

    Returns
    -------
    hankel_phase : numpy.ndarray or float
        Visibility phase angle(s) in radians in the range [-pi, pi].
    """
    hankel_phase = np.angle(V_fft)
    return hankel_phase

r0 = 6.3
r1 = 6.4

k_val = np.linspace(0e9, 10e9, 10000)
### Intensity profiles plots
def compute_intensity(dist, obs_dist_gu, r_cut, em, r0, r1):
    """
    Compute ray-traced shadow intensity for a Schwarzschild black hole.

    Helper worker function designed for parallel execution with multiprocessing.Pool.
    Instantiates a local Shadow object and evaluates the ray-traced intensity for a single
    impact parameter.

    Parameters
    ----------
    dist : float
        Impact parameter b in gravitational units (GM/c^2).
    obs_dist_gu : float
        Observer distance in geometrical units (GM/c^2).
    r_cut : float
        Innermost accretion boundary R_in (GM/c^2) within which emissivity is zero.
    em : int or str
        Emissivity power-law index for j_nu ∝ r^(-em).
    r0 : float
        Inner taper boundary (GM/c^2) for the emission profile.
    r1 : float
        Outer cutoff boundary (GM/c^2) for the emission profile.

    Returns
    -------
    dist : float
        The input impact parameter b in gravitational units (GM/c^2).
    intensity : float
        Total ray-traced observed intensity at impact parameter dist.
    """
    # shadow_obj = Shadow_JMN1(mass = 1*u.kg, D=obs_dist_gu, rin = 2, b = 0.0001, M0=m0)
    shadow_obj = Shadow(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, em = em, b = 0.0001)   # create local instance!
    shadow_obj.b = dist
    return dist, shadow_obj.final_intensity()

def compute_intensity_jx(dist, obs_dist_gu, r_cut, r0, r1):
    """
    Compute ray-traced shadow intensity for Schwarzschild black hole with Shadow_jx.

    Helper worker function for parallel execution with multiprocessing.Pool using
    the custom emissivity profile model Shadow_jx (e.g. j_nu ~ r^-4).

    Parameters
    ----------
    dist : float
        Impact parameter b in gravitational units (GM/c^2).
    obs_dist_gu : float
        Observer distance in geometrical units (GM/c^2).
    r_cut : float
        Innermost accretion boundary R_in (GM/c^2) within which emissivity is zero.
    r0 : float
        Inner taper boundary (GM/c^2) for the emission profile.
    r1 : float
        Outer cutoff boundary (GM/c^2) for the emission profile.

    Returns
    -------
    dist : float
        The input impact parameter b in gravitational units (GM/c^2).
    intensity : float
        Total ray-traced observed intensity at impact parameter dist.
    """
    # shadow_obj = Shadow_JMN1(mass = 1*u.kg, D=obs_dist_gu, rin = 2, b = 0.0001, M0=m0)
    shadow_obj = Shadow_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, b = 0.0001)   # create local instance!
    shadow_obj.b = dist
    return dist, shadow_obj.final_intensity()

def vis_contrast(C, b):
    """
    Signed visibility of the tapered intensity contrast C(b) = I(b) T(b) / Ic.
    Returns V (real, signed), its numerical error floor, and the raw Simpson results.
    """
    V_h  = hankel0(b,      C,      k_val, eht_res)
    V_2h = hankel0(b[::2], C[::2], k_val, eht_res)
    V_4h = hankel0(b[::4], C[::4], k_val, eht_res)

    R_h  = V_h  + (V_h  - V_2h) / 15                # Simpson + 1 Richardson step
    R_2h = V_2h + (V_2h - V_4h) / 15

    V     = R_h                                     # final integral (signed)
    V_err = np.abs(R_h - R_2h) / 63                 # numerical error floor on R_h
    return V, V_err, (V_h, V_2h, V_4h)

def intensity_profile_hankel_sch(ax,i,k, em, rlims, shadowR3 = None, figUse = False, phase_req = False):
    """
    Compute and plot Hankel visibility amplitude for a Schwarzschild black hole.

    Computes radial ray-traced intensity profiles using multiprocessing, applies the smooth
    cosine taper T(b, r0, r1), evaluates the zeroth-order Hankel transform with Richardson
    extrapolation across grid steps (h, 2h, 4h), estimates numerical error, and optionally
    plots the normalized visibility amplitude on the specified subplot axis or returns the phase.

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for Shadow_jx, or integer index for j_nu ∝ r^(-em)).
    rlims : tuple of float or list of float
        Radial limits [r0, r1] in GM/c^2 defining the transition zone of taper window T(b).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled along the row containing the maximum intensity
        of `shadowR3`. If False, a uniform radial grid is constructed. Default is False.
    phase_req : bool, optional
        If True, returns the corrected visibility phase instead of plotting. Default is False.

    Returns
    -------
    phase : numpy.ndarray
        Corrected visibility phase array (only returned when `phase_req=True`).
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid (returned when `phase_req=False`).
    sixth_order_error : numpy.ndarray
        Sixth-order error estimate from Richardson extrapolation (returned when `phase_req=False`).
    min_ind : numpy.ndarray
        Scaled indices of detected visibility minima / nulls (returned when `phase_req=False`).
    min_val : numpy.ndarray
        Normalized visibility amplitude values at detected minima (returned when `phase_req=False`).
    zero_intensity : float
        Central intensity I(b=0) prior to Hankel transformation (returned when `phase_req=False`).
    zero_contrast_vis_amp : list of float
        Unnormalized zero-baseline visibility amplitudes [V_h(0), V_2h(0)] (returned when `phase_req=False`).

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    # R = [2] # Innermost boundary within which jv = 0

    # nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
    GRID_LENGTH = 10    ### SAY DIAMETER OF YOUR CIRCULAR EMISSION REGION
    nxy = GRID_LENGTH * 500
    b_probed = np.zeros(nxy)
    pixel_length = GRID_LENGTH/nxy  ## pixel lenth is determined at time of generation

    r0 = rlims[0]
    r1 = rlims[1]

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))
    R = [2]
    for j,r_cut in enumerate(R):
        ## parallel computation of intensities
        if r_cut == 3.8:
            obs_dist_gu = obs_dist_gu_m87
        else:
            obs_dist_gu = obs_dist_gu_sgrA

        
        if em =='x':
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity_jx, [(b, obs_dist_gu, r_cut, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity, [(b, obs_dist_gu, r_cut, em, r0, r1) for b in b_probed])   

        b = np.array([x[0] for x in results]) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        # k_val = np.linspace(10e9, 20e9, 10000)
        intensity = np.array([x[1] for x in results]) * T(np.array([x[0] for x in results]), r0,r1)   ## Multiplying by T(b), where b is impact parameter in gravitational units.
        contrast = intensity/intensity[0]
        # contrast = intensity

        V, V_err, (V_h, V_2h, _) = vis_contrast(contrast, b)
        min_ind, min_val = minima_locator(np.abs(V/V[0]))

        ## Phase requirements:
        phase = np.angle(V)
        
        if phase_req:
            return phase
        
        else:
            if j == 0:
                ax[i,k].plot(k_val*1e-9, np.abs(V/V[0]), linestyle ='-.', color = 'black', label=r'Sch: $\mathrm{R}_{in}$ = ' + f'{r_cut}')
            else:   
                ax[i,k].plot(k_val*1e-9, np.abs(V/V[0]), linestyle ='-.', label=f'{r_cut}')

            ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
            ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
            ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
            ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

            if em =='x':
                ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
                ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
            else:
                ax[i,k].set_xlabel(r'Interferometric Baseline (G$\lambda$)', fontsize=14)
                ax[i,k].set_ylabel("Normalized\n Visibility Amplitude", fontsize=14)

            if em =='x':
                ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
                ax[i,k].text(0.22,0.83, r"[ $j_\nu \text{~} r^{-4}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)
            else:
                ax[i,k].text(0.89,0.95, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
                ax[i,k].text(0.94,0.91, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

            ax[i,k].legend(frameon = True,
                    fancybox = True,
                    framealpha = 1,
                    borderpad = 0.5,
                    labelspacing = 0.3,
                    handlelength = 1.5,
                    ncol = 3,
                    columnspacing = 1,
                    loc = 'upper right',
                    fontsize = 12)

            ## Previous function also returned: intensity[0], [ V_h[0], V_2h[0] ]
            return ax, V, V_err, min_ind, min_val
        
def intensity_profile_hankel_sch_opt(k_val, r0, delta, em, R ,phase_req = False):
    """
    Compute normalized Hankel visibility amplitude of Schwarzschild shadow for optimization/fitting.

    Calculates the ray-traced intensity profile over a radial grid, applies the taper window
    T(b, r0, r0 + delta), computes the Hankel transform at baselines `k_val`, applies Richardson
    extrapolation correction, and returns the normalized visibility amplitude |V(k)| / |V(0)|.

    Parameters
    ----------
    k_val : numpy.ndarray or float
        Interferometric baseline spatial frequencies in Gigalambda (Gλ).
        Scaled internally by 1e9 to cycles/radian.
    r0 : float
        Inner boundary of the emission taper in gravitational units (GM/c^2).
    delta : float
        Radial width of the emission taper transition (r1 = r0 + delta) in GM/c^2.
    em : int or str
        Emissivity model identifier ('x' for Shadow_jx, or integer index for j_nu ∝ r^(-em)).
    R : list of float
        List containing innermost emission boundary radii R_in (GM/c^2), e.g. [2].
    phase_req : bool, optional
        Flag for returning phase (reserved). Default is False.

    Returns
    -------
    norm_vis_amp : numpy.ndarray
        Normalized visibility amplitude |V(k)| / |V(0)| at the requested spatial frequencies.
    """

    # R = [2] # Innermost boundary within which jv = 0

    # nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
    GRID_LENGTH = 10    ### SAY DIAMETER OF YOUR CIRCULAR EMISSION REGION
    r1 = r0 + delta
    k_val = k_val*1e9
    nxy = GRID_LENGTH * 500
    b_probed = np.zeros(nxy)
    pixel_length = GRID_LENGTH/nxy  ## pixel lenth is determined at time of generation

    for m in range(nxy):
        b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))
    # R = [2]
    for j,r_cut in enumerate(R):
        ## parallel computation of intensities
        if r_cut == 3.8:
            obs_dist_gu = obs_dist_gu_m87
        else:
            obs_dist_gu = obs_dist_gu_sgrA

        
        if em =='x':
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity_jx, [(b, obs_dist_gu, r_cut, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity, [(b, obs_dist_gu, r_cut, em, r0, r1) for b in b_probed])   

        b = np.array([x[0] for x in results]) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        # k_val = np.linspace(10e9, 20e9, 10000)
        intensity = np.array([x[1] for x in results]) * T(np.array([x[0] for x in results]), r0,r1)
        contrast = intensity/intensity[0]
        # contrast = intensity

        ## Error analysis
        hankel_val_h = hankel0(b, contrast, k_val, eht_res) 
        hankel_val_2h = hankel0(b[::2], contrast[::2], k_val, eht_res)

        correction_term_h =  (np.abs(hankel_val_h) - np.abs(hankel_val_2h)) / 15
        contrast_vis_amp_h =  np.abs(hankel_val_h) + correction_term_h  ## This is the final integral

        return np.abs(contrast_vis_amp_h/contrast_vis_amp_h[0])       

### Intensity profiles plots
def compute_intensity_jmn1(dist, obs_dist_gu, r_cut, em, m0, r0, r1):
    """
    Compute ray-traced shadow intensity for JMN-1 naked singularity spacetime.

    Helper worker function designed for parallel execution with multiprocessing.Pool.
    Instantiates a Shadow_JMN1 object and computes final ray-traced intensity for a single
    impact parameter.

    Parameters
    ----------
    dist : float
        Impact parameter b in gravitational units (GM/c^2).
    obs_dist_gu : float
        Observer distance in geometrical units (GM/c^2).
    r_cut : float
        Innermost accretion boundary R_in (GM/c^2) within which emissivity is zero.
    em : int or str
        Emissivity power-law index for j_nu ∝ r^(-em).
    m0 : float
        JMN-1 metric matching parameter M_0 (matching boundary R_b = 2M/M_0).
    r0 : float
        Inner taper boundary (GM/c^2) for the emission model.
    r1 : float
        Outer cutoff boundary (GM/c^2) for the emission model.

    Returns
    -------
    dist : float
        The input impact parameter b in gravitational units (GM/c^2).
    intensity : float
        Total ray-traced observed intensity at impact parameter dist.
    """
    shadow_obj = Shadow_JMN1(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, em = em, b = 0.0001, M0=m0)
    # shadow_obj = Shadow(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, em = em, b = 0.0001)   # create local instance!
    shadow_obj.b = dist
    return dist, shadow_obj.final_intensity()

def compute_intensity_jmn1_jx(dist, obs_dist_gu, r_cut, m0, r0, r1):
    """
    Compute ray-traced shadow intensity for JMN-1 spacetime with Shadow_JMN1_jx.

    Helper worker function for parallel execution with multiprocessing.Pool using
    the custom emissivity profile Shadow_JMN1_jx for a naked singularity spacetime.

    Parameters
    ----------
    dist : float
        Impact parameter b in gravitational units (GM/c^2).
    obs_dist_gu : float
        Observer distance in geometrical units (GM/c^2).
    r_cut : float
        Innermost accretion boundary R_in (GM/c^2) within which emissivity is zero.
    m0 : float
        JMN-1 metric matching parameter M_0.
    r0 : float
        Inner taper boundary (GM/c^2) for the emission model.
    r1 : float
        Outer cutoff boundary (GM/c^2) for the emission model.

    Returns
    -------
    dist : float
        The input impact parameter b in gravitational units (GM/c^2).
    intensity : float
        Total ray-traced observed intensity at impact parameter dist.
    """
    shadow_obj = Shadow_JMN1_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, b = 0.0001, M0=m0)
    # shadow_obj = Shadow_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, b = 0.0001)   # create local instance!
    shadow_obj.b = dist
    return dist, shadow_obj.final_intensity()

def intensity_profile_hankel_jmn(ax,i,k, em,  rlims, shadowR3 = None, figUse = False):
    """
    Compute and plot Hankel visibility amplitude for JMN-1 naked singularity.

    Computes ray-traced radial intensity profiles for the JMN-1 naked singularity metric,
    normalizes by the reference Schwarzschild zero-baseline intensity and visibility amplitude
    to allow direct comparison, evaluates Hankel transforms with Richardson extrapolation,
    and plots the normalized visibility amplitude on the specified subplot.

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for Shadow_JMN1_jx, or integer index for j_nu ∝ r^(-em)).
    zero_baseline_intensity : float
        Reference Schwarzschild zero-baseline intensity I_Sch(0) used for intensity contrast scaling.
    zero_baseline_contrast_vis_amp : list of float or numpy.ndarray
        Reference Schwarzschild zero-baseline visibility amplitudes [V_h(0), V_2h(0)] used for
        visibility normalization.
    rlims : tuple of float or list of float
        Radial limits [r0, r1] in GM/c^2 defining the transition zone of taper window T(b).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled along the row containing the maximum intensity
        of `shadowR3`. If False, a uniform radial grid is constructed. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid.
    sixth_order_error : numpy.ndarray
        Sixth-order error estimate from Richardson extrapolation across grid resolutions.
    min_ind : numpy.ndarray
        Scaled indices of detected visibility minima / nulls.
    min_val : numpy.ndarray
        Visibility amplitude values at detected minima.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    GRID_LENGTH = 10    ### SAY DIAMETER OF YOUR CIRCULAR EMISSION REGION
    nxy = GRID_LENGTH * 500
    b_probed = np.zeros(nxy)
    pixel_length = GRID_LENGTH/nxy  ## pixel lenth is determined at time of generation

    r0 = rlims[0]
    r1 = rlims[1]

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Plotting routine
    R = [1e-3]
    for j,r_cut in enumerate(R):
        ## parallel computation of intensities
        if r_cut == 3.8:
            obs_dist_gu = obs_dist_gu_m87
        else:
            obs_dist_gu = obs_dist_gu_sgrA

        
        if em =='x':
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity_jmn1_jx, [(b,obs_dist_gu, r_cut, m0, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity_jmn1, [(b,obs_dist_gu, r_cut, em, m0, r0, r1) for b in b_probed])   

        b = np.array([x[0] for x in results]) * uas_conFactor * (1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        
        intensity = np.array([x[1] for x in results]) * T(np.array([x[0] for x in results]), r0,r1)
        contrast = intensity/intensity[0]

        V, V_err, (_, _, _) = vis_contrast(contrast, b)
        min_ind, min_val = minima_locator(np.abs(V/V[0]))

        # ## Phase requirements:
        # phase = np.angle(V)

        if j == 0:
            ax[i,k].plot(k_val*1e-9,np.abs(V/V[0]), linestyle ='-.', color = 'orange', label=r'JMN-1:' + '\n$\mathrm{R}_{in}$ = ' + f'{r_cut}')
        else:   
            ax[i,k].plot(k_val*1e-9,np.abs(V/V[0]), linestyle ='-.', label=f'{r_cut}')

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if em =='x':
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
        ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    else:
        ax[i,k].set_xlabel(r'Interferometric Baseline (G$\lambda$)', fontsize=14)
        ax[i,k].set_ylabel("Normalized\n Visibility Amplitude", fontsize=14)

    if em =='x':
        ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, r"[ $j_\nu \text{~} r^{-4}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)
    else:
        ax[i,k].text(0.89,0.95, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.94,0.91, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.5,
            ncol = 3,
            columnspacing = 1,
            loc = 'upper right',
            fontsize = 12)
    
    return ax, V, V_err, min_ind, min_val


## This function evaluates the effective size for the JMN-1 and BH for given (b0,b1) pairs

def intensity_calculator(em, r_cut=2, singularity='sch'):
    """
    Ray-trace the radial intensity profile I(b) of a spherically accreting
    Schwarzschild BH or JMN-1 naked singularity.

    The profile is UNTAPERED: the image-plane taper T(b; b0, b1) is applied
    later. Ray-trace once per (singularity, em, r_cut) and reuse the arrays.

    Grid: b from grid_with_node, uniform from 0 with b_ph = sqrt(27) M exactly on
    grid point 320 (step h = b_ph/320 ~ 0.016 M), so the Simpson integrals of
    vis_contrast never straddle the photon-ring edge.

    Parameters
    ----------
    em : int or str
        Emissivity model: 'x' for em.1 (Kocherlakota & Rezzolla 2022), or the
        power-law index n for j ∝ r^-n.
    r_cut : float, optional
        Inner radius (M) inside which the emissivity is zero (Schwarzschild only;
        JMN-1 uses 1e-3 M). Default 2. r_cut = 3.8 selects the M87* observer
        distance; anything else uses Sgr A*.
    singularity : {'sch', 'jmn1'}, optional
        'sch' for Schwarzschild, 'jmn1' for JMN-1 (uses the global m0).

    Returns
    -------
    b_raw : numpy.ndarray
        Impact parameters (GM/c^2), 0 to >= GRID_LENGTH, from grid_with_node.
    intensity_raw : numpy.ndarray
        Untapered specific intensity at each b_raw (arbitrary units).

    Notes
    -----
    [1] Any taper used later must have b1 < GRID_LENGTH.
    [2] (r0, r1) = (100, 101) are passed to the compute_intensity functions.
        If these act as a radial emissivity cut, emission beyond r = 101 M is
        removed (identically for both spacetimes).
    """
    GRID_LENGTH = 30   # outer edge of the b grid (M)
    b_probed = grid_with_midpoint(b_ph, GRID_LENGTH)   # h ≈ 0.0020 M, ~15,000 points

    obs_dist_gu = obs_dist_gu_m87 if r_cut == 3.8 else obs_dist_gu_sgrA

    if singularity == 'sch':
        if em == 'x':
            args = [(b, obs_dist_gu, r_cut, 100, 101) for b in b_probed]
            func = compute_intensity_jx
        else:
            args = [(b, obs_dist_gu, r_cut, em, 100, 101) for b in b_probed]
            func = compute_intensity
    elif singularity == 'jmn1':
        if em == 'x':
            args = [(b, obs_dist_gu, 1e-3, m0, 100, 101) for b in b_probed]
            func = compute_intensity_jmn1_jx
        else:
            args = [(b, obs_dist_gu, 1e-3, em, m0, 100, 101) for b in b_probed]
            func = compute_intensity_jmn1
    else:
        raise ValueError("singularity must be 'sch' (Schwarzschild) or 'jmn1' (JMN-1)")

    with mp.Pool(nSlots) as pool:
        results = pool.starmap(func, args)

    # keep the exact grid (grid_ok checks it); only confirm the tracer used it
    assert np.allclose([x[0] for x in results], b_probed), "tracer changed the b values"
    b_raw = b_probed
    intensity_raw = np.array([x[1] for x in results])

    if not np.all(np.isfinite(intensity_raw)):
        bad = b_raw[~np.isfinite(intensity_raw)]
        print(f"warning: non-finite intensity at b = {bad} M")   # likely b = 0 or b = b_ph
    return b_raw, intensity_raw


def intensity_profile_hankel_diff(ax,i,k, em, r_cut, rlims, shadowR3 = None, figUse = False):
    """
    Compute and plot visibility amplitude ratio between JMN-1 and Schwarzschild spacetimes.

    Computes parallel ray-traced intensity profiles for both JMN-1 (with R_in = 1e-3, M_0 = 0.7)
    and Schwarzschild (with R_in = r_cut), computes their zeroth-order Hankel transforms, and plots
    the visibility amplitude ratio V_eta(L) = |V_JMN1(L)| / |V_Sch(L)| on a logarithmic scale
    against interferometric baseline L (in Gλ) on ax[i, k].

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for custom profile, or integer index for j_nu ∝ r^(-em)).
    r_cut : float
        Innermost accretion disk boundary R_in (GM/c^2) for the Schwarzschild black hole.
    rlims : tuple of float or list of float
        Radial limits [r0, r1] in GM/c^2 defining the transition zone of taper window T(b).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled relative to maximum intensity in `shadowR3`.
        If False, uses a uniform radial grid. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the visibility amplitude ratio plot.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")

    nxy = 2000
    b_probed = np.zeros(nxy)
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation
    r0 = rlims[0]
    r1 = rlims[1]

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    M = [0.7]
    R = [r_cut] # Innermost boundary within which jv = 0

    for m0 in M:
        if em == 'x':
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b,obs_dist_gu_sgrA, 1e-3, m0, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b,obs_dist_gu_sgrA, 1e-3, em, m0, r0, r1) for b in b_probed])
            
        for j,r_cut in enumerate(R):
            ## parallel computation of intensities
            if r_cut == 3.8:
                obs_dist_gu = obs_dist_gu_m87

                if em=='x':
                    with mp.Pool(nSlots) as pool:
                        results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b, obs_dist_gu_m87, 1e-3, m0, r0, r1) for b in b_probed])
                else:
                    with mp.Pool(nSlots) as pool:
                        results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b, obs_dist_gu_m87, 1e-3, em, m0, r0, r1) for b in b_probed])
            
            else:
                obs_dist_gu = obs_dist_gu_sgrA


            if em =='x':
                with mp.Pool(nSlots) as pool:
                    results_sch = pool.starmap(compute_intensity_jx, [(b,obs_dist_gu, r_cut, r0, r1) for b in b_probed])
        
            else:
                with mp.Pool(nSlots) as pool:
                    results_sch = pool.starmap(compute_intensity, [(b,obs_dist_gu, r_cut, em, r0, r1) for b in b_probed])   

        b = np.array([x[0] for x in results_sch]) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        k_val = np.linspace(0e9, 12e9, 1000)
        intensity_jmn1 = np.array([x[1] for x in results_jmn1]) * T(np.array([x[0] for x in results_jmn1]), r0, r1)
        intensity_sch = np.array([x[1] for x in results_sch]) * T(np.array([x[0] for x in results_sch]), r0, r1)

        contrast_sch = intensity_sch/intensity_sch[0]
        contrast_jmn1 = intensity_jmn1/intensity_sch[0]

        hankel_val_sch = hankel0(b, contrast_sch, k_val, eht_res) 
        phase_sch = np.angle(hankel_val_sch)

        hankel_val_jmn1 = hankel0(b, contrast_jmn1, k_val, eht_res) 
        phase_jmn1 = np.angle(hankel_val_jmn1)

        relative_hankel = np.abs(hankel_val_jmn1) / np.abs(hankel_val_sch)

        if j == 0:
            ax[i,k].plot(k_val*1e-9, relative_hankel, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}')
        else:   
            ax[i,k].plot(k_val*1e-9, relative_hankel, label=f'{r_cut}')

        ax[i,k].set_yscale('log')

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    ax[i,k].set_xlabel(r'Interferometric Baseline ($\mathcal{L}$; G$\lambda$)', fontsize=14)
    ax[i,k].set_ylabel("Visibility amplitude ratio\n" +r"$\mathcal{V}_\eta\mathcal{(L)} = \frac{\mathcal{V}_{JMN1}}{\mathcal{V}_{Sch}}$", fontsize=14)

    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.5,
            ncol = 1,
            columnspacing = 1,
            loc = 'upper left',
            fontsize = 12)
    
    return ax

def intensity_profile_hankel_phase_diff(ax,i,k, em, r_cut, rlims, shadowR3 = None, figUse = False):
    """
    Compute and plot visibility phase difference between JMN-1 and Schwarzschild spacetimes.

    Computes parallel ray-traced intensity profiles for both JMN-1 (R_in = 1e-3, M_0 = 0.7)
    and Schwarzschild (R_in = r_cut), extracts their Hankel transform visibility phases
    Phi_JMN1 and Phi_Sch, and plots the phase difference Delta Phi = Phi_JMN1 - Phi_Sch
    against interferometric baseline L (in Gλ) on ax[i, k].

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for custom profile, or integer index for j_nu ∝ r^(-em)).
    r_cut : float
        Innermost accretion disk boundary R_in (GM/c^2) for the Schwarzschild black hole.
    rlims : tuple of float or list of float
        Radial limits [r0, r1] in GM/c^2 defining the transition zone of taper window T(b).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled relative to maximum intensity in `shadowR3`.
        If False, uses a uniform radial grid. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the visibility phase difference plot.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")

    nxy = 2000
    b_probed = np.zeros(nxy)
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation
    r0 = rlims[0]
    r1 = rlims[1]

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    M = [0.7]
    R = [r_cut] # Innermost boundary within which jv = 0

    for m0 in M:
        if em == 'x':
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b,obs_dist_gu_sgrA, 1e-3, m0, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b,obs_dist_gu_sgrA, 1e-3, em, m0, r0, r1) for b in b_probed])
            
        for j,r_cut in enumerate(R):
            ## parallel computation of intensities
            if r_cut == 3.8:
                obs_dist_gu = obs_dist_gu_m87

                if em=='x':
                    with mp.Pool(nSlots) as pool:
                        results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b, obs_dist_gu_m87, 1e-3, m0, r0, r1) for b in b_probed])
                else:
                    with mp.Pool(nSlots) as pool:
                        results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b, obs_dist_gu_m87, 1e-3, em, m0, r0, r1) for b in b_probed])
            
            else:
                obs_dist_gu = obs_dist_gu_sgrA


            if em =='x':
                with mp.Pool(nSlots) as pool:
                    results_sch = pool.starmap(compute_intensity_jx, [(b,obs_dist_gu, r_cut, r0, r1) for b in b_probed])
        
            else:
                with mp.Pool(nSlots) as pool:
                    results_sch = pool.starmap(compute_intensity, [(b,obs_dist_gu, r_cut, em, r0, r1) for b in b_probed])   

        b = np.array([x[0] for x in results_sch]) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        k_val = np.linspace(0e9, 12e9, 100)
        intensity_jmn1 = np.array([x[1] for x in results_jmn1]) * T(np.array([x[0] for x in results_jmn1]), r0, r1)
        intensity_sch = np.array([x[1] for x in results_sch]) * T(np.array([x[0] for x in results_sch]), r0, r1)

        contrast_sch = intensity_sch/intensity_sch[0]
        contrast_jmn1 = intensity_jmn1/intensity_sch[0]

        hankel_val_sch = hankel0(b, contrast_sch, k_val, eht_res) 
        phase_sch = np.angle(hankel_val_sch)

        hankel_val_jmn1 = hankel0(b, contrast_jmn1, k_val, eht_res) 
        phase_jmn1 = np.angle(hankel_val_jmn1)

        relative_hankel_phase = (phase_jmn1 - phase_sch)
        if j == 0:
            ax[i,k].plot(k_val*1e-9, relative_hankel_phase, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}')
        else:   
            ax[i,k].plot(k_val*1e-9, relative_hankel_phase, label=f'{r_cut}')

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    ax[i,k].set_xlabel(r'Interferometric Baseline ($\mathcal{L}$; G$\lambda$)', fontsize=14)
    ax[i,k].set_ylabel("Visibility phase difference\n" +r"$\Delta\mathcal{\Phi}_{JMN1 - Sch}$", fontsize=14)

    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.5,
            ncol = 1,
            columnspacing = 1,
            loc = 'upper left',
            fontsize = 12)
    
    return ax

def fft_pizza_plot(ax,i,k, shadows, labels, theta0 = 0, wedge_angle = 60, lim_probed = 9, label = True, diff = False):
    """
    Generate composite polar wedge ("pizza") plot of 2D shadow/Fourier images.

    Partitions a 2D polar plane into angular sectors (wedges) of width `wedge_angle`,
    rendering successive 2D shadow or Fourier visibility images in adjacent wedges on a logarithmic
    color scale. Also adds reference ISCO and peak emission circles, custom colorbar, and wedge labels.

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    shadows : list of numpy.ndarray
        List of 2D image arrays (e.g. shadow intensities or Fourier visibilities) to display in wedges.
    labels : list of str
        Text labels for each wedge (typically indicating accretion parameter R_in values).
    theta0 : float, optional
        Starting angular orientation offset in degrees. Default is 0.
    wedge_angle : float, optional
        Angular aperture of each wedge in degrees. Default is 60.
    em : int or str, optional
        Emissivity model identifier. Default is 2.
    lim_probed : float, optional
        Radial field-of-view limit in gravitational units (GM/c^2). Default is 9.
    label : bool, optional
        Whether to render text labels inside each angular sector. Default is True.
    diff : bool, optional
        If True, formats the colorbar label for relative difference maps; otherwise for visibility
        amplitude. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the composite polar plot.
    """

    ## Build polar coordinates once
    nxy = np.shape(shadows[0])[0] // 2 # nxy will be 500 for 1000 x 1000 array
    cx = cy = nxy - 1

    y, x = np.indices((2*nxy, 2*nxy))
    x = x - cx
    y = y - cy

    rad = np.pi / 180

    r = np.sqrt(x**2 + y**2)
    theta = theta0*rad + np.arctan2(y, x)          # range [-pi, pi]
    theta = np.mod(theta, 2*np.pi)    # [0, 2pi)

    wedge_width = wedge_angle * rad
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

    r_max = int(lim_probed/pixel_length)         # choose your cutoff radius (pixels)

    ## Plotting starts here

    vmin = np.log10(1+min(img.min() for img in shadows))
    vmax = np.log10(1+max(img.max() for img in shadows))

    for j, img in enumerate(shadows):
        theta_shift = j * wedge_width
        
        mask = (
            (r <= r_max) &
            (theta >= theta_shift) &
            (theta < theta_shift + wedge_width)
        )
        
        data = np.ma.masked_where(~mask, img)
        
        im = ax[i,k].imshow(
            np.log10(1+data),
            origin='lower',
            # cmap='gray',
            cmap='inferno',
            vmin=vmin,
            vmax=vmax,
        )

    # cosmetics
    ax[i,k].set_aspect('equal')
    ax[i,k].axis('off')

    cbar = plt.colorbar(
        im,
        ax=ax[i,k],
        location = 'left',
        pad=0.05,          # 🔽 reduce space
        shrink=0.9,
        extend='max'
    )

    cbar.extendrect = False

    cbar.set_label(
        "Visibility amplitude\n of Intensity contrast",
        fontsize=14
    )

    # ticks on BOTH sides
    cbar.ax.yaxis.set_ticks_position('both')
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # tick styling (inner + outer)
    cbar.ax.tick_params(
        which='major',
        direction='in',
        length=7,
        width=1,
        labelsize=13,
        left=True,
        right=False
    )

    cbar.ax.tick_params(
        which='minor',
        direction='in',
        length=4,
        width=0.8,
        left=True,
        right=False
    )
    
    if diff:
        cbar.ax.yaxis.set_minor_locator(AutoMinorLocator())
        if k ==0:
            cbar.set_label("Relative difference\n" + r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=17)
        else:
            cbar.set_label(r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=17)

    else:
        pass

    cbar.outline.set_linewidth(1.2)

    r_text = 0.9 * r_max
    if label:
        for j, lab in enumerate(labels):
            
            if lab == "3.6":
                angle = (j + 0.12) * wedge_width   # center of wedge
                x_text = cx + r_text * np.cos(angle)
                y_text = cy + r_text * np.sin(angle)

            elif lab == "3.8\n"+"[M87]":
                angle = (j + 0.12) * wedge_width   # center of wedge
                x_text = cx + r_text * np.cos(angle) + 35
                y_text = cy + r_text * np.sin(angle)
            else:
                angle = (j + 0.08) * wedge_width   # center of wedge
                r_text = 0.8 * r_max
                x_text = cx + r_text * np.cos(angle)
                y_text = cy + r_text * np.sin(angle)

            ax[i,k].text(
                x_text, y_text,
                lab,
                color='white',
                fontsize=12,
                fontweight = 'bold',
                ha='center',
                va='center'
            )

    ## Add dashed radius or angle guides
    phi = np.linspace(0, 2*np.pi, 600)
    b_isco = 7.34885 * r_max/lim_probed ## ISCO impact parameter at r = 6M

    ax[i,k].plot(
        cx + b_isco * np.cos(phi),
        cy + b_isco * np.sin(phi),
        '--',
        color='cyan',
        lw=1.2
    )

    b_peak = 5.4 * r_max/lim_probed ## Peak emission at r = 3.6

    ax[i,k].plot(
        cx + b_peak * np.cos(phi),
        cy + b_peak * np.sin(phi),
        '--',
        color = "#0D8817",
        lw=2
    )

    return ax

def fft_intensity_profile(ax,i,k, em, shadowR3 = None, figUse = True):
    """
    Compute and plot 1D real FFT of radial intensity profiles for multiple R_in values.

    Computes ray-traced intensity profiles for Schwarzschild black holes across a set of inner
    accretion boundaries R = [2, 3, 3.6, 3.8, 5, 6] in parallel, evaluates the 1D real FFT
    (rfft) of the intensity contrast, and plots log10(fft_mag) vertically staggered vs spatial
    frequency u (cycles / GM c^-2) on ax[i, k].

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for Shadow_jx, or integer index for j_nu ∝ r^(-em)).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, derives radial impact parameters from `shadowR3` maximum intensity row.
        If False, uses a uniform radial grid. Default is True.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the FFT spectra plot.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    nxy = 2000
    R = [2, 3, 3.6, 3.8,  5, 6] # Innermost boundary within which jv = 0
    b_probed = np.zeros(nxy)
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    else:
        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Plotting routine
    for j,r_cut in enumerate(R):
        ## parallel computation of intensities
        if r_cut == 3.8:
            obs_dist_gu = obs_dist_gu_m87
        else:
            obs_dist_gu = obs_dist_gu_sgrA

        
        if em =='x':
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity_jx, [(b,obs_dist_gu, r_cut) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results = pool.starmap(compute_intensity, [(b,obs_dist_gu, r_cut, em) for b in b_probed])   

        b = np.array([x[0] for x in results])
        intensity = np.array([x[1] for x in results])
        contrast = intensity[1:]/intensity[0] 
        fft_mag = np.abs(rfft(contrast))

        ## Corresponding frequency axis
        sampling_interval = b[2] - b[1]
        freq = rfftfreq(len(b[1:]), d = sampling_interval)

        shift = 1
        if j == 0:
            ax[i,k].plot(freq, j*shift+ np.log10(fft_mag), lw = 1, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}', alpha = 1)
        else:   
            ax[i,k].plot(freq, j*shift+ np.log10(fft_mag), lw = 1, label=f'{r_cut}', alpha = 1)

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if em =='x':
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
        ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    else:
        ax[i,k].set_xlabel(r"$u$ (cycles / GM$c^{-2}$)", fontsize=14)
        ax[i,k].set_ylabel("Visibility amplitude\n of Intensity contrast", fontsize=14)

    if em =='x':
        ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, r"[ $j_\nu \text{~} r^{-4}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)
    else:
        ax[i,k].text(0.15,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.5,
            ncol = 2,
            columnspacing = 1,
            loc = 'upper right',
            fontsize = 12)

    return ax

