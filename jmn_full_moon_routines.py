import astropy.units as u
from matplotlib.ticker import MultipleLocator, ScalarFormatter, AutoMinorLocator
from matplotlib.colors import LogNorm
from scipy.fft import rfft, rfftfreq
from skimage.filters import window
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
from parameters import *

# style.use('tableau-colorblind10')
# style.use('seaborn-v0_8-colorblind')
# style.use('seaborn-v0_8-deep')

## =============================x=====================================================x=====================
## =============================x=====================================================x=====================
style.use('default')
plt.rcParams['axes.prop_cycle'] = cycler(
    color=[
        # "#121953",
        "black",
        "#D55E00",
        "#0D6915",
        "#B13479",
        "#146A9B",
        "#072A6B",
        # "green",
        "#560DAA",
        # "#146A9B",
        # "#F0E442",
        # "#072A6B"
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
# gamma, obs_dist, nxy, M0, obs_dist_gu_sgrA, obs_dist_gu_m87, uas_conFactor, nSlots
# are loaded from parameters.txt via `from parameters import *`
obs_dist = obs_dist_sgrA # type: ignore

## Accretion parameters (specific to jmn singularity with R_in = 1e-3)
R = [1e-3]
## =============================x=====================================================x=====================

def T(b,b0,b1):
    """
    Cosine tapering window function for smooth emission cutoff.

    Smoothly truncates emission beyond impact parameter b0 up to b1 using a raised cosine transition:
    - T(b) = 1 for b < b0
    - T(b) = 0.5 * (1 + cos(pi * (b - b0) / (b1 - b0))) for b0 <= b <= b1
    - T(b) = 0 for b > b1

    Parameters
    ----------
    b : float or numpy.ndarray
        Impact parameter(s) in gravitational units (GM/c^2).
    b0 : float
        Inner boundary of the transition zone (GM/c^2), where T(b) = 1.
    b1 : float
        Outer cutoff boundary of the transition zone (GM/c^2), where T(b) becomes 0.

    Returns
    -------
    t : float or numpy.ndarray
        Taper weight factor(s) in the range [0.0, 1.0].
    """
    t = 0.5 * ( 1 + np.cos(np.pi * ( (b-b0)/(b1-b0)  ) ) )
    t[b<b0] = 1
    t[b>b1] = 0
    return t

def pizza_plot(ax,i,k, shadows, labels, theta0 = 0, wedge_angle = 60, lim_probed = 9, label = True, diff = False):
    """
    Generate composite polar wedge ("pizza") plot of 2D shadow images with LogNorm scaling.

    Partitions a 2D polar image plane into angular sectors (wedges) of width `wedge_angle` degrees,
    displaying multiple black hole/naked singularity shadow images on an `afmhot` colormap
    with logarithmic color normalization (LogNorm). Includes a colorbar, text labels, and ISCO guide.

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    shadows : list of numpy.ndarray
        List of 2D shadow intensity contrast arrays to display in successive wedges.
    labels : list of str
        Text labels for each wedge (typically indicating parameter values such as M_0 or R_in).
    theta0 : float, optional
        Starting angular orientation offset in degrees. Default is 0.
    wedge_angle : float, optional
        Angular aperture of each wedge in degrees. Default is 60.
    lim_probed : float, optional
        Radial field-of-view limit in gravitational units (GM/c^2). Default is 9.
    label : bool, optional
        Whether to display text annotations inside each angular sector. Default is True.
    diff : bool, optional
        If True, formats colorbar label for relative difference maps; otherwise for intensity contrast. Default is False.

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
    pixel_length = 10/nxy  ## pixel lenth is determined at time of generation

    r_max = int(lim_probed/pixel_length)         # choose your cutoff radius (pixels)

    ## Plotting starts here

    vmin = min(img.min() for img in shadows)
    vmax = max(img.max() for img in shadows)

    for j, img in enumerate(shadows):
        theta_shift = j * wedge_width
        
        mask = (
            (r <= r_max) &
            (theta >= theta_shift) &
            (theta < theta_shift + wedge_width)
        )
        
        data = np.ma.masked_where(~mask, img)
        
        im = ax[i,k].imshow(
            data,
            origin='lower',
            cmap='afmhot',
            # cmap='plasma',
            # vmin=vmin,
            # vmax=vmax,
            norm = LogNorm(vmin=vmin, vmax=vmax)
        )

    # cosmetics
    ax[i,k].set_aspect('equal')
    ax[i,k].axis('off')

    cbar = plt.colorbar(
        im,
        ax=ax[i,k],
        location='left',
        pad=0.05,          # 🔽 reduce space
        shrink=0.9,
        extend='max'
    )

    cbar.extendrect = False

    cbar.set_label(
        "Intensity contrast\n" + r"$\mathcal{I}(\xi)/\mathcal{I}(0)$",
        fontsize=14
    )


    # cbar.set_label(
    #     r"Intensity contrast $\left[\frac{\mathrm{I}(\xi)}{\mathrm{I}(0)}\right]$",
    #     fontsize=14
    # )


    # ticks on BOTH sides
    cbar.ax.yaxis.set_ticks_position('both')
    # cbar.ax.yaxis.set_minor_locator(AutoMinorLocator())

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
        # if em == 2:
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(2))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        # elif em=='x':
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(8))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(2))
        # else:
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(5))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(1))

        # cbar.ax.yaxis.set_ticks_position('both')
        cbar.ax.yaxis.set_minor_locator(AutoMinorLocator())
        if k ==0:
            cbar.set_label("Relative difference\n" + r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=17)
        else:
            cbar.set_label(r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=17)

    else:
        # if em == 2:
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(2))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        # elif em=='x':
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(8))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(2))
        # else:
        #     cbar.ax.yaxis.set_major_locator(MultipleLocator(5))
        #     cbar.ax.yaxis.set_minor_locator(MultipleLocator(1))

        cbar.ax.yaxis.set_minor_locator(AutoMinorLocator())

    cbar.outline.set_linewidth(1.2)

    ## labels for Rin parameter:
    # labels = ["2", r"$\mathbf{3^{\plus}}$", "3.6", "3.8\n"+"[M87]", "5", "6"]

    
    r_text = 0.9 * r_max
    if label:
        for j, lab in enumerate(labels):
            
            if lab == "0.40" or lab == "0.65":
                angle = (j + 0.12) * wedge_width   # center of wedge
                x_text = cx + r_text * np.cos(angle)
                y_text = cy + r_text * np.sin(angle)

            elif lab == "3.8\n"+"[M87]":
                angle = (j + 0.12) * wedge_width   # center of wedge
                x_text = cx + r_text * np.cos(angle) + 35
                y_text = cy + r_text * np.sin(angle)
            else:
                angle = (j + 0.09) * wedge_width   # center of wedge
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

    # ## Add dashed radius or angle guides
    # phi = np.linspace(0, 2*np.pi, 600)
    # b_isco = 7.34885 * r_max/lim_probed ## ISCO impact parameter at r = 6M

    # ax[i,k].plot(
    #     cx + b_isco * np.cos(phi),
    #     cy + b_isco * np.sin(phi),
    #     '--',
    #     color='cyan',
    #     lw=1.2
    # )

    # b_peak = 5.4 * r_max/lim_probed ## Peak emission at r = 3.6

    # ax[i,k].plot(
    #     cx + b_peak * np.cos(phi),
    #     cy + b_peak * np.sin(phi),
    #     '--',
    #     color = "#0D8817",
    #     lw=2
    # )

    return ax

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
    shadow_obj = Shadow_JMN1_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, b = 0.0001, M0=m0)
    # shadow_obj = Shadow_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, b = 0.0001)   # create local instance!
    shadow_obj.b = dist
    return dist, shadow_obj.final_intensity()

def intensity_profile_jmn1_full(ax,i,k, em, rlims = [6.2, 6.3], shadowR3 = None, figUse = True):
    """
    Compute and plot radial intensity contrast profiles for JMN-1 across M_0 parameter values.

    Evaluates ray-traced intensity profiles in parallel for the JMN-1 naked singularity across
    matching parameters M_0 = [0.15, 0.4, 0.6, 0.65] (with R_in = 1e-3), normalizes by the central
    intensity I(0) to obtain intensity contrast C(xi) = I(xi) / I(0), and plots the curves vs.
    impact parameter xi on ax[i, k].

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
    rlims : list of float, optional
        Emission radial limits [r0, r1] in gravitational units (GM/c^2). Default is [6.2, 6.3].
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, samples impact parameters relative to maximum intensity in `shadowR3`.
        If False, uses a uniform radial grid. Default is True.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the intensity contrast curves.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    if figUse:
        nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
        b_probed = np.zeros(nxy)
        pixel_length = 10/nxy  ## pixel lenth is determined at time of generation

        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        nxy = 1000 ## Import shadow intensity array for r_cut = 3
        b_probed = np.zeros(nxy)
        pixel_length = 10/nxy  ## pixel lenth is determined at time of generation

        for m in range(1000):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    r0 = rlims[0]
    r1 = rlims[1]

    ## Metric parameters
    r_cut = 1e-3
    
    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))

    for j,m0 in enumerate(M0):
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

        b = np.array([x[0] for x in results])
        intensity = np.array([x[1] for x in results])
        
        # if r_cut == 3:
        #     print(intensity[0])
        # print(intensity/intensity[0])
        # p_idx = int((500/10) * 0)  ## Index where b = 1M
        if j == 0:
            ax[i,k].plot(b, intensity, label=r'$\mathrm{M}_{0}$ = ' + f'{m0}', zorder = i)
        else:   
            ax[i,k].plot(b, intensity, label=f'{m0}', zorder = j)

        # if j == 0:
        #     ax[i,k].plot(b[1:], intensity[1:]/intensity[0], lw = 2.5, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}', zorder = i)
        # else:   
        #     ax[i,k].plot(b[1:], intensity[1:]/intensity[0], lw = 2, label=f'{r_cut}', zorder = j)

    # if em == 2:     
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(2))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(0.5))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    # elif em == 'x':
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(8))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(2))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    # else:     
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(5))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if em =='x':
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
        # ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
        ax[i,k].set_ylabel(r"Intensity, $\mathcal{I}(\xi)$"+"\n" + "(arbitrary units)", fontsize=14)
    else:
        ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=14)
        ax[i,k].set_ylabel(r"$\mathcal{I}(\xi)$", fontsize=14)
    # ax.set_title(f"Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows, $M_{0}$ = {m0}", fontsize=18)

    ax[i,k].set_xlim([0,6])
    ax[i,k].set_ylim([0,1.5])

    ax[i,k].yaxis.set_major_locator(MultipleLocator(0.3))
    ax[i,k].yaxis.set_minor_locator(MultipleLocator(0.15))

    # ax[i,k].set_yscale('log')
    # ax[i,k].set_ylim(bottom = 1)

    # ax[i,k].hlines(y=10, xmin=0, xmax=10, colors="#212CCE",lw=1.5,  zorder = 0)

    # ax[i,k].vlines(x=5.5, ymin = 0, ymax=ax[i,k].get_ylim()[1], colors='#B13479', lw=2, zorder = 1)
    # ax[i,k].axvspan(5.35,5.75, color = '#B13479', alpha=0.2, zorder = 1) ## alpha = 11+0.5 and 11-0.3 EHT L1 paper

    # ax[i,k].vlines(x=5.4, ymin = 0, ymax= ax[i,k].get_ylim()[1], colors= "#0D8817", lw = 2, zorder = 0)
    # ax[i,k].axvspan(4.36,6.04, color = "#0D8817", alpha=0.06, zorder = 0) ## EHT IV paper for SgR A*

    gamma = m0/(1-m0)
    if em =='x':
        ax[i,k].text(0.6,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.6,0.83, fr"[ $j_\nu \propto r^{{{-round(3+gamma/2,2)}}}$]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 12.5)
    else:
        ax[i,k].text(0.92,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.92,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    if em == 'x':
        ax[i,k].legend(frameon = True,
                fancybox = True,
                framealpha = 1,
                borderpad = 0.5,
                labelspacing = 0.3,
                handlelength = 1.5,
                ncol = 1,
                columnspacing = 1,
                loc = 'upper right',
                fontsize = 12)
    
    return ax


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

    ## Removing DC component
    I = inp_array
    
    # window = np.outer(np.hanning(2*inp_array_nomean.shape[0]), np.hanning(2*inp_array_nomean.shape[1]))
    # w_array = inp_array_nomean * window

    # w_array = inp_array_nomean * window('hann', inp_array_nomean.shape)
    ## Create 1D windows using scipy.signal.windows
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
    fft_phase_mod = np.mod(fft_phase, 2*np.pi) *180/np.pi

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

def hankel0(r, I, k_vals):
    """
    Compute zeroth-order Hankel transform with Gaussian beam blurring.

    For an axisymmetric brightness distribution I(r), computes the 1D zeroth-order Hankel transform:
        V(k) = 2*pi * integral(I(r) * J_0(2*pi * k * r) * r, dr) * exp(-(2*pi*k*sigma)^2 / 2)
    where J_0 is the zeroth-order Bessel function of the first kind, and Gaussian blurring
    corresponds to an instrumental angular resolution of 23 μas (EHT resolution at 230 GHz).

    Parameters
    ----------
    r : numpy.ndarray
        Radial impact parameter (angular distance from center) in radians.
    I : numpy.ndarray
        Radial intensity profile or intensity contrast corresponding to r.
    k_vals : numpy.ndarray or list of float
        Interferometric spatial frequencies in cycles/radian (λ^-1).

    Returns
    -------
    V : numpy.ndarray
        Visibility profile evaluated at each spatial frequency in k_vals.
    """
    V = []
    fwhm_rad = 23 * 1e-6 * (np.pi /180) * (1/3600) 
    sigma = fwhm_rad / (2*np.sqrt(2*np.log(2)))
    for k in k_vals:
        integrand = I * j0(2*np.pi * k * r) * r

        blur_factor = np.exp(-(2*np.pi*k*sigma)**2 / 2)
        V.append(2*np.pi * simpson(integrand, x=r) * blur_factor)
    return np.array(V)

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


# r0 = 6.3
# r1 = 6.4

def intensity_profile_hankel_jmn_full(ax,i,k, em, rlims = [6.2, 6.3], shadowR3 = None, figUse = False, phase_req = False):
    """
    Compute and plot Hankel visibility amplitudes or phases for JMN-1 across M_0 values.

    Computes ray-traced radial intensity profiles for JMN-1 across matching parameters
    M_0 = [0.15, 0.4, 0.6, 0.65], evaluates their zeroth-order Hankel transforms, and plots either
    the normalized visibility amplitudes |V(k)| / |V(0)| or the visibility phases Phi(k)
    against interferometric baseline (in Gλ) on ax[i, k].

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
    rlims : list of float, optional
        Emission radial limits [r0, r1] in gravitational units (GM/c^2). Default is [6.2, 6.3].
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled relative to maximum intensity in `shadowR3`.
        If False, uses a uniform radial grid. Default is False.
    phase_req : bool, optional
        If True, plots the visibility phase Phi(k).
        If False, plots the normalized visibility amplitude |V(k)| / |V(0)|. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the visibility amplitude or phase curves.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")

    if figUse:
        nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
        b_probed = np.zeros(nxy)
        pixel_length = 10/nxy  ## pixel lenth is determined at time of generation

        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        nxy = 1000 ## Import shadow intensity array for r_cut = 3
        b_probed = np.zeros(nxy)
        pixel_length = 10/nxy  ## pixel lenth is determined at time of generation

        for m in range(1000):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Metric parameters
    r_cut = 1e-3
    k_val = np.linspace(0e9, 10e9, 1000)
    r0 = rlims[0]
    r1 = rlims[1]

    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))

    for j,m0 in enumerate(M0):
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

        b = np.array([x[0] for x in results]) * uas_conFactor *(1e-6) * (1/3600) * (np.pi/180) ## This puts impact parameter in radians
        
        intensity = np.array([x[1] for x in results])
        contrast = intensity/intensity[0]
        # print(contrast)
        # contrast = intensity

        hankel_val = hankel0(b, contrast, k_val) 
        # print(np.abs(hankel_val/hankel_val[0]))

        phase = np.angle(hankel_val)
        print(np.sum(phase))

        if phase_req:
            if j == 0:
                ax[i,k].plot(k_val*1e-9, phase, color = 'orange', label=r'$\mathrm{M}_{0}$ = ' + f'{m0}')
            else:   
                ax[i,k].plot(k_val*1e-9, phase, label = f'{m0}')
            
        if not phase_req:
            if j == 0:
                ax[i,k].plot(k_val*1e-9, np.abs(hankel_val/hankel_val[0]), color = 'orange', label=r'$\mathrm{M}_{0}$ = ' + f'{m0}')
            else:   
                ax[i,k].plot(k_val*1e-9, np.abs(hankel_val/hankel_val[0]), label = f'{m0}')

        # ax[i,k].set_yscale('log')
        # ax[i,k].set_ylim(bottom = 1e-10)

    # if em == 2:     
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(2))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(0.5))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    # elif em == 'x':
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(8))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(2))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5)) 
    # else:     
    #     ax[i,k].yaxis.set_major_locator(MultipleLocator(5))
    #     ax[i,k].yaxis.set_minor_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
    #     ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    # if em =='x':
    #     ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
    #     ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    # else:
    #     # ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=14)
    #     # ax[i,k].set_ylabel(r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    ax[i,k].set_xlabel(r'Interferometric Baseline (G$\lambda$)', fontsize=14)
    ax[i,k].set_ylabel("Normalized\n Visibility Amplitude", fontsize=14)

    # ax[i,k].set_xlim([4,9])
    # ax[i,k].set_ylim(bottom = 1)

    # ax[i,k].hlines(y=10, xmin=0, xmax=10, colors="#212CCE",lw=1.5,  zorder = 0)

    # ax[i,k].vlines(x=5.5, ymin = 0, ymax=ax[i,k].get_ylim()[1], colors='#B13479', lw=2, zorder = 1)
    # ax[i,k].axvspan(5.35,5.75, color = '#B13479', alpha=0.2, zorder = 1) ## alpha = 11+0.5 and 11-0.3 EHT L1 paper

    # ax[i,k].vlines(x=5.4, ymin = 0, ymax= ax[i,k].get_ylim()[1], colors= "#0D8817", lw = 2, zorder = 0)
    # ax[i,k].axvspan(4.36,6.04, color = "#0D8817", alpha=0.06, zorder = 0) ## EHT IV paper for SgR A*

    # if em =='x':
    #     ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
    #     ax[i,k].text(0.22,0.83, r"[ $j_\nu \text{~} r^{-4}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)
    # else:
    #     ax[i,k].text(0.89,0.95, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
    #     ax[i,k].text(0.94,0.91, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    # if em == 'x':
    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.5,
            ncol = 1,
            columnspacing = 1,
            loc = 'upper right',
            fontsize = 12)
    
    return ax

