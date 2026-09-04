import astropy.units as u
from matplotlib.ticker import MultipleLocator, ScalarFormatter, AutoMinorLocator
from matplotlib.colors import LogNorm
import seaborn as sns # type: ignore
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
from parameters import *

# style.use('tableau-colorblind10')
# style.use('seaborn-v0_8-colorblind')
# style.use('seaborn-v0_8-deep')

## =============================x=====================================================x=====================
style.use('default')
plt.rcParams['axes.prop_cycle'] = cycler(
    color=[
        # "#AA9622",
        "black",
        "#D55E00",
        "#006611",             # Darkened from #0D8817 to add more contrast
        "#B13479",
        # "green",
        "#3B98CE",
        # "#F0E442",
        "#560DAA"
    ],
    linestyle=[
        "-",                   # Solid (Black)
        "--",                  # Dashed (#D55E00)
        (0, (2, 1.5)),         # Denser dots: 2 points ink, 1.5 points space (replaces ":")
        "-.",                  # Dash-dot (#B13479)
        (0, (5, 1)),           # Densely dashed (#3B98CE)
        (0, (3, 1, 1, 1))      # Densely dash-dotted (#560DAA)
    ]
)

## ==============================================================================
## Shared Parameters (actively sourced from parameters.txt via parameters.py)
## ==============================================================================
# gamma, obs_dist, nxy, m0, R, obs_dist_gu_sgrA, obs_dist_gu_m87, uas_conFactor, nSlots
# are loaded from parameters.txt via `from parameters import *`
obs_dist = obs_dist_sgrA # type: ignore
## =============================x=====================================================x=====================

def pizza_plot(ax,i,k, shadows, labels, theta0 = 0, wedge_angle = 60, em =2, lim_probed = 9, label = True, diff = False, default = False):
    """
    Generate composite polar wedge ("pizza") plot of 2D shadow intensity contrast maps.

    Partitions a 2D polar image into angular sectors (wedges) of width `wedge_angle` degrees,
    displaying multiple black hole shadow images on an `afmhot` colormap across different
    accretion boundary parameters. Includes a colorbar, text labels, ISCO radius guide, and
    peak emission circle.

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
        Text labels for each wedge (typically indicating accretion parameter R_in values).
    theta0 : float, optional
        Starting angular orientation offset in degrees. Default is 0.
    wedge_angle : float, optional
        Angular aperture of each wedge in degrees. Default is 60.
    em : int or str, optional
        Emissivity model identifier (power-law exponent or 'x'). Default is 2.
    lim_probed : float, optional
        Radial field-of-view limit in gravitational units (GM/c^2). Default is 9.
    label : bool, optional
        Whether to display text annotations inside each angular sector. Default is True.
    diff : bool, optional
        If True, formats colorbar label for relative difference maps; otherwise for intensity contrast. Default is False.
    default : bool, optional
        Flag for default labeling / formatting adjustments. Default is False.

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
            vmin=vmin,
            vmax=vmax
            # norm = LogNorm(vmin=vmin, vmax=vmax)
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
        if em == 2:
            cbar.ax.yaxis.set_major_locator(MultipleLocator(2))
            cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        elif em == 'x':
            cbar.ax.yaxis.set_major_locator(MultipleLocator(8))
            cbar.ax.yaxis.set_minor_locator(MultipleLocator(2))
        else:
            cbar.ax.yaxis.set_major_locator(MultipleLocator(5))
            cbar.ax.yaxis.set_minor_locator(MultipleLocator(1))

    cbar.outline.set_linewidth(1.2)

    ## labels for Rin parameter:
    # labels = ["2", r"$\mathbf{3^{\plus}}$", "3.6", "3.8\n"+"[M87]", "5", "6"]

    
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

### Intensity profiles plots

## Outer emission truncation radius (Considering cosine tapering)
r0 = 100
r1 = 101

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

def intensity_profile(ax,i,k, em, shadowR3 = None, figUse = True):
    """
    Compute and plot radial intensity contrast profiles for a Schwarzschild black hole.

    Evaluates ray-traced intensity profiles in parallel across multiple innermost accretion
    boundaries R = [2, 3, 3.6, 3.8, 5, 6] in gravitational units (GM/c^2), normalizes by
    the zero-impact-parameter intensity I(0) to obtain intensity contrast C(xi) = I(xi) / I(0),
    and plots the profiles vs. impact parameter xi on ax[i, k].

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
        If True, impact parameters are sampled along the row containing the maximum intensity
        of `shadowR3`. If False, a uniform radial grid of 1000 points is used. Default is True.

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

    nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
    b_probed = np.zeros(nxy)
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(1000):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))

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

        b = np.array([x[0] for x in results])
        intensity = np.array([x[1] for x in results])

        if j == 0:
            ax[i,k].plot(b, intensity/intensity[0], lw = 2.5, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}', zorder = i)
        else:   
            ax[i,k].plot(b, intensity/intensity[0], lw = 2, label=f'{r_cut}', zorder = j)

    if em == 2:     
        ax[i,k].yaxis.set_major_locator(MultipleLocator(2))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(0.5))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    elif em == 'x':
        ax[i,k].yaxis.set_major_locator(MultipleLocator(8))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(2))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5)) 
    else:     
        ax[i,k].yaxis.set_major_locator(MultipleLocator(5))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if em =='x':
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
        ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    else:
        ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=14)
        ax[i,k].set_ylabel(r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)

    ax[i,k].set_xlim([4,9])
    ax[i,k].set_ylim(bottom = 1)

    ax[i,k].hlines(y=10, xmin=0, xmax=10, colors="#212CCE",lw=1.5,  zorder = 0)

    ax[i,k].vlines(x=5.5, ymin = 0, ymax=ax[i,k].get_ylim()[1], colors='#B13479', lw=2, zorder = 1)
    ax[i,k].axvspan(5.35,5.75, color = '#B13479', alpha=0.2, zorder = 1) ## alpha = 11+0.5 and 11-0.3 EHT L1 paper

    ax[i,k].vlines(x=5.4, ymin = 0, ymax= ax[i,k].get_ylim()[1], colors= "#0D8817", lw = 2, zorder = 0)
    ax[i,k].axvspan(4.36,6.04, color = "#0D8817", alpha=0.06, zorder = 0) ## EHT IV paper for SgR A*

    if em =='x':
        ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, r"[ $j_\nu \text{~} r^{-4}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)
    else:
        ax[i,k].text(0.15,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    if em == 'x':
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
    
    return ax

## ================================x===================================x=================================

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

def intensity_profile_jmn1(ax,i,k, em, shadowR3 = None, figUse = True):
    """
    Compute and plot radial intensity contrast profiles for JMN-1 naked singularity.

    Evaluates ray-traced intensity profiles in parallel for the JMN-1 metric across multiple
    innermost accretion boundaries R = [1e-3, 3, 3.6, 3.8, 5, 6] in gravitational units (GM/c^2),
    normalizes by the central intensity I(0) to obtain intensity contrast C(xi) = I(xi) / I(0),
    and plots the profiles vs. impact parameter xi on ax[i, k].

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
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    figUse : bool, optional
        If True, impact parameters are sampled along the row containing the maximum intensity
        of `shadowR3`. If False, a uniform radial grid is used. Default is True.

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

    # b_probed = np.append(0,np.linspace(4,9,1000)).tolist()   ## Impact parameters for which intensities are probed.
    nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
    b_probed = np.zeros(nxy)
    pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

    if figUse:
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        for m in range(1000):
            b_probed[m] = np.round(np.sqrt((0.5 * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)

    ## Metric parameters
    m0 = 0.7
    
    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))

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

        b = np.array([x[0] for x in results])
        intensity = np.array([x[1] for x in results])
        
        # if r_cut == 3:
        #     print(intensity[0])
        # print(intensity/intensity[0])

        if j == 0:
            ax[i,k].plot(b, intensity/intensity[0], lw = 2.5, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}', zorder = i)
        else:   
            ax[i,k].plot(b, intensity/intensity[0], lw = 2, label=f'{r_cut}', zorder = j)

        # if j == 0:
        #     ax[i,k].plot(b[1:], intensity[1:]/intensity[0], lw = 2.5, label=r'$\mathrm{R}_{in}$ = ' + f'{r_cut}', zorder = i)
        # else:   
        #     ax[i,k].plot(b[1:], intensity[1:]/intensity[0], lw = 2, label=f'{r_cut}', zorder = j)

    if em == 2:     
        ax[i,k].yaxis.set_major_locator(MultipleLocator(2))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(0.5))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    elif em == 'x':
        ax[i,k].yaxis.set_major_locator(MultipleLocator(8))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(2))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))
    
    else:     
        ax[i,k].yaxis.set_major_locator(MultipleLocator(5))
        ax[i,k].yaxis.set_minor_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_major_locator(MultipleLocator(1))
        ax[i,k].xaxis.set_minor_locator(MultipleLocator(0.5))

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if em =='x':
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=14)
        ax[i,k].set_ylabel("Intensity contrast\n" + r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    else:
        ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=14)
        ax[i,k].set_ylabel(r"$\mathcal{C} = \mathcal{I}(\xi)/\mathcal{I}(0)$", fontsize=14)
    # ax.set_title(f"Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows, $M_{0}$ = {m0}", fontsize=18)
    ax[i,k].set_xlim([4,9])
    ax[i,k].set_ylim(bottom = 1)

    ax[i,k].hlines(y=10, xmin=0, xmax=10, colors="#212CCE",lw=1.5,  zorder = 0)

    ax[i,k].vlines(x=5.5, ymin = 0, ymax=ax[i,k].get_ylim()[1], colors='#B13479', lw=2, zorder = 1)
    ax[i,k].axvspan(5.35,5.75, color = '#B13479', alpha=0.2, zorder = 1) ## alpha = 11+0.5 and 11-0.3 EHT L1 paper

    ax[i,k].vlines(x=5.4, ymin = 0, ymax= ax[i,k].get_ylim()[1], colors= "#0D8817", lw = 2, zorder = 0)
    ax[i,k].axvspan(4.36,6.04, color = "#0D8817", alpha=0.06, zorder = 0) ## EHT IV paper for SgR A*

    gamma = m0/(1-m0)
    if em =='x':
        ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.24,0.83, fr"[ $j_\nu \propto r^{{{-round(3+gamma/2,2)}}}$]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 12.5)
    else:
        ax[i,k].text(0.15,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
        ax[i,k].text(0.22,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    if em == 'x':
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
    
    return ax


def intensity_profile_diff(ax,i,k, em, label_given, shadowR3 = None, r_cut = 2, figUse = True, default = False):
    """
    Compute and plot relative intensity difference between JMN-1 and Schwarzschild spacetimes.

    Evaluates ray-traced intensities for both JMN-1 (R_in = 1e-3, M_0 = 0.7) and Schwarzschild
    (R_in = r_cut) across impact parameters, and plots the relative intensity difference:
        C_R(xi) = (I_JMN1(xi) - I_Sch(xi)) / I_Sch(xi)
    as a function of impact parameter xi on ax[i, k].

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for custom emissivity, or integer index for j_nu ∝ r^(-em)).
    label_given : str
        Label for the plotted relative difference curve in the legend.
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    r_cut : float, optional
        Innermost accretion boundary R_in (GM/c^2) for the Schwarzschild black hole. Default is 2.
    figUse : bool, optional
        If True, samples impact parameters relative to maximum intensity in `shadowR3`.
        If False, samples over a uniform grid. Default is True.
    default : bool, optional
        If True, applies default annotations and legend styling. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the relative difference curve.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

    # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    # b_probed = np.append(0,np.linspace(4,9,1000)).tolist()   ## Impact parameters for which intensities are probed.
    if figUse:
        nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
        pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

        b_probed = np.zeros(nxy)
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        b_probed = np.append(0,np.linspace(4,9,500))

    ## Metric parameters
    M = [0.7]
    ## Accretion parameters
    # R = [2,3, 3.6, 3.8, 5, 6] # Innermost boundary within which jv = 0
    R = [r_cut] # Innermost boundary within which jv = 0

    ## Plotting routine
    # fig, ax = plt.subplots(1,1, figsize = (8,6))
    for m0 in M:
        if em == 'x':
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b, obs_dist_gu_sgrA, 1e-3, m0, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b, obs_dist_gu_sgrA, 1e-3, em, m0, r0, r1) for b in b_probed])
            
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


            b = np.array([x[0] for x in results_sch])
            intensity_jmn1 = np.array([x[1] for x in results_jmn1])
            intensity_sch = np.array([x[1] for x in results_sch])
            
            ax[i,k].plot(b, np.divide((intensity_jmn1 - intensity_sch), intensity_sch), lw = 2, label = label_given, zorder = j)

    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if k == 0:
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=17)
        ax[i,k].set_ylabel("Relative difference\n" + r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=19)
    else:
        ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=17)
        ax[i,k].set_ylabel(r"$\mathcal{C}_R(\xi)$", fontsize=19)

    ax[i,k].set_xlim([4,6])
    
    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.3,
            ncol = 1,
            columnspacing = 1,
            loc = 'upper right',
            bbox_to_anchor = (0.98,0.92),
            fontsize = 14)
        
    gamma = m0/(1-m0)  
    if default:
        if r_cut == 3.6 or r_cut == 3.8:
            ax[i,k].text(0.26,0.74, r"$R_{in}$ = "+f"{r_cut}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 14, family = 'monospace')
        else:
            ax[i,k].text(0.2,0.74, r"$R_{in}$ = "+f"{r_cut}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 14, family = 'monospace')

        if em =='x':
            ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
            ax[i,k].text(0.24,0.83, fr"[ $j_\nu \propto r^{{{-round(3+gamma/2,2)}}}$]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 12.5)
        else:
            ax[i,k].text(0.15,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
            ax[i,k].text(0.22,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    
        if k == 0:
            ax[i,k].legend(frameon = True,
                    fancybox = True,
                    framealpha = 1,
                    borderpad = 0.5,
                    labelspacing = 0.3,
                    handlelength = 1.5,
                    ncol = 1,
                    columnspacing = 1,
                    loc = 'upper right',
                    bbox_to_anchor = (0.97,0.92),
                    fontsize = 12)
    
    return ax


def intensity_profile_diff_for_M0_variation(ax,i,k, em, shadowR3 = None, r_cut = 2, figUse = True, default = False):
    """
    Compute and plot relative intensity difference for varying JMN-1 parameter M_0.

    Evaluates ray-traced intensities for Schwarzschild (R_in = r_cut) and compares against
    JMN-1 spacetimes across multiple values of the matching parameter M_0 in [0.67, 0.7, 0.75, 0.79],
    plotting the relative intensity difference:
        C_R(xi) = (I_JMN1(xi) - I_Sch(xi)) / I_Sch(xi)
    as a function of impact parameter xi on ax[i, k].

    Parameters
    ----------
    ax : numpy.ndarray of matplotlib.axes.Axes
        2D grid of matplotlib subplot axes.
    i : int
        Subplot row index.
    k : int
        Subplot column index.
    em : int or str
        Emissivity model identifier ('x' for custom emissivity, or integer index for j_nu ∝ r^(-em)).
    shadowR3 : numpy.ndarray, optional
        Pre-computed 2D shadow intensity array used when `figUse=True`. Default is None.
    r_cut : float, optional
        Innermost accretion boundary R_in (GM/c^2) for the Schwarzschild black hole. Default is 2.
    figUse : bool, optional
        If True, samples impact parameters relative to maximum intensity in `shadowR3`.
        If False, samples over a uniform grid. Default is True.
    default : bool, optional
        If True, applies default annotations and legend styling. Default is False.

    Returns
    -------
    ax : numpy.ndarray of matplotlib.axes.Axes
        Updated subplot axes grid containing the M_0 variation comparison curves.

    Raises
    ------
    ValueError
        If `figUse` is True but `shadowR3` is None.
    """

     # Check if figUse is True but the array wasn't provided
    if figUse and shadowR3 is None:
        raise ValueError("shadowR3 numpy array must be provided when figUse is True.")
    
    # b_probed = np.append(0,np.linspace(4,9,1000)).tolist()   ## Impact parameters for which intensities are probed.
    if figUse:
        nxy = np.shape(shadowR3)[0] // 2 ## Import shadow intensity array for r_cut = 3
        pixel_length = 9/nxy  ## pixel lenth is determined at time of generation

        b_probed = np.zeros(nxy)
        a = shadowR3[nxy:2*nxy, nxy:2*nxy]
        row,_ = np.unravel_index(np.argmax(a), np.shape(a))

        for m in range(nxy):
            b_probed[m] = np.round(np.sqrt(((row + 0.5) * pixel_length)**2 + ((m + 0.5) * pixel_length)**2),12)
        b_probed = np.append(np.round(np.sqrt((0.5 * pixel_length)**2 + (0.5 * pixel_length)**2),12), b_probed)
    
    else:
        b_probed = np.append(0,np.linspace(4,9,500))

    ## Metric parameters
    M = [0.67, 0.7, 0.75, 0.79]
    ## Accretion parameters
    # R = [2,3, 3.6, 3.8, 5, 6] # Innermost boundary within which jv = 0
    R = [r_cut] # Innermost boundary within which jv = 0

    ## Plotting routine
    
    for m0 in M:
        if em == 'x':
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1_jx, [(b, obs_dist_gu_sgrA, 1e-3, m0, r0, r1) for b in b_probed])
        else:
            with mp.Pool(nSlots) as pool:
                results_jmn1 = pool.starmap(compute_intensity_jmn1, [(b, obs_dist_gu_sgrA, 1e-3, em, m0, r0, r1) for b in b_probed])
            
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


            b = np.array([x[0] for x in results_sch])
            intensity_jmn1 = np.array([x[1] for x in results_jmn1])
            intensity_sch = np.array([x[1] for x in results_sch])
            
            ax[i,k].plot(b, np.divide((intensity_jmn1 - intensity_sch), intensity_sch), lw = 2, label = rf'$\mathcal{{M}}_{{0}} = {m0}$', zorder = j)


    ax[i,k].tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True)
    ax[i,k].tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True)
    ax[i,k].tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14)
    ax[i,k].tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14)

    if k == 0:
        ax[i,k].set_xlabel('Impact parameter\n' + r'($\xi$; GM/$c^{2}$ units)', fontsize=17)
        ax[i,k].set_ylabel("Relative difference\n" + r"$\mathcal{C}_R = \frac{\Delta\mathcal{I}_{JMN1 - Sch}}{\mathcal{I}_{Sch}}$", fontsize=19)
    else:
        ax[i,k].set_xlabel(r'$\xi$[M]', fontsize=17)
        ax[i,k].set_ylabel(r"$\mathcal{C}_R(\xi)$", fontsize=19)

    ax[i,k].set_xlim([4,6])
    
    
    ax[i,k].legend(frameon = True,
            fancybox = True,
            framealpha = 1,
            borderpad = 0.5,
            labelspacing = 0.3,
            handlelength = 1.3,
            ncol = 1,
            columnspacing = 1,
            loc = 'upper right',
            bbox_to_anchor = (0.98,0.92),
            fontsize = 14)
        
    gamma = m0/(1-m0)  
    if default:
        if r_cut == 3.6 or r_cut == 3.8:
            ax[i,k].text(0.26,0.74, r"$R_{in}$ = "+f"{r_cut}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 14, family = 'monospace')
        else:
            ax[i,k].text(0.2,0.74, r"$R_{in}$ = "+f"{r_cut}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 14, family = 'monospace')

        if em =='x':
            ax[i,k].text(0.15,0.92, f"em.1", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
            ax[i,k].text(0.24,0.83, fr"[ $j_\nu \propto r^{{{-round(3+gamma/2,2)}}}$]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 12.5)
        else:
            ax[i,k].text(0.15,0.92, f"em.{5-em}", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 15, family = 'monospace')
            ax[i,k].text(0.22,0.83, fr"[ $j_\nu \propto r^{{{-em}}}$ ]", transform = ax[i,k].transAxes, ha = 'right', va = 'top', fontsize = 13)

    
        if k == 0:
            ax[i,k].legend(frameon = True,
                    fancybox = True,
                    framealpha = 1,
                    borderpad = 0.5,
                    labelspacing = 0.3,
                    handlelength = 1.5,
                    ncol = 1,
                    columnspacing = 1,
                    loc = 'upper right',
                    bbox_to_anchor = (0.97,0.92),
                    fontsize = 12)
    
    return ax

