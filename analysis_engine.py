## Importing libraries

import astropy.units as u
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LogNorm
import multiprocessing
import os

# import importlib
# from einsteinpy.rays import shadow 
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# # importlib.reload(Shadow)
from rays import Shadow 
from rays.shadow_plotter import ShadowPlotter  # re-import to update the class definition
from rays.shadow_jmn1 import Shadow_JMN1 

# from plotting.shadow import ShadowPlotter
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable

## Parameter definitions
m0 = 0.7
nSlots = 18
sig = 2 # gaussian standarad deviation for blurring image
bg_color = 'white'
line_color = 'black'
lim = 8
lw = 0.5 #Linewidth for plotting circles

# shadow_sch.smoothen(points=10000)

# if np.sum(np.isnan(shadow_sch.intensity))!=0:
#     raise ValueError("Integration issue in Schwarschild ray tracing!")
#     print(np.sum(np.isnan(shadow_sch.intensity)))
# limits = [0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001]

# limits = [0.1] # for M0=0.6
limits = [0.0001] # for M0>2/3

for l in limits:
    shadow_jmn1 = Shadow_JMN1(mass = 1*u.kg, fov=12*u.km, n_rays = 4000, M0=m0, limit = l)
    shadow_sch = Shadow(mass = 1*u.kg, fov=12*u.km, n_rays = 4000, limit = l)
    
    shadow_sch.intensity = np.array(shadow_sch.intensity)
    shadow_sch.fb1 = np.array(shadow_sch.fb1)
    non_nan_flag = ~np.isnan(shadow_sch.intensity)
    print(f"non nan values in Sch intensity: {np.sum(non_nan_flag)}")
    shadow_sch.intensity = shadow_sch.intensity[non_nan_flag]
    shadow_sch.fb1 = shadow_sch.fb1[non_nan_flag]
    min_sch_intensity = np.min(shadow_sch.intensity)
    max_sch_intensity = np.max(shadow_sch.intensity)

    shadow_jmn1.intensity = np.array(shadow_jmn1.intensity)
    shadow_jmn1.fb1 = np.array(shadow_jmn1.fb1)
    non_nan_flag = ~np.isnan(shadow_jmn1.intensity)
    print(f"non nan values in JMN1 intensity: {np.sum(non_nan_flag)}")
    shadow_jmn1.intensity = shadow_jmn1.intensity[non_nan_flag]
    shadow_jmn1.fb1 = shadow_jmn1.fb1[non_nan_flag]
    min_jmn1_intensity = np.min(shadow_jmn1.intensity)
    max_jmn1_intensity = np.max(shadow_jmn1.intensity)

    # min_intensity = min(min_sch_intensity, min_jmn1_intensity)
    min_intensity = 0
    max_intensity = max(max_sch_intensity, max_jmn1_intensity)

    # shadow_jmn1.smoothen(points=10000)

    # if np.sum(np.isnan(shadow_jmn1.intensity))!=0:
    #     print(np.sum(np.isnan(shadow_jmn1.intensity)))
    #     raise ValueError("Integration issue in JMN1 ray tracing!")
        
    ## Generating line plots
    ##==============================================================================================================
    # 1. Schwarszchild metric plot

    print("Generating Schwarszchild blackhole intensity profile ....")
    obj_sch = ShadowPlotter(shadow=shadow_sch, is_line_plot=True)
    ax_ipro, fig_ipro = obj_sch.plot() 
    ax_ipro.set_xlabel(r'Impact parameter (b) in GM$c^{-2}$ units', fontsize=15)
    ax_ipro.set_ylabel('Intensity\n(arbitrary units)', fontsize=15)

    ax_ipro.set_xlim(-lim, lim)
    ax_ipro.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_ipro.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax_ipro.xaxis.set_major_locator(MultipleLocator(2))
    ax_ipro.xaxis.set_minor_locator(MultipleLocator(0.5))

    ax_ipro.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=True, top=False, left=True, right=True, color = line_color)
    ax_ipro.tick_params(axis='x', which='minor', direction='in', width=0.75, length=2, top=True, color = line_color)
    ax_ipro.tick_params(axis='both', which='major', direction='in', width=1, length=9, bottom=True, top=False, left=True, right=True, labelsize=13, color = line_color)
    ax_ipro.tick_params(axis='x', which='major', direction='in', width=1, length=4.5, top=True, labelsize=13, color = line_color)

    ax_ipro.grid(True, linestyle='-', linewidth=0.5, alpha=0.5)
    ax_ipro.set_title('Intensity profile of Optically Thin\nSpherical Accretion in Schwarzschild\n Spacetime', fontsize=18)

    # Set black background for figure and axes
    fig_ipro.patch.set_facecolor(bg_color)
    ax_ipro.set_facecolor(bg_color)

    # Set spine colors to white
    for spine in ax_ipro.spines.values():
        spine.set_color(line_color)

    # Set label and tick colors to white
    ax_ipro.xaxis.label.set_color(line_color)
    ax_ipro.yaxis.label.set_color(line_color)
    ax_ipro.title.set_color(line_color)

    ax_ipro.tick_params(colors=line_color)  # ticks and tick labels

    # Optionally set grid lines to white or light gray for visibility
    ax_ipro.grid(True, linestyle='-', linewidth=0.5, alpha=0.3, color=line_color)

    fig_ipro.savefig("figures/intensity_p_schbh.png", format="png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    # obj_sch.show()

    # 2. JMN-1 Naked singularity plot

    print("Generating JMN1 naked singularity intensity profile ....")
    obj_jmn1 = ShadowPlotter(shadow=shadow_jmn1, is_line_plot=True)
    ax_ipro, fig_ipro = obj_jmn1.plot() 
    ax_ipro.set_xlabel(r'Impact parameter (b) in GM$c^{-2}$ units', fontsize=15)
    ax_ipro.set_ylabel('Intensity\n(arbitrary units)', fontsize=15)

    ax_ipro.set_xlim(-lim, lim)

    if m0<2/3:
        ax_ipro.set_ylim(0,2.5)

    ax_ipro.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_ipro.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax_ipro.xaxis.set_major_locator(MultipleLocator(2))
    ax_ipro.xaxis.set_minor_locator(MultipleLocator(0.5))

    ax_ipro.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=True, top=False, left=True, right=True, color = line_color)
    ax_ipro.tick_params(axis='x', which='minor', direction='in', width=0.75, length=2, top=True, color = line_color)
    ax_ipro.tick_params(axis='both', which='major', direction='in', width=1, length=9, bottom=True, top=False, left=True, right=True, color = line_color, labelsize=13)
    ax_ipro.tick_params(axis='x', which='major', direction='in', width=1, length=4.5, top=True, color = line_color, labelsize=13)

    ax_ipro.grid(True, linestyle='-', linewidth=0.5, alpha=0.5)
    ax_ipro.set_title(f'Intensity profile of Optically Thin\nSpherical Accretion in JMN-1\n Spacetime, $M_{0}$ = {m0}', fontsize=18)

    # Set black background for figure and axes
    fig_ipro.patch.set_facecolor(bg_color)
    ax_ipro.set_facecolor(bg_color)

    # Set spine colors to white
    for spine in ax_ipro.spines.values():
        spine.set_color(line_color)

    # Set label and tick colors to white
    ax_ipro.xaxis.label.set_color(line_color)
    ax_ipro.yaxis.label.set_color(line_color)
    ax_ipro.title.set_color(line_color)

    ax_ipro.tick_params(colors=line_color)  # ticks and tick labels

    # Optionally set grid lines to white or light gray for visibility
    ax_ipro.grid(True, linestyle='-', linewidth=0.5, alpha=0.3, color=line_color)

    fig_ipro.savefig(f"figures/intensity_p_jmn1_{m0}.png", format="png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    # obj_jmn1.show()





    ##==============================================================================================================
    ## Generating intensity maps

    # 1. Schwarszchild metric plot

    print("Generating Schwarszchild blackhole intensity map ....")
    obj_sch = ShadowPlotter(shadow=shadow_sch, is_line_plot=False)
    ax,fig = obj_sch.plot()

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)

    intensity = shadow_sch.intensity
    cmap = plt.cm.afmhot
    # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))  # Normalize intensity for color mapping
    norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)  # Normalize intensity for color mapping

    # Add colorbar manually using ScalarMappable
    sm = ScalarMappable(cmap=cmap)
    sm.set_array(intensity)  # Assign the array of intensities to ScalarMappable
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(label='Intensity (arbitrary units)', fontsize=15, color=line_color)  # <-- Set label color
    cbar.ax.tick_params(labelsize=13, labelcolor = line_color)  # Correct way to set tick label font size
    # cbar.ax.yaxis.set_major_locator(MultipleLocator(0.1))
    # cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    cbar.ax.tick_params(axis='y', which='minor', direction='out', width=0.75, length=4, color = line_color)
    cbar.ax.tick_params(axis='y', which='major', direction='out', width=1, length=7, color = line_color)

    radii = np.array(shadow_sch.fb1)

    # Colormap and normalization
    cmap = plt.cm.afmhot

    # Compute colors for each radius
    colors = [cmap(norm(val)) for val in intensity]
    theta = np.linspace(0, 2*np.pi, len(shadow_sch.fb1))

    # -----------------------------
    def compute_circle_coords(r, theta):
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y

    # -----------------------------
    # Prepare arguments for parallel computation
    # -----------------------------
    args = [(r, theta) for r in radii]

    # -----------------------------
    # Parallel computation of (x, y) for each circle
    # -----------------------------

    # iterations_per_process = 100
    with multiprocessing.Pool(nSlots) as pool:
        results = pool.starmap(compute_circle_coords, args)

    # -----------------------------
    # Plot all circles in Cartesian coordinates
    # ----------------------------
    for (x, y), color in zip(results, colors):
        ax.plot(x, y, color=color, linewidth=lw, zorder=1)


    # theta1 = np.linspace(0, 2 * np.pi, len(shadow_sch.fb1))
    # shadow_sch.r1, shadow_sch.theta1 = np.meshgrid(shadow_sch.fb1, theta1, sparse = True)
    # shadow_sch.values1 = np.ones((len(shadow_sch.intensity),1)) * shadow_sch.intensity
    
    # xx = shadow_sch.r1 * np.cos(shadow_sch.theta1)
    # yy = shadow_sch.r1 * np.sin(shadow_sch.theta1)

    # ax.pcolormesh(xx, yy, shadow_sch.values1, norm = norm , cmap=plt.cm.afmhot, shading="gouraud")

    # Set black background for figure and axes
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Set spine colors to white
    for spine in ax.spines.values():
        spine.set_color(line_color)

    # Set label and tick colors to white
    ax.xaxis.label.set_color(line_color)
    ax.yaxis.label.set_color(line_color)
    
    ax.title.set_color(line_color)

    ax.tick_params(colors=line_color)  # ticks and tick labels

    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

    ax.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)

    ax.set_xlabel(r'X (GM$c^{-2}$ units)', fontsize=15)
    ax.set_ylabel(r'Y (GM$c^{-2}$ units)', fontsize=15)
    ax.set_title('Black Hole Shadow for Schwarzschild\nBlack Hole with Optically Thin\nSpherical Accretion', fontsize=18)

    fig.savefig("figures/bh_shadow.png", format="png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    # obj_sch.show()

    # 2. JMN-1 Naked singularity
    print("Generating JMN1 naked singularity intensity map ....")
    obj_jmn1 = ShadowPlotter(shadow=shadow_jmn1, is_line_plot=False)
    ax,fig = obj_jmn1.plot()

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    # ax.axis('off')

    # Add colorbar
    # Add colorbar manually using a ScalarMappable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)

    intensity = shadow_jmn1.intensity
    cmap = plt.cm.afmhot

    if m0<2/3:
        # norm = LogNorm(vmin=np.min(intensity), vmax=np.max(intensity))
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))
        norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)
    else:
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))  # Normalize intensity for color mapping
        norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)

    # Add colorbar manually using ScalarMappable
    sm = ScalarMappable(cmap=cmap)
    sm.set_array(intensity)  # Assign the array of intensities to ScalarMappable
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(label='Intensity (arbitrary units)', fontsize=15, color= line_color)  # <-- Set label color
    cbar.ax.tick_params(labelsize=13, labelcolor = line_color)  # Correct way to set tick label font size
    # cbar.ax.yaxis.set_major_locator(MultipleLocator(0.1))
    # cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    cbar.ax.tick_params(axis='y', which='minor', direction='out', width=0.75, length=4, color = line_color)
    cbar.ax.tick_params(axis='y', which='major', direction='out', width=1, length=7, color = line_color)

    radii = np.array(shadow_sch.fb1)

    # Colormap and normalization
    cmap = plt.cm.afmhot

    # Compute colors for each radius
    colors = [cmap(norm(val)) for val in intensity]
    theta = np.linspace(0, 2*np.pi, len(shadow_jmn1.fb1))

    # -----------------------------
    # Prepare arguments for parallel computation
    # -----------------------------
    args = [(r, theta) for r in radii]

    # -----------------------------
    # Parallel computation of (x, y) for each circle
    # -----------------------------

    # iterations_per_process = 100
    with multiprocessing.Pool(nSlots) as pool:
        results = pool.starmap(compute_circle_coords, args)

    # -----------------------------
    # Plot all circles in Cartesian coordinates
    # ----------------------------
    for (x, y), color in zip(results, colors):
        ax.plot(x, y, color=color, linewidth=lw, zorder=1)


    # theta1 = np.linspace(0, 2 * np.pi, len(shadow_jmn1.fb1))
    # shadow_jmn1.r1, shadow_jmn1.theta1 = np.meshgrid(shadow_jmn1.fb1, theta1, sparse = True)
    # shadow_jmn1.values1 = np.ones((len(shadow_jmn1.intensity),1)) * shadow_jmn1.intensity

    # xx = shadow_jmn1.r1 * np.cos(shadow_jmn1.theta1)
    # yy = shadow_jmn1.r1 * np.sin(shadow_jmn1.theta1)

    # ax.pcolormesh(xx, yy, shadow_jmn1.values1, norm = norm , cmap=plt.cm.afmhot, shading="gouraud")

    # Set black background for figure and axes
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Set spine colors to white
    for spine in ax.spines.values():
        spine.set_color(line_color)

    # Set label and tick colors to white
    ax.xaxis.label.set_color(line_color)
    ax.yaxis.label.set_color(line_color)
    ax.title.set_color(line_color)

    ax.tick_params(colors=line_color)  # ticks and tick labels

    # ax.yaxis.set_major_locator(MultipleLocator(2))
    # ax.yaxis.set_minor_locator(MultipleLocator(1))
    # ax.xaxis.set_major_locator(MultipleLocator(2))
    # ax.xaxis.set_minor_locator(MultipleLocator(1))

    ax.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)

    ax.set_xlabel(r'X (GM$c^{-2}$ units)', fontsize=15)
    ax.set_ylabel(r'Y (GM$c^{-2}$ units)', fontsize=15)
    ax.set_title(f'Shadow for JMN-1 Naked Singulairy with Optically Thin\nSpherical Accretion, $M_{0}$ = {m0}', fontsize=18)

    fig.savefig(f"figures/jmn1_shadow_{m0}.png", format="png", dpi=300, bbox_inches='tight', pad_inches=0.05)

    # obj_jmn1.show()
    ##==============================================================================================================










    ## ===================FOURIER ANALYSIS================

    ##..... Preparing FFT image for Schwarschild BH.......
    print("Preparing FFT image for Schwarschild BH.......")

    fig,ax = plt.subplots(1,1,figsize = (10,8))

    non_nan_flag = ~np.isnan(shadow_sch.intensity)

    shadow_sch.fb1 = shadow_sch.fb1[non_nan_flag]
    shadow_sch.intensity = shadow_sch.intensity[non_nan_flag]

    intensity = np.array(shadow_sch.intensity)
    radii = np.array(shadow_sch.fb1)
    # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))  # Normalize intensity for color mapping
    norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)  # Normalize intensity for color mapping

    # Colormap and normalization
    cmap = plt.cm.gray

    # Compute colors for each radius
    colors = [cmap(norm(val)) for val in intensity]
    theta = np.linspace(0, 2*np.pi, len(shadow_sch.fb1))

    # -----------------------------
    # Prepare arguments for parallel computation
    # -----------------------------
    args = [(r, theta) for r in radii]

    # -----------------------------
    # Parallel computation of (x, y) for each circle
    # ----------------------------

    # iterations_per_process = 100
    with multiprocessing.Pool(nSlots) as pool:
        results = pool.starmap(compute_circle_coords, args)

    # -----------------------------
    # Plot all circles in Cartesian coordinates
    # ----------------------------
    for (x, y), color in zip(results, colors):
        ax.plot(x, y, color=color, linewidth=lw)

    # theta1 = np.linspace(0, 2 * np.pi, len(shadow_sch.fb1))
    # shadow_sch.r1, shadow_sch.theta1 = np.meshgrid(shadow_sch.fb1, theta1, sparse = True)
    # shadow_sch.values1 = np.ones((len(shadow_sch.intensity),1)) * shadow_sch.intensity
    
    # xx = shadow_sch.r1 * np.cos(shadow_sch.theta1)
    # yy = shadow_sch.r1 * np.sin(shadow_sch.theta1)

    # pcm = ax.pcolormesh(xx, yy, shadow_sch.values1, norm = norm , cmap="gray", shading="gouraud")

    # np.savez('data/fft_input_sch_grid.npz',x = xx, y = yy, z = shadow_sch.values1)

    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect('equal')
    ax.set_axis_off()

    plt.savefig("data/fft_input_sch.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)


    ##..... Preparing FFT image for JMN-1 naked singularity.......
    print("Preparing FFT image for JMN-1 naked singularity.......")

    fig,ax = plt.subplots(1,1,figsize = (10,8))
    
    non_nan_flag = ~np.isnan(shadow_jmn1.intensity)
    
    shadow_jmn1.fb1 = shadow_jmn1.fb1[non_nan_flag]
    shadow_jmn1.intensity = shadow_jmn1.intensity[non_nan_flag]

    intensity = shadow_jmn1.intensity

    if m0<2/3:
        # norm = LogNorm(vmin=np.min(intensity), vmax=np.max(intensity))
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))
        norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)

    else:
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))  # Normalize intensity for color mapping
        norm = plt.Normalize(vmin=min_intensity, vmax=max_intensity)

    radii = np.array(shadow_jmn1.fb1)

    # Colormap and normalization
    cmap = plt.cm.gray

    # Compute colors for each radius
    colors = [cmap(norm(val)) for val in intensity]
    theta = np.linspace(0, 2*np.pi, len(shadow_jmn1.fb1))

    # -----------------------------
    # Prepare arguments for parallel computation
    # -----------------------------
    args = [(r, theta) for r in radii]

    # -----------------------------
    # Parallel computation of (x, y) for each circle
    # -----------------------------

    # iterations_per_process = 100
    with multiprocessing.Pool(nSlots) as pool:
        results = pool.starmap(compute_circle_coords, args)

    # -----------------------------
    # Plot all circles in Cartesian coordinates
    # ----------------------------
    for (x, y), color in zip(results, colors):
        ax.plot(x, y, color=color, linewidth=lw)


    # theta1 = np.linspace(0, 2 * np.pi, len(shadow_jmn1.fb1))
    # shadow_jmn1.r1, shadow_jmn1.theta1 = np.meshgrid(shadow_jmn1.fb1, theta1, sparse = True)
    # shadow_jmn1.values1 = np.ones((len(shadow_jmn1.intensity),1)) * shadow_jmn1.intensity
    
    # xx = shadow_jmn1.r1 * np.cos(shadow_jmn1.theta1)
    # yy = shadow_jmn1.r1 * np.sin(shadow_jmn1.theta1)

    # pcm = ax.pcolormesh(xx, yy, shadow_jmn1.values1, norm = norm , cmap="gray", shading="gouraud")

    # np.savez('data/fft_input_jmn1_grid.npz',x = xx, y = yy, z = shadow_jmn1.values1)

    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect('equal')
    ax.set_axis_off()

    plt.savefig(f"data/fft_input_jmn1_{m0}.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    ## Hang tight! Processing Fast fourier transform.....
    print("Hang tight! Processing Fast Fourier Transforms.....")













    ## Schwarschild blackhole

    ## ============ Introduce blurring here!==========================================================================
    # sch_input_noblur = 
    sch_input = np.array(Image.open('data/fft_input_sch.png').convert("L"), dtype=np.float64)
    # sch_input = gaussian_filter(sch_input_noblur, sigma=sig, mode='reflect')
    ## =============================================================================================================== 

    ## Saving the blurred image
    fig,ax = plt.subplots(1,1,figsize = (10,8))
    ax.imshow(sch_input, cmap="gray", origin="lower")
    ax.set_aspect('equal')
    ax.set_axis_off()

    # plt.savefig(f"data/fft_input_sch_blurred.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)
    plt.savefig(f"data/fft_input_sch.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    sch_input_nomean = sch_input - np.mean(sch_input)
    # I_nomean = I

    fft = np.fft.fft2(sch_input_nomean)
    fft_sch_shifted = np.fft.fftshift(fft)
    mag_fft_sch = np.abs(fft_sch_shifted)
    phase_fft_sch = np.angle(fft_sch_shifted)

    # --------------------------------------------------
    # Image-plane extent (physical space)
    # --------------------------------------------------
    L = 12.0  # image spans -6 to +6
    extent_img = [-L/2, L/2, -L/2, L/2]

    # --------------------------------------------------
    # Fourier-plane extent (spatial frequency)
    # --------------------------------------------------
    ny, nx = sch_input_nomean.shape
    dx = L / nx
    dy = L / ny

    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    extent_fft = [fx[0], fx[-1], fy[0], fy[-1]]

    # ==================================================
    # FIGURE 1 — Image plane
    # ==================================================
    fig1, ax1 = plt.subplots(figsize=(6, 6))

    ax1.imshow(
        sch_input_nomean,
        cmap="gray",
        origin="lower",
        extent=extent_img
    )
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ (GM/$c^2$)",fontsize = 14)
    ax1.set_ylabel(r"$y$ (GM/$c^2$)",fontsize = 14)
    ax1.set_title("Ray-traced Schwarzschild\n black hole shadow simulation", fontsize = 15)

    ax1.yaxis.set_major_locator(MultipleLocator(2))
    ax1.yaxis.set_minor_locator(MultipleLocator(1))
    ax1.xaxis.set_major_locator(MultipleLocator(2))
    ax1.xaxis.set_minor_locator(MultipleLocator(1))

    ax1.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax1.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax1.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax1.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig1.savefig(
        "final_figures/shadow_sch.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig1)

    # ==================================================
    # FIGURE 2 — Fourier (uv) plane
    # ==================================================
    fig2, ax2 = plt.subplots(figsize=(6, 6))

    ax2.imshow(
        np.log1p(mag_fft_sch),
        cmap="gray",
        origin="lower",
        extent=extent_fft
    )
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_title("2D Fourier transform magnitude of\n Schwarzschild black hole shadow simulation", fontsize = 15)

    ax2.yaxis.set_major_locator(MultipleLocator(20))
    ax2.yaxis.set_minor_locator(MultipleLocator(10))
    ax2.xaxis.set_major_locator(MultipleLocator(20))
    ax2.xaxis.set_minor_locator(MultipleLocator(10))

    ax2.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax2.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax2.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax2.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig2.savefig(
        "final_figures/fft_mag_sch.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig2)

    # ## Sch BH magnitude
    # # plt.figure(figsize = (10,4))
    # fig,(ax1,ax2) = plt.subplots(1,2, figsize = (10,8))


    # ax1.imshow(sch_input_nomean, cmap="gray", origin="lower")
    # ax1.set_aspect('equal')
    # ax1.set_title("Ray-traced shadow\n simulation", fontsize = 13)
    # ax1.set_axis_off()


    # ax2.imshow(np.log1p(mag_fft_sch), cmap ='gray',origin='lower')
    # ax2.set_aspect('equal')
    # ax2.set_title("2D Fourier transform of\n shadow simulation",fontsize = 13)
    # ax2.set_axis_off()

    # plt.suptitle("Fourier magnitude analysis of Schwarzschild blackhole\n shadow for optically thin Bondi accretion.", y = 0.85, fontsize = 15)
    # plt.savefig("FFT/FFT_sch.png", format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)


    # ==================================================
    # FIGURE 3 — Fourier (uv) plane phase
    # ==================================================
    fig3, ax3 = plt.subplots(figsize=(6, 6))

    ax3.imshow(
        np.log1p(phase_fft_sch),
        cmap="gray",
        origin="lower",
        extent=extent_fft
    )

    ax3.set_aspect("equal")
    ax3.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_title("2D Fourier transform phase of\n Schwarzschild blackhole shadow simulation", fontsize = 15)

    ax3.yaxis.set_major_locator(MultipleLocator(20))
    ax3.yaxis.set_minor_locator(MultipleLocator(10))
    ax3.xaxis.set_major_locator(MultipleLocator(20))
    ax3.xaxis.set_minor_locator(MultipleLocator(10))

    ax3.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax3.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax3.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax3.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig3.savefig(
        "final_figures/fft_phase_sch.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig3)

    # ## Sch BH phase
    # fig,(ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(sch_input_nomean, cmap="gray", origin="lower")
    # ax1.set_aspect('equal')
    # ax1.set_title("Ray-traced shadow\n simulation", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(np.log1p(phase_fft_sch), cmap ='gray',origin='lower')
    # ax2.set_aspect('equal')
    # ax2.set_title("2D Fourier transform phase\n of shadow simulation",fontsize = 13)
    # ax2.set_axis_off()

    
    # plt.suptitle("Fourier phase analysis of Schwarzschild blackhole\n shadow for optically thin Bondi accretion.", y = 0.85, fontsize = 15)
    # plt.savefig("FFT/FFT_sch_phase.png", format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)























    ## JMN-1 Naked singularity

    ## ============ Introduce blurring here!==========================================================================
    # jmn1_input_noblur = 
    jmn1_input = np.array(Image.open(f'data/fft_input_jmn1_{m0}.png').convert("L"), dtype=np.float64)
    # jmn1_input = gaussian_filter(jmn1_input_noblur, sigma=sig, mode='reflect')
    ## =============================================================================================================== 

    ## Saving the blurred image
    fig,ax = plt.subplots(1,1,figsize = (10,8))
    ax.imshow(jmn1_input, cmap="gray", origin="lower")
    ax.set_aspect('equal')
    ax.set_axis_off()

    # plt.savefig(f"data/fft_input_jmn1_{m0}_blurred.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)
    plt.savefig(f"data/fft_input_jmn1_{m0}.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    # jmn1_blurred = Image.fromarray(sch_input)
    # jmn1_blurred.save(f"data/fft_input_jmn1_{m0}_blurred.png",format = 'png')

    jmn1_input_nomean = jmn1_input-np.mean(jmn1_input)
    # I_nomean = I

    fft = np.fft.fft2(jmn1_input_nomean)
    fft_jmn1_shifted = np.fft.fftshift(fft)
    mag_fft_jmn1 = np.abs(fft_jmn1_shifted)
    phase_fft_jmn1 = np.angle(fft_jmn1_shifted)

    
    # --------------------------------------------------
    # Image-plane extent (physical space)
    # --------------------------------------------------
    L = 12.0  # image spans -6 to +6
    extent_img = [-L/2, L/2, -L/2, L/2]

    # --------------------------------------------------
    # Fourier-plane extent (spatial frequency)
    # --------------------------------------------------
    ny, nx = jmn1_input_nomean.shape
    dx = L / nx
    dy = L / ny

    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    extent_fft = [fx[0], fx[-1], fy[0], fy[-1]]

    # ==================================================
    # FIGURE 1 — Image plane
    # ==================================================
    fig1, ax1 = plt.subplots(figsize=(6, 6))

    ax1.imshow(
        jmn1_input_nomean,
        cmap="gray",
        origin="lower",
        extent=extent_img
    )
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ (GM/$c^2$)",fontsize = 14)
    ax1.set_ylabel(r"$y$ (GM/$c^2$)",fontsize = 14)
    ax1.set_title("Ray-traced JMN-1\n naked singularity shadow simulation", fontsize = 15)

    ax1.yaxis.set_major_locator(MultipleLocator(2))
    ax1.yaxis.set_minor_locator(MultipleLocator(1))
    ax1.xaxis.set_major_locator(MultipleLocator(2))
    ax1.xaxis.set_minor_locator(MultipleLocator(1))

    ax1.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax1.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax1.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax1.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig1.savefig(
        f"final_figures/shadow_jmn1_{m0}.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig1)

    # ==================================================
    # FIGURE 2 — Fourier (uv) plane
    # ==================================================
    fig2, ax2 = plt.subplots(figsize=(6, 6))

    ax2.imshow(
        np.log1p(mag_fft_jmn1),
        cmap="gray",
        origin="lower",
        extent=extent_fft
    )
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_title("2D Fourier transform magnitude of\n JMN-1 naked singularity shadow simulation", fontsize = 15)

    ax2.yaxis.set_major_locator(MultipleLocator(20))
    ax2.yaxis.set_minor_locator(MultipleLocator(10))
    ax2.xaxis.set_major_locator(MultipleLocator(20))
    ax2.xaxis.set_minor_locator(MultipleLocator(10))

    ax2.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax2.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax2.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax2.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig2.savefig(
        f"final_figures/fft_mag_jmn1_{m0}.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig2)

    # ## JMN-1 magnitude
    # # plt.figure(figsize = (10,4))
    # fig,(ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(jmn1_input_nomean, cmap="gray")
    # ax1.set_aspect('equal')
    # ax1.set_title("Ray-traced shadow\n simulation", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(np.log1p(mag_fft_jmn1), cmap ='gray',origin='lower')
    # ax2.set_aspect('equal')
    # ax2.set_title("2D Fourier transform magnitude\n of shadow simulation",fontsize = 13)
    # ax2.set_axis_off()

    # plt.suptitle(f"Fourier magnitude analysis of JMN-1 Naked singularity\n shadow for optically thin Bondi accretion.\n $M_{0}$ = {m0}", y = 0.85, fontsize = 15)
    # plt.savefig(f"FFT/FFT_jmn1_{m0}.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    ## JMN-1 phase


    # ==================================================
    # FIGURE 3 — Fourier (uv) plane phase
    # ==================================================
    fig3, ax3 = plt.subplots(figsize=(6, 6))

    ax3.imshow(
        np.log1p(phase_fft_jmn1),
        cmap="gray",
        origin="lower",
        extent=extent_fft
    )

    ax3.set_aspect("equal")
    ax3.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_title("2D Fourier transform phase of\n JMN-1 naked singularity shadow simulation", fontsize = 15)

    ax3.yaxis.set_major_locator(MultipleLocator(20))
    ax3.yaxis.set_minor_locator(MultipleLocator(10))
    ax3.xaxis.set_major_locator(MultipleLocator(20))
    ax3.xaxis.set_minor_locator(MultipleLocator(10))

    ax3.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax3.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax3.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax3.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    fig3.savefig(
        f"final_figures/fft_phase_jmn1_{m0}.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig3)

    # # plt.figure(figsize = (10,4))
    # fig,(ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(jmn1_input_nomean, cmap="gray")
    # ax1.set_aspect('equal')
    # ax1.set_title("Ray-traced shadow\n simulation", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(np.log1p(phase_fft_jmn1), cmap ='gray',origin='lower')
    # ax2.set_aspect('equal')
    # ax2.set_title("2D Fourier transform phase\n of shadow simulation",fontsize = 13)
    # ax2.set_axis_off()

    # plt.suptitle(f"Fourier phase analysis of JMN-1 Naked singularity\n shadow for optically thin Bondi accretion.\n $M_{0}$ = {m0}", y = 0.85, fontsize = 15)
    # plt.savefig(f"FFT/FFT_jmn1_{m0}_phase.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)













    ## Taking absolute difference of BH and NS spacetime shadows
    print("Taking absolute difference of BH and NS spacetime shadows...")

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    # ax.axis('off')

    # Add colorbar
    # Add colorbar manually using a ScalarMappable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)

    intensity = np.abs(shadow_jmn1.intensity - shadow_sch.intensity)
    cmap = plt.cm.gray

    if m0<2/3:
        # norm = LogNorm(vmin=np.min(intensity), vmax=np.max(intensity))
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))
        norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))
    else:
        # norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))  # Normalize intensity for color mapping
        norm = plt.Normalize(vmin=np.min(intensity), vmax=np.max(intensity))

    # Add colorbar manually using ScalarMappable
    sm = ScalarMappable(cmap=cmap)
    sm.set_array(intensity)  # Assign the array of intensities to ScalarMappable
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(label='Intensity (arbitrary units)', fontsize=15, color= line_color)  # <-- Set label color
    cbar.ax.tick_params(labelsize=13, labelcolor = line_color)  # Correct way to set tick label font size
    # cbar.ax.yaxis.set_major_locator(MultipleLocator(0.1))
    # cbar.ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    cbar.ax.tick_params(axis='y', which='minor', direction='out', width=0.75, length=4, color = line_color)
    cbar.ax.tick_params(axis='y', which='major', direction='out', width=1, length=7, color = line_color)

    radii = np.array(shadow_sch.fb1)

    # Colormap and normalization
    cmap = plt.cm.gray

    # Compute colors for each radius
    colors = [cmap(norm(val)) for val in intensity]
    theta = np.linspace(0, 2*np.pi, len(shadow_jmn1.fb1))

    # -----------------------------
    # Prepare arguments for parallel computation
    # -----------------------------
    args = [(r, theta) for r in radii]

    # -----------------------------
    # Parallel computation of (x, y) for each circle
    # -----------------------------

    # iterations_per_process = 100
    with multiprocessing.Pool(nSlots) as pool:
        results = pool.starmap(compute_circle_coords, args)

    # -----------------------------
    # Plot all circles in Cartesian coordinates
    # ----------------------------
    for (x, y), color in zip(results, colors):
        ax.plot(x, y, color=color, linewidth=lw, zorder=1)


    # theta1 = np.linspace(0, 2 * np.pi, len(shadow_jmn1.fb1))
    # shadow_jmn1.r1, shadow_jmn1.theta1 = np.meshgrid(shadow_jmn1.fb1, theta1, sparse = True)
    # shadow_jmn1.values1 = np.ones((len(shadow_jmn1.intensity),1)) * shadow_jmn1.intensity

    # xx = shadow_jmn1.r1 * np.cos(shadow_jmn1.theta1)
    # yy = shadow_jmn1.r1 * np.sin(shadow_jmn1.theta1)

    # ax.pcolormesh(xx, yy, shadow_jmn1.values1, norm = norm , cmap=plt.cm.afmhot, shading="gouraud")

    # Set black background for figure and axes
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Set spine colors to white
    for spine in ax.spines.values():
        spine.set_color(line_color)

    # Set label and tick colors to white
    ax.xaxis.label.set_color(line_color)
    ax.yaxis.label.set_color(line_color)
    ax.title.set_color(line_color)

    ax.tick_params(colors=line_color)  # ticks and tick labels

    # ax.yaxis.set_major_locator(MultipleLocator(2))
    # ax.yaxis.set_minor_locator(MultipleLocator(1))
    # ax.xaxis.set_major_locator(MultipleLocator(2))
    # ax.xaxis.set_minor_locator(MultipleLocator(1))

    ax.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)

    ax.set_xlabel(r'X (GM$c^{-2}$ units)', fontsize=15)
    ax.set_ylabel(r'Y (GM$c^{-2}$ units)', fontsize=15)
    ax.set_title(f"Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows, $M_{0}$ = {m0}", fontsize=18)

    fig.savefig(f"final_figures/shadow_diff_sch_jmn1_{m0}.png", format="png", dpi=300, bbox_inches='tight', pad_inches=0.05)


    jmn1_input = np.array(Image.open(f'data/fft_input_jmn1_{m0}.png').convert("L"), dtype=np.float64)
    sch_input = np.array(Image.open('data/fft_input_sch.png').convert("L"), dtype=np.float64)

    jmn1_fft_mag = np.log1p(mag_fft_jmn1)
    sch_fft_mag = np.log1p(mag_fft_sch)

    jmn1_fft_phase = np.log1p(phase_fft_jmn1)
    sch_fft_phase = np.log1p(phase_fft_sch)

    # jmn1_fft_array = np.array(jmn1_fft)
    # sch_fft_array = np.array(sch_fft)

    fft_eta = (jmn1_fft_mag/sch_fft_mag)
    fft_diff = np.abs(jmn1_fft_mag - sch_fft_mag)
    diff = np.abs(jmn1_input - sch_input)
    fft_diff_phase = np.abs(jmn1_fft_phase - sch_fft_phase)

    # --------------------------------------------------
    # Image-plane extent (physical space)
    # --------------------------------------------------
    L = 12.0  # image spans -6 to +6
    extent_img = [-L/2, L/2, -L/2, L/2]

    # --------------------------------------------------
    # Fourier-plane extent (spatial frequency)
    # --------------------------------------------------
    ny, nx = sch_input_nomean.shape
    dx = L / nx
    dy = L / ny

    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    extent_fft = [fx[0], fx[-1], fy[0], fy[-1]]

    # # ==================================================
    # # FIGURE 1 — Image plane difference
    # # ==================================================
    # fig1, ax1 = plt.subplots(figsize=(6, 6))

    # intensity = np.abs(shadow_jmn1.intensity - shadow_sch.intensity)
    
    # ax1.imshow(
    #     diff,
    #     vmin = np.percentile(diff,0),
    #     vmax=np.percentile(diff,99.75),
    #     cmap="gray",
    #     origin="lower",
    #     extent=extent_img
    # )
    # ax1.set_aspect("equal")
    # ax1.set_xlabel(r"$x$ (GM/$c^2$)",fontsize = 14)
    # ax1.set_ylabel(r"$y$ (GM/$c^2$)",fontsize = 14)
    # ax1.set_title("Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows", fontsize = 15)

    # ax1.yaxis.set_major_locator(MultipleLocator(2))
    # ax1.yaxis.set_minor_locator(MultipleLocator(1))
    # ax1.xaxis.set_major_locator(MultipleLocator(2))
    # ax1.xaxis.set_minor_locator(MultipleLocator(1))

    # ax1.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    # ax1.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    # ax1.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    # ax1.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)


    # fig1.savefig(
    #     f"final_figures/shadow_diff_sch_jmn1_{m0}.png",
    #     dpi=300,
    #     bbox_inches="tight",
    #     transparent=False
    # )
    # plt.close(fig1)

    # ==================================================
    # FIGURE 2 — Fourier (uv) plane difference
    # ==================================================
    fig2, ax2 = plt.subplots(figsize=(6, 6))

    ax2.imshow(
        fft_diff,
        vmin = np.percentile(fft_diff,0),
        vmax=np.percentile(fft_diff,99.75),
        cmap="gray",
        origin="lower",
        extent=extent_fft,

    )
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax2.set_title("Absolute difference of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadow FFT magnitudes", fontsize = 15)

    ax2.yaxis.set_major_locator(MultipleLocator(20))
    ax2.yaxis.set_minor_locator(MultipleLocator(10))
    ax2.xaxis.set_major_locator(MultipleLocator(20))
    ax2.xaxis.set_minor_locator(MultipleLocator(10))

    ax2.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax2.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax2.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax2.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)

    fig2.savefig(
        f"final_figures/fft_mag_diff_sch_jmn1_{m0}.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig2)


    # ==================================================
    # FIGURE 3 — Fourier (uv) plane phase difference
    # ==================================================
    fig3, ax3 = plt.subplots(figsize=(6, 6))

    ax3.imshow(
        fft_diff_phase,
        cmap="gray",
        origin="lower",
        extent=extent_fft
    )

    ax3.set_aspect("equal")
    ax3.set_xlabel(r"$u$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_ylabel(r"$v$ (cycles / GM$c^{-2}$)",fontsize = 14)
    ax3.set_title("Absolute difference of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadow FFT phases", fontsize = 15)

    ax3.yaxis.set_major_locator(MultipleLocator(20))
    ax3.yaxis.set_minor_locator(MultipleLocator(10))
    ax3.xaxis.set_major_locator(MultipleLocator(20))
    ax3.xaxis.set_minor_locator(MultipleLocator(10))

    ax3.tick_params(axis='both', which='minor', direction='in', width=0.75, length=4, bottom=False, top=True, left=True, right=True, color = line_color)
    ax3.tick_params(axis='x', which='minor', direction='in', width=0.75, length=4, bottom=True, color = line_color)
    ax3.tick_params(axis='both', which='major', direction='in', width=1, length=7, bottom=False, top=True, left=True, right=True, labelsize=14, color = line_color)
    ax3.tick_params(axis='x', which='major', direction='in', width=1, length=7, bottom=True, labelsize=14, color = line_color)

    fig3.savefig(
        f"final_figures/fft_phase_diff_sch_jmn1_{m0}.png",
        dpi=300,
        bbox_inches="tight",
        transparent=False
    )
    plt.close(fig3)



    # fig, (ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(diff, cmap="gray", origin="lower")
    # ax1.set_aspect('equal')
    # ax1.set_title("Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(fft_diff, cmap="gray", origin="lower")
    # ax2.set_aspect('equal')
    # ax2.set_title("Absolute difference of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadow FFT magnitudes", fontsize = 13)
    # ax2.set_axis_off()

    # plt.suptitle(f"Comparing shadow FFTs for Schwarzschild blackhole\n and JMN-1 naked singularity spacetimes\n $M_{0}$ = {m0}", y = 0.9, fontsize = 15)
    # plt.savefig(f"FFT/FFTjmn1_{m0}_minus_FFTsch_{np.log10(l)}.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    # ## Phase
    # fig, (ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(diff, cmap="gray", origin="lower")
    # ax1.set_aspect('equal')
    # ax1.set_title("Absolute diffrence of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(fft_diff_phase, cmap="gray", origin="lower")
    # ax2.set_aspect('equal')
    # ax2.set_title("Absolute difference of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadow FFT phases", fontsize = 13)
    # ax2.set_axis_off()

    print(f"The limit is: {shadow_jmn1.limit}")
    # plt.suptitle(f"Comparing shadow FFTs for Schwarzschild blackhole\n and JMN-1 naked singularity spacetimes\n $M_{0}$ = {m0}", y = 0.9, fontsize = 15)
    # plt.savefig(f"FFT/FFTjmn1_{m0}_minus_FFTsch_{np.log10(l)}_phase.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)

    print(f'Sch intensity:{max(shadow_sch.intensity)}')
    print(f'jmn1 intensity:{max(shadow_jmn1.intensity)}')
    # ## Taking ratio of BH and NS spacetime shadows
    # print("Taking ratio of BH and NS spacetime shadows...")

    # jmn1_input = np.array(PIL.Image.open(f'data/fft_input_jmn1_{m0}.png').convert("L"))
    # sch_input = np.array(PIL.Image.open('data/fft_input_sch.png').convert("L"))

    # jmn1_fft_mag = np.log1p(mag_fft_jmn1)
    # sch_fft_mag = np.log1p(mag_fft_sch)

    # fft_eta = (jmn1_fft_mag/sch_fft_mag)
    # eta = jmn1_input/sch_input

    # fig, (ax1,ax2) = plt.subplots(1,2, figsize = (10,8))

    # ax1.imshow(np.log1p(eta), cmap="gray", origin="lower")
    # ax1.set_aspect('equal')
    # ax1.set_title("Ratio of Schwarzschild\n blackhole and JMN-1 naked\n singularity shadows", fontsize = 13)
    # ax1.set_axis_off()

    # ax2.imshow(np.log1p(fft_eta), cmap="gray", origin="lower")
    # ax2.set_aspect('equal')
    # ax2.set_title("Ratio of Schwarzschild blackhole and\n JMN-1 naked singularity shadow FFTs", fontsize = 13)
    # ax2.set_axis_off()

    # plt.suptitle("Comparing shadow FFTs for Schwarzschild blackhole\n and JMN-1 naked singularity spacetimes", y = 0.9, fontsize = 15)
    # plt.savefig(f"FFT/FFTjmn1_{m0}_by_FFTsch.png",format = 'png', dpi = 300, bbox_inches = 'tight',pad_inches = 0)