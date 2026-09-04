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



## Observer Parameters
gamma = 4.14 * 10**6  ## Blackhole mass in solar units
obs_dist = 8127 ## pc  ## Observer distance in parsec
nxy = 1000 ## Number of pixels in x and y axis


# ## Metric parameters
m0 = 0.7

## Accretion parameters
# R = [0, 2, 3, 3.6, 3.8, 5, 6] # Innermost boundary within which jv = 0
R = [2] # Innermost boundary within which jv = 0
em = 2 ## Emission model can take values from em = 2,3,4,x
# r_cut = 6 # Innermost boundary within which jv = 0

nxy = int(nxy/2)

Mbh = (4.14 * 10**6) * M_sun
dist_unit = (G*Mbh/c**2).to('pc').value
obs_dist_gu_sgrA = 8127/ dist_unit  ## Observer distance in geometrical units

# ## For M87:
Mbh = (6.5 * 10**9) * M_sun  ## With error: (6.5 +/- 0.7) x 10^9 solar mass.
dist_unit = (G*Mbh/c**2).to('pc').value
obs_dist_gu_m87 = (16.8 * 10**3)/ dist_unit  ## With error: (16.8 +/- 0.8) x 10^9 solar mass. 

uas_conFactor = ((6.191165 * 10**-8) / (2*np.pi))*gamma/(obs_dist*10**-6) ## Factor to convert 1GM/c^2 to uas. The observer distance is 
                                                           ## in Mpc. Reference paper [16] in Octopus code paper.
# shadow_obj = Shadow(mass = 1*u.kg, D=obs_dist_gu, b = 0.0001)
# shadow_obj.b = 4
# x = shadow_obj.final_intensity()
# filename = f'shadow_jmn1_{m0}'
# title = f'JMN-1 naked singularity\n shadow simulation | $M_0$ = {m0}'
filename = f'shadow_sch'
title = 'Schwarzschild black hole\n shadow simulation'

nSlots = 20

lim = 9   # 8 GM/c^2 by 8 GM/c^2 converted to uas   Previous: 10 * uas_conFactor
# shadow_obj = Shadow(mass = 1*u.kg, D=obs_dist_gu, rin = 6, b = 0.0001)   # create local instance!
# shadow_obj.b = 11.010767457357385 #112.2089/uas_conFactor
# shadow_obj.final_intensity()

if m0 < 2/3:
    line_color = 'white'
else: 
    line_color='black'

## Dynamic range:
dr = 2**16 -1

pixel_length = lim/nxy
shadowdr = np.empty((nxy,nxy))

## Create directory to save shadow data:
# outdir1 = Path(f"data/{filename}")
outdir1 = Path(f"emission+geometry/schbh/j{em}")
outdir1.mkdir(parents=True, exist_ok = True)

## Create directory to save publication plots:
outdir2 = Path(f"final_figures/{filename}")
outdir2.mkdir(parents=True, exist_ok = True)

for r_cut in R:

    print(f"Initiating r_cut = {r_cut}....")

    if r_cut == 3.8:
        obs_dist_gu = obs_dist_gu_sgrA
    else:
        obs_dist_gu = obs_dist_gu_m87

    ## Calculate pixel center distances
    dists = np.zeros((nxy, nxy))

    for i in range(nxy):
        for j in range(nxy):
            dists[i, j] = np.round(np.sqrt(((i + 0.5) * pixel_length)**2 + ((j + 0.5) * pixel_length)**2),12)

    unique_dists = np.unique(dists)
    print("Unique distance registered!")
    print("Parallel processing intensities")

    r0 = 100
    r1 = 101

    ## parallel computation of intensities
    def compute_intensity(dist):
        # shadow_obj = Shadow_JMN1(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, em = em, b = 0.0001, M0=m0)
        # shadow_obj = Shadow_JMN1_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, b = 0.0001, M0=m0)
        shadow_obj = Shadow(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, r_out1 = r0, r_out2 = r1, em = em, b = 0.0001)   # create local instance!
        # shadow_obj = Shadow_jx(mass = 1*u.kg, D=obs_dist_gu, rin = r_cut, b = 0.0001)
        shadow_obj.b = dist
        return dist, shadow_obj.final_intensity()


    args = unique_dists.tolist()

    with mp.Pool(nSlots) as pool:
        results = pool.map(compute_intensity, args)

    dist_storage = dict(results)


    ## Populate image: 
    shadowdr = np.zeros((nxy, nxy))
    print("Populating shadow image....")

    for i in range(nxy):
        for j in range(nxy):
            shadowdr[i, j] = dist_storage[dists[i, j]]


    ## Unparallelized version
    # dist_storage = {}
    # for i in range(nxy):
    #     for j in range(nxy):

    #         dist = np.round(np.sqrt( ((i+0.5)*pixel_length)**2 + ((j+0.5)*pixel_length)**2 ),12) # impact parameter for that pixel
            
    #         shadow_sch.b = dist
            
    #         if dist not in dist_storage:
    #             dist_storage[dist] = shadow_sch.final_intensity()

    #         shadowdr[i, j] = dist_storage[dist]

    shadowdl = np.fliplr(shadowdr)
    shadow_lower = np.hstack((shadowdl, shadowdr))
    shadow_upper = np.flipud(shadow_lower)
    shadow = np.vstack((shadow_upper, shadow_lower))
    shadow_contrast = np.divide(shadow,shadowdr[0][0])

    # ## ===================================== Image padding ==================================================
    # ## This will generate 10k by 10k zero-padded shadow image 
    # N_pad = 2*(100/10) * 500 ## 100M ---> 100/10 x 500 pixels as 10M ---> 500 pixels
    # pad = int((N_pad - 2*nxy) // 2)
    # shadow_contrast_pad = np.pad(shadow_contrast,((pad,pad),(pad,pad)), mode='constant', constant_values = 0)
    # ## ======================================================================================================

    np.save(outdir1/f"{filename}_{r_cut}_{2*nxy}_j{em}.npy",shadow)
    np.save(outdir1/f"{filename}_{r_cut}_c{2*nxy}_j{em}.npy",shadow_contrast)
    # np.save(outdir1/f"{filename}_{r_cut}_c{2*nxy}_j{em}_100.npy",shadow_contrast_pad)

    # shadowur = np.flipud(shadowdr)
    # shadowul = np.fliplr(shadowur)

    # shadow_upper = np.hstack((shadowul, shadowur))
    # shadow_lower = np.hstack((shadowdl, shadowdr))

    array = shadow * dr/np.max(shadow)
    array = array.astype(np.uint16)

    Image.MAX_IMAGE_PIXELS = None
    # plt.figure(figsize=(8,8))
    # plt.imshow(array, cmap = 'gray')
    # plt.axis("off")
    # plt.savefig("output_image.tiff", bbox_inches = 'tight', pad_inches = 0, dpi = 300)
    image_loaded = Image.fromarray(array, mode = 'I;16')

    ## Generating publication quality shadow image
    fig, ax = plt.subplots(figsize=(6, 6))
    # show image on axis
    im = ax.imshow(
        shadow_contrast,
        origin='lower',
        cmap='afmhot',
        extent = [-lim, lim, -lim, lim]
    )

    # ---- ticks ----
    ax.tick_params(axis='both', which='minor',
                direction='in', width=0.75, length=4,
                bottom=True, top=True, left=True, right=True, color = line_color)

    ax.tick_params(axis='both', which='major',
                direction='in', width=1, length=7,
                bottom=True, top=True, left=True, right=True, color = line_color,
                labelsize=14)

    # ax.yaxis.set_major_locator(MultipleLocator(15))
    # ax.yaxis.set_minor_locator(MultipleLocator(5))
    # ax.xaxis.set_major_locator(MultipleLocator(15))
    # ax.xaxis.set_minor_locator(MultipleLocator(5))

    ax.yaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

    # ---- labels ----
    # ax.set_xlabel(r'X ($GMc^{-2}$)', fontsize=16)
    # ax.set_ylabel(r'Y ($GMc^{-2}$)', fontsize=16)
    ax.set_xlabel(r'Relative right ascension ($\mu$as)', fontsize=16)
    ax.set_ylabel(r'Relative declination ($\mu$as)', fontsize=16)

    # ---- title ----
    ax.set_title(f'{title}',
        fontsize=16,
        pad=12
    )
    # ax.set_title(
    #     rf'Absolute difference of Schwarzschild black hole and JMN-1 naked singularity shadows'
    #     '\n'
    #     rf'$M_0 = {m0}$',
    #     fontsize=18,
    #     pad=12
    # )

    ax.set_aspect('equal')

    line_color = 'white'
    ax.text(0.95,0.96, f'Resolution: {2*nxy} x {2*nxy} pixels', transform = ax.transAxes, ha = 'right', va = 'top', color = line_color, fontsize = 12)
    ax.text(0.95,0.92, r'$\text{R}_{in}$: ' + f'{r_cut} ' + r'GM/$\text{c}^{2}$', transform = ax.transAxes, ha = 'right', va = 'top', color = line_color, fontsize = 12)
    ax.text(0.95,0.12, r'$\text{M}_{BH}$ = '+f'{gamma/10**6} x $10^{6}$ solar masses', transform = ax.transAxes, ha = 'right', va = 'top', color = line_color, fontsize = 11)
    ax.text(0.95,0.08, f'Observer distance = {obs_dist/10**3} x $10^{3}$ pc', transform = ax.transAxes, ha = 'right', va = 'top', color = line_color, fontsize = 11)

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r'Intensity Contrast [$\frac{\text{I}(\xi)}{\text{I}(0)}$]', fontsize=16)
    # cbar.set_label(r'Intensity (arbitray units)', fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    cbar.ax.minorticks_on()

    cbar.ax.tick_params(which='major',
                        direction='in',
                        length=7,
                        width=1.0,
                        labelsize=14)

    cbar.ax.tick_params(which='minor',
                        direction='in',
                        length=4,
                        width=0.75)


    fig.savefig(
            outdir1/f"{filename}_{r_cut}_{2*nxy}_j{em}.png",
            bbox_inches='tight',
            transparent=False)

    plt.tight_layout()
    plt.close()

# image_loaded.save(outdir1/f"{filename}_{r_cut}_c{2*nxy}.png")
# image_loaded.save(outdir1/f"{filename}_{2*nxy}.png")