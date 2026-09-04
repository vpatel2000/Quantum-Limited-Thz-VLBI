"""
parameters.py
=============
Centralized parameter module for SAC black hole shadow & EHT analysis.

Loads configuration values from `parameters.txt` and computes standard
astrophysical constants and unit conversion factors.

Usage in any Jupyter Notebook (*.ipynb) or Python script:
--------------------------------------------------------
    # Method 1: Direct variable import
    from parameters import rlims, R, M0, k_val
    print("rlims:", rlims)

    # Method 2: Module namespace
    import parameters as params
    print("R values:", params.R)
    print("rlims:", params.rlims)

    # Method 3: Dynamic loader function
    from parameters import load_parameters
    cfg = load_parameters()
    print("m0:", cfg.m0)
    print("rlims:", cfg['rlims'])
"""

import os
import ast
import numpy as np

# Astropy constants and units for astrophysical conversions
try:
    import astropy.units as u
    from astropy.constants import G, c, M_sun
    _HAS_ASTROPY = True
except ImportError:
    _HAS_ASTROPY = False


# Default path to parameters.txt in the same directory as this module
_DEFAULT_PARAM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters.txt")


class ParameterDict(dict):
    """
    Dictionary subclass allowing attribute-style access (e.g., params.rlims).
    """
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"Parameter '{name}' not found.")

    def __setattr__(self, name, value):
        self[name] = value


def load_parameters(filepath=None):
    """
    Parse a key-value text parameter file (default: parameters.txt).

    Parameters
    ----------
    filepath : str, optional
        Path to the parameter text file. If None, uses parameters.txt
        in the current directory or module directory.

    Returns
    -------
    params : ParameterDict
        Attribute-accessible dictionary containing all parsed parameters.
    """
    if filepath is None:
        if os.path.exists("parameters.txt"):
            filepath = "parameters.txt"
        elif os.path.exists(_DEFAULT_PARAM_FILE):
            filepath = _DEFAULT_PARAM_FILE
        else:
            filepath = "parameters.txt"

    params = ParameterDict()

    # Default fallback values in case file cannot be read
    defaults = {
        'rlims': [6.2, 6.3],
        'r0': 6.2,
        'r1': 6.3,
        'R': [2, 3, 3.6, 3.8, 5, 6],
        'r_cut_values': [2, 3, 3.6, 3.8, 5, 6],
        'm0': 0.7,
        'M0': [0.15, 0.4, 0.6, 0.65],
        'em_models': [2, 3, 'x'],
        'em_list': ['j2', 'j3', 'jx'],
        'nxy': 1000,
        'GRID_LENGTH': 10,
        'lim_probed': 9,
        'gamma': 4.14e6,
        'obs_dist_sgrA': 8127,
        'Mbh_solar_sgrA': 4.14e6,
        'Mbh_solar_m87': 6.5e9,
        'obs_dist_m87': 16800,
        'eht_res': 23,
        'k_min': 0.0,
        'k_max': 10.0,
        'k_num': 1000,
        'nSlots': 18,
        'wspace': 0.27,
        'hspace': 0.2,
        'figsize_3panel': [16, 5],
        'figsize_6panel': [16, 21],
    }
    params.update(defaults)

    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                # Skip empty lines, comments, and section headers
                if not line or line.startswith("#") or line.startswith("["):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.split("#")[0].strip()  # strip inline comments
                    try:
                        params[key] = ast.literal_eval(val)
                    except (ValueError, SyntaxError):
                        # Treat as unquoted string if literal_eval fails
                        params[key] = val

    # Consistency check: ensure r0 and r1 match rlims if provided
    if 'rlims' in params and len(params['rlims']) >= 2:
        params['r0'] = params['rlims'][0]
        params['r1'] = params['rlims'][1]

    # Compute derived astrophysical quantities
    _compute_derived_quantities(params)

    return params


def _compute_derived_quantities(p):
    """
    Compute derived astrophysical and interferometric values on parameter dict.
    """
    # Baseline spatial frequencies: 0 to 10 Glambda (1000 points)
    k_min_val = p.get('k_min', 0.0) * 1e9
    k_max_val = p.get('k_max', 10.0) * 1e9
    k_num_val = int(p.get('k_num', 1000))
    p['k_val'] = np.linspace(k_min_val, k_max_val, k_num_val)

    # EHT beam resolution parameters (23 uas)
    eht_res = p.get('eht_res', 23)
    fwhm_rad = eht_res * 1e-6 * (np.pi / 180.0) * (1.0 / 3600.0)
    sigma = fwhm_rad / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    p['fwhm_rad'] = fwhm_rad
    p['sigma'] = sigma

    # Sgr A* observer distance in geometrical units (GM/c^2)
    gamma = p.get('gamma', 4.14e6)
    obs_dist = p.get('obs_dist_sgrA', 8127)

    if _HAS_ASTROPY:
        Mbh_sgrA = gamma * M_sun
        dist_unit_sgrA = (G * Mbh_sgrA / c**2).to('pc').value
        obs_dist_gu_sgrA = obs_dist / dist_unit_sgrA

        Mbh_m87 = p.get('Mbh_solar_m87', 6.5e9) * M_sun
        dist_unit_m87 = (G * Mbh_m87 / c**2).to('pc').value
        obs_dist_m87 = p.get('obs_dist_m87', 16800)
        obs_dist_gu_m87 = obs_dist_m87 / dist_unit_m87
    else:
        # Pre-computed values using standard physical constants
        dist_unit_sgrA = 1.9750567e-7  # pc for 4.14e6 M_sun
        obs_dist_gu_sgrA = obs_dist / dist_unit_sgrA
        dist_unit_m87 = 3.10098e-4     # pc for 6.5e9 M_sun
        obs_dist_gu_m87 = 16800.0 / dist_unit_m87

    p['dist_unit_sgrA'] = dist_unit_sgrA
    p['obs_dist_gu_sgrA'] = obs_dist_gu_sgrA
    p['obs_dist_gu_m87'] = obs_dist_gu_m87

    # Microarcsecond conversion factor: 1 GM/c^2 in uas
    # Reference: Paper [16] in Octopus code paper
    uas_conFactor_sgrA = ((6.191165e-8) / (2.0 * np.pi)) * gamma / (obs_dist * 1e-6)
    p['uas_conFactor'] = uas_conFactor_sgrA
    p['uas_conFactor_sgrA'] = uas_conFactor_sgrA


# Load parameters once into module namespace for direct import
_loaded = load_parameters()
globals().update(_loaded)

__all__ = [
    'load_parameters',
    'ParameterDict',
    'rlims',
    'r0',
    'r1',
    'R',
    'r_cut_values',
    'm0',
    'M0',
    'em_models',
    'em_list',
    'nxy',
    'GRID_LENGTH',
    'lim_probed',
    'gamma',
    'obs_dist_sgrA',
    'Mbh_solar_sgrA',
    'Mbh_solar_m87',
    'obs_dist_m87',
    'eht_res',
    'k_val',
    'k_min',
    'k_max',
    'k_num',
    'fwhm_rad',
    'sigma',
    'dist_unit_sgrA',
    'obs_dist_gu_sgrA',
    'obs_dist_gu_m87',
    'uas_conFactor',
    'uas_conFactor_sgrA',
    'nSlots',
    'wspace',
    'hspace',
    'figsize_3panel',
    'figsize_6panel',
]

