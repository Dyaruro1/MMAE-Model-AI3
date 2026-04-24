"""
TIGR dataset loader and synthetic data generator.

The real TIGR (Thermodynamic Initial Guess Retrieval) database contains
2311 atmospheric profiles.  When unavailable, this module generates
physically plausible synthetic profiles for testing.

References
----------
Westing et al. (2021), Section II-A.
Chédin et al. (1985) — TIGR database.
"""

import numpy as np
import torch
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass


@dataclass
class TIGRConfig:
    """Configuration for TIGR data generation."""
    n_levels: int = 40
    n_profiles_original: int = 2311
    humidity_threshold: float = 0.96  # 96% RH filter
    random_seed: int = 42


def pressure_levels(n_levels: int = 40) -> np.ndarray:
    """
    Standard pressure levels from 1013 hPa (surface) to ~0.5 hPa.

    Parameters
    ----------
    n_levels : int
        Number of levels.

    Returns
    -------
    pressures : np.ndarray, shape (n_levels,)
        Pressure in hPa, descending order.
    """
    return np.logspace(np.log10(1013.0), np.log10(0.5), n_levels)


def saturation_vapor_pressure(T_kelvin: np.ndarray) -> np.ndarray:
    """
    Saturation vapor pressure using the Buck equation.

    Parameters
    ----------
    T_kelvin : np.ndarray
        Temperature in Kelvin.

    Returns
    -------
    e_sat : np.ndarray
        Saturation vapor pressure in hPa.
    """
    T_c = T_kelvin - 273.15  # Convert to Celsius
    # Buck (1981) equation
    e_sat = 6.1121 * np.exp((18.678 - T_c / 234.5) * (T_c / (257.14 + T_c)))
    return e_sat


def mixing_ratio_from_rh(rh: np.ndarray, T: np.ndarray,
                          p: np.ndarray) -> np.ndarray:
    """
    Convert relative humidity to water vapor mixing ratio [g/kg].

    Parameters
    ----------
    rh : np.ndarray
        Relative humidity as fraction [0, 1].
    T : np.ndarray
        Temperature [K].
    p : np.ndarray
        Pressure [hPa].

    Returns
    -------
    w : np.ndarray
        Mixing ratio [g/kg].
    """
    e_sat = saturation_vapor_pressure(T)
    e = rh * e_sat
    # Mixing ratio: w = 621.97 * e / (p - e)  [g/kg]
    w = 621.97 * e / (p - e + 1e-10)
    return np.maximum(w, 1e-6)


def relative_humidity_from_mixing_ratio(w_gkg: np.ndarray, T: np.ndarray,
                                         p: np.ndarray) -> np.ndarray:
    """
    Convert mixing ratio [g/kg] back to relative humidity fraction.

    Parameters
    ----------
    w_gkg : np.ndarray
        Mixing ratio [g/kg].
    T : np.ndarray
        Temperature [K].
    p : np.ndarray
        Pressure [hPa].

    Returns
    -------
    rh : np.ndarray
        Relative humidity as fraction [0, 1].
    """
    e_sat = saturation_vapor_pressure(T)
    # Invert: w = 621.97 * e / (p - e) → e = w*p / (621.97 + w)
    e = w_gkg * p / (621.97 + w_gkg)
    rh = e / (e_sat + 1e-10)
    return np.clip(rh, 0.0, 2.0)


def generate_synthetic_tigr(n_profiles: int = 2311,
                            n_levels: int = 40,
                            seed: int = 42,
                            apply_humidity_filter: bool = True
                            ) -> Dict[str, np.ndarray]:
    """
    Generate synthetic atmospheric profiles mimicking TIGR statistics.

    Three air-mass categories are simulated:
      - Tropical (warm, moist)
      - Midlatitude (moderate)
      - Polar (cold, dry)

    Parameters
    ----------
    n_profiles : int
        Total number of profiles to generate.
    n_levels : int
        Number of pressure levels.
    seed : int
        Random seed for reproducibility.
    apply_humidity_filter : bool
        If True, remove profiles where max RH > 96%.

    Returns
    -------
    data : dict with keys
        'T'         : np.ndarray, shape (N, n_levels) — temperature [K]
        'H2O'       : np.ndarray, shape (N, n_levels) — H2O mixing ratio [g/kg]
        'O3'        : np.ndarray, shape (N, n_levels) — O3 mixing ratio [ppmv]
        'category'  : np.ndarray, shape (N,) — air-mass category {0,1,2}
        'pressure'  : np.ndarray, shape (n_levels,) — pressure [hPa]
    """
    rng = np.random.RandomState(seed)
    p = pressure_levels(n_levels)
    alt_km = 44.3308 * (1.0 - (p / 1013.25) ** 0.190284)  # hypsometric approx

    n_per_cat = n_profiles // 3
    profiles_T = []
    profiles_H2O = []
    profiles_O3 = []
    profiles_cat = []

    # ---------------------------------------------------------------
    # Air-mass category definitions
    # ---------------------------------------------------------------
    # Each category defines: surface T, lapse rate, tropopause height,
    # surface RH, H2O scale height, O3 peak pressure, O3 peak value
    categories = {
        0: {  # Tropical
            'name': 'tropical',
            'T_surface_mean': 300.0,
            'T_surface_std': 3.0,
            'lapse_rate_mean': 6.5,  # K/km
            'lapse_rate_std': 0.5,
            'tropopause_alt_km': 17.0,
            'strat_lapse': -2.0,     # K/km (warming in stratosphere)
            'rh_surface_mean': 0.75,
            'rh_surface_std': 0.10,
            'rh_scale_height': 3.0,  # km
            'o3_peak_p': 20.0,       # hPa
            'o3_peak_ppmv': 8.0,
            'o3_peak_std': 1.5,
            'o3_width': 0.6,         # in log10(p) units
        },
        1: {  # Midlatitude
            'name': 'midlatitude',
            'T_surface_mean': 288.0,
            'T_surface_std': 5.0,
            'lapse_rate_mean': 6.0,
            'lapse_rate_std': 0.8,
            'tropopause_alt_km': 12.0,
            'strat_lapse': -1.5,
            'rh_surface_mean': 0.60,
            'rh_surface_std': 0.15,
            'rh_scale_height': 2.5,
            'o3_peak_p': 25.0,
            'o3_peak_ppmv': 7.0,
            'o3_peak_std': 1.5,
            'o3_width': 0.55,
        },
        2: {  # Polar
            'name': 'polar',
            'T_surface_mean': 260.0,
            'T_surface_std': 8.0,
            'lapse_rate_mean': 5.0,
            'lapse_rate_std': 1.0,
            'tropopause_alt_km': 9.0,
            'strat_lapse': -1.0,
            'rh_surface_mean': 0.50,
            'rh_surface_std': 0.15,
            'rh_scale_height': 2.0,
            'o3_peak_p': 30.0,
            'o3_peak_ppmv': 5.5,
            'o3_peak_std': 1.2,
            'o3_width': 0.5,
        },
    }

    for cat_id, cat in categories.items():
        n_cat = n_per_cat if cat_id < 2 else (n_profiles - 2 * n_per_cat)

        for _ in range(n_cat):
            # --- Temperature profile ---
            T_sfc = rng.normal(cat['T_surface_mean'], cat['T_surface_std'])
            lapse = rng.normal(cat['lapse_rate_mean'], cat['lapse_rate_std'])
            lapse = np.clip(lapse, 3.0, 10.0)

            T_profile = np.zeros(n_levels)
            tropo_alt = cat['tropopause_alt_km'] + rng.normal(0, 1.0)
            tropo_alt = np.clip(tropo_alt, 7.0, 20.0)

            for k in range(n_levels):
                if alt_km[k] <= tropo_alt:
                    # Troposphere: linear lapse
                    T_profile[k] = T_sfc - lapse * alt_km[k]
                else:
                    # Stratosphere: slight warming
                    T_tropo = T_sfc - lapse * tropo_alt
                    T_profile[k] = T_tropo - cat['strat_lapse'] * (
                        alt_km[k] - tropo_alt)

            # Add correlated noise
            noise = rng.normal(0, 1.5, n_levels)
            # Smooth noise with running mean
            kernel = np.ones(5) / 5.0
            noise_smooth = np.convolve(noise, kernel, mode='same')
            T_profile += noise_smooth
            T_profile = np.clip(T_profile, 180.0, 330.0)

            # --- Water vapor profile ---
            rh_sfc = rng.normal(cat['rh_surface_mean'], cat['rh_surface_std'])
            rh_sfc = np.clip(rh_sfc, 0.05, 0.95)
            rh_scale = cat['rh_scale_height'] + rng.normal(0, 0.5)
            rh_scale = np.clip(rh_scale, 1.0, 5.0)

            rh_profile = rh_sfc * np.exp(-alt_km / rh_scale)
            # Add small perturbations
            rh_profile += rng.normal(0, 0.03, n_levels)
            rh_profile = np.clip(rh_profile, 0.01, 0.95)
            # Upper atmosphere: very dry
            rh_profile[alt_km > 15.0] = np.clip(
                rh_profile[alt_km > 15.0], 0.001, 0.05)

            H2O_profile = mixing_ratio_from_rh(rh_profile, T_profile, p)

            # --- Ozone profile ---
            # Gaussian peak in log-pressure space
            o3_peak = rng.normal(cat['o3_peak_ppmv'], cat['o3_peak_std'])
            o3_peak = np.clip(o3_peak, 1.0, 15.0)
            log_p = np.log10(p)
            log_p_peak = np.log10(cat['o3_peak_p']) + rng.normal(0, 0.1)
            width = cat['o3_width'] + rng.normal(0, 0.05)
            width = np.clip(width, 0.3, 1.0)

            O3_profile = o3_peak * np.exp(
                -0.5 * ((log_p - log_p_peak) / width) ** 2)
            # Add tropospheric background
            O3_profile += 0.03 + rng.uniform(0, 0.02)
            O3_profile += rng.normal(0, 0.1, n_levels)
            O3_profile = np.clip(O3_profile, 0.005, 20.0)

            profiles_T.append(T_profile)
            profiles_H2O.append(H2O_profile)
            profiles_O3.append(O3_profile)
            profiles_cat.append(cat_id)

    T_all = np.array(profiles_T, dtype=np.float32)
    H2O_all = np.array(profiles_H2O, dtype=np.float32)
    O3_all = np.array(profiles_O3, dtype=np.float32)
    cat_all = np.array(profiles_cat, dtype=np.int64)

    # --- Humidity filter (96% threshold) ---
    if apply_humidity_filter:
        keep_mask = np.ones(len(T_all), dtype=bool)
        for i in range(len(T_all)):
            rh_check = relative_humidity_from_mixing_ratio(
                H2O_all[i], T_all[i], p)
            if np.max(rh_check) > 0.96:
                keep_mask[i] = False

        T_all = T_all[keep_mask]
        H2O_all = H2O_all[keep_mask]
        O3_all = O3_all[keep_mask]
        cat_all = cat_all[keep_mask]

    return {
        'T': T_all,
        'H2O': H2O_all,
        'O3': O3_all,
        'category': cat_all,
        'pressure': p,
    }


def concatenate_atmospheric_state(T: np.ndarray, H2O: np.ndarray,
                                   O3: np.ndarray) -> np.ndarray:
    """
    Concatenate atmospheric measurements into a single vector y_A.

    Parameters
    ----------
    T : np.ndarray, shape (N, p)
    H2O : np.ndarray, shape (N, p)
    O3 : np.ndarray, shape (N, p)

    Returns
    -------
    y_A : np.ndarray, shape (N, 3p)
        Concatenation [T | H2O | O3].
    """
    return np.concatenate([T, H2O, O3], axis=-1)


# ===================================================================
# Tests
# ===================================================================

def _test_synthetic_tigr():
    data = generate_synthetic_tigr(n_profiles=500, n_levels=40, seed=42)

    print(f"[TEST] Generated {len(data['T'])} profiles "
          f"(after humidity filter, from 500 requested)")
    print(f"  T   shape: {data['T'].shape}, "
          f"range: [{data['T'].min():.1f}, {data['T'].max():.1f}] K")
    print(f"  H2O shape: {data['H2O'].shape}, "
          f"range: [{data['H2O'].min():.3f}, {data['H2O'].max():.1f}] g/kg")
    print(f"  O3  shape: {data['O3'].shape}, "
          f"range: [{data['O3'].min():.4f}, {data['O3'].max():.2f}] ppmv")

    cats, counts = np.unique(data['category'], return_counts=True)
    for c, n in zip(cats, counts):
        names = {0: 'tropical', 1: 'midlatitude', 2: 'polar'}
        print(f"  Category {c} ({names[c]}): {n} profiles")

    # Physical checks
    assert data['T'].min() > 150, "Temperature too low"
    assert data['T'].max() < 340, "Temperature too high"
    assert data['H2O'].min() > 0, "H2O must be positive"
    assert data['O3'].min() > 0, "O3 must be positive"
    assert data['pressure'].shape == (40,)

    # y_A concatenation check
    y_A = concatenate_atmospheric_state(data['T'], data['H2O'], data['O3'])
    assert y_A.shape == (len(data['T']), 120)
    print(f"  y_A shape: {y_A.shape} ✓")

    print("[TEST] synthetic TIGR generation PASSED")


if __name__ == "__main__":
    _test_synthetic_tigr()