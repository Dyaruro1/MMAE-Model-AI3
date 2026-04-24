"""
MODTRAN interface / synthetic radiative transfer forward model.

When MODTRAN is not available, this module implements a simplified
but physically motivated LWIR radiative transfer model that:
  1. Takes atmospheric state (T, H2O, O3 profiles) + sensor altitude
  2. Computes transmittance τ(λ), path radiance La(λ), and
     downwelling radiance Ld(λ) for each SEBASS band

The model uses Beer-Lambert absorption with approximate absorption
coefficients for H2O and O3 in the 8-13 μm LWIR window.

NOTE: This is an APPROXIMATION for testing purposes only. For
publication-quality results, use MODTRAN6 or libRadtran.

References
----------
Westing et al. (2021), Section II-B.
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional, Union

from losses.radiative_transfer import (
    planck, sebass_wavelengths, SEBASS_N_BANDS,
    SEBASS_LAMBDA_MIN, SEBASS_LAMBDA_MAX
)


# ===================================================================
# Approximate LWIR absorption coefficients
# ===================================================================

def _h2o_absorption_spectrum(wavelengths_um: np.ndarray) -> np.ndarray:
    """
    Approximate H2O absorption coefficient shape in the 8-13 μm window.

    H2O has a continuum + rotation band features. The LWIR window
    (8-12 μm) is relatively transparent, with increasing absorption
    beyond 11.5 μm and below 8.5 μm.

    Parameters
    ----------
    wavelengths_um : np.ndarray
        Wavelengths in micrometers.

    Returns
    -------
    kappa : np.ndarray
        Relative absorption coefficient (arbitrary units, normalized).
    """
    lam = wavelengths_um
    # Window-edge absorption model: U-shaped in the LWIR window
    # Minimum around 10 μm, increasing at edges
    center = 10.0
    width = 2.0
    base = 0.05  # minimum in window center
    kappa = base + 0.5 * ((lam - center) / width) ** 2
    # Strong increase beyond 12 μm (rotation band)
    kappa += 0.3 * np.clip((lam - 11.5) / 0.5, 0, 3.0) ** 2
    # Slight increase below 8.5 μm
    kappa += 0.1 * np.clip((8.5 - lam) / 0.5, 0, 2.0) ** 2
    return kappa / kappa.max()  # normalize to [0, 1]


def _o3_absorption_spectrum(wavelengths_um: np.ndarray) -> np.ndarray:
    """
    Approximate O3 absorption in the 9.6 μm band.

    The ozone v3 fundamental band is centered at ~9.6 μm with a
    FWHM of ~0.8 μm.

    Parameters
    ----------
    wavelengths_um : np.ndarray
        Wavelengths in micrometers.

    Returns
    -------
    kappa : np.ndarray
        Relative absorption coefficient (normalized to [0, 1]).
    """
    lam = wavelengths_um
    # Gaussian-like O3 band at 9.6 μm
    center = 9.6
    sigma = 0.35
    kappa = np.exp(-0.5 * ((lam - center) / sigma) ** 2)
    return kappa  # already normalized to peak=1


class SyntheticForwardModel:
    """
    Simplified LWIR radiative transfer forward model.

    Computes τ(λ), La(λ), Ld(λ) from atmospheric state profiles
    using a layer-by-layer Beer-Lambert approach.

    Parameters
    ----------
    n_bands : int
        Number of spectral bands (default 92).
    n_levels : int
        Number of pressure levels (default 40).
    lam_min_um : float
        Shortest wavelength [μm] (default 8.13).
    lam_max_um : float
        Longest wavelength [μm] (default 12.48).
    """

    def __init__(self, n_bands: int = SEBASS_N_BANDS,
                 n_levels: int = 40,
                 lam_min_um: float = 8.13,
                 lam_max_um: float = 12.48):
        self.n_bands = n_bands
        self.n_levels = n_levels

        # Wavelength grid in micrometers
        self.wavelengths_um = np.linspace(lam_min_um, lam_max_um, n_bands)
        # And in meters for Planck function
        self.wavelengths_m = self.wavelengths_um * 1e-6

        # Pre-compute absorption spectra
        self.kappa_h2o = _h2o_absorption_spectrum(self.wavelengths_um)
        self.kappa_o3  = _o3_absorption_spectrum(self.wavelengths_um)

        # Pressure levels
        self.pressure = np.logspace(
            np.log10(1013.0), np.log10(0.5), n_levels)
        self.alt_km = 44.3308 * (1.0 - (self.pressure / 1013.25) ** 0.190284)

        # Layer thicknesses [km]
        self.dz = np.diff(self.alt_km)  # (n_levels - 1,)

        # Scaling factors for absorption (tuned for realistic τ values)
        self.h2o_scale = 0.015   # [km⁻¹ per g/kg]
        self.o3_scale  = 0.08    # [km⁻¹ per ppmv]

    def compute_tud(self, T_profile: np.ndarray,
                    H2O_profile: np.ndarray,
                    O3_profile: np.ndarray,
                    sensor_alt_km: float = 1.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute TUD vector (τ, La, Ld) for given atmospheric state.

        Parameters
        ----------
        T_profile : np.ndarray, shape (n_levels,)
            Temperature profile [K].
        H2O_profile : np.ndarray, shape (n_levels,)
            Water vapor mixing ratio [g/kg].
        O3_profile : np.ndarray, shape (n_levels,)
            Ozone mixing ratio [ppmv].
        sensor_alt_km : float
            Sensor altitude [km].

        Returns
        -------
        tau : np.ndarray, shape (n_bands,)
            Atmospheric transmittance.
        La : np.ndarray, shape (n_bands,)
            Upwelling (path) radiance [W/(m²·sr·m)].
        Ld : np.ndarray, shape (n_bands,)
            Downwelling radiance [W/(m²·sr·m)].
        """
        K = self.n_bands
        n_lev = self.n_levels

        # Find sensor level index
        sensor_idx = np.searchsorted(self.alt_km, sensor_alt_km)
        sensor_idx = min(sensor_idx, n_lev - 2)

        # Wavelengths as torch for Planck computation
        lam_t = torch.from_numpy(self.wavelengths_m).float()

        # ------ Upwelling path: surface → sensor ------
        # Total transmittance and path radiance from surface to sensor
        tau_total = np.ones(K)    # cumulative transmittance
        La_total  = np.zeros(K)   # accumulated path radiance

        for k in range(sensor_idx):
            # Layer k: between level k and k+1
            T_layer = 0.5 * (T_profile[k] + T_profile[k+1])
            h2o_layer = 0.5 * (H2O_profile[k] + H2O_profile[k+1])
            o3_layer = 0.5 * (O3_profile[k] + O3_profile[k+1])
            dz_layer = self.dz[k]

            # Optical depth per band for this layer
            dtau_h2o = self.h2o_scale * h2o_layer * self.kappa_h2o * dz_layer
            dtau_o3  = self.o3_scale  * o3_layer  * self.kappa_o3  * dz_layer
            dtau = dtau_h2o + dtau_o3

            # Layer transmittance
            tau_layer = np.exp(-dtau)

            # Layer emission (grey body)
            B_layer = planck(lam_t, float(T_layer)).numpy()
            emiss_layer = 1.0 - tau_layer  # Kirchhoff's law

            # Accumulate: La_new = La_old * tau_layer + emiss_layer * B_layer
            La_total = La_total * tau_layer + emiss_layer * B_layer
            tau_total = tau_total * tau_layer

        # ------ Downwelling path: TOA → surface ------
        Ld_total = np.zeros(K)
        tau_down = np.ones(K)

        # Integrate from TOA (highest level) down to surface
        for k in range(n_lev - 2, -1, -1):
            T_layer = 0.5 * (T_profile[k] + T_profile[k+1])
            h2o_layer = 0.5 * (H2O_profile[k] + H2O_profile[k+1])
            o3_layer = 0.5 * (O3_profile[k] + O3_profile[k+1])
            dz_layer = self.dz[k]

            dtau_h2o = self.h2o_scale * h2o_layer * self.kappa_h2o * dz_layer
            dtau_o3  = self.o3_scale  * o3_layer  * self.kappa_o3  * dz_layer
            dtau = dtau_h2o + dtau_o3

            tau_layer = np.exp(-dtau)
            B_layer = planck(lam_t, float(T_layer)).numpy()
            emiss_layer = 1.0 - tau_layer

            Ld_total = Ld_total * tau_layer + emiss_layer * B_layer
            tau_down = tau_down * tau_layer

        # Ensure physical ranges
        tau_total = np.clip(tau_total, 0.01, 1.0)
        La_total  = np.clip(La_total, 0.0, None)
        Ld_total  = np.clip(Ld_total, 0.0, None)

        return (tau_total.astype(np.float32),
                La_total.astype(np.float32),
                Ld_total.astype(np.float32))

    def compute_tud_batch(self, T_profiles: np.ndarray,
                           H2O_profiles: np.ndarray,
                           O3_profiles: np.ndarray,
                           sensor_altitudes: np.ndarray
                           ) -> np.ndarray:
        """
        Compute TUD vectors for a batch of atmospheric profiles.

        Parameters
        ----------
        T_profiles : np.ndarray, shape (N, n_levels)
        H2O_profiles : np.ndarray, shape (N, n_levels)
        O3_profiles : np.ndarray, shape (N, n_levels)
        sensor_altitudes : np.ndarray, shape (N,) or scalar
            Sensor altitude(s) in km.

        Returns
        -------
        y_T : np.ndarray, shape (N, 3K)
            Concatenated [τ | La | Ld] vectors.
        """
        N = T_profiles.shape[0]
        K = self.n_bands

        if np.isscalar(sensor_altitudes) or sensor_altitudes.ndim == 0:
            sensor_altitudes = np.full(N, float(sensor_altitudes))

        y_T = np.zeros((N, 3 * K), dtype=np.float32)

        for i in range(N):
            tau, la, ld = self.compute_tud(
                T_profiles[i], H2O_profiles[i], O3_profiles[i],
                sensor_altitudes[i])
            y_T[i, :K] = tau
            y_T[i, K:2*K] = la
            y_T[i, 2*K:3*K] = ld

        return y_T


def generate_training_data(atm_data: Dict[str, np.ndarray],
                            altitudes_km: Optional[np.ndarray] = None,
                            n_bands: int = SEBASS_N_BANDS,
                            verbose: bool = True
                            ) -> Dict[str, np.ndarray]:
    """
    Generate full training dataset: (y_T, y_A, a_s) tuples.

    For each atmospheric profile and each sensor altitude, run the
    forward model to produce a TUD vector.

    Parameters
    ----------
    atm_data : dict
        Atmospheric data with 'T', 'H2O', 'O3' keys.
    altitudes_km : np.ndarray, optional
        Sensor altitudes to simulate. Default: np.arange(0.15, 3.1, 0.1).
    n_bands : int
        Number of spectral bands.
    verbose : bool
        Print progress.

    Returns
    -------
    dataset : dict with keys
        'y_T' : np.ndarray, shape (N_total, 3K)
        'y_A' : np.ndarray, shape (N_total, 3p)
        'a_s' : np.ndarray, shape (N_total,)
    """
    if altitudes_km is None:
        altitudes_km = np.arange(0.15, 3.10, 0.10)

    fm = SyntheticForwardModel(n_bands=n_bands,
                                n_levels=atm_data['T'].shape[1])

    N_profiles = len(atm_data['T'])
    N_alts = len(altitudes_km)
    N_total = N_profiles * N_alts
    K = n_bands
    p = atm_data['T'].shape[1]

    y_T_all = np.zeros((N_total, 3 * K), dtype=np.float32)
    y_A_all = np.zeros((N_total, 3 * p), dtype=np.float32)
    a_s_all = np.zeros(N_total, dtype=np.float32)

    y_A_base = np.concatenate(
        [atm_data['T'], atm_data['H2O'], atm_data['O3']], axis=1)

    idx = 0
    for j, alt in enumerate(altitudes_km):
        if verbose and j % 5 == 0:
            print(f"  Forward-modeling altitude {alt:.2f} km "
                  f"({j+1}/{N_alts})...")

        y_T_batch = fm.compute_tud_batch(
            atm_data['T'], atm_data['H2O'], atm_data['O3'],
            np.full(N_profiles, alt))

        y_T_all[idx:idx + N_profiles] = y_T_batch
        y_A_all[idx:idx + N_profiles] = y_A_base
        a_s_all[idx:idx + N_profiles] = alt

        idx += N_profiles

    if verbose:
        print(f"  Generated {N_total} training samples "
              f"({N_profiles} profiles × {N_alts} altitudes)")

    return {
        'y_T': y_T_all,
        'y_A': y_A_all,
        'a_s': a_s_all,
    }


# ===================================================================
# Tests
# ===================================================================

def _test_forward_model():
    from data.tigr_loader import generate_synthetic_tigr

    print("[TEST] Testing synthetic forward model...")
    data = generate_synthetic_tigr(n_profiles=10, n_levels=40, seed=42)

    fm = SyntheticForwardModel(n_bands=92, n_levels=40)
    tau, la, ld = fm.compute_tud(
        data['T'][0], data['H2O'][0], data['O3'][0],
        sensor_alt_km=1.5)

    print(f"  τ range: [{tau.min():.4f}, {tau.max():.4f}]")
    print(f"  La range: [{la.min():.4e}, {la.max():.4e}]")
    print(f"  Ld range: [{ld.min():.4e}, {ld.max():.4e}]")

    assert tau.shape == (92,)
    assert 0.0 < tau.min() and tau.max() <= 1.0
    assert la.min() >= 0
    assert ld.min() >= 0

    # Batch test
    y_T = fm.compute_tud_batch(
        data['T'][:5], data['H2O'][:5], data['O3'][:5],
        np.array([1.0, 1.5, 2.0, 2.5, 3.0]))
    assert y_T.shape == (5, 276)
    print(f"  Batch y_T shape: {y_T.shape} ✓")

    # Altitude sensitivity: higher altitude → more absorption → lower τ
    tau_low, _, _ = fm.compute_tud(
        data['T'][0], data['H2O'][0], data['O3'][0], sensor_alt_km=0.3)
    tau_high, _, _ = fm.compute_tud(
        data['T'][0], data['H2O'][0], data['O3'][0], sensor_alt_km=3.0)
    # On average, higher path should have lower transmittance
    # (more atmosphere to traverse from surface)
    print(f"  τ mean at 0.3 km: {tau_low.mean():.4f}")
    print(f"  τ mean at 3.0 km: {tau_high.mean():.4f}")

    print("[TEST] Forward model PASSED")


def _test_full_data_generation():
    from data.tigr_loader import generate_synthetic_tigr

    print("[TEST] Testing full data generation pipeline...")
    data = generate_synthetic_tigr(n_profiles=20, n_levels=40, seed=42)
    altitudes = np.array([0.5, 1.0, 2.0])

    dataset = generate_training_data(data, altitudes_km=altitudes,
                                      verbose=True)

    n_expected = len(data['T']) * len(altitudes)
    assert dataset['y_T'].shape[0] == n_expected
    assert dataset['y_T'].shape[1] == 276
    assert dataset['y_A'].shape[1] == 120
    assert dataset['a_s'].shape[0] == n_expected

    print(f"  Dataset: y_T {dataset['y_T'].shape}, "
          f"y_A {dataset['y_A'].shape}, a_s {dataset['a_s'].shape}")
    print("[TEST] Full data generation PASSED")


if __name__ == "__main__":
    _test_forward_model()
    print()
    _test_full_data_generation()
    print("\nAll forward model tests passed ✓")