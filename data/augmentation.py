"""
Data augmentation for atmospheric profiles via PCA + GMM.

Procedure (per air-mass category):
  1. Concatenate [T, H2O, O3] for all profiles in the category
  2. Fit PCA with 15 components
  3. Fit a 10-component Gaussian Mixture Model in PCA space
  4. Sample new profiles from the GMM
  5. Inverse-transform back to physical space
  6. Apply 96% relative humidity filter

This augments the ~1790 filtered TIGR profiles by ~8450 additional
samples (~2817 per category), as described in the paper.

References
----------
Westing et al. (2021), Section II-A.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from typing import Dict, Optional, Tuple

from data.tigr_loader import (
    relative_humidity_from_mixing_ratio,
    pressure_levels,
    concatenate_atmospheric_state,
)


class AtmosphericAugmenter:
    """
    PCA + GMM augmentation for atmospheric profiles.

    Parameters
    ----------
    n_pca_components : int
        Number of PCA components per category (default 15).
    n_gmm_components : int
        Number of Gaussian mixture components (default 10).
    humidity_threshold : float
        Maximum relative humidity for filtering (default 0.96).
    random_seed : int
        Random seed for reproducibility.
    """

    def __init__(self, n_pca_components: int = 15,
                 n_gmm_components: int = 10,
                 humidity_threshold: float = 0.96,
                 random_seed: int = 42):
        self.n_pca = n_pca_components
        self.n_gmm = n_gmm_components
        self.rh_threshold = humidity_threshold
        self.seed = random_seed

        # Fitted models per category
        self._pca_models: Dict[int, PCA] = {}
        self._gmm_models: Dict[int, GaussianMixture] = {}
        self._scaler_mean: Dict[int, np.ndarray] = {}
        self._scaler_std: Dict[int, np.ndarray] = {}
        self._fitted = False

    def fit(self, data: Dict[str, np.ndarray]):
        """
        Fit PCA and GMM for each air-mass category.

        Parameters
        ----------
        data : dict
            Output of generate_synthetic_tigr() or real TIGR loader,
            with keys 'T', 'H2O', 'O3', 'category'.
        """
        categories = np.unique(data['category'])
        n_levels = data['T'].shape[1]

        for cat in categories:
            mask = data['category'] == cat
            y_A_cat = concatenate_atmospheric_state(
                data['T'][mask], data['H2O'][mask], data['O3'][mask])

            # Standardize before PCA
            mean = y_A_cat.mean(axis=0)
            std = y_A_cat.std(axis=0)
            std[std < 1e-10] = 1.0  # avoid division by zero
            y_A_norm = (y_A_cat - mean) / std

            self._scaler_mean[cat] = mean
            self._scaler_std[cat] = std

            # Fit PCA
            n_comp = min(self.n_pca, y_A_norm.shape[0] - 1,
                         y_A_norm.shape[1])
            pca = PCA(n_components=n_comp, random_state=self.seed)
            z_pca = pca.fit_transform(y_A_norm)
            self._pca_models[cat] = pca

            # Fit GMM in PCA space
            n_gmm = min(self.n_gmm, z_pca.shape[0] // 2)
            gmm = GaussianMixture(
                n_components=n_gmm,
                covariance_type='full',
                max_iter=200,
                random_state=self.seed,
            )
            gmm.fit(z_pca)
            self._gmm_models[cat] = gmm

        self._fitted = True

    def sample(self, n_samples_per_category: int = 2817,
               n_levels: int = 40,
               max_attempts_factor: int = 3
               ) -> Dict[str, np.ndarray]:
        """
        Generate augmented atmospheric profiles.

        Parameters
        ----------
        n_samples_per_category : int
            Target number of valid samples per category.
        n_levels : int
            Number of pressure levels.
        max_attempts_factor : int
            Sample max_attempts_factor × n_samples, then filter.

        Returns
        -------
        augmented : dict with keys 'T', 'H2O', 'O3', 'category'
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before sample()")

        p = pressure_levels(n_levels)
        rng = np.random.RandomState(self.seed + 1)

        all_T, all_H2O, all_O3, all_cat = [], [], [], []

        for cat in sorted(self._pca_models.keys()):
            pca = self._pca_models[cat]
            gmm = self._gmm_models[cat]
            mean = self._scaler_mean[cat]
            std = self._scaler_std[cat]

            # Over-sample to account for humidity filtering
            n_attempt = n_samples_per_category * max_attempts_factor

            z_samples, _ = gmm.sample(n_attempt)
            y_A_norm = pca.inverse_transform(z_samples)
            y_A = y_A_norm * std + mean

            # Split back into T, H2O, O3
            T_aug = y_A[:, :n_levels]
            H2O_aug = y_A[:, n_levels:2*n_levels]
            O3_aug = y_A[:, 2*n_levels:3*n_levels]

            # Physical clipping
            T_aug = np.clip(T_aug, 170.0, 340.0)
            H2O_aug = np.clip(H2O_aug, 1e-5, 30.0)  # g/kg
            O3_aug = np.clip(O3_aug, 0.001, 20.0)     # ppmv

            # Humidity filter
            keep = np.ones(n_attempt, dtype=bool)
            for i in range(n_attempt):
                rh = relative_humidity_from_mixing_ratio(
                    H2O_aug[i], T_aug[i], p)
                if np.max(rh) > self.rh_threshold:
                    keep[i] = False

            T_aug = T_aug[keep][:n_samples_per_category]
            H2O_aug = H2O_aug[keep][:n_samples_per_category]
            O3_aug = O3_aug[keep][:n_samples_per_category]

            n_got = len(T_aug)
            all_T.append(T_aug)
            all_H2O.append(H2O_aug)
            all_O3.append(O3_aug)
            all_cat.append(np.full(n_got, cat, dtype=np.int64))

        return {
            'T': np.concatenate(all_T, axis=0).astype(np.float32),
            'H2O': np.concatenate(all_H2O, axis=0).astype(np.float32),
            'O3': np.concatenate(all_O3, axis=0).astype(np.float32),
            'category': np.concatenate(all_cat, axis=0),
        }


def augment_tigr_dataset(data_original: Dict[str, np.ndarray],
                          n_augmented_per_cat: int = 2817,
                          n_pca: int = 15,
                          n_gmm: int = 10,
                          seed: int = 42
                          ) -> Dict[str, np.ndarray]:
    """
    Convenience function: fit augmenter and merge with original data.

    Parameters
    ----------
    data_original : dict
        Original TIGR data.
    n_augmented_per_cat : int
        Number of augmented samples per category.
    n_pca : int
        PCA components.
    n_gmm : int
        GMM components.
    seed : int
        Random seed.

    Returns
    -------
    merged : dict
        Combined original + augmented data.
    """
    augmenter = AtmosphericAugmenter(
        n_pca_components=n_pca,
        n_gmm_components=n_gmm,
        random_seed=seed,
    )
    augmenter.fit(data_original)
    data_aug = augmenter.sample(
        n_samples_per_category=n_augmented_per_cat,
        n_levels=data_original['T'].shape[1],
    )

    merged = {}
    for key in ['T', 'H2O', 'O3']:
        merged[key] = np.concatenate(
            [data_original[key], data_aug[key]], axis=0)
    merged['category'] = np.concatenate(
        [data_original['category'], data_aug['category']], axis=0)
    if 'pressure' in data_original:
        merged['pressure'] = data_original['pressure']

    return merged


# ===================================================================
# Tests
# ===================================================================

def _test_augmentation():
    from data.tigr_loader import generate_synthetic_tigr

    print("[TEST] Generating base TIGR data...")
    data = generate_synthetic_tigr(n_profiles=600, n_levels=40, seed=42)
    n_orig = len(data['T'])
    print(f"  Original profiles: {n_orig}")

    print("[TEST] Fitting augmenter (PCA + GMM)...")
    augmenter = AtmosphericAugmenter(n_pca_components=15,
                                      n_gmm_components=10,
                                      random_seed=42)
    augmenter.fit(data)

    print("[TEST] Sampling augmented profiles...")
    aug = augmenter.sample(n_samples_per_category=500, n_levels=40)
    n_aug = len(aug['T'])
    print(f"  Augmented profiles: {n_aug}")

    # Physical checks
    assert aug['T'].min() > 160, f"T min too low: {aug['T'].min()}"
    assert aug['H2O'].min() > 0, "H2O must be positive"
    assert aug['O3'].min() > 0, "O3 must be positive"

    print(f"  Aug T range: [{aug['T'].min():.1f}, {aug['T'].max():.1f}] K")
    print(f"  Aug H2O range: [{aug['H2O'].min():.4f}, "
          f"{aug['H2O'].max():.2f}] g/kg")
    print(f"  Aug O3 range: [{aug['O3'].min():.4f}, "
          f"{aug['O3'].max():.2f}] ppmv")

    # Merge test
    merged = augment_tigr_dataset(data, n_augmented_per_cat=500, seed=42)
    n_merged = len(merged['T'])
    print(f"  Merged total: {n_merged} (orig {n_orig} + aug {n_aug})")
    assert n_merged >= n_orig

    print("[TEST] Augmentation PASSED")


if __name__ == "__main__":
    _test_augmentation()