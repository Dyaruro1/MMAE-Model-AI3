"""
PyTorch Dataset and DataLoader utilities for MMAE training.

Provides:
  - MMAEDataset: wraps (y_T, y_A, a_s) tensors with optional normalization
  - StandardScaler: per-feature z-score normalization (fitted on training set)
  - create_dataloaders: convenience function for train/val split

References
----------
Westing et al. (2021), Section III.
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


class StandardScaler:
    """
    Z-score normalization: x_norm = (x - mean) / std.

    Fitted on training data, applied to train/val/test consistently.

    Parameters
    ----------
    epsilon : float
        Small constant added to std to avoid division by zero.
    """

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon
        self.mean_: Optional[np.ndarray] = None
        self.std_:  Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> 'StandardScaler':
        """
        Compute mean and std from training data.

        Parameters
        ----------
        X : np.ndarray, shape (N, D)

        Returns
        -------
        self
        """
        self.mean_ = X.mean(axis=0).astype(np.float32)
        self.std_  = X.std(axis=0).astype(np.float32)
        self.std_[self.std_ < self.epsilon] = 1.0
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Normalize X using fitted statistics."""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_norm: np.ndarray) -> np.ndarray:
        """Undo normalization."""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        return (X_norm * self.std_ + self.mean_).astype(np.float32)

    def inverse_transform_torch(self, X_norm: torch.Tensor) -> torch.Tensor:
        """Undo normalization for PyTorch tensors."""
        mean_t = torch.from_numpy(self.mean_).to(X_norm.device)
        std_t  = torch.from_numpy(self.std_).to(X_norm.device)
        return X_norm * std_t + mean_t

    def transform_torch(self, X: torch.Tensor) -> torch.Tensor:
        """Normalize PyTorch tensor."""
        mean_t = torch.from_numpy(self.mean_).to(X.device)
        std_t  = torch.from_numpy(self.std_).to(X.device)
        return (X - mean_t) / std_t

    def state_dict(self) -> Dict[str, np.ndarray]:
        """Serialize scaler state."""
        return {'mean': self.mean_, 'std': self.std_}

    def load_state_dict(self, state: Dict[str, np.ndarray]):
        """Restore scaler state."""
        self.mean_ = state['mean']
        self.std_  = state['std']
        self._fitted = True


class MMAEDataset(Dataset):
    """
    PyTorch Dataset for MMAE training data.

    Stores (y_T, y_A, a_s) triplets. Optionally applies z-score
    normalization using pre-fitted scalers.

    Parameters
    ----------
    y_T : np.ndarray, shape (N, 3K)
        TUD vectors.
    y_A : np.ndarray, shape (N, 3p)
        Atmospheric state vectors.
    a_s : np.ndarray, shape (N,)
        Sensor altitudes [km].
    scaler_T : StandardScaler, optional
        Pre-fitted scaler for y_T.
    scaler_A : StandardScaler, optional
        Pre-fitted scaler for y_A.
    """

    def __init__(self, y_T: np.ndarray, y_A: np.ndarray, a_s: np.ndarray,
                 scaler_T: Optional[StandardScaler] = None,
                 scaler_A: Optional[StandardScaler] = None):
        super().__init__()
        # Apply normalization if scalers are provided
        if scaler_T is not None:
            self.y_T = torch.from_numpy(scaler_T.transform(y_T))
        else:
            self.y_T = torch.from_numpy(y_T.astype(np.float32))

        if scaler_A is not None:
            self.y_A = torch.from_numpy(scaler_A.transform(y_A))
        else:
            self.y_A = torch.from_numpy(y_A.astype(np.float32))

        self.a_s = torch.from_numpy(a_s.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y_T)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'y_T': self.y_T[idx],
            'y_A': self.y_A[idx],
            'a_s': self.a_s[idx],
        }


def create_dataloaders(
        dataset_dict: Dict[str, np.ndarray],
        val_fraction: float = 0.15,
        batch_size: int = 512,
        normalize: bool = True,
        num_workers: int = 0,
        seed: int = 42
) -> Tuple[DataLoader, DataLoader, Optional[StandardScaler],
           Optional[StandardScaler]]:
    """
    Create train and validation DataLoaders with optional normalization.

    Parameters
    ----------
    dataset_dict : dict
        Output of generate_training_data() with 'y_T', 'y_A', 'a_s'.
    val_fraction : float
        Fraction of data used for validation.
    batch_size : int
        Batch size.
    normalize : bool
        Whether to apply z-score normalization.
    num_workers : int
        DataLoader workers.
    seed : int
        Random seed for split.

    Returns
    -------
    train_loader : DataLoader
    val_loader : DataLoader
    scaler_T : StandardScaler or None
    scaler_A : StandardScaler or None
    """
    y_T = dataset_dict['y_T']
    y_A = dataset_dict['y_A']
    a_s = dataset_dict['a_s']

    N = len(y_T)
    n_val = int(N * val_fraction)
    n_train = N - n_val

    # Deterministic split
    rng = np.random.RandomState(seed)
    indices = rng.permutation(N)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    # Fit scalers on training set only
    scaler_T = None
    scaler_A = None

    if normalize:
        scaler_T = StandardScaler()
        scaler_T.fit(y_T[train_idx])

        scaler_A = StandardScaler()
        scaler_A.fit(y_A[train_idx])

    # Create datasets
    train_ds = MMAEDataset(y_T[train_idx], y_A[train_idx], a_s[train_idx],
                            scaler_T, scaler_A)
    val_ds   = MMAEDataset(y_T[val_idx], y_A[val_idx], a_s[val_idx],
                            scaler_T, scaler_A)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, drop_last=False,
                               pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, drop_last=False,
                               pin_memory=True)

    return train_loader, val_loader, scaler_T, scaler_A


# ===================================================================
# Tests
# ===================================================================

def _test_dataset():
    N = 200
    K = 92
    p = 40

    y_T = np.random.randn(N, 3 * K).astype(np.float32)
    y_A = np.random.randn(N, 3 * p).astype(np.float32)
    a_s = np.random.uniform(0.15, 3.0, N).astype(np.float32)

    # Test without normalization
    ds = MMAEDataset(y_T, y_A, a_s)
    assert len(ds) == N
    sample = ds[0]
    assert sample['y_T'].shape == (276,)
    assert sample['y_A'].shape == (120,)
    assert sample['a_s'].shape == ()
    print(f"[TEST] MMAEDataset: N={len(ds)}, "
          f"y_T={sample['y_T'].shape}, y_A={sample['y_A'].shape} ✓")

    # Test with normalization
    scaler_T = StandardScaler().fit(y_T)
    scaler_A = StandardScaler().fit(y_A)
    ds_norm = MMAEDataset(y_T, y_A, a_s, scaler_T, scaler_A)
    sample_norm = ds_norm[0]
    # Normalized data should have mean ≈ 0, std ≈ 1 per feature
    all_yT = ds_norm.y_T.numpy()
    assert abs(all_yT.mean()) < 0.5, f"Mean too far from 0: {all_yT.mean()}"
    print(f"[TEST] Normalized y_T mean: {all_yT.mean():.4f}, "
          f"std: {all_yT.std():.4f} ✓")

    # Test DataLoader creation
    data_dict = {'y_T': y_T, 'y_A': y_A, 'a_s': a_s}
    train_dl, val_dl, sc_T, sc_A = create_dataloaders(
        data_dict, val_fraction=0.2, batch_size=32, normalize=True)

    print(f"[TEST] Train batches: {len(train_dl)}, "
          f"Val batches: {len(val_dl)} ✓")

    for batch in train_dl:
        assert batch['y_T'].shape[1] == 276
        assert batch['y_A'].shape[1] == 120
        print(f"[TEST] Batch shape: y_T={batch['y_T'].shape}, "
              f"y_A={batch['y_A'].shape}, a_s={batch['a_s'].shape} ✓")
        break

    # Test inverse transform
    sample_orig = y_T[0]
    sample_norm_np = scaler_T.transform(sample_orig.reshape(1, -1))
    sample_back = scaler_T.inverse_transform(sample_norm_np)
    err = np.abs(sample_orig - sample_back.flatten()).max()
    assert err < 1e-5, f"Inverse transform error: {err}"
    print(f"[TEST] Scaler round-trip error: {err:.2e} ✓")

    print("[TEST] All dataset tests PASSED")


if __name__ == "__main__":
    _test_dataset() 