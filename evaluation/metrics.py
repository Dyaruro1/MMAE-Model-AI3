"""
Evaluation metrics for the MMAE.

Implements:
  - AUC-BT (Area Under the Curve — Brightness Temperature RMSE)
  - E(ε) — per-emissivity RMSE in brightness temperature
  - Latent space continuity (Algorithm 1 from the paper)

References
----------
Westing et al. (2021), Section III-D, Algorithm 1, Figures 5-6.
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from torch.utils.data import DataLoader

from models.mmae import MMAE
from losses.radiative_transfer import (
    planck, at_sensor_radiance, brightness_temperature,
    split_tud, sebass_wavelengths, SEBASS_N_BANDS
)


def E_epsilon(y_t_hat: torch.Tensor,
              y_t: torch.Tensor,
              emissivity: float,
              wavelengths: Optional[torch.Tensor] = None,
              K: int = SEBASS_N_BANDS,
              t_pixel: float = 300.0) -> torch.Tensor:
    """
    Per-emissivity RMSE in brightness temperature space.

    E(ε) = sqrt( (1/K) Σ_i [T_BB(λ_i, ε, ŷ_T) - T_BB(λ_i, ε, y_T)]² )

    Parameters
    ----------
    y_t_hat : torch.Tensor, shape (B, 3K)
        Reconstructed TUD vectors.
    y_t : torch.Tensor, shape (B, 3K)
        Ground-truth TUD vectors.
    emissivity : float
        Grey-body emissivity value.
    wavelengths : torch.Tensor, shape (K,), optional
        Band-center wavelengths [m]. Auto-generated if None.
    K : int
        Number of bands.
    t_pixel : float
        Pixel temperature [K].

    Returns
    -------
    rmse : torch.Tensor, shape (B,)
        RMSE in brightness temperature for each sample.
    """
    if wavelengths is None:
        wavelengths = sebass_wavelengths(K, device=y_t.device)

    tau_hat, la_hat, ld_hat = split_tud(y_t_hat, K)
    tau_gt, la_gt, ld_gt = split_tud(y_t, K)

    L_hat = at_sensor_radiance(tau_hat, la_hat, ld_hat,
                                emissivity, wavelengths, t_pixel)
    L_gt = at_sensor_radiance(tau_gt, la_gt, ld_gt,
                               emissivity, wavelengths, t_pixel)

    T_hat = brightness_temperature(wavelengths, L_hat)
    T_gt = brightness_temperature(wavelengths, L_gt)

    mse = ((T_hat - T_gt) ** 2).mean(dim=-1)  # (B,)
    rmse = torch.sqrt(mse + 1e-10)

    return rmse


def AUC_BT(y_t_hat: torch.Tensor,
           y_t: torch.Tensor,
           n_eps_points: int = 100,
           wavelengths: Optional[torch.Tensor] = None,
           K: int = SEBASS_N_BANDS,
           t_pixel: float = 300.0) -> torch.Tensor:
    """
    Area Under the Curve of Brightness Temperature RMSE vs emissivity.

    AUC-BT = ∫₀¹ E(ε) dε  (computed via trapezoidal rule)

    Parameters
    ----------
    y_t_hat : torch.Tensor, shape (B, 3K)
        Reconstructed TUD vectors.
    y_t : torch.Tensor, shape (B, 3K)
        Ground-truth TUD vectors.
    n_eps_points : int
        Number of emissivity samples (default 100).
    wavelengths : torch.Tensor, optional
        Band-center wavelengths [m].
    K : int
        Number of spectral bands.
    t_pixel : float
        Pixel temperature [K].

    Returns
    -------
    auc : torch.Tensor, shape (B,)
        AUC-BT for each sample in the batch.
    """
    if wavelengths is None:
        wavelengths = sebass_wavelengths(K, device=y_t.device)

    # Emissivities from small positive value to 1 (avoid ε=0 for stability)
    eps_values = torch.linspace(0.01, 1.0, n_eps_points, device=y_t.device)
    B = y_t.shape[0]

    # Collect E(ε) for each emissivity
    E_values = torch.zeros(B, n_eps_points, device=y_t.device)

    for j, eps_j in enumerate(eps_values):
        E_values[:, j] = E_epsilon(y_t_hat, y_t, eps_j.item(),
                                    wavelengths, K, t_pixel)

    # Trapezoidal integration over emissivity [0.01, 1.0]
    auc = torch.trapezoid(E_values, eps_values, dim=-1)  # (B,)

    return auc


def compute_auc_bt_dataset(model: MMAE,
                            dataloader: DataLoader,
                            device: torch.device,
                            n_eps_points: int = 100,
                            t_pixel: float = 300.0
                            ) -> Dict[str, float]:
    """
    Compute AUC-BT statistics over an entire dataset.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    n_eps_points : int
    t_pixel : float

    Returns
    -------
    stats : dict with keys
        'auc_bt_mean' : mean AUC-BT over all samples
        'auc_bt_std'  : std of AUC-BT
        'auc_bt_median' : median
        'auc_bt_max'    : max (worst case)
        'n_samples'     : total samples evaluated
    """
    model.eval()
    all_aucs = []

    with torch.no_grad():
        for batch in dataloader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)

            outputs = model(y_t, y_a)
            y_t_hat = outputs['y_t_hat']

            auc = AUC_BT(y_t_hat, y_t, n_eps_points=n_eps_points,
                          t_pixel=t_pixel)
            all_aucs.append(auc.cpu())

    all_aucs = torch.cat(all_aucs)

    return {
        'auc_bt_mean':   all_aucs.mean().item(),
        'auc_bt_std':    all_aucs.std().item(),
        'auc_bt_median': all_aucs.median().item(),
        'auc_bt_max':    all_aucs.max().item(),
        'n_samples':     len(all_aucs),
    }


# ===================================================================
# Algorithm 1: Latent Space Continuity Measure
# ===================================================================

def latent_continuity(model: MMAE,
                      dataloader: DataLoader,
                      device: torch.device,
                      radius: float = 0.1,
                      n_perturbations: int = 10,
                      n_eps_points: int = 50,
                      max_samples: int = 500,
                      t_pixel: float = 300.0) -> Dict[str, float]:
    """
    Measure latent space continuity (Algorithm 1 of the paper).

    Procedure:
      1. Encode N validation samples to z ∈ R^{N×c}
      2. Apply PCA whitening to z
      3. For each sample, generate perturbations on a hypersphere of radius r
      4. Decode perturbed z → ŷ_T
      5. Compute ΔAUC-BT between original and perturbed reconstructions
      6. Lower ΔAUC-BT = smoother/more continuous latent space

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    radius : float
        Perturbation radius r on the whitened hypersphere.
    n_perturbations : int
        Number of random perturbations per sample.
    n_eps_points : int
        Emissivity grid points for AUC-BT computation.
    max_samples : int
        Maximum number of validation samples to use.
    t_pixel : float
        Pixel temperature [K].

    Returns
    -------
    metrics : dict with keys
        'delta_auc_bt_mean'   : mean ΔAUC-BT
        'delta_auc_bt_std'    : std of ΔAUC-BT
        'delta_auc_bt_median' : median
        'n_samples'           : number of samples used
        'radius'              : perturbation radius used
    """
    model.eval()

    # --- Step 1: Encode all validation samples ---
    all_z = []
    all_y_t = []
    all_y_a = []

    with torch.no_grad():
        for batch in dataloader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)

            mu, sigma, z = model.encode(y_t, y_a)
            all_z.append(mu.cpu())  # Use mu (deterministic) for continuity
            all_y_t.append(y_t.cpu())
            all_y_a.append(y_a.cpu())

            if sum(zz.shape[0] for zz in all_z) >= max_samples:
                break

    z_all = torch.cat(all_z)[:max_samples]       # (N, c)
    y_t_all = torch.cat(all_y_t)[:max_samples]   # (N, 3K)
    N = z_all.shape[0]
    c = z_all.shape[1]

    # --- Step 2: PCA whitening ---
    z_np = z_all.numpy()
    z_mean = z_np.mean(axis=0)
    z_centered = z_np - z_mean

    # Covariance matrix
    cov = np.cov(z_centered.T)  # (c, c)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Clamp eigenvalues for numerical stability
    eigenvalues = np.maximum(eigenvalues, 1e-6)

    # Whitening: z_white = Λ^{-1/2} U^T z_centered
    Lambda_inv_sqrt = np.diag(1.0 / np.sqrt(eigenvalues))
    W = Lambda_inv_sqrt @ eigenvectors.T  # whitening matrix (c, c)
    W_inv = eigenvectors @ np.diag(np.sqrt(eigenvalues))  # inverse

    z_white = (W @ z_centered.T).T  # (N, c)
    z_white_t = torch.from_numpy(z_white.astype(np.float32))

    W_inv_t = torch.from_numpy(W_inv.astype(np.float32))
    z_mean_t = torch.from_numpy(z_mean.astype(np.float32))

    # --- Step 3-6: Perturb and measure ---
    delta_aucs = []

    with torch.no_grad():
        for i in range(N):
            z_w_i = z_white_t[i]  # (c,)

            # Original reconstruction
            z_orig = (W_inv_t @ z_w_i) + z_mean_t  # unwhiten
            z_orig = z_orig.unsqueeze(0).to(device)
            y_t_hat_orig, _ = model.generate(z_orig)

            for _ in range(n_perturbations):
                # Random direction on unit hypersphere
                x = torch.randn(c)
                direction = x / (x.norm() + 1e-10)
                delta = radius * direction

                # Perturbed whitened z
                z_w_pert = z_w_i + delta

                # Unwhiten
                z_pert = (W_inv_t @ z_w_pert) + z_mean_t
                z_pert = z_pert.unsqueeze(0).to(device)

                y_t_hat_pert, _ = model.generate(z_pert)

                # ΔAUC-BT between original and perturbed
                auc_delta = AUC_BT(
                    y_t_hat_pert, y_t_hat_orig,
                    n_eps_points=n_eps_points, t_pixel=t_pixel)

                delta_aucs.append(auc_delta.item())

    delta_aucs = np.array(delta_aucs)

    return {
        'delta_auc_bt_mean':   float(delta_aucs.mean()),
        'delta_auc_bt_std':    float(delta_aucs.std()),
        'delta_auc_bt_median': float(np.median(delta_aucs)),
        'n_samples':           N,
        'n_perturbations':     n_perturbations,
        'radius':              radius,
    }


# ===================================================================
# Tests
# ===================================================================

def _test_metrics():
    print("[TEST] Testing evaluation metrics...")
    torch.manual_seed(42)

    K = 92
    B = 8
    lam = sebass_wavelengths(K)

    # Create synthetic TUD vectors with small differences
    y_t = torch.rand(B, 3 * K) * 0.5 + 0.3  # transmittance-like
    y_t_hat = y_t + 0.001 * torch.randn_like(y_t)

    # --- E(ε) test ---
    e_05 = E_epsilon(y_t_hat, y_t, emissivity=0.5, K=K)
    assert e_05.shape == (B,), f"E_epsilon shape: {e_05.shape}"
    assert torch.all(e_05 >= 0), "RMSE must be non-negative"
    print(f"[TEST] E(ε=0.5): mean={e_05.mean():.4f} K ✓")

    # Perfect reconstruction → E ≈ 0
    e_perfect = E_epsilon(y_t, y_t, emissivity=0.5, K=K)
    assert e_perfect.max() < 0.01, \
        f"Perfect recon E should be ~0, got {e_perfect.max():.4f}"
    print(f"[TEST] E(ε=0.5) perfect: max={e_perfect.max():.6f} K ✓")

    # --- AUC-BT test ---
    auc = AUC_BT(y_t_hat, y_t, n_eps_points=20, K=K)
    assert auc.shape == (B,), f"AUC shape: {auc.shape}"
    assert torch.all(auc >= 0)
    print(f"[TEST] AUC-BT: mean={auc.mean():.4f} ✓")

    auc_perfect = AUC_BT(y_t, y_t, n_eps_points=20, K=K)
    assert auc_perfect.max() < 0.01, \
        f"Perfect AUC should be ~0, got {auc_perfect.max():.4f}"
    print(f"[TEST] AUC-BT perfect: max={auc_perfect.max():.6f} ✓")

    # --- Dataset-level test with model ---
    from data.dataset import MMAEDataset
    from torch.utils.data import DataLoader

    N = 64
    model = MMAE(tud_dim=3*K, atm_dim=120, latent_dim=6)
    ds = MMAEDataset(
        np.random.randn(N, 3*K).astype(np.float32),
        np.random.randn(N, 120).astype(np.float32),
        np.random.rand(N).astype(np.float32))
    dl = DataLoader(ds, batch_size=32)

    stats = compute_auc_bt_dataset(model, dl, torch.device('cpu'),
                                    n_eps_points=10)
    print(f"[TEST] Dataset AUC-BT: mean={stats['auc_bt_mean']:.4f}, "
          f"std={stats['auc_bt_std']:.4f}, n={stats['n_samples']} ✓")

    # --- Latent continuity test ---
    print("[TEST] Testing latent continuity (Algorithm 1)...")
    cont = latent_continuity(model, dl, torch.device('cpu'),
                              radius=0.1, n_perturbations=3,
                              n_eps_points=10, max_samples=16)
    print(f"[TEST] Latent continuity: ΔAUC-BT mean={cont['delta_auc_bt_mean']:.4f}, "
          f"std={cont['delta_auc_bt_std']:.4f} ✓")

    print("[TEST] All metric tests PASSED")


if __name__ == "__main__":
    _test_metrics()