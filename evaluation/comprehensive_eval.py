"""
Comprehensive evaluation matching the paper's reported metrics.

Computes all metrics from Section IV of the paper:
  - AUC-BT for ŷ_T (direct TUD reconstruction)
  - AUC-BT for ŷ_A → forward model → TUD (atmospheric state quality)
  - Per-component atmospheric RMSE (T, H2O, O3)
  - Latent space statistics
  - Continuity measure (Algorithm 1)
  - Per-altitude evaluation

References
----------
Westing et al. (2021), Section IV, Tables I-II, Figures 5-12.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from torch.utils.data import DataLoader
from collections import defaultdict

from models.mmae import MMAE
from losses.radiative_transfer import split_tud, sebass_wavelengths, SEBASS_N_BANDS
from evaluation.metrics import AUC_BT, E_epsilon, compute_auc_bt_dataset, latent_continuity


def per_component_rmse(y_a_hat: torch.Tensor,
                        y_a: torch.Tensor,
                        n_levels: int = 40) -> Dict[str, float]:
    """
    Compute RMSE for each atmospheric component separately.

    Parameters
    ----------
    y_a_hat : torch.Tensor, shape (B, 3p)
    y_a : torch.Tensor, shape (B, 3p)
    n_levels : int

    Returns
    -------
    rmse : dict with keys 'T_rmse', 'H2O_rmse', 'O3_rmse', 'total_rmse'
    """
    p = n_levels
    T_err   = ((y_a_hat[:, :p] - y_a[:, :p]) ** 2).mean().sqrt().item()
    H2O_err = ((y_a_hat[:, p:2*p] - y_a[:, p:2*p]) ** 2).mean().sqrt().item()
    O3_err  = ((y_a_hat[:, 2*p:3*p] - y_a[:, 2*p:3*p]) ** 2).mean().sqrt().item()
    total   = ((y_a_hat - y_a) ** 2).mean().sqrt().item()

    return {
        'T_rmse': T_err,
        'H2O_rmse': H2O_err,
        'O3_rmse': O3_err,
        'total_rmse': total,
    }


def latent_space_statistics(model: MMAE,
                             dataloader: DataLoader,
                             device: torch.device,
                             max_samples: int = 5000) -> Dict[str, float]:
    """
    Compute statistics of the learned latent space.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    max_samples : int

    Returns
    -------
    stats : dict
        'z_mean_norm'    : mean of ||μ||
        'z_std_mean'     : mean of σ across all dimensions
        'z_std_std'      : std of σ
        'kl_per_dim'     : average KL per latent dimension
        'active_dims'    : number of dimensions with KL > 0.1
        'variance_ratio' : PCA explained variance ratios of z
    """
    model.eval()
    all_mu = []
    all_sigma = []

    with torch.no_grad():
        for batch in dataloader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)
            mu, sigma, _ = model.encode(y_t, y_a)
            all_mu.append(mu.cpu())
            all_sigma.append(sigma.cpu())
            if sum(m.shape[0] for m in all_mu) >= max_samples:
                break

    mu_all = torch.cat(all_mu)[:max_samples]
    sigma_all = torch.cat(all_sigma)[:max_samples]

    # KL per dimension
    sigma_sq = sigma_all ** 2
    kl_per_dim = 0.5 * (mu_all ** 2 + sigma_sq - 1 - torch.log(sigma_sq + 1e-8))
    kl_per_dim_mean = kl_per_dim.mean(dim=0)  # (c,)

    # Active dimensions (KL > threshold)
    active_dims = (kl_per_dim_mean > 0.1).sum().item()

    # PCA of latent codes
    from sklearn.decomposition import PCA
    mu_np = mu_all.numpy()
    pca = PCA(n_components=mu_np.shape[1])
    pca.fit(mu_np)
    var_ratio = pca.explained_variance_ratio_

    return {
        'z_mean_norm': mu_all.norm(dim=1).mean().item(),
        'z_std_mean': sigma_all.mean().item(),
        'z_std_std': sigma_all.std().item(),
        'kl_per_dim': kl_per_dim_mean.tolist(),
        'kl_total': kl_per_dim_mean.sum().item(),
        'active_dims': active_dims,
        'variance_ratio': var_ratio.tolist(),
        'n_samples': len(mu_all),
    }


def per_altitude_evaluation(model: MMAE,
                              dataloader: DataLoader,
                              device: torch.device,
                              n_eps_points: int = 50) -> Dict[str, List]:
    """
    Evaluate AUC-BT grouped by sensor altitude.

    This reveals altitude-dependent performance, which is critical
    since different altitudes produce different path lengths.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    n_eps_points : int

    Returns
    -------
    results : dict with keys
        'altitudes'    : list of unique altitudes
        'auc_bt_mean'  : mean AUC-BT per altitude
        'auc_bt_std'   : std AUC-BT per altitude
        'n_samples'    : count per altitude
    """
    model.eval()
    alt_aucs = defaultdict(list)

    with torch.no_grad():
        for batch in dataloader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)
            a_s = batch['a_s']

            outputs = model(y_t, y_a)
            auc = AUC_BT(outputs['y_t_hat'], y_t,
                          n_eps_points=n_eps_points)

            for i in range(len(a_s)):
                alt_key = round(a_s[i].item(), 2)
                alt_aucs[alt_key].append(auc[i].item())

    altitudes = sorted(alt_aucs.keys())
    means = [np.mean(alt_aucs[a]) for a in altitudes]
    stds  = [np.std(alt_aucs[a]) for a in altitudes]
    counts = [len(alt_aucs[a]) for a in altitudes]

    return {
        'altitudes': altitudes,
        'auc_bt_mean': means,
        'auc_bt_std': stds,
        'n_samples': counts,
    }


def full_evaluation(model: MMAE,
                     val_loader: DataLoader,
                     device: torch.device,
                     n_levels: int = 40,
                     n_eps_points: int = 50,
                     continuity_radius: float = 0.1,
                     verbose: bool = True) -> Dict:
    """
    Run all evaluation metrics and return comprehensive results.

    Parameters
    ----------
    model : MMAE
    val_loader : DataLoader
    device : torch.device
    n_levels : int
    n_eps_points : int
    continuity_radius : float
    verbose : bool

    Returns
    -------
    results : dict
        Complete evaluation results.
    """
    results = {}

    # 1. AUC-BT
    if verbose:
        print("  [1/5] Computing AUC-BT...")
    results['auc_bt'] = compute_auc_bt_dataset(
        model, val_loader, device, n_eps_points=n_eps_points)

    # 2. Per-component atmospheric RMSE
    if verbose:
        print("  [2/5] Computing atmospheric RMSE...")
    model.eval()
    all_ya_hat, all_ya = [], []
    with torch.no_grad():
        for batch in val_loader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)
            out = model(y_t, y_a)
            all_ya_hat.append(out['y_a_hat'].cpu())
            all_ya.append(y_a.cpu())
    ya_hat_cat = torch.cat(all_ya_hat)
    ya_cat = torch.cat(all_ya)
    results['atm_rmse'] = per_component_rmse(ya_hat_cat, ya_cat, n_levels)

    # 3. Latent space statistics
    if verbose:
        print("  [3/5] Computing latent space statistics...")
    results['latent_stats'] = latent_space_statistics(
        model, val_loader, device)

    # 4. Latent continuity
    if verbose:
        print("  [4/5] Computing latent continuity (Algorithm 1)...")
    results['continuity'] = latent_continuity(
        model, val_loader, device,
        radius=continuity_radius,
        n_perturbations=5,
        n_eps_points=min(n_eps_points, 30),
        max_samples=200,
    )

    # 5. Per-altitude evaluation
    if verbose:
        print("  [5/5] Computing per-altitude AUC-BT...")
    results['per_altitude'] = per_altitude_evaluation(
        model, val_loader, device, n_eps_points=min(n_eps_points, 30))

    # Print summary
    if verbose:
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS SUMMARY")
        print("=" * 60)
        print(f"  AUC-BT: {results['auc_bt']['auc_bt_mean']:.4f} ± "
              f"{results['auc_bt']['auc_bt_std']:.4f} K")
        print(f"  Atmospheric RMSE:")
        for k, v in results['atm_rmse'].items():
            print(f"    {k}: {v:.4f}")
        print(f"  Latent space:")
        print(f"    Active dimensions: "
              f"{results['latent_stats']['active_dims']}/"
              f"{len(results['latent_stats']['kl_per_dim'])}")
        print(f"    Total KL: {results['latent_stats']['kl_total']:.4f}")
        print(f"  Continuity (ΔAUC-BT): "
              f"{results['continuity']['delta_auc_bt_mean']:.4f} ± "
              f"{results['continuity']['delta_auc_bt_std']:.4f}")
        if results['per_altitude']['altitudes']:
            best_alt_idx = int(np.argmin(results['per_altitude']['auc_bt_mean']))
            worst_alt_idx = int(np.argmax(results['per_altitude']['auc_bt_mean']))
            print(f"  Best altitude: "
                  f"{results['per_altitude']['altitudes'][best_alt_idx]:.2f} km "
                  f"(AUC-BT={results['per_altitude']['auc_bt_mean'][best_alt_idx]:.4f})")
            print(f"  Worst altitude: "
                  f"{results['per_altitude']['altitudes'][worst_alt_idx]:.2f} km "
                  f"(AUC-BT={results['per_altitude']['auc_bt_mean'][worst_alt_idx]:.4f})")
        print("=" * 60)

    return results


# ===================================================================
# Tests
# ===================================================================

def _test_comprehensive_eval():
    from data.dataset import MMAEDataset
    from torch.utils.data import DataLoader

    print("[TEST] Testing comprehensive evaluation...")
    torch.manual_seed(42)

    K, p, N = 92, 40, 64
    model = MMAE(3*K, 3*p, 6)
    ds = MMAEDataset(
        np.random.randn(N, 3*K).astype(np.float32),
        np.random.randn(N, 3*p).astype(np.float32),
        np.random.uniform(0.5, 3.0, N).astype(np.float32))
    dl = DataLoader(ds, batch_size=32)

    results = full_evaluation(
        model, dl, torch.device('cpu'),
        n_levels=p, n_eps_points=10,
        continuity_radius=0.1, verbose=True)

    assert 'auc_bt' in results
    assert 'atm_rmse' in results
    assert 'latent_stats' in results
    assert 'continuity' in results
    assert 'per_altitude' in results

    print("[TEST] Comprehensive evaluation PASSED")


if __name__ == "__main__":
    _test_comprehensive_eval()