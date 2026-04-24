"""
Hyperparameter sweep for the MMAE.

Implements grid search over β ∈ {0, 1e-4, 1e-3, 1e-2, 1e-1, 1}
and optionally γ, M, as described in Figures 5 and 6 of the paper.

References
----------
Westing et al. (2021), Section IV, Figures 5-6.
"""

import torch
import torch.optim as optim
import numpy as np
import os
import json
import time
from typing import Dict, List, Optional, Any
from torch.utils.data import DataLoader
from collections import defaultdict

from models.mmae import MMAE
from losses.loss_functions import MMAELoss
from losses.jacobian_weights import compute_jacobian_weights_heuristic
from training.trainer import MMAETrainer


@torch.no_grad()
def quick_evaluate(model: MMAE, criterion: MMAELoss,
                   val_loader: DataLoader,
                   device: torch.device) -> Dict[str, float]:
    """Quick validation evaluation returning loss components."""
    model.eval()
    accum = {'total': 0.0, 'L_T': 0.0, 'L_A': 0.0, 'L_KL': 0.0}
    n = 0
    for batch in val_loader:
        y_t = batch['y_T'].to(device)
        y_a = batch['y_A'].to(device)
        outputs = model(y_t, y_a)
        losses = criterion(outputs, y_t, y_a)
        for k in accum:
            accum[k] += losses[k].item()
        n += 1
    return {k: v / max(n, 1) for k, v in accum.items()}


class HyperparameterSweep:
    """
    Grid search over MMAE hyperparameters.

    Default sweep follows the paper: β ∈ {0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0}.

    Parameters
    ----------
    tud_dim : int
        TUD vector dimension (default 276).
    atm_dim : int
        Atmospheric state dimension (default 120).
    latent_dim : int
        Latent space dimension (default 6).
    n_levels : int
        Number of pressure levels (default 40).
    device : str
        Device for training.
    base_dir : str
        Base directory for all sweep outputs.
    """

    def __init__(self, tud_dim: int = 276, atm_dim: int = 120,
                 latent_dim: int = 6, n_levels: int = 40,
                 device: str = 'cpu', base_dir: str = 'sweep_results'):
        self.tud_dim = tud_dim
        self.atm_dim = atm_dim
        self.latent_dim = latent_dim
        self.n_levels = n_levels
        self.device = device
        self.base_dir = base_dir
        self.results: List[Dict[str, Any]] = []

        os.makedirs(base_dir, exist_ok=True)

    def run(self, train_loader: DataLoader,
            val_loader: DataLoader,
            beta_values: Optional[List[float]] = None,
            gamma_values: Optional[List[float]] = None,
            M_values: Optional[List[int]] = None,
            n_epochs: int = 50,
            lr: float = 1e-3,
            seed: int = 42,
            verbose: bool = True) -> List[Dict[str, Any]]:
        """
        Run the hyperparameter sweep.

        Parameters
        ----------
        train_loader : DataLoader
        val_loader : DataLoader
        beta_values : list of float
            β values to sweep. Default: [0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0].
        gamma_values : list of float
            γ values to sweep. Default: [0.5].
        M_values : list of int
            M (emissivity samples) to sweep. Default: [10].
        n_epochs : int
            Epochs per configuration.
        lr : float
            Learning rate.
        seed : int
            Base random seed.
        verbose : bool
            Print progress.

        Returns
        -------
        results : list of dict
            Each dict has 'beta', 'gamma', 'M', 'val_total', 'val_L_T',
            'val_L_A', 'val_L_KL', 'train_time'.
        """
        if beta_values is None:
            beta_values = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        if gamma_values is None:
            gamma_values = [0.5]
        if M_values is None:
            M_values = [10]

        # Pre-compute Jacobian weights (shared across runs)
        jac_weights = compute_jacobian_weights_heuristic(
            self.n_levels, device=None)

        total_configs = len(beta_values) * len(gamma_values) * len(M_values)
        config_idx = 0

        if verbose:
            print(f"{'='*70}")
            print(f"Hyperparameter Sweep: {total_configs} configurations")
            print(f"  β values:  {beta_values}")
            print(f"  γ values:  {gamma_values}")
            print(f"  M values:  {M_values}")
            print(f"  Epochs:    {n_epochs}")
            print(f"{'='*70}")

        for beta in beta_values:
            for gamma in gamma_values:
                for M in M_values:
                    config_idx += 1
                    config_name = f"b{beta:.0e}_g{gamma}_M{M}"

                    if verbose:
                        print(f"\n--- Config {config_idx}/{total_configs}: "
                              f"β={beta}, γ={gamma}, M={M} ---")

                    # Set seed for reproducibility
                    torch.manual_seed(seed)
                    np.random.seed(seed)

                    # Fresh model
                    model = MMAE(
                        tud_dim=self.tud_dim,
                        atm_dim=self.atm_dim,
                        latent_dim=self.latent_dim,
                    )

                    # Loss with current hyperparameters
                    criterion = MMAELoss(
                        beta=beta,
                        gamma=gamma,
                        M=M,
                        K=self.tud_dim // 3,
                        n_levels=self.n_levels,
                        jacobian_weights=jac_weights,
                    )

                    optimizer = optim.Adam(model.parameters(), lr=lr)

                    config_dir = os.path.join(self.base_dir, config_name)

                    trainer = MMAETrainer(
                        model=model,
                        criterion=criterion,
                        optimizer=optimizer,
                        device=self.device,
                        checkpoint_dir=config_dir,
                        log_interval=max(n_epochs // 5, 1),
                    )

                    t_start = time.time()
                    history = trainer.train(
                        train_loader, val_loader,
                        n_epochs=n_epochs,
                        verbose=verbose,
                    )
                    train_time = time.time() - t_start

                    # Load best model and evaluate
                    trainer.load_best_model()
                    val_metrics = quick_evaluate(
                        model, criterion, val_loader,
                        torch.device(self.device))

                    result = {
                        'beta': beta,
                        'gamma': gamma,
                        'M': M,
                        'val_total': val_metrics['total'],
                        'val_L_T': val_metrics['L_T'],
                        'val_L_A': val_metrics['L_A'],
                        'val_L_KL': val_metrics['L_KL'],
                        'train_time': train_time,
                        'best_epoch': trainer.best_epoch,
                        'config_name': config_name,
                    }
                    self.results.append(result)

                    if verbose:
                        print(f"  → Val total: {val_metrics['total']:.6f} "
                              f"(L_T={val_metrics['L_T']:.5f}, "
                              f"L_A={val_metrics['L_A']:.5f}, "
                              f"L_KL={val_metrics['L_KL']:.4f})")

        # Save all results
        self._save_results()

        # Print summary
        if verbose:
            self._print_summary()

        return self.results

    def _save_results(self):
        """Save sweep results as JSON."""
        path = os.path.join(self.base_dir, 'sweep_results.json')
        with open(path, 'w') as f:
            json.dump(self.results, f, indent=2)

    def _print_summary(self):
        """Print sorted results summary."""
        print(f"\n{'='*70}")
        print("SWEEP SUMMARY (sorted by val_total)")
        print(f"{'='*70}")
        sorted_results = sorted(self.results, key=lambda x: x['val_total'])
        for i, r in enumerate(sorted_results):
            marker = " ← BEST" if i == 0 else ""
            print(f"  β={r['beta']:<8.0e}  γ={r['gamma']:<4}  M={r['M']:<3}  "
                  f"val_total={r['val_total']:.6f}  "
                  f"L_T={r['val_L_T']:.5f}  "
                  f"L_A={r['val_L_A']:.5f}  "
                  f"L_KL={r['val_L_KL']:.4f}{marker}")

    def get_best_config(self) -> Dict[str, Any]:
        """Return the configuration with lowest validation loss."""
        if not self.results:
            raise RuntimeError("No results yet. Run sweep first.")
        return min(self.results, key=lambda x: x['val_total'])


# ===================================================================
# Tests
# ===================================================================

def _test_sweep():
    """Quick sweep test with tiny data and few configs."""
    from data.dataset import MMAEDataset
    from torch.utils.data import DataLoader

    print("[TEST] Testing HyperparameterSweep (tiny)...")
    torch.manual_seed(42)
    np.random.seed(42)

    N_train, N_val = 128, 32
    K, p = 92, 40

    train_ds = MMAEDataset(
        np.random.randn(N_train, 3*K).astype(np.float32),
        np.random.randn(N_train, 3*p).astype(np.float32),
        np.random.rand(N_train).astype(np.float32))
    val_ds = MMAEDataset(
        np.random.randn(N_val, 3*K).astype(np.float32),
        np.random.randn(N_val, 3*p).astype(np.float32),
        np.random.rand(N_val).astype(np.float32))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        sweep = HyperparameterSweep(
            tud_dim=3*K, atm_dim=3*p, latent_dim=6,
            n_levels=p, device='cpu', base_dir=tmpdir)

        results = sweep.run(
            train_loader, val_loader,
            beta_values=[0.0, 0.01],
            gamma_values=[0.5],
            M_values=[5],
            n_epochs=5,
            verbose=True,
        )

        assert len(results) == 2
        best = sweep.get_best_config()
        print(f"\n[TEST] Best config: β={best['beta']}, "
              f"val_total={best['val_total']:.6f}")

        # Check files saved
        assert os.path.exists(os.path.join(tmpdir, 'sweep_results.json'))

    print("[TEST] HyperparameterSweep PASSED")


if __name__ == "__main__":
    _test_sweep()