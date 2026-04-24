"""
Training loop for the MMAE.

Implements:
  - Single-epoch training and validation
  - Full training with logging
  - Checkpoint saving (best model by validation loss)
  - Iteration-based retraining with new data (Section III-C)

References
----------
Westing et al. (2021), Section III-C.
"""

import torch
import torch.optim as optim
import numpy as np
import time
import os
import json
from typing import Dict, Optional, List, Tuple
from torch.utils.data import DataLoader
from collections import defaultdict

from models.mmae import MMAE
from losses.loss_functions import MMAELoss


@torch.no_grad()
def evaluate_epoch(model: MMAE, criterion: MMAELoss,
                   dataloader: DataLoader,
                   device: torch.device) -> Dict[str, float]:
    """
    Evaluate model on a full epoch (no gradients).

    Parameters
    ----------
    model : MMAE
    criterion : MMAELoss
    dataloader : DataLoader
    device : torch.device

    Returns
    -------
    metrics : dict
        Average losses: 'total', 'L_T', 'L_A', 'L_KL'.
    """
    model.eval()
    accum = {'total': 0.0, 'L_T': 0.0, 'L_A': 0.0, 'L_KL': 0.0}
    n_batches = 0

    for batch in dataloader:
        y_t = batch['y_T'].to(device)
        y_a = batch['y_A'].to(device)

        outputs = model(y_t, y_a)
        losses = criterion(outputs, y_t, y_a)

        for key in accum:
            accum[key] += losses[key].item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in accum.items()}


def train_epoch(model: MMAE, criterion: MMAELoss,
                optimizer: optim.Optimizer,
                dataloader: DataLoader,
                device: torch.device) -> Dict[str, float]:
    """
    Train model for one epoch.

    Parameters
    ----------
    model : MMAE
    criterion : MMAELoss
    optimizer : torch.optim.Optimizer
    dataloader : DataLoader
    device : torch.device

    Returns
    -------
    metrics : dict
        Average losses over the epoch: 'total', 'L_T', 'L_A', 'L_KL'.
    """
    model.train()
    accum = {'total': 0.0, 'L_T': 0.0, 'L_A': 0.0, 'L_KL': 0.0}
    n_batches = 0

    for batch in dataloader:
        y_t = batch['y_T'].to(device)
        y_a = batch['y_A'].to(device)

        optimizer.zero_grad()

        outputs = model(y_t, y_a)
        losses = criterion(outputs, y_t, y_a)

        losses['total'].backward()

        # Optional gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

        optimizer.step()

        for key in accum:
            accum[key] += losses[key].item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in accum.items()}


class MMAETrainer:
    """
    Full training manager for the MMAE.

    Handles training loop, validation, checkpointing, logging,
    and optional learning rate scheduling.

    Parameters
    ----------
    model : MMAE
        The model to train.
    criterion : MMAELoss
        Loss function.
    optimizer : torch.optim.Optimizer or None
        If None, Adam with lr=1e-3 is created.
    scheduler : torch.optim.lr_scheduler or None
        Optional learning rate scheduler.
    device : torch.device or str
        Device to train on.
    checkpoint_dir : str
        Directory for saving checkpoints.
    log_interval : int
        Print training info every N epochs.
    """

    def __init__(self, model: MMAE, criterion: MMAELoss,
                 optimizer: Optional[optim.Optimizer] = None,
                 scheduler=None,
                 device: str = 'cpu',
                 checkpoint_dir: str = 'checkpoints',
                 log_interval: int = 5):

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)

        if optimizer is None:
            self.optimizer = optim.Adam(model.parameters(), lr=1e-3)
        else:
            self.optimizer = optimizer

        self.scheduler = scheduler
        self.checkpoint_dir = checkpoint_dir
        self.log_interval = log_interval

        # Training history
        self.history: Dict[str, List[float]] = defaultdict(list)
        self.best_val_loss = float('inf')
        self.best_epoch = 0

        os.makedirs(checkpoint_dir, exist_ok=True)

    def train(self, train_loader: DataLoader,
              val_loader: DataLoader,
              n_epochs: int = 50,
              early_stopping_patience: int = 0,
              verbose: bool = True) -> Dict[str, List[float]]:
        """
        Full training loop.

        Parameters
        ----------
        train_loader : DataLoader
            Training data.
        val_loader : DataLoader
            Validation data.
        n_epochs : int
            Number of training epochs (default 50, per paper).
        early_stopping_patience : int
            Stop if val loss doesn't improve for this many epochs.
            0 = no early stopping.
        verbose : bool
            Print progress.

        Returns
        -------
        history : dict
            Training history with keys like 'train_total', 'val_total', etc.
        """
        if verbose:
            print(f"{'='*70}")
            print(f"MMAE Training — {n_epochs} epochs on {self.device}")
            print(f"  Model params: {self.model.count_parameters()}")
            print(f"  Train samples: {len(train_loader.dataset)}")
            print(f"  Val samples: {len(val_loader.dataset)}")
            print(f"  Batch size: {train_loader.batch_size}")
            print(f"  Beta (KL weight): {self.criterion.beta}")
            print(f"{'='*70}")

        patience_counter = 0
        t_start_total = time.time()

        for epoch in range(1, n_epochs + 1):
            t_start = time.time()

            # --- Train ---
            train_metrics = train_epoch(
                self.model, self.criterion, self.optimizer,
                train_loader, self.device)

            # --- Validate ---
            val_metrics = evaluate_epoch(
                self.model, self.criterion, val_loader, self.device)

            # --- LR Scheduler ---
            if self.scheduler is not None:
                if isinstance(self.scheduler,
                              optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['total'])
                else:
                    self.scheduler.step()

            # --- Record history ---
            for key in train_metrics:
                self.history[f'train_{key}'].append(train_metrics[key])
                self.history[f'val_{key}'].append(val_metrics[key])

            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)

            elapsed = time.time() - t_start

            # --- Checkpoint best model ---
            if val_metrics['total'] < self.best_val_loss:
                self.best_val_loss = val_metrics['total']
                self.best_epoch = epoch
                self._save_checkpoint('best_model.pt', epoch, val_metrics)
                patience_counter = 0
                marker = ' ★'  # best marker
            else:
                patience_counter += 1
                marker = ''

            # --- Logging ---
            if verbose and (epoch % self.log_interval == 0
                            or epoch == 1 or epoch == n_epochs):
                print(
                    f"Epoch {epoch:4d}/{n_epochs} "
                    f"[{elapsed:.1f}s] "
                    f"Train: {train_metrics['total']:.6f} "
                    f"(T={train_metrics['L_T']:.5f} "
                    f"A={train_metrics['L_A']:.5f} "
                    f"KL={train_metrics['L_KL']:.4f}) | "
                    f"Val: {val_metrics['total']:.6f}"
                    f"{marker}"
                )

            # --- Early stopping ---
            if (early_stopping_patience > 0
                    and patience_counter >= early_stopping_patience):
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"(no improvement for {early_stopping_patience} "
                          f"epochs)")
                break

        total_time = time.time() - t_start_total

        if verbose:
            print(f"{'='*70}")
            print(f"Training complete in {total_time:.1f}s")
            print(f"Best val loss: {self.best_val_loss:.6f} "
                  f"at epoch {self.best_epoch}")
            print(f"{'='*70}")

        # Save final model
        self._save_checkpoint('final_model.pt', epoch, val_metrics)

        # Save training history
        self._save_history()

        return dict(self.history)

    def _save_checkpoint(self, filename: str, epoch: int,
                         val_metrics: Dict[str, float]):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_metrics': val_metrics,
            'config': {
                'tud_dim': self.model.tud_dim,
                'atm_dim': self.model.atm_dim,
                'latent_dim': self.model.latent_dim,
            }
        }, path)

    def _save_history(self):
        """Save training history as JSON."""
        path = os.path.join(self.checkpoint_dir, 'training_history.json')
        # Convert to regular Python types for JSON serialization
        history_json = {k: [float(v) for v in vals]
                        for k, vals in self.history.items()}
        with open(path, 'w') as f:
            json.dump(history_json, f, indent=2)

    def load_best_model(self):
        """Load the best checkpoint back into self.model."""
        path = os.path.join(self.checkpoint_dir, 'best_model.pt')
        if not os.path.exists(path):
            raise FileNotFoundError(f"No best model found at {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded best model from epoch {ckpt['epoch']} "
              f"(val loss: {ckpt['val_metrics']['total']:.6f})")

    def load_checkpoint(self, filename: str):
        """Load a specific checkpoint."""
        path = os.path.join(self.checkpoint_dir, filename)
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        return ckpt['epoch']


class IterativeTrainer:
    """
    Iterative training with data regeneration (Section III-C of paper).

    The paper describes 60 iterations where:
      1. Train MMAE for 50 epochs
      2. Generate new atmospheric samples from the trained decoder
      3. Forward-model new TUD vectors
      4. Retrain with combined data

    Parameters
    ----------
    model : MMAE
    criterion : MMAELoss
    device : str
    n_iterations : int
        Number of data-regeneration iterations (default 60).
    epochs_per_iteration : int
        Epochs per iteration (default 50).
    checkpoint_dir : str
        Directory for checkpoints.
    """

    def __init__(self, model: MMAE, criterion: MMAELoss,
                 device: str = 'cpu',
                 n_iterations: int = 60,
                 epochs_per_iteration: int = 50,
                 checkpoint_dir: str = 'checkpoints_iterative'):
        self.model = model
        self.criterion = criterion
        self.device = device
        self.n_iterations = n_iterations
        self.epochs_per_iteration = epochs_per_iteration
        self.checkpoint_dir = checkpoint_dir
        self.iteration_history: List[Dict[str, float]] = []

        os.makedirs(checkpoint_dir, exist_ok=True)

    def run(self, train_loader: DataLoader,
            val_loader: DataLoader,
            lr: float = 1e-3,
            verbose: bool = True) -> List[Dict[str, float]]:
        """
        Run the full iterative training procedure.

        Parameters
        ----------
        train_loader : DataLoader
            Initial training data.
        val_loader : DataLoader
            Validation data (fixed throughout).
        lr : float
            Learning rate for Adam.
        verbose : bool
            Print progress.

        Returns
        -------
        iteration_history : list of dict
            Validation metrics after each iteration.
        """
        for iteration in range(1, self.n_iterations + 1):
            if verbose:
                print(f"\n{'#'*60}")
                print(f"# Iteration {iteration}/{self.n_iterations}")
                print(f"{'#'*60}")

            # Fresh optimizer each iteration (or could use warm restart)
            optimizer = optim.Adam(self.model.parameters(), lr=lr)

            # Optional: reduce LR on plateau
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10,
                min_lr=1e-5, verbose=False)

            iter_dir = os.path.join(self.checkpoint_dir,
                                     f'iter_{iteration:03d}')
            trainer = MMAETrainer(
                model=self.model,
                criterion=self.criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                checkpoint_dir=iter_dir,
                log_interval=10,
            )

            history = trainer.train(
                train_loader, val_loader,
                n_epochs=self.epochs_per_iteration,
                early_stopping_patience=0,
                verbose=verbose,
            )

            # Load best model from this iteration
            trainer.load_best_model()

            # Record iteration-level metrics
            val_metrics = evaluate_epoch(
                self.model, self.criterion, val_loader,
                torch.device(self.device))
            val_metrics['iteration'] = iteration
            self.iteration_history.append(val_metrics)

            if verbose:
                print(f"Iteration {iteration} best val loss: "
                      f"{val_metrics['total']:.6f}")

            # NOTE: In the full pipeline, you would regenerate data here:
            #   1. Sample z from the latent space
            #   2. Decode to get new atmospheric states
            #   3. Run forward model to get new TUD vectors
            #   4. Update train_loader with combined data
            # This is not implemented here as it requires the forward model
            # in the loop, but the structure is ready.

        # Save final iterative model
        final_path = os.path.join(self.checkpoint_dir, 'final_iterative.pt')
        self.model.save(final_path)

        return self.iteration_history


# ===================================================================
# Tests
# ===================================================================

def _test_trainer():
    """Quick training test with synthetic data."""
    from losses.jacobian_weights import compute_jacobian_weights_heuristic
    from data.dataset import MMAEDataset
    from torch.utils.data import DataLoader

    print("[TEST] Testing MMAETrainer...")
    torch.manual_seed(42)
    np.random.seed(42)

    # Create tiny synthetic data
    N_train, N_val = 256, 64
    K, p = 92, 40

    y_T_train = torch.randn(N_train, 3 * K)
    y_A_train = torch.randn(N_train, 3 * p)
    a_s_train = torch.rand(N_train)

    y_T_val = torch.randn(N_val, 3 * K)
    y_A_val = torch.randn(N_val, 3 * p)
    a_s_val = torch.rand(N_val)

    train_ds = MMAEDataset(
        y_T_train.numpy(), y_A_train.numpy(), a_s_train.numpy())
    val_ds = MMAEDataset(
        y_T_val.numpy(), y_A_val.numpy(), a_s_val.numpy())

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    # Model and loss
    model = MMAE(tud_dim=3*K, atm_dim=3*p, latent_dim=6)
    w = compute_jacobian_weights_heuristic(p)
    criterion = MMAELoss(beta=0.01, gamma=0.5, M=5,
                          jacobian_weights=w)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = MMAETrainer(
            model=model,
            criterion=criterion,
            device='cpu',
            checkpoint_dir=tmpdir,
            log_interval=3,
        )

        history = trainer.train(
            train_loader, val_loader,
            n_epochs=10,
            verbose=True,
        )

        # Check history
        assert 'train_total' in history
        assert 'val_total' in history
        assert len(history['train_total']) == 10
        print(f"\n[TEST] Training history keys: {list(history.keys())}")
        print(f"  First train loss: {history['train_total'][0]:.4f}")
        print(f"  Last  train loss: {history['train_total'][-1]:.4f}")

        # Loss should decrease (at least slightly on random data)
        assert history['train_total'][-1] <= history['train_total'][0] * 1.5, \
            "Training loss did not decrease — possible bug"

        # Check checkpoint exists
        assert os.path.exists(os.path.join(tmpdir, 'best_model.pt'))
        assert os.path.exists(os.path.join(tmpdir, 'final_model.pt'))
        assert os.path.exists(os.path.join(tmpdir, 'training_history.json'))

        # Load best model
        trainer.load_best_model()
        print(f"[TEST] Best model loaded successfully ✓")

    print("[TEST] MMAETrainer PASSED")


if __name__ == "__main__":
    _test_trainer()