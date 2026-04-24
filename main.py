#!/usr/bin/env python3
"""
main.py — End-to-end MMAE training pipeline.

Multimodal Autoencoder for LWIR In-Scene Atmospheric Compensation.

Usage
-----
  python main.py                       # Train with default config
  python main.py --config my.yaml      # Train with custom config
  python main.py --sweep               # Run hyperparameter sweep
  python main.py --eval checkpoint.pt  # Evaluate a saved model

References
----------
Westing et al., "Multimodal Representation Learning and Set Attention
for LWIR In-Scene Atmospheric Compensation," IEEE JSTARS, vol. 14,
pp. 127-140, 2021.
"""

import argparse
import os
import sys
import json
import time
import yaml
import numpy as np
import torch

# ---------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(config_device: str) -> torch.device:
    """Resolve device string to torch.device."""
    if config_device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(config_device)


def load_config(path: str = 'config.yaml') -> dict:
    """Load YAML configuration file."""
    if not os.path.exists(path):
        print(f"[WARN] Config file '{path}' not found. Using defaults.")
        return get_default_config()
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_default_config() -> dict:
    """Return default configuration dictionary."""
    return {
        'model': {
            'tud_dim': 276, 'atm_dim': 120, 'latent_dim': 6,
            'n_bands': 92, 'n_levels': 40,
        },
        'loss': {
            'beta': 0.01, 'gamma': 0.5, 'M': 10, 't_pixel': 300.0,
        },
        'training': {
            'learning_rate': 1e-3, 'batch_size': 512, 'n_epochs': 50,
            'early_stopping_patience': 0, 'gradient_clip_norm': 10.0,
            'optimizer': 'adam', 'seed': 42,
        },
        'data': {
            'n_synthetic_profiles': 2311, 'n_augmented_per_category': 2817,
            'humidity_threshold': 0.96, 'val_fraction': 0.15,
            'normalize': True,
            'altitudes_km_start': 0.15, 'altitudes_km_end': 3.05,
            'altitudes_km_step': 0.10, 'pca_components': 15,
            'gmm_components': 10,
        },
        'evaluation': {
            'n_emissivity_points': 100, 'continuity_radius': 0.1,
            'continuity_n_perturbations': 10,
            'continuity_max_samples': 500,
        },
        'sweep': {
            'beta_values': [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
            'gamma_values': [0.5], 'M_values': [10], 'sweep_epochs': 50,
        },
        'output': {
            'checkpoint_dir': 'checkpoints', 'plot_dir': 'plots',
            'log_interval': 5, 'device': 'auto',
        },
    }


# ---------------------------------------------------------------
# Pipeline Steps
# ---------------------------------------------------------------

def step_generate_data(cfg: dict, verbose: bool = True):
    """Step 1: Generate synthetic atmospheric data + TUD vectors."""
    from data.tigr_loader import generate_synthetic_tigr
    from data.augmentation import augment_tigr_dataset
    from data.modtran_interface import generate_training_data

    d_cfg = cfg['data']

    if verbose:
        print("\n" + "=" * 60)
        print("STEP 1: Data Generation")
        print("=" * 60)

    # 1a. Generate base TIGR profiles
    print("  Generating synthetic TIGR profiles...")
    base_data = generate_synthetic_tigr(
        n_profiles=d_cfg['n_synthetic_profiles'],
        n_levels=cfg['model']['n_levels'],
        seed=cfg['training']['seed'],
        apply_humidity_filter=True,
    )
    n_base = len(base_data['T'])
    print(f"  → {n_base} base profiles (after humidity filter)")

    # 1b. Augment with PCA + GMM
    print("  Augmenting with PCA + GMM...")
    augmented_data = augment_tigr_dataset(
        base_data,
        n_augmented_per_cat=d_cfg['n_augmented_per_category'],
        n_pca=d_cfg['pca_components'],
        n_gmm=d_cfg['gmm_components'],
        seed=cfg['training']['seed'],
    )
    n_total = len(augmented_data['T'])
    print(f"  → {n_total} total atmospheric profiles "
          f"({n_base} original + {n_total - n_base} augmented)")

    # 1c. Forward model to generate TUD vectors
    altitudes = np.arange(
        d_cfg['altitudes_km_start'],
        d_cfg['altitudes_km_end'] + 0.01,
        d_cfg['altitudes_km_step'],
    )
    # For speed during testing, limit altitudes
    if n_total > 5000:
        # Sub-sample altitudes if data is large
        alt_step = max(1, len(altitudes) // 5)
        altitudes = altitudes[::alt_step]
        print(f"  [NOTE] Using {len(altitudes)} altitudes for speed")

    print(f"  Running forward model for {len(altitudes)} altitudes...")
    dataset = generate_training_data(
        augmented_data,
        altitudes_km=altitudes,
        n_bands=cfg['model']['n_bands'],
        verbose=verbose,
    )

    print(f"  → Dataset: y_T {dataset['y_T'].shape}, "
          f"y_A {dataset['y_A'].shape}, a_s {dataset['a_s'].shape}")

    return dataset


def step_create_dataloaders(cfg: dict, dataset: dict, verbose: bool = True):
    """Step 2: Create PyTorch DataLoaders."""
    from data.dataset import create_dataloaders

    if verbose:
        print("\n" + "=" * 60)
        print("STEP 2: Creating DataLoaders")
        print("=" * 60)

    train_loader, val_loader, scaler_T, scaler_A = create_dataloaders(
        dataset,
        val_fraction=cfg['data']['val_fraction'],
        batch_size=cfg['training']['batch_size'],
        normalize=cfg['data']['normalize'],
        seed=cfg['training']['seed'],
    )

    print(f"  Train: {len(train_loader.dataset)} samples, "
          f"{len(train_loader)} batches")
    print(f"  Val:   {len(val_loader.dataset)} samples, "
          f"{len(val_loader)} batches")

    return train_loader, val_loader, scaler_T, scaler_A


def step_train(cfg: dict, train_loader, val_loader,
               device: torch.device, verbose: bool = True):
    """Step 3: Train the MMAE."""
    from models.mmae import MMAE
    from losses.loss_functions import MMAELoss
    from losses.jacobian_weights import compute_jacobian_weights_heuristic
    from training.trainer import MMAETrainer

    if verbose:
        print("\n" + "=" * 60)
        print("STEP 3: Training MMAE")
        print("=" * 60)

    # Create model
    model = MMAE(
        tud_dim=cfg['model']['tud_dim'],
        atm_dim=cfg['model']['atm_dim'],
        latent_dim=cfg['model']['latent_dim'],
    )
    print(f"  Model parameters: {model.count_parameters()}")

    # Create loss
    jac_weights = compute_jacobian_weights_heuristic(
        cfg['model']['n_levels'])
    criterion = MMAELoss(
        beta=cfg['loss']['beta'],
        gamma=cfg['loss']['gamma'],
        M=cfg['loss']['M'],
        K=cfg['model']['n_bands'],
        n_levels=cfg['model']['n_levels'],
        jacobian_weights=jac_weights,
        t_pixel=cfg['loss']['t_pixel'],
    )

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg['training']['learning_rate'])

    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)

    # Trainer
    trainer = MMAETrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=str(device),
        checkpoint_dir=cfg['output']['checkpoint_dir'],
        log_interval=cfg['output']['log_interval'],
    )

    history = trainer.train(
        train_loader, val_loader,
        n_epochs=cfg['training']['n_epochs'],
        early_stopping_patience=cfg['training']['early_stopping_patience'],
        verbose=verbose,
    )

    # Load best model
    trainer.load_best_model()

    return model, criterion, history, trainer


def step_evaluate(cfg: dict, model, dataloader, device: torch.device,
                   verbose: bool = True):
    """Step 4: Evaluate the trained model."""
    from evaluation.metrics import compute_auc_bt_dataset, latent_continuity
    from losses.loss_functions import MMAELoss
    from losses.jacobian_weights import compute_jacobian_weights_heuristic

    if verbose:
        print("\n" + "=" * 60)
        print("STEP 4: Evaluation")
        print("=" * 60)

    # AUC-BT
    print("  Computing AUC-BT...")
    auc_stats = compute_auc_bt_dataset(
        model, dataloader, device,
        n_eps_points=cfg['evaluation']['n_emissivity_points'],
        t_pixel=cfg['loss']['t_pixel'],
    )
    print(f"  AUC-BT: mean={auc_stats['auc_bt_mean']:.4f} K, "
          f"std={auc_stats['auc_bt_std']:.4f} K, "
          f"median={auc_stats['auc_bt_median']:.4f} K")

    # Latent continuity
    print("  Computing latent space continuity (Algorithm 1)...")
    cont = latent_continuity(
        model, dataloader, device,
        radius=cfg['evaluation']['continuity_radius'],
        n_perturbations=cfg['evaluation']['continuity_n_perturbations'],
        max_samples=min(
            cfg['evaluation']['continuity_max_samples'],
            len(dataloader.dataset)),
    )
    print(f"  ΔAUC-BT (continuity): mean={cont['delta_auc_bt_mean']:.4f}, "
          f"std={cont['delta_auc_bt_std']:.4f}")

    results = {
        'auc_bt': auc_stats,
        'continuity': cont,
    }

    # Save results
    results_path = os.path.join(cfg['output']['checkpoint_dir'],
                                 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {results_path}")

    return results


def step_visualize(cfg: dict, model, dataloader, device: torch.device,
                    history=None, sweep_results=None, verbose: bool = True):
    """Step 5: Generate all visualization plots."""
    from evaluation.visualize import generate_all_plots

    if verbose:
        print("\n" + "=" * 60)
        print("STEP 5: Visualization")
        print("=" * 60)

    generate_all_plots(
        model, dataloader, device,
        output_dir=cfg['output']['plot_dir'],
        history=history,
        sweep_results=sweep_results,
    )


def step_sweep(cfg: dict, train_loader, val_loader,
               verbose: bool = True):
    """Run hyperparameter sweep over β."""
    from training.hyperparameter_sweep import HyperparameterSweep

    if verbose:
        print("\n" + "=" * 60)
        print("HYPERPARAMETER SWEEP")
        print("=" * 60)

    s_cfg = cfg['sweep']
    sweep = HyperparameterSweep(
        tud_dim=cfg['model']['tud_dim'],
        atm_dim=cfg['model']['atm_dim'],
        latent_dim=cfg['model']['latent_dim'],
        n_levels=cfg['model']['n_levels'],
        device=str(get_device(cfg['output']['device'])),
        base_dir=os.path.join(cfg['output']['checkpoint_dir'], 'sweep'),
    )

    results = sweep.run(
        train_loader, val_loader,
        beta_values=s_cfg['beta_values'],
        gamma_values=s_cfg['gamma_values'],
        M_values=s_cfg['M_values'],
        n_epochs=s_cfg['sweep_epochs'],
        lr=cfg['training']['learning_rate'],
        seed=cfg['training']['seed'],
        verbose=verbose,
    )

    best = sweep.get_best_config()
    print(f"\nBest configuration: β={best['beta']}, "
          f"val_total={best['val_total']:.6f}")

    return results


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='MMAE — Multimodal Autoencoder Training Pipeline')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to YAML configuration file')
    parser.add_argument('--sweep', action='store_true',
                        help='Run hyperparameter sweep instead of single train')
    parser.add_argument('--eval', type=str, default=None,
                        help='Path to checkpoint for evaluation only')
    parser.add_argument('--no-viz', action='store_true',
                        help='Skip visualization step')
    parser.add_argument('--quick', action='store_true',
                        help='Quick run with reduced data (for testing)')
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)

    # Quick mode overrides for testing
    if args.quick:
        cfg['data']['n_synthetic_profiles'] = 100
        cfg['data']['n_augmented_per_category'] = 50
        cfg['training']['n_epochs'] = 5
        cfg['training']['batch_size'] = 64
        cfg['evaluation']['continuity_max_samples'] = 30
        cfg['evaluation']['n_emissivity_points'] = 20
        cfg['sweep']['sweep_epochs'] = 3
        cfg['sweep']['beta_values'] = [0.0, 0.01]
        print("[QUICK MODE] Using reduced settings for fast testing")

    # Set seed
    seed = cfg['training']['seed']
    set_seed(seed)

    # Device
    device = get_device(cfg['output']['device'])
    print(f"Using device: {device}")

    # Log config
    print("\n--- Configuration ---")
    print(json.dumps(cfg, indent=2, default=str))

    t_start = time.time()

    # --- Data Generation ---
    dataset = step_generate_data(cfg, verbose=True)

    # --- DataLoaders ---
    train_loader, val_loader, scaler_T, scaler_A = \
        step_create_dataloaders(cfg, dataset, verbose=True)

    # Save scalers
    ckpt_dir = cfg['output']['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    if scaler_T is not None:
        torch.save({
            'scaler_T': scaler_T.state_dict(),
            'scaler_A': scaler_A.state_dict(),
        }, os.path.join(ckpt_dir, 'scalers.pt'))

    if args.sweep:
        # --- Hyperparameter Sweep ---
        sweep_results = step_sweep(cfg, train_loader, val_loader)

        if not args.no_viz:
            # Visualize sweep results (use a simple model for plots)
            from models.mmae import MMAE
            model = MMAE(cfg['model']['tud_dim'],
                          cfg['model']['atm_dim'],
                          cfg['model']['latent_dim'])
            step_visualize(cfg, model, val_loader, device,
                            sweep_results=sweep_results)

    elif args.eval is not None:
        # --- Evaluation Only ---
        from models.mmae import MMAE
        model = MMAE.load(args.eval, device=device)
        print(f"Loaded model from {args.eval}")
        results = step_evaluate(cfg, model, val_loader, device)

        if not args.no_viz:
            step_visualize(cfg, model, val_loader, device)

    else:
        # --- Full Training Pipeline ---
        model, criterion, history, trainer = step_train(
            cfg, train_loader, val_loader, device)

        # Evaluate
        results = step_evaluate(cfg, model, val_loader, device)

        # Visualize
        if not args.no_viz:
            step_visualize(cfg, model, val_loader, device,
                            history=history)

        # Save final model using MMAE's save method
        model.save(os.path.join(ckpt_dir, 'mmae_final.pt'))

    total_time = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()