"""
Visualization utilities for the MMAE.

Implements:
  - TUD reconstruction plots (τ, La, Ld)
  - Atmospheric profile reconstruction plots (T, H2O, O3)
  - AUC-BT curve: E(ε) vs ε
  - Latent traversal visualization (Figure 14)
  - Training history plots
  - Latent space 2D projections

References
----------
Westing et al. (2021), Figures 5, 6, 7, 14.
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, Optional, List, Tuple
from pathlib import Path

from models.mmae import MMAE
from losses.radiative_transfer import (
    sebass_wavelengths, split_tud, SEBASS_N_BANDS,
    planck, at_sensor_radiance, brightness_temperature
)
from evaluation.metrics import E_epsilon, AUC_BT


# ===================================================================
# Color and style settings
# ===================================================================

COLORS = {
    'tau': '#1f77b4',
    'La':  '#ff7f0e',
    'Ld':  '#2ca02c',
    'T':   '#d62728',
    'H2O': '#9467bd',
    'O3':  '#8c564b',
    'gt':  '#333333',
    'pred': '#e74c3c',
}

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 100,
})


# ===================================================================
# 1. TUD Reconstruction Plot
# ===================================================================

def plot_tud_reconstruction(y_t_gt: torch.Tensor,
                             y_t_hat: torch.Tensor,
                             wavelengths_um: Optional[np.ndarray] = None,
                             K: int = SEBASS_N_BANDS,
                             sample_idx: int = 0,
                             save_path: Optional[str] = None,
                             title: str = "TUD Reconstruction"):
    """
    Plot ground-truth vs reconstructed TUD components.

    Parameters
    ----------
    y_t_gt : torch.Tensor, shape (B, 3K) or (3K,)
    y_t_hat : torch.Tensor, shape (B, 3K) or (3K,)
    wavelengths_um : np.ndarray, optional
        Wavelengths in micrometers.
    K : int
        Number of bands.
    sample_idx : int
        Which sample to plot if batched.
    save_path : str, optional
        File path to save figure.
    title : str
        Figure title.
    """
    if y_t_gt.dim() == 2:
        y_t_gt = y_t_gt[sample_idx]
        y_t_hat = y_t_hat[sample_idx]

    y_t_gt = y_t_gt.detach().cpu()
    y_t_hat = y_t_hat.detach().cpu()

    if wavelengths_um is None:
        wavelengths_um = np.linspace(8.13, 12.48, K)

    tau_gt, la_gt, ld_gt = split_tud(y_t_gt, K)
    tau_hat, la_hat, ld_hat = split_tud(y_t_hat, K)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    components = [
        ('Transmittance τ(λ)', tau_gt, tau_hat, 'tau'),
        ('Upwelling La(λ)', la_gt, la_hat, 'La'),
        ('Downwelling Ld(λ)', ld_gt, ld_hat, 'Ld'),
    ]

    for ax, (label, gt, pred, ckey) in zip(axes, components):
        ax.plot(wavelengths_um, gt.numpy(), 'k-', linewidth=1.5,
                label='Ground Truth', alpha=0.8)
        ax.plot(wavelengths_um, pred.numpy(), '--', color=COLORS[ckey],
                linewidth=1.5, label='Reconstructed')
        ax.set_xlabel('Wavelength [μm]')
        ax.set_ylabel(label)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        residual = (pred - gt).abs().mean().item()
        ax.set_title(f'{label}\n(MAE={residual:.4e})')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved TUD plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 2. Atmospheric Profile Reconstruction Plot
# ===================================================================

def plot_atmospheric_reconstruction(y_a_gt: torch.Tensor,
                                     y_a_hat: torch.Tensor,
                                     pressure: Optional[np.ndarray] = None,
                                     n_levels: int = 40,
                                     sample_idx: int = 0,
                                     save_path: Optional[str] = None,
                                     title: str = "Atmospheric Profile Reconstruction"):
    """
    Plot ground-truth vs reconstructed atmospheric profiles.

    Parameters
    ----------
    y_a_gt : torch.Tensor, shape (B, 3p) or (3p,)
    y_a_hat : torch.Tensor, shape (B, 3p) or (3p,)
    pressure : np.ndarray, shape (p,), optional
        Pressure levels in hPa.
    n_levels : int
        Number of pressure levels per variable.
    sample_idx : int
    save_path : str, optional
    title : str
    """
    if y_a_gt.dim() == 2:
        y_a_gt = y_a_gt[sample_idx]
        y_a_hat = y_a_hat[sample_idx]

    y_a_gt = y_a_gt.detach().cpu().numpy()
    y_a_hat = y_a_hat.detach().cpu().numpy()

    if pressure is None:
        pressure = np.logspace(np.log10(1013.0), np.log10(0.5), n_levels)

    p = n_levels
    T_gt, H2O_gt, O3_gt = y_a_gt[:p], y_a_gt[p:2*p], y_a_gt[2*p:3*p]
    T_hat, H2O_hat, O3_hat = y_a_hat[:p], y_a_hat[p:2*p], y_a_hat[2*p:3*p]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    profiles = [
        ('Temperature [K]', T_gt, T_hat, COLORS['T']),
        ('H₂O Mixing Ratio [g/kg]', H2O_gt, H2O_hat, COLORS['H2O']),
        ('O₃ Mixing Ratio [ppmv]', O3_gt, O3_hat, COLORS['O3']),
    ]

    for ax, (ylabel, gt, pred, color) in zip(axes, profiles):
        ax.plot(gt, pressure, 'k-', linewidth=1.5, label='Ground Truth')
        ax.plot(pred, pressure, '--', color=color, linewidth=1.5,
                label='Reconstructed')
        ax.set_ylabel('Pressure [hPa]')
        ax.set_xlabel(ylabel)
        ax.set_yscale('log')
        ax.invert_yaxis()
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        mae = np.abs(gt - pred).mean()
        ax.set_title(f'{ylabel}\n(MAE={mae:.4f})')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved atmospheric plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 3. AUC-BT Curve
# ===================================================================

def plot_auc_bt_curve(y_t_gt: torch.Tensor,
                       y_t_hat: torch.Tensor,
                       n_eps_points: int = 100,
                       K: int = SEBASS_N_BANDS,
                       sample_idx: int = 0,
                       save_path: Optional[str] = None):
    """
    Plot the E(ε) curve for a single sample.

    Parameters
    ----------
    y_t_gt : torch.Tensor, shape (B, 3K)
    y_t_hat : torch.Tensor, shape (B, 3K)
    n_eps_points : int
    K : int
    sample_idx : int
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    eps_values = torch.linspace(0.01, 1.0, n_eps_points)
    E_values = []

    y_gt_s = y_t_gt[sample_idx:sample_idx+1]
    y_hat_s = y_t_hat[sample_idx:sample_idx+1]

    with torch.no_grad():
        for eps in eps_values:
            e = E_epsilon(y_hat_s, y_gt_s, eps.item(), K=K)
            E_values.append(e.item())

    E_values = np.array(E_values)
    auc = np.trapz(E_values, eps_values.numpy())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps_values.numpy(), E_values, 'b-', linewidth=2)
    ax.fill_between(eps_values.numpy(), E_values, alpha=0.15, color='blue')
    ax.set_xlabel('Emissivity ε')
    ax.set_ylabel('E(ε) — RMSE in Brightness Temperature [K]')
    ax.set_title(f'AUC-BT Curve (AUC = {auc:.4f} K)')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved AUC-BT plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 4. Latent Traversal Visualization (Figure 14)
# ===================================================================

def plot_latent_traversal(model: MMAE,
                           z_base: torch.Tensor,
                           K: int = SEBASS_N_BANDS,
                           n_steps: int = 21,
                           z_range: Tuple[float, float] = (-2.0, 2.0),
                           save_path: Optional[str] = None):
    """
    Visualize the effect of traversing each latent dimension (Figure 14).

    Creates a grid: rows = latent components, columns = TUD components
    (τ, La, Ld). Each line in a subplot corresponds to a different value
    of the traversed latent dimension, colored from blue (negative) to
    red (positive).

    Parameters
    ----------
    model : MMAE
    z_base : torch.Tensor, shape (c,) or (1, c)
    K : int
        Number of spectral bands.
    n_steps : int
        Number of traversal steps.
    z_range : tuple of float
        (min, max) range for the varied component.
    save_path : str, optional
        Path to save figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    c = model.latent_dim
    wavelengths_um = np.linspace(8.13, 12.48, K)

    fig, axes = plt.subplots(c, 3, figsize=(16, 3 * c),
                              squeeze=False)
    fig.suptitle('Latent Traversal — Effect on TUD Components',
                 fontsize=14, fontweight='bold', y=1.01)

    cmap = plt.cm.coolwarm

    col_titles = ['Transmittance τ(λ)', 'Upwelling La(λ)',
                  'Downwelling Ld(λ)']
    for col_idx, col_title in enumerate(col_titles):
        axes[0, col_idx].set_title(col_title, fontsize=12)

    for comp_idx in range(c):
        trav = model.latent_traversal(z_base, comp_idx, n_steps, z_range)
        y_t_trav = trav['y_t_hat'].detach().cpu()
        z_vals = trav['z_values'].detach().cpu().numpy()

        for step in range(n_steps):
            # Normalize color by position in traversal
            color = cmap(step / max(n_steps - 1, 1))
            tau, la, ld = split_tud(y_t_trav[step], K)

            axes[comp_idx, 0].plot(wavelengths_um, tau.numpy(),
                                    color=color, alpha=0.7, linewidth=0.8)
            axes[comp_idx, 1].plot(wavelengths_um, la.numpy(),
                                    color=color, alpha=0.7, linewidth=0.8)
            axes[comp_idx, 2].plot(wavelengths_um, ld.numpy(),
                                    color=color, alpha=0.7, linewidth=0.8)

        axes[comp_idx, 0].set_ylabel(f'z[{comp_idx}]', fontsize=11,
                                       fontweight='bold')

        for col_idx in range(3):
            axes[comp_idx, col_idx].grid(True, alpha=0.2)
            if comp_idx == c - 1:
                axes[comp_idx, col_idx].set_xlabel('Wavelength [μm]')

    # Add colorbar showing z values
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(z_range[0], z_range[1]))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6,
                         pad=0.02, label='Latent value')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved latent traversal plot to {save_path}")
    plt.close(fig)
    return fig


def plot_latent_traversal_atmospheric(model: MMAE,
                                       z_base: torch.Tensor,
                                       n_levels: int = 40,
                                       n_steps: int = 21,
                                       z_range: Tuple[float, float] = (-2.0, 2.0),
                                       save_path: Optional[str] = None):
    """
    Visualize latent traversal effect on atmospheric profiles.

    Similar to plot_latent_traversal but shows T, H2O, O3 profiles.

    Parameters
    ----------
    model : MMAE
    z_base : torch.Tensor, shape (c,) or (1, c)
    n_levels : int
    n_steps : int
    z_range : tuple
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    c = model.latent_dim
    pressure = np.logspace(np.log10(1013.0), np.log10(0.5), n_levels)

    fig, axes = plt.subplots(c, 3, figsize=(16, 3 * c), squeeze=False)
    fig.suptitle('Latent Traversal — Effect on Atmospheric Profiles',
                 fontsize=14, fontweight='bold', y=1.01)

    cmap = plt.cm.coolwarm
    col_titles = ['Temperature [K]', 'H₂O [g/kg]', 'O₃ [ppmv]']
    for col_idx, ct in enumerate(col_titles):
        axes[0, col_idx].set_title(ct, fontsize=12)

    for comp_idx in range(c):
        trav = model.latent_traversal(z_base, comp_idx, n_steps, z_range)
        y_a_trav = trav['y_a_hat'].detach().cpu().numpy()

        for step in range(n_steps):
            color = cmap(step / max(n_steps - 1, 1))
            T_p = y_a_trav[step, :n_levels]
            H2O_p = y_a_trav[step, n_levels:2*n_levels]
            O3_p = y_a_trav[step, 2*n_levels:3*n_levels]

            axes[comp_idx, 0].plot(T_p, pressure,
                                    color=color, alpha=0.7, linewidth=0.8)
            axes[comp_idx, 1].plot(H2O_p, pressure,
                                    color=color, alpha=0.7, linewidth=0.8)
            axes[comp_idx, 2].plot(O3_p, pressure,
                                    color=color, alpha=0.7, linewidth=0.8)

        axes[comp_idx, 0].set_ylabel(f'z[{comp_idx}]', fontsize=11,
                                       fontweight='bold')

        for col_idx in range(3):
            axes[comp_idx, col_idx].set_yscale('log')
            axes[comp_idx, col_idx].invert_yaxis()
            axes[comp_idx, col_idx].grid(True, alpha=0.2)
            if comp_idx == c - 1:
                axes[comp_idx, col_idx].set_xlabel('Pressure [hPa]')

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(z_range[0], z_range[1]))
    sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6,
                  pad=0.02, label='Latent value')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved atmospheric traversal plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 5. Training History Plots
# ===================================================================

def plot_training_history(history: Dict[str, List[float]],
                           save_path: Optional[str] = None):
    """
    Plot training and validation loss curves.

    Parameters
    ----------
    history : dict
        Output from MMAETrainer.train() with keys like
        'train_total', 'val_total', 'train_L_T', etc.
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('MMAE Training History', fontsize=14, fontweight='bold')

    epochs = np.arange(1, len(history.get('train_total', [])) + 1)

    if len(epochs) == 0:
        print("[WARN] Empty training history, skipping plot.")
        plt.close(fig)
        return fig

    # --- Total loss ---
    ax = axes[0, 0]
    ax.plot(epochs, history['train_total'], 'b-', label='Train', linewidth=1.5)
    ax.plot(epochs, history['val_total'], 'r-', label='Val', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # --- L_T ---
    ax = axes[0, 1]
    if 'train_L_T' in history:
        ax.plot(epochs, history['train_L_T'], 'b-', label='Train L_T',
                linewidth=1.5)
        ax.plot(epochs, history['val_L_T'], 'r-', label='Val L_T',
                linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L_T')
    ax.set_title('TUD Reconstruction Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- L_A ---
    ax = axes[1, 0]
    if 'train_L_A' in history:
        ax.plot(epochs, history['train_L_A'], 'b-', label='Train L_A',
                linewidth=1.5)
        ax.plot(epochs, history['val_L_A'], 'r-', label='Val L_A',
                linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L_A')
    ax.set_title('Atmospheric State Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- L_KL ---
    ax = axes[1, 1]
    if 'train_L_KL' in history:
        ax.plot(epochs, history['train_L_KL'], 'b-', label='Train L_KL',
                linewidth=1.5)
        ax.plot(epochs, history['val_L_KL'], 'r-', label='Val L_KL',
                linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L_KL')
    ax.set_title('KL Divergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 6. Latent Space 2D Projection
# ===================================================================

def plot_latent_space(model: MMAE,
                       dataloader,
                       device: torch.device,
                       method: str = 'pca',
                       color_by: str = 'altitude',
                       max_samples: int = 2000,
                       save_path: Optional[str] = None):
    """
    2D projection of the latent space, colored by a property.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    method : str
        Projection method: 'pca' or 'tsne'.
    color_by : str
        'altitude' to color by sensor altitude, or 'index' for sample index.
    max_samples : int
        Maximum number of samples to project.
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    model.eval()
    all_z = []
    all_color = []

    with torch.no_grad():
        for batch in dataloader:
            y_t = batch['y_T'].to(device)
            y_a = batch['y_A'].to(device)
            a_s = batch['a_s']

            mu, _, _ = model.encode(y_t, y_a)
            all_z.append(mu.cpu().numpy())

            if color_by == 'altitude':
                all_color.append(a_s.numpy())
            else:
                all_color.append(
                    np.arange(len(a_s), dtype=np.float32))

            if sum(z.shape[0] for z in all_z) >= max_samples:
                break

    z_np = np.concatenate(all_z)[:max_samples]
    c_np = np.concatenate(all_color)[:max_samples]

    # Project to 2D
    if method == 'pca':
        from sklearn.decomposition import PCA
        proj = PCA(n_components=2)
        z_2d = proj.fit_transform(z_np)
        axis_labels = (f'PC1 ({proj.explained_variance_ratio_[0]:.1%})',
                       f'PC2 ({proj.explained_variance_ratio_[1]:.1%})')
    elif method == 'tsne':
        try:
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            z_2d = tsne.fit_transform(z_np)
            axis_labels = ('t-SNE 1', 't-SNE 2')
        except ImportError:
            print("[WARN] sklearn not available for t-SNE, falling back to PCA")
            from sklearn.decomposition import PCA
            proj = PCA(n_components=2)
            z_2d = proj.fit_transform(z_np)
            axis_labels = ('PC1', 'PC2')
    else:
        raise ValueError(f"Unknown projection method: {method}")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=c_np, cmap='viridis',
                          s=5, alpha=0.6)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    cbar_label = 'Sensor Altitude [km]' if color_by == 'altitude' \
        else 'Sample Index'
    fig.colorbar(scatter, ax=ax, label=cbar_label)
    ax.set_title(f'Latent Space ({method.upper()}) — N={len(z_np)}')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved latent space plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 7. Hyperparameter Sweep Visualization (Figures 5 & 6)
# ===================================================================

def plot_beta_sweep(sweep_results: List[Dict],
                     metric_key: str = 'val_total',
                     save_path: Optional[str] = None):
    """
    Plot validation metric as a function of β (Figure 5/6 style).

    Parameters
    ----------
    sweep_results : list of dict
        Output from HyperparameterSweep.run().
    metric_key : str
        Which metric to plot on y-axis.
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    betas = [r['beta'] for r in sweep_results]
    values = [r[metric_key] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(betas, values, 'bo-', markersize=8, linewidth=2)

    # Highlight best
    best_idx = int(np.argmin(values))
    ax.plot(betas[best_idx], values[best_idx], 'r*', markersize=15,
            label=f'Best: β={betas[best_idx]:.0e}')

    ax.set_xlabel('β (KL weight)')
    ax.set_ylabel(metric_key.replace('_', ' ').title())
    ax.set_title(f'{metric_key} vs β')
    ax.set_xscale('symlog', linthresh=1e-5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved beta sweep plot to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# 8. Multi-sample Reconstruction Comparison
# ===================================================================

def plot_reconstruction_gallery(model: MMAE,
                                 dataloader,
                                 device: torch.device,
                                 n_samples: int = 4,
                                 K: int = SEBASS_N_BANDS,
                                 save_path: Optional[str] = None):
    """
    Gallery of TUD reconstructions for multiple samples.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    n_samples : int
        Number of samples to show.
    K : int
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    model.eval()
    wavelengths_um = np.linspace(8.13, 12.48, K)

    # Collect samples
    batch = next(iter(dataloader))
    y_t = batch['y_T'][:n_samples].to(device)
    y_a = batch['y_A'][:n_samples].to(device)

    with torch.no_grad():
        outputs = model(y_t, y_a)
    y_t_hat = outputs['y_t_hat'].cpu()
    y_t = y_t.cpu()

    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 4 * n_samples),
                              squeeze=False)
    fig.suptitle('TUD Reconstruction Gallery', fontsize=14,
                  fontweight='bold')

    col_titles = ['τ(λ)', 'La(λ)', 'Ld(λ)']
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=12)

    for i in range(n_samples):
        tau_gt, la_gt, ld_gt = split_tud(y_t[i], K)
        tau_hat, la_hat, ld_hat = split_tud(y_t_hat[i], K)

        components = [
            (tau_gt, tau_hat, COLORS['tau']),
            (la_gt, la_hat, COLORS['La']),
            (ld_gt, ld_hat, COLORS['Ld']),
        ]

        for j, (gt, pred, color) in enumerate(components):
            axes[i, j].plot(wavelengths_um, gt.numpy(), 'k-',
                            linewidth=1.2, alpha=0.8)
            axes[i, j].plot(wavelengths_um, pred.numpy(), '--',
                            color=color, linewidth=1.2)
            axes[i, j].grid(True, alpha=0.2)
            if j == 0:
                axes[i, j].set_ylabel(f'Sample {i}')
            if i == n_samples - 1:
                axes[i, j].set_xlabel('Wavelength [μm]')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved reconstruction gallery to {save_path}")
    plt.close(fig)
    return fig


# ===================================================================
# Convenience: generate all standard plots
# ===================================================================

def generate_all_plots(model: MMAE,
                        dataloader,
                        device: torch.device,
                        output_dir: str = 'plots',
                        history: Optional[Dict] = None,
                        sweep_results: Optional[List[Dict]] = None):
    """
    Generate all standard visualization plots.

    Parameters
    ----------
    model : MMAE
    dataloader : DataLoader
    device : torch.device
    output_dir : str
    history : dict, optional
        Training history from MMAETrainer.
    sweep_results : list of dict, optional
        Results from HyperparameterSweep.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Generating visualization plots...")

    # 1. Reconstruction gallery
    print("  → Reconstruction gallery...")
    plot_reconstruction_gallery(
        model, dataloader, device, n_samples=4,
        save_path=f'{output_dir}/reconstruction_gallery.png')

    # 2. Single TUD reconstruction
    print("  → Single TUD reconstruction...")
    batch = next(iter(dataloader))
    y_t = batch['y_T'][:1].to(device)
    y_a = batch['y_A'][:1].to(device)
    with torch.no_grad():
        out = model(y_t, y_a)
    plot_tud_reconstruction(
        y_t.cpu(), out['y_t_hat'].cpu(),
        save_path=f'{output_dir}/tud_reconstruction.png')

    # 3. Atmospheric reconstruction
    print("  → Atmospheric reconstruction...")
    plot_atmospheric_reconstruction(
        y_a.cpu(), out['y_a_hat'].cpu(),
        save_path=f'{output_dir}/atm_reconstruction.png')

    # 4. AUC-BT curve
    print("  → AUC-BT curve...")
    plot_auc_bt_curve(
        y_t.cpu(), out['y_t_hat'].cpu(), n_eps_points=50,
        save_path=f'{output_dir}/auc_bt_curve.png')

    # 5. Latent traversal (TUD)
    print("  → Latent traversal (TUD)...")
    z_base = torch.zeros(1, model.latent_dim)
    plot_latent_traversal(
        model, z_base,
        save_path=f'{output_dir}/latent_traversal_tud.png')

    # 6. Latent traversal (atmospheric)
    print("  → Latent traversal (atmospheric)...")
    plot_latent_traversal_atmospheric(
        model, z_base,
        save_path=f'{output_dir}/latent_traversal_atm.png')

    # 7. Latent space projection
    print("  → Latent space PCA projection...")
    plot_latent_space(
        model, dataloader, device, method='pca',
        save_path=f'{output_dir}/latent_space_pca.png')

    # 8. Training history
    if history is not None:
        print("  → Training history...")
        plot_training_history(
            history, save_path=f'{output_dir}/training_history.png')

    # 9. Beta sweep
    if sweep_results is not None:
        print("  → Beta sweep...")
        plot_beta_sweep(
            sweep_results, save_path=f'{output_dir}/beta_sweep.png')

    print(f"All plots saved to {output_dir}/")


# ===================================================================
# Tests
# ===================================================================

def _test_visualizations():
    """Smoke tests for all visualization functions."""
    from data.dataset import MMAEDataset
    from torch.utils.data import DataLoader

    print("[TEST] Testing visualization functions...")
    torch.manual_seed(42)
    np.random.seed(42)

    K = 92
    p = 40
    N = 32

    model = MMAE(tud_dim=3*K, atm_dim=3*p, latent_dim=6)

    ds = MMAEDataset(
        np.random.randn(N, 3*K).astype(np.float32),
        np.random.randn(N, 3*p).astype(np.float32),
        np.random.rand(N).astype(np.float32))
    dl = DataLoader(ds, batch_size=16)

    device = torch.device('cpu')
    batch = next(iter(dl))
    y_t = batch['y_T'].to(device)
    y_a = batch['y_A'].to(device)

    with torch.no_grad():
        out = model(y_t, y_a)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test each plot function
        fig1 = plot_tud_reconstruction(
            y_t, out['y_t_hat'],
            save_path=f'{tmpdir}/tud.png')
        print("  plot_tud_reconstruction ✓")

        fig2 = plot_atmospheric_reconstruction(
            y_a, out['y_a_hat'],
            save_path=f'{tmpdir}/atm.png')
        print("  plot_atmospheric_reconstruction ✓")

        fig3 = plot_auc_bt_curve(
            y_t, out['y_t_hat'], n_eps_points=10,
            save_path=f'{tmpdir}/auc.png')
        print("  plot_auc_bt_curve ✓")

        z_base = torch.zeros(1, 6)
        fig4 = plot_latent_traversal(
            model, z_base, n_steps=5,
            save_path=f'{tmpdir}/trav.png')
        print("  plot_latent_traversal ✓")

        fig5 = plot_latent_traversal_atmospheric(
            model, z_base, n_steps=5,
            save_path=f'{tmpdir}/trav_atm.png')
        print("  plot_latent_traversal_atmospheric ✓")

        dummy_history = {
            'train_total': [1.0, 0.8, 0.6],
            'val_total': [1.1, 0.9, 0.7],
            'train_L_T': [0.5, 0.4, 0.3],
            'val_L_T': [0.6, 0.5, 0.35],
            'train_L_A': [0.3, 0.25, 0.2],
            'val_L_A': [0.35, 0.3, 0.25],
            'train_L_KL': [5.0, 3.0, 2.0],
            'val_L_KL': [5.5, 3.5, 2.5],
        }
        fig6 = plot_training_history(
            dummy_history, save_path=f'{tmpdir}/history.png')
        print("  plot_training_history ✓")

        fig7 = plot_latent_space(
            model, dl, device, method='pca',
            save_path=f'{tmpdir}/latent.png')
        print("  plot_latent_space ✓")

        dummy_sweep = [
            {'beta': 0.0, 'val_total': 1.0},
            {'beta': 0.01, 'val_total': 0.5},
            {'beta': 0.1, 'val_total': 0.8},
        ]
        fig8 = plot_beta_sweep(
            dummy_sweep, save_path=f'{tmpdir}/sweep.png')
        print("  plot_beta_sweep ✓")

        fig9 = plot_reconstruction_gallery(
            model, dl, device, n_samples=2,
            save_path=f'{tmpdir}/gallery.png')
        print("  plot_reconstruction_gallery ✓")

        # Check files exist
        import os
        files = os.listdir(tmpdir)
        assert len(files) >= 9, f"Expected >=9 plot files, got {len(files)}"
        print(f"  Generated {len(files)} plot files ✓")

    print("[TEST] All visualization tests PASSED")


if __name__ == "__main__":
    _test_visualizations()