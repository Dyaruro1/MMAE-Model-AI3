"""
Altitude-specific visualization for the MMAE.

Implements per-altitude AUC-BT plot, which is a key result
in the paper showing how performance varies with sensor height.

References
----------
Westing et al. (2021), Figures 8-9.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, Optional, List
from pathlib import Path


def plot_auc_bt_vs_altitude(per_altitude_results: Dict[str, List],
                              save_path: Optional[str] = None):
    """
    Plot AUC-BT as a function of sensor altitude.

    Parameters
    ----------
    per_altitude_results : dict
        Output from per_altitude_evaluation() with keys
        'altitudes', 'auc_bt_mean', 'auc_bt_std'.
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    alts = np.array(per_altitude_results['altitudes'])
    means = np.array(per_altitude_results['auc_bt_mean'])
    stds = np.array(per_altitude_results['auc_bt_std'])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(alts, means, yerr=stds, fmt='o-', color='#1f77b4',
                capsize=4, markersize=6, linewidth=1.5,
                label='AUC-BT mean ± std')
    ax.fill_between(alts, means - stds, means + stds,
                     alpha=0.15, color='#1f77b4')
    ax.set_xlabel('Sensor Altitude [km]')
    ax.set_ylabel('AUC-BT [K]')
    ax.set_title('AUC-BT vs Sensor Altitude')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(alts.min() - 0.1, alts.max() + 0.1)
    ax.set_ylim(bottom=0)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved altitude plot to {save_path}")
    plt.close(fig)
    return fig


def plot_sweep_heatmap(sweep_results: List[Dict],
                        x_key: str = 'beta',
                        y_key: str = 'gamma',
                        value_key: str = 'val_total',
                        save_path: Optional[str] = None):
    """
    2D heatmap of sweep results (useful when sweeping two params).

    Parameters
    ----------
    sweep_results : list of dict
    x_key, y_key : str
        Hyperparameter keys for axes.
    value_key : str
        Metric to show as color.
    save_path : str, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    x_vals = sorted(set(r[x_key] for r in sweep_results))
    y_vals = sorted(set(r[y_key] for r in sweep_results))

    if len(x_vals) < 2 or len(y_vals) < 2:
        print("[WARN] Need at least 2 values per axis for heatmap")
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, 'Insufficient data for heatmap',
                ha='center', va='center')
        if save_path:
            plt.savefig(save_path)
        plt.close(fig)
        return fig

    grid = np.full((len(y_vals), len(x_vals)), np.nan)
    for r in sweep_results:
        xi = x_vals.index(r[x_key])
        yi = y_vals.index(r[y_key])
        grid[yi, xi] = r[value_key]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect='auto', cmap='viridis_r',
                    origin='lower')

    ax.set_xticks(range(len(x_vals)))
    ax.set_xticklabels([f'{v:.0e}' for v in x_vals])
    ax.set_yticks(range(len(y_vals)))
    ax.set_yticklabels([f'{v}' for v in y_vals])
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f'{value_key} Heatmap')

    fig.colorbar(im, ax=ax, label=value_key)

    # Mark best
    best_idx = np.unravel_index(np.nanargmin(grid), grid.shape)
    ax.plot(best_idx[1], best_idx[0], 'r*', markersize=20)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig