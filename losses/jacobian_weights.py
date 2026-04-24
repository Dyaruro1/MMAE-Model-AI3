"""
Jacobian-based weights for the atmospheric state loss L_A.

The weight for each atmospheric state element reflects how much the
at-sensor radiance changes when that element is perturbed by 1%.  When
MODTRAN is not available we use a physics-informed heuristic:

  - Temperature (T):  largest sensitivity near the surface (high pressure).
  - Water vapor (H2O): largest sensitivity near the surface.
  - Ozone (O3):       largest sensitivity in the stratosphere (low pressure).

References
----------
Westing et al. (2021), Section III-B, Equation (8), Figure 3.
"""

import torch
import numpy as np
from typing import Optional


def pressure_levels(n_levels: int = 40) -> np.ndarray:
    """
    Generate approximate pressure levels from 1013 hPa (surface) to
    ~0.5 hPa (upper stratosphere), logarithmically spaced.

    Parameters
    ----------
    n_levels : int
        Number of pressure levels.

    Returns
    -------
    pressures : np.ndarray, shape (n_levels,)
        Pressure in hPa, descending from surface to TOA.
    """
    return np.logspace(np.log10(1013.0), np.log10(0.5), n_levels)


def compute_jacobian_weights_heuristic(
        n_levels: int = 40,
        device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Compute physics-informed placeholder weights for L_A.

    For Temperature and H2O the sensitivity peaks at the surface
    (high pressure), so the weight profile is proportional to
    log(pressure) normalized to [0, 1].

    For O3 the sensitivity peaks in the stratosphere (~20-30 km,
    pressure 50-10 hPa), modeled as a Gaussian in log-pressure space.

    The three weight vectors are concatenated: w = [w_T, w_H2O, w_O3].

    Parameters
    ----------
    n_levels : int
        Number of pressure levels per variable.
    device : torch.device, optional
        Target device.

    Returns
    -------
    weights : torch.Tensor, shape (3 * n_levels,)
        Normalized weights in [0, 1].
    """
    p = pressure_levels(n_levels)  # descending: surface → TOA
    log_p = np.log10(p)

    # --- Temperature weight: surface-dominated ---
    # Higher pressure → more weight
    w_T = (log_p - log_p.min()) / (log_p.max() - log_p.min())

    # --- H2O weight: surface-dominated ---
    w_H2O = (log_p - log_p.min()) / (log_p.max() - log_p.min())
    # Sharper falloff than temperature
    w_H2O = w_H2O ** 1.5

    # --- O3 weight: stratosphere-dominated (~20-50 hPa) ---
    # Gaussian centered at log10(30 hPa) ≈ 1.48 with σ ≈ 0.5
    center = np.log10(30.0)
    sigma  = 0.5
    w_O3 = np.exp(-0.5 * ((log_p - center) / sigma) ** 2)
    w_O3 = w_O3 / w_O3.max()  # normalize to [0, 1]

    # Normalize each to [0, 1]
    def _norm01(w):
        wmin, wmax = w.min(), w.max()
        if wmax - wmin < 1e-12:
            return np.ones_like(w)
        return (w - wmin) / (wmax - wmin)

    w_T   = _norm01(w_T)
    w_H2O = _norm01(w_H2O)
    w_O3  = _norm01(w_O3)

    w = np.concatenate([w_T, w_H2O, w_O3]).astype(np.float32)
    return torch.tensor(w, dtype=torch.float32, device=device)


def compute_jacobian_weights_numerical(
        forward_model_fn,
        y_A_mean: torch.Tensor,
        wavelengths: torch.Tensor,
        n_levels: int = 40,
        perturbation_frac: float = 0.01) -> torch.Tensor:
    """
    Compute Jacobian-based weights numerically using a forward model.

    For each measurement variable M ∈ {T, H2O, O3} and each pressure
    level p, perturb M(p) by 1% of its mean, compute ΔL(λ) via the
    forward model, and set:

        w^M_p = (1/K) Σ_i |∂L(λ_i) / ∂M(p)|

    Then normalize each w^M to [0, 1].

    Parameters
    ----------
    forward_model_fn : callable
        Function f(y_A) → y_T that maps an atmospheric state vector
        (3*n_levels,) to a TUD vector (3K,).
    y_A_mean : torch.Tensor, shape (3 * n_levels,)
        Mean atmospheric state vector from training set.
    wavelengths : torch.Tensor, shape (K,)
        Band-center wavelengths.
    n_levels : int
        Number of pressure levels per variable.
    perturbation_frac : float
        Fractional perturbation (default 1%).

    Returns
    -------
    weights : torch.Tensor, shape (3 * n_levels,)
        Normalized Jacobian-based weights.
    """
    K = wavelengths.shape[0]
    dim_A = 3 * n_levels

    # Baseline forward model
    with torch.no_grad():
        y_T_base = forward_model_fn(y_A_mean)  # (3K,)
        # We only care about the at-sensor radiance sensitivity,
        # so extract tau, La, Ld and compute L at eps=0.5
        from losses.radiative_transfer import split_tud, at_sensor_radiance
        tau0, la0, ld0 = split_tud(y_T_base, K)
        L_base = at_sensor_radiance(tau0, la0, ld0, 0.5, wavelengths)

    weights = torch.zeros(dim_A, dtype=torch.float32)

    for i in range(dim_A):
        y_A_pert = y_A_mean.clone()
        delta = perturbation_frac * torch.abs(y_A_mean[i])
        if delta < 1e-12:
            delta = torch.tensor(1e-6)
        y_A_pert[i] += delta

        with torch.no_grad():
            y_T_pert = forward_model_fn(y_A_pert)
            tau_p, la_p, ld_p = split_tud(y_T_pert, K)
            L_pert = at_sensor_radiance(tau_p, la_p, ld_p, 0.5, wavelengths)

        dL = (L_pert - L_base) / delta
        weights[i] = dL.abs().mean()

    # Normalize each variable block to [0, 1]
    for block in range(3):
        sl = slice(block * n_levels, (block + 1) * n_levels)
        w_block = weights[sl]
        wmin, wmax = w_block.min(), w_block.max()
        if wmax - wmin > 1e-12:
            weights[sl] = (w_block - wmin) / (wmax - wmin)
        else:
            weights[sl] = 1.0

    return weights


# ===================================================================
# Tests
# ===================================================================

def _test_heuristic_weights():
    w = compute_jacobian_weights_heuristic(40)
    assert w.shape == (120,), f"Expected (120,), got {w.shape}"
    assert w.min() >= 0.0 and w.max() <= 1.0 + 1e-6
    # Temperature weights: first element (surface) should have highest weight
    w_T = w[:40]
    assert w_T[0] >= w_T[-1], "Surface T weight should ≥ TOA T weight"
    # O3 weights: peak should be in the middle (stratosphere)
    w_O3 = w[80:120]
    peak_idx = torch.argmax(w_O3).item()
    assert 5 < peak_idx < 35, f"O3 peak at index {peak_idx}, expected mid-range"
    print(f"[TEST] Heuristic weights shape={w.shape}, "
          f"T surface={w_T[0]:.3f}, O3 peak idx={peak_idx}")
    print("[TEST] jacobian_weights heuristic PASSED")


if __name__ == "__main__":
    _test_heuristic_weights()
    print("\nAll Jacobian weight tests passed ✓")