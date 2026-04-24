# MMAE — Multimodal Autoencoder for LWIR Atmospheric Compensation

Implementation of the Multimodal Autoencoder (MMAE) from:

> Westing et al., "Multimodal Representation Learning and Set Attention
> for LWIR In-Scene Atmospheric Compensation," IEEE Journal of Selected
> Topics in Applied Earth Observations and Remote Sensing, vol. 14,
> pp. 127-140, 2021.
> DOI: https://doi.org/10.1109/JSTARS.2020.3034421

## Overview

The MMAE jointly encodes two modalities of atmospheric data into a
shared low-dimensional latent space:

- **Modality 1 — TUD vector (y_T):** Concatenation of atmospheric
  transmittance τ(λ), upwelling radiance La(λ), and downwelling
  radiance Ld(λ) across 92 SEBASS spectral bands (8.13–12.48 μm).
  Dimension: 3 × 92 = 276.

- **Modality 2 — Atmospheric state (y_A):** Concatenation of
  temperature T(p), water vapor H₂O(p), and ozone O₃(p) profiles
  across 40 pressure levels. Dimension: 3 × 40 = 120.

The model learns a 6-dimensional Gaussian latent space via the
reparameterization trick (VAE-style), enabling:

1. **Reconstruction** of both modalities from the latent code
2. **Generation** of new physically plausible atmospheric states
3. **Cross-modal inference** — the trained decoder maps latent codes
   to both TUD and atmospheric state simultaneously

## Architecture
