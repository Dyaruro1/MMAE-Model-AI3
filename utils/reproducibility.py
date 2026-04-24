"""
Reproducibility and environment logging utilities.

Logs all relevant information for experiment reproducibility:
  - Random seeds
  - Package versions
  - Hardware info
  - Git commit hash (if available)
  - Full configuration
"""

import torch
import numpy as np
import sys
import os
import json
import platform
from datetime import datetime
from typing import Dict, Optional


def get_environment_info() -> Dict:
    """
    Collect environment information for reproducibility logging.

    Returns
    -------
    info : dict
        System, package, and hardware information.
    """
    info = {
        'timestamp': datetime.now().isoformat(),
        'python_version': sys.version,
        'platform': platform.platform(),
        'pytorch_version': torch.__version__,
        'numpy_version': np.__version__,
        'cuda_available': torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        info['cuda_version'] = torch.version.cuda
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_count'] = torch.cuda.device_count()
        info['gpu_memory_gb'] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 2)

    try:
        import sklearn
        info['sklearn_version'] = sklearn.__version__
    except ImportError:
        info['sklearn_version'] = 'not installed'

    try:
        import matplotlib
        info['matplotlib_version'] = matplotlib.__version__
    except ImportError:
        info['matplotlib_version'] = 'not installed'

    # Git hash
    try:
        import subprocess
        git_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL).decode('utf-8').strip()
        info['git_hash'] = git_hash
    except (subprocess.CalledProcessError, FileNotFoundError):
        info['git_hash'] = 'unknown'

    return info


def log_experiment(config: Dict,
                    output_dir: str,
                    extra_info: Optional[Dict] = None):
    """
    Save complete experiment configuration and environment info.

    Parameters
    ----------
    config : dict
        Experiment configuration.
    output_dir : str
        Directory to save the log.
    extra_info : dict, optional
        Additional information to log.
    """
    os.makedirs(output_dir, exist_ok=True)

    log = {
        'environment': get_environment_info(),
        'config': config,
    }
    if extra_info:
        log['extra'] = extra_info

    path = os.path.join(output_dir, 'experiment_log.json')
    with open(path, 'w') as f:
        json.dump(log, f, indent=2, default=str)

    print(f"Experiment log saved to {path}")
    return log


def set_all_seeds(seed: int):
    """
    Set all random seeds for full reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic behavior (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # For PyTorch >= 1.8
    if hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(True)
        except RuntimeError:
            # Some operations don't have deterministic implementations
            pass

    os.environ['PYTHONHASHSEED'] = str(seed)


# ===================================================================
# Tests
# ===================================================================

def _test_reproducibility():
    info = get_environment_info()
    print("[TEST] Environment info:")
    for k, v in info.items():
        print(f"  {k}: {v}")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        log = log_experiment({'test': True}, tmpdir)
        assert os.path.exists(os.path.join(tmpdir, 'experiment_log.json'))

    # Test seed reproducibility
    set_all_seeds(42)
    a = torch.randn(10)
    set_all_seeds(42)
    b = torch.randn(10)
    assert torch.equal(a, b), "Seeds don't produce identical results!"
    print("[TEST] Seed reproducibility verified ✓")

    print("[TEST] Reproducibility utilities PASSED")


if __name__ == "__main__":
    _test_reproducibility()