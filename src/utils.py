"""
utils.py
--------
Utility functions shared across the project.
- Reproducibility: fixing random seeds across Python, NumPy, and PyTorch
- Device detection: auto-select GPU (CUDA) or CPU
- Directory helpers
- Logging setup
"""

import os
import random
import logging
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for reproducibility.

    Without this, two runs with identical code and data produce
    different results because weight initialisation and data
    shuffling both use random numbers.

    Args:
        seed: Integer seed value (42 is conventional).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes CUDA ops deterministic (slight performance cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """
    Auto-detect the best available compute device.

    Priority: CUDA GPU > Apple MPS (M1/M2) > CPU

    Returns:
        torch.device instance.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS (Metal Performance Shaders)")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU detected — training will be slower)")
    return device


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure and return a logger."""
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        level=getattr(logging, log_level.upper(), logging.INFO),
    )
    return logging.getLogger(__name__)


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist. Returns the path."""
    os.makedirs(path, exist_ok=True)
    return path


def count_parameters(model: torch.nn.Module) -> int:
    """Count the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_time(seconds: float) -> str:
    """Format elapsed seconds as mm:ss string."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"
