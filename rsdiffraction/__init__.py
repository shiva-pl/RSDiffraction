"""Fast FFT-based Rayleigh-Sommerfeld diffraction (Shen & Wang 2006)."""
from .core import (has_cpp_backend, padded_length, rs_kernel_quadrant, rs_propagate,
                   simpson_weights)

__all__ = ["rs_propagate", "rs_kernel_quadrant", "simpson_weights", "has_cpp_backend",
           "padded_length"]
