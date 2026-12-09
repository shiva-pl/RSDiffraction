"""FFT-based direct integration of the Rayleigh-Sommerfeld (RS-I) diffraction
integral, after F. Shen and A. Wang, Appl. Opt. 45, 1102-1110 (2006).

    U(x, y, z) = z/(2 pi) * integral U0(xi, eta) exp(ikr)/r^2 (1/r - ik) dxi deta,
    r = sqrt((x-xi)^2 + (y-eta)^2 + z^2)

The sum over source samples is a linear convolution of U0 with the sampled
kernel H, evaluated on the same grid as U0 (shifted to the plane z).

Faster than the textbook (2N-1) x (2N-1) complex-FFT version because:

1. H depends only on |x - xi| and |y - eta|, so it is even in both axes. With
   an even kernel a circular convolution of length M = 2(N-1) is already exact:
   the one sample that wraps round, offset -(N-1), has the same value as offset
   +(N-1). For the usual N = 2^p + 1 this makes M a power of two instead of
   2N-1 = 2^(p+1) + 1 (e.g. 8193 = 3 * 2731, a terrible FFT length).
   For any other N the quadrant is enlarged to the next even "fast" length.
2. Only the quadrant x, y >= 0 of H is computed, and its spectrum is a 2-D
   DCT-I of that quadrant (the DFT of an even sequence), with no complex FFT
   of the full kernel. That means 4x fewer kernel evaluations and a cheaper
   transform.
3. A real U0 uses rfft. The forward transform skips the zero-padding rows,
   and the inverse only produces the rows and columns that are kept.
4. FFTs run multithreaded (scipy.fft workers). The element-wise stages
   (kernel, spectral product, |.|^2) run in a fused AVX-512/OpenMP C++
   extension when it is built, otherwise in NumPy.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import fft as sfft

try:  # optional compiled kernels
    from . import _rskernels as _ck
except ImportError:  # pragma: no cover - depends on build
    _ck = None

__all__ = ["rs_propagate", "rs_kernel_quadrant", "simpson_weights", "has_cpp_backend",
           "padded_length"]


def has_cpp_backend() -> bool:
    return _ck is not None


def _threads(workers):
    if workers is None or workers == -1:
        return os.cpu_count() or 1
    if workers < 0:
        return max(1, (os.cpu_count() or 1) + 1 + workers)
    return int(workers)


def padded_length(n: int) -> int:
    """FFT length used for n samples: smallest even fast length >= 2(n-1)."""
    m = sfft.next_fast_len(max(2 * (n - 1), 2), real=True)
    while m % 2:
        m = sfft.next_fast_len(m + 1, real=True)
    return m


def simpson_weights(n: int) -> np.ndarray:
    """1-D composite Simpson weights [1,4,2,4,...,2,4,1]/3 (n must be odd)."""
    if n < 3 or n % 2 == 0:
        raise ValueError("Simpson's rule needs an odd number of samples >= 3")
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / 3.0


def rs_kernel_quadrant(ny, nx, dx, dy, z, k, scale=1.0, *, dtype=np.complex128,
                       backend="auto", workers=-1):
    """h[i, j] = scale * exp(ikr)/r^2 * (1/r - ik), r = sqrt((j dx)^2 + (i dy)^2 + z^2)."""
    dtype = np.dtype(dtype)
    if _use_cpp(backend):
        f = _ck.kernel_quadrant_f64 if dtype == np.complex128 else _ck.kernel_quadrant_f32
        return f(ny, nx, dx, dy, z, k, scale, _threads(workers))
    x2 = (np.arange(nx) * dx) ** 2
    yz2 = (np.arange(ny) * dy) ** 2 + z * z
    r2 = yz2[:, None] + x2[None, :]
    r = np.sqrt(r2)
    h = np.exp(1j * k * r)
    h *= (1.0 / r - 1j * k) * (scale / r2)
    return h.astype(dtype, copy=False)


def _use_cpp(backend):
    if backend == "auto":
        return _ck is not None
    if backend == "cpp":
        if _ck is None:
            raise RuntimeError("C++ backend requested but rsdiffraction._rskernels is not built")
        return True
    if backend == "numpy":
        return False
    raise ValueError(f"unknown backend {backend!r}")


def rs_propagate(U0, dx, z, wavelength, dy=None, *, output="intensity", quadrature="rect",
                 precision="double", workers=-1, backend="auto"):
    """Propagate a sampled field U0 over a distance z with the RS-I integral.

    Parameters
    ----------
    U0 : (Ny, Nx) array, real or complex
        Field in the source plane, sampled at x_j = x0 + j*dx, y_i = y0 + i*dy.
    dx, dy : float
        Sample spacing (dy defaults to dx).
    z : float
        Propagation distance (> 0), same unit as dx and wavelength.
    wavelength : float
    output : {"intensity", "field"}
        |U|^2 (as in the original script) or the complex field U.
    quadrature : {"rect", "simpson"}
        "rect" weights every sample by dx*dy (as in the original script).
        "simpson" uses the 2-D Simpson weights of Shen & Wang (odd Nx, Ny).
    precision : {"double", "single"}
        "single" runs the FFTs in complex64 (about 2x faster, relative error
        ~1e-6 of the peak). The kernel is always evaluated in double.
    workers : int
        Threads for the FFTs and the C++ kernels (-1 = all cores).
    backend : {"auto", "cpp", "numpy"}
        Element-wise stages in the C++ extension or in NumPy.

    Returns
    -------
    (Ny, Nx) array on the observation grid (x_j, y_i, z), i.e. the source
    grid shifted to the plane z.
    """
    if output not in ("intensity", "field"):
        raise ValueError("output must be 'intensity' or 'field'")
    if precision not in ("double", "single"):
        raise ValueError("precision must be 'double' or 'single'")
    U0 = np.asarray(U0)
    if U0.ndim != 2 or min(U0.shape) < 2:
        raise ValueError("U0 must be a 2-D array with at least 2 samples per axis")
    dy = dx if dy is None else dy
    cpp = _use_cpp(backend)
    nt = _threads(workers)
    w = nt
    rdt, cdt = (np.float64, np.complex128) if precision == "double" else (np.float32, np.complex64)

    Ny, Nx = U0.shape
    My, Mx = padded_length(Ny), padded_length(Nx)
    Qy, Qx = My // 2 + 1, Mx // 2 + 1
    k = 2.0 * np.pi / wavelength

    if quadrature == "simpson":
        U0 = U0 * (simpson_weights(Ny)[:, None] * simpson_weights(Nx)[None, :])
    elif quadrature != "rect":
        raise ValueError("quadrature must be 'rect' or 'simpson'")

    # Kernel spectrum: DCT-I of the quadrant = DFT of its even extension (period My, Mx).
    # z/(2 pi) dx dy is folded into the kernel.
    h = rs_kernel_quadrant(Qy, Qx, dx, dy, z, k, z / (2.0 * np.pi) * dx * dy,
                           dtype=cdt, backend=backend, workers=nt)
    Hh = sfft.dctn(h, type=1, workers=w, overwrite_x=True)
    del h

    if not np.iscomplexobj(U0):
        # conv(U0, h) = conv(U0, Re h) + i conv(U0, Im h); each part is a real
        # convolution with a real even kernel -> rfft / irfft.
        S = sfft.rfft(U0.astype(rdt, copy=False), n=Mx, axis=1, workers=w)
        S = sfft.fft(S, n=My, axis=0, workers=w, overwrite_x=True)
        if cpp:
            S = np.ascontiguousarray(S)
            B = _ck.split_multiply(S, np.ascontiguousarray(Hh, dtype=cdt), nt)
        else:
            rows = np.minimum(np.arange(My), My - np.arange(My))
            B = S * Hh.imag[rows]
            S *= Hh.real[rows]
        del Hh
        a = sfft.irfft(sfft.ifft(S, axis=0, workers=w, overwrite_x=True)[:Ny], n=Mx, axis=1,
                       workers=w)
        del S
        b = sfft.irfft(sfft.ifft(B, axis=0, workers=w, overwrite_x=True)[:Ny], n=Mx, axis=1,
                       workers=w)
        del B
        if cpp:
            return _ck.combine(np.ascontiguousarray(a), np.ascontiguousarray(b), Nx,
                               output == "field", nt)
        a, b = a[:, :Nx], b[:, :Nx]
        if output == "field":
            out = np.empty((Ny, Nx), dtype=cdt)
            out.real, out.imag = a, b
            return out
        return a * a + b * b

    # Complex input field: full complex FFTs, kernel spectrum folded in both axes.
    S = sfft.fft(U0.astype(cdt, copy=False), n=Mx, axis=1, workers=w)
    S = sfft.fft(S, n=My, axis=0, workers=w, overwrite_x=True)
    if cpp:
        S = np.ascontiguousarray(S)
        _ck.full_multiply(S, np.ascontiguousarray(Hh, dtype=cdt), nt)
    else:
        rows = np.minimum(np.arange(My), My - np.arange(My))
        cols = np.minimum(np.arange(Mx), Mx - np.arange(Mx))
        for i0 in range(0, My, 512):  # blockwise to bound memory
            S[i0:i0 + 512] *= Hh[rows[i0:i0 + 512]][:, cols]
    del Hh
    U = sfft.ifft(sfft.ifft(S, axis=0, workers=w, overwrite_x=True)[:Ny], axis=1, workers=w)
    del S
    U = U[:, :Nx]
    if output == "field":
        return np.ascontiguousarray(U)
    return U.real * U.real + U.imag * U.imag
