"""Faithful, plot-free copy of the original RS_Diffraction_FFT.py algorithm.

Kept as the ground truth for accuracy tests and as the speed baseline.
"""
import numpy as np
from scipy.fft import fft2, ifft2


def rs_reference(U0, xN, z, wav):
    """Original implementation: (2N-1)^2 complex FFTs, full complex kernel."""
    N = U0.shape[0]
    k = 2 * np.pi / wav
    dxN = xN[1] - xN[0]
    fx = np.flipud(xN)

    U = np.zeros((2 * N - 1, 2 * N - 1))
    U[0:N, 0:N] = U0

    Xj = np.r_[xN[0] - fx[0:-1], xN - xN[0]]
    XXj, YYj = np.meshgrid(Xj, Xj)
    r2 = XXj**2 + YYj**2 + z**2
    r = np.sqrt(r2)
    H = np.exp(1j * k * r) / r2 * (1 / r - 1j * k)

    Pi = (z / (2 * np.pi))**2 * abs(ifft2(fft2(U) * fft2(H)))**2
    return Pi[Pi.shape[0] // 2:, Pi.shape[1] // 2:] * dxN**4


if __name__ == "__main__":
    import sys, time
    npx = int(sys.argv[1]) if len(sys.argv) > 1 else 1025
    ra, wav, q, z = 5e-3, 0.5e-3, 8, 5e-3
    xN = np.linspace(-q * ra, q * ra, 2 * (2 * npx - 1) - 1)
    xx, yy = np.meshgrid(xN, xN)
    U0 = (np.hypot(xx, yy) <= ra).astype(float)
    del xx, yy
    t = time.perf_counter()
    P = rs_reference(U0, xN, z, wav)
    print(f"npx={npx} N={U0.shape[0]} time={time.perf_counter()-t:.2f}s")
    np.save(sys.argv[2] if len(sys.argv) > 2 else f"/tmp/claude-0/s/137005550334/scratchpad/ref_{npx}.npy", P)
