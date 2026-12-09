import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))

import rsdiffraction as rd  # noqa: E402
from rs_reference import rs_reference  # noqa: E402

BACKENDS = ["numpy"] + (["cpp"] if rd.has_cpp_backend() else [])
WAV, Z = 0.5e-3, 5e-3


def brute_force(U0, dx, dy, z, wav, weights=None):
    """Direct O(N^4) evaluation of the discretised RS-I sum on the same grid."""
    k = 2 * np.pi / wav
    Ny, Nx = U0.shape
    W = np.ones_like(U0, dtype=float) if weights is None else weights
    ys, xs = np.arange(Ny) * dy, np.arange(Nx) * dx
    out = np.zeros((Ny, Nx), complex)
    for i in range(Ny):
        for j in range(Nx):
            r2 = (xs[j] - xs[None, :]) ** 2 + (ys[i] - ys[:, None]) ** 2 + z * z
            r = np.sqrt(r2)
            H = np.exp(1j * k * r) / r2 * (1 / r - 1j * k)
            out[i, j] = np.sum(W * U0 * H)
    return out * z / (2 * np.pi) * dx * dy


def circ(N, half_width, radius):
    x = np.linspace(-half_width, half_width, N)
    xx, yy = np.meshgrid(x, x)
    return (np.hypot(xx, yy) <= radius).astype(float), x[1] - x[0]


def relerr(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("N", [129, 257, 150, 301])  # 2^p+1, even, non-power-of-two
def test_matches_original_algorithm(backend, N):
    U0, dx = circ(N, 8 * 5e-3 * 257 / 1025, 5e-3 / 4)
    xN = np.linspace(-1, 1, N) * (dx * (N - 1) / 2)
    ref = rs_reference(U0, xN, Z, WAV)
    P = rd.rs_propagate(U0, dx, Z, WAV, backend=backend)
    assert relerr(P, ref) < 1e-10


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cplx", [False, True])
def test_brute_force_rectangular(backend, cplx):
    rng = np.random.default_rng(1)
    U0 = rng.standard_normal((13, 21))
    if cplx:
        U0 = U0 + 1j * rng.standard_normal(U0.shape)
    dx, dy = 2e-4, 3e-4
    ref = brute_force(U0, dx, dy, Z, WAV)
    F = rd.rs_propagate(U0, dx, Z, WAV, dy=dy, output="field", backend=backend)
    assert relerr(F, ref) < 1e-12
    P = rd.rs_propagate(U0, dx, Z, WAV, dy=dy, backend=backend)
    assert relerr(P, np.abs(ref) ** 2) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
def test_simpson(backend):
    rng = np.random.default_rng(2)
    U0 = rng.standard_normal((15, 11))
    W = rd.simpson_weights(15)[:, None] * rd.simpson_weights(11)[None, :]
    ref = brute_force(U0, 1e-4, 1e-4, Z, WAV, W)
    F = rd.rs_propagate(U0, 1e-4, Z, WAV, output="field", quadrature="simpson", backend=backend)
    assert relerr(F, ref) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cplx", [False, True])
def test_single_precision(backend, cplx):
    U0, dx = circ(257, 0.01, 2e-3)
    if cplx:
        U0 = U0 * np.exp(1j * np.linspace(0, 3, 257))[None, :]
    P64 = rd.rs_propagate(U0, dx, Z, WAV, backend=backend)
    P32 = rd.rs_propagate(U0, dx, Z, WAV, precision="single", backend=backend)
    assert P32.dtype == np.float32
    assert relerr(P32, P64) < 1e-5


@pytest.mark.skipif(not rd.has_cpp_backend(), reason="C++ extension not built")
@pytest.mark.parametrize("prec", ["double", "single"])
@pytest.mark.parametrize("output", ["intensity", "field"])
@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("shape", [(37, 37), (40, 23), (2, 3)])
def test_cpp_equals_numpy(prec, output, cplx, shape):
    rng = np.random.default_rng(3)
    U0 = rng.standard_normal(shape)
    if cplx:
        U0 = U0 + 1j * rng.standard_normal(shape)
    a = rd.rs_propagate(U0, 1e-4, Z, WAV, output=output, precision=prec, backend="cpp")
    b = rd.rs_propagate(U0, 1e-4, Z, WAV, output=output, precision=prec, backend="numpy")
    assert a.dtype == b.dtype and a.shape == b.shape == shape
    assert relerr(a, b) < (1e-12 if prec == "double" else 1e-5)


@pytest.mark.skipif(not rd.has_cpp_backend(), reason="C++ extension not built")
def test_avx512_matches_scalar_path():
    from rsdiffraction import _rskernels as ck
    if not ck.avx512_supported():
        pytest.skip("no AVX-512 on this CPU")
    args = (61, 67, 1.1e-5, 0.9e-5, 3e-3, 2 * np.pi / 0.5e-6, 0.3)  # visible light: k*r ~ 4e4
    rng = np.random.default_rng(4)
    S = rng.standard_normal((32, 9)) + 1j * rng.standard_normal((32, 9))
    H = rng.standard_normal((17, 9)) + 1j * rng.standard_normal((17, 9))
    a = rng.standard_normal((5, 19))
    b = rng.standard_normal((5, 19))
    x = np.concatenate([np.linspace(-20, 20, 4001), np.linspace(0, 1e8, 4001)])
    res = {}
    try:
        for on in (True, False):
            ck.set_use_avx512(on)
            S1 = S.copy()
            B1 = ck.split_multiply(S1, H)
            res[on] = (ck.kernel_quadrant_f64(*args), S1, B1, ck.combine(a, b, 17),
                       ck.combine(a, b, 17, True), ck.sincos(x))
    finally:
        ck.set_use_avx512(True)
    for u, v in zip(res[True][:5], res[False][:5]):
        assert relerr(u, v) < 1e-14
    assert np.abs(res[True][5][0] - np.sin(x)).max() < 5e-16
    assert np.abs(res[True][5][1] - np.cos(x)).max() < 5e-16
