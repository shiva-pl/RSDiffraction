# RSDiffraction

Fast FFT-based direct integration of the Rayleigh-Sommerfeld (RS-I) diffraction
integral, after F. Shen and A. Wang, *Appl. Opt.* **45**, 1102 (2006). Element-wise
stages run in an optional C++/pybind11 extension with AVX-512 and OpenMP.

```python
import numpy as np
from rsdiffraction import rs_propagate

xN = np.linspace(-0.04, 0.04, 4097)
U0 = (np.hypot(xN[None, :], xN[:, None]) <= 5e-3).astype(float)
P = rs_propagate(U0, xN[1] - xN[0], z=5e-3, wavelength=0.5e-3)   # |U|^2 at z
U = rs_propagate(U0, xN[1] - xN[0], 5e-3, 0.5e-3, output="field")  # complex U
```

See `examples/circular_aperture.py` (the original script on the new API).

## Performance

Grid of the original script (4097 x 4097 samples, z = 5 mm, λ = 0.5 mm), on a
4-core Xeon (AVX-512) with `python benchmarks/benchmark.py`:

| version                         | time    | speed-up | max rel. error | peak RAM |
|---------------------------------|---------|----------|----------------|----------|
| original script                 | 22.3 s  | 1x       | (reference)    | 5.7 GB   |
| new algorithm, NumPy only       | 2.36 s  | 9.4x     | 5e-12          | 1.9 GB   |
| new algorithm, C++ AVX-512      | 0.97 s  | 23x      | 5e-12          | 1.6 GB   |
| NumPy, `precision="single"`     | 1.70 s  | 13x      | 8e-7           | 1.2 GB   |
| C++, `precision="single"`       | 0.59 s  | 38x      | 7.5e-7         | 0.9 GB   |

Stage times, C++ double path: kernel 0.03 s, DCT of kernel 0.21 s, forward FFT
0.35 s, spectral product 0.06 s, inverse FFTs 0.34 s, |.|^2 0.01 s. In NumPy the
kernel took 1.05 s and the product 0.67 s. The FFTs are now ~90% of the time.

## What changed from the original algorithm

1. **FFT length 2(N-1) instead of 2N-1.** The kernel depends only on |x-ξ| and
   |y-η|, so it is even. With an even kernel a circular convolution of length
   2(N-1) is already exact: the one offset that wraps round, -(N-1), has the same
   kernel value as +(N-1). For N = 4097 the FFTs become 8192² (2¹³) instead of
   8193² (8193 = 3·2731, a prime factor that forces pocketfft into Bluestein's
   algorithm). Other N are padded to the next even fast length.
2. **Kernel spectrum from one quadrant.** H is evaluated only for x, y ≥ 0
   (4x fewer exp/sqrt) and its spectrum is the 2-D DCT-I of that quadrant
   (= DFT of the even extension). There is no full complex FFT of H.
3. **Real FFTs, pruned.** A real U0 uses rfft; conv(U0, H) = conv(U0, Re H) +
   i·conv(U0, Im H). The forward transform skips the zero-padding rows, and the
   inverse produces only the rows and columns that are kept.
4. **Multithreaded FFTs** (`scipy.fft`, `workers=-1`).
5. **C++ kernels** (`src/_rskernels.cpp`) fuse the element-wise stages:
   - kernel evaluation with a vectorised AVX-512 sincos (Cody-Waite reduction with
     FMA, Cephes polynomials, ≤1 ulp, valid for k·r up to ~1e9): 35x faster than
     NumPy;
   - spectral product with the kernel spectrum folded on the fly (no mirrored
     copy of the full spectrum);
   - |U|² / complex field assembly with cropping.

   AVX-512 is selected at run time (CPUID), so the same binary runs on CPUs
   without AVX-512 through the scalar path (`_rskernels.set_use_avx512(False)` to
   compare). If the extension is not built, everything falls back to NumPy.

The FFTs stay in scipy's pocketfft: it is already SIMD-vectorised and
multithreaded, and a hand-written AVX-512 FFT would not beat it or FFTW. If FFT
time matters more, pyFFTW (FFTW with `FFTW_MEASURE` plans) is the next step. It is
usually 1.3-2x faster on large 2-D transforms.

## Options

* `output="intensity" | "field"`
* `quadrature="rect"` (as in the original script) or `"simpson"`. Shen & Wang use
  2-D Simpson weights, which needs odd N. For a hard-edged aperture the error is
  dominated by the stair-stepped edge, so Simpson gains little there. It helps
  for smooth fields.
* `precision="double" | "single"`. Single runs the FFTs in complex64; the kernel
  is always evaluated in double.
* complex `U0` (phase masks, lenses): full complex FFTs, kernel spectrum folded in
  both axes.
* rectangular grids and `dy != dx`.
* `workers`, `backend="auto" | "cpp" | "numpy"`.

## Build

```bash
pip install -e .
```

Requires a C++17 compiler (GCC, Clang, or MSVC Build Tools on Windows), `numpy`,
`scipy`, `pybind11`. No `-march` flag is needed. Set `RSDIFF_NO_OPENMP=1` to build
without OpenMP (e.g. Apple clang without libomp).

## Tests

```bash
python -m pytest tests
```

The tests check against the original algorithm (`reference/rs_reference.py`), a
brute-force O(N⁴) direct summation (rectangular grids, complex fields, Simpson),
single vs double precision, C++ vs NumPy backends, and AVX-512 vs scalar paths.
