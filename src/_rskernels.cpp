// Hot loops of the FFT-based Rayleigh-Sommerfeld solver (Shen & Wang 2006).
//
// The FFTs themselves stay in scipy.fft (pocketfft, multithreaded), which is
// already SIMD-vectorised. What NumPy does badly are the element-wise stages,
// because each NumPy operation makes another full pass over memory and
// allocates a temporary array:
//
//   * kernel_quadrant : H(x,y) = s * exp(ikr)/r^2 * (1/r - ik) on a quadrant.
//                       sqrt + division + sincos per point; a fused AVX-512
//                       loop with its own vectorised sincos.
//   * split_multiply  : S*Re(Hhat), S*Im(Hhat) with Hhat folded (even) in ky.
//   * full_multiply   : S *= Hhat folded in ky and kx (complex input fields).
//   * combine         : |a + ib|^2 or a + ib from the two inverse transforms,
//                       cropped to the observation window.
//
// AVX-512 code is selected at run time (CPUID + XGETBV), so the same binary
// runs on machines without AVX-512 using the scalar path. Only AVX-512F
// instructions are used. Builds with GCC, Clang and MSVC.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define RS_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define RS_AVX512
#else
#include <cpuid.h>
#define RS_AVX512 __attribute__((target("avx512f")))
#endif
#else
#define RS_X86 0
#endif

namespace py = pybind11;
using idx_t = long long;  // signed loop index, as MSVC's OpenMP 2.0 requires

// ---------------------------------------------------------------------------
// CPU feature detection
// ---------------------------------------------------------------------------
static bool cpu_has_avx512f() {
#if RS_X86
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27))) return false;  // OSXSAVE
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6) != 0xE6) return false;  // XMM, YMM, opmask, ZMM state
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 16)) != 0;
#else
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, a, b, c, d);
    if (!(c & (1u << 27))) return false;
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 16)) != 0;
#endif
#else
    return false;
#endif
}

static const bool g_cpu_avx512 = cpu_has_avx512f();
static bool g_use_avx512 = g_cpu_avx512;

static int resolve_threads(int n) {
#ifdef _OPENMP
    return n > 0 ? n : omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

// ---------------------------------------------------------------------------
// Scalar reference paths
// ---------------------------------------------------------------------------
template <class T>
static void kernel_row_scalar(std::complex<T>* out, idx_t nx, double yz2,
                              double dx, double k, double scale) {
    for (idx_t j = 0; j < nx; ++j) {
        const double x = double(j) * dx;
        const double r2 = std::fma(x, x, yz2);
        const double r = std::sqrt(r2);
        const double ir = 1.0 / r;
        const double f = scale * ir * ir;
        const double ph = k * r;
        const double c = std::cos(ph), s = std::sin(ph);
        out[j] = std::complex<T>(T((c * ir + s * k) * f), T((s * ir - c * k) * f));
    }
}

template <class T>
static void split_row_scalar(std::complex<T>* s, std::complex<T>* b,
                             const std::complex<T>* h, idx_t n) {
    for (idx_t j = 0; j < n; ++j) {
        const std::complex<T> v = s[j];
        b[j] = v * h[j].imag();
        s[j] = v * h[j].real();
    }
}

template <class T>
static void combine_row_scalar(const T* a, const T* b, T* p, idx_t n) {
    for (idx_t j = 0; j < n; ++j) p[j] = a[j] * a[j] + b[j] * b[j];
}

template <class T>
static void combine_row_scalar(const T* a, const T* b, std::complex<T>* p, idx_t n) {
    for (idx_t j = 0; j < n; ++j) p[j] = std::complex<T>(a[j], b[j]);
}

// ---------------------------------------------------------------------------
// AVX-512 paths
// ---------------------------------------------------------------------------
#if RS_X86

// sin and cos of 8 doubles. Argument reduction by round(x*2/pi) with a 3-term
// Cody-Waite split of pi/2 using FMA (accurate to |x| ~ 1e9, far past any
// k*r met in practice), then Cephes minimax polynomials on [-pi/4, pi/4].
// Error is about 1 ulp, the same as libm.
RS_AVX512 static inline void sincos8(__m512d x, __m512d& s_out, __m512d& c_out) {
    const __m512d two_over_pi = _mm512_set1_pd(0.63661977236758134308);
    const __m512d p1 = _mm512_set1_pd(1.5707963267948966);       // 0x1.921fb54442d18p+0
    const __m512d p2 = _mm512_set1_pd(6.123233995736766e-17);    // 0x1.1a62633145c07p-54
    const __m512d p3 = _mm512_set1_pd(-1.4973849048591698e-33);  // -0x1.f1976b7ed8fbcp-110

    const __m512d q = _mm512_roundscale_pd(_mm512_mul_pd(x, two_over_pi),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(q, p1, x);
    r = _mm512_fnmadd_pd(q, p2, r);
    r = _mm512_fnmadd_pd(q, p3, r);

    // quadrant n = q mod 4 in {0,1,2,3}, computed in floating point (exact)
    const __m512d fl = _mm512_roundscale_pd(_mm512_mul_pd(q, _mm512_set1_pd(0.25)),
                                            _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512d n = _mm512_fnmadd_pd(fl, _mm512_set1_pd(4.0), q);

    const __m512d z = _mm512_mul_pd(r, r);

    __m512d ps = _mm512_set1_pd(1.58962301576546568060E-10);
    ps = _mm512_fmadd_pd(ps, z, _mm512_set1_pd(-2.50507477628578072866E-8));
    ps = _mm512_fmadd_pd(ps, z, _mm512_set1_pd(2.75573136213857245213E-6));
    ps = _mm512_fmadd_pd(ps, z, _mm512_set1_pd(-1.98412698295895385996E-4));
    ps = _mm512_fmadd_pd(ps, z, _mm512_set1_pd(8.33333333332211858878E-3));
    ps = _mm512_fmadd_pd(ps, z, _mm512_set1_pd(-1.66666666666666307295E-1));
    const __m512d sr = _mm512_fmadd_pd(_mm512_mul_pd(r, z), ps, r);

    __m512d pc = _mm512_set1_pd(-1.13585365213876817300E-11);
    pc = _mm512_fmadd_pd(pc, z, _mm512_set1_pd(2.08757008419747316778E-9));
    pc = _mm512_fmadd_pd(pc, z, _mm512_set1_pd(-2.75573141792967388112E-7));
    pc = _mm512_fmadd_pd(pc, z, _mm512_set1_pd(2.48015872888517045348E-5));
    pc = _mm512_fmadd_pd(pc, z, _mm512_set1_pd(-1.38888888888730564116E-3));
    pc = _mm512_fmadd_pd(pc, z, _mm512_set1_pd(4.16666666666665929218E-2));
    const __m512d cr = _mm512_fmadd_pd(_mm512_mul_pd(z, z), pc,
                                       _mm512_fnmadd_pd(_mm512_set1_pd(0.5), z,
                                                        _mm512_set1_pd(1.0)));

    const __mmask8 is1 = _mm512_cmp_pd_mask(n, _mm512_set1_pd(1.0), _CMP_EQ_OQ);
    const __mmask8 is2 = _mm512_cmp_pd_mask(n, _mm512_set1_pd(2.0), _CMP_EQ_OQ);
    const __mmask8 is3 = _mm512_cmp_pd_mask(n, _mm512_set1_pd(3.0), _CMP_EQ_OQ);
    const __mmask8 swap = (__mmask8)(is1 | is3);
    const __mmask8 sneg = (__mmask8)(is2 | is3);
    const __mmask8 cneg = (__mmask8)(is1 | is2);

    __m512d s = _mm512_mask_blend_pd(swap, sr, cr);
    __m512d c = _mm512_mask_blend_pd(swap, cr, sr);
    const __m512d zero = _mm512_setzero_pd();
    s_out = _mm512_mask_sub_pd(s, sneg, zero, s);
    c_out = _mm512_mask_sub_pd(c, cneg, zero, c);
}

// store 8 complex numbers given as separate re/im vectors; first `rem` (1..8) only
RS_AVX512 static inline void store_cplx8(std::complex<double>* dst, __m512d re,
                                         __m512d im, int rem) {
    const __m512i ilo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
    const __m512i ihi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
    const __m512d lo = _mm512_permutex2var_pd(re, ilo, im);
    const __m512d hi = _mm512_permutex2var_pd(re, ihi, im);
    double* d = reinterpret_cast<double*>(dst);
    if (rem == 8) {
        _mm512_storeu_pd(d, lo);
        _mm512_storeu_pd(d + 8, hi);
    } else {
        const int nd = 2 * rem;
        _mm512_mask_storeu_pd(d, (__mmask8)(nd >= 8 ? 0xFFu : ((1u << nd) - 1u)), lo);
        if (nd > 8) _mm512_mask_storeu_pd(d + 8, (__mmask8)((1u << (nd - 8)) - 1u), hi);
    }
}

RS_AVX512 static inline void store_cplx8(std::complex<float>* dst, __m512d re,
                                         __m512d im, int rem) {
    const __m512 r = _mm512_castps256_ps512(_mm512_cvtpd_ps(re));
    const __m512 m = _mm512_castps256_ps512(_mm512_cvtpd_ps(im));
    const __m512i idx = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4,
                                         19, 3, 18, 2, 17, 1, 16, 0);
    const __m512 v = _mm512_permutex2var_ps(r, idx, m);
    float* f = reinterpret_cast<float*>(dst);
    if (rem == 8)
        _mm512_storeu_ps(f, v);
    else
        _mm512_mask_storeu_ps(f, (__mmask16)((1u << (2 * rem)) - 1u), v);
}

template <class T>
RS_AVX512 static void kernel_row_avx512(std::complex<T>* out, idx_t nx, double yz2,
                                        double dx, double k, double scale) {
    const __m512d vdx = _mm512_set1_pd(dx), vyz = _mm512_set1_pd(yz2);
    const __m512d vk = _mm512_set1_pd(k), vs = _mm512_set1_pd(scale);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d iota = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    for (idx_t j = 0; j < nx; j += 8) {
        const __m512d x = _mm512_mul_pd(_mm512_add_pd(_mm512_set1_pd(double(j)), iota), vdx);
        const __m512d r2 = _mm512_fmadd_pd(x, x, vyz);
        const __m512d r = _mm512_sqrt_pd(r2);
        const __m512d ir = _mm512_div_pd(one, r);
        const __m512d f = _mm512_mul_pd(_mm512_mul_pd(vs, ir), ir);
        __m512d s, c;
        sincos8(_mm512_mul_pd(vk, r), s, c);
        const __m512d re = _mm512_mul_pd(_mm512_fmadd_pd(c, ir, _mm512_mul_pd(s, vk)), f);
        const __m512d im = _mm512_mul_pd(_mm512_fmsub_pd(s, ir, _mm512_mul_pd(c, vk)), f);
        store_cplx8(out + j, re, im, int(std::min<idx_t>(8, nx - j)));
    }
}

// s <- s*Re(h), b <- s*Im(h) for complex rows
RS_AVX512 static void split_row_avx512(std::complex<double>* s, std::complex<double>* b,
                                       const std::complex<double>* h, idx_t n) {
    double* sp = reinterpret_cast<double*>(s);
    double* bp = reinterpret_cast<double*>(b);
    const double* hp = reinterpret_cast<const double*>(h);
    const idx_t nd = 2 * n;
    idx_t j = 0;
    for (; j + 8 <= nd; j += 8) {
        const __m512d hv = _mm512_loadu_pd(hp + j);
        const __m512d sv = _mm512_loadu_pd(sp + j);
        _mm512_storeu_pd(bp + j, _mm512_mul_pd(sv, _mm512_permute_pd(hv, 0xFF)));
        _mm512_storeu_pd(sp + j, _mm512_mul_pd(sv, _mm512_movedup_pd(hv)));
    }
    if (j < nd) {
        const __mmask8 m = (__mmask8)((1u << (nd - j)) - 1u);
        const __m512d hv = _mm512_maskz_loadu_pd(m, hp + j);
        const __m512d sv = _mm512_maskz_loadu_pd(m, sp + j);
        _mm512_mask_storeu_pd(bp + j, m, _mm512_mul_pd(sv, _mm512_permute_pd(hv, 0xFF)));
        _mm512_mask_storeu_pd(sp + j, m, _mm512_mul_pd(sv, _mm512_movedup_pd(hv)));
    }
}

RS_AVX512 static void split_row_avx512(std::complex<float>* s, std::complex<float>* b,
                                       const std::complex<float>* h, idx_t n) {
    float* sp = reinterpret_cast<float*>(s);
    float* bp = reinterpret_cast<float*>(b);
    const float* hp = reinterpret_cast<const float*>(h);
    const idx_t nf = 2 * n;
    idx_t j = 0;
    for (; j + 16 <= nf; j += 16) {
        const __m512 hv = _mm512_loadu_ps(hp + j);
        const __m512 sv = _mm512_loadu_ps(sp + j);
        _mm512_storeu_ps(bp + j, _mm512_mul_ps(sv, _mm512_movehdup_ps(hv)));
        _mm512_storeu_ps(sp + j, _mm512_mul_ps(sv, _mm512_moveldup_ps(hv)));
    }
    if (j < nf) {
        const __mmask16 m = (__mmask16)((1u << (nf - j)) - 1u);
        const __m512 hv = _mm512_maskz_loadu_ps(m, hp + j);
        const __m512 sv = _mm512_maskz_loadu_ps(m, sp + j);
        _mm512_mask_storeu_ps(bp + j, m, _mm512_mul_ps(sv, _mm512_movehdup_ps(hv)));
        _mm512_mask_storeu_ps(sp + j, m, _mm512_mul_ps(sv, _mm512_moveldup_ps(hv)));
    }
}

// p = a^2 + b^2
RS_AVX512 static void combine_row_avx512(const double* a, const double* b, double* p, idx_t n) {
    idx_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m512d va = _mm512_loadu_pd(a + j), vb = _mm512_loadu_pd(b + j);
        _mm512_storeu_pd(p + j, _mm512_fmadd_pd(va, va, _mm512_mul_pd(vb, vb)));
    }
    if (j < n) {
        const __mmask8 m = (__mmask8)((1u << (n - j)) - 1u);
        const __m512d va = _mm512_maskz_loadu_pd(m, a + j), vb = _mm512_maskz_loadu_pd(m, b + j);
        _mm512_mask_storeu_pd(p + j, m, _mm512_fmadd_pd(va, va, _mm512_mul_pd(vb, vb)));
    }
}

RS_AVX512 static void combine_row_avx512(const float* a, const float* b, float* p, idx_t n) {
    idx_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 va = _mm512_loadu_ps(a + j), vb = _mm512_loadu_ps(b + j);
        _mm512_storeu_ps(p + j, _mm512_fmadd_ps(va, va, _mm512_mul_ps(vb, vb)));
    }
    if (j < n) {
        const __mmask16 m = (__mmask16)((1u << (n - j)) - 1u);
        const __m512 va = _mm512_maskz_loadu_ps(m, a + j), vb = _mm512_maskz_loadu_ps(m, b + j);
        _mm512_mask_storeu_ps(p + j, m, _mm512_fmadd_ps(va, va, _mm512_mul_ps(vb, vb)));
    }
}

// p = a + ib
RS_AVX512 static void combine_row_avx512(const double* a, const double* b,
                                         std::complex<double>* p, idx_t n) {
    for (idx_t j = 0; j < n; j += 8) {
        const int rem = int(std::min<idx_t>(8, n - j));
        const __mmask8 m = (__mmask8)(rem == 8 ? 0xFFu : ((1u << rem) - 1u));
        store_cplx8(p + j, _mm512_maskz_loadu_pd(m, a + j), _mm512_maskz_loadu_pd(m, b + j), rem);
    }
}

RS_AVX512 static void combine_row_avx512(const float* a, const float* b,
                                         std::complex<float>* p, idx_t n) {
    const __m512i ilo = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    const __m512i ihi = _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12,
                                         27, 11, 26, 10, 25, 9, 24, 8);
    float* d = reinterpret_cast<float*>(p);
    for (idx_t j = 0; j < n; j += 16) {
        const int rem = int(std::min<idx_t>(16, n - j));
        const __mmask16 m = (__mmask16)(rem == 16 ? 0xFFFFu : ((1u << rem) - 1u));
        const __m512 va = _mm512_maskz_loadu_ps(m, a + j), vb = _mm512_maskz_loadu_ps(m, b + j);
        const __m512 lo = _mm512_permutex2var_ps(va, ilo, vb);
        const __m512 hi = _mm512_permutex2var_ps(va, ihi, vb);
        const int nf = 2 * rem;
        if (nf == 32) {
            _mm512_storeu_ps(d + 2 * j, lo);
            _mm512_storeu_ps(d + 2 * j + 16, hi);
        } else {
            _mm512_mask_storeu_ps(d + 2 * j, (__mmask16)(nf >= 16 ? 0xFFFFu : ((1u << nf) - 1u)), lo);
            if (nf > 16)
                _mm512_mask_storeu_ps(d + 2 * j + 16, (__mmask16)((1u << (nf - 16)) - 1u), hi);
        }
    }
}

RS_AVX512 static void sincos_array_avx512(const double* x, double* s, double* c, idx_t n) {
    for (idx_t j = 0; j < n; j += 8) {
        const int rem = int(std::min<idx_t>(8, n - j));
        const __mmask8 m = (__mmask8)(rem == 8 ? 0xFFu : ((1u << rem) - 1u));
        __m512d vs, vc;
        sincos8(_mm512_maskz_loadu_pd(m, x + j), vs, vc);
        _mm512_mask_storeu_pd(s + j, m, vs);
        _mm512_mask_storeu_pd(c + j, m, vc);
    }
}
#endif  // RS_X86

// ---------------------------------------------------------------------------
// Python-facing functions
// ---------------------------------------------------------------------------
template <class T>
using carr = py::array_t<std::complex<T>, py::array::c_style>;
template <class T>
using rarr = py::array_t<T, py::array::c_style>;

// h[i, j] = scale * exp(ik r)/r^2 * (1/r - ik),  r = sqrt((j dx)^2 + (i dy)^2 + z^2)
template <class T>
static carr<T> kernel_quadrant(idx_t ny, idx_t nx, double dx, double dy, double z,
                               double k, double scale, int nthreads) {
    if (ny < 1 || nx < 1) throw std::invalid_argument("ny and nx must be positive");
    carr<T> out({ny, nx});
    std::complex<T>* p = out.mutable_data();
    const bool simd = g_use_avx512;
    const int nt = resolve_threads(nthreads);
    (void)nt;
    {
        py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) num_threads(nt)
        for (idx_t i = 0; i < ny; ++i) {
            const double y = double(i) * dy;
            const double yz2 = std::fma(y, y, z * z);
#if RS_X86
            if (simd) {
                kernel_row_avx512<T>(p + i * nx, nx, yz2, dx, k, scale);
                continue;
            }
#endif
            kernel_row_scalar<T>(p + i * nx, nx, yz2, dx, k, scale);
        }
    }
    (void)simd;
    return out;
}

// Real-input path. S: (My, K) spectrum of the zero-padded field, H: (My/2+1, K)
// DCT-I of the kernel quadrant (= DFT of its even extension). Row ky of S uses
// row min(ky, My-ky) of H. On return S holds S*Re(H) and the result is S*Im(H).
template <class T>
static carr<T> split_multiply(carr<T> S, carr<T> H, int nthreads) {
    if (S.ndim() != 2 || H.ndim() != 2) throw std::invalid_argument("expected 2-D arrays");
    const idx_t My = S.shape(0), K = S.shape(1);
    if (My % 2 || H.shape(0) != My / 2 + 1 || H.shape(1) != K)
        throw std::invalid_argument("split_multiply: shapes do not match (My even, H rows = My/2+1)");
    carr<T> B({My, K});
    std::complex<T>* s = S.mutable_data();
    std::complex<T>* b = B.mutable_data();
    const std::complex<T>* h = H.data();
    const bool simd = g_use_avx512;
    const int nt = resolve_threads(nthreads);
    (void)nt;
    {
        py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) num_threads(nt)
        for (idx_t ky = 0; ky < My; ++ky) {
            const idx_t hr = ky <= My / 2 ? ky : My - ky;
#if RS_X86
            if (simd) {
                split_row_avx512(s + ky * K, b + ky * K, h + hr * K, K);
                continue;
            }
#endif
            split_row_scalar<T>(s + ky * K, b + ky * K, h + hr * K, K);
        }
    }
    (void)simd;
    return B;
}

// Complex-input path: S (My, Mx) *= H folded in both axes, H: (My/2+1, Mx/2+1).
template <class T>
static void full_multiply(carr<T> S, carr<T> H, int nthreads) {
    if (S.ndim() != 2 || H.ndim() != 2) throw std::invalid_argument("expected 2-D arrays");
    const idx_t My = S.shape(0), Mx = S.shape(1);
    if (My % 2 || Mx % 2 || H.shape(0) != My / 2 + 1 || H.shape(1) != Mx / 2 + 1)
        throw std::invalid_argument("full_multiply: shapes do not match");
    std::complex<T>* s = S.mutable_data();
    const std::complex<T>* h = H.data();
    const idx_t Kx = Mx / 2 + 1;
    const int nt = resolve_threads(nthreads);
    (void)nt;
    py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) num_threads(nt)
    for (idx_t ky = 0; ky < My; ++ky) {
        const std::complex<T>* hrow = h + (ky <= My / 2 ? ky : My - ky) * Kx;
        std::complex<T>* srow = s + ky * Mx;
        for (idx_t kx = 0; kx < Kx; ++kx) srow[kx] *= hrow[kx];
        for (idx_t kx = Kx; kx < Mx; ++kx) srow[kx] *= hrow[Mx - kx];
    }
}

// a, b: (rows, M) real; output the first n columns as a^2+b^2 (field=false)
// or a+ib (field=true)
template <class T, class Out>
static py::array_t<Out> combine_impl(rarr<T> A, rarr<T> Bm, idx_t n, int nthreads) {
    if (A.ndim() != 2 || Bm.ndim() != 2 || A.shape(0) != Bm.shape(0) || A.shape(1) != Bm.shape(1))
        throw std::invalid_argument("combine: a and b must have the same 2-D shape");
    const idx_t rows = A.shape(0), M = A.shape(1);
    if (n < 1 || n > M) throw std::invalid_argument("combine: bad column count");
    py::array_t<Out> P({rows, n});
    const T* a = A.data();
    const T* b = Bm.data();
    Out* p = P.mutable_data();
    const bool simd = g_use_avx512;
    const int nt = resolve_threads(nthreads);
    (void)nt;
    {
        py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) num_threads(nt)
        for (idx_t i = 0; i < rows; ++i) {
#if RS_X86
            if (simd) {
                combine_row_avx512(a + i * M, b + i * M, p + i * n, n);
                continue;
            }
#endif
            combine_row_scalar(a + i * M, b + i * M, p + i * n, n);
        }
    }
    (void)simd;
    return P;
}

template <class T>
static py::object combine(rarr<T> A, rarr<T> Bm, idx_t n, bool field, int nthreads) {
    if (field) return combine_impl<T, std::complex<T>>(A, Bm, n, nthreads);
    return combine_impl<T, T>(A, Bm, n, nthreads);
}

static py::tuple sincos_array(rarr<double> x) {
    const idx_t n = x.size();
    rarr<double> s(x.request().shape), c(x.request().shape);
    const double* xp = x.data();
    double* sp = s.mutable_data();
    double* cp = c.mutable_data();
#if RS_X86
    if (g_use_avx512) {
        sincos_array_avx512(xp, sp, cp, n);
        return py::make_tuple(s, c);
    }
#endif
    for (idx_t i = 0; i < n; ++i) {
        sp[i] = std::sin(xp[i]);
        cp[i] = std::cos(xp[i]);
    }
    return py::make_tuple(s, c);
}

PYBIND11_MODULE(_rskernels, m) {
    m.doc() = "AVX-512 / OpenMP kernels for the FFT-based Rayleigh-Sommerfeld solver";

    m.def("kernel_quadrant_f64", &kernel_quadrant<double>, py::arg("ny"), py::arg("nx"),
          py::arg("dx"), py::arg("dy"), py::arg("z"), py::arg("k"), py::arg("scale"),
          py::arg("nthreads") = 0);
    m.def("kernel_quadrant_f32", &kernel_quadrant<float>, py::arg("ny"), py::arg("nx"),
          py::arg("dx"), py::arg("dy"), py::arg("z"), py::arg("k"), py::arg("scale"),
          py::arg("nthreads") = 0);

    m.def("split_multiply", &split_multiply<double>, py::arg("S").noconvert(),
          py::arg("H").noconvert(), py::arg("nthreads") = 0);
    m.def("split_multiply", &split_multiply<float>, py::arg("S").noconvert(),
          py::arg("H").noconvert(), py::arg("nthreads") = 0);

    m.def("full_multiply", &full_multiply<double>, py::arg("S").noconvert(),
          py::arg("H").noconvert(), py::arg("nthreads") = 0);
    m.def("full_multiply", &full_multiply<float>, py::arg("S").noconvert(),
          py::arg("H").noconvert(), py::arg("nthreads") = 0);

    m.def("combine", &combine<double>, py::arg("a").noconvert(), py::arg("b").noconvert(),
          py::arg("n"), py::arg("field") = false, py::arg("nthreads") = 0);
    m.def("combine", &combine<float>, py::arg("a").noconvert(), py::arg("b").noconvert(),
          py::arg("n"), py::arg("field") = false, py::arg("nthreads") = 0);

    m.def("sincos", &sincos_array, py::arg("x"),
          "sin and cos with the same code path as the kernel (for tests)");

    m.def("avx512_supported", []() { return g_cpu_avx512; },
          "True if the CPU and OS support AVX-512F");
    m.def("use_avx512", []() { return g_use_avx512; }, "True if the AVX-512 path is active");
    m.def("set_use_avx512", [](bool on) {
        if (on && !g_cpu_avx512) throw std::runtime_error("this CPU does not support AVX-512F");
        g_use_avx512 = on;
    }, py::arg("on"), "Enable/disable the AVX-512 path (e.g. to compare with the scalar path)");
    m.def("openmp_threads", []() { return resolve_threads(0); });
}
