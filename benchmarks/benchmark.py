"""Benchmark against the original algorithm on the grid of RS_Diffraction_FFT.py.

    python benchmarks/benchmark.py [npx] [--no-reference]

Each configuration runs in its own process so its peak memory (RSS) is measured
on its own. npx=1025 is the original grid (4097 x 4097 samples).
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORKER = r"""
import sys, json, time, resource, numpy as np
sys.path[:0] = [ROOT, ROOT + '/reference']
npx, cfg, ref_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ra, wav, q, z = 5e-3, 0.5e-3, 8, 5e-3
xN = np.linspace(-q*ra, q*ra, 2*(2*npx-1)-1)
dx = xN[1] - xN[0]
U0 = (np.hypot(xN[None, :], xN[:, None]) <= ra).astype(float)
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if cfg == 'original':
    from rs_reference import rs_reference
    f = lambda: rs_reference(U0, xN, z, wav)
else:
    import rsdiffraction as rd
    backend, prec = cfg.split('-')
    f = lambda: rd.rs_propagate(U0, dx, z, wav, backend=backend, precision=prec)
    f()  # warm-up (pocketfft plan cache, thread pool)
times = []
for _ in range(1 if cfg == 'original' else 3):
    t = time.perf_counter(); P = f(); times.append(time.perf_counter() - t)
if cfg == 'original':
    np.save(ref_path, P); err = 0.0
else:
    ref = np.load(ref_path); err = float(np.abs(P - ref).max() / ref.max())
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(dict(cfg=cfg, t=min(times), err=err, peak_gb=peak/1e6, extra_gb=(peak-base)/1e6)))
""".replace("ROOT", repr(ROOT))


def main():
    npx = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1025
    ref_path = os.path.join(ROOT, "benchmarks", f"_ref_{npx}.npy")
    cfgs = ["numpy-double", "cpp-double", "numpy-single", "cpp-single"]
    if "--no-reference" not in sys.argv or not os.path.exists(ref_path):
        cfgs.insert(0, "original")
    N = 2 * (2 * npx - 1) - 1
    print(f"grid {N} x {N}, {os.cpu_count()} cores")
    print(f"{'config':<14}{'time [s]':>10}{'speed-up':>10}{'max rel err':>14}{'peak RSS [GB]':>15}")
    t0 = None
    for cfg in cfgs:
        out = subprocess.run([sys.executable, "-c", WORKER, str(npx), cfg, ref_path],
                             capture_output=True, text=True, check=True).stdout
        r = json.loads(out.strip().splitlines()[-1])
        t0 = t0 or (r["t"] if cfg == "original" else None)
        su = f"{t0 / r['t']:.1f}x" if t0 else "-"
        print(f"{cfg:<14}{r['t']:>10.3f}{su:>10}{r['err']:>14.1e}{r['peak_gb']:>15.2f}")


if __name__ == "__main__":
    main()
