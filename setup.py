"""Build the optional C++ extension (pybind11, AVX-512 with runtime dispatch, OpenMP).

    pip install .                       # or: pip install -e .
    python setup.py build_ext --inplace # build in place for development

Set RSDIFF_NO_OPENMP=1 to build without OpenMP (e.g. Apple clang without libomp).
No -march flag is needed: the AVX-512 code is selected at run time, so the same
binary also runs on CPUs without AVX-512.
"""
import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


class BuildExt(build_ext):
    def build_extensions(self):
        ct = self.compiler.compiler_type
        use_omp = not os.environ.get("RSDIFF_NO_OPENMP")
        for ext in self.extensions:
            if ct == "msvc":
                ext.extra_compile_args += ["/O2", "/fp:precise"]
                if use_omp:
                    ext.extra_compile_args += ["/openmp"]
            else:
                # no -ffast-math: the kernel phase k*r needs exact IEEE arithmetic
                ext.extra_compile_args += ["-O3", "-fno-math-errno"]
                if use_omp:
                    if sys.platform == "darwin":
                        ext.extra_compile_args += ["-Xpreprocessor", "-fopenmp"]
                        ext.extra_link_args += ["-lomp"]
                    else:
                        ext.extra_compile_args += ["-fopenmp"]
                        ext.extra_link_args += ["-fopenmp"]
        super().build_extensions()


setup(
    ext_modules=[
        Pybind11Extension(
            "rsdiffraction._rskernels",
            ["src/_rskernels.cpp"],
            cxx_std=17,
        )
    ],
    cmdclass={"build_ext": BuildExt},
)
