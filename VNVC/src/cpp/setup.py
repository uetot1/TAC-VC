"""Build the two optional native entropy modules used by the VNVC baseline."""
from pathlib import Path
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

rans = Path(__file__).resolve().parents[3] / "third_party" / "ryg_rans"
setup(
    name="tac-vc-vnvc-entropy",
    version="1.0",
    packages=[],
    ext_modules=[
        Pybind11Extension("MLCodec_rans", ["rans/rans_interface.cpp"],
                          include_dirs=[str(rans)], cxx_std=17),
        Pybind11Extension("MLCodec_CXX", ["ops/ops.cpp"], cxx_std=17),
    ],
    cmdclass={"build_ext": build_ext},
)
