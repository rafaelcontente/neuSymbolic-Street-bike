from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "dvs_simulator",
        ["src/dvs_simulator.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["-std=c++14", "-O3"],
    ),
]

setup(
    name="dvs_simulator",
    version="1.0",
    ext_modules=ext_modules,
)
