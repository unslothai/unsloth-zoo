"""Build the optional kernel against the user's torch, torch-npu, and CANN installation."""
import importlib.util
import os
from pathlib import Path
import platform
import subprocess

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BuildPTO(build_py):
    def run(self):
        import torch

        super().run()
        if platform.system() != "Linux" or platform.machine() != "aarch64":
            raise RuntimeError("Building the Ascend PTO backend requires Linux aarch64")
        source = Path(__file__).resolve().parent
        package = Path(self.build_lib).resolve() / "unsloth_pto_rmsnorm"
        cann = Path(os.environ["ASCEND_HOME_PATH"])
        isa = Path(os.environ["PTO_ISA_ROOT"])
        target = cann / "aarch64-linux"
        torch_root = Path(torch.__file__).resolve().parent
        npu_root = Path(importlib.util.find_spec("torch_npu").origin).resolve().parent
        cxx = os.environ.get("CXX", "c++")
        host_standard = os.environ.get("PTO_HOST_CXX_STANDARD", "17")
        if host_standard not in ("17", "20"):
            raise ValueError("PTO_HOST_CXX_STANDARD must be 17 or 20")
        sysroot = os.environ.get("PTO_BUILD_SYSROOT")
        host_flags = [f"--sysroot={sysroot}"] if sysroot else []
        device_flags = list(host_flags)
        if sysroot:
            libgcc = subprocess.check_output([cxx, "-print-libgcc-file-name"], text=True).strip()
            device_flags += [f"-B{Path(libgcc).parent}", f"-B{sysroot}/usr/lib64", f"-L{sysroot}/usr/lib64"]

        subprocess.run([
            cann / "bin/bisheng", "-fPIC", "-shared", "-xcce", "--cce-aicore-arch=dav-c220-vec",
            "--cce-fatobj-link", *device_flags, "-O2", "-std=c++17", "-Wno-ignored-attributes",
            f"-I{isa}/include", f"-I{target}/pkg_inc", f"-I{target}/pkg_inc/runtime",
            f"-I{target}/pkg_inc/profiling", f"-I{target}/include", source / "device.cpp",
            "-o", package / "libunsloth_pto_rmsnorm.so",
        ], check=True)
        subprocess.run([
            cxx, *host_flags, "-O2", f"-std=c++{host_standard}", "-shared", "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-I{torch_root}/include", f"-I{npu_root}/include", f"-I{cann}/include",
            source / "host.cpp", "-o", package / "ops.so", f"-L{package}",
            "-lunsloth_pto_rmsnorm", "-Wl,-rpath,$ORIGIN", f"-L{torch_root}/lib", "-ltorch_cpu",
            "-lc10", f"-L{npu_root}/lib", "-ltorch_npu", f"-L{cann}/lib64", "-lascendcl",
            "-lruntime",
        ], check=True)


setup(cmdclass={"build_py": BuildPTO}, distclass=NativeDistribution)
