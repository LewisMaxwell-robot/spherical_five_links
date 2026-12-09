"""Locate pip CUDA bits and make Numba CUDA usable in this venv."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


def configure_cuda_runtime() -> bool:
    """Set CUDA_HOME / preload libcudart+libnvvm. Return True if CUDA looks ready."""
    try:
        import nvidia.cuda_nvcc as cuda_nvcc  # type: ignore
        import nvidia.cuda_runtime as cuda_runtime  # type: ignore
    except ImportError:
        return False

    nvcc_file = getattr(cuda_nvcc, "__file__", None)
    rt_file = getattr(cuda_runtime, "__file__", None)
    if nvcc_file:
        nvcc_root = Path(nvcc_file).resolve().parent
    else:
        nvcc_root = Path(cuda_nvcc.__path__[0]).resolve()
    if rt_file:
        runtime_lib = Path(rt_file).resolve().parent / "lib"
    else:
        runtime_lib = Path(cuda_runtime.__path__[0]).resolve() / "lib"
    nvvm_dir = nvcc_root / "nvvm" / "lib64"
    nvvm = nvvm_dir / "libnvvm.so"
    # Numba searches ``libnvvm.so.<ver>``, the pip wheel ships an unversioned file.
    nvvm_ver = nvvm_dir / "libnvvm.so.12"
    if nvvm.is_file() and not nvvm_ver.exists():
        try:
            nvvm_ver.symlink_to("libnvvm.so")
        except OSError:
            pass
    cudart = runtime_lib / "libcudart.so.12"
    cudart_unversioned = runtime_lib / "libcudart.so"
    if cudart.is_file() and not cudart_unversioned.exists():
        try:
            cudart_unversioned.symlink_to("libcudart.so.12")
        except OSError:
            pass
    # Numba looks for libcudart under $CUDA_HOME/lib64.
    lib64 = nvcc_root / "lib64"
    lib64.mkdir(exist_ok=True)
    for name in ("libcudart.so.12", "libcudart.so"):
        dest = lib64 / name
        src = runtime_lib / "libcudart.so.12"
        if src.is_file() and not dest.exists():
            try:
                dest.symlink_to(src)
            except OSError:
                pass

    os.environ["CUDA_HOME"] = str(nvcc_root)
    extra = [
        str(nvcc_root / "nvvm" / "lib64"),
        str(runtime_lib),
        str(nvcc_root / "bin"),
    ]
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(extra + ([ld] if ld else []))
    bin_dir = str(nvcc_root / "bin")
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

    for lib in (cudart, nvvm):
        if lib.is_file():
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                return False
    if cudart_unversioned.is_file():
        try:
            ctypes.CDLL(str(cudart_unversioned), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
    return nvvm.is_file() and cudart.is_file()


def cuda_is_usable() -> bool:
    if not configure_cuda_runtime():
        return False
    try:
        from numba import cuda
    except Exception:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False
