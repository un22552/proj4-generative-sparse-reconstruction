"""Minimal build compatibility fix, preserving upstream algorithms and licenses."""
from pathlib import Path

root=Path(__file__).resolve().parents[1]
header=root/"vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"
source=header.read_text(encoding="utf-8")
if "#include <cstdint>" not in source:
    if "#include <iostream>" not in source or "std::uintptr_t" not in source:
        raise RuntimeError("Unexpected upstream header; inspect before patching")
    header.write_text(source.replace("#include <iostream>","#include <cstdint>\n#include <iostream>",1),encoding="utf-8")
    print("Added explicit <cstdint> include for GCC 13 / CUDA 12.8")
else:
    print("Rasterizer <cstdint> compatibility fix already present")
