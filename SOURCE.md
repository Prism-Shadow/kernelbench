# Source Provenance

- **Upstream Repository**: https://github.com/ScalingIntelligence/KernelBench
- **Paper**: *KernelBench: Can LLMs Write Efficient GPU Kernels?* (Ouyang et al., arXiv:2502.10517)
- **Upstream Commit**: `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`
- **Upstream License**: MIT License
- **Local Checker Override**: [`docker/patches/kernel_static_checker.py`](docker/patches/kernel_static_checker.py) replaces only the pinned upstream static checker. It uses the Python AST to distinguish an actual `pass` statement from inert prose in comments, docstrings, and CUDA source strings while preserving the existing fallback checks.
- **Harbor Conversion**: All 250 problems across Level 1 (100), Level 2 (100), and Level 3 (50) converted to Harbor `schema_version = "1.3"` GPU tasks with isolated 6-layer verification (`tests/verify_kernel.py`) and in-container profiling (`kb-eval`).
