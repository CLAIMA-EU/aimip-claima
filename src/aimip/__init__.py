"""aimip-claima CLI package (command and Python package: `aimip`).

Note: Keep top-level imports strictly stdlib-only so commands such as
`aimip models` and `aimip run --dry-run` work without importing `torch`.
"""

__version__ = "1.4.0.dev0"

# Compiled CUDA compute capabilities for earth2grid's `healpixpad_cuda` kernel (CUDA 13.0 nvcc).
DEFAULT_CUDA_ARCH_LIST = "8.0;8.6;8.9;9.0;10.0;12.0+PTX"

# Shared exclusion patterns for `aimip bundle` checkout copies and `install-container.sh` source-tree digests.
SOURCE_IGNORE_PATTERNS = (
    ".git",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".eggs",
    "*.egg",
    "build",
    "dist",
    "*.egg-info",
)

__all__ = ["DEFAULT_CUDA_ARCH_LIST", "SOURCE_IGNORE_PATTERNS", "__version__"]
