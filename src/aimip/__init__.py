"""aimip-claima CLI package (command and Python package: `aimip`).

Note: Keep top-level imports strictly stdlib-only so commands such as
`aimip models` and `aimip run --dry-run` work without importing `torch`.
"""

__version__ = "1.4.0.dev0"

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

__all__ = ["SOURCE_IGNORE_PATTERNS", "__version__"]
