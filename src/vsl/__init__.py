"""
src/vsl/__init__.py
Root package for the DETR-VSL Vietnamese Sign Language Recognition system.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("detr-vsl")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

__all__ = ["__version__"]
