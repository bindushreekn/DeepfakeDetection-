"""
faceforensics package adapter

This package provides a tiny adapter so legacy FaceForensics code can be called
from the unified project. The real FaceForensics source can be copied into
this folder later; the adapter will prefer the project's `features` module
as the canonical detector.
"""

__all__ = ["adapter"]

from . import adapter
