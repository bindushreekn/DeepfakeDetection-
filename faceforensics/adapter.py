"""
Adapter for FaceForensics functionality.

This adapter provides two simple functions that delegate to the project's
`features` module if available. If you later copy full FaceForensics source
into this package, you can update these functions to call the real
implementations instead.
"""
from typing import Any, Dict
import os
import sys

# Prefer the project's features.py as the canonical detector
try:
    import features
except Exception:
    features = None

def detect_image(path: str, **kwargs) -> Dict[str, Any]:
    """Detect deepfake in a single image.

    Returns a dict like {'result': <label>, 'confidence': <float>}.
    """
    if features is not None and hasattr(features, 'image_classifier'):
        try:
            res = features.image_classifier(path)
            if isinstance(res, dict):
                return res
            if isinstance(res, (list, tuple)) and len(res) >= 2:
                return {'result': res[0], 'confidence': float(res[1])}
            return {'result': res, 'confidence': None}
        except Exception as exc:
            raise RuntimeError(f"features.image_classifier failed: {exc}")

    raise RuntimeError('No image detector available (features.image_classifier missing)')


def detect_video(path: str, **kwargs) -> Dict[str, Any]:
    """Detect deepfake in a video file.

    Returns a dict with at least {'result':..., 'confidence':...}.
    """
    if features is not None and hasattr(features, 'video_classifier'):
        try:
            res = features.video_classifier(path)
            if isinstance(res, dict):
                return res
            return {'result': res, 'confidence': None}
        except Exception as exc:
            raise RuntimeError(f"features.video_classifier failed: {exc}")

    raise RuntimeError('No video detector available (features.video_classifier missing)')
