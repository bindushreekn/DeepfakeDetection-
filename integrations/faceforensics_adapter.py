"""
Adapter to access FaceForensics-master utilities from the project workspace.
This module makes the downloaded FaceForensics-master folder importable and
provides lightweight wrappers to load models or call detect_from_video.

It does NOT copy files; it only adds the download path to sys.path so we can
reuse their code. If you prefer copying, we can instead copy selective files
into `deepfake-detection-main/faceforensics/`.

Usage:
    from integrations.faceforensics_adapter import (
        add_faceforensics_path, import_detect_from_video, get_network_module)

Note: The FaceForensics code may use PyTorch while this project uses TensorFlow/Keras.
This adapter focuses on importing utilities for dataset and detection scripts.
"""

from pathlib import Path
import sys
import importlib
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Path where the FaceForensics-master was attached by the user
DEFAULT_FACEFORENSICS_PATH = Path(r"C:\Users\User\Downloads\FaceForensics-master")


def add_faceforensics_path(path: Path | str = None):
    """Add FaceForensics folder to sys.path so we can import it.

    Returns the absolute path added.
    """
    p = Path(path) if path else DEFAULT_FACEFORENSICS_PATH
    p = p.resolve()
    if not p.exists():
        raise FileNotFoundError(f"FaceForensics path not found: {p}")
    # Insert at front so imports resolve to that folder
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)
        logger.info(f"Added FaceForensics path to sys.path: {s}")
    else:
        logger.info(f"FaceForensics path already in sys.path: {s}")
    return s


def import_detect_from_video():
    """Attempt to import `classification.detect_from_video` script as module.

    Returns the module object or raises ImportError.
    """
    add_faceforensics_path()
    try:
        mod = importlib.import_module('classification.detect_from_video')
        logger.info('Imported classification.detect_from_video')
        return mod
    except Exception as e:
        logger.exception('Failed to import classification.detect_from_video: %s', e)
        raise


def get_network_module(name: str = 'classification.network.models'):
    """Import a faceforensics network module (by dotted name)."""
    add_faceforensics_path()
    try:
        mod = importlib.import_module(name)
        logger.info(f'Imported {name}')
        return mod
    except Exception as e:
        logger.exception('Failed to import %s: %s', name, e)
        raise


if __name__ == '__main__':
    # Quick self-test
    print('Adding FaceForensics path and trying to import detect_from_video...')
    try:
        mod = import_detect_from_video()
        print('Imported module:', mod)
    except Exception as e:
        print('Import failed:', e)
