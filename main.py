#!/usr/bin/env python3
"""
main.py - unified CLI for DeepfakeDetection

Usage examples:
  python main.py --image path/to/image.jpg
  python main.py --video path/to/video.mp4

This script prefers the existing top-level `features.py` functions
(`image_classifier`, `video_classifier`) and falls back to
`faceforensics.adapter` if present.
"""
import argparse
import json
import os
import sys
from typing import Any, Dict

# Try to import the project's features module
try:
    import features
except Exception as e:
    features = None
    FEATURES_IMPORT_ERROR = e

# Try to import faceforensics adapter (we create a minimal adapter if you
# haven't copied the full FaceForensics code yet)
try:
    import faceforensics.adapter as ff_adapter
except Exception:
    ff_adapter = None


def run_image(path: str) -> Dict[str, Any]:
    if features is not None and hasattr(features, 'image_classifier'):
        res = features.image_classifier(path)
        if isinstance(res, dict):
            return res
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            return {'result': res[0], 'confidence': float(res[1])}
        return {'result': res, 'confidence': None}

    if ff_adapter is not None and hasattr(ff_adapter, 'detect_image'):
        res = ff_adapter.detect_image(path)
        if isinstance(res, dict):
            return res
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            return {'result': res[0], 'confidence': float(res[1])}
        return {'result': res, 'confidence': None}

    raise RuntimeError('No image detector available. Ensure `features.image_classifier` exists.')


def run_video(path: str) -> Dict[str, Any]:
    if features is not None and hasattr(features, 'video_classifier'):
        res = features.video_classifier(path)
        if isinstance(res, dict):
            return res
        return {'result': res, 'confidence': None}

    if ff_adapter is not None and hasattr(ff_adapter, 'detect_video'):
        res = ff_adapter.detect_video(path)
        if isinstance(res, dict):
            return res
        return {'result': res, 'confidence': None}

    raise RuntimeError('No video detector available. Ensure `features.video_classifier` exists.')


def main():
    parser = argparse.ArgumentParser(description='Unified Deepfake Detection CLI')
    parser.add_argument('--image', '-i', type=str, help='Path to image file to analyze')
    parser.add_argument('--video', '-v', type=str, help='Path to video file to analyze')
    parser.add_argument('--audio', '-a', type=str, help='Path to audio file to analyze')
    parser.add_argument('--out', '-o', type=str, default=None, help='Optional output JSON file')
    args = parser.parse_args()

    if args.image and args.video:
        print('Please provide either --image or --video (not both).', file=sys.stderr)
        sys.exit(2)

    if not args.image and not args.video:
        print('Provide --image path/to/image.jpg or --video path/to/video.mp4', file=sys.stderr)
        sys.exit(2)

    try:
        if args.image:
            path = args.image
            if not os.path.exists(path):
                print(f'Image file not found: {path}', file=sys.stderr); sys.exit(3)
            result = run_image(path)
            out = {'type': 'image', 'path': str(path), 'result': result}
        elif args.audio:
            path = args.audio
            if not os.path.exists(path):
                print(f"Audio file not found: {path}", file=sys.stderr); sys.exit(3)
            # try audio_features
            try:
                import audio_features
                result = audio_features.audio_classifier(path)
            except Exception as e:
                print(f"Audio classification failed: {e}", file=sys.stderr); sys.exit(1)
            out = {'type': 'audio', 'path': str(path), 'result': result}
        else:
            path = args.video
            if not os.path.exists(path):
                print(f'Video file not found: {path}', file=sys.stderr); sys.exit(3)
            result = run_video(path)
            out = {'type': 'video', 'path': str(path), 'result': result}

        print(json.dumps(out, indent=2, default=str))

        if args.out:
            with open(args.out, 'w', encoding='utf-8') as fh:
                json.dump(out, fh, indent=2, default=str)
            print(f'Wrote result to {args.out}')

        sys.exit(0)
    except Exception as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
